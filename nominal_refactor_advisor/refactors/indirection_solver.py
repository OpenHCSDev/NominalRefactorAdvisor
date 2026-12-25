"""Global Indirection Solver — multi-hop callable/delegation contraction
and cross-granularity fixpoint cascade.

Owns:
- ``CollapseIndirectionChainOperation(RepositorySourceReprovedOperation)``:
  atomically contracts a proved 1-hop or multi-hop callable / ``@property`` /
  ``*args/**kwargs`` / single-caller ``IfExp`` / public ``@cached_property``
  delegation chain directly to its sink, preserving all Paper 1 C_B
  boundaries and enforcing strict ``net_loc < 0 and net_chars < 0``.
- ``IndirectionFixpointSolver``: iterates contraction rounds in-memory using
  disjoint wave composition (``CodemodPlanDocumentPreflight.compose_disjoint``)
  and composes existing proved hierarchy/module collapse operations
  (``CollapseSingleConsumerMixinOperation``, ``CollapseProtocolOperation``,
  ``InlineThinModuleOperation``) without duplicating C3/super/module proofs.
"""

from __future__ import annotations

import ast
import builtins
import re
from collections import defaultdict
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from pathlib import Path
from time import monotonic

from nominal_refactor_advisor.ast_tools import ParsedModule, PythonSourcePathPolicy, fast_ast_nodes
from nominal_refactor_advisor.class_index import ModuleNominalBindingAuthority
from nominal_refactor_advisor.codemod_import_graph import SourceModuleImportGraph
from nominal_refactor_advisor.codemod_imports import ModuleImportMutation
from nominal_refactor_advisor.codemod_operations import RefactorRecipeOperation
from nominal_refactor_advisor.codemod_preflight import (
    CodemodOperationPreflightError,
    CodemodPlanPreflightError,
)
from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import (
    CodemodPlanDocumentPreflight,
    CodemodPlanSequence,
    CodemodPlanSequenceSimulation,
    CodemodPlanSequenceStageReport,
    CodemodSourceSnapshot,
)
from nominal_refactor_advisor.codemod_scope_validation import CodemodLexicalScopeError
from nominal_refactor_advisor.codemod_selection_context import ResolvedClassTarget
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.codemod_source_edits import (
    NominalSourceEdit,
    PhysicalSourceEdit,
    SourceTextGeometry,
    SourceTextSpanReplacement,
)
from nominal_refactor_advisor.indirection_graph import (
    BoundaryProtection,
    CallableIndirectionNode,
    ContractibleChain,
    IndirectionGraph,
    IndirectionGraphReport,
    _follow_unprotected_chain,
    _ParsedModuleContext,
    compose_chain_call_expr,
)
from nominal_refactor_advisor.lexical_bindings import LEXICAL_SCOPE_BINDING_AUTHORITY
from nominal_refactor_advisor.module_node_index import ModuleNodeIndex
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.query_index import RepositoryQueryIndex
from nominal_refactor_advisor.query_records import QueryModuleRecord
from nominal_refactor_advisor.refactors.answered_method import (
    AnsweredMethod,
    AnsweredProperty,
    AnsweredUse,
    MypyProofRequired,
)
from nominal_refactor_advisor.refactors.collapse_field_subset_mixin import (
    CollapseFieldSubsetMixinOperation,
)
from nominal_refactor_advisor.refactors.collapse_mixin import (
    CollapseSingleConsumerMixinOperation,
)
from nominal_refactor_advisor.refactors.collapse_namespace_class import (
    CollapseNamespaceClassOperation,
)
from nominal_refactor_advisor.refactors.collapse_protocol import (
    CollapseProtocolOperation,
)
from nominal_refactor_advisor.refactors.collapse_sole_subclass import (
    CollapseSoleSubclassOperation,
)
from nominal_refactor_advisor.refactors.collapse_wrapper import (
    CollapseSingleCallerWrapperOperation,
)
from nominal_refactor_advisor.refactors.target_deletion import (
    DeleteUnusedDeclarationOperation,
)
from nominal_refactor_advisor.refactors.function_operations import (
    docstring as _is_docstring_node,
)
from nominal_refactor_advisor.refactors.function_operations import (
    imports_only_read_by,
    method_deletion_offsets,
)
from nominal_refactor_advisor.refactors.function_operations import (
    require_none as _require_no_reflective_lookup,
)
from nominal_refactor_advisor.refactors.module_collapse import InlineThinModuleOperation
from nominal_refactor_advisor.refactors.parameter_object import (
    _collect_symbol_references,
    _has_imported_target_name,
)
from nominal_refactor_advisor.restated_fact_observations import ProjectEntryPoints
from nominal_refactor_advisor.scan_cache import ScanCache

_MAX_INLINED_LINE_CHARS: int = 200
_TARGET_WRAP_CHARS: int = 118
_WRAPPABLE_EXPR_TYPES = (ast.Call, ast.IfExp, ast.BoolOp, ast.Tuple, ast.List, ast.Set)
_BUILTIN_NAMES: frozenset[str] = frozenset(dir(builtins))
_IDENT_TOKEN_RE = re.compile(r'\b[A-Za-z_][A-Za-z0-9_]*\b')
_PREFLIGHT_REFUSAL_ERRORS = (
    CodemodOperationPreflightError,
    CodemodPlanPreflightError,
    CodemodLexicalScopeError,
    ValueError,
)
_MAX_WAVE_BATCH_SIZE: int = 256
_MODULE_TOKEN_CACHE: dict[tuple[str, str], frozenset[str]] = {}
_MODULE_TOKEN_CACHE_LIMIT: int = 4096
_MODULE_NON_DOC_STRINGS_CACHE: dict[tuple[str, str], dict[str, tuple[int, ...]]] = {}
_MODULE_NON_DOC_STRINGS_CACHE_LIMIT: int = 4096


def _is_private_entrypoint_token(token: str) -> bool:
    return len(token) >= 4 and token.startswith('_')


def _cached_module_tokens(parsed: ParsedModule) -> frozenset[str]:
    key = (parsed.file_path, parsed.source_signature)
    if (cached := _MODULE_TOKEN_CACHE.get(key)) is not None:
        return cached
    toks = frozenset(_IDENT_TOKEN_RE.findall(parsed.source))
    if len(_MODULE_TOKEN_CACHE) >= _MODULE_TOKEN_CACHE_LIMIT:
        _MODULE_TOKEN_CACHE.clear()
    _MODULE_TOKEN_CACHE[key] = toks
    return toks


def _cached_module_non_doc_strings(parsed: ParsedModule) -> dict[str, tuple[int, ...]]:
    key = (parsed.file_path, parsed.source_signature)
    if (cached := _MODULE_NON_DOC_STRINGS_CACHE.get(key)) is not None:
        return cached
    hits: dict[str, list[int]] = {}
    parents: dict[ast.AST, ast.AST] = {}
    stack: list[ast.AST] = [parsed.module]
    while stack:
        node = stack.pop()
        for child in ast.iter_child_nodes(node):
            parents[child] = node
            stack.append(child)
        match node:
            case ast.Constant(value=str() as val) if val:
                if _is_docstring_node(node, parents):
                    continue
                if len(val) <= 120 and (val.isidentifier() or '.' in val):
                    hits.setdefault(val, []).append(node.lineno)
                if len(val) <= 400 and ('import ' in val or '(' in val):
                    for tok in _IDENT_TOKEN_RE.findall(val):
                        if _is_private_entrypoint_token(tok):
                            hits.setdefault(tok, []).append(node.lineno)
    frozen = {k: tuple(v) for k, v in hits.items()}
    if len(_MODULE_NON_DOC_STRINGS_CACHE) >= _MODULE_NON_DOC_STRINGS_CACHE_LIMIT:
        _MODULE_NON_DOC_STRINGS_CACHE.clear()
    _MODULE_NON_DOC_STRINGS_CACHE[key] = frozen
    return frozen


@dataclass(slots=True)
class _SnapshotIndirectionCache:
    """Snapshot-scoped O(1) lookup and AST context cache retained across wave steps."""

    index: RepositoryQueryIndex
    parsed_by_path: dict[str, ParsedModule]
    mod_by_path: dict[str, QueryModuleRecord]
    mod_by_name: dict[str, QueryModuleRecord]
    entry_points: ProjectEntryPoints
    module_context_cache: dict[str, tuple[str, _ParsedModuleContext]]
    identifier_modules: dict[str, tuple[QueryModuleRecord, ...]]
    parsed_by_token: dict[str, tuple[ParsedModule, ...]]
    binding_authorities: dict[str, ModuleNominalBindingAuthority]

    @classmethod
    def for_snapshot(
        cls,
        snapshot: CodemodSourceSnapshot,
        primary_root: Path,
        *,
        include_tests: bool = False,
    ) -> _SnapshotIndirectionCache:
        active_idx = _ACTIVE_SOLVER_QUERY_INDEX.get()
        cache_key = (
            'indirection_solver_snapshot_cache',
            primary_root.as_posix(),
            include_tests,
            id(active_idx) if active_idx is not None else 0,
        )

        def _build() -> _SnapshotIndirectionCache:
            idx = active_idx or _snapshot_query_index(snapshot, primary_root, include_tests=include_tests)
            parsed_by_path = {pm.file_path: pm for pm in snapshot.parsed_modules}
            mod_by_path = {Path(m.source_path).resolve().as_posix(): m for m in idx.modules}
            mod_by_name = {m.import_name: m for m in idx.modules}
            entry_points = ProjectEntryPoints.declared_for(Path(m.source_path) for m in idx.modules)
            by_tok_parsed: dict[str, list[ParsedModule]] = {}
            by_tok_mods: dict[str, list[QueryModuleRecord]] = {}
            for parsed in snapshot.parsed_modules:
                mod_rec = mod_by_path.get(parsed.file_path)
                for tok in _cached_module_tokens(parsed):
                    if (p_bucket := by_tok_parsed.get(tok)) is not None:
                        p_bucket.append(parsed)
                    else:
                        by_tok_parsed[tok] = [parsed]
                    if mod_rec is not None:
                        if (m_bucket := by_tok_mods.get(tok)) is not None:
                            m_bucket.append(mod_rec)
                        else:
                            by_tok_mods[tok] = [mod_rec]
            return cls(
                index=idx,
                parsed_by_path=parsed_by_path,
                mod_by_path=mod_by_path,
                mod_by_name=mod_by_name,
                entry_points=entry_points,
                module_context_cache={},
                identifier_modules={k: tuple(v) for k, v in by_tok_mods.items()},
                parsed_by_token={k: tuple(v) for k, v in by_tok_parsed.items()},
                binding_authorities={},
            )

        return snapshot.retained_operation_derivation(cache_key, _build)

    def binding_authority(self, parsed: ParsedModule) -> ModuleNominalBindingAuthority:
        if (cached := self.binding_authorities.get(parsed.file_path)) is not None:
            return cached
        auth = ModuleNominalBindingAuthority(parsed)
        self.binding_authorities[parsed.file_path] = auth
        return auth

    def non_docstring_string_locations(
        self,
        target_names: frozenset[str],
    ) -> dict[str, list[tuple[str, int]]]:
        if not target_names:
            return {}
        cand_parsed: dict[str, ParsedModule] = {}
        for name in target_names:
            for parsed in self.parsed_by_token.get(name, ()):
                cand_parsed[parsed.file_path] = parsed
        buckets: dict[str, list[tuple[str, int]]] = {}
        for parsed in cand_parsed.values():
            str_map = _cached_module_non_doc_strings(parsed)
            for name in target_names:
                if (lines := str_map.get(name)) is not None:
                    buckets.setdefault(name, []).extend((parsed.file_path, ln) for ln in lines)
        return buckets

    def analyze_target(
        self,
        source_path: str,
        qualname: str,
        *,
        follow_chain: bool,
        sources_by_file_path: Mapping[str, str],
    ) -> IndirectionGraphReport:
        return IndirectionGraph.analyze_target(
            self.index,
            source_path,
            qualname,
            follow_chain=follow_chain,
            sources_by_file_path=sources_by_file_path,
            parsed_modules_by_path=self.parsed_by_path,
            include_call_cost=False,
            module_context_cache=self.module_context_cache,
            identifier_modules=self.identifier_modules,
            entry_points=self.entry_points,
            mod_by_path=self.mod_by_path,
            mod_by_name=self.mod_by_name,
        )


def _needs_parentheses(expr: ast.expr, parent: ast.AST) -> bool:
    """Wrap IfExp / BoolOp / BinOp in parens when substituted into tighter precedence context."""
    match expr:
        case ast.IfExp() | ast.BoolOp() | ast.BinOp() | ast.UnaryOp() | ast.Compare():
            pass
        case _:
            return False
    match parent:
        case (
            ast.Attribute()
            | ast.Call()
            | ast.Subscript()
            | ast.UnaryOp()
            | ast.BinOp()
            | ast.Compare()
            | ast.BoolOp()
            | ast.IfExp()
            | ast.comprehension()
            | ast.Await()
            | ast.Starred()
        ):
            return True
    return False


def _leading_indent(line: str) -> str:
    stripped = line.lstrip(' \t')
    return line[: len(line) - len(stripped)]


def _pack_indented_items(items: Sequence[str], *, arg_indent: str, target_width: int) -> list[str]:
    """Greedily pack comma-separated items onto indented lines <= ``target_width``."""
    lines: list[str] = []
    cur = ''
    for item in items:
        if '\n' in item:
            if cur:
                lines.append(f'{arg_indent}{cur},')
                cur = ''
            sub_lines = item.splitlines()
            lines.append(f'{arg_indent}{sub_lines[0]}')
            lines.extend(sub_lines[1:-1])
            lines.append(f'{sub_lines[-1]},')
            continue
        candidate = f'{cur}, {item}' if cur else item
        if cur and len(arg_indent) + len(candidate) + 1 > target_width:
            lines.append(f'{arg_indent}{cur},')
            cur = item
        else:
            cur = candidate
    if cur:
        lines.append(f'{arg_indent}{cur},')
    return lines


def _format_wrapped_ast_expr(expr: ast.expr, *, base_indent: str, target_width: int = _TARGET_WRAP_CHARS) -> str:
    """Format a call, conditional, boolop, or collection across lines under ``target_width``."""
    single = ast.unparse(expr)
    if len(base_indent) + len(single) <= target_width:
        return single
    arg_indent = base_indent + '    '
    match expr:
        case ast.Call(func=fn, args=pos_args, keywords=kw_args) if pos_args or kw_args:
            callee_src = ast.unparse(fn)
            match fn:
                case ast.Attribute(value=ast.Call() as inner_call, attr=attr_name) if (
                    len(base_indent) + len(callee_src) + 1 > target_width
                ):
                    callee_src = f'{_format_wrapped_ast_expr(inner_call, base_indent=base_indent, target_width=target_width)}.{attr_name}'
            items: list[str] = []
            for a in pos_args:
                if isinstance(a, ast.Starred):
                    items.append(f'*{ast.unparse(a.value)}')
                else:
                    a_src = ast.unparse(a)
                    if len(arg_indent) + len(a_src) + 1 > target_width and isinstance(a, _WRAPPABLE_EXPR_TYPES):
                        a_src = _format_wrapped_ast_expr(a, base_indent=arg_indent, target_width=target_width)
                    items.append(a_src)
            for kw in kw_args:
                v_src = ast.unparse(kw.value)
                prefix_k = f'{kw.arg}=' if kw.arg else '**'
                if len(arg_indent) + len(prefix_k) + len(v_src) + 1 > target_width and isinstance(
                    kw.value, _WRAPPABLE_EXPR_TYPES
                ):
                    v_src = _format_wrapped_ast_expr(kw.value, base_indent=arg_indent, target_width=target_width)
                items.append(f'{prefix_k}{v_src}')
            packed = _pack_indented_items(items, arg_indent=arg_indent, target_width=target_width)
            if len(packed) == 1 and len(packed[0]) <= target_width:
                return f'{callee_src}(\n{packed[0].rstrip(",")})'
            return f'{callee_src}(\n' + '\n'.join(packed) + f'\n{base_indent})'
        case ast.IfExp(body=body, test=test, orelse=orelse):
            body_s = _format_wrapped_ast_expr(body, base_indent=arg_indent, target_width=target_width)
            test_s = _format_wrapped_ast_expr(test, base_indent=arg_indent, target_width=target_width)
            orelse_s = _format_wrapped_ast_expr(orelse, base_indent=arg_indent, target_width=target_width)
            return (
                f'(\n{arg_indent}{body_s}\n'
                f'{arg_indent}if {test_s}\n'
                f'{arg_indent}else {orelse_s}\n'
                f'{base_indent})'
            )
        case ast.BoolOp(op=op, values=values) if len(values) >= 2:
            op_tok = 'and' if isinstance(op, ast.And) else 'or'
            parts = [_format_wrapped_ast_expr(v, base_indent=arg_indent, target_width=target_width) for v in values]
            joined = f'\n{arg_indent}{op_tok} '.join(parts)
            return f'(\n{arg_indent}{joined}\n{base_indent})'
        case ast.Tuple(elts=elts) if elts:
            items = [ast.unparse(e) for e in elts]
            packed = _pack_indented_items(items, arg_indent=arg_indent, target_width=target_width)
            return '(\n' + '\n'.join(packed) + f'\n{base_indent})'
        case ast.List(elts=elts) if elts:
            items = [ast.unparse(e) for e in elts]
            packed = _pack_indented_items(items, arg_indent=arg_indent, target_width=target_width)
            return '[\n' + '\n'.join(packed) + f'\n{base_indent}]'
        case ast.Set(elts=elts) if elts:
            items = [ast.unparse(e) for e in elts]
            packed = _pack_indented_items(items, arg_indent=arg_indent, target_width=target_width)
            return '{\n' + '\n'.join(packed) + f'\n{base_indent}}}'
    return single


def _render_replacement_for_span(
    expr: ast.expr,
    *,
    needs_parens: bool,
    source_text: str,
    start_off: int,
    end_off: int,
    file_path: str,
    lineno: int,
) -> str:
    """Render ``expr`` for ``[start_off, end_off]``, wrapping cleanly when >200c."""
    line_start = source_text.rfind('\n', 0, start_off) + 1
    line_end_idx = source_text.find('\n', end_off)
    line_end = len(source_text) if line_end_idx < 0 else line_end_idx
    before_line = source_text[line_start:line_end]
    prefix = source_text[line_start:start_off]
    suffix = source_text[end_off:line_end]
    base_indent = _leading_indent(before_line)

    single = ast.unparse(expr)
    if needs_parens:
        single = f'({single})'
    single_after = prefix + single + suffix
    single_max = max((len(ln) for ln in single_after.splitlines()), default=0)
    if single_max <= _MAX_INLINED_LINE_CHARS:
        return single

    wrapped = _format_wrapped_ast_expr(expr, base_indent=base_indent, target_width=180)
    if needs_parens and not (wrapped.startswith('(') and wrapped.endswith(')')):
        wrapped = f'({wrapped})'
    after_lines = (prefix + wrapped + suffix).splitlines()
    wrapped_max = max((len(ln) for ln in after_lines), default=0)
    if wrapped_max > _MAX_INLINED_LINE_CHARS:
        wrapped = _format_wrapped_ast_expr(expr, base_indent=base_indent, target_width=_TARGET_WRAP_CHARS)
        if needs_parens and not (wrapped.startswith('(') and wrapped.endswith(')')):
            wrapped = f'({wrapped})'
        after_lines = (prefix + wrapped + suffix).splitlines()
        wrapped_max = max((len(ln) for ln in after_lines), default=0)

    if len(before_line) <= _MAX_INLINED_LINE_CHARS:
        NeedsInput.fail_if(
            wrapped_max > _MAX_INLINED_LINE_CHARS,
            f'{file_path}:{lineno} inlined call line length {wrapped_max} exceeds {_MAX_INLINED_LINE_CHARS} chars',
            NeededInput.SOURCE_CHANGE,
        )
        return wrapped

    # Pre-existing caller line already exceeded 200c: allow only if we do NOT grow it
    # and every newly created interior line stays <= 200c.
    chosen = wrapped if wrapped_max <= single_max else single
    chosen_lines = (prefix + chosen + suffix).splitlines()
    chosen_max = max((len(ln) for ln in chosen_lines), default=0)
    chosen_interior_max = max((len(ln) for ln in chosen_lines[1:-1]), default=0)
    NeedsInput.fail_if(
        chosen_interior_max > _MAX_INLINED_LINE_CHARS,
        f'{file_path}:{lineno} wrapped interior line length {chosen_interior_max} exceeds {_MAX_INLINED_LINE_CHARS} chars',
        NeededInput.SOURCE_CHANGE,
    )
    NeedsInput.fail_if(
        chosen_max > len(before_line),
        f'{file_path}:{lineno} inlined call line length {chosen_max} exceeds existing {len(before_line)} chars',
        NeededInput.SOURCE_CHANGE,
    )
    return chosen


def _require_awaited_if_async(
    fn: ast.FunctionDef | ast.AsyncFunctionDef,
    call_node: ast.expr,
    parents: Mapping[ast.AST, ast.AST],
    file_path: str,
) -> None:
    if isinstance(fn, ast.AsyncFunctionDef):
        parent = parents.get(call_node)
        if not isinstance(parent, ast.Await):
            raise NeedsInput(
                f'{file_path}:{call_node.lineno} calls async `{fn.name}` without await',
                NeededInput.PROOF,
            )


def _value_is_consumed(call_node: ast.expr, parents: Mapping[ast.AST, ast.AST]) -> bool:
    parent = parents.get(call_node)
    return not (isinstance(parent, ast.Expr) and parent.value is call_node)


_ACTIVE_SOLVER_QUERY_INDEX: ContextVar[RepositoryQueryIndex | None] = ContextVar(
    'nra_indirection_solver_query_index',
    default=None,
)
_ACTIVE_SOLVER_REPORT: ContextVar[IndirectionGraphReport | None] = ContextVar(
    'nra_indirection_solver_report',
    default=None,
)
_ACTIVE_DEFERRED_MYPY_TARGETS: ContextVar[set[str] | None] = ContextVar(
    'nra_indirection_deferred_mypy_targets',
    default=None,
)


@contextmanager
def bind_indirection_solver_index(index: RepositoryQueryIndex | None) -> Iterator[None]:
    """Bind a live in-memory query index for ``CollapseIndirectionChainOperation`` calls."""
    token = _ACTIVE_SOLVER_QUERY_INDEX.set(index)
    try:
        yield
    finally:
        _ACTIVE_SOLVER_QUERY_INDEX.reset(token)


@ScanCache.cached
def _load_base_query_index(primary_root: Path, *, include_tests: bool = False) -> RepositoryQueryIndex:
    return RepositoryQueryIndex.load(primary_root, include_tests=include_tests)


def _snapshot_query_index(
    snapshot: CodemodSourceSnapshot,
    primary_root: Path,
    *,
    base_index: RepositoryQueryIndex | None = None,
    changed_paths: frozenset[str] | set[str] = frozenset(),
    deleted_paths: frozenset[str] | set[str] = frozenset(),
    include_tests: bool = False,
) -> RepositoryQueryIndex:
    base = _load_base_query_index(primary_root, include_tests=include_tests) if base_index is None else base_index
    if not changed_paths and not deleted_paths:
        return base
    policy = PythonSourcePathPolicy(include_tests=include_tests)
    mods = tuple(
        mod
        for mod in snapshot.parsed_modules
        if mod.file_path in changed_paths
        and Path(mod.file_path).is_relative_to(primary_root)
        and policy.allows_file_path(Path(mod.file_path))
    )
    scoped_deleted = frozenset(
        fp for fp in deleted_paths if Path(fp).is_relative_to(primary_root)
    )
    if not mods and not scoped_deleted:
        return base
    return base.with_parsed_modules(mods, deleted_paths=scoped_deleted)


def _module_top_level_bindings(module: ast.Module) -> tuple[dict[str, tuple[str, str]], set[str]]:
    """Return (imported_name -> (import_stmt_source, origin_key), locally_declared_names)."""
    imported: dict[str, tuple[str, str]] = {}
    declared: set[str] = set()
    for stmt in module.body:
        match stmt:
            case ast.ImportFrom(module=str() as imp_mod, level=0, names=aliases) if imp_mod:
                for alias in aliases:
                    if alias.name == '*':
                        continue
                    local = alias.asname or alias.name
                    as_part = f' as {alias.asname}' if alias.asname else ''
                    imported[local] = (
                        f'from {imp_mod} import {alias.name}{as_part}',
                        f'from:{imp_mod}.{alias.name}',
                    )
            case ast.Import(names=aliases):
                for alias in aliases:
                    local = alias.asname or alias.name.split('.', 1)[0]
                    as_part = f' as {alias.asname}' if alias.asname else ''
                    imported[local] = (f'import {alias.name}{as_part}', f'mod:{alias.name}')
            case ast.FunctionDef(name=dname) | ast.AsyncFunctionDef(name=dname) | ast.ClassDef(name=dname):
                declared.add(dname)
            case ast.Assign(targets=targets):
                for target in targets:
                    if isinstance(target, ast.Name):
                        declared.add(target.id)
            case ast.AnnAssign(target=ast.Name(id=dname)):
                declared.add(dname)
    return (imported, declared)


def _transfer_sink_imports(
    snapshot: CodemodSourceSnapshot,
    sink_source_path: str,
    free_names: frozenset[str],
    consumer_file_path: str,
) -> tuple[tuple[ModuleImportMutation, ...], int, int]:
    """Emit absolute import mutations plus accurate ``(loc_delta, chars_delta)``."""
    if not free_names or consumer_file_path == sink_source_path:
        return ((), 0, 0)
    graph: SourceModuleImportGraph = snapshot.module_import_graph
    source_mod = snapshot.module_nodes_by_file_path[sink_source_path]
    consumer_mod = snapshot.module_nodes_by_file_path[consumer_file_path]
    unshadowed = _BUILTIN_NAMES - LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names(source_mod.body)
    needed = sorted(free_names - unshadowed)
    if not needed:
        return ((), 0, 0)

    src_imports, src_declared = _module_top_level_bindings(source_mod)
    dst_imports, dst_declared = _module_top_level_bindings(consumer_mod)
    existing_from_modules: set[str] = {
        stmt.module
        for stmt in consumer_mod.body
        if isinstance(stmt, ast.ImportFrom) and stmt.level == 0 and stmt.module
    }
    mutations: list[ModuleImportMutation] = []
    loc_delta = 0
    chars_delta = 0

    for name in needed:
        if name in src_imports:
            imp_src, origin_key = src_imports[name]
            if name in dst_imports:
                if dst_imports[name][1] == origin_key:
                    continue
                raise NeedsInput(
                    f'{consumer_file_path!r} binds {name!r} to another object',
                    NeededInput.SOURCE_CHANGE,
                )
            NeedsInput.fail_if(
                name in dst_declared,
                f'{consumer_file_path!r} declares {name!r} locally, conflicting with inlined sink',
                NeededInput.SOURCE_CHANGE,
            )
            mutations.append(
                ModuleImportMutation.from_source(
                    file_path=consumer_file_path,
                    import_source=imp_src,
                    rationale=f'Inlined indirection sink reads {name!r}.',
                )
            )
            imp_mod = origin_key.removeprefix('from:').rsplit('.', 1)[0] if origin_key.startswith('from:') else ''
            if imp_mod and imp_mod in existing_from_modules:
                chars_delta += len(name) + 2
            else:
                if imp_mod:
                    existing_from_modules.add(imp_mod)
                loc_delta += 1
                chars_delta += len(imp_src) + 1
            continue

        NeedsInput.fail_if(
            name not in src_declared,
            f'Inlined indirection sink reads {name!r}, which {sink_source_path!r} does not bind',
            NeededInput.PROOF,
        )
        src_mod_name = snapshot.parsed_module_for_source_path(sink_source_path).module_name
        expected_origin = f'from:{src_mod_name}.{name}'
        if name in dst_imports:
            if dst_imports[name][1] == expected_origin:
                continue
            raise NeedsInput(
                f'{consumer_file_path!r} binds {name!r} to another object',
                NeededInput.SOURCE_CHANGE,
            )
        NeedsInput.fail_if(
            name in dst_declared,
            f'{consumer_file_path!r} declares {name!r} locally, conflicting with inlined sink',
            NeededInput.SOURCE_CHANGE,
        )
        import_src = graph.required_import_source(
            importing_file_path=consumer_file_path,
            imported_file_path=sink_source_path,
            imported_name=name,
        )
        mutations.append(
            ModuleImportMutation.from_source(
                file_path=consumer_file_path,
                import_source=import_src,
                rationale=f'Inlined indirection sink reads {name!r}.',
            )
        )
        if src_mod_name in existing_from_modules:
            chars_delta += len(name) + 2
        else:
            existing_from_modules.add(src_mod_name)
            loc_delta += 1
            chars_delta += len(import_src) + 1

    return (tuple(mutations), loc_delta, chars_delta)


@dataclass(frozen=True, kw_only=True)
class CollapseIndirectionChainOperation(RepositorySourceReprovedOperation):
    """Contract a proved 1-hop or multi-hop indirection chain directly to its sink.

    Enforces:
    - Full Paper 1 C_B dispatch / identity / enumeration boundary preservation,
    - Unconditional string-entrypoint protection (e.g. ``_serve_forked_resident_fd``),
    - Exact multi-hop composed binding (``*args/**kwargs``, pure defaults,
      single-caller ``IfExp``/None-guard, public ``@cached_property`` delegation),
    - Strictly ``net_loc < 0 and net_chars < 0`` and ``<= 200``-char line limit.
    """

    preflight_passed_message = 'Indirection chain proved safe and strictly net-negative'
    follow_chain: bool = True
    require_net_negative: bool = True
    declared_receivers_only: bool = False

    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[NominalSourceEdit, ...]:
        source_path = self.required_source_path(snapshot, self.operation_key())
        qualname = self.target.qualname
        NeedsInput.fail_if(
            not qualname,
            'collapse-indirection requires a top-level function or Class.method target qualname',
            NeededInput.OPERATION,
        )
        assert qualname is not None

        decl_mod = snapshot.parsed_module_for_source_path(source_path)
        root_fqn = f'{decl_mod.module_name}.{qualname}'
        primary_root = snapshot.writable_roots[0] if snapshot.writable_roots else Path(source_path).resolve().parent
        snap_cache = _SnapshotIndirectionCache.for_snapshot(snapshot, primary_root, include_tests=False)
        solver_report = _ACTIVE_SOLVER_REPORT.get()
        reused_full_report = solver_report is not None and root_fqn in solver_report.nodes
        if reused_full_report:
            assert solver_report is not None
            report = solver_report
        else:
            report = snap_cache.analyze_target(
                source_path,
                qualname,
                follow_chain=self.follow_chain,
                sources_by_file_path=snapshot.sources_by_file_path,
            )

        root_node = report.nodes.get(root_fqn)
        NeedsInput.fail_if(
            root_node is None,
            f'{root_fqn!r} is not a recognized indirection node',
            NeededInput.PROOF,
        )
        assert root_node is not None

        chain_nodes: tuple[CallableIndirectionNode, ...] = (
            _follow_unprotected_chain(root_node, report.nodes) if self.follow_chain else (root_node,)
        )

        for node in chain_nodes:
            if node.protections:
                reasons = '; '.join(p.format_reason() for p in node.protections)
                raise NeedsInput(f'{node.fqn} is protected: {reasons}', NeededInput.PROOF)

        if not reused_full_report:
            guard_names = frozenset(name for node in chain_nodes for name in node.dynamic_string_guard_names())
            string_index = snap_cache.non_docstring_string_locations(guard_names)
            for node in chain_nodes:
                for guard_name in node.dynamic_string_guard_names():
                    if hits := string_index.get(guard_name):
                        sample = ', '.join(f'{Path(fp).name}:{ln}' for fp, ln in hits[:3])
                        raise NeedsInput(
                            f'dynamic string-entrypoint protection: {guard_name!r} appears as string literal at {sample}',
                            NeededInput.PROOF,
                        )

        chain_decl_spans: dict[str, list[tuple[int, int]]] = {}
        live_fns: dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = {}
        for node in chain_nodes:
            live_fn = self._resolve_live_fn(snapshot, node)
            live_fns[node.fqn] = live_fn
            geom = SourceTextGeometry(snapshot.sources_by_file_path[node.file_path])
            chain_decl_spans.setdefault(node.file_path, []).append(geom.required_node_offsets(live_fn))

        def _inside_deleted_chain(file_path: str, offset: int) -> bool:
            return any(s <= offset < e for s, e in chain_decl_spans.get(file_path, ()))

        replacements: dict[str, list[tuple[ast.stmt | ast.expr, ast.expr | None, bool]]] = {}
        for node in chain_nodes:
            replacements.setdefault(node.file_path, []).append((live_fns[node.fqn], None, False))

        imported_func_removals: set[tuple[str, str, str]] = set()
        caller_files_needing_sink_imports: set[str] = set()
        sink_node = chain_nodes[-1]
        total_rewritten_calls = 0

        try:
            for hop_idx, node in enumerate(chain_nodes):
                sub_chain = chain_nodes[hop_idx:]
                live_fn = live_fns[node.fqn]
                if '.' not in node.local_qualname:
                    calls_here = self._collect_and_rewrite_function_calls(
                        snapshot=snapshot,
                        snap_cache=snap_cache,
                        node=node,
                        live_fn=live_fn,
                        sub_chain=sub_chain,
                        inside_deleted=_inside_deleted_chain,
                        replacements=replacements,
                        imported_func_removals=imported_func_removals,
                        caller_files_needing_sink_imports=caller_files_needing_sink_imports,
                    )
                else:
                    calls_here = self._collect_and_rewrite_method_calls(
                        snapshot=snapshot,
                        node=node,
                        live_fn=live_fn,
                        sub_chain=sub_chain,
                        inside_deleted=_inside_deleted_chain,
                        replacements=replacements,
                        caller_files_needing_sink_imports=caller_files_needing_sink_imports,
                        declared_receivers_only=self.declared_receivers_only,
                    )
                caller_prots: list[BoundaryProtection] = []
                node.edge.append_caller_count_protections(node.fqn, calls_here, caller_prots)
                if caller_prots:
                    raise NeedsInput(caller_prots[0].format_reason(), NeededInput.PROOF)
                total_rewritten_calls += calls_here
        except MypyProofRequired:
            if (deferred := _ACTIVE_DEFERRED_MYPY_TARGETS.get()) is not None:
                deferred.add(root_fqn)
            raise

        NeedsInput.fail_if(
            total_rewritten_calls == 0,
            f'{root_fqn} has 0 proved call sites to contract (use delete-unused-declaration instead)',
            NeededInput.PROOF,
        )

        rationale = self.rationale or (
            f'Contract {len(chain_nodes)}-hop indirection chain {root_node.local_qualname} -> {sink_node.edge.target_fqn or sink_node.edge.target_raw}.'
        )
        edits: list[NominalSourceEdit] = []
        net_loc_delta = 0
        net_chars_delta = 0

        deleted_fn_nodes: dict[ast.AST, ast.FunctionDef | ast.AsyncFunctionDef] = {
            fn: fn for fn in live_fns.values()
        }
        for file_path, file_reps in sorted(replacements.items()):
            source_text = snapshot.sources_by_file_path[file_path]
            geometry = SourceTextGeometry(source_text)
            file_parents = snapshot.parsed_module_for_source_path(file_path).fact(ModuleNodeIndex).parents
            pass_emitted_classes: set[ast.ClassDef] = set()
            span_reps: list[SourceTextSpanReplacement] = []
            for ast_node, rep_expr, needs_parens in file_reps:
                if (del_fn := deleted_fn_nodes.get(ast_node)) is not None:
                    start_off, end_off = method_deletion_offsets(geometry, del_fn)
                    match file_parents.get(del_fn):
                        case ast.ClassDef() as enclosing if (
                            enclosing not in pass_emitted_classes
                            and all(stmt in deleted_fn_nodes for stmt in enclosing.body)
                        ):
                            pass_emitted_classes.add(enclosing)
                            suffix_nl = '\n' if source_text[start_off:end_off].endswith('\n') else ''
                            rep_text = f"{' ' * del_fn.col_offset}pass{suffix_nl}"
                        case _:
                            rep_text = ''
                else:
                    assert rep_expr is not None
                    start_off, end_off = geometry.required_node_offsets(ast_node)
                    rep_text = _render_replacement_for_span(
                        rep_expr,
                        needs_parens=needs_parens,
                        source_text=source_text,
                        start_off=start_off,
                        end_off=end_off,
                        file_path=file_path,
                        lineno=ast_node.lineno,
                    )
                old_seg = source_text[start_off:end_off]
                net_loc_delta += rep_text.count('\n') - old_seg.count('\n')
                net_chars_delta += len(rep_text) - len(old_seg)
                span_reps.append(
                    SourceTextSpanReplacement.from_offsets(
                        start_offset=start_off,
                        end_offset=end_off,
                        replacement_source=rep_text,
                    )
                )
            edits.append(
                geometry.nominal_edit(
                    file_path=file_path,
                    replacements=tuple(span_reps),
                    rationale=rationale,
                )
            )

        for consumer_fp in sorted(caller_files_needing_sink_imports):
            imp_edits, imp_loc, imp_chars = _transfer_sink_imports(
                snapshot, sink_node.file_path, sink_node.free_names, consumer_fp
            )
            edits.extend(imp_edits)
            net_loc_delta += imp_loc
            net_chars_delta += imp_chars

        for ext_path, mod_name, fn_name in sorted(imported_func_removals):
            edits.append(
                ModuleImportMutation.remove_names(
                    file_path=ext_path,
                    module_name=mod_name,
                    names=(fn_name,),
                    rationale=rationale,
                )
            )

        for node in chain_nodes:
            live_fn = live_fns[node.fqn]
            already_removed = frozenset(
                fn_name for fp, _mod, fn_name in imported_func_removals if fp == node.file_path
            )
            keep = (
                sink_node.free_names if node.file_path in caller_files_needing_sink_imports else frozenset()
            ) | already_removed
            edits.extend(
                imports_only_read_by(
                    snapshot.module_nodes_by_file_path[node.file_path],
                    node.file_path,
                    live_fn,
                    keep_names=keep,
                )
            )

        if self.require_net_negative and (net_loc_delta >= 0 or net_chars_delta >= 0):
            raise NeedsInput(
                f'contraction of {root_fqn} is not strictly net-negative (net_loc={net_loc_delta:+d}, net_chars={net_chars_delta:+d})',
                NeededInput.OPERATION,
            )

        return tuple(edits)

    @staticmethod
    def _resolve_live_fn(
        snapshot: CodemodSourceSnapshot,
        node: CallableIndirectionNode,
    ) -> ast.FunctionDef | ast.AsyncFunctionDef:
        parsed = snapshot.parsed_module_for_source_path(node.file_path)
        return NeedsInput.require_some(
            node.find_ast_in_module(parsed.module),
            f'{node.local_qualname!r} not found in {node.file_path!r}',
            NeededInput.PROOF,
        )

    @staticmethod
    def _collect_and_rewrite_function_calls(
        *,
        snapshot: CodemodSourceSnapshot,
        snap_cache: _SnapshotIndirectionCache,
        node: CallableIndirectionNode,
        live_fn: ast.FunctionDef | ast.AsyncFunctionDef,
        sub_chain: tuple[CallableIndirectionNode, ...],
        inside_deleted: Callable[[str, int], bool],
        replacements: dict[str, list[tuple[ast.stmt | ast.expr, ast.expr | None, bool]]],
        imported_func_removals: set[tuple[str, str, str]],
        caller_files_needing_sink_imports: set[str],
    ) -> int:
        target_symbol = node.fqn
        calls_rewritten = 0
        for parsed in snap_cache.parsed_by_token.get(node.member_name, ()):
            if parsed.file_path != node.file_path and _has_imported_target_name(
                parsed.module, node.module_name, node.member_name
            ):
                imported_func_removals.add((parsed.file_path, node.module_name, node.member_name))
            name_refs, attr_refs = _collect_symbol_references(
                parsed.module, snap_cache.binding_authority(parsed), target_symbol
            )
            geometry = SourceTextGeometry(snapshot.sources_by_file_path[parsed.file_path])
            parents = parsed.fact(ModuleNodeIndex).parents
            for ref_node in (*name_refs, *attr_refs):
                ref_start, _ = geometry.required_node_offsets(ref_node)
                if inside_deleted(parsed.file_path, ref_start):
                    continue
                parent = parents.get(ref_node)
                if not isinstance(parent, ast.Call) or parent.func is not ref_node:
                    raise NeedsInput(
                        f'{parsed.file_path}:{ref_node.lineno} references `{node.member_name}` outside a direct call',
                        NeededInput.PROOF,
                    )
                _require_awaited_if_async(live_fn, parent, parents, parsed.file_path)
                if not node.returns_value and _value_is_consumed(parent, parents):
                    raise NeedsInput(
                        f'{parsed.file_path}:{parent.lineno} consumes return value of None-returning `{node.member_name}`',
                        NeededInput.PROOF,
                    )
                rewritten_ast = compose_chain_call_expr(sub_chain, parent)
                NeedsInput.fail_if(
                    rewritten_ast is None,
                    f'{parsed.file_path}:{parent.lineno} call to `{node.fqn}` failed exact multi-hop binding proof',
                    NeededInput.PROOF,
                )
                assert rewritten_ast is not None
                outer_parent = parents.get(parent)
                needs_parens = outer_parent is not None and _needs_parentheses(rewritten_ast, outer_parent)
                replacements.setdefault(parsed.file_path, []).append((parent, rewritten_ast, needs_parens))
                caller_files_needing_sink_imports.add(parsed.file_path)
                calls_rewritten += 1
        return calls_rewritten

    @staticmethod
    def _collect_and_rewrite_method_calls(
        *,
        snapshot: CodemodSourceSnapshot,
        node: CallableIndirectionNode,
        live_fn: ast.FunctionDef | ast.AsyncFunctionDef,
        sub_chain: tuple[CallableIndirectionNode, ...],
        inside_deleted: Callable[[str, int], bool],
        replacements: dict[str, list[tuple[ast.stmt | ast.expr, ast.expr | None, bool]]],
        caller_files_needing_sink_imports: set[str],
        declared_receivers_only: bool = False,
    ) -> int:
        cls_name = node.local_qualname.rsplit('.', 1)[0]
        src_cls = ResolvedClassTarget.from_rewrite_target(
            snapshot, SourceRewriteTarget.for_symbol(node.file_path, cls_name)
        )
        is_prop = 'property' in node.decorators
        answered: AnsweredMethod = (
            AnsweredProperty(snapshot, src_cls, live_fn)
            if is_prop
            else AnsweredMethod(snapshot, src_cls, live_fn)
        )
        answered.require_sole_dispatch('collapsing indirection')

        is_classmethod = 'classmethod' in node.decorators

        def _rewrite_use(use: AnsweredUse) -> tuple[ast.expr, bool]:
            parents = snapshot.parsed_module_for_source_path(use.file_path).fact(ModuleNodeIndex).parents
            if not is_prop:
                _require_awaited_if_async(live_fn, use.node, parents, use.file_path)
                if not node.returns_value and _value_is_consumed(use.node, parents):
                    raise NeedsInput(
                        f'{use.where} consumes return value of None-returning `{node.local_qualname}`',
                        NeededInput.PROOF,
                    )
            rewritten_ast = compose_chain_call_expr(
                sub_chain,
                use.node,
                receiver_expr=use.attribute.value,
                class_expr=use.attribute.value if is_classmethod else None,
            )
            NeedsInput.fail_if(
                rewritten_ast is None,
                f'{use.where} call to `{node.local_qualname}` failed exact multi-hop binding proof',
                NeededInput.PROOF,
            )
            assert rewritten_ast is not None
            outer_parent = parents.get(use.node)
            return (rewritten_ast, outer_parent is not None and _needs_parentheses(rewritten_ast, outer_parent))

        allow_mypy = not declared_receivers_only
        uses = tuple(
            answered.answering_calls(
                prevalidate_use=_rewrite_use,
                allow_mypy=allow_mypy,
            )
        )
        _require_no_reflective_lookup(answered, allow_mypy=allow_mypy)
        calls_rewritten = 0
        for use in uses:
            geometry = SourceTextGeometry(snapshot.sources_by_file_path[use.file_path])
            u_start, _ = geometry.required_node_offsets(use.node)
            if inside_deleted(use.file_path, u_start):
                continue
            rewritten_ast, needs_parens = _rewrite_use(use)
            replacements.setdefault(use.file_path, []).append((use.node, rewritten_ast, needs_parens))
            caller_files_needing_sink_imports.add(use.file_path)
            calls_rewritten += 1
        return calls_rewritten


# ---------------------------------------------------------------------------
# Multi-Round Global Indirection Fixpoint Solver (Disjoint Wave Composition)
# ---------------------------------------------------------------------------


REFUSAL_CATEGORY_ORDER: tuple[str, ...] = (
    'refused_non_compressing',
    'refused_unsupported',
    'stale_target',
    'refused_unsound',
)
_NON_COMPRESSING_MARKERS: tuple[str, ...] = (
    'strictly net-negative',
    'exceeds 200 chars',
    'exceeds existing',
    'line length',
    'CostInflation',
    'NonNegativeDelta',
)
_STALE_TARGET_MARKERS: tuple[str, ...] = (
    'not found in',
    'not present in the class index',
    'has 0 direct subclass',
    'has no local direct base',
    'does not directly list',
    'not a recognized indirection node',
    'already collapsed',
)
_UNSOUND_ERROR_TYPES: frozenset[str] = frozenset({
    'MypyProofRequired',
    'CodemodLexicalScopeError',
    'CodemodPlanPreflightError',
})
_UNSOUND_MARKERS: tuple[str, ...] = (
    'is protected:',
    'dynamic string-entrypoint',
    'escapes',
    'import cycle',
    'circular import',
    'architecture guard',
    'reflective lookup',
    '__init_subclass__',
    'metaclass',
    'StoredRecords',
    'dynamically subclasses',
    'shadows',
    'MRO',
    'binds ',
    'declares ',
    'without await',
    'None-returning',
    'outside a direct call',
    'identity',
    'cannot fold',
    'cannot be collapsed',
    'could break',
    'collision',
    'conflict',
)


def classify_indirection_refusal(error_type: str, error: str) -> str:
    """Map a solver refusal onto the exact 4-category refusal taxonomy."""
    if error_type == 'NonNegativeDelta' or any(m in error for m in _NON_COMPRESSING_MARKERS):
        return 'refused_non_compressing'
    if any(m in error for m in _STALE_TARGET_MARKERS):
        return 'stale_target'
    if error_type in _UNSOUND_ERROR_TYPES or any(m in error for m in _UNSOUND_MARKERS):
        return 'refused_unsound'
    return 'refused_unsupported'


@dataclass(frozen=True, slots=True)
class IndirectionRefusalRecord:
    target_fqn: str
    verb: str
    category: str
    error_type: str
    error: str

    @classmethod
    def from_error(cls, target_fqn: str, verb: str, error_type: str, error: str) -> IndirectionRefusalRecord:
        return cls(
            target_fqn=target_fqn,
            verb=verb,
            category=classify_indirection_refusal(error_type, error),
            error_type=error_type,
            error=error,
        )


@dataclass(frozen=True, slots=True)
class _SolverCandidate:
    verb: str
    fqn: str
    decl_file: str
    decl_classes: frozenset[str]
    operation: RefactorRecipeOperation

    @classmethod
    def from_chain(cls, chain: ContractibleChain, *, declared_receivers_only: bool) -> _SolverCandidate:
        return cls(
            verb='collapse-indirection',
            fqn=chain.root.fqn,
            decl_file=chain.root.file_path,
            decl_classes=chain.root.declaring_class_symbols(),
            operation=collapse_indirection_chain_operation(
                chain.root.file_path,
                chain.root.local_qualname,
                follow_chain=True,
                require_net_negative=True,
                declared_receivers_only=declared_receivers_only,
            ),
        )


@dataclass(frozen=True, slots=True)
class ProvedIndirectionStage:
    """Pairs one committed wave's proved operations with its single simulation stage report."""

    operations: tuple[RefactorRecipeOperation, ...]
    stage_report: CodemodPlanSequenceStageReport


@dataclass(frozen=True, kw_only=True)
class BudgetedSnapshotOutcome:
    """Shared active-snapshot and wall-time budget state across multi-wave codemod outcomes."""

    active_snapshot: CodemodSourceSnapshot
    budget_exhausted: bool = False
    remaining_step_count: int = 0


@dataclass(frozen=True, kw_only=True)
class IndirectionFixpointResult(BudgetedSnapshotOutcome):
    """Self-contained outcome of multi-round in-memory indirection contraction."""

    initial_snapshot: CodemodSourceSnapshot
    stages: tuple[ProvedIndirectionStage, ...]
    refusals: tuple[IndirectionRefusalRecord, ...]
    rounds_executed: int

    def proved_operations_tuple(self) -> tuple[RefactorRecipeOperation, ...]:
        return tuple(op for s in self.stages for op in s.operations)

    def materialize_simulation(
        self,
        *,
        check_cycles: bool = True,
    ) -> tuple[tuple[RefactorRecipeOperation, ...], CodemodPlanSequence, CodemodPlanSequenceSimulation]:
        ops = self.proved_operations_tuple()
        reports = tuple(s.stage_report for s in self.stages)
        seq = CodemodPlanSequence.from_operations(ops)
        sim = seq.materialize_proved_stages(
            stage_reports=reports,
            base_snapshot=self.initial_snapshot,
            final_snapshot=self.active_snapshot,
            check_cycles=check_cycles,
        )
        return (ops, sim.sequence, sim)

    @property
    def deleted_file_paths(self) -> frozenset[str]:
        before = set(self.initial_snapshot.sources_by_file_path.keys())
        after = set(self.active_snapshot.sources_by_file_path.keys())
        return frozenset(before - after)

    @property
    def changed_file_paths(self) -> frozenset[str]:
        before = self.initial_snapshot.sources_by_file_path
        after = self.active_snapshot.sources_by_file_path
        return frozenset(fp for fp, src in after.items() if before.get(fp) != src)

    @property
    def net_loc_delta(self) -> int:
        loc, _, _ = _snapshot_diff_deltas(
            self.initial_snapshot, self.active_snapshot, self.changed_file_paths, self.deleted_file_paths
        )
        return loc

    @property
    def net_chars_delta(self) -> int:
        _, chars, _ = _snapshot_diff_deltas(
            self.initial_snapshot, self.active_snapshot, self.changed_file_paths, self.deleted_file_paths
        )
        return chars

    @property
    def net_classes_delta(self) -> int:
        _, _, classes = _snapshot_diff_deltas(
            self.initial_snapshot, self.active_snapshot, self.changed_file_paths, self.deleted_file_paths
        )
        return classes

    def refusal_counts(self) -> dict[str, int]:
        counts = {cat: 0 for cat in REFUSAL_CATEGORY_ORDER}
        for rec in self.refusals:
            counts[rec.category] = counts.get(rec.category, 0) + 1
        return counts

    def format_summary(self) -> str:
        rc = self.refusal_counts()
        return (
            f'rounds={self.rounds_executed} waves={len(self.stages)} '
            f'proved={len(self.proved_operations_tuple())} '
            f'classes_delta={self.net_classes_delta:+d} '
            f'net_loc={self.net_loc_delta:+d} net_chars={self.net_chars_delta:+d} '
            f'refused_non_compressing={rc["refused_non_compressing"]} '
            f'refused_unsupported={rc["refused_unsupported"]} '
            f'stale_target={rc["stale_target"]} '
            f'refused_unsound={rc["refused_unsound"]}'
        )


def _preflight_import_cycle_error(
    active: CodemodSourceSnapshot,
    preflight: CodemodPlanDocumentPreflight,
) -> str | None:
    """Fast O(1) top-level import-cycle pre-screen before adding a preflight to a disjoint wave."""
    graph = active.module_import_graph
    known = graph.known_module_names
    for pe in preflight.required_edit_batch.physical_edits:
        top_lines = [
            ln.rstrip('\r\n')
            for ln in pe.replacement_lines
            if ln and not ln[0].isspace() and (ln.startswith('from ') or ln.startswith('import '))
        ]
        if not top_lines:
            continue
        src_file = graph.source_file_for_path(pe.file_path)
        if src_file is None:
            continue
        try:
            imp_mod = ast.parse('\n'.join(top_lines))
        except SyntaxError:
            continue
        importer = src_file.module_name
        identity = src_file.module_path_identity
        for stmt in imp_mod.body:
            targets: list[str] = []
            match stmt:
                case ast.Import(names=aliases):
                    targets.extend(a.name for a in aliases)
                case ast.ImportFrom(module=mod_name, level=lvl, names=aliases):
                    resolved = identity.resolve_import_from_module(imported_module=mod_name, level=lvl)
                    if resolved is not None:
                        for a in aliases:
                            sub = f'{resolved}.{a.name}' if a.name != '*' else ''
                            targets.append(sub if sub and sub in known else resolved)
            for tgt in targets:
                if tgt in known and (back := graph.reaching_back(importer, tgt)) is not None:
                    return (
                        f'adding top-level import `{tgt}` in `{importer}` '
                        f'would create an import cycle via `{back}`'
                    )
    return None


def _try_preflight_candidate(
    active: CodemodSourceSnapshot,
    candidate: _SolverCandidate,
) -> tuple[CodemodPlanDocumentPreflight | None, IndirectionRefusalRecord | None]:
    doc = CodemodPlanSequence.from_operations((candidate.operation,)).documents[0]
    try:
        preflight = doc.preflight(active)
        preflight.report.require_clean()
    except _PREFLIGHT_REFUSAL_ERRORS as exc:
        return (
            None,
            IndirectionRefusalRecord.from_error(candidate.fqn, candidate.verb, type(exc).__name__, str(exc)),
        )
    if (cycle_err := _preflight_import_cycle_error(active, preflight)) is not None:
        return (
            None,
            IndirectionRefusalRecord.from_error(candidate.fqn, candidate.verb, 'ImportCycle', cycle_err),
        )
    return (preflight, None)


def _try_commit_wave(
    preflights: Sequence[CodemodPlanDocumentPreflight],
    before: CodemodSourceSnapshot,
) -> tuple[
    tuple[CodemodSourceSnapshot, CodemodPlanSequenceStageReport, set[str], set[str]] | None,
    Exception | None,
]:
    try:
        composed = (
            preflights[0]
            if len(preflights) == 1
            else CodemodPlanDocumentPreflight.compose_disjoint(list(preflights))
        )
        stage = composed.simulate()
        stage.preflight_report.require_clean()
        if not stage.is_clean:
            violations = stage.architecture_guard_report.violations
            raise ValueError(str(violations[0]) if violations else 'architecture guard failed')
        after = stage.required_after_snapshot
        after.module_import_graph.require_no_newly_introduced_cycles(
            before.module_import_graph,
            changed_file_paths=stage.simulation.rewritten_sources,
        )
        report = CodemodPlanSequence._stage_report(stage, before, after)
        stage_changed = set(stage.simulation.rewritten_sources.keys())
        stage_deleted = set(stage.simulation.deleted_file_paths)
        return ((after, report, stage_changed, stage_deleted), None)
    except _PREFLIGHT_REFUSAL_ERRORS as exc:
        return (None, exc)


def _should_defer_module_relay(
    relay_file: str,
    changed_paths: set[str],
    has_callable_candidates: bool,
) -> bool:
    if not changed_paths or not has_callable_candidates:
        return False
    return relay_file not in changed_paths


_HIERARCHY_HOP_OP_FACTORIES: Mapping[str, Callable[[SourceRewriteTarget], RefactorRecipeOperation]] = {
    'delete-unused-declaration': lambda target: DeleteUnusedDeclarationOperation(target=target),
    'collapse-phantom-abc': lambda target: CollapseProtocolOperation(target=target),
    'collapse-mixin': lambda target: CollapseSingleConsumerMixinOperation(target=target),
    'collapse-field-subset-mixin': lambda target: CollapseFieldSubsetMixinOperation(target=target),
    'collapse-namespace-class': lambda target: CollapseNamespaceClassOperation(target=target),
    'collapse-single-caller-wrapper': lambda target: CollapseSingleCallerWrapperOperation(target=target),
    'collapse-sole-subclass': lambda target: CollapseSoleSubclassOperation(target=target),
}
_DEFERRED_HEAVY_VERBS: frozenset[str] = frozenset({'collapse-sole-subclass'})


@dataclass(slots=True)
class _IndirectionFixpointSession:
    """Mutable in-memory state for one multi-round fixpoint solve (eliminates nested nonlocal closures)."""

    state: BudgetedSnapshotOutcome
    active_index: RepositoryQueryIndex
    primary_root: Path
    subtrees: Sequence[str]
    max_rounds: int
    limit: int
    include_cascade: bool
    delegation_only: bool
    fast_only: bool
    deadline: float | None
    wave_callback: Callable[[str], None] | None
    proved_stages: list[ProvedIndirectionStage] = field(default_factory=list)
    refusals: list[IndirectionRefusalRecord] = field(default_factory=list)
    changed_paths: set[str] = field(default_factory=set)
    deleted_paths: set[str] = field(default_factory=set)
    attempted: set[tuple[str, str]] = field(default_factory=set)
    module_context_cache: dict[str, tuple[str, _ParsedModuleContext]] = field(default_factory=dict)
    pending_index_changed: set[str] = field(default_factory=set)
    pending_index_deleted: set[str] = field(default_factory=set)
    rounds_executed: int = 0
    wave_counter: int = 0

    def _budget_hit(self) -> bool:
        return self.deadline is not None and monotonic() >= self.deadline

    def _sync_active_index(self) -> None:
        if not self.pending_index_changed and not self.pending_index_deleted:
            return
        self.active_index = _snapshot_query_index(
            self.state.active_snapshot,
            self.primary_root,
            base_index=self.active_index,
            changed_paths=set(self.pending_index_changed),
            deleted_paths=set(self.pending_index_deleted),
            include_tests=False,
        )
        self.pending_index_changed.clear()
        self.pending_index_deleted.clear()
        _ACTIVE_SOLVER_QUERY_INDEX.set(self.active_index)

    def _analyze_active(self, *, include_callable_chains: bool = True) -> IndirectionGraphReport:
        self._sync_active_index()
        active_snap = self.state.active_snapshot
        parsed_by_path = {pm.file_path: pm for pm in active_snap.parsed_modules}
        report = IndirectionGraph.analyze(
            self.active_index,
            subtrees=self.subtrees,
            sources_by_file_path=active_snap.sources_by_file_path,
            parsed_modules_by_path=parsed_by_path,
            module_context_cache=self.module_context_cache,
            include_callable_chains=include_callable_chains,
        )
        _ACTIVE_SOLVER_REPORT.set(report)
        return report

    def _apply_committed_wave(
        self,
        entries: Sequence[tuple[_SolverCandidate, CodemodPlanDocumentPreflight]],
        committed: tuple[CodemodSourceSnapshot, CodemodPlanSequenceStageReport, set[str], set[str]],
        mutated_changed: set[str],
        mutated_deleted: set[str],
        deleted_class_fqns: set[str],
    ) -> tuple[int, int]:
        after, stage_report, stage_changed, stage_deleted = committed
        _, _, step_classes = _snapshot_diff_deltas(
            self.state.active_snapshot, after, stage_changed, stage_deleted
        )
        self.state = replace(self.state, active_snapshot=after)
        _ACTIVE_SOLVER_REPORT.set(None)
        self.pending_index_changed.update(stage_changed)
        self.pending_index_deleted.update(stage_deleted)
        self.pending_index_changed.difference_update(self.pending_index_deleted)
        for cand, _pf in entries:
            if cand.verb not in {'collapse-indirection', 'inline-thin-module'}:
                deleted_class_fqns.add(cand.fqn)
        self.proved_stages.append(
            ProvedIndirectionStage(
                operations=tuple(cand.operation for cand, _pf in entries),
                stage_report=stage_report,
            )
        )
        self.changed_paths.update(stage_changed)
        self.deleted_paths.update(stage_deleted)
        self.changed_paths.difference_update(self.deleted_paths)
        mutated_changed.update(stage_changed)
        mutated_deleted.update(stage_deleted)
        return (len(entries), step_classes)

    def _filter_valid_subset(
        self,
        group: Sequence[tuple[_SolverCandidate, CodemodPlanDocumentPreflight]],
        bisect_counter: list[int],
    ) -> tuple[
        list[tuple[_SolverCandidate, CodemodPlanDocumentPreflight]],
        tuple[CodemodSourceSnapshot, CodemodPlanSequenceStageReport, set[str], set[str]] | None,
    ]:
        if not group:
            return ([], None)
        if self._budget_hit():
            self.state = replace(self.state, budget_exhausted=True)
            return ([], None)
        committed, err = _try_commit_wave([pf for _cand, pf in group], self.state.active_snapshot)
        if committed is not None:
            after, _stage_report, stage_changed, stage_deleted = committed
            step_loc, step_chars, step_classes = _snapshot_diff_deltas(
                self.state.active_snapshot, after, stage_changed, stage_deleted
            )
            is_compressing = (step_loc < 0 and step_chars < 0) or (
                step_classes < 0 and step_loc <= 0 and step_chars < 0
            )
            if is_compressing:
                return (list(group), committed)
            if len(group) == 1:
                cand0 = group[0][0]
                self.refusals.append(
                    IndirectionRefusalRecord.from_error(
                        cand0.fqn,
                        cand0.verb,
                        'NonNegativeDelta',
                        f'simulated delta classes={step_classes:+d}, net_loc={step_loc:+d}, net_chars={step_chars:+d}',
                    )
                )
                return ([], None)
        elif len(group) == 1:
            cand0 = group[0][0]
            self.refusals.append(
                IndirectionRefusalRecord.from_error(cand0.fqn, cand0.verb, type(err).__name__, str(err))
            )
            return ([], None)
        bisect_counter[0] += 1
        mid = len(group) // 2
        left_ok, left_commit = self._filter_valid_subset(group[:mid], bisect_counter)
        if self._budget_hit():
            self.state = replace(self.state, budget_exhausted=True)
            for cand, _pf in group[mid:]:
                self.attempted.discard((cand.verb, cand.fqn))
            return (left_ok, left_commit)
        right_ok, right_commit = self._filter_valid_subset(group[mid:], bisect_counter)
        if not left_ok:
            return (right_ok, right_commit)
        if not right_ok:
            return (left_ok, left_commit)
        return ([*left_ok, *right_ok], None)

    def _commit_wave_entries(
        self,
        entries: Sequence[tuple[_SolverCandidate, CodemodPlanDocumentPreflight]],
        mutated_changed: set[str],
        mutated_deleted: set[str],
        deleted_class_fqns: set[str],
    ) -> tuple[int, int, int]:
        """Bisect failing disjoint preflights purely against the warm ``active`` snapshot.

        Zero snapshot mutations or re-preflights occur during bisection, eliminating
        repeated cold ``overlap_class_index`` rebuilds per bisect step.
        """
        if not entries:
            return (0, 0, 0)
        bisect_counter = [0]
        kept, cached_commit = self._filter_valid_subset(entries, bisect_counter)
        if not kept:
            return (0, 0, bisect_counter[0])
        if cached_commit is not None:
            proved_n, cls_delta = self._apply_committed_wave(
                kept, cached_commit, mutated_changed, mutated_deleted, deleted_class_fqns
            )
            return (proved_n, cls_delta, bisect_counter[0])
        # Always attempt one final combined commit of already-verified ``kept`` ops even if budget just hit.
        final_commit, _final_err = _try_commit_wave([pf for _cand, pf in kept], self.state.active_snapshot)
        if final_commit is not None:
            proved_n, cls_delta = self._apply_committed_wave(
                kept, final_commit, mutated_changed, mutated_deleted, deleted_class_fqns
            )
            return (proved_n, cls_delta, bisect_counter[0])
        mid = max(len(kept) // 2, 1)
        left_kept = kept[:mid]
        for cand, _pf in kept[mid:]:
            self.attempted.discard((cand.verb, cand.fqn))
        left_commit, _left_err = _try_commit_wave(
            [pf for _cand, pf in left_kept], self.state.active_snapshot
        )
        if left_commit is not None:
            proved_n, cls_delta = self._apply_committed_wave(
                left_kept, left_commit, mutated_changed, mutated_deleted, deleted_class_fqns
            )
            return (proved_n, cls_delta, bisect_counter[0] + 1)
        for cand, _pf in left_kept:
            self.attempted.discard((cand.verb, cand.fqn))
        return (0, 0, bisect_counter[0] + 1)

    def _execute_phase_candidates(
        self,
        phase_candidates: Sequence[_SolverCandidate],
        *,
        round_idx: int,
        deferred_mypy_roots: set[str],
        collect_mypy_deferrals: bool,
        mutated_changed: set[str],
        mutated_deleted: set[str],
    ) -> int:
        total_proved = 0
        deleted_class_fqns: set[str] = set()
        while True:
            pending = [
                c for c in phase_candidates
                if (c.verb, c.fqn) not in self.attempted and c.decl_classes.isdisjoint(deleted_class_fqns)
            ]
            if not pending:
                self.state = replace(self.state, remaining_step_count=0)
                break
            if self._budget_hit():
                self.state = replace(self.state, budget_exhausted=True, remaining_step_count=len(pending))
                break

            wave_entries: list[tuple[_SolverCandidate, CodemodPlanDocumentPreflight]] = []
            wave_verb: str | None = None
            wave_structural: set[str] = set()
            wave_edits_by_file: dict[str, list[PhysicalSourceEdit]] = defaultdict(list)
            wave_touched_classes: set[str] = set()
            wave_mro: set[str] = set()
            t_pre = monotonic()
            refused_before = len(self.refusals)

            _ACTIVE_DEFERRED_MYPY_TARGETS.set(deferred_mypy_roots if collect_mypy_deferrals else None)
            try:
                for idx, cand in enumerate(pending):
                    if self._budget_hit():
                        self.state = replace(
                            self.state, budget_exhausted=True, remaining_step_count=len(pending) - idx
                        )
                        break
                    if wave_verb is not None and cand.verb != wave_verb:
                        self.state = replace(self.state, remaining_step_count=len(pending) - idx)
                        break
                    if len(wave_entries) >= _MAX_WAVE_BATCH_SIZE:
                        self.state = replace(self.state, remaining_step_count=len(pending) - idx)
                        break
                    if cand.decl_file in wave_structural or not cand.decl_classes.isdisjoint(wave_mro):
                        continue
                    if cand.verb == 'collapse-indirection':
                        if self.pending_index_changed or self.pending_index_deleted:
                            self._sync_active_index()
                        if _ACTIVE_SOLVER_REPORT.get() is None:
                            self._analyze_active()
                    self.attempted.add((cand.verb, cand.fqn))
                    preflight, refusal_rec = _try_preflight_candidate(self.state.active_snapshot, cand)
                    if refusal_rec is not None or preflight is None:
                        if cand.fqn in deferred_mypy_roots:
                            self.attempted.discard((cand.verb, cand.fqn))
                        elif refusal_rec is not None:
                            self.refusals.append(refusal_rec)
                        continue
                    if wave_entries and not preflight.can_compose_with(
                        wave_structural, wave_edits_by_file, wave_touched_classes, wave_mro
                    ):
                        self.attempted.discard((cand.verb, cand.fqn))
                        continue
                    if wave_verb is None:
                        wave_verb = cand.verb
                    wave_entries.append((cand, preflight))
                    wave_structural.update(preflight.structural_file_paths)
                    for pe in preflight.required_edit_batch.physical_edits:
                        wave_edits_by_file[pe.file_path].append(pe)
                    wave_touched_classes.update(preflight.touched_class_symbols)
                    wave_mro.update(preflight.affected_mro_symbols)
            finally:
                _ACTIVE_DEFERRED_MYPY_TARGETS.set(None)

            pre_s = monotonic() - t_pre
            if not wave_entries:
                if self.wave_callback is not None:
                    self.wave_callback(
                        f'R{round_idx} preflight-only: ready=0 refused=+{len(self.refusals) - refused_before} '
                        f'preflight={pre_s:.2f}s'
                    )
                break
            self.wave_counter += 1
            phase_changed: set[str] = set()
            phase_deleted: set[str] = set()
            t_com = monotonic()
            proved_here, cls_delta, bisects = self._commit_wave_entries(
                wave_entries, phase_changed, phase_deleted, deleted_class_fqns
            )
            com_s = monotonic() - t_com
            if self.wave_callback is not None:
                self.wave_callback(
                    f'R{round_idx} W{self.wave_counter} [{wave_verb}]: batch={len(wave_entries)} '
                    f'proved={proved_here} classes={cls_delta:+d} bisects={bisects} '
                    f'refused=+{len(self.refusals) - refused_before} '
                    f'preflight={pre_s:.2f}s commit={com_s:.2f}s'
                )
            if proved_here > 0:
                total_proved += proved_here
                mutated_changed.update(phase_changed)
                mutated_deleted.update(phase_deleted)
            if self.state.budget_exhausted:
                break
        return total_proved

    def _build_round_candidates(
        self,
        report: IndirectionGraphReport,
        *,
        fast_class_only: bool = False,
    ) -> list[_SolverCandidate]:
        candidates: list[_SolverCandidate] = []
        if self.include_cascade and not self.delegation_only:
            hop_limit = self.limit if self.limit > 0 else 0
            hops_added = 0
            seen_cand_keys: set[tuple[str, str]] = set()
            for hop in report.hierarchy_hops:
                if fast_class_only and hop.codemod_verb in _DEFERRED_HEAVY_VERBS:
                    continue
                if hop_limit > 0 and hops_added >= hop_limit:
                    break
                key = (hop.codemod_verb, hop.source_fqn)
                if key in self.attempted or key in seen_cand_keys:
                    continue
                seen_cand_keys.add(key)
                factory = _HIERARCHY_HOP_OP_FACTORIES.get(
                    hop.codemod_verb, _HIERARCHY_HOP_OP_FACTORIES['collapse-mixin']
                )
                op = factory(SourceRewriteTarget.for_symbol(hop.file_path, hop.local_qualname))
                decl_set = (
                    frozenset((hop.source_fqn, hop.target_fqn))
                    if hop.target_fqn
                    else frozenset((hop.source_fqn,))
                )
                candidates.append(
                    _SolverCandidate(
                        verb=hop.codemod_verb,
                        fqn=hop.source_fqn,
                        decl_file=hop.file_path,
                        decl_classes=decl_set,
                        operation=op,
                    )
                )
                hops_added += 1
            if fast_class_only:
                return candidates
            for facade in report.delegate_facades:
                key = ('collapse-single-caller-wrapper', facade.class_fqn)
                if key in self.attempted or key in seen_cand_keys:
                    continue
                seen_cand_keys.add(key)
                candidates.append(
                    _SolverCandidate(
                        verb='collapse-single-caller-wrapper',
                        fqn=facade.class_fqn,
                        decl_file=facade.file_path,
                        decl_classes=frozenset((facade.class_fqn,)),
                        operation=CollapseSingleCallerWrapperOperation(
                            target=SourceRewriteTarget.for_symbol(facade.file_path, facade.local_qualname)
                        ),
                    )
                )
        elif fast_class_only:
            return candidates

        chains_added = 0
        for chain in report.contractible_chains:
            if self.delegation_only and not any(n.edge.matches_delegation_filter() for n in chain.nodes):
                continue
            key = ('collapse-indirection', chain.root.fqn)
            if key in self.attempted:
                continue
            candidates.append(_SolverCandidate.from_chain(chain, declared_receivers_only=True))
            chains_added += 1
            if self.limit > 0 and chains_added >= self.limit:
                break

        if self.include_cascade and not self.delegation_only:
            relays_added = 0
            relay_limit = self.limit if self.limit > 0 else 0
            for relay in report.module_relays:
                if relay_limit > 0 and relays_added >= relay_limit:
                    break
                if _should_defer_module_relay(relay.file_path, self.changed_paths, bool(candidates)):
                    continue
                key = ('inline-thin-module', relay.source_fqn)
                if key in self.attempted:
                    continue
                candidates.append(
                    _SolverCandidate(
                        verb='inline-thin-module',
                        fqn=relay.source_fqn,
                        decl_file=relay.file_path,
                        decl_classes=frozenset(),
                        operation=InlineThinModuleOperation(
                            target=SourceRewriteTarget(file_path=relay.file_path),
                            destination_path=relay.dest_file_path,
                        ),
                    )
                )
                relays_added += 1
        return candidates

    def run(self, initial_snapshot: CodemodSourceSnapshot) -> IndirectionFixpointResult:
        for round_idx in range(1, max(self.max_rounds, 1) + 1):
            if self._budget_hit():
                self.state = replace(self.state, budget_exhausted=True)
                break
            round_changed: set[str] = set()
            round_deleted: set[str] = set()
            round_proved = 0
            if self.include_cascade and not self.delegation_only:
                # Drain fast 0-bisect class-deleting cascades (dead classes, phantom ABCs/Protocols,
                # single-consumer mixins, namespace classes, single-caller & delegating wrappers)
                # to fixpoint BEFORE running slow call-binding-reproved verbs (`collapse-sole-subclass`).
                for _fast_pass in range(max(self.max_rounds, 6)):
                    if self._budget_hit():
                        self.state = replace(self.state, budget_exhausted=True)
                        break
                    fast_report = self._analyze_active(include_callable_chains=False)
                    fast_candidates = self._build_round_candidates(fast_report, fast_class_only=True)
                    if not fast_candidates:
                        break
                    fast_proved = self._execute_phase_candidates(
                        fast_candidates,
                        round_idx=round_idx,
                        deferred_mypy_roots=set(),
                        collect_mypy_deferrals=False,
                        mutated_changed=round_changed,
                        mutated_deleted=round_deleted,
                    )
                    round_proved += fast_proved
                    if fast_proved == 0 or self.state.budget_exhausted:
                        break
            if not self.state.budget_exhausted:
                report = self._analyze_active(include_callable_chains=True)
                candidates = self._build_round_candidates(report, fast_class_only=False)
                deferred_mypy_roots: set[str] = set()
                if candidates:
                    deferred_proved = self._execute_phase_candidates(
                        candidates,
                        round_idx=round_idx,
                        deferred_mypy_roots=deferred_mypy_roots,
                        collect_mypy_deferrals=not self.fast_only,
                        mutated_changed=round_changed,
                        mutated_deleted=round_deleted,
                    )
                    round_proved += deferred_proved
                if deferred_mypy_roots and not self.state.budget_exhausted:
                    phase2_report = self._analyze_active(include_callable_chains=True) if round_proved > 0 else report
                    mypy_candidates = [
                        _SolverCandidate.from_chain(chain, declared_receivers_only=False)
                        for chain in phase2_report.contractible_chains
                        if chain.root.fqn in deferred_mypy_roots
                        and ('collapse-indirection', chain.root.fqn) not in self.attempted
                    ]
                    round_proved += self._execute_phase_candidates(
                        mypy_candidates,
                        round_idx=round_idx,
                        deferred_mypy_roots=set(),
                        collect_mypy_deferrals=False,
                        mutated_changed=round_changed,
                        mutated_deleted=round_deleted,
                    )
            if round_proved == 0:
                break
            self.rounds_executed += 1
            if self.state.budget_exhausted:
                break
        return IndirectionFixpointResult(
            initial_snapshot=initial_snapshot,
            active_snapshot=self.state.active_snapshot,
            stages=tuple(self.proved_stages),
            refusals=tuple(self.refusals),
            rounds_executed=self.rounds_executed,
            budget_exhausted=self.state.budget_exhausted,
            remaining_step_count=self.state.remaining_step_count,
        )


class IndirectionFixpointSolver:
    """Iterates global indirection contraction to fixpoint in memory.

    Composes ``CollapseIndirectionChainOperation`` (callable/attr/delegation
    contraction) with existing proved hierarchy/module operations
    (``CollapseSingleConsumerMixinOperation``, ``CollapseProtocolOperation``,
    ``CollapseNamespaceClassOperation``, ``CollapseSingleCallerWrapperOperation``,
    ``CollapseSoleSubclassOperation``, ``InlineThinModuleOperation``) in disjoint
    waves via ``CodemodPlanDocumentPreflight.compose_disjoint`` so zero C3/super/module
    proofs are duplicated and snapshot rebuilds happen once per wave.
    """

    @classmethod
    @ScanCache.scope()
    def solve(
        cls,
        snapshot: CodemodSourceSnapshot,
        *,
        primary_root: Path,
        subtrees: Sequence[str] = (),
        max_rounds: int = 4,
        limit: int = 40,
        include_cascade: bool = True,
        delegation_only: bool = False,
        fast_only: bool = False,
        max_seconds: float | None = None,
        wave_callback: Callable[[str], None] | None = None,
    ) -> IndirectionFixpointResult:
        active_index = _snapshot_query_index(snapshot, primary_root, include_tests=False)
        deadline = monotonic() + max_seconds if max_seconds is not None and max_seconds > 0 else None
        session = _IndirectionFixpointSession(
            state=BudgetedSnapshotOutcome(active_snapshot=snapshot),
            active_index=active_index,
            primary_root=primary_root,
            subtrees=subtrees,
            max_rounds=max_rounds,
            limit=limit,
            include_cascade=include_cascade,
            delegation_only=delegation_only,
            fast_only=fast_only,
            deadline=deadline,
            wave_callback=wave_callback,
        )
        index_token = _ACTIVE_SOLVER_QUERY_INDEX.set(active_index)
        report_token = _ACTIVE_SOLVER_REPORT.set(None)
        deferred_token = _ACTIVE_DEFERRED_MYPY_TARGETS.set(None)
        try:
            return session.run(snapshot)
        finally:
            _ACTIVE_DEFERRED_MYPY_TARGETS.reset(deferred_token)
            _ACTIVE_SOLVER_REPORT.reset(report_token)
            _ACTIVE_SOLVER_QUERY_INDEX.reset(index_token)


def _count_snapshot_classes(snapshot: CodemodSourceSnapshot, file_path: str) -> int:
    if file_path not in snapshot.sources_by_file_path:
        return 0
    parsed = snapshot.parsed_module_for_source_path(file_path)
    return sum(1 for node in fast_ast_nodes(parsed.module) if isinstance(node, ast.ClassDef))


def _snapshot_diff_deltas(
    before: CodemodSourceSnapshot,
    after: CodemodSourceSnapshot,
    changed_paths: set[str] | frozenset[str],
    deleted_paths: set[str] | frozenset[str],
) -> tuple[int, int, int]:
    net_loc = 0
    net_chars = 0
    net_classes = 0
    for fp in sorted(changed_paths):
        old_src = before.sources_by_file_path.get(fp, '')
        new_src = after.sources_by_file_path.get(fp, '')
        net_loc += new_src.count('\n') - old_src.count('\n')
        net_chars += len(new_src) - len(old_src)
        net_classes += _count_snapshot_classes(after, fp) - _count_snapshot_classes(before, fp)
    for fp in sorted(deleted_paths):
        old_src = before.sources_by_file_path.get(fp, '')
        net_loc -= old_src.count('\n')
        net_chars -= len(old_src)
        net_classes -= _count_snapshot_classes(before, fp)
    return (net_loc, net_chars, net_classes)


def collapse_indirection_chain_operation(
    target_file: str | Path,
    qualname: str,
    *,
    follow_chain: bool = True,
    require_net_negative: bool = True,
    declared_receivers_only: bool = False,
    rationale: str = '',
) -> CollapseIndirectionChainOperation:
    resolved = Path(target_file).resolve().as_posix()
    return CollapseIndirectionChainOperation(
        target=SourceRewriteTarget.for_symbol(resolved, qualname),
        follow_chain=follow_chain,
        require_net_negative=require_net_negative,
        declared_receivers_only=declared_receivers_only,
        rationale=rationale,
    )


def iter_contractible_chain_operations(
    index: RepositoryQueryIndex,
    *,
    subtrees: Sequence[str] = (),
    limit: int = 0,
) -> Iterator[CollapseIndirectionChainOperation]:
    report = IndirectionGraph.analyze(index, subtrees=subtrees)
    for count, chain in enumerate(report.contractible_chains, start=1):
        yield collapse_indirection_chain_operation(
            chain.root.file_path,
            chain.root.local_qualname,
            follow_chain=True,
            require_net_negative=True,
        )
        if limit > 0 and count >= limit:
            break
