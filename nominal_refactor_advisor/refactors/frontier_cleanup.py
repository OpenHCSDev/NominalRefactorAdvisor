from __future__ import annotations
import abc
import ast
import re
import textwrap
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from nominal_refactor_advisor.ast_projection import ExpressionReference
from nominal_refactor_advisor.ast_tools import is_docstring_statement
from nominal_refactor_advisor.codemod_imports import ModuleImportMutation, ModuleImportScope
from nominal_refactor_advisor.class_index import PER_CLASS_NAMES, ClassBodyModuleScope, CompactClassFamilyIndex, CompactModuleClassProjection, reads_class_cell_or_private_name
from nominal_refactor_advisor.codemod_module_declarations import ModuleSymbolTable
from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_selection_context import ResolvedClassTarget
from nominal_refactor_advisor.codemod_source_edits import Include, NominalSourceEdit, SourceNodeSpan, SourceSpanEdit, SourceTextGeometry, SourceTextSpanReplacement
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.refactors.import_pruning import prune_unused_imports_for_removed_nodes
from nominal_refactor_advisor.refactors.severed_cooperative_super import _classify_method_body_default, _find_method_on_class, _is_abstract_method
from nominal_refactor_advisor.semantic_match import constant_str, is_none_constant, as_ast, is_ast, is_load_context, iter_ast_nodes, name_id, single_ast
from nominal_refactor_advisor.source_identity import PythonSourcePathPolicy

_IMPORT_ERROR_NAMES: frozenset[str] = frozenset({'ImportError', 'ModuleNotFoundError'})
_REFLECTION_CALL_NAMES: frozenset[str] = frozenset({'getattr', 'hasattr', 'setattr', 'delattr'})
_OWN_RECEIVER_NAMES: frozenset[str] = frozenset({'self', 'cls'})
_IMPURE_ARG_NODES = (ast.Call, ast.Await, ast.Yield, ast.YieldFrom, ast.NamedExpr, ast.Lambda)

def _find_duplicate_class_pair(body: Sequence[ast.stmt], shadowed_line: int, live_line: int) -> tuple[Sequence[ast.stmt], int, ast.ClassDef, int, ast.ClassDef] | None:
    first: tuple[int, ast.ClassDef] | None = None
    second: tuple[int, ast.ClassDef] | None = None
    for idx, stmt in enumerate(body):
        if not isinstance(stmt, ast.ClassDef): continue
        if stmt.lineno == shadowed_line: first = (idx, stmt)
        elif stmt.lineno == live_line: second = (idx, stmt)
        if (nested := _find_duplicate_class_pair(stmt.body, shadowed_line, live_line)) is not None: return nested
    return None if first is None or second is None or first[0] >= second[0] or (first[1].name != second[1].name) else (body, first[0], first[1], second[0], second[1])

def _statement_deletion_edit(file_path: str, source: str, stmt: ast.stmt, *, enclosing_body: Sequence[ast.stmt], rationale: str) -> SourceSpanEdit:
    span = SourceTextGeometry(source).node_line_span(SourceNodeSpan(stmt, Include))
    replacement: tuple[str, ...] = (f"{' ' * stmt.col_offset}pass\n",) if len(enclosing_body) == 1 else ()
    return SourceSpanEdit.from_replacement_lines(file_path=file_path, start_line=span.start_line, end_line=span.end_line, replacement_lines=replacement, rationale=rationale)

@dataclass(frozen=True, kw_only=True)
class DeleteShadowedClassDeclarationOperation(RepositorySourceReprovedOperation):
    shadowed_line: int
    live_line: int
    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[NominalSourceEdit, ...]:
        source_path = self.required_source_path(snapshot, self.operation_key())
        found = NeedsInput.require_some(_find_duplicate_class_pair(snapshot.module_nodes_by_file_path[source_path].body, self.shadowed_line, self.live_line), f'Expected duplicate class declarations at lines {self.shadowed_line} and {self.live_line} of {source_path!r}', NeededInput.SOURCE_CHANGE)
        enclosing_body, first_idx, first_node, second_idx, second_node = found
        NeedsInput.fail_if(first_node.decorator_list, f'Shadowed class `{first_node.name}` at line {self.shadowed_line} has decorators that may have import-time side effects; remove manually after inspecting them.', NeededInput.PROOF)
        NeedsInput.fail_if(ast.dump(first_node) != ast.dump(second_node), f'Duplicate class `{first_node.name}` declarations at lines {self.shadowed_line} and {self.live_line} have different bodies; merge differences into one declaration.', NeededInput.SOURCE_CHANGE)
        NeedsInput.fail_if(any(isinstance(n, ast.Name) and n.id == first_node.name for s in enclosing_body[first_idx + 1:second_idx] for n in ast.walk(s)), f'Statements between lines {self.shadowed_line} and {self.live_line} reference `{first_node.name}` before it is rebound.', NeededInput.PROOF)
        return (_statement_deletion_edit(source_path, snapshot.sources_by_file_path[source_path], first_node, enclosing_body=enclosing_body, rationale=self.rationale_text(f'Delete shadowed duplicate class `{first_node.name}` at line {self.shadowed_line} (rebound identically at line {self.live_line}).')),)

def _scan_hook_calls_and_reflection(tree: ast.Module, *, allowed_class_names: frozenset[str], method_name: str) -> tuple[list[tuple[Sequence[ast.stmt], ast.stmt]], bool, int]:
    removals: list[tuple[Sequence[ast.stmt], ast.stmt]] = []
    removed_attr_ids: set[int] = set()
    all_matching_attr_ids: list[int] = []
    has_reflection = False
    def _walk(node: ast.AST, in_allowed: bool, block: Sequence[ast.stmt], expr_stmt: ast.Expr | None) -> None:
        nonlocal has_reflection
        match node:
            case ast.Module(body=body):
                for s in body: _walk(s, in_allowed, body, None)
            case ast.ClassDef():
                for d in node.decorator_list: _walk(d, in_allowed, block, None)
                for b in node.bases: _walk(b, in_allowed, block, None)
                for kw in node.keywords: _walk(kw.value, in_allowed, block, None)
                child_allowed = in_allowed or node.name in allowed_class_names
                for s in node.body: _walk(s, child_allowed, node.body, None)
            case ast.FunctionDef() | ast.AsyncFunctionDef():
                for d in node.decorator_list: _walk(d, in_allowed, block, None)
                _walk(node.args, in_allowed, block, None)
                if node.returns is not None: _walk(node.returns, in_allowed, block, None)
                for s in node.body: _walk(s, in_allowed, node.body, None)
            case ast.If() | ast.While():
                _walk(node.test, in_allowed, block, None)
                for s in node.body: _walk(s, in_allowed, node.body, None)
                for s in node.orelse: _walk(s, in_allowed, node.orelse, None)
            case ast.For() | ast.AsyncFor():
                _walk(node.target, in_allowed, block, None); _walk(node.iter, in_allowed, block, None)
                for s in node.body: _walk(s, in_allowed, node.body, None)
                for s in node.orelse: _walk(s, in_allowed, node.orelse, None)
            case ast.With() | ast.AsyncWith():
                for item in node.items: _walk(item, in_allowed, block, None)
                for s in node.body: _walk(s, in_allowed, node.body, None)
            case ast.Try() | ast.TryStar():
                for s in node.body: _walk(s, in_allowed, node.body, None)
                for h in node.handlers:
                    if h.type is not None: _walk(h.type, in_allowed, block, None)
                    for s in h.body: _walk(s, in_allowed, h.body, None)
                for s in node.orelse: _walk(s, in_allowed, node.orelse, None)
                for s in node.finalbody: _walk(s, in_allowed, node.finalbody, None)
            case ast.Match():
                _walk(node.subject, in_allowed, block, None)
                for c in node.cases:
                    if c.guard is not None: _walk(c.guard, in_allowed, block, None)
                    for s in c.body: _walk(s, in_allowed, c.body, None)
            case ast.Expr(): _walk(node.value, in_allowed, block, node)
            case ast.Call():
                if ExpressionReference.decoded(node.func).identifier in _REFLECTION_CALL_NAMES and len(node.args) >= 2 and isinstance(node.args[1], ast.Constant) and node.args[1].value == method_name:
                    has_reflection = True
                if in_allowed and expr_stmt is not None and expr_stmt.value is node and (chain := ExpressionReference.decoded(node.func).attribute_chain) is not None and len(chain) == 2 and chain[0] in _OWN_RECEIVER_NAMES and chain[1] == method_name and not any(isinstance(sub, _IMPURE_ARG_NODES) for arg in (*node.args, *(kw.value for kw in node.keywords)) for sub in ast.walk(arg)):
                    removals.append((block, expr_stmt))
                    removed_attr_ids.add(id(node.func))
                for ch in ast.iter_child_nodes(node): _walk(ch, in_allowed, block, None)
            case ast.Attribute():
                if node.attr == method_name: all_matching_attr_ids.append(id(node))
                for ch in ast.iter_child_nodes(node): _walk(ch, in_allowed, block, None)
            case _:
                for ch in ast.iter_child_nodes(node): _walk(ch, in_allowed, block, None)
    _walk(tree, False, (), None)
    return (removals, has_reflection, sum(1 for aid in all_matching_attr_ids if aid not in removed_attr_ids))

@dataclass(frozen=True, kw_only=True)
class DeleteOrphanedNoOpHookOperation(RepositorySourceReprovedOperation):
    method_name: str
    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[NominalSourceEdit, ...]:
        NeedsInput.fail_if(self.method_name.startswith('__'), f'Refusing to delete dunder/mangled method `{self.method_name}`.', NeededInput.PROOF)
        target_class = ResolvedClassTarget.from_rewrite_target(snapshot, self.target)
        target_symbol = target_class.required_symbol(snapshot)
        method_node = NeedsInput.require_some(_find_method_on_class(target_class.node, self.method_name), f'`{target_class.qualname}` no longer declares `{self.method_name}`.', NeededInput.SOURCE_CHANGE)
        NeedsInput.fail_if(_is_abstract_method(method_node), f'`{target_class.qualname}.{self.method_name}` is abstract, not an inert no-op hook.', NeededInput.PROOF)
        is_noop, _, _ = _classify_method_body_default(method_node)
        NeedsInput.fail_if(not is_noop, f'`{target_class.qualname}.{self.method_name}` has non-noop behavior.', NeededInput.PROOF)
        family_index = snapshot.compact_class_index
        classes_by_symbol = family_index.classes_by_symbol
        family_symbols = {target_symbol, *family_index.ancestor_symbols(target_symbol), *family_index.descendant_symbols(target_symbol)}
        if (other_definers := [sym for sym, cls_facts in classes_by_symbol.items() if sym != target_symbol and self.method_name in cls_facts.method_names]):
            raise NeedsInput(f"`{self.method_name}` is also defined on {', '.join(other_definers[:3])}; cannot prove the hook is unoverridden globally.", NeededInput.PROOF)
        allowed_class_names = frozenset(classes_by_symbol[sym].simple_name for sym in family_symbols if sym in classes_by_symbol)
        edits: list[NominalSourceEdit] = []
        for parsed in snapshot.parsed_modules:
            if self.method_name not in parsed.source: continue
            removals, has_reflection, remaining = _scan_hook_calls_and_reflection(snapshot.module_nodes_by_file_path[parsed.file_path], allowed_class_names=allowed_class_names, method_name=self.method_name)
            NeedsInput.fail_if(has_reflection, f'`{parsed.file_path}` references `{self.method_name}` via reflection.', NeededInput.PROOF)
            NeedsInput.fail_if(remaining > 0, f'`{parsed.file_path}` has {remaining} non-bare or side-effecting read(s) of `.{self.method_name}`; inspect callers before deleting the hook.', NeededInput.PROOF)
            if not removals: continue
            file_source = snapshot.sources_by_file_path[parsed.file_path]
            by_block: dict[int, list[ast.stmt]] = defaultdict(list)
            blocks_by_id: dict[int, Sequence[ast.stmt]] = {}
            for block, stmt in removals:
                blocks_by_id[id(block)] = block
                by_block[id(block)].append(stmt)
            geometry = SourceTextGeometry(file_source)
            for block_id, stmts in by_block.items():
                if len(stmts) == len((block := blocks_by_id[block_id])):
                    first_span = geometry.node_line_span(SourceNodeSpan(stmts[0], Include))
                    edits.append(SourceSpanEdit.from_replacement_lines(file_path=parsed.file_path, start_line=first_span.start_line, end_line=geometry.node_line_span(SourceNodeSpan(stmts[-1], Include)).end_line, replacement_lines=(f"{' ' * stmts[0].col_offset}pass\n",), rationale=self.rationale_text(f'Remove dead call(s) to unoverridden no-op hook `{target_class.qualname}.{self.method_name}`.')))
                else:
                    edits.extend(_statement_deletion_edit(parsed.file_path, file_source, stmt, enclosing_body=block, rationale=self.rationale_text(f'Remove dead call to unoverridden no-op hook `{target_class.qualname}.{self.method_name}`.')) for stmt in stmts)
        edits.append(_statement_deletion_edit(target_class.file_path, snapshot.sources_by_file_path[target_class.file_path], method_node, enclosing_body=target_class.node.body, rationale=self.rationale_text(f'Delete unoverridden no-op hook `{target_class.qualname}.{self.method_name}`.')))
        return tuple(edits)

def _catches_only_import_error(handlers: Sequence[ast.ExceptHandler]) -> bool:
    if len(handlers) != 1 or (exc_type := handlers[0].type) is None: return False
    return exc_type.id in _IMPORT_ERROR_NAMES if isinstance(exc_type, ast.Name) else isinstance(exc_type, ast.Tuple) and bool(exc_type.elts) and all(ExpressionReference.decoded(e).identifier in _IMPORT_ERROR_NAMES for e in exc_type.elts)

def _all_first_party_imports(snapshot: CodemodSourceSnapshot, statements: Sequence[ast.stmt]) -> bool:
    if not statements: return False
    modules_by_name = {m.module_name: m for m in snapshot.parsed_modules}
    for stmt in statements:
        match stmt:
            case ast.Import(names=names):
                if not all(alias.name in modules_by_name for alias in names): return False
            case ast.ImportFrom(level=0, module=str() as mod_name, names=names) if (target_mod := modules_by_name.get(mod_name)) is not None:
                table = ModuleSymbolTable.indexed(snapshot, target_mod.file_path)
                if any(a.name == '*' or (not table.binding_statements(a.name) and f'{mod_name}.{a.name}' not in modules_by_name) for a in names): return False
            case _: return False
    return True

def _flatten_type_union(expr: ast.expr) -> tuple[tuple[ast.expr, ...], bool]:
    if isinstance(expr, ast.Tuple): return (tuple(expr.elts) if len(expr.elts) >= 2 else (), False)
    if not (isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.BitOr)): return ((), False)
    members: list[ast.expr] = []
    def _collect(e: ast.expr) -> None:
        if isinstance(e, ast.BinOp) and isinstance(e.op, ast.BitOr):
            _collect(e.left); _collect(e.right)
        else: members.append(e)
    _collect(expr)
    return (tuple(members), True)

@dataclass(frozen=True, kw_only=True)
class RemoveFirstPartyDefensiveGuardOperation(RepositorySourceReprovedOperation):
    line: int
    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[NominalSourceEdit, ...]:
        source_path = self.required_source_path(snapshot, self.operation_key())
        source = snapshot.sources_by_file_path[source_path]
        geometry = SourceTextGeometry(source)
        try_nodes: list[ast.Try] = []
        isinstance_calls: list[ast.Call] = []
        for node in iter_ast_nodes(snapshot.module_nodes_by_file_path[source_path]):
            if isinstance(node, ast.Try) and node.lineno == self.line and not node.orelse and not node.finalbody: try_nodes.append(node)
            elif isinstance(node, ast.Call) and node.lineno == self.line and not node.keywords and len(node.args) == 2 and ExpressionReference.decoded(node.func).identifier == 'isinstance': isinstance_calls.append(node)
        for try_node in try_nodes:
            if not _catches_only_import_error(try_node.handlers): continue
            NeedsInput.fail_if(not _all_first_party_imports(snapshot, try_node.body), f'ImportError guard at {source_path}:{self.line} imports a module or symbol not proved present in the current repository snapshot.', NeededInput.PROOF)
            first_span = geometry.node_line_span(SourceNodeSpan(try_node.body[0], Include))
            last_span = geometry.node_line_span(SourceNodeSpan(try_node.body[-1], Include))
            dedented = textwrap.dedent(''.join(source.splitlines(keepends=True)[first_span.start_line - 1:last_span.end_line]))
            indent = ' ' * try_node.col_offset
            try_span = geometry.node_line_span(SourceNodeSpan(try_node, Include))
            return (SourceSpanEdit.from_replacement_lines(file_path=source_path, start_line=try_span.start_line, end_line=try_span.end_line, replacement_lines=tuple(f'{indent}{ln}' if ln.strip() else ln for ln in dedented.splitlines(keepends=True)), rationale=self.rationale_text(f'Remove first-party `ImportError` guard at line {self.line}.')),)
        if isinstance_calls:
            parsed = snapshot.parsed_module_for_source_path(source_path)
            proof = snapshot.module_binding_proof
            family_index = snapshot.compact_class_index
            classes = family_index.classes_by_symbol
            produced_mut: set[str] = set()
            by_simple_name: dict[str, list[str]] = defaultdict(list)
            for sym, cls_facts in classes.items():
                if PythonSourcePathPolicy.is_test_path(Path(cls_facts.file_path)): continue
                by_simple_name[cls_facts.simple_name].append(sym)
                if not cls_facts.is_abstract: produced_mut.update(family_index.ancestor_symbols(sym))
            for other in snapshot.parsed_modules:
                if not PythonSourcePathPolicy.is_test_path(Path(other.file_path)):
                    for node in iter_ast_nodes(snapshot.module_nodes_by_file_path[other.file_path], ast.Call):
                        if (callee := ExpressionReference.decoded(node.func).terminal_name) in by_simple_name: produced_mut.update(by_simple_name[callee])
            produced = frozenset(produced_mut)
            for call_node in isinstance_calls:
                types_arg = call_node.args[1]
                members, is_union = _flatten_type_union(types_arg)
                if len(members) < 2: continue
                kept_nodes: list[ast.expr] = []
                removed_nodes: list[ast.expr] = []
                for member in members:
                    witness = proof.reference_or_builtin_witness_at(parsed, ExpressionReference.decoded(member).referenced, line=member.lineno)
                    if witness is None or (cls_facts := classes.get(witness.qualified_name)) is None or cls_facts.is_abstract or PythonSourcePathPolicy.is_test_path(Path(cls_facts.file_path)) or witness.qualified_name in produced:
                        kept_nodes.append(member)
                    else: removed_nodes.append(member)
                if not removed_nodes or not kept_nodes: continue
                kept_texts = [source[s:e] for member in kept_nodes for s, e in (geometry.required_node_offsets(member),)]
                replacement_text = kept_texts[0] if len(kept_texts) == 1 else ' | '.join(kept_texts) if is_union else f"({', '.join(kept_texts)})"
                start, end = geometry.required_node_offsets(types_arg)
                main_edits = geometry.physical_edits(file_path=source_path, replacements=(SourceTextSpanReplacement.from_offsets(start_offset=start, end_offset=end, replacement_source=replacement_text),), rationale=self.rationale_text(f'Remove unproduced dead type(s) from `isinstance` at line {self.line}.'))
                removed_names = {ident for member in removed_nodes if (ident := ExpressionReference.decoded(member).identifier)}
                return (*main_edits, *(prune_unused_imports_for_removed_nodes(snapshot, removed_root_names_by_file={source_path: removed_names}, removed_node_ids_by_file={source_path: {id(m) for m in removed_nodes}}, rationale_for_name=lambda name: self.rationale_text(f'Prune unused import `{name}` after removing dead `isinstance` arm.')) if removed_names else ()))
        raise NeedsInput(f'No mechanically removable first-party ImportError guard or dead isinstance union found at {source_path}:{self.line}.', NeededInput.OPERATION)



_ABC_CONTRACT_BASE_NAMES: frozenset[str] = frozenset({"ABC", "ABCMeta", "Protocol"})
_CONCRETE_ONLY_BASE_NAMES: frozenset[str] = frozenset({"object"})


def _callee_terminal_name(expr: ast.expr) -> str:
    return ExpressionReference.decoded(expr).callee.terminal_name or ""


def _raises_not_implemented_only(body: Sequence[ast.stmt]) -> bool:
    effective = [item for item in body if not is_docstring_statement(item)]
    if (raise_node := single_ast(effective, ast.Raise)) and (exc_expr := as_ast(raise_node.exc, ast.expr)):
        return _callee_terminal_name(exc_expr) == "NotImplementedError"
    return False


def _class_needs_abc_base(cls_node: ast.ClassDef) -> bool:
    has_abc = any(_callee_terminal_name(base) in _ABC_CONTRACT_BASE_NAMES for base in cls_node.bases) or any(
        kw.arg == "metaclass" and _callee_terminal_name(kw.value) == "ABCMeta" for kw in cls_node.keywords
    )
    if has_abc:
        return False
    return not cls_node.bases or all(
        _callee_terminal_name(base) in _CONCRETE_ONLY_BASE_NAMES for base in cls_node.bases
    )


_ABC_META_SYMBOL: str = f"abc.{abc.ABCMeta.__name__}"
_TRIVIAL_COMPATIBLE_METACLASSES: frozenset[str] = frozenset(
    {"type", "builtins.type", abc.ABCMeta.__name__, _ABC_META_SYMBOL}
)


def _static_ancestor_closure(verdicts, classes, start_sym: str) -> list[str]:
    visited: set[str] = set()
    order: list[str] = []
    queue: list[str] = [start_sym]
    while queue:
        cur = queue.pop(0)
        if cur in visited:
            continue
        visited.add(cur)
        order.append(cur)
        cls_obj = classes[cur] if cur in classes else verdicts.ancestor(cur)
        if not cls_obj:
            continue
        for ref in cls_obj.registry_facts.base_references:
            if ref.resolved_parts:
                queue.append(".".join(ref.resolved_parts))
        for b_sym in cls_obj.resolved_base_symbols:
            queue.append(b_sym)
    return order


def _metaclass_symbol_subclasses_abc(verdicts, classes, meta_sym: str) -> bool:
    if meta_sym in _TRIVIAL_COMPATIBLE_METACLASSES:
        return True
    return _ABC_META_SYMBOL in _static_ancestor_closure(verdicts, classes, meta_sym)


def _find_abc_metaclass_conflict(snapshot: CodemodSourceSnapshot, target_class: ResolvedClassTarget) -> tuple[str, str] | None:
    verdicts = snapshot.class_overlap_verdicts
    family_index = verdicts.class_index
    target_sym = family_index.symbol_for(file_path=target_class.file_path, qualname=target_class.qualname)
    if not target_sym:
        return None
    classes = family_index.classes_by_symbol
    check_syms = (target_sym, *family_index.descendant_symbols(target_sym))
    for desc_sym in check_syms:
        desc_qual = classes[desc_sym].qualname if desc_sym in classes else desc_sym
        anc_order = _static_ancestor_closure(verdicts, classes, desc_sym)
        non_abc_metas: list[str] = []
        has_combined_abc_meta = False
        for anc_sym in anc_order:
            anc_cls = classes[anc_sym] if anc_sym in classes else verdicts.ancestor(anc_sym)
            if not anc_cls:
                continue
            for ref in anc_cls.registry_facts.metaclass_references:
                parts = ref.resolved_parts
                if not parts:
                    continue
                meta_sym = ".".join(parts)
                if meta_sym in ("type", "builtins.type"):
                    continue
                if _metaclass_symbol_subclasses_abc(verdicts, classes, meta_sym):
                    if meta_sym not in (abc.ABCMeta.__name__, _ABC_META_SYMBOL):
                        has_combined_abc_meta = True
                else:
                    non_abc_metas.append(meta_sym)
        if non_abc_metas and not has_combined_abc_meta:
            return (desc_qual, non_abc_metas[0])
    return None


@dataclass(frozen=True, kw_only=True)
class EnforceAbstractMethodOperation(RepositorySourceReprovedOperation):
    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[NominalSourceEdit, ...]:
        target_class = ResolvedClassTarget.from_rewrite_target(snapshot, self.target)
        source_path = target_class.file_path
        source = snapshot.sources_by_file_path[source_path]
        geometry = SourceTextGeometry(source)
        cls_node = target_class.node
        parsed = snapshot.parsed_module_for_source_path(source_path)
        scope = ClassBodyModuleScope.for_lines(parsed, (cls_node.lineno,))[cls_node.lineno]

        replacements: list[SourceTextSpanReplacement] = []
        added_abstractmethod = False
        has_any_abstractmethod = False
        lines = source.splitlines(keepends=True)
        line_starts: list[int] = [0]
        for ln in lines:
            line_starts.append(line_starts[-1] + len(ln))

        for item in cls_node.body:
            method_node = as_ast(item, ast.FunctionDef) or as_ast(item, ast.AsyncFunctionDef)
            if not (method_node and _raises_not_implemented_only(method_node.body)):
                continue
            dec_names = {_callee_terminal_name(dec) for dec in method_node.decorator_list}
            if "abstractmethod" in dec_names:
                has_any_abstractmethod = True
                continue
            def_line_text = lines[method_node.lineno - 1]
            indent = def_line_text[: len(def_line_text) - len(def_line_text.lstrip())]
            def_offset = line_starts[method_node.lineno - 1]
            replacements.append(
                SourceTextSpanReplacement.from_offsets(
                    start_offset=def_offset,
                    end_offset=def_offset,
                    replacement_source=f"{indent}@abstractmethod\n",
                )
            )
            added_abstractmethod = True
            has_any_abstractmethod = True

        added_abc = False
        if has_any_abstractmethod and _class_needs_abc_base(cls_node):
            if conflict := _find_abc_metaclass_conflict(snapshot, target_class):
                raise NeedsInput(
                    f"Adding `ABC` (`ABCMeta`) to `{target_class.qualname}` conflicts with metaclass `{conflict[1]}` on `{conflict[0]}` (`TypeError: metaclass conflict`); introduce a combined metaclass or factor the contract in source.",
                    NeededInput.SOURCE_CHANGE,
                )
            if cls_node.bases:
                b_start, b_end = geometry.required_node_offsets(cls_node.bases[0])
                replacements.append(
                    SourceTextSpanReplacement.from_offsets(
                        start_offset=b_start,
                        end_offset=b_end,
                        replacement_source="ABC",
                    )
                )
                added_abc = True
            elif not cls_node.keywords:
                cls_line_offset = line_starts[cls_node.lineno - 1]
                cls_line_text = lines[cls_node.lineno - 1]
                header_match = re.match(
                    r"^(\s*class\s+" + re.escape(cls_node.name) + r"(?:\[[^\]]*\])?)(\s*:)",
                    cls_line_text,
                )
                NeedsInput.fail_if(
                    header_match is None,
                    f"Cannot locate class header colon on `{target_class.qualname}`.",
                    NeededInput.SOURCE_CHANGE,
                )
                assert header_match is not None
                insert_at = cls_line_offset + header_match.end(1)
                replacements.append(
                    SourceTextSpanReplacement.from_offsets(
                        start_offset=insert_at,
                        end_offset=insert_at,
                        replacement_source="(ABC)",
                    )
                )
                added_abc = True

        NeedsInput.fail_if(
            not replacements,
            f"`{target_class.qualname}` already enforces `ABC` + `@abstractmethod`.",
            NeededInput.SOURCE_CHANGE,
        )
        rationale_text = self.rationale_text(
            f"Enforce `ABC` + `@abstractmethod` contract on `{target_class.qualname}`."
        )
        edits: list[NominalSourceEdit] = list(
            geometry.physical_edits(
                file_path=source_path,
                replacements=tuple(replacements),
                rationale=rationale_text,
            )
        )
        needed_abc_names: list[str] = []
        if added_abc and not scope.witness_for("ABC"):
            needed_abc_names.append("ABC")
        if added_abstractmethod and not scope.witness_for("abstractmethod"):
            needed_abc_names.append("abstractmethod")
        if needed_abc_names:
            edits.append(
                ModuleImportMutation.from_source(
                    file_path=source_path,
                    import_source=f"from abc import {', '.join(needed_abc_names)}\n",
                    scope=ModuleImportScope.RUNTIME,
                    rationale=rationale_text,
                )
            )
        return tuple(edits)


_MAPPING_CONTAINER_TYPE_NAMES: frozenset[str] = frozenset(
    {"dict", "Dict", "Mapping", "MutableMapping", "defaultdict", "OrderedDict", "WeakKeyDictionary"}
)
_ERASED_MAPPING_VALUE_NAMES: frozenset[str] = frozenset({"Any", "object"})
_OPTIONAL_WRAPPER_NAMES: frozenset[str] = frozenset({"Optional"})
_UNION_WRAPPER_NAMES: frozenset[str] = frozenset({"Union"})


def _is_none_constant_expr(node: ast.AST | None) -> bool:
    return is_none_constant(node)


def _is_pure_constant_expr(node: ast.AST | None) -> bool:
    return bool(node and as_ast(node, ast.Constant))


def _ast_node_lineno(node: ast.AST) -> int:
    if st := as_ast(node, ast.stmt):
        return st.lineno
    if ex := as_ast(node, ast.expr):
        return ex.lineno
    return -1


def _is_nested_scope_def(node: ast.AST) -> bool:
    if as_ast(node, ast.FunctionDef) or as_ast(node, ast.AsyncFunctionDef):
        return True
    return bool(as_ast(node, ast.ClassDef))


def _single_name_assign_binding(node: ast.AST) -> tuple[str, ast.expr] | None:
    if ass := as_ast(node, ast.Assign):
        if len(ass.targets) != 1:
            return None
        v_nm = name_id(ass.targets[0])
        return (v_nm, ass.value) if v_nm else None
    if ann := as_ast(node, ast.AnnAssign):
        if not ann.value:
            return None
        v_nm = name_id(ann.target)
        return (v_nm, ann.value) if v_nm else None
    return None


def _subscript_items(slice_node: ast.expr) -> tuple[ast.expr, ...]:
    if tup := as_ast(slice_node, ast.Tuple):
        return tuple(tup.elts)
    return (slice_node,)


def _annotation_allows_none(ann: ast.expr) -> bool:
    if _is_none_constant_expr(ann):
        return True
    if nm := name_id(ann):
        return nm == "None"
    if (bop := as_ast(ann, ast.BinOp)) and is_ast(bop.op, ast.BitOr):
        return _annotation_allows_none(bop.left) or _annotation_allows_none(bop.right)
    if sub := as_ast(ann, ast.Subscript):
        head = _callee_terminal_name(sub.value)
        if head in _OPTIONAL_WRAPPER_NAMES:
            return True
        if head in _UNION_WRAPPER_NAMES:
            return any(_annotation_allows_none(item) for item in _subscript_items(sub.slice))
    return False


def _is_non_optional_mapping_annotation(ann: ast.expr | None) -> bool:
    if not ann:
        return False
    target_ann = ann
    if (ann_str := constant_str(ann)) is not None:
        raw_text = ann_str.strip()
        if "[" not in raw_text:
            return False
        target_ann = ast.parse(raw_text, mode="eval").body
    sub = as_ast(target_ann, ast.Subscript)
    if not sub or _callee_terminal_name(sub.value) not in _MAPPING_CONTAINER_TYPE_NAMES:
        return False
    items = _subscript_items(sub.slice)
    if len(items) != 2:
        return False
    val_ann = items[1]
    if _annotation_allows_none(val_ann):
        return False
    return _callee_terminal_name(val_ann) not in _ERASED_MAPPING_VALUE_NAMES


def _const_int_subscript_index(slice_node: ast.expr) -> int | None:
    if as_ast(slice_node, ast.Constant):
        raw = ast.unparse(slice_node).strip()
        return int(raw) if raw.lstrip('-').isdigit() else None
    uop = as_ast(slice_node, ast.UnaryOp)
    if not uop or not is_ast(uop.op, ast.USub):
        return None
    if as_ast(uop.operand, ast.Constant):
        raw = ast.unparse(uop.operand).strip()
        return -int(raw) if raw.isdigit() else None
    return None


def _expr_has_side_effect(expr: ast.AST) -> bool:
    for sub in iter_ast_nodes(expr, ast.AST):
        if as_ast(sub, ast.Call) or as_ast(sub, ast.NamedExpr):
            return True
    return False


def _walk_same_function_nodes(fn_node: ast.FunctionDef | ast.AsyncFunctionDef) -> list[ast.AST]:
    collected: list[ast.AST] = []
    stack: list[ast.AST] = list(reversed(fn_node.body))
    while stack:
        cur = stack.pop()
        collected.append(cur)
        if _is_nested_scope_def(cur):
            continue
        stack.extend(reversed(list(ast.iter_child_nodes(cur))))
    return collected


def _find_innermost_enclosing_function(
    module_node: ast.Module, line_a: int, line_b: int
) -> tuple[ast.FunctionDef | ast.AsyncFunctionDef, ast.ClassDef | None] | None:
    best: tuple[int, ast.FunctionDef | ast.AsyncFunctionDef, ast.ClassDef | None] | None = None

    def _visit_suite(stmts: Sequence[ast.stmt], owner_cls: ast.ClassDef | None) -> None:
        nonlocal best
        for st in stmts:
            if cls_node := as_ast(st, ast.ClassDef):
                end_ln = cls_node.end_lineno or cls_node.lineno
                if cls_node.lineno <= min(line_a, line_b) and max(line_a, line_b) <= end_ln:
                    _visit_suite(cls_node.body, cls_node)
                continue
            fn_node = as_ast(st, ast.FunctionDef) or as_ast(st, ast.AsyncFunctionDef)
            if not fn_node:
                continue
            start_ln = fn_node.decorator_list[0].lineno if fn_node.decorator_list else fn_node.lineno
            end_ln = fn_node.end_lineno or fn_node.lineno
            if start_ln <= min(line_a, line_b) and max(line_a, line_b) <= end_ln:
                span = end_ln - start_ln
                if not best or span <= best[0]:
                    best = (span, fn_node, owner_cls)
                _visit_suite(fn_node.body, None)

    _visit_suite(module_node.body, None)
    return (best[1], best[2]) if best else None


def _self_annotated_attr_map_name(node: ast.AST) -> str | None:
    sann = as_ast(node, ast.AnnAssign)
    if not sann or not _is_non_optional_mapping_annotation(sann.annotation):
        return None
    attr = as_ast(sann.target, ast.Attribute)
    if attr and name_id(attr.value) == "self":
        return attr.attr
    return None


def _collect_non_optional_maps(
    module_node: ast.Module,
    fn_node: ast.FunctionDef | ast.AsyncFunctionDef,
    owner_cls: ast.ClassDef | None,
) -> tuple[set[str], set[str]]:
    local_maps: set[str] = set()
    self_maps: set[str] = set()
    for top_st in module_node.body:
        if (ann_top := as_ast(top_st, ast.AnnAssign)) and (top_nm := name_id(ann_top.target)):
            if _is_non_optional_mapping_annotation(ann_top.annotation):
                local_maps.add(top_nm)
    if owner_cls:
        for cst in owner_cls.body:
            if (cann := as_ast(cst, ast.AnnAssign)) and (cnm := name_id(cann.target)):
                if _is_non_optional_mapping_annotation(cann.annotation):
                    self_maps.add(cnm)
            elif (init_fn := as_ast(cst, ast.FunctionDef)) and init_fn.name == "__init__":
                for sub in _walk_same_function_nodes(init_fn):
                    if attr_nm := _self_annotated_attr_map_name(sub):
                        self_maps.add(attr_nm)
    for arg in (*fn_node.args.posonlyargs, *fn_node.args.args, *fn_node.args.kwonlyargs):
        if _is_non_optional_mapping_annotation(arg.annotation):
            local_maps.add(arg.arg)
    for sub in _walk_same_function_nodes(fn_node):
        if (lann := as_ast(sub, ast.AnnAssign)) and (lnm := name_id(lann.target)):
            if _is_non_optional_mapping_annotation(lann.annotation):
                local_maps.add(lnm)
    return (local_maps, self_maps)


def _extract_dict_get_key_arg(call_node: ast.Call) -> ast.expr | None:
    if len(call_node.args) == 1 and not call_node.keywords:
        return call_node.args[0]
    if len(call_node.args) == 2 and not call_node.keywords:
        return call_node.args[0] if _is_none_constant_expr(call_node.args[1]) else None
    if len(call_node.args) == 1 and len(call_node.keywords) == 1:
        kw = call_node.keywords[0]
        if kw.arg == "default" and _is_none_constant_expr(kw.value):
            return call_node.args[0]
    return None


def _decode_non_opt_dict_get(
    call_node: ast.Call,
    local_maps: set[str],
    self_maps: set[str],
    source: str,
    geometry: SourceTextGeometry,
) -> tuple[str, ast.expr, str] | None:
    func_attr = as_ast(call_node.func, ast.Attribute)
    if not func_attr or func_attr.attr != "get":
        return None
    key_expr = _extract_dict_get_key_arg(call_node)
    if not key_expr:
        return None
    recv = func_attr.value
    recv_src: str | None = None
    if (r_nm := name_id(recv)) and r_nm in local_maps:
        recv_src = r_nm
    elif (r_attr := as_ast(recv, ast.Attribute)) and name_id(r_attr.value) == "self":
        if r_attr.attr in self_maps:
            recv_src = f"self.{r_attr.attr}"
    if not recv_src:
        return None
    ks, ke = geometry.required_node_offsets(key_expr)
    return (recv_src, key_expr, source[ks:ke])


def _is_pure_repeatable_key(expr: ast.expr, *, id_shadowed: bool) -> bool:
    if as_ast(expr, ast.Constant):
        return True
    if (nm_node := as_ast(expr, ast.Name)) and is_load_context(nm_node.ctx):
        return True
    if attr := as_ast(expr, ast.Attribute):
        return _is_pure_repeatable_key(attr.value, id_shadowed=id_shadowed)
    if tup := as_ast(expr, ast.Tuple):
        return all(_is_pure_repeatable_key(e, id_shadowed=id_shadowed) for e in tup.elts)
    if sub := as_ast(expr, ast.Subscript):
        return _is_pure_repeatable_key(sub.value, id_shadowed=id_shadowed) and _is_pure_repeatable_key(
            sub.slice, id_shadowed=id_shadowed
        )
    call = as_ast(expr, ast.Call)
    if not call or id_shadowed:
        return False
    if name_id(call.func) != "id":
        return False
    if len(call.args) == 1 and not call.keywords:
        return _is_pure_repeatable_key(call.args[0], id_shadowed=id_shadowed)
    return False


def _compared_var_name(side: ast.expr) -> str | None:
    if nexpr := as_ast(side, ast.NamedExpr):
        return name_id(nexpr.target)
    return name_id(side)


def _decode_none_probe(cmp_node: ast.Compare, var_name: str) -> tuple[bool, bool]:
    if len(cmp_node.ops) != 1 or len(cmp_node.comparators) != 1:
        return (False, False)
    op = cmp_node.ops[0]
    if not (is_ast(op, ast.Is) or is_ast(op, ast.IsNot)):
        return (False, False)
    lhs, rhs = cmp_node.left, cmp_node.comparators[0]
    lhs_match = _compared_var_name(lhs) == var_name and _is_none_constant_expr(rhs)
    rhs_match = _compared_var_name(rhs) == var_name and _is_none_constant_expr(lhs)
    if not (lhs_match or rhs_match):
        return (False, False)
    return (True, is_ast(op, ast.Is))


def _load_nodes_for_name(roots: Sequence[ast.AST], var_name: str) -> list[ast.Name]:
    loads: list[ast.Name] = []
    for root in roots:
        for sub in iter_ast_nodes(root, ast.Name):
            if sub.id == var_name and is_load_context(sub.ctx):
                loads.append(sub)
    return loads


def _store_names_in_function(fn_node: ast.FunctionDef | ast.AsyncFunctionDef) -> tuple[set[str], dict[str, int]]:
    stores: set[str] = set()
    counts: dict[str, int] = defaultdict(int)
    for arg in (
        *fn_node.args.posonlyargs,
        *fn_node.args.args,
        *fn_node.args.kwonlyargs,
        *(a for a in (fn_node.args.vararg, fn_node.args.kwarg) if a),
    ):
        stores.add(arg.arg)
        counts[arg.arg] += 1
    for sub in _walk_same_function_nodes(fn_node):
        if (nm := as_ast(sub, ast.Name)) and not is_load_context(nm.ctx):
            stores.add(nm.id)
            counts[nm.id] += 1
        elif sub is not fn_node:
            if fn_def := (as_ast(sub, ast.FunctionDef) or as_ast(sub, ast.AsyncFunctionDef)):
                stores.add(fn_def.name)
                counts[fn_def.name] += 1
            elif cls_def := as_ast(sub, ast.ClassDef):
                stores.add(cls_def.name)
                counts[cls_def.name] += 1
    return (stores, dict(counts))


def _suite_always_diverges(stmts: Sequence[ast.stmt]) -> bool:
    if not stmts:
        return False
    last = stmts[-1]
    if as_ast(last, ast.Return) or as_ast(last, ast.Raise):
        return True
    if as_ast(last, ast.Continue) or as_ast(last, ast.Break):
        return True
    if (if_st := as_ast(last, ast.If)) and if_st.orelse:
        return _suite_always_diverges(if_st.body) and _suite_always_diverges(if_st.orelse)
    return False


def _is_simple_diverging_stmt(st: ast.stmt) -> bool:
    if as_ast(st, ast.Continue) or as_ast(st, ast.Break):
        return True
    if ret_d := as_ast(st, ast.Return):
        return not ret_d.value or _is_pure_constant_expr(ret_d.value)
    return False


def _suite_assigns_name_first(stmts: Sequence[ast.stmt], var_name: str) -> bool:
    if not stmts:
        return False
    bound = _single_name_assign_binding(stmts[0])
    if not bound or bound[0] != var_name:
        return False
    return not _load_nodes_for_name((bound[1],), var_name)


def _contains_outer_continue_or_var_store(stmts: Sequence[ast.stmt], var_name: str) -> bool:
    def _check_block(items: Sequence[ast.stmt], inside_inner_loop: bool) -> bool:
        for st in items:
            if _is_nested_scope_def(st):
                continue
            if not inside_inner_loop and as_ast(st, ast.Continue):
                return True
            inner_loop: ast.For | ast.AsyncFor | ast.While | None = as_ast(st, ast.For) or as_ast(st, ast.AsyncFor)
            if not inner_loop:
                inner_loop = as_ast(st, ast.While)
            if inner_loop:
                for ch in ast.iter_child_nodes(inner_loop):
                    if not as_ast(ch, ast.stmt):
                        for nm in iter_ast_nodes(ch, ast.Name):
                            if nm.id == var_name and not is_load_context(nm.ctx):
                                return True
                if _check_block(inner_loop.body, True) or _check_block(inner_loop.orelse, inside_inner_loop):
                    return True
                continue
            for sub in iter_ast_nodes(st, ast.Name):
                if sub.id == var_name and not is_load_context(sub.ctx):
                    return True
            if if_st := as_ast(st, ast.If):
                if _check_block(if_st.body, inside_inner_loop) or _check_block(if_st.orelse, inside_inner_loop):
                    return True
            elif with_st := (as_ast(st, ast.With) or as_ast(st, ast.AsyncWith)):
                if _check_block(with_st.body, inside_inner_loop):
                    return True
            elif try_st := (as_ast(st, ast.Try) or as_ast(st, ast.TryStar)):
                if _check_block(try_st.body, inside_inner_loop) or _check_block(try_st.orelse, inside_inner_loop):
                    return True
                if _check_block(try_st.finalbody, inside_inner_loop) or any(
                    _check_block(h.body, inside_inner_loop) for h in try_st.handlers
                ):
                    return True
        return False

    return _check_block(stmts, False)


def _iter_function_blocks(fn_node: ast.FunctionDef | ast.AsyncFunctionDef) -> list[Sequence[ast.stmt]]:
    blocks: list[Sequence[ast.stmt]] = []

    def _collect(suite: Sequence[ast.stmt]) -> None:
        blocks.append(suite)
        for st in suite:
            if if_st := as_ast(st, ast.If):
                _collect(if_st.body)
                if if_st.orelse:
                    _collect(if_st.orelse)
            elif loop_st := (as_ast(st, ast.For) or as_ast(st, ast.AsyncFor)):
                _collect(loop_st.body)
                if loop_st.orelse:
                    _collect(loop_st.orelse)
            elif while_st := as_ast(st, ast.While):
                _collect(while_st.body)
                if while_st.orelse:
                    _collect(while_st.orelse)
            elif with_st := (as_ast(st, ast.With) or as_ast(st, ast.AsyncWith)):
                _collect(with_st.body)
            elif try_st := (as_ast(st, ast.Try) or as_ast(st, ast.TryStar)):
                _collect(try_st.body)
                for h in try_st.handlers:
                    _collect(h.body)
                if try_st.orelse:
                    _collect(try_st.orelse)
                if try_st.finalbody:
                    _collect(try_st.finalbody)
            elif match_st := as_ast(st, ast.Match):
                for c in match_st.cases:
                    _collect(c.body)

    _collect(fn_node.body)
    return blocks


def _shift_block_indent(raw_block: str, delta_spaces: int) -> str:
    pad = " " * delta_spaces
    out: list[str] = []
    for ln in raw_block.splitlines(keepends=True):
        out.append(f"{pad}{ln}" if ln.strip() else ln)
    return "".join(out)


def _decode_get_binding_candidate(
    node: ast.AST,
    local_maps: set[str],
    self_maps: set[str],
    source: str,
    geometry: SourceTextGeometry,
) -> tuple[str, ast.AST, str, ast.expr, str] | None:
    v_nm: str | None = None
    rhs: ast.expr | None = None
    if bound := _single_name_assign_binding(node):
        v_nm, rhs = bound
    elif nexpr := as_ast(node, ast.NamedExpr):
        v_nm = name_id(nexpr.target)
        rhs = nexpr.value
    if not v_nm or not rhs:
        return None
    call = as_ast(rhs, ast.Call)
    if not call:
        return None
    decoded = _decode_non_opt_dict_get(call, local_maps, self_maps, source, geometry)
    if not decoded:
        return None
    return (v_nm, node, decoded[0], decoded[1], decoded[2])


def _is_elif_if_node(st: ast.stmt) -> ast.If | None:
    if_s = as_ast(st, ast.If)
    if not if_s or len(if_s.orelse) != 1:
        return None
    return as_ast(if_s.orelse[0], ast.If)


@dataclass(frozen=True, kw_only=True)
class EliminateManufacturedAbsenceOperation(RepositorySourceReprovedOperation):
    bind_line: int
    compare_line: int

    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[NominalSourceEdit, ...]:
        source_path = self.required_source_path(snapshot, self.operation_key())
        source = snapshot.sources_by_file_path[source_path]
        geometry = SourceTextGeometry(source)
        module_node = snapshot.module_nodes_by_file_path[source_path]
        enclosing = NeedsInput.require_some(
            _find_innermost_enclosing_function(module_node, self.bind_line, self.compare_line),
            f"Manufactured absence at {source_path}:{self.compare_line} is not enclosed in a single function.",
            NeededInput.SOURCE_CHANGE,
        )
        fn_node, owner_cls = enclosing
        local_maps, self_maps = _collect_non_optional_maps(module_node, fn_node, owner_cls)
        store_names, store_counts = _store_names_in_function(fn_node)
        id_shadowed = "id" in store_names
        fn_nodes = _walk_same_function_nodes(fn_node)

        bind_candidates: list[tuple[str, ast.AST, str, ast.expr, str]] = []
        for node in fn_nodes:
            if _ast_node_lineno(node) != self.bind_line:
                continue
            if cand := _decode_get_binding_candidate(node, local_maps, self_maps, source, geometry):
                bind_candidates.append(cand)

        NeedsInput.fail_if(
            not bind_candidates,
            f"No non-optional mapping `.get()` binding found at {source_path}:{self.bind_line}; refactor stateful nullable fields into nominal subtypes.",
            NeededInput.SOURCE_CHANGE,
        )

        matched_pair: tuple[str, ast.AST, str, ast.expr, str, ast.Compare, bool] | None = None
        for v_nm, bind_node, recv_src, key_node, key_src in bind_candidates:
            for node in fn_nodes:
                if _ast_node_lineno(node) != self.compare_line:
                    continue
                cmp_node = as_ast(node, ast.Compare)
                if not cmp_node:
                    continue
                matched, probes_absent = _decode_none_probe(cmp_node, v_nm)
                if matched:
                    matched_pair = (v_nm, bind_node, recv_src, key_node, key_src, cmp_node, probes_absent)
                    break
            if matched_pair:
                break

        pair = NeedsInput.require_some(
            matched_pair,
            f"Could not pair `.get()` binding at line {self.bind_line} with `None` probe at line {self.compare_line} in {source_path}.",
            NeededInput.SOURCE_CHANGE,
        )
        var_name, bind_node, recv_src, key_node, key_src, cmp_node, probes_absent = pair
        NeedsInput.fail_if(
            not _is_pure_repeatable_key(key_node, id_shadowed=id_shadowed),
            f"Key `{key_src}` in `{recv_src}.get(...)` at {source_path}:{self.bind_line} is not proved pure/repeatable.",
            NeededInput.SOURCE_CHANGE,
        )
        rationale = self.rationale_text(
            f"Replace manufactured `None` via `{recv_src}.get(...)` with direct membership check on `{recv_src}`."
        )
        all_var_loads = _load_nodes_for_name(fn_node.body, var_name)
        lines = source.splitlines(keepends=True)
        blocks = _iter_function_blocks(fn_node)
        elif_ids = {
            id(nested_if)
            for blk in blocks
            for st in blk
            if (nested_if := _is_elif_if_node(st))
        }
        single_store = store_counts.get(var_name, 0) == 1

        # Pattern P1: Parent-walk `while` loop (P1a: init `.get` before while; P1b: non-None param init + bottom `.get`)
        if not probes_absent and store_counts.get(var_name, 0) == 2:
            for blk in blocks:
                for idx in range(len(blk) - 1):
                    init_st = blk[idx]
                    while_st = as_ast(blk[idx + 1], ast.While)
                    if not while_st or while_st.orelse:
                        continue
                    if len(while_st.body) < 2:
                        continue
                    extra_cond_src: str | None = None
                    if while_st.test is cmp_node:
                        extra_cond_src = "True"
                    elif (bop := as_ast(while_st.test, ast.BoolOp)) and is_ast(bop.op, ast.And):
                        if bop.values[0] is cmp_node:
                            es, _ = geometry.required_node_offsets(bop.values[1])
                            _, ee = geometry.required_node_offsets(bop.values[-1])
                            extra_cond_src = source[es:ee]
                    if not extra_cond_src:
                        continue
                    step_st = while_st.body[-1]
                    step_bound = _single_name_assign_binding(step_st)
                    if not step_bound or step_bound[0] != var_name:
                        continue
                    step_call = as_ast(step_bound[1], ast.Call)
                    if not step_call:
                        continue
                    step_dec = _decode_non_opt_dict_get(step_call, local_maps, self_maps, source, geometry)
                    if not step_dec or step_dec[0] != recv_src:
                        continue
                    if not _is_pure_repeatable_key(step_dec[1], id_shadowed=id_shadowed):
                        continue
                    step_key_src = step_dec[2]
                    if _contains_outer_continue_or_var_store(while_st.body[:-1], var_name):
                        continue
                    while_loads = _load_nodes_for_name((while_st,), var_name)
                    if len(all_var_loads) != len(while_loads):
                        continue

                    init_bound = _single_name_assign_binding(init_st)
                    init_rhs = init_bound[1] if (init_bound and init_bound[0] == var_name) else None
                    init_call = as_ast(init_rhs, ast.Call) if init_rhs else None
                    init_dec = (
                        _decode_non_opt_dict_get(init_call, local_maps, self_maps, source, geometry)
                        if init_call
                        else None
                    )
                    touches_loop_bind = init_st is bind_node or step_st is bind_node
                    if touches_loop_bind and init_dec:
                        if init_dec[0] == recv_src and _is_pure_repeatable_key(init_dec[1], id_shadowed=id_shadowed):
                            init_key_src = init_dec[2]
                            span_s = geometry.node_line_span(SourceNodeSpan(init_st, Include)).start_line
                            span_e = geometry.node_line_span(SourceNodeSpan(while_st, Include)).end_line
                            p_first = geometry.node_line_span(SourceNodeSpan(while_st.body[0], Include)).start_line
                            p_last = geometry.node_line_span(SourceNodeSpan(while_st.body[-2], Include)).end_line
                            prefix_raw = "".join(lines[p_first - 1 : p_last])
                            indent = " " * init_st.col_offset
                            new_block = (
                                f"{indent}if {init_key_src} in {recv_src}:\n"
                                f"{indent}    {var_name} = {recv_src}[{init_key_src}]\n"
                                f"{indent}    while {extra_cond_src}:\n"
                                f"{_shift_block_indent(prefix_raw, 4)}"
                                f"{indent}        if {step_key_src} not in {recv_src}:\n"
                                f"{indent}            break\n"
                                f"{indent}        {var_name} = {recv_src}[{step_key_src}]\n"
                            )
                            return (
                                SourceSpanEdit.from_replacement_lines(
                                    file_path=source_path,
                                    start_line=span_s,
                                    end_line=span_e,
                                    replacement_lines=tuple(new_block.splitlines(keepends=True)),
                                    rationale=rationale,
                                ),
                            )
                    if step_st is bind_node and init_rhs:
                        rhs_nm = name_id(init_rhs)
                        if rhs_nm:
                            param_ann = next(
                                (
                                    a.annotation
                                    for a in (*fn_node.args.posonlyargs, *fn_node.args.args, *fn_node.args.kwonlyargs)
                                    if a.arg == rhs_nm and a.annotation
                                ),
                                None,
                            )
                            if param_ann and not _annotation_allows_none(param_ann):
                                span_s = geometry.node_line_span(SourceNodeSpan(init_st, Include)).start_line
                                span_e = geometry.node_line_span(SourceNodeSpan(while_st, Include)).end_line
                                p_first = geometry.node_line_span(SourceNodeSpan(while_st.body[0], Include)).start_line
                                p_last = geometry.node_line_span(SourceNodeSpan(while_st.body[-2], Include)).end_line
                                prefix_raw = "".join(lines[p_first - 1 : p_last])
                                indent = " " * init_st.col_offset
                                ann_s, ann_e = geometry.required_node_offsets(param_ann)
                                new_block = (
                                    f"{indent}{var_name}: {source[ann_s:ann_e]} = {rhs_nm}\n"
                                    f"{indent}while {extra_cond_src}:\n"
                                    f"{prefix_raw}"
                                    f"{indent}    if {step_key_src} not in {recv_src}:\n"
                                    f"{indent}        break\n"
                                    f"{indent}    {var_name} = {recv_src}[{step_key_src}]\n"
                                )
                                return (
                                    SourceSpanEdit.from_replacement_lines(
                                        file_path=source_path,
                                        start_line=span_s,
                                        end_line=span_e,
                                        replacement_lines=tuple(new_block.splitlines(keepends=True)),
                                        rationale=rationale,
                                    ),
                                )

        # Pattern P2: Walrus inside `IfExp` or `BoolOp(And)` where `var_name` is loaded strictly once inside guarded arm
        if as_ast(bind_node, ast.NamedExpr) and single_store:
            cmp_loads = _load_nodes_for_name((cmp_node,), var_name)
            non_cmp_loads = [ld for ld in all_var_loads if ld not in cmp_loads]
            for node in fn_nodes:
                if (ifexp := as_ast(node, ast.IfExp)) and ifexp.test is cmp_node:
                    present_arm = ifexp.orelse if probes_absent else ifexp.body
                    arm_loads = _load_nodes_for_name((present_arm,), var_name)
                    if len(non_cmp_loads) == 1 and len(arm_loads) == 1:
                        cs, ce = geometry.required_node_offsets(cmp_node)
                        ls, le = geometry.required_node_offsets(arm_loads[0])
                        mem_txt = f"{key_src} not in {recv_src}" if probes_absent else f"{key_src} in {recv_src}"
                        return tuple(
                            geometry.physical_edits(
                                file_path=source_path,
                                replacements=(
                                    SourceTextSpanReplacement.from_offsets(
                                        start_offset=cs, end_offset=ce, replacement_source=mem_txt
                                    ),
                                    SourceTextSpanReplacement.from_offsets(
                                        start_offset=ls, end_offset=le, replacement_source=f"{recv_src}[{key_src}]"
                                    ),
                                ),
                                rationale=rationale,
                            )
                        )
                if not probes_absent:
                    bop = as_ast(node, ast.BoolOp)
                    if bop and is_ast(bop.op, ast.And):
                        for v_idx, v_item in enumerate(bop.values[:-1]):
                            if v_item is cmp_node:
                                tail_loads = _load_nodes_for_name(bop.values[v_idx + 1 :], var_name)
                                if len(non_cmp_loads) == 1 and len(tail_loads) == 1:
                                    cs, ce = geometry.required_node_offsets(cmp_node)
                                    ls, le = geometry.required_node_offsets(tail_loads[0])
                                    return tuple(
                                        geometry.physical_edits(
                                            file_path=source_path,
                                            replacements=(
                                                SourceTextSpanReplacement.from_offsets(
                                                    start_offset=cs,
                                                    end_offset=ce,
                                                    replacement_source=f"{key_src} in {recv_src}",
                                                ),
                                                SourceTextSpanReplacement.from_offsets(
                                                    start_offset=ls,
                                                    end_offset=le,
                                                    replacement_source=f"{recv_src}[{key_src}]",
                                                ),
                                            ),
                                            rationale=rationale,
                                        )
                                    )

        # Pattern P3: Walrus `if (v := d.get(k)) is [not] None:` statement
        if as_ast(bind_node, ast.NamedExpr):
            cmp_loads = _load_nodes_for_name((cmp_node,), var_name)
            non_cmp_loads = [ld for ld in all_var_loads if ld not in cmp_loads]
            for blk in blocks:
                for st in blk:
                    if_st = as_ast(st, ast.If)
                    if not if_st:
                        continue
                    # P3c: `if (v := d.get(k)) is None or REST: <simple diverge>`
                    is_standalone_no_else = id(if_st) not in elif_ids and not if_st.orelse
                    if is_standalone_no_else and probes_absent:
                        if single_store and len(if_st.body) == 1:
                            or_bop = as_ast(if_st.test, ast.BoolOp)
                            if or_bop and is_ast(or_bop.op, ast.Or):
                                if or_bop.values[0] is cmp_node and _is_simple_diverging_stmt(if_st.body[0]):
                                    rs, _ = geometry.required_node_offsets(or_bop.values[1])
                                    _, re_off = geometry.required_node_offsets(or_bop.values[-1])
                                    ds, de = geometry.required_node_offsets(if_st.body[0])
                                    div_src = source[ds:de]
                                    rest_src = source[rs:re_off]
                                    indent = " " * if_st.col_offset
                                    if_span = geometry.node_line_span(SourceNodeSpan(if_st, Include))
                                    repl_txt = (
                                        f"{indent}if {key_src} not in {recv_src}:\n"
                                        f"{indent}    {div_src}\n"
                                        f"{indent}{var_name} = {recv_src}[{key_src}]\n"
                                        f"{indent}if {rest_src}:\n"
                                        f"{indent}    {div_src}\n"
                                    )
                                    return (
                                        SourceSpanEdit.from_replacement_lines(
                                            file_path=source_path,
                                            start_line=if_span.start_line,
                                            end_line=if_span.end_line,
                                            replacement_lines=tuple(repl_txt.splitlines(keepends=True)),
                                            rationale=rationale,
                                        ),
                                    )

                    if if_st.test is not cmp_node:
                        continue
                    body_loads = _load_nodes_for_name(if_st.body, var_name)
                    else_loads = _load_nodes_for_name(if_st.orelse, var_name)
                    outside_loads = [ld for ld in non_cmp_loads if ld not in body_loads and ld not in else_loads]
                    no_else_or_outside = not else_loads and not outside_loads

                    if not probes_absent and single_store:
                        if no_else_or_outside and len(body_loads) <= 1:
                            cs, ce = geometry.required_node_offsets(cmp_node)
                            reps = [
                                SourceTextSpanReplacement.from_offsets(
                                    start_offset=cs, end_offset=ce, replacement_source=f"{key_src} in {recv_src}"
                                )
                            ]
                            if len(body_loads) == 1:
                                ls, le = geometry.required_node_offsets(body_loads[0])
                                reps.append(
                                    SourceTextSpanReplacement.from_offsets(
                                        start_offset=ls,
                                        end_offset=le,
                                        replacement_source=f"{recv_src}[{key_src}]",
                                    )
                                )
                            return tuple(
                                geometry.physical_edits(
                                    file_path=source_path, replacements=tuple(reps), rationale=rationale
                                )
                            )

                    if id(if_st) in elif_ids:
                        continue
                    indent = " " * if_st.col_offset
                    cs, ce = geometry.required_node_offsets(cmp_node)
                    else_diverges = bool(if_st.orelse) and _suite_always_diverges(if_st.orelse)
                    safe_outside = not outside_loads or else_diverges

                    if not probes_absent and single_store:
                        if not else_loads and safe_outside:
                            b0 = if_st.body[0]
                            b0_s, _ = geometry.required_node_offsets(b0)
                            b0_line_s = source.rfind("\n", 0, b0_s) + 1
                            if source[b0_line_s:b0_s].strip() == "":
                                b_indent = source[b0_line_s:b0_s]
                                ins = SourceTextSpanReplacement.from_offsets(
                                    start_offset=b0_line_s,
                                    end_offset=b0_line_s,
                                    replacement_source=f"{b_indent}{var_name} = {recv_src}[{key_src}]\n",
                                )
                            else:
                                colon_pos = source.rfind(":", ce, b0_s)
                                if colon_pos < 0:
                                    continue
                                b0_end = geometry.required_node_offsets(if_st.body[-1])[1]
                                ins = SourceTextSpanReplacement.from_offsets(
                                    start_offset=colon_pos + 1,
                                    end_offset=b0_end,
                                    replacement_source=f"\n{indent}    {var_name} = {recv_src}[{key_src}]\n{indent}    {source[b0_s:b0_end]}",
                                )
                            return tuple(
                                geometry.physical_edits(
                                    file_path=source_path,
                                    replacements=(
                                        SourceTextSpanReplacement.from_offsets(
                                            start_offset=cs,
                                            end_offset=ce,
                                            replacement_source=f"{key_src} in {recv_src}",
                                        ),
                                        ins,
                                    ),
                                    rationale=rationale,
                                )
                            )

                    if probes_absent and not if_st.orelse:
                        if single_store and not body_loads:
                            if _suite_always_diverges(if_st.body):
                                reps = [
                                    SourceTextSpanReplacement.from_offsets(
                                        start_offset=cs,
                                        end_offset=ce,
                                        replacement_source=f"{key_src} not in {recv_src}",
                                    )
                                ]
                                if outside_loads:
                                    if_end_ln = geometry.node_line_span(SourceNodeSpan(if_st, Include)).end_line
                                    after_off = sum(len(ln) for ln in lines[:if_end_ln])
                                    reps.append(
                                        SourceTextSpanReplacement.from_offsets(
                                            start_offset=after_off,
                                            end_offset=after_off,
                                            replacement_source=f"{indent}{var_name} = {recv_src}[{key_src}]\n",
                                        )
                                    )
                                return tuple(
                                    geometry.physical_edits(
                                        file_path=source_path, replacements=tuple(reps), rationale=rationale
                                    )
                                )

                        if store_counts.get(var_name, 0) == 2 and _suite_assigns_name_first(if_st.body, var_name):
                            if_end_ln = geometry.node_line_span(SourceNodeSpan(if_st, Include)).end_line
                            after_off = sum(len(ln) for ln in lines[:if_end_ln])
                            return tuple(
                                geometry.physical_edits(
                                    file_path=source_path,
                                    replacements=(
                                        SourceTextSpanReplacement.from_offsets(
                                            start_offset=cs,
                                            end_offset=ce,
                                            replacement_source=f"{key_src} not in {recv_src}",
                                        ),
                                        SourceTextSpanReplacement.from_offsets(
                                            start_offset=after_off,
                                            end_offset=after_off,
                                            replacement_source=f"{indent}else:\n{indent}    {var_name} = {recv_src}[{key_src}]\n",
                                        ),
                                    ),
                                    rationale=rationale,
                                )
                            )

        # Pattern P4: 2-Statement `v = d.get(k)` immediately followed by `if v is [not] None:` (or ternary return)
        if _single_name_assign_binding(bind_node):
            cmp_loads = _load_nodes_for_name((cmp_node,), var_name)
            non_cmp_loads = [ld for ld in all_var_loads if ld not in cmp_loads]
            for blk in blocks:
                for idx in range(len(blk) - 1):
                    if blk[idx] is not bind_node:
                        continue
                    nxt = blk[idx + 1]
                    b_span = geometry.node_line_span(SourceNodeSpan(bind_node, Include))
                    del_start = sum(len(ln) for ln in lines[: b_span.start_line - 1])
                    del_end = sum(len(ln) for ln in lines[: b_span.end_line])
                    ret_st = as_ast(nxt, ast.Return)
                    ifexp = as_ast(ret_st.value, ast.IfExp) if (ret_st and ret_st.value) else None
                    if single_store and ifexp:
                        if ifexp.test is cmp_node:
                            present_arm = ifexp.orelse if probes_absent else ifexp.body
                            arm_loads = _load_nodes_for_name((present_arm,), var_name)
                            if len(non_cmp_loads) == 1 and len(arm_loads) == 1:
                                cs, ce = geometry.required_node_offsets(cmp_node)
                                ls, le = geometry.required_node_offsets(arm_loads[0])
                                mem_txt = f"{key_src} not in {recv_src}" if probes_absent else f"{key_src} in {recv_src}"
                                return tuple(
                                    geometry.physical_edits(
                                        file_path=source_path,
                                        replacements=(
                                            SourceTextSpanReplacement.from_offsets(
                                                start_offset=del_start, end_offset=del_end, replacement_source=""
                                            ),
                                            SourceTextSpanReplacement.from_offsets(
                                                start_offset=cs, end_offset=ce, replacement_source=mem_txt
                                            ),
                                            SourceTextSpanReplacement.from_offsets(
                                                start_offset=ls,
                                                end_offset=le,
                                                replacement_source=f"{recv_src}[{key_src}]",
                                            ),
                                        ),
                                        rationale=rationale,
                                    )
                                )
                    if_st = as_ast(nxt, ast.If)
                    if not if_st or if_st.test is not cmp_node:
                        continue
                    if id(if_st) in elif_ids or not single_store:
                        continue
                    body_loads = _load_nodes_for_name(if_st.body, var_name)
                    else_loads = _load_nodes_for_name(if_st.orelse, var_name)
                    outside_loads = [ld for ld in non_cmp_loads if ld not in body_loads and ld not in else_loads]
                    indent = " " * if_st.col_offset
                    cs, ce = geometry.required_node_offsets(cmp_node)
                    else_diverges = bool(if_st.orelse) and _suite_always_diverges(if_st.orelse)
                    safe_outside = not outside_loads or else_diverges

                    if not probes_absent and not else_loads:
                        if safe_outside:
                            b0 = if_st.body[0]
                            b0_s, _ = geometry.required_node_offsets(b0)
                            b0_line_s = source.rfind("\n", 0, b0_s) + 1
                            if source[b0_line_s:b0_s].strip() == "":
                                b_indent = source[b0_line_s:b0_s]
                                ins = SourceTextSpanReplacement.from_offsets(
                                    start_offset=b0_line_s,
                                    end_offset=b0_line_s,
                                    replacement_source=f"{b_indent}{var_name} = {recv_src}[{key_src}]\n",
                                )
                            else:
                                colon_pos = source.rfind(":", ce, b0_s)
                                if colon_pos < 0:
                                    continue
                                b0_end = geometry.required_node_offsets(if_st.body[-1])[1]
                                ins = SourceTextSpanReplacement.from_offsets(
                                    start_offset=colon_pos + 1,
                                    end_offset=b0_end,
                                    replacement_source=f"\n{indent}    {var_name} = {recv_src}[{key_src}]\n{indent}    {source[b0_s:b0_end]}",
                                )
                            return tuple(
                                geometry.physical_edits(
                                    file_path=source_path,
                                    replacements=(
                                        SourceTextSpanReplacement.from_offsets(
                                            start_offset=del_start, end_offset=del_end, replacement_source=""
                                        ),
                                        SourceTextSpanReplacement.from_offsets(
                                            start_offset=cs,
                                            end_offset=ce,
                                            replacement_source=f"{key_src} in {recv_src}",
                                        ),
                                        ins,
                                    ),
                                    rationale=rationale,
                                )
                            )
                    if probes_absent and not if_st.orelse:
                        if not body_loads and _suite_always_diverges(if_st.body):
                            reps = [
                                SourceTextSpanReplacement.from_offsets(
                                    start_offset=del_start, end_offset=del_end, replacement_source=""
                                ),
                                SourceTextSpanReplacement.from_offsets(
                                    start_offset=cs,
                                    end_offset=ce,
                                    replacement_source=f"{key_src} not in {recv_src}",
                                ),
                            ]
                            if outside_loads:
                                if_end_ln = geometry.node_line_span(SourceNodeSpan(if_st, Include)).end_line
                                after_off = sum(len(ln) for ln in lines[:if_end_ln])
                                reps.append(
                                    SourceTextSpanReplacement.from_offsets(
                                        start_offset=after_off,
                                        end_offset=after_off,
                                        replacement_source=f"{indent}{var_name} = {recv_src}[{key_src}]\n",
                                    )
                                )
                            return tuple(
                                geometry.physical_edits(
                                    file_path=source_path, replacements=tuple(reps), rationale=rationale
                                )
                            )

        raise NeedsInput(
            f"Manufactured absence probe on `{var_name}` at {source_path}:{self.compare_line} requires manual nominal refactoring in source.",
            NeededInput.SOURCE_CHANGE,
        )


def _format_discarded_tuple_elt(elt: ast.expr, source: str, geometry: SourceTextGeometry) -> str:
    if nexpr := as_ast(elt, ast.NamedExpr):
        ts, te = geometry.required_node_offsets(nexpr.target)
        vs, ve = geometry.required_node_offsets(nexpr.value)
        return f"{source[ts:te]} = {source[vs:ve]}"
    es, ee = geometry.required_node_offsets(elt)
    return source[es:ee]


def _fresh_tuple_result_name(fn_node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    used = {nm.id for nm in iter_ast_nodes(fn_node, ast.Name)}
    for arg in (*fn_node.args.posonlyargs, *fn_node.args.args, *fn_node.args.kwonlyargs):
        used.add(arg.arg)
    cand = "_unpacked_result"
    suffix = 1
    while cand in used:
        suffix += 1
        cand = f"_unpacked_result_{suffix}"
    return cand


def _function_is_purely_void(fn_node: ast.FunctionDef | ast.AsyncFunctionDef, ignored_return: ast.Return) -> bool:
    if fn_node.returns and not _is_none_constant_expr(fn_node.returns):
        return False
    for node in _walk_same_function_nodes(fn_node):
        ret = as_ast(node, ast.Return)
        if not ret or ret is ignored_return:
            continue
        if ret.value and not _is_none_constant_expr(ret.value):
            return False
    return True


@dataclass(frozen=True, kw_only=True)
class UnpackTupleSubscriptSideEffectOperation(RepositorySourceReprovedOperation):
    line: int

    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[NominalSourceEdit, ...]:
        source_path = self.required_source_path(snapshot, self.operation_key())
        source = snapshot.sources_by_file_path[source_path]
        geometry = SourceTextGeometry(source)
        module_node = snapshot.module_nodes_by_file_path[source_path]
        enclosing = NeedsInput.require_some(
            _find_innermost_enclosing_function(module_node, self.line, self.line),
            f"Tuple-subscript side effect at {source_path}:{self.line} is not inside a function.",
            NeededInput.SOURCE_CHANGE,
        )
        fn_node, _ = enclosing
        for blk in _iter_function_blocks(fn_node):
            for st in blk:
                sub_expr: ast.Subscript | None = None
                if (ret_st := as_ast(st, ast.Return)) and ret_st.value:
                    sub_expr = as_ast(ret_st.value, ast.Subscript)
                elif expr_st := as_ast(st, ast.Expr):
                    sub_expr = as_ast(expr_st.value, ast.Subscript)
                elif ass_st := as_ast(st, ast.Assign):
                    sub_expr = as_ast(ass_st.value, ast.Subscript)
                elif (ann_st := as_ast(st, ast.AnnAssign)) and ann_st.value:
                    sub_expr = as_ast(ann_st.value, ast.Subscript)
                if not sub_expr or sub_expr.lineno != self.line:
                    continue
                tup = as_ast(sub_expr.value, ast.Tuple)
                if not tup or len(tup.elts) < 2:
                    continue
                raw_idx = _const_int_subscript_index(sub_expr.slice)
                if raw_idx is None:
                    continue
                n_elts = len(tup.elts)
                selected = raw_idx if raw_idx >= 0 else n_elts + raw_idx
                if not (0 <= selected < n_elts):
                    continue
                if not any(i != selected and _expr_has_side_effect(e) for i, e in enumerate(tup.elts)):
                    continue

                pre_stmts = [
                    _format_discarded_tuple_elt(e, source, geometry)
                    for e in tup.elts[:selected]
                    if not _is_pure_constant_expr(e)
                ]
                post_stmts = [
                    _format_discarded_tuple_elt(e, source, geometry)
                    for e in tup.elts[selected + 1 :]
                    if not _is_pure_constant_expr(e)
                ]
                sel_node = tup.elts[selected]
                ss, se = geometry.required_node_offsets(sel_node)
                sel_src = source[ss:se]
                if as_ast(sel_node, ast.NamedExpr):
                    sel_src = f"({sel_src})"

                unpacked: list[str] = list(pre_stmts)
                needs_temp = bool(post_stmts) and not _is_pure_constant_expr(sel_node)
                if needs_temp and not as_ast(st, ast.Expr):
                    tmp_nm = _fresh_tuple_result_name(fn_node)
                    unpacked.append(f"{tmp_nm} = {sel_src}")
                    unpacked.extend(post_stmts)
                    final_val_src = tmp_nm
                    is_literal_none_val = False
                else:
                    if as_ast(st, ast.Expr) and not _is_pure_constant_expr(sel_node):
                        unpacked.append(_format_discarded_tuple_elt(sel_node, source, geometry))
                    unpacked.extend(post_stmts)
                    final_val_src = sel_src
                    is_literal_none_val = _is_none_constant_expr(sel_node)

                if ret_node := as_ast(st, ast.Return):
                    is_final_top_stmt = blk is fn_node.body and st is fn_node.body[-1]
                    can_drop_void_return = is_literal_none_val and is_final_top_stmt
                    if can_drop_void_return and _function_is_purely_void(fn_node, ret_node):
                        if not unpacked:
                            unpacked.append("return None")
                    elif is_literal_none_val:
                        unpacked.append("return")
                    else:
                        unpacked.append(f"return {final_val_src}")
                elif ass_node := as_ast(st, ast.Assign):
                    st_s, _ = geometry.required_node_offsets(ass_node)
                    val_s, _ = geometry.required_node_offsets(ass_node.value)
                    lhs_prefix = source[st_s:val_s].rstrip()
                    unpacked.append(f"{lhs_prefix} {final_val_src}")
                elif ann_node := as_ast(st, ast.AnnAssign):
                    assert ann_node.value is not None
                    st_s, _ = geometry.required_node_offsets(ann_node)
                    val_s, _ = geometry.required_node_offsets(ann_node.value)
                    lhs_prefix = source[st_s:val_s].rstrip()
                    unpacked.append(f"{lhs_prefix} {final_val_src}")
                elif not unpacked:
                    unpacked.append("pass")

                has_multiline_item = any("\n" in item for item in unpacked) and len(unpacked) > 1
                NeedsInput.fail_if(
                    has_multiline_item and st.lineno == fn_node.lineno,
                    f"Multiline inline tuple subscript at {source_path}:{self.line} requires multi-line suite formatting.",
                    NeededInput.SOURCE_CHANGE,
                )
                st_start, st_end = geometry.required_node_offsets(st)
                line_start = source.rfind("\n", 0, st_start) + 1
                line_end_nl = source.find("\n", st_end)
                line_tail = source[st_end : line_end_nl if line_end_nl >= 0 else len(source)]
                NeedsInput.fail_if(
                    ";" in source[line_start:st_start] or ";" in line_tail.split("#", 1)[0],
                    f"Semicolon-chained statement at {source_path}:{self.line} cannot unpack multi-statement tuple subscript safely.",
                    NeededInput.SOURCE_CHANGE,
                )
                line_prefix = source[line_start:st_start]
                rationale = self.rationale_text(
                    f"Unpack subscripted tuple side effect at `{source_path}:{self.line}` into sequential statements."
                )
                if line_prefix.strip() == "":
                    joined = f"\n{line_prefix}".join(unpacked)
                    return tuple(
                        geometry.physical_edits(
                            file_path=source_path,
                            replacements=(
                                SourceTextSpanReplacement.from_offsets(
                                    start_offset=st_start,
                                    end_offset=st_end,
                                    replacement_source=joined,
                                ),
                            ),
                            rationale=rationale,
                        )
                    )
                if len(unpacked) == 1 and "\n" not in unpacked[0]:
                    return tuple(
                        geometry.physical_edits(
                            file_path=source_path,
                            replacements=(
                                SourceTextSpanReplacement.from_offsets(
                                    start_offset=st_start,
                                    end_offset=st_end,
                                    replacement_source=unpacked[0],
                                ),
                            ),
                            rationale=rationale,
                        )
                    )
                colon_idx = line_prefix.rfind(":")
                NeedsInput.fail_if(
                    colon_idx < 0,
                    f"Cannot locate suite header colon before inline statement at {source_path}:{self.line}.",
                    NeededInput.SOURCE_CHANGE,
                )
                hdr_indent = line_prefix[: len(line_prefix) - len(line_prefix.lstrip(" \t"))]
                suite_indent = f"{hdr_indent}    "
                joined_suite = "".join(f"\n{suite_indent}{u}" for u in unpacked)
                return tuple(
                    geometry.physical_edits(
                        file_path=source_path,
                        replacements=(
                            SourceTextSpanReplacement.from_offsets(
                                start_offset=line_start + colon_idx + 1,
                                end_offset=st_end,
                                replacement_source=joined_suite,
                            ),
                        ),
                        rationale=rationale,
                    )
                )

        raise NeedsInput(
            f"Tuple-subscript side effect at {source_path}:{self.line} is nested inside an expression or lambda; extract sequential statements in source.",
            NeededInput.SOURCE_CHANGE,
        )
