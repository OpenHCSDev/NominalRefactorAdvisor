from __future__ import annotations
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
from nominal_refactor_advisor.semantic_match import as_ast, iter_ast_nodes, single_ast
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
