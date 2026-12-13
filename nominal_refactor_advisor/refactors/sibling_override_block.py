"""Detect and extract repeated chained 2-statement computation blocks across sibling method overrides.

When two or more independent subclasses override the same inherited method and repeat an
identical contiguous 2-statement computation (`v1 = expr1; v2 = expr2`) where `v1` is a
pure intermediate read only in `expr2`, `v2` is the sole live output, `expr2` performs
non-trivial computation, and all inputs come from method parameters and module globals,
extracting that block into one shared helper method on the declaring ancestor (or a new
capability mixin when only a strict subset of siblings share it) eliminates the copied
procedure (IMPL-12, Paper1 Theorem 4.6).
"""

from __future__ import annotations

import ast
import builtins
import textwrap
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import ClassVar

from nominal_refactor_advisor.ast_field_decoders import (
    statement_start_line,
    variadic_parameters,
)
from nominal_refactor_advisor.ast_projection import ExpressionReference
from nominal_refactor_advisor.ast_tools import ParsedModule
from nominal_refactor_advisor.class_index import (
    CompactClassFamilyIndex,
    CompactIndexedClass,
)
from nominal_refactor_advisor.codemod_authority_claims import AstTargetAuthorityClaim
from nominal_refactor_advisor.codemod_payload import (
    CodemodPayloadRecord,
    PayloadRecordArrayValueCodec,
    PayloadRecordValueCodec,
    RequiredIntegerPayloadValueCodec,
    RequiredStringPayloadValueCodec,
    codemod_payload_field,
)
from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import (
    CodemodSourceSnapshot,
    FindingRecipeEvaluation,
    RefactorRecipe,
)
from nominal_refactor_advisor.codemod_selection_context import (
    CodemodSelectorContext,
    ResolvedClassTarget,
)
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.codemod_source_edits import (
    NominalSourceEdit,
    SourceInsertion,
    SourceTargetEditor,
    SourceTextGeometry,
    SourceTextSpanReplacement,
)
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.fresh_names import require_fresh_declaration_name
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.refactor_concepts import SiblingOverrideBlockConcept
from nominal_refactor_advisor.refactors.finding_recipes import (
    FindingRecipeActionKey,
    FindingRecipeSynthesizer,
)
from nominal_refactor_advisor.semantic_descent import SemanticAuthorityKind

FunctionNode = ast.FunctionDef | ast.AsyncFunctionDef
_BUILTIN_NAMES = frozenset(dir(builtins))
_MIN_BLOCK_DUMP_LEN = 200


@dataclass(frozen=True)
class SiblingBlockOccurrenceSpec(CodemodPayloadRecord):
    """One sibling class method containing the repeated 2-statement chained block."""

    file_path: str = codemod_payload_field(RequiredStringPayloadValueCodec())
    class_qualname: str = codemod_payload_field(RequiredStringPayloadValueCodec())
    method_name: str = codemod_payload_field(RequiredStringPayloadValueCodec())
    first_stmt_line: int = codemod_payload_field(RequiredIntegerPayloadValueCodec())


@dataclass(frozen=True)
class SiblingOverrideBlockSite:
    """One repeated 2-statement chained computation shared by >=2 independent sibling overrides."""

    ancestor_file_path: str
    ancestor_qualname: str
    ancestor_line: int
    method_name: str
    output_var: str
    input_params: tuple[str, ...]
    occurrences: tuple[SiblingBlockOccurrenceSpec, ...]


class MethodBindingKind:
    """Nominal method binding style (instance, classmethod, staticmethod) for extracted helpers."""

    decorator_name: ClassVar[str] = ""

    def decorator_lines(self) -> tuple[str, ...]:
        return ()

    def receiver_from_params(self, params: tuple[str, ...]) -> str:
        return params[0] if params else "self"

    def signature_params(self, receiver_name: str, input_params: tuple[str, ...]) -> tuple[str, ...]:
        return (receiver_name, *input_params)

    def call_prefix(self, receiver_name: str, owner_name: str) -> str:
        del owner_name
        return receiver_name


class _ClassMethodBinding(MethodBindingKind):
    decorator_name = "classmethod"

    def decorator_lines(self) -> tuple[str, ...]:
        return ("@classmethod",)


class _StaticMethodBinding(MethodBindingKind):
    decorator_name = "staticmethod"

    def decorator_lines(self) -> tuple[str, ...]:
        return ("@staticmethod",)

    def receiver_from_params(self, params: tuple[str, ...]) -> str:
        del params
        return ""

    def signature_params(self, receiver_name: str, input_params: tuple[str, ...]) -> tuple[str, ...]:
        del receiver_name
        return input_params

    def call_prefix(self, receiver_name: str, owner_name: str) -> str:
        del receiver_name
        return owner_name


_DECORATOR_BINDINGS: dict[str, MethodBindingKind] = {
    cls.decorator_name: cls()
    for cls in MethodBindingKind.__subclasses__()
    if cls.decorator_name
}
NON_INSTANCE_METHOD_DECORATORS: frozenset[str] = frozenset(_DECORATOR_BINDINGS)


def _method_binding_kind(func: FunctionNode) -> MethodBindingKind:
    for dec in func.decorator_list:
        chain = ExpressionReference.decoded(dec).attribute_chain
        if chain and chain[-1] in _DECORATOR_BINDINGS:
            return _DECORATOR_BINDINGS[chain[-1]]
    return MethodBindingKind()


def _strip_docstring(body: Sequence[ast.stmt]) -> tuple[ast.stmt, ...]:
    if body:
        match body[0]:
            case ast.Expr(value=ast.Constant(value=str())):
                return tuple(body[1:])
    return tuple(body)


def _load_names(node: ast.AST) -> frozenset[str]:
    return frozenset(
        sub.id
        for sub in ast.walk(node)
        if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load)
    )


def _store_names(node: ast.AST) -> frozenset[str]:
    return frozenset(
        sub.id
        for sub in ast.walk(node)
        if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store)
    )


def _single_assigned_var(stmt: ast.stmt) -> str | None:
    match stmt:
        case ast.Assign(targets=[ast.Name(id=var_name)], value=ast.expr()):
            return var_name
        case ast.AnnAssign(target=ast.Name(id=var_name), value=ast.expr()):
            return var_name
    return None


def _rhs_expr(stmt: ast.stmt) -> ast.expr | None:
    match stmt:
        case ast.Assign(value=ast.expr() as val) | ast.AnnAssign(value=ast.expr() as val):
            return val
    return None


def _expr_has_nontrivial_computation(expr: ast.expr) -> bool:
    """Require real computation (Call/IfExp/BoolOp/BinOp) rather than a 1-hop attribute lookup."""

    for sub in ast.walk(expr):
        match sub:
            case ast.Call() | ast.IfExp() | ast.BoolOp() | ast.BinOp():
                return True
    return False


def _stmt_has_disallowed_control_or_super(stmt: ast.stmt) -> bool:
    for sub in ast.walk(stmt):
        match sub:
            case ast.Await() | ast.Yield() | ast.YieldFrom() | ast.Global() | ast.Nonlocal():
                return True
            case ast.Call(func=ast.Name(id="super")):
                return True
    return False


def _module_global_names(module_node: ast.Module) -> frozenset[str]:
    names: set[str] = set()
    for stmt in module_node.body:
        match stmt:
            case ast.ClassDef(name=name) | ast.FunctionDef(name=name) | ast.AsyncFunctionDef(name=name):
                names.add(name)
            case ast.Assign(targets=targets):
                for target in targets:
                    names.update(_store_names(target))
            case ast.AnnAssign(target=target):
                names.update(_store_names(target))
            case ast.Import(names=aliases) | ast.ImportFrom(names=aliases):
                for alias in aliases:
                    names.add(alias.asname or alias.name.split(".", 1)[0])
    return frozenset(names)


def _ordered_method_params(func: FunctionNode) -> tuple[str, ...]:
    return tuple(
        a.arg
        for a in (
            *func.args.posonlyargs,
            *func.args.args,
            *func.args.kwonlyargs,
            *variadic_parameters(func.args),
        )
    )


@dataclass(frozen=True)
class _ExtractedBlockCandidate:
    s1: ast.stmt
    s2: ast.stmt
    output_var: str
    input_params: tuple[str, ...]
    key_dump: tuple[str, str]


def _chained_blocks_in_method(
    func: FunctionNode,
    mod_globals: frozenset[str],
) -> tuple[_ExtractedBlockCandidate, ...]:
    if isinstance(func, ast.AsyncFunctionDef):
        return ()
    body = _strip_docstring(func.body)
    body_len = len(body)
    if body_len < 3:
        return ()
    candidates: list[tuple[int, str, str, ast.stmt, ast.stmt, ast.expr, ast.expr]] = []
    for idx in range(body_len - 2):
        s1, s2 = body[idx], body[idx + 1]
        v1 = _single_assigned_var(s1)
        if v1 is None:
            continue
        v2 = _single_assigned_var(s2)
        if v2 is None or v1 == v2:
            continue
        rhs1 = _rhs_expr(s1)
        rhs2 = _rhs_expr(s2)
        if rhs1 is None or rhs2 is None:
            continue
        candidates.append((idx, v1, v2, s1, s2, rhs1, rhs2))
    if not candidates:
        return ()
    ordered_params = _ordered_method_params(func)
    param_set = frozenset(ordered_params)
    min_trailing = candidates[0][0] + 2
    suffix_loads: dict[int, set[str]] = {}
    running_loads: set[str] = set()
    for pos in range(body_len - 1, min_trailing - 1, -1):
        running_loads = running_loads | _load_names(body[pos])
        suffix_loads[pos] = running_loads
    found: list[_ExtractedBlockCandidate] = []
    for idx, v1, v2, s1, s2, rhs1, rhs2 in candidates:
        rest_loads = suffix_loads[idx + 2]
        if v1 in rest_loads or v2 not in rest_loads:
            continue
        if not _expr_has_nontrivial_computation(rhs2):
            continue
        if _stmt_has_disallowed_control_or_super(s1) or _stmt_has_disallowed_control_or_super(s2):
            continue
        loads2 = _load_names(rhs2)
        if v1 not in loads2:
            continue
        free_inputs = (_load_names(rhs1) | (loads2 - {v1})) - _BUILTIN_NAMES - mod_globals
        if not free_inputs <= param_set:
            continue
        dump_pair = (
            ast.dump(s1, include_attributes=False),
            ast.dump(s2, include_attributes=False),
        )
        if len(dump_pair[0]) + len(dump_pair[1]) < _MIN_BLOCK_DUMP_LEN:
            continue
        used_params = tuple(p for p in ordered_params if p in free_inputs)
        found.append(
            _ExtractedBlockCandidate(
                s1=s1,
                s2=s2,
                output_var=v2,
                input_params=used_params,
                key_dump=dump_pair,
            )
        )
    return tuple(found)


def _collect_classes_and_methods(
    modules: Sequence[ParsedModule],
    class_index: CompactClassFamilyIndex,
) -> tuple[
    dict[str, dict[str, FunctionNode]],
    dict[str, frozenset[str]],
]:
    methods_by_symbol: dict[str, dict[str, FunctionNode]] = {}
    globals_by_file: dict[str, frozenset[str]] = {}
    for module in modules:
        globals_by_file[module.file_path] = _module_global_names(module.module)

        def _walk(stmts: Sequence[ast.stmt], prefix: tuple[str, ...]) -> None:
            for stmt in stmts:
                match stmt:
                    case ast.ClassDef(name=cls_name, body=body):
                        qual = ".".join((*prefix, cls_name))
                        sym = class_index.symbol_for(
                            file_path=module.file_path,
                            qualname=qual,
                        )
                        if sym is not None:
                            cls_methods: dict[str, FunctionNode] = {}
                            for item in body:
                                match item:
                                    case ast.FunctionDef() | ast.AsyncFunctionDef():
                                        cls_methods[item.name] = item
                            methods_by_symbol[sym] = cls_methods
                        _walk(body, (*prefix, cls_name))

        _walk(module.module.body, ())
    return methods_by_symbol, globals_by_file


def find_sibling_override_blocks(
    modules: Sequence[ParsedModule],
) -> tuple[SiblingOverrideBlockSite, ...]:
    """Find repeated chained 2-statement blocks across >=2 independent sibling overrides."""

    class_index = CompactClassFamilyIndex.from_modules(modules)
    methods_by_symbol, globals_by_file = _collect_classes_and_methods(modules, class_index)

    # Group concrete overrides by (nearest_declaring_ancestor_symbol, method_name).
    groups: dict[tuple[str, str], list[tuple[CompactIndexedClass, FunctionNode]]] = defaultdict(list)
    for sym, methods in sorted(methods_by_symbol.items()):
        indexed = class_index.class_for(sym)
        if indexed is None:
            continue
        ancestors = class_index.ancestor_symbols(sym)
        for method_name, func in sorted(methods.items()):
            if method_name.startswith("__"):
                continue
            for anc_sym in ancestors:
                if method_name in methods_by_symbol.get(anc_sym, {}):
                    groups[(anc_sym, method_name)].append((indexed, func))
                    break

    sites: list[SiblingOverrideBlockSite] = []
    for (anc_sym, method_name), members in sorted(groups.items()):
        if len(members) < 2:
            continue
        anc_class = class_index.class_for(anc_sym)
        if anc_class is None:
            continue
        anc_method = methods_by_symbol.get(anc_sym, {}).get(method_name)
        anc_line = anc_method.lineno if anc_method is not None else anc_class.line

        by_dump: dict[
            tuple[str, str],
            list[tuple[CompactIndexedClass, _ExtractedBlockCandidate]],
        ] = defaultdict(list)
        for indexed, func in members:
            mod_globals = globals_by_file.get(indexed.file_path, frozenset())
            for block in _chained_blocks_in_method(func, mod_globals):
                by_dump[block.key_dump].append((indexed, block))

        for _dump, occs in sorted(by_dump.items()):
            occ_symbols = frozenset(idx.symbol for idx, _ in occs)
            independent = [
                (idx, blk)
                for idx, blk in occs
                if occ_symbols.isdisjoint(class_index.ancestor_symbols(idx.symbol))
            ]
            # Keep at most one occurrence per class (earliest line).
            per_class: dict[str, tuple[CompactIndexedClass, _ExtractedBlockCandidate]] = {}
            for idx, blk in sorted(independent, key=lambda item: (item[0].file_path, item[1].s1.lineno)):
                if idx.symbol not in per_class:
                    per_class[idx.symbol] = (idx, blk)
            if len(per_class) < 2:
                continue
            ordered_entries = sorted(
                per_class.values(),
                key=lambda item: (item[0].file_path, item[1].s1.lineno),
            )
            first_blk = ordered_entries[0][1]
            occ_specs = tuple(
                SiblingBlockOccurrenceSpec(
                    file_path=idx.file_path,
                    class_qualname=idx.qualname,
                    method_name=method_name,
                    first_stmt_line=blk.s1.lineno,
                )
                for idx, blk in ordered_entries
            )
            sites.append(
                SiblingOverrideBlockSite(
                    ancestor_file_path=anc_class.file_path,
                    ancestor_qualname=anc_class.qualname,
                    ancestor_line=anc_line,
                    method_name=method_name,
                    output_var=first_blk.output_var,
                    input_params=first_blk.input_params,
                    occurrences=occ_specs,
                )
            )
    sites.sort(key=lambda s: (s.occurrences[0].file_path, s.occurrences[0].first_stmt_line, s.output_var))
    return tuple(sites)


def _find_method_in_class(class_node: ast.ClassDef, method_name: str) -> FunctionNode | None:
    for stmt in class_node.body:
        match stmt:
            case ast.FunctionDef(name=name) | ast.AsyncFunctionDef(name=name) if name == method_name:
                return stmt
    return None


def _class_defined_names(class_node: ast.ClassDef) -> frozenset[str]:
    names: set[str] = set()
    for stmt in class_node.body:
        match stmt:
            case ast.FunctionDef(name=name) | ast.AsyncFunctionDef(name=name) | ast.ClassDef(name=name):
                names.add(name)
            case ast.Assign(targets=targets):
                for target in targets:
                    names.update(_store_names(target))
            case ast.AnnAssign(target=target):
                names.update(_store_names(target))
    return frozenset(names)


def _camel_case(snake: str) -> str:
    parts = [p for p in snake.strip("_").split("_") if p]
    return "".join(p[:1].upper() + p[1:] for p in parts) or "SharedBlock"


def _pick_helper_name(output_var: str, taken: frozenset[str]) -> str:
    base = f"_{output_var.lstrip('_')}" if output_var.lstrip("_") else "_shared_value"
    alt = f"_derive_{output_var.lstrip('_')}"
    return require_fresh_declaration_name(
        base, taken, kind="helper method", alternatives=(alt,)
    )


def _pick_mixin_name(output_var: str, method_name: str, taken: frozenset[str]) -> str:
    base = f"_{_camel_case(output_var)}CapabilityMixin"
    alt = f"_{_camel_case(output_var)}{_camel_case(method_name)}Mixin"
    return require_fresh_declaration_name(
        base, taken, kind="mixin class", alternatives=(alt,)
    )


def _prepend_base_edit(
    geometry: SourceTextGeometry,
    class_node: ast.ClassDef,
    mixin_name: str,
) -> SourceTextSpanReplacement:
    """Prepend `mixin_name` to `class_node`'s base list cleanly (C3-safe for a zero-base mixin)."""

    if class_node.bases:
        first_base_start, _ = geometry.required_node_offsets(class_node.bases[0])
        return SourceTextSpanReplacement.from_offsets(
            start_offset=first_base_start,
            end_offset=first_base_start,
            replacement_source=f"{mixin_name}, ",
        )
    header_start = geometry.line_anchor_offset(class_node.lineno)
    body_start = geometry.line_anchor_offset(class_node.body[0].lineno)
    header_slice = geometry.source[header_start:body_start]
    colon_idx = header_slice.rfind(":")
    if colon_idx < 0:
        raise NeedsInput(
            f"cannot locate class header colon for `{class_node.name}`",
            NeededInput.PROOF,
        )
    insert_at = header_start + colon_idx
    return SourceTextSpanReplacement.from_offsets(
        start_offset=insert_at,
        end_offset=insert_at,
        replacement_source=f"({mixin_name})",
    )


def _render_helper_method_lines(
    *,
    binding: MethodBindingKind,
    helper_name: str,
    receiver_name: str,
    non_receiver_params: tuple[str, ...],
    s1_source: str,
    s2_source: str,
    output_var: str,
    indent: str,
) -> str:
    sig_params = binding.signature_params(receiver_name, non_receiver_params)
    lines: list[str] = []
    for dec in binding.decorator_lines():
        lines.append(f"{indent}{dec}")
    lines.append(f"{indent}def {helper_name}({', '.join(sig_params)}):")
    body_indent = f"{indent}    "
    for stmt_src in (s1_source, s2_source):
        dedented = textwrap.dedent(stmt_src).strip("\n")
        for raw_line in dedented.splitlines():
            lines.append(f"{body_indent}{raw_line}" if raw_line else "")
    lines.append(f"{body_indent}return {output_var}")
    return "\n".join(lines) + "\n"


@dataclass(frozen=True, kw_only=True)
class ExtractSiblingOverrideBlockOperation(RepositorySourceReprovedOperation):
    """Extract a repeated 2-statement chained block across sibling overrides into one shared helper."""

    operation_key_value: ClassVar[str] = "extract_sibling_override_block"
    target: SourceRewriteTarget = codemod_payload_field(
        PayloadRecordValueCodec(SourceRewriteTarget)
    )
    occurrences: tuple[SiblingBlockOccurrenceSpec, ...] = codemod_payload_field(
        PayloadRecordArrayValueCodec(SiblingBlockOccurrenceSpec)
    )

    def source_edits_from_snapshot(
        self,
        snapshot: CodemodSourceSnapshot,
    ) -> tuple[NominalSourceEdit, ...]:
        if len(self.occurrences) < 2:
            raise NeedsInput(
                "extract_sibling_override_block requires at least 2 sibling occurrences",
                NeededInput.PROOF,
            )
        ancestor = ResolvedClassTarget.from_rewrite_target(snapshot, self.target)
        file_paths = {occ.file_path for occ in self.occurrences}
        if len(file_paths) != 1:
            raise NeedsInput(
                f"sibling overrides of `{ancestor.qualname}.{self.occurrences[0].method_name}` span multiple files; "
                f"extract a shared capability mixin in source",
                NeededInput.SOURCE_CHANGE,
            )
        file_path = next(iter(file_paths))
        module_node = snapshot.module_nodes_by_file_path.get(file_path)
        source_text = snapshot.sources_by_file_path.get(file_path)
        if module_node is None or source_text is None:
            raise NeedsInput(f"source `{file_path}` is unavailable", NeededInput.PROOF)
        mod_globals = _module_global_names(module_node)
        geometry = SourceTextGeometry(source_text)

        resolved_siblings: list[tuple[ResolvedClassTarget, FunctionNode, _ExtractedBlockCandidate]] = []
        for occ in self.occurrences:
            sib = ResolvedClassTarget.from_rewrite_target(
                snapshot,
                SourceRewriteTarget(file_path=occ.file_path, qualname=occ.class_qualname),
            )
            if "." in sib.qualname:
                raise NeedsInput(
                    f"sibling class `{sib.qualname}` is nested; extract in source",
                    NeededInput.SOURCE_CHANGE,
                )
            func = _find_method_in_class(sib.node, occ.method_name)
            if func is None:
                raise NeedsInput(
                    f"method `{occ.method_name}` not found on `{sib.qualname}`",
                    NeededInput.PROOF,
                )
            matching = [
                blk
                for blk in _chained_blocks_in_method(func, mod_globals)
                if blk.s1.lineno == occ.first_stmt_line
            ]
            if len(matching) != 1:
                raise NeedsInput(
                    f"chained block at `{sib.qualname}.{occ.method_name}:{occ.first_stmt_line}` is no longer unique",
                    NeededInput.PROOF,
                )
            resolved_siblings.append((sib, func, matching[0]))

        first_sib, first_func, first_blk = resolved_siblings[0]
        binding = _method_binding_kind(first_func)
        for sib, func, blk in resolved_siblings[1:]:
            if blk.key_dump != first_blk.key_dump or type(_method_binding_kind(func)) is not type(binding):
                raise NeedsInput(
                    f"sibling blocks in `{first_sib.qualname}` and `{sib.qualname}` do not share identical syntax and binding",
                    NeededInput.PROOF,
                )

        first_params = _ordered_method_params(first_func)
        receiver_name = binding.receiver_from_params(first_params)
        non_receiver_params = tuple(p for p in first_blk.input_params if p != receiver_name)

        class_index = snapshot.required_class_family_index
        anc_sym = class_index.symbol_for(file_path=ancestor.file_path, qualname=ancestor.qualname)
        if anc_sym is None:
            raise NeedsInput(f"ancestor `{ancestor.qualname}` missing from class index", NeededInput.PROOF)
        sib_syms = {
            class_index.symbol_for(file_path=sib.file_path, qualname=sib.qualname)
            for sib, _, _ in resolved_siblings
        }
        other_overriders = [
            sym
            for sym, cls in class_index.classes_by_symbol.items()
            if sym not in sib_syms
            and sym != anc_sym
            and anc_sym in class_index.ancestor_symbols(sym)
            and _find_method_in_class(cls.node, first_func.name) is not None
        ]

        taken_member_names: set[str] = set(_class_defined_names(ancestor.node))
        for sib, _, _ in resolved_siblings:
            taken_member_names.update(_class_defined_names(sib.node))
        helper_name = _pick_helper_name(first_blk.output_var, frozenset(taken_member_names))

        s1_start = geometry.line_anchor_offset(first_blk.s1.lineno)
        s1_end_line = first_blk.s1.end_lineno or first_blk.s1.lineno
        s1_end = (
            geometry.line_anchor_offset(s1_end_line + 1)
            if s1_end_line < len(geometry.lines)
            else len(geometry.source)
        )
        s2_start = geometry.line_anchor_offset(first_blk.s2.lineno)
        s2_end_line = first_blk.s2.end_lineno or first_blk.s2.lineno
        s2_end = (
            geometry.line_anchor_offset(s2_end_line + 1)
            if s2_end_line < len(geometry.lines)
            else len(geometry.source)
        )
        s1_source = geometry.source[s1_start:s1_end]
        s2_source = geometry.source[s2_start:s2_end]

        rationale = self.rationale_text(
            f"Extract repeated `{first_blk.output_var}` block from sibling overrides of "
            f"`{ancestor.qualname}.{first_func.name}` into `{helper_name}`."
        )

        replacements: list[SourceTextSpanReplacement] = []
        insertions: list[SourceInsertion] = []

        if not other_overriders and ancestor.file_path == file_path:
            # Every overriding sibling shares this block and ancestor lives in this file: hoist onto ancestor.
            owner_name = ancestor.name
            anc_body_indent = geometry.line_indent(
                geometry.line_anchor_offset(ancestor.node.body[0].lineno)
            )
            method_src = "\n" + _render_helper_method_lines(
                binding=binding,
                helper_name=helper_name,
                receiver_name=receiver_name or "self",
                non_receiver_params=non_receiver_params,
                s1_source=s1_source,
                s2_source=s2_source,
                output_var=first_blk.output_var,
                indent=anc_body_indent,
            )
            anc_end_line = ancestor.node.end_lineno or ancestor.node.lineno
            insertions.append(
                SourceInsertion(
                    file_path=file_path,
                    insertion_line=anc_end_line + 1,
                    inserted_lines=SourceTargetEditor.source_lines(method_src),
                    declared_member_names=(helper_name,),
                    rationale=rationale,
                )
            )
        else:
            # Strict subset of siblings: declare a sound zero-base capability mixin (Paper1 Thm 4.6).
            mixin_name = _pick_mixin_name(
                first_blk.output_var,
                first_func.name,
                mod_globals,
            )
            owner_name = mixin_name
            method_src = _render_helper_method_lines(
                binding=binding,
                helper_name=helper_name,
                receiver_name=receiver_name or "self",
                non_receiver_params=non_receiver_params,
                s1_source=s1_source,
                s2_source=s2_source,
                output_var=first_blk.output_var,
                indent="    ",
            )
            mixin_src = f"class {mixin_name}:\n{method_src}\n\n"
            earliest_sib_line = min(
                statement_start_line(sib.node)
                for sib, _, _ in resolved_siblings
            )
            insertions.append(
                SourceInsertion(
                    file_path=file_path,
                    insertion_line=earliest_sib_line,
                    inserted_lines=SourceTargetEditor.source_lines(mixin_src),
                    declared_member_names=(mixin_name,),
                    rationale=rationale,
                )
            )
            for sib, _, _ in resolved_siblings:
                replacements.append(_prepend_base_edit(geometry, sib.node, mixin_name))

        call_args = ", ".join(non_receiver_params)
        for sib, func, blk in resolved_siblings:
            sib_params = _ordered_method_params(func)
            sib_receiver = binding.receiver_from_params(sib_params)
            prefix = binding.call_prefix(sib_receiver, owner_name)
            blk_start_line = blk.s1.lineno
            blk_end_line = blk.s2.end_lineno or blk.s2.lineno
            blk_start_off = geometry.line_anchor_offset(blk_start_line)
            blk_end_off = (
                geometry.line_anchor_offset(blk_end_line + 1)
                if blk_end_line < len(geometry.lines)
                else len(geometry.source)
            )
            indent = geometry.line_indent(blk_start_off)
            call_line = f"{indent}{blk.output_var} = {prefix}.{helper_name}({call_args})\n"
            replacements.append(
                SourceTextSpanReplacement.from_offsets(
                    start_offset=blk_start_off,
                    end_offset=blk_end_off,
                    replacement_source=call_line,
                )
            )

        body_edit = geometry.nominal_edit(
            file_path=file_path,
            replacements=tuple(sorted(replacements, key=lambda r: (r.start_offset, r.end_offset))),
            rationale=rationale,
        )
        return (body_edit, *insertions)


class SiblingOverrideBlockFindingRecipeSynthesizer(
    FindingRecipeSynthesizer,
    SiblingOverrideBlockConcept,
):
    """Synthesize `extract_sibling_override_block` recipes for repeated chained sibling blocks."""

    def action_keys_for_finding(
        self,
        finding: RefactorFinding,
    ) -> tuple[FindingRecipeActionKey, ...]:
        return FindingRecipeActionKey.from_finding_file_subjects(
            finding,
            tuple(
                (loc.file_path, f"{loc.symbol}@{loc.line}")
                for loc in finding.evidence[:-1]
            ),
        )

    def evaluate_recipe_for_finding(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext | None = None,
    ) -> FindingRecipeEvaluation:
        if context is None or len(finding.evidence) < 3:
            return self.rejected_evaluation(
                "extracting a sibling override block requires at least 2 sibling sites and the declaring ancestor",
                (NeededInput.PROOF,),
            )
        ancestor_loc = finding.evidence[-1]
        sibling_locs = finding.evidence[:-1]
        if "." not in ancestor_loc.symbol:
            return self.rejected_evaluation(
                "ancestor evidence must name `Ancestor.method`",
                (NeededInput.PROOF,),
            )
        ancestor_qualname, method_name = ancestor_loc.symbol.rsplit(".", 1)
        snapshot = context.execution_snapshot()
        try:
            anc_resolved = context.resolve_source_paths((ancestor_loc.file_path,))
        except ValueError:
            return self.rejected_evaluation(
                "ancestor source path could not be resolved",
                (NeededInput.PROOF,),
            )
        if len(anc_resolved) != 1:
            return self.rejected_evaluation(
                "ancestor source path did not resolve uniquely",
                (NeededInput.PROOF,),
            )
        anc_path = next(iter(anc_resolved))
        occ_specs: list[SiblingBlockOccurrenceSpec] = []
        for loc in sibling_locs:
            if "." not in loc.symbol:
                return self.rejected_evaluation(
                    f"sibling evidence `{loc.symbol}` must name `Class.method`",
                    (NeededInput.PROOF,),
                )
            sib_qual, sib_method = loc.symbol.rsplit(".", 1)
            try:
                resolved = context.resolve_source_paths((loc.file_path,))
            except ValueError:
                return self.rejected_evaluation(
                    f"sibling source path `{loc.file_path}` could not be resolved",
                    (NeededInput.PROOF,),
                )
            if len(resolved) != 1:
                return self.rejected_evaluation(
                    f"sibling source path `{loc.file_path}` did not resolve uniquely",
                    (NeededInput.PROOF,),
                )
            occ_specs.append(
                SiblingBlockOccurrenceSpec(
                    file_path=next(iter(resolved)),
                    class_qualname=sib_qual,
                    method_name=sib_method,
                    first_stmt_line=loc.line,
                )
            )

        ancestor_target = SourceRewriteTarget.for_symbol(anc_path, ancestor_qualname)
        operation = ExtractSiblingOverrideBlockOperation(
            target=ancestor_target,
            occurrences=tuple(occ_specs),
        )
        try:
            resolved_ancestor = ResolvedClassTarget.from_rewrite_target(snapshot, ancestor_target)
            recipe = (
                RefactorRecipe(
                    recipe_id=f"{finding.stable_id}-{operation.operation_key()}",
                    reason=(
                        f"Extract repeated chained block in sibling overrides of "
                        f"`{ancestor_qualname}.{method_name}` into one shared helper."
                    ),
                )
                .with_authority_claim(
                    AstTargetAuthorityClaim.from_target(
                        resolved_ancestor,
                        authority_kind=SemanticAuthorityKind.CLASS_FAMILY,
                    )
                )
                .with_proved_operation(operation, snapshot)
            )
        except ValueError as error:
            return self.stopped_evaluation(error)
        return self.executable_evaluation(recipe)


__all__ = (
    "ExtractSiblingOverrideBlockOperation",
    "MethodBindingKind",
    "SiblingBlockOccurrenceSpec",
    "SiblingOverrideBlockFindingRecipeSynthesizer",
    "SiblingOverrideBlockSite",
    "find_sibling_override_blocks",
)
