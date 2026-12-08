"""Hoist structurally identical sibling methods onto their common base with ClassVar residue.

When sibling subclasses of a scanned base implement the exact same method body
differing only in pure constant literals (e.g. a label or numeric constant), the
shared algorithm moves once onto the common base reading `self.<CLASSVAR>`, each
sibling declares its constant `ClassVar`, and every duplicate method body goes.
"""

from __future__ import annotations

import ast
import copy
import keyword as keyword_module
from abc import ABC
from collections.abc import Sequence
from dataclasses import dataclass
from typing import ClassVar

from nominal_refactor_advisor.codemod_imports import ModuleImportMutation
from nominal_refactor_advisor.codemod_payload import (
    PayloadRecordArrayValueCodec,
    PayloadRecordValueCodec,
    RequiredStringPayloadValueCodec,
    StringArrayPayloadValueCodec,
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
    SourceTextGeometry,
    SourceTextSpanReplacement,
)
from nominal_refactor_advisor.models import RefactorFinding, RepeatedMethodMetrics
from nominal_refactor_advisor.fresh_names import require_fresh_declaration_name
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.refactor_concepts import SemanticOverlapMethodConcept
from nominal_refactor_advisor.refactors.class_overlap import source_rewrite_target
from nominal_refactor_advisor.refactors.finding_recipes import (
    FindingEvidenceActionKeysMixin,
    FindingRecipeSynthesizer,
)
from nominal_refactor_advisor.refactors.restated_overrides import NamespaceReaders
from nominal_refactor_advisor.local_dataflow import FunctionNode, names_stored_in
from nominal_refactor_advisor.refactors.type_test_dispatch import (
    _class_append_edits,
    _cross_module_imports_for_body,
    _render_indented_statements,
)

_ConstantValue = str | int | float | bool | bytes | None
_PRIMITIVE_CONSTANT_TYPES = (str, int, float, bool, bytes, type(None))


@dataclass(frozen=True)
class _ConstantResidueSlot:
    """One varying constant expression position across sibling methods."""

    placeholder_name: str
    values: tuple[_ConstantValue, ...]

    @property
    def type_annotation(self) -> str:
        names: list[str] = []
        seen: set[str] = set()
        has_none = False
        for value in self.values:
            if value is None:
                has_none = True
                continue
            type_name = type(value).__name__
            if type_name not in seen:
                seen.add(type_name)
                names.append(type_name)
        names.sort()
        if has_none:
            names.append("None")
        return " | ".join(names) if names else "object"

    @property
    def prefers_label_suffix(self) -> bool:
        return all(type(value) is str for value in self.values)


def _find_direct_method(
    class_node: ast.ClassDef, method_name: str
) -> FunctionNode | None:
    for stmt in class_node.body:
        if (
            isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef))
            and stmt.name == method_name
        ):
            return stmt
    return None


def _is_abstractmethod_stub(method: FunctionNode) -> bool:
    if len(method.decorator_list) != 1:
        return False
    dec = method.decorator_list[0]
    has_abstract = (isinstance(dec, ast.Name) and dec.id == "abstractmethod") or (
        isinstance(dec, ast.Attribute) and dec.attr == "abstractmethod"
    )
    if not has_abstract:
        return False
    stmts = list(method.body)
    if (
        stmts
        and isinstance(stmts[0], ast.Expr)
        and isinstance(stmts[0].value, ast.Constant)
        and isinstance(stmts[0].value.value, str)
    ):
        stmts = stmts[1:]
    if not stmts:
        return True
    if len(stmts) != 1:
        return False
    only = stmts[0]
    if isinstance(only, ast.Pass):
        return True
    return (
        isinstance(only, ast.Expr)
        and isinstance(only.value, ast.Constant)
        and only.value.value is Ellipsis
    )


def _signature_key(method: FunctionNode) -> str:
    return (
        f"{type(method).__name__}:"
        f"{ast.dump(method.args)}:"
        f"{ast.dump(method.returns) if method.returns is not None else 'None'}:"
        f"{tuple(ast.dump(dec) for dec in method.decorator_list)}"
    )


def _method_uses_super_or_class_cell(method: FunctionNode) -> bool:
    for node in ast.walk(method):
        match node:
            case ast.Call(func=ast.Name(id="super")):
                return True
            case ast.Name(id="__class__"):
                return True
    return False


def _strip_leading_docstring(statements: Sequence[ast.stmt]) -> tuple[ast.stmt, ...]:
    if (
        statements
        and isinstance(statements[0], ast.Expr)
        and isinstance(statements[0].value, ast.Constant)
        and isinstance(statements[0].value.value, str)
    ):
        return tuple(statements[1:])
    return tuple(statements)


def _constant_key(value: object) -> tuple[type, object]:
    return (type(value), value)


def _anti_unify_bodies(
    bodies: Sequence[tuple[ast.stmt, ...]],
    self_param: str,
) -> tuple[tuple[ast.stmt, ...], tuple[_ConstantResidueSlot, ...]]:
    """Anti-unify `bodies` into one template AST plus constant-only `ClassVar` slots."""

    if not bodies or any(len(body) != len(bodies[0]) for body in bodies):
        raise NeedsInput(
            "sibling methods have different statement counts; pure ClassVar hoisting does not apply",
            NeededInput.OPERATION,
        )

    slots: list[_ConstantResidueSlot] = []
    slot_by_key: dict[tuple[tuple[type, object], ...], str] = {}

    def _unify_node(
        nodes: Sequence[ast.AST],
        *,
        allow_constant_slot: bool,
        inside_joined_str: bool = False,
    ) -> ast.AST:
        first = nodes[0]
        if (
            allow_constant_slot
            and all(isinstance(node, ast.Constant) for node in nodes)
            and all(
                isinstance(node.value, _PRIMITIVE_CONSTANT_TYPES)
                for node in nodes
                if isinstance(node, ast.Constant)
            )
        ):
            values = tuple(
                node.value
                for node in nodes
                if isinstance(node, ast.Constant)
                and isinstance(node.value, _PRIMITIVE_CONSTANT_TYPES)
            )
            keys = tuple(_constant_key(value) for value in values)
            if len(set(keys)) == 1:
                return copy.deepcopy(first)
            placeholder = slot_by_key.get(keys)
            if placeholder is None:
                placeholder = f"__nra_overlap_slot_{len(slots)}__"
                slot_by_key[keys] = placeholder
                slots.append(
                    _ConstantResidueSlot(
                        placeholder_name=placeholder,
                        values=values,
                    )
                )
            attr_node = ast.Attribute(
                value=ast.Name(id=self_param, ctx=ast.Load()),
                attr=placeholder,
                ctx=ast.Load(),
            )
            if inside_joined_str:
                return ast.FormattedValue(
                    value=attr_node,
                    conversion=-1,
                    format_spec=None,
                )
            return attr_node

        node_type = type(first)
        if any(type(node) is not node_type for node in nodes):
            raise NeedsInput(
                "sibling methods vary outside constant literals; hook/property factoring needs a separate operation",
                NeededInput.OPERATION,
            )

        rebuilt_fields: dict[str, object] = {}
        child_allows_slot = not isinstance(first, ast.MatchValue)
        child_in_joined_str = isinstance(first, ast.JoinedStr)
        for field_name in node_type._fields:
            field_values = tuple(getattr(node, field_name) for node in nodes)
            sample = field_values[0]
            if isinstance(sample, list):
                if any(
                    not isinstance(val, list) or len(val) != len(sample)
                    for val in field_values
                ):
                    raise NeedsInput(
                        "sibling methods differ structurally; hook/property factoring needs a separate operation",
                        NeededInput.OPERATION,
                    )
                rebuilt_list: list[object] = []
                for idx in range(len(sample)):
                    elem_group = tuple(val[idx] for val in field_values)
                    if all(isinstance(elem, ast.AST) for elem in elem_group):
                        rebuilt_list.append(
                            _unify_node(
                                elem_group,
                                allow_constant_slot=(
                                    child_allows_slot
                                    and isinstance(elem_group[0], ast.expr)
                                ),
                                inside_joined_str=(
                                    child_in_joined_str and field_name == "values"
                                ),
                            )
                        )
                    elif all(elem is None for elem in elem_group):
                        rebuilt_list.append(None)
                    elif len({elem for elem in elem_group}) == 1:
                        rebuilt_list.append(elem_group[0])
                    else:
                        raise NeedsInput(
                            "sibling methods differ in non-constant syntax; hook/property factoring needs a separate operation",
                            NeededInput.OPERATION,
                        )
                rebuilt_fields[field_name] = rebuilt_list
            elif isinstance(sample, ast.AST):
                if any(not isinstance(val, ast.AST) for val in field_values):
                    raise NeedsInput(
                        "sibling methods differ structurally; hook/property factoring needs a separate operation",
                        NeededInput.OPERATION,
                    )
                rebuilt_fields[field_name] = _unify_node(
                    field_values,
                    allow_constant_slot=(
                        child_allows_slot and isinstance(sample, ast.expr)
                    ),
                )
            elif all(val is None for val in field_values):
                rebuilt_fields[field_name] = None
            elif len({_constant_key(val) for val in field_values}) == 1:
                rebuilt_fields[field_name] = sample
            else:
                raise NeedsInput(
                    "sibling methods differ in non-constant attributes; hook/property factoring needs a separate operation",
                    NeededInput.OPERATION,
                )
        return node_type(**rebuilt_fields)

    template_stmts: list[ast.stmt] = []
    for stmt_idx in range(len(bodies[0])):
        stmt_group = tuple(body[stmt_idx] for body in bodies)
        unified = _unify_node(stmt_group, allow_constant_slot=False)
        if not isinstance(unified, ast.stmt):
            raise NeedsInput(
                "unified template node is not a statement",
                NeededInput.PROOF,
            )
        template_stmts.append(unified)

    if not slots:
        raise NeedsInput(
            "sibling methods have no varying constant residue; use exact method promotion instead",
            NeededInput.OPERATION,
        )
    return tuple(template_stmts), tuple(slots)


def _substitute_placeholders(
    statements: Sequence[ast.stmt],
    mapping: dict[str, str],
) -> tuple[ast.stmt, ...]:
    cloned = [copy.deepcopy(stmt) for stmt in statements]
    for stmt in cloned:
        for node in ast.walk(stmt):
            if isinstance(node, ast.Attribute) and node.attr in mapping:
                node.attr = mapping[node.attr]
        ast.fix_missing_locations(stmt)
    return tuple(cloned)


def _render_method_from_template(
    template_method: FunctionNode,
    template_body: tuple[ast.stmt, ...],
) -> str:
    prefix = "async def" if isinstance(template_method, ast.AsyncFunctionDef) else "def"
    args_src = ast.unparse(template_method.args)
    ret_src = (
        f" -> {ast.unparse(template_method.returns)}"
        if template_method.returns is not None
        else ""
    )
    header = f"{prefix} {template_method.name}({args_src}){ret_src}:"
    body_lines = _render_indented_statements(template_body, "    ")
    return "\n".join((header, *body_lines))


def _allocate_classvar_names(
    method_name: str,
    slots: tuple[_ConstantResidueSlot, ...],
    forbidden: frozenset[str],
) -> tuple[str, ...]:
    used = set(forbidden)
    allocated: list[str] = []
    stem = method_name.lstrip("_").upper() or "METHOD"
    for slot in slots:
        suffix = "LABEL" if slot.prefers_label_suffix else "VALUE"
        base = f"{stem}_{suffix}"
        alternatives = (
            (f"{stem}_KEY", f"{stem}_TOKEN", f"{stem}_DETAIL")
            if slot.prefers_label_suffix
            else (f"{stem}_SETTING", f"{stem}_DEFAULT", f"{stem}_CONSTANT")
        )
        candidate = require_fresh_declaration_name(
            base,
            used,
            kind="ClassVar",
            alternatives=alternatives,
        )
        used.add(candidate)
        allocated.append(candidate)
    return tuple(allocated)


def _needs_classvar_import(snapshot: CodemodSourceSnapshot, file_path: str) -> bool:
    parsed = snapshot.parsed_module_for_source_path(file_path)
    witness = snapshot.module_binding_proof.reference_or_builtin_witness_at(
        parsed, ast.Name(id="ClassVar", ctx=ast.Load()), line=parsed.module.body[-1].lineno + 1 if parsed.module.body else 1
    )
    if witness is not None:
        return witness.qualified_name != "typing.ClassVar"
    for stmt in parsed.module.body:
        match stmt:
            case ast.ImportFrom(module="typing", names=aliases):
                if any((alias.asname or alias.name) == "ClassVar" for alias in aliases):
                    return False
    return True


@dataclass(frozen=True)
class SemanticOverlapMethodProof:
    """Proof that sibling methods share one exact template with pure ClassVar constant residue."""

    base: ResolvedClassTarget
    base_symbol: str
    method_name: str
    siblings: tuple[ResolvedClassTarget, ...]
    sibling_methods: tuple[FunctionNode, ...]
    base_abstract_method: FunctionNode | None
    template_body: tuple[ast.stmt, ...]
    slots: tuple[_ConstantResidueSlot, ...]
    classvar_names: tuple[str, ...]
    import_edits: tuple[NominalSourceEdit, ...]

    @classmethod
    def proved(
        cls,
        snapshot: CodemodSourceSnapshot,
        base_target: SourceRewriteTarget,
        method_name: str,
        sibling_targets: tuple[SourceRewriteTarget, ...],
        classvar_names: tuple[str, ...] = (),
    ) -> SemanticOverlapMethodProof:
        if len(sibling_targets) < 2:
            raise NeedsInput(
                "semantic overlap factoring requires at least 2 sibling classes",
                NeededInput.PROOF,
            )
        base = ResolvedClassTarget.from_rewrite_target(snapshot, base_target)
        base_symbol = base.required_symbol(snapshot)
        index = snapshot.overlap_class_index
        classes = index.classes_by_symbol
        if base_symbol not in classes:
            raise NeedsInput(
                f"base `{base.qualname}` is not in the scanned class index",
                NeededInput.PROOF,
            )

        siblings: list[ResolvedClassTarget] = []
        sibling_symbols: list[str] = []
        sibling_methods: list[FunctionNode] = []
        base_descendants = index.descendant_symbols(base_symbol)
        seen_sibling_symbols: set[str] = set()
        for target in sibling_targets:
            sib = ResolvedClassTarget.from_rewrite_target(snapshot, target)
            sib_sym = sib.required_symbol(snapshot)
            if sib_sym in seen_sibling_symbols:
                continue
            seen_sibling_symbols.add(sib_sym)
            if sib_sym not in base_descendants:
                raise NeedsInput(
                    f"`{sib.qualname}` does not inherit from `{base.qualname}`",
                    NeededInput.PROOF,
                )
            method = _find_direct_method(sib.node, method_name)
            if method is None:
                raise NeedsInput(
                    f"`{sib.qualname}` does not directly declare `{method_name}`",
                    NeededInput.PROOF,
                )
            if method.decorator_list:
                raise NeedsInput(
                    f"`{sib.qualname}.{method_name}` is decorated; pure ClassVar hoisting supports plain instance methods only",
                    NeededInput.OPERATION,
                )
            if _method_uses_super_or_class_cell(method):
                raise NeedsInput(
                    f"`{sib.qualname}.{method_name}` uses `super()` or `__class__`",
                    NeededInput.SOURCE_CHANGE,
                )
            siblings.append(sib)
            sibling_symbols.append(sib_sym)
            sibling_methods.append(method)

        if len(siblings) < 2:
            raise NeedsInput(
                "semantic overlap factoring requires at least 2 distinct sibling classes",
                NeededInput.PROOF,
            )

        first_sig = _signature_key(sibling_methods[0])
        if any(_signature_key(method) != first_sig for method in sibling_methods[1:]):
            raise NeedsInput(
                f"sibling `{method_name}` signatures disagree across `{base.qualname}`",
                NeededInput.SOURCE_CHANGE,
            )
        positional = (*sibling_methods[0].args.posonlyargs, *sibling_methods[0].args.args)
        if not positional:
            raise NeedsInput(
                f"`{method_name}` has no receiver parameter",
                NeededInput.PROOF,
            )
        self_param = positional[0].arg

        # Base must either not define `method_name` or define only an abstract stub with matching args.
        existing_base_method = _find_direct_method(base.node, method_name)
        base_abstract_method: FunctionNode | None = None
        if existing_base_method is not None:
            if not _is_abstractmethod_stub(existing_base_method):
                raise NeedsInput(
                    f"base `{base.qualname}` already defines a concrete `{method_name}`",
                    NeededInput.SOURCE_CHANGE,
                )
            base_abstract_method = existing_base_method
        elif method_name in base.bound_names:
            raise NeedsInput(
                f"base `{base.qualname}` already binds `{method_name}`",
                NeededInput.SOURCE_CHANGE,
            )

        # Closed-family safety: every scanned descendant of `base` outside `siblings` must either
        # subclass one of `siblings` or override `method_name` below `base`.
        sibling_symbol_set = frozenset(sibling_symbols)
        covered_by_siblings: set[str] = set(sibling_symbol_set)
        for sym in sibling_symbols:
            covered_by_siblings.update(index.descendant_symbols(sym))
        for desc_sym in sorted(base_descendants):
            if desc_sym in covered_by_siblings:
                continue
            desc_indexed = classes.get(desc_sym)
            if desc_indexed is None:
                continue
            if method_name in desc_indexed.member_binding_names:
                continue
            # Check whether an intermediate ancestor strictly below `base` binds `method_name`.
            anc_below = set(index.ancestor_symbols(desc_sym)) & set(base_descendants)
            if any(
                (anc_cls := classes.get(anc)) is not None
                and method_name in anc_cls.member_binding_names
                for anc in anc_below
            ):
                continue
            raise NeedsInput(
                f"non-target descendant `{desc_indexed.qualname}` of `{base.qualname}` neither "
                f"overrides `{method_name}` nor subclasses the overlapping siblings",
                NeededInput.SOURCE_CHANGE,
            )

        stripped_bodies = tuple(
            _strip_leading_docstring(method.body) for method in sibling_methods
        )
        if any(not body for body in stripped_bodies):
            raise NeedsInput(
                f"`{method_name}` has an empty body after stripping docstring",
                NeededInput.PROOF,
            )
        raw_template, slots = _anti_unify_bodies(stripped_bodies, self_param)

        # Collect all member names across `base`'s closed family (ancestors + base + descendants).
        family_bound_names: set[str] = set(base.bound_names)
        for sym in (
            *index.ancestor_symbols(base_symbol),
            *base_descendants,
        ):
            indexed = classes.get(sym)
            if indexed is not None:
                family_bound_names.update(indexed.member_binding_names)

        if classvar_names:
            if len(classvar_names) != len(slots):
                raise NeedsInput(
                    f"expected {len(slots)} ClassVar name(s), got {len(classvar_names)}",
                    NeededInput.OWNER_PICK,
                )
            for name in classvar_names:
                if (
                    not name.isidentifier()
                    or keyword_module.iskeyword(name)
                    or (name.startswith("__") and name.endswith("__"))
                    or name in family_bound_names
                ):
                    raise NeedsInput(
                        f"`{name}` is invalid or collides with an existing member in `{base.qualname}`'s family",
                        NeededInput.OWNER_PICK,
                    )
            final_classvar_names = classvar_names
        else:
            final_classvar_names = _allocate_classvar_names(
                method_name, slots, frozenset(family_bound_names)
            )

        placeholder_map = {
            slot.placeholder_name: cv_name
            for slot, cv_name in zip(slots, final_classvar_names, strict=True)
        }
        template_body = _substitute_placeholders(raw_template, placeholder_map)

        # Verify no __dict__/vars() reader breaks when each sibling drops `method_name`.
        namespace_readers = NamespaceReaders(snapshot)
        for sib_sym in sibling_symbols:
            sib_indexed = classes[sib_sym]
            namespace_readers.require_unread(sib_indexed, frozenset({method_name}))

        # Verify cross-module imports for the hoisted method body into `base.file_path`.
        param_names = frozenset(
            arg.arg
            for arg in ast.walk(sibling_methods[0].args)
            if isinstance(arg, ast.arg)
        )
        local_exclusions = param_names | names_stored_in(template_body)
        import_edits: list[NominalSourceEdit] = []
        rationale = (
            f"Hoist shared `{method_name}` onto `{base.qualname}` with ClassVar "
            f"{', '.join(f'`{name}`' for name in final_classvar_names)}."
        )
        if _needs_classvar_import(snapshot, base.file_path):
            import_edits.append(
                ModuleImportMutation.from_source(
                    file_path=base.file_path,
                    import_source="from typing import ClassVar",
                    rationale=rationale,
                )
            )
        source_module = snapshot.parsed_module_for_source_path(siblings[0].file_path)
        if source_module.file_path != base.file_path:
            import_edits.extend(
                _cross_module_imports_for_body(
                    snapshot,
                    source_module,
                    sibling_methods[0].lineno,
                    base,
                    template_body,
                    local_exclusions,
                    rationale=rationale,
                )
            )
        # Ensure all siblings bind every free name identically to siblings[0] if cross-module.
        for sib, sib_method in zip(siblings[1:], sibling_methods[1:], strict=True):
            sib_module = snapshot.parsed_module_for_source_path(sib.file_path)
            if sib_module.file_path == source_module.file_path:
                continue
            extra = _cross_module_imports_for_body(
                snapshot,
                sib_module,
                sib_method.lineno,
                base,
                template_body,
                local_exclusions,
                rationale=rationale,
            )
            for item in extra:
                if item not in import_edits:
                    import_edits.append(item)

        return cls(
            base=base,
            base_symbol=base_symbol,
            method_name=method_name,
            siblings=tuple(siblings),
            sibling_methods=tuple(sibling_methods),
            base_abstract_method=base_abstract_method,
            template_body=template_body,
            slots=slots,
            classvar_names=final_classvar_names,
            import_edits=tuple(import_edits),
        )

    def rationale(self) -> str:
        return (
            f"Hoist shared `{self.method_name}` across {len(self.siblings)} sibling(s) "
            f"onto `{self.base.qualname}` parameterized by ClassVar "
            f"{', '.join(f'`{name}`' for name in self.classvar_names)}."
        )

    def edits(
        self, snapshot: CodemodSourceSnapshot, rationale: str
    ) -> tuple[NominalSourceEdit, ...]:
        method_source = _render_method_from_template(
            self.sibling_methods[0], self.template_body
        )
        classvar_decls = "\n".join(
            f"{cv_name}: ClassVar[{slot.type_annotation}]"
            for cv_name, slot in zip(self.classvar_names, self.slots, strict=True)
        )

        edits: list[NominalSourceEdit] = list(self.import_edits)
        base_geometry = SourceTextGeometry(snapshot.sources_by_file_path[self.base.file_path])

        if self.base_abstract_method is None:
            appended_block = f"{classvar_decls}\n\n{method_source}"
            edits.extend(
                _class_append_edits(
                    self.base.file_path,
                    base_geometry,
                    self.base.node,
                    appended_block,
                    member_names=(*self.classvar_names, self.method_name),
                    rationale=rationale,
                )
            )
        else:
            # Replace the `@abstractmethod` stub (including its decorator line) with ClassVar decls + concrete method.
            first_line = min(
                decorator.lineno for decorator in self.base_abstract_method.decorator_list
            )
            start, _ = base_geometry.line_span_offsets(first_line, first_line)
            _, end = base_geometry.required_node_offsets(self.base_abstract_method)
            indent = " " * self.base_abstract_method.col_offset
            rendered_lines: list[str] = []
            for line in f"{classvar_decls}\n\n{method_source}".splitlines():
                rendered_lines.append(f"{indent}{line}" if line else "")
            replacement_text = "\n".join(rendered_lines)
            edits.append(
                base_geometry.nominal_edit(
                    file_path=self.base.file_path,
                    replacements=(
                        SourceTextSpanReplacement.from_offsets(
                            start_offset=start,
                            end_offset=end,
                            replacement_source=replacement_text,
                        ),
                    ),
                    rationale=rationale,
                )
            )

        # Group sibling replacements per file so multi-sibling files emit one atomic mutation.
        replacements_by_file: dict[str, list[SourceTextSpanReplacement]] = {}
        for sib_idx, (sib, sib_method) in enumerate(
            zip(self.siblings, self.sibling_methods, strict=True)
        ):
            sib_geometry = SourceTextGeometry(snapshot.sources_by_file_path[sib.file_path])
            start, end = sib_geometry.required_node_offsets(sib_method)
            indent = " " * sib_method.col_offset
            assign_lines = [
                f"{cv_name} = {ast.unparse(ast.Constant(value=slot.values[sib_idx]))}"
                for cv_name, slot in zip(self.classvar_names, self.slots, strict=True)
            ]
            replacement_text = ("\n" + indent).join(assign_lines)
            replacements_by_file.setdefault(sib.file_path, []).append(
                SourceTextSpanReplacement.from_offsets(
                    start_offset=start,
                    end_offset=end,
                    replacement_source=replacement_text,
                )
            )

        for file_path, file_replacements in replacements_by_file.items():
            file_geometry = SourceTextGeometry(snapshot.sources_by_file_path[file_path])
            edits.append(
                file_geometry.nominal_edit(
                    file_path=file_path,
                    replacements=tuple(file_replacements),
                    rationale=rationale,
                )
            )
        return tuple(edits)


@dataclass(frozen=True, kw_only=True)
class FactorSemanticOverlapMethodOperation(RepositorySourceReprovedOperation):
    """Hoist one shared sibling method onto its common base with ClassVar constant residue."""

    operation_key_value: ClassVar[str] = "factor_semantic_overlap_method"
    target: SourceRewriteTarget = codemod_payload_field(
        PayloadRecordValueCodec(SourceRewriteTarget)
    )
    method_name: str = codemod_payload_field(RequiredStringPayloadValueCodec())
    sibling_targets: tuple[SourceRewriteTarget, ...] = codemod_payload_field(
        PayloadRecordArrayValueCodec(SourceRewriteTarget)
    )
    classvar_names: tuple[str, ...] = codemod_payload_field(
        StringArrayPayloadValueCodec()
    )

    def source_edits_from_snapshot(
        self, snapshot: CodemodSourceSnapshot
    ) -> tuple[NominalSourceEdit, ...]:
        proof = SemanticOverlapMethodProof.proved(
            snapshot,
            self.target,
            self.method_name,
            self.sibling_targets,
            self.classvar_names,
        )
        return proof.edits(snapshot, self.rationale_text(proof.rationale()))


def _common_lowest_base_symbol(
    snapshot: CodemodSourceSnapshot,
    sibling_symbols: tuple[str, ...],
) -> str | None:
    index = snapshot.overlap_class_index
    classes = index.classes_by_symbol
    common = set(index.ancestor_symbols(sibling_symbols[0]))
    for sym in sibling_symbols[1:]:
        common &= set(index.ancestor_symbols(sym))
    scanned_common = [sym for sym in common if sym in classes]
    if not scanned_common:
        return None
    # Keep the most specific (deepest) common ancestors: those with no descendant in `scanned_common`.
    most_specific = [
        sym
        for sym in scanned_common
        if not (set(index.descendant_symbols(sym)) & set(scanned_common))
    ]
    if len(most_specific) == 1:
        return most_specific[0]
    return None


class SemanticOverlapMethodFindingRecipeSynthesizer(
    FindingEvidenceActionKeysMixin,
    FindingRecipeSynthesizer,
    SemanticOverlapMethodConcept,
    ABC,
):
    """Turn a constant-residue `semantic_overlap_method` finding into a ClassVar-hoisting codemod."""

    def evaluate_recipe_for_finding(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext | None = None,
    ) -> FindingRecipeEvaluation:
        if context is None or not isinstance(finding.metrics, RepeatedMethodMetrics):
            return self.rejected_evaluation(
                "factoring a semantic-overlap method needs source context and repeated-method metrics",
                (NeededInput.PROOF,),
            )
        method_names = {
            symbol.rpartition(".")[2]
            for symbol in finding.metrics.method_symbols
            if "." in symbol
        }
        if len(method_names) != 1:
            return self.rejected_evaluation(
                "semantic-overlap finding must name exactly one method",
                (NeededInput.PROOF,),
            )
        (method_name,) = tuple(method_names)
        if len(finding.evidence) < 2:
            return self.rejected_evaluation(
                "semantic-overlap finding carries fewer than 2 sibling locations",
                (NeededInput.PROOF,),
            )

        snapshot = context.execution_snapshot()
        classes = snapshot.overlap_class_index.classes_by_symbol
        sibling_targets: list[SourceRewriteTarget] = []
        sibling_symbols: list[str] = []
        for location in finding.evidence:
            matches = [
                indexed
                for indexed in classes.values()
                if indexed.file_path == location.file_path
                and (
                    indexed.qualname == location.symbol
                    or indexed.simple_name == location.symbol
                )
                and abs(indexed.line - location.line) <= 5
            ]
            if len(matches) != 1:
                matches = [
                    indexed
                    for indexed in classes.values()
                    if indexed.file_path == location.file_path
                    and (
                        indexed.qualname == location.symbol
                        or indexed.simple_name == location.symbol
                    )
                ]
            if len(matches) != 1:
                return self.rejected_evaluation(
                    f"sibling class `{location.symbol}` at {location.file_path}:{location.line} "
                    "does not resolve uniquely",
                    (NeededInput.PROOF,),
                )
            sibling_targets.append(source_rewrite_target(matches[0]))
            sibling_symbols.append(matches[0].symbol)

        base_symbol = _common_lowest_base_symbol(snapshot, tuple(sibling_symbols))
        if base_symbol is None:
            return self.rejected_evaluation(
                "overlapping siblings have no unique lowest scanned base class",
                (NeededInput.PROOF,),
            )
        base_target = source_rewrite_target(classes[base_symbol])

        try:
            proof = SemanticOverlapMethodProof.proved(
                snapshot,
                base_target,
                method_name,
                tuple(sibling_targets),
            )
            operation = FactorSemanticOverlapMethodOperation(
                target=base_target,
                method_name=method_name,
                sibling_targets=tuple(sibling_targets),
                classvar_names=proof.classvar_names,
            )
            recipe = RefactorRecipe(
                recipe_id=f"{finding.stable_id}-{operation.operation_key()}",
                reason=proof.rationale(),
            ).with_proved_operation(operation, snapshot)
        except ValueError as error:
            return self.stopped_evaluation(error)
        return self.executable_evaluation(recipe)


__all__ = (
    "FactorSemanticOverlapMethodOperation",
    "SemanticOverlapMethodFindingRecipeSynthesizer",
    "SemanticOverlapMethodProof",
)
