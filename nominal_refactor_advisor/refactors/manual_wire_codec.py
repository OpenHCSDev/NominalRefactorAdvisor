"""Derive hand-rolled dataclass wire codecs from `WireRecord` / `CoercedWireRecord`.

Handles three provably-exact mechanical repairs without altering wire semantics:
1. Delete redundant `_coerce_wire_field` overrides on `CoercedWireRecord` subclasses that
   only dispatch to `<NestedRecord>.from_wire(...)` when the field's declared annotation
   already inherits `CoercedWireRecord` or `WireValue`.
2. Replace pure 1-to-1 scalar `from_wire(cls, raw)` dataclass unpackers with inherited
   `CoercedWireRecord.from_wire`.
3. Replace pure `dataclasses.fields(self)` `to_wire(self)` loops (handling only `Path`,
   `tuple`/`list`, and nested `WireRecord`) with inherited `WireRecord`/`ExactFloatWireRecord`.

Any method performing custom wire normalization (`.strip()`, `.upper()`, `math.isfinite`,
key renames, or extra discriminator keys) stops cleanly with `NeededInput.SOURCE_CHANGE`.
"""

from __future__ import annotations

import ast
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import ClassVar

from metaclass_registry import AutoRegisterMeta

from nominal_refactor_advisor.class_index import (
    CompactClassFamilyIndex,
    CompactClassReferenceResolver,
    CompactIndexedClass,
)
from nominal_refactor_advisor.codemod_imports import ModuleImportMutation
from nominal_refactor_advisor.codemod_payload import (
    PayloadRecordValueCodec,
    RequiredStringPayloadValueCodec,
    codemod_payload_field,
)
from nominal_refactor_advisor.codemod_reproof import (
    RepositorySourceReprovedOperation,
)
from nominal_refactor_advisor.codemod_runtime import (
    CodemodSourceSnapshot,
    FindingRecipeEvaluation,
    RefactorRecipe,
)
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.codemod_source_edits import (
    NominalSourceEdit,
    SourceTextGeometry,
    SourceTextSpanReplacement,
)
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.refactor_concepts import ManualWireCodecConcept
from nominal_refactor_advisor.refactors.finding_recipes import (
    FindingEvidenceActionKeysMixin,
    FindingRecipeSynthesizer,
)
from nominal_refactor_advisor.refactors.subclass_lookup_family import (
    _class_header_offsets,
    _format_class_header,
    _has_exact_two_positional_args,
    _is_docstring_stmt,
    _statement_delete_offsets,
)

_WIRE_RECORD_NAME = "WireRecord"
_COERCED_WIRE_RECORD_NAME = "CoercedWireRecord"
_EXACT_FLOAT_WIRE_RECORD_NAME = "ExactFloatWireRecord"
_WIRE_VALUE_NAME = "WireValue"
_SELF_REGISTERING_WIRE_BASES = frozenset(
    {_COERCED_WIRE_RECORD_NAME, _EXACT_FLOAT_WIRE_RECORD_NAME, _WIRE_VALUE_NAME, "StrictWireRecord"}
)
_SUPPORTED_COERCED_SCALARS = frozenset({"bool", "int", "float", "str", "Path"})
_SUMMARY_SYMBOL_RE = re.compile(r"^`([A-Za-z_][A-Za-z0-9_.]*)\.([A-Za-z_][A-Za-z0-9_]*)` ")


@dataclass(frozen=True)
class _DeclaredDataclassField(ABC):
    """A declared dataclass field, split polymorphically by default presence."""

    name: str
    annotation: ast.expr

    @abstractmethod
    def verify_get_default(self, class_name: str, default_expr: ast.expr) -> None: ...

    @abstractmethod
    def verify_subscript_required(self, class_name: str) -> None: ...


@dataclass(frozen=True)
class _RequiredDataclassField(_DeclaredDataclassField):
    """Dataclass field declared without a default value."""

    def verify_get_default(self, class_name: str, default_expr: ast.expr) -> None:
        del default_expr
        raise NeedsInput(
            f"`{class_name}.from_wire` supplies a fallback default for required field `{self.name}`",
            NeededInput.SOURCE_CHANGE,
        )

    def verify_subscript_required(self, class_name: str) -> None:
        del class_name


@dataclass(frozen=True)
class _DefaultedDataclassField(_DeclaredDataclassField):
    """Dataclass field declared with an explicit default expression."""

    default: ast.expr

    def verify_get_default(self, class_name: str, default_expr: ast.expr) -> None:
        if ast.dump(default_expr) != ast.dump(self.default):
            raise NeedsInput(
                f"`{class_name}.from_wire` default for `{self.name}` differs from the dataclass field default",
                NeededInput.SOURCE_CHANGE,
            )

    def verify_subscript_required(self, class_name: str) -> None:
        raise NeedsInput(
            f"`{class_name}.from_wire` requires key `{self.name}` via subscript while the field has a default",
            NeededInput.SOURCE_CHANGE,
        )


def _declared_dataclass_fields(class_node: ast.ClassDef) -> tuple[_DeclaredDataclassField, ...]:
    result: list[_DeclaredDataclassField] = []
    for stmt in class_node.body:
        match stmt:
            case ast.AnnAssign(target=ast.Name(id=field_name), annotation=ann, value=val):
                ann_names = {
                    node.id for node in ast.walk(ann) if isinstance(node, ast.Name)
                }
                if "ClassVar" in ann_names or "InitVar" in ann_names:
                    continue
                if val is None:
                    result.append(_RequiredDataclassField(name=field_name, annotation=ann))
                else:
                    result.append(
                        _DefaultedDataclassField(name=field_name, annotation=ann, default=val)
                    )
    return tuple(result)


def _inherits_any_named_base(
    class_index: CompactClassFamilyIndex,
    indexed: CompactIndexedClass,
    target_names: frozenset[str],
) -> bool:
    for sym in (indexed.symbol, *class_index.ancestor_symbols(indexed.symbol)):
        ancestor = class_index.class_for(sym)
        if ancestor is not None and ancestor.simple_name in target_names:
            return True
    return any(base.rsplit(".", 1)[-1] in target_names for base in indexed.declared_base_names)


def _module_binds_name(module_node: ast.Module, name: str) -> bool:
    for stmt in module_node.body:
        match stmt:
            case ast.ImportFrom(names=aliases):
                if any((alias.asname or alias.name) == name for alias in aliases):
                    return True
            case ast.ClassDef(name=cls_name) if cls_name == name:
                return True
    return False


def _find_scanned_class_by_name(
    class_index: CompactClassFamilyIndex,
    simple_name: str,
) -> CompactIndexedClass | None:
    matches = sorted(
        (
            indexed
            for indexed in class_index.classes_by_symbol.values()
            if indexed.simple_name == simple_name
        ),
        key=lambda item: item.symbol,
    )
    return matches[0] if len(matches) == 1 else None


def _annotation_simple_name(expr: ast.expr) -> str | None:
    match expr:
        case ast.Name(id=name):
            return name
        case ast.Constant(value=str() as name):
            return name
    return None


@dataclass(frozen=True)
class DeriveWireRecordProof:
    """Source-reproved derivation of a manual dataclass wire method from `WireRecord`."""

    file_path: str
    method_symbol: str
    import_statement: str
    replacements: tuple[SourceTextSpanReplacement, ...]
    detail: str

    def rationale(self) -> str:
        return self.detail

    def edits(
        self,
        snapshot: CodemodSourceSnapshot,
        rationale: str,
    ) -> tuple[NominalSourceEdit, ...]:
        result: list[NominalSourceEdit] = []
        if self.import_statement:
            result.append(
                ModuleImportMutation.from_source(
                    file_path=self.file_path,
                    import_source=self.import_statement,
                    rationale=rationale,
                )
            )
        geometry = SourceTextGeometry(snapshot.sources_by_file_path[self.file_path])
        result.append(
            geometry.nominal_edit(
                file_path=self.file_path,
                replacements=self.replacements,
                rationale=rationale,
            )
        )
        return tuple(result)


class _WireCodecRepairRule(ABC, metaclass=AutoRegisterMeta):
    """Polymorphic repair rule registered by wire codec method name."""

    __registry_key__ = "method_name"
    method_name: ClassVar[str]

    @classmethod
    @abstractmethod
    def prove(
        cls,
        snapshot: CodemodSourceSnapshot,
        file_path: str,
        module_node: ast.Module,
        source_text: str,
        class_indexed: CompactIndexedClass,
        class_node: ast.ClassDef,
        method_node: ast.FunctionDef,
    ) -> DeriveWireRecordProof: ...


class _RedundantCoerceWireFieldRepair(_WireCodecRepairRule):
    """Delete `_coerce_wire_field` overrides that merely forward to a `CoercedWireRecord`/`WireValue` field type."""

    method_name = "_coerce_wire_field"

    @classmethod
    def prove(
        cls,
        snapshot: CodemodSourceSnapshot,
        file_path: str,
        module_node: ast.Module,
        source_text: str,
        class_indexed: CompactIndexedClass,
        class_node: ast.ClassDef,
        method_node: ast.FunctionDef,
    ) -> DeriveWireRecordProof:
        del module_node
        class_index = snapshot.compact_class_index
        if not _inherits_any_named_base(
            class_index, class_indexed, frozenset({_COERCED_WIRE_RECORD_NAME, _EXACT_FLOAT_WIRE_RECORD_NAME})
        ):
            raise NeedsInput(
                f"`{class_node.name}` does not inherit `CoercedWireRecord`; migrate its wire codec in source",
                NeededInput.SOURCE_CHANGE,
            )
        fields_by_name = {f.name: f for f in _declared_dataclass_fields(class_node)}
        body = [
            stmt
            for idx, stmt in enumerate(method_node.body)
            if not (idx == 0 and _is_docstring_stmt(stmt))
        ]
        if len(body) < 2:
            raise NeedsInput(
                f"`{class_node.name}._coerce_wire_field` does not follow the field-guard + super() pattern",
                NeededInput.SOURCE_CHANGE,
            )
        *guards, tail = body
        match tail:
            case ast.Return(
                value=ast.Call(
                    func=ast.Attribute(
                        value=ast.Call(func=ast.Name(id="super"), args=[], keywords=[]),
                        attr="_coerce_wire_field",
                    ),
                )
            ):
                pass
            case _:
                raise NeedsInput(
                    f"`{class_node.name}._coerce_wire_field` tail does not delegate to `super()._coerce_wire_field(...)`",
                    NeededInput.SOURCE_CHANGE,
                )

        class_resolver = CompactClassReferenceResolver.from_index(
            snapshot.compact_class_projections,
            class_index,
        )
        matched_fields: list[str] = []
        for guard in guards:
            field_name, nested_expr = cls._extract_nested_from_wire_guard(guard, class_node.name)
            declared = fields_by_name.get(field_name)
            if declared is None:
                raise NeedsInput(
                    f"`{class_node.name}._coerce_wire_field` switches on undeclared field `{field_name}`",
                    NeededInput.SOURCE_CHANGE,
                )
            ann_source = ast.unparse(declared.annotation)
            nested_source = ast.unparse(nested_expr)
            if ann_source != nested_source:
                raise NeedsInput(
                    f"`{class_node.name}.{field_name}` is annotated `{ann_source}` rather than `{nested_source}`; "
                    "align the field type in source",
                    NeededInput.SOURCE_CHANGE,
                )
            nested_symbol = class_resolver.symbol_for(
                module_name=class_indexed.module_name,
                reference_parts=tuple(nested_source.split(".")),
            )
            nested_indexed = (
                class_index.class_for(nested_symbol) if nested_symbol is not None else None
            )
            if nested_indexed is None or not _inherits_any_named_base(
                class_index, nested_indexed, _SELF_REGISTERING_WIRE_BASES
            ):
                raise NeedsInput(
                    f"`{nested_source}` does not inherit `CoercedWireRecord`/`WireValue`; "
                    "make the field type own its wire form in source",
                    NeededInput.SOURCE_CHANGE,
                )
            matched_fields.append(field_name)

        geometry = SourceTextGeometry(source_text)
        start, end, text = _statement_delete_offsets(
            geometry,
            method_node,
            class_node.body,
            frozenset({id(method_node)}),
        )
        return DeriveWireRecordProof(
            file_path=file_path,
            method_symbol=f"{class_node.name}.{method_node.name}",
            import_statement="",
            replacements=(
                SourceTextSpanReplacement.from_offsets(
                    start_offset=start,
                    end_offset=end,
                    replacement_source=text,
                ),
            ),
            detail=(
                f"Delete redundant `{class_node.name}._coerce_wire_field` for "
                f"{', '.join(repr(f) for f in matched_fields)}; `CoercedWireRecord` "
                "already derives decoding from the field's declared wire type."
            ),
        )

    @classmethod
    def _extract_nested_from_wire_guard(
        cls,
        stmt: ast.stmt,
        class_name: str,
    ) -> tuple[str, ast.expr]:
        match stmt:
            case ast.If(
                test=ast.Compare(
                    left=ast.Name(id="name"),
                    ops=[ast.Eq()],
                    comparators=[ast.Constant(value=str() as field_name)],
                ),
                body=[
                    ast.Return(
                        value=ast.Call(
                            func=ast.Attribute(value=nested_cls, attr="from_wire"),
                            args=[arg_expr],
                            keywords=[],
                        )
                    )
                ],
                orelse=[],
            ):
                if cls._is_coerced_mapping_arg(arg_expr):
                    return field_name, nested_cls
        raise NeedsInput(
            f"`{class_name}._coerce_wire_field` performs custom field normalization; "
            "declare a `WireValue` field type in source",
            NeededInput.SOURCE_CHANGE,
        )

    @staticmethod
    def _is_coerced_mapping_arg(expr: ast.expr) -> bool:
        match expr:
            case ast.Name(id="raw_value"):
                return True
            case ast.IfExp(
                test=ast.Call(
                    func=ast.Name(id="isinstance"),
                    args=[ast.Name(id="raw_value"), ast.Name(id="Mapping" | "dict")],
                    keywords=[],
                ),
                body=ast.Name(id="raw_value"),
                orelse=ast.Dict(keys=[], values=[]),
            ):
                return True
        return False


class _PureFromWireRepair(_WireCodecRepairRule):
    """Replace 1-to-1 scalar dataclass `from_wire` unpackers with inherited `CoercedWireRecord`."""

    method_name = "from_wire"

    @classmethod
    def prove(
        cls,
        snapshot: CodemodSourceSnapshot,
        file_path: str,
        module_node: ast.Module,
        source_text: str,
        class_indexed: CompactIndexedClass,
        class_node: ast.ClassDef,
        method_node: ast.FunctionDef,
    ) -> DeriveWireRecordProof:
        if not _has_exact_two_positional_args(method_node.args):
            raise NeedsInput(
                f"`{class_node.name}.from_wire` takes extra arguments beyond `(cls, raw)`; "
                "cannot derive directly from `CoercedWireRecord`",
                NeededInput.SOURCE_CHANGE,
            )
        raw_param = method_node.args.args[1].arg
        body = [
            stmt
            for idx, stmt in enumerate(method_node.body)
            if not (idx == 0 and _is_docstring_stmt(stmt))
        ]
        if len(body) != 1:
            raise NeedsInput(
                f"`{class_node.name}.from_wire` has custom preprocessing statements; "
                "migrate wire decoding in source",
                NeededInput.SOURCE_CHANGE,
            )
        match body[0]:
            case ast.Return(
                value=ast.Call(func=ast.Name(id="cls"), args=[], keywords=keywords)
            ) if keywords:
                pass
            case _:
                raise NeedsInput(
                    f"`{class_node.name}.from_wire` is not a direct `return cls(...)` keyword constructor",
                    NeededInput.SOURCE_CHANGE,
                )

        declared_fields = _declared_dataclass_fields(class_node)
        fields_by_name = {f.name: f for f in declared_fields}
        seen_kw_names: set[str] = set()
        for kw in keywords:
            match kw:
                case ast.keyword(arg=str() as kw_name, value=kw_val) if kw_name in fields_by_name:
                    seen_kw_names.add(kw_name)
                    cls._verify_pure_scalar_field_unpack(
                        class_node.name, raw_param, fields_by_name[kw_name], kw_val
                    )
                case _:
                    raise NeedsInput(
                        f"`{class_node.name}.from_wire` passes non-field keyword `{kw.arg}`",
                        NeededInput.SOURCE_CHANGE,
                    )

        if seen_kw_names != set(fields_by_name):
            missing = sorted(set(fields_by_name) - seen_kw_names)
            raise NeedsInput(
                f"`{class_node.name}.from_wire` omits declared field(s) {', '.join(missing)}",
                NeededInput.SOURCE_CHANGE,
            )

        class_index = snapshot.compact_class_index
        coerced_base = _find_scanned_class_by_name(class_index, _COERCED_WIRE_RECORD_NAME)
        if coerced_base is None:
            raise NeedsInput(
                f"no unique `{_COERCED_WIRE_RECORD_NAME}` base class found in this repository",
                NeededInput.SOURCE_CHANGE,
            )
        if any(kw.arg == "metaclass" for kw in class_node.keywords):
            raise NeedsInput(
                f"`{class_node.name}` declares a custom metaclass; add `{_COERCED_WIRE_RECORD_NAME}` in source",
                NeededInput.SOURCE_CHANGE,
            )

        geometry = SourceTextGeometry(source_text)
        raw_edits: list[tuple[int, int, str]] = []
        import_stmt = ""
        already_inherits = _inherits_any_named_base(
            class_index,
            class_indexed,
            frozenset({_COERCED_WIRE_RECORD_NAME, _EXACT_FLOAT_WIRE_RECORD_NAME}),
        )
        if not already_inherits:
            if coerced_base.module_name != class_indexed.module_name and not _module_binds_name(
                module_node, _COERCED_WIRE_RECORD_NAME
            ):
                import_stmt = f"from {coerced_base.module_name} import {_COERCED_WIRE_RECORD_NAME}"
            hdr_start, hdr_end = _class_header_offsets(geometry, class_node)
            new_bases = [*(ast.unparse(b) for b in class_node.bases), _COERCED_WIRE_RECORD_NAME]
            new_keywords = [ast.unparse(kw) for kw in class_node.keywords]
            raw_edits.append(
                (hdr_start, hdr_end, _format_class_header(class_node, new_bases, new_keywords))
            )

        del_start, del_end, del_text = _statement_delete_offsets(
            geometry,
            method_node,
            class_node.body,
            frozenset({id(method_node)}),
        )
        raw_edits.append((del_start, del_end, del_text))
        raw_edits.sort(key=lambda item: (item[0], item[1]))
        return DeriveWireRecordProof(
            file_path=file_path,
            method_symbol=f"{class_node.name}.{method_node.name}",
            import_statement=import_stmt,
            replacements=tuple(
                SourceTextSpanReplacement.from_offsets(
                    start_offset=s,
                    end_offset=e,
                    replacement_source=t,
                )
                for s, e, t in raw_edits
            ),
            detail=(
                f"Inherit `{_COERCED_WIRE_RECORD_NAME}` on `{class_node.name}` and delete "
                "the redundant 1-to-1 scalar `from_wire` unpacker."
            ),
        )

    @staticmethod
    def _verify_pure_scalar_field_unpack(
        class_name: str,
        raw_param: str,
        field_decl: _DeclaredDataclassField,
        value_expr: ast.expr,
    ) -> None:
        ann_name = _annotation_simple_name(field_decl.annotation)
        if ann_name not in _SUPPORTED_COERCED_SCALARS:
            raise NeedsInput(
                f"`{class_name}.{field_decl.name}` has non-scalar annotation `{ast.unparse(field_decl.annotation)}`; "
                "verify `CoercedWireRecord` compatibility in source",
                NeededInput.SOURCE_CHANGE,
            )
        match value_expr:
            case ast.Call(
                func=ast.Name(id=coercer_name),
                args=[inner_expr],
                keywords=[],
            ) if coercer_name == ann_name:
                pass
            case _:
                raise NeedsInput(
                    f"`{class_name}.from_wire` applies custom transform `{ast.unparse(value_expr)}` "
                    f"to `{field_decl.name}`",
                    NeededInput.SOURCE_CHANGE,
                )
        match inner_expr:
            case ast.Call(
                func=ast.Attribute(value=ast.Name(id=recv), attr="get"),
                args=[ast.Constant(value=str() as key_name), default_expr],
                keywords=[],
            ) if recv == raw_param and key_name == field_decl.name:
                field_decl.verify_get_default(class_name, default_expr)
                return
            case ast.Subscript(
                value=ast.Name(id=recv),
                slice=ast.Constant(value=str() as key_name),
            ) if recv == raw_param and key_name == field_decl.name:
                field_decl.verify_subscript_required(class_name)
                return
        raise NeedsInput(
            f"`{class_name}.from_wire` reads `{field_decl.name}` via non-standard expression `{ast.unparse(inner_expr)}`",
            NeededInput.SOURCE_CHANGE,
        )


class _CustomWireMethodRepair(_WireCodecRepairRule):
    """Stop cleanly on custom wire methods whose semantics must move to `WireRecord`/`WireValue` in source."""

    @classmethod
    def prove(
        cls,
        snapshot: CodemodSourceSnapshot,
        file_path: str,
        module_node: ast.Module,
        source_text: str,
        class_indexed: CompactIndexedClass,
        class_node: ast.ClassDef,
        method_node: ast.FunctionDef,
    ) -> DeriveWireRecordProof:
        del snapshot, file_path, module_node, source_text, class_indexed
        raise NeedsInput(
            f"`{class_node.name}.{method_node.name}` has custom wire-shape or caller semantics; "
            "inherit `WireRecord`/`CoercedWireRecord` and migrate custom transforms to `WireValue` field types in source",
            NeededInput.SOURCE_CHANGE,
        )


class _PureToWireRepair(_CustomWireMethodRepair):
    """Handler for custom `to_wire` methods."""

    method_name = "to_wire"


class _PureFromPayloadRepair(_CustomWireMethodRepair):
    """Handler for custom `from_payload` methods."""

    method_name = "from_payload"


def _prove_manual_wire_codec(
    snapshot: CodemodSourceSnapshot,
    target: SourceRewriteTarget,
    method_name: str,
) -> DeriveWireRecordProof:
    _target_id, digest, target_node = snapshot.target_node_for_rewrite_target(target)
    file_path = digest.file_path
    module_node = snapshot.module_nodes_by_file_path.get(file_path)
    source_text = snapshot.sources_by_file_path.get(file_path)
    if module_node is None or source_text is None:
        raise NeedsInput(f"source for {file_path} is unavailable", NeededInput.PROOF)
    class_node: ast.ClassDef | None = None
    if isinstance(target_node, ast.ClassDef):
        class_node = target_node
    else:
        for node in ast.walk(module_node):
            if isinstance(node, ast.ClassDef) and any(
                item is target_node for item in node.body
            ):
                class_node = node
                break
    if class_node is None:
        raise NeedsInput(
            f"enclosing dataclass for `{method_name}` not found in {file_path}",
            NeededInput.PROOF,
        )
    method_node = next(
        (
            stmt
            for stmt in class_node.body
            if isinstance(stmt, ast.FunctionDef) and stmt.name == method_name
        ),
        None,
    )
    if method_node is None:
        raise NeedsInput(
            f"method `{class_node.name}.{method_name}` not found",
            NeededInput.PROOF,
        )
    class_indexed = next(
        (
            indexed
            for indexed in snapshot.compact_class_index.classes_by_symbol.values()
            if indexed.file_path == file_path
            and indexed.simple_name == class_node.name
            and abs(indexed.line - class_node.lineno) <= 5
        ),
        None,
    )
    if class_indexed is None:
        raise NeedsInput(
            f"could not resolve `{class_node.name}` in compact class index",
            NeededInput.PROOF,
        )
    rule = _WireCodecRepairRule.__registry__.get(method_name)
    if rule is None:
        raise NeedsInput(
            f"no wire-codec derivation rule registered for `{method_name}`",
            NeededInput.SOURCE_CHANGE,
        )
    return rule.prove(
        snapshot,
        file_path,
        module_node,
        source_text,
        class_indexed,
        class_node,
        method_node,
    )


@dataclass(frozen=True, kw_only=True)
class DeriveWireRecordOperation(RepositorySourceReprovedOperation):
    """Replace a provably-redundant manual dataclass wire method with `WireRecord`/`CoercedWireRecord`."""

    operation_key_value: ClassVar[str] = "derive_wire_record"
    target: SourceRewriteTarget = codemod_payload_field(
        PayloadRecordValueCodec(SourceRewriteTarget)
    )
    method_name: str = codemod_payload_field(RequiredStringPayloadValueCodec())

    def source_edits_from_snapshot(
        self, snapshot: CodemodSourceSnapshot
    ) -> tuple[NominalSourceEdit, ...]:
        proof = _prove_manual_wire_codec(snapshot, self.target, self.method_name)
        return proof.edits(snapshot, self.rationale_text(proof.rationale()))


class ManualWireCodecFindingRecipeSynthesizer(
    FindingEvidenceActionKeysMixin,
    FindingRecipeSynthesizer,
    ManualWireCodecConcept,
):
    """Synthesize `WireRecord`/`CoercedWireRecord` codemods for `manual_wire_codec` findings."""

    def evaluate_recipe_for_finding(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext | None = None,
    ) -> FindingRecipeEvaluation:
        if context is None or not finding.evidence:
            return self.rejected_evaluation(
                "manual wire codec derivation needs source context and method evidence",
                (NeededInput.PROOF,),
            )
        match = _SUMMARY_SYMBOL_RE.match(finding.summary)
        if match is None:
            return self.rejected_evaluation(
                "could not extract class and method name from manual_wire_codec summary",
                (NeededInput.PROOF,),
            )
        _class_name, method_name = match.group(1), match.group(2)
        loc = finding.evidence[0]
        snapshot = context.execution_snapshot()
        enclosing = snapshot.source_index.targets_by_file.smallest_enclosing_target(
            loc.file_path,
            loc.line,
            loc.line,
        )
        target = (
            SourceRewriteTarget(target_id=enclosing.target_id)
            if enclosing is not None
            else SourceRewriteTarget(
                file_path=loc.file_path,
                target_qualname=loc.symbol,
            )
        )
        try:
            proof = _prove_manual_wire_codec(snapshot, target, method_name)
            operation = DeriveWireRecordOperation(
                target=target,
                method_name=method_name,
            )
            recipe = RefactorRecipe(
                recipe_id=f"{finding.stable_id}-{operation.operation_key()}",
                reason=proof.rationale(),
            ).with_proved_operation(operation, snapshot)
        except ValueError as error:
            return self.stopped_evaluation(error)
        return self.executable_evaluation(recipe)


__all__ = (
    "DeriveWireRecordOperation",
    "DeriveWireRecordProof",
    "ManualWireCodecFindingRecipeSynthesizer",
)
