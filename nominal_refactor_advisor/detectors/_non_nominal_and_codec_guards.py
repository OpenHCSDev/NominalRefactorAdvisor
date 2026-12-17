"""Detect FieldCodec container-dataclass landmines (P168) and non-nominal declarations (P169-P170).

All three detectors share one cached single-pass AST projection (`NonNominalAndCodecModuleFamily`):
1. `MappingDataclassCodecLandmineDetector` (P168): flags `@dataclass` classes inheriting a
   codec-intercepted container (`Mapping`, `MutableMapping`, `dict`, `list`, `tuple`, `frozenset`)
   without `WireValue`/`FieldRepresentation` when passed to or transitively embedded in a
   `FieldCodec` / `TypedTable` / `LockedStore` record.
2. `NonNominalRecordDeclarationDetector` (P169): flags internal `TypedDict` (outside PEP 692
   `Unpack[...]` / `**kwargs` unpacking) and non-Numba `NamedTuple` domain records that cannot
   participate in nominal multiple-inheritance MRO factoring.
3. `FreeFunctionReceiverClusterDetector` (P170): flags non-test modules declaring `>= 4`
   top-level functions taking the same module-declared nominal class as parameter 1.
"""

from __future__ import annotations

import ast
from abc import abstractmethod
from collections import defaultdict, deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from nominal_refactor_advisor.ast_projection import (
    AstNodeVisitor,
    ExpressionReference,
    LoadContextProbe,
    ShallowAstNodeProbe,
)
from nominal_refactor_advisor.ast_tools import (
    CollectedFamily,
    CollectedFamilyCacheContext,
    ParsedModule,
    ParsedModuleSet,
    collect_family_items,
)
from nominal_refactor_advisor.class_index import (
    CompactClassFamilyIndex,
    CompactIndexedClass,
    CompactModuleClassProjectionFamily,
)
from nominal_refactor_advisor.declared_family import DeclaredFamily
from nominal_refactor_advisor.detectors._base import (
    CompactClassIndexMultiProjectionDetector,
    CompactProjectionGroups,
    DetectorConfig,
    finding_spec_template,
)
from nominal_refactor_advisor.detectors._relocation_escapes import is_test_module_path
from nominal_refactor_advisor.models import RefactorFinding, SourceLocation
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag

_CODEC_INTERCEPTED_CONTAINER_BASES: frozenset[str] = frozenset(
    {"Mapping", "MutableMapping", "dict", "list", "tuple", "frozenset"}
)
_WIRE_REPRESENTATION_BASES: frozenset[str] = frozenset(
    {"WireValue", "WireForm", "FieldRepresentation"}
)
_CODEC_BOUND_RECORD_BASES: frozenset[str] = frozenset(
    {DeclaredFamily.__name__, "ToolRequest", "Command", "ProducedRow", "ServedRequest"}
)
_CODEC_OWNER_NAMES: frozenset[str] = frozenset({"FieldCodec"})
_CODEC_TARGET_CLASS_METHODS: frozenset[str] = frozenset(
    {"decode", "record_schema", "schema_for"}
)
_CODEC_VALUE_METHODS: frozenset[str] = frozenset({"encode", "project"})
_CODEC_BOUNDARY_CALLS: frozenset[str] = frozenset(
    {"compile_decoder", "TypedTable", "LockedStore"}
)
_CODEC_KEYWORD_ARG_NAMES: frozenset[str] = frozenset(
    {"record_type", "record", "model", "schema", "target", "annotation"}
)
_CODEC_IMPORT_MARKERS: frozenset[str] = frozenset(
    {"FieldCodec", "compile_decoder", "TypedTable", "LockedStore", "field_codec"}
)
_NUMBA_IMPORT_ROOTS: frozenset[str] = frozenset({"numba"})
_NUMBA_DECORATOR_NAMES: frozenset[str] = frozenset(
    {"njit", "jit", "cfunc", "vectorize", "guvectorize"}
)
_EXCLUDED_RECEIVER_BASES: frozenset[str] = frozenset(
    {"Protocol", "TypedDict", "BaseException", "Exception"}
)
_EXCLUDED_FREE_FUNC_DECORATORS: frozenset[str] = frozenset(
    {"overload", "singledispatch", "fixture", "contextmanager", "asynccontextmanager"}
)
_EXCLUDED_RECEIVER_CONTAINERS: frozenset[str] = frozenset(
    {
        "Optional",
        "Union",
        "type",
        "Sequence",
        "Iterable",
        "list",
        "tuple",
        "set",
        "frozenset",
        "Mapping",
        "dict",
    }
)
_MUTABLE_CONTAINER_TYPES: frozenset[str] = frozenset(
    {"dict", "Dict", "list", "List", "set", "Set", "MutableMapping", "MutableSequence", "MutableSet"}
)
_SKIPPED_ANNOTATION_SUBSCRIPTS: frozenset[str] = frozenset({"ClassVar", "Literal"})
_FIRST_ARG_ANNOTATION_SUBSCRIPTS: frozenset[str] = frozenset({"Annotated"})
_TOTAL_KEYWORD_NAMES: frozenset[str] = frozenset({"total"})
_QUOTE_PREFIXES: frozenset[str] = frozenset({"'", '"'})
_MIN_NAMEDTUPLE_FIELDS = 3
_MIN_FREE_FUNCTION_RECEIVER_CLUSTER = 4


@dataclass(frozen=True)
class CodecTargetReference:
    """One direct codec boundary reference to a class name."""

    target_name: str
    line: int
    label: str


@dataclass(frozen=True, slots=True)
class DataclassFieldTypeRef:
    """Referenced type names in one direct dataclass field annotation."""

    class_name: str
    field_name: str
    line: int
    referenced_names: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class StructuralRecordItem:
    """Shared coordinates of a top-level structural record declaration."""

    class_name: str
    line: int
    field_count: int


@dataclass(frozen=True)
class StructuralDictRecord(StructuralRecordItem):
    """One top-level `TypedDict` declaration."""

    is_total_false: bool


@dataclass(frozen=True)
class StructuralTupleRecord(StructuralRecordItem):
    """One top-level `NamedTuple` declaration."""

    has_mutable_field: bool


@dataclass(frozen=True)
class ReceiverFreeFuncItem:
    """One top-level function taking a same-module nominal class as parameter 1."""

    receiver_class: str
    func_name: str
    line: int


@dataclass(frozen=True)
class NonNominalAndCodecModuleProjection:
    """Compact cached per-module facts for P168, P169, and P170."""

    file_path: str
    module_name: str
    is_test_module: bool
    uses_field_codec: bool
    uses_numba: bool
    codec_targets: tuple[CodecTargetReference, ...]
    field_type_refs: tuple[DataclassFieldTypeRef, ...]
    dict_records: tuple[StructuralDictRecord, ...]
    tuple_records: tuple[StructuralTupleRecord, ...]
    kwargs_unpacked_types: frozenset[str]
    receiver_free_funcs: tuple[ReceiverFreeFuncItem, ...]


class _StringConstantNameProbe(ShallowAstNodeProbe):
    """Extract a leaf identifier from a quoted forward-reference string literal."""

    def __init__(self) -> None:
        self.name = ""

    def visit_Constant(self, node: ast.Constant) -> None:
        unparsed = ast.unparse(node)
        if unparsed[:1] in _QUOTE_PREFIXES:
            raw = ast.literal_eval(unparsed)
            cleaned = raw.strip().split("[", 1)[0]
            self.name = cleaned.rsplit(".", 1)[-1]


class _AnnotationNamesCollector(ast.NodeVisitor):
    """Collect type-identifier leaves inside a type annotation expression."""

    def __init__(self) -> None:
        self.names: list[str] = []

    def visit_Name(self, node: ast.Name) -> None:
        self.names.append(node.id)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        self.names.append(node.attr)

    def visit_Subscript(self, node: ast.Subscript) -> None:
        base = _leaf_name(node.value)
        if base in _SKIPPED_ANNOTATION_SUBSCRIPTS:
            return
        if base in _FIRST_ARG_ANNOTATION_SUBSCRIPTS:
            first_probe = _FirstTupleElementProbe()
            first_probe.visit(node.slice)
            self.visit(first_probe.element or node.slice)
            return
        self.visit(node.value)
        self.visit(node.slice)

    def visit_Constant(self, node: ast.Constant) -> None:
        unparsed = ast.unparse(node)
        if unparsed[:1] not in _QUOTE_PREFIXES:
            return
        raw = ast.literal_eval(unparsed)
        try:
            parsed = ast.parse(raw, mode="eval").body
        except SyntaxError:
            return
        self.visit(parsed)


class _FirstTupleElementProbe(ShallowAstNodeProbe):
    """Return the first element when a node is a non-empty `ast.Tuple`."""

    def __init__(self) -> None:
        self.element: ast.expr | None = None

    def visit_Tuple(self, node: ast.Tuple) -> None:
        if node.elts:
            self.element = node.elts[0]


class _ConstantFalseProbe(ShallowAstNodeProbe):
    """Detect literal `False` in `TypedDict(..., total=False)`."""

    def __init__(self) -> None:
        self.is_false = False

    def visit_Constant(self, node: ast.Constant) -> None:
        if node.value is False:
            self.is_false = True


class _ExcludedReceiverAnnotationProbe(ShallowAstNodeProbe):
    """Detect union or container-wrapped first-parameter annotations."""

    def __init__(self) -> None:
        self.excluded = False

    def visit_BinOp(self, node: ast.BinOp) -> None:
        del node
        self.excluded = True

    def visit_Subscript(self, node: ast.Subscript) -> None:
        if _leaf_name(node.value) in _EXCLUDED_RECEIVER_CONTAINERS:
            self.excluded = True


class _NameLoadProbe(AstNodeVisitor):
    """Check whether a specific identifier is loaded inside a function body."""

    def __init__(self, target: str) -> None:
        self._target = target
        self.found = False

    def visit_Name(self, node: ast.Name) -> None:
        if node.id == self._target and LoadContextProbe.is_load_context(node.ctx):
            self.found = True


class _ClassBodyFieldCollector(ShallowAstNodeProbe):
    """Collect direct annotated fields of a top-level class without descending into nested defs."""

    def __init__(self) -> None:
        self.fields: list[tuple[str, int, ast.expr]] = []

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if _is_classvar_annotation(node.annotation):
            return
        field_name = ExpressionReference.decoded(node.target).identifier
        if field_name:
            self.fields.append((field_name, node.lineno, node.annotation))


class _KwargsUnpackExprProbe(ShallowAstNodeProbe):
    """Resolve `**expr` to any typed variable or function return type name."""

    def __init__(
        self,
        local_var_types: dict[str, str],
        func_return_types: dict[str, str],
        out: set[str],
    ) -> None:
        self._local_var_types = local_var_types
        self._func_return_types = func_return_types
        self._out = out

    def visit_Name(self, node: ast.Name) -> None:
        if node.id in self._local_var_types:
            self._out.add(self._local_var_types[node.id])

    def visit_Call(self, node: ast.Call) -> None:
        callee = _leaf_name(node.func)
        if callee in self._func_return_types:
            self._out.add(self._func_return_types[callee])
        elif callee and callee[0].isupper():
            self._out.add(callee)


class _CodecValueArgProbe(ShallowAstNodeProbe):
    """Extract the target class name from `FieldCodec.encode(Cls(...))` / `encode(var)`."""

    def __init__(self, local_var_types: dict[str, str]) -> None:
        self._local_var_types = local_var_types
        self.class_name = ""

    def visit_Call(self, node: ast.Call) -> None:
        ctor_name = _leaf_name(node.func)
        if ctor_name and ctor_name[0].isupper():
            self.class_name = ctor_name

    def visit_Name(self, node: ast.Name) -> None:
        if node.id in self._local_var_types:
            self.class_name = self._local_var_types[node.id]


class _CodecCallFuncProbe(ShallowAstNodeProbe):
    """Recognize `FieldCodec.<method>(...)` vs `compile_decoder`/`TypedTable`/`LockedStore`."""

    def __init__(self) -> None:
        self.codec_method = ""
        self.boundary_callee = ""

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if _leaf_name(node.value) in _CODEC_OWNER_NAMES:
            self.codec_method = node.attr
        elif node.attr in _CODEC_BOUNDARY_CALLS:
            self.boundary_callee = node.attr

    def visit_Name(self, node: ast.Name) -> None:
        if node.id in _CODEC_BOUNDARY_CALLS:
            self.boundary_callee = node.id


class _TopLevelIndexProbe(ShallowAstNodeProbe):
    """Pre-index same-module nominal class names and top-level function return types."""

    def __init__(self) -> None:
        self.same_module_nominal_classes: set[str] = set()
        self.func_return_types: dict[str, str] = {}

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        bases = _class_base_names(node)
        if not any(b in _EXCLUDED_RECEIVER_BASES for b in bases):
            self.same_module_nominal_classes.add(node.name)

    def _record_function_return(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        if node.returns:
            ret_name = _leaf_name(node.returns)
            if ret_name:
                self.func_return_types[node.name] = ret_name

    visit_FunctionDef = _record_function_return
    visit_AsyncFunctionDef = _record_function_return


class _TopLevelDeclInspector(ShallowAstNodeProbe):
    """Inspect top-level class and function declarations in one pass."""

    def __init__(self, collector: _ModuleNonNominalCodecCollector) -> None:
        self._collector = collector

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._collector.inspect_top_level_class(node)

    def _inspect_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        self._collector.inspect_top_level_function(node)

    visit_FunctionDef = _inspect_function
    visit_AsyncFunctionDef = _inspect_function


def _leaf_name(expr: ast.expr) -> str:
    terminal = ExpressionReference.decoded(expr).terminal_name
    if terminal:
        return terminal
    probe = _StringConstantNameProbe()
    probe.visit(expr)
    return probe.name


def _decorator_name(expr: ast.expr) -> str:
    return ExpressionReference.decoded(expr).called_name


def _collect_annotation_type_names(expr: ast.expr) -> tuple[str, ...]:
    collector = _AnnotationNamesCollector()
    collector.visit(expr)
    return tuple(dict.fromkeys(collector.names))


def _is_dataclass_classdef(node: ast.ClassDef) -> bool:
    return any(_decorator_name(dec) == "dataclass" for dec in node.decorator_list)


def _is_classvar_annotation(annotation: ast.expr) -> bool:
    return _leaf_name(annotation) == "ClassVar"


def _class_base_names(node: ast.ClassDef) -> tuple[str, ...]:
    return tuple(name for base in node.bases if (name := _leaf_name(base)))


def _is_total_false_typeddict(node: ast.ClassDef) -> bool:
    for kw in node.keywords:
        if kw.arg in _TOTAL_KEYWORD_NAMES:
            probe = _ConstantFalseProbe()
            probe.visit(kw.value)
            if probe.is_false:
                return True
    return False


def _has_excluded_free_func_decorator(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
) -> bool:
    return any(_decorator_name(dec) in _EXCLUDED_FREE_FUNC_DECORATORS for dec in node.decorator_list)


def _annotation_contains_mutable_container(annotation: ast.expr) -> bool:
    return any(name in _MUTABLE_CONTAINER_TYPES for name in _collect_annotation_type_names(annotation))


class _ModuleNonNominalCodecCollector(AstNodeVisitor):
    """Single-pass AST collector for P168, P169, and P170 module facts."""

    def __init__(self, module: ast.Module) -> None:
        self.uses_field_codec = False
        self.uses_numba = False
        self.codec_targets: list[CodecTargetReference] = []
        self.field_type_refs: list[DataclassFieldTypeRef] = []
        self.dict_records: list[StructuralDictRecord] = []
        self.tuple_records: list[StructuralTupleRecord] = []
        self.kwargs_unpacked_types: set[str] = set()
        self.receiver_free_funcs: list[ReceiverFreeFuncItem] = []

        self._local_var_types: dict[str, str] = {}
        index_probe = _TopLevelIndexProbe()
        for stmt in module.body:
            index_probe.visit(stmt)
        self._same_module_nominal_classes = index_probe.same_module_nominal_classes
        self._func_return_types = index_probe.func_return_types

    def collect(self, module: ast.Module) -> None:
        decl_inspector = _TopLevelDeclInspector(self)
        for stmt in module.body:
            decl_inspector.visit(stmt)
        self.visit(module)

    def inspect_top_level_class(self, node: ast.ClassDef) -> None:
        bases = _class_base_names(node)
        is_dc = _is_dataclass_classdef(node)
        is_td = "TypedDict" in bases
        is_nt = "NamedTuple" in bases
        if not (is_dc or is_td or is_nt):
            return
        body_fields = _ClassBodyFieldCollector()
        for body_stmt in node.body:
            body_fields.visit(body_stmt)
        if is_dc:
            for field_name, field_line, ann in body_fields.fields:
                refs = _collect_annotation_type_names(ann)
                if refs:
                    self.field_type_refs.append(
                        DataclassFieldTypeRef(
                            class_name=node.name,
                            field_name=field_name,
                            line=field_line,
                            referenced_names=refs,
                        )
                    )
        field_count = len(body_fields.fields)
        if field_count == 0:
            return
        if is_td:
            self.dict_records.append(
                StructuralDictRecord(
                    class_name=node.name,
                    line=node.lineno,
                    field_count=field_count,
                    is_total_false=_is_total_false_typeddict(node),
                )
            )
        elif is_nt:
            has_mutable = any(
                _annotation_contains_mutable_container(ann) for _, _, ann in body_fields.fields
            )
            self.tuple_records.append(
                StructuralTupleRecord(
                    class_name=node.name,
                    line=node.lineno,
                    field_count=field_count,
                    has_mutable_field=has_mutable,
                )
            )

    def inspect_top_level_function(
        self, node: ast.FunctionDef | ast.AsyncFunctionDef
    ) -> None:
        for dec in node.decorator_list:
            if _decorator_name(dec) in _NUMBA_DECORATOR_NAMES:
                self.uses_numba = True
        if node.name.startswith("test_") or _has_excluded_free_func_decorator(node):
            return
        positional = (*node.args.posonlyargs, *node.args.args)
        if not positional:
            return
        first = positional[0]
        first_ann = first.annotation
        if not first_ann:
            return
        excl_probe = _ExcludedReceiverAnnotationProbe()
        excl_probe.visit(first_ann)
        if excl_probe.excluded:
            return
        ann_name = _leaf_name(first_ann)
        if ann_name not in self._same_module_nominal_classes:
            return
        load_probe = _NameLoadProbe(first.arg)
        for stmt in node.body:
            load_probe.visit(stmt)
            if load_probe.found:
                break
        if load_probe.found:
            self.receiver_free_funcs.append(
                ReceiverFreeFuncItem(
                    receiver_class=ann_name,
                    func_name=node.name,
                    line=node.lineno,
                )
            )

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            root = alias.name.split(".", 1)[0]
            if root in _NUMBA_IMPORT_ROOTS:
                self.uses_numba = True
            if any(part in _CODEC_IMPORT_MARKERS for part in alias.name.split(".")):
                self.uses_field_codec = True

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        mod = node.module or ""
        if mod.split(".", 1)[0] in _NUMBA_IMPORT_ROOTS:
            self.uses_numba = True
        if any(part in _CODEC_IMPORT_MARKERS for part in mod.split(".")):
            self.uses_field_codec = True
        for alias in node.names:
            if alias.name in _CODEC_IMPORT_MARKERS:
                self.uses_field_codec = True
            if alias.name in _NUMBA_DECORATOR_NAMES:
                self.uses_numba = True

    def visit_Subscript(self, node: ast.Subscript) -> None:
        if _leaf_name(node.value) == "Unpack":
            for type_name in _collect_annotation_type_names(node.slice):
                self.kwargs_unpacked_types.add(type_name)
        self.generic_visit(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        var_name = ExpressionReference.decoded(node.target).identifier
        if var_name:
            ann_name = _leaf_name(node.annotation)
            if ann_name:
                self._local_var_types[var_name] = ann_name
        self.generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._record_arg_types(node.args)
        self.generic_visit(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._record_arg_types(node.args)
        self.generic_visit(node)

    def _record_arg_types(self, args: ast.arguments) -> None:
        for arg in (*args.posonlyargs, *args.args, *args.kwonlyargs):
            ann = arg.annotation
            if ann:
                ann_name = _leaf_name(ann)
                if ann_name:
                    self._local_var_types[arg.arg] = ann_name

    def visit_Call(self, node: ast.Call) -> None:
        unpack_probe = _KwargsUnpackExprProbe(
            self._local_var_types,
            self._func_return_types,
            self.kwargs_unpacked_types,
        )
        for kw in node.keywords:
            if not kw.arg:
                unpack_probe.visit(kw.value)
        self._record_codec_call(node)
        self.generic_visit(node)

    def _record_codec_call(self, node: ast.Call) -> None:
        func_probe = _CodecCallFuncProbe()
        func_probe.visit(node.func)
        if func_probe.codec_method:
            self.uses_field_codec = True
            method_name = func_probe.codec_method
            if method_name in _CODEC_TARGET_CLASS_METHODS and node.args:
                for type_name in _collect_annotation_type_names(node.args[0]):
                    self.codec_targets.append(
                        CodecTargetReference(type_name, node.lineno, f"FieldCodec.{method_name}")
                    )
            elif method_name in _CODEC_VALUE_METHODS and node.args:
                arg_probe = _CodecValueArgProbe(self._local_var_types)
                arg_probe.visit(node.args[0])
                if arg_probe.class_name:
                    self.codec_targets.append(
                        CodecTargetReference(
                            arg_probe.class_name, node.lineno, f"FieldCodec.{method_name}"
                        )
                    )
            return
        if func_probe.boundary_callee:
            self.uses_field_codec = True
            callee = func_probe.boundary_callee
            arg_index = 0 if callee == "compile_decoder" else 1
            if len(node.args) > arg_index:
                for type_name in _collect_annotation_type_names(node.args[arg_index]):
                    self.codec_targets.append(
                        CodecTargetReference(type_name, node.lineno, callee)
                    )
            for kw in node.keywords:
                if kw.arg in _CODEC_KEYWORD_ARG_NAMES:
                    for type_name in _collect_annotation_type_names(kw.value):
                        self.codec_targets.append(
                            CodecTargetReference(type_name, node.lineno, callee)
                        )


class NonNominalAndCodecModuleFamily(CollectedFamily[NonNominalAndCodecModuleProjection]):
    """Cached single-pass AST projection for P168, P169, and P170."""

    item_type = NonNominalAndCodecModuleProjection

    @classmethod
    def collect(cls, parsed_module: ParsedModule) -> list[NonNominalAndCodecModuleProjection]:
        collector = _ModuleNonNominalCodecCollector(parsed_module.module)
        collector.collect(parsed_module.module)
        return [
            NonNominalAndCodecModuleProjection(
                file_path=parsed_module.file_path,
                module_name=parsed_module.module_name,
                is_test_module=is_test_module_path(parsed_module.file_path),
                uses_field_codec=collector.uses_field_codec,
                uses_numba=collector.uses_numba,
                codec_targets=tuple(collector.codec_targets),
                field_type_refs=tuple(collector.field_type_refs),
                dict_records=tuple(collector.dict_records),
                tuple_records=tuple(collector.tuple_records),
                kwargs_unpacked_types=frozenset(collector.kwargs_unpacked_types),
                receiver_free_funcs=tuple(collector.receiver_free_funcs),
            )
        ]


def _class_ancestor_simple_names(
    class_index: CompactClassFamilyIndex,
    symbol: str,
    indexed: CompactIndexedClass,
) -> frozenset[str]:
    names: set[str] = set(indexed.declared_base_names)
    for base_ref in indexed.base_references:
        if base_ref.source_parts:
            names.add(base_ref.source_parts[-1])
    for anc_sym in class_index.ancestor_symbols(symbol):
        names.add(anc_sym.rsplit(".", 1)[-1])
        anc_cls = class_index.class_for(anc_sym)
        if anc_cls is not None:
            names.add(anc_cls.simple_name)
            names.update(anc_cls.declared_base_names)
            for anc_base in anc_cls.base_references:
                if anc_base.source_parts:
                    names.add(anc_base.source_parts[-1])
    return frozenset(names)


class _NonNominalAndCodecDetector(CompactClassIndexMultiProjectionDetector):
    """Shared substrate for P168, P169, and P170 detectors."""

    module_projection_families = (
        NonNominalAndCodecModuleFamily,
        CompactModuleClassProjectionFamily,
    )

    def _focused_target_modules(
        self,
        modules: ParsedModuleSet,
        in_scope_modules: tuple[ParsedModule, ...],
    ) -> tuple[ParsedModule, ...]:
        del in_scope_modules
        return modules.modules

    @abstractmethod
    def _match_specs(
        self,
        class_index: CompactClassFamilyIndex,
        projections: Sequence[NonNominalAndCodecModuleProjection],
        in_scope_paths: frozenset[str],
    ) -> list[tuple[str, tuple[SourceLocation, ...]]]:
        raise NotImplementedError

    def _build_all(
        self,
        class_index: CompactClassFamilyIndex,
        projections: Sequence[NonNominalAndCodecModuleProjection],
        in_scope_paths: frozenset[str],
    ) -> list[RefactorFinding]:
        return [
            self.build_finding(summary, evidence)
            for summary, evidence in self._match_specs(class_index, projections, in_scope_paths)
        ]

    def _findings_from_compact_projection_groups_context(
        self,
        projections_by_family: CompactProjectionGroups,
        context: object | None,
        config: DetectorConfig,
    ) -> list[RefactorFinding]:
        del config
        class_index = CompactClassFamilyIndex.require(context)
        projections = NonNominalAndCodecModuleFamily.modules_in(projections_by_family)
        return self._build_all(class_index, projections, frozenset())

    def detect_focused_report_scope(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
        includes_path: Callable[[Path], bool],
    ) -> list[RefactorFinding]:
        del config
        in_scope_modules = tuple(
            module for module in modules.modules if includes_path(module.path)
        )
        in_scope_paths = frozenset(module.file_path for module in in_scope_modules)
        if not in_scope_paths:
            return []
        target_modules = self._focused_target_modules(modules, in_scope_modules)
        class_index = CompactClassFamilyIndex.from_modules(target_modules)
        CollectedFamilyCacheContext.preload_family_batches(
            target_modules,
            NonNominalAndCodecModuleFamily,
        )
        projections = tuple(
            projection
            for module in target_modules
            for projection in collect_family_items(module, NonNominalAndCodecModuleFamily)
        )
        return self._build_all(class_index, projections, in_scope_paths)


class MappingDataclassCodecLandmineDetector(_NonNominalAndCodecDetector):
    """P168: `@dataclass` inheriting `Mapping`/container used inside `FieldCodec` records."""

    detector_id = "mapping_dataclass_codec_landmine"

    finding_spec = finding_spec_template(
        PatternId.MAPPING_DATACLASS_CODEC_LANDMINE,
        "Container-inheriting `@dataclass` is silently intercepted by `FieldCodec` (IDEN-2 / BOUND-1)",
        "A `@dataclass` inheriting a codec-intercepted container (`Mapping`, `MutableMapping`, "
        "`dict`, `list`, `tuple`, `frozenset`) without declaring `WireValue`/`FieldRepresentation` "
        "is matched by `FieldCodec`'s container `ValueDecoder` ahead of dataclass decoding, so "
        "round-tripping silently decodes it back as a plain `dict`/`list`/`tuple`.",
        "separate the read-only container view from the serialized `@dataclass` record, or "
        "implement `WireValue` (`to_wire`/`from_wire`) on the container dataclass",
        "container-inheriting `@dataclass` participating in `FieldCodec` / `TypedTable` / `LockedStore` serialization",
        (
            CapabilityTag.NOMINAL_IDENTITY,
            CapabilityTag.FAIL_LOUD_CONTRACTS,
            CapabilityTag.MRO_ORDERING,
        ),
        (ObservationTag.CLASS_FAMILY,),
    )

    def _match_specs(
        self,
        class_index: CompactClassFamilyIndex,
        projections: Sequence[NonNominalAndCodecModuleProjection],
        in_scope_paths: frozenset[str],
    ) -> list[tuple[str, tuple[SourceLocation, ...]]]:
        if not any(proj.uses_field_codec for proj in projections):
            return []

        vulnerable_by_name: dict[str, list[tuple[CompactIndexedClass, str]]] = defaultdict(list)
        codec_root_witness: dict[str, SourceLocation] = {}
        for symbol, indexed in sorted(class_index.classes_by_symbol.items()):
            if is_test_module_path(indexed.file_path):
                continue
            ancestors = _class_ancestor_simple_names(class_index, symbol, indexed)
            if ancestors & _CODEC_BOUND_RECORD_BASES:
                codec_root_witness.setdefault(
                    indexed.simple_name,
                    SourceLocation(indexed.file_path, indexed.line, indexed.qualname),
                )
            if not indexed.dataclass_declaration.fields:
                continue
            intercepted = sorted(ancestors & _CODEC_INTERCEPTED_CONTAINER_BASES)
            if not intercepted:
                continue
            if ancestors & _WIRE_REPRESENTATION_BASES:
                continue
            methods = frozenset(indexed.method_names)
            if "to_wire" in methods and "from_wire" in methods:
                continue
            vulnerable_by_name[indexed.simple_name].append((indexed, intercepted[0]))

        if not vulnerable_by_name:
            return []

        field_edges: dict[str, list[tuple[str, SourceLocation]]] = defaultdict(list)
        for proj in projections:
            if proj.is_test_module:
                continue
            for target_ref in proj.codec_targets:
                codec_root_witness.setdefault(
                    target_ref.target_name,
                    SourceLocation(
                        proj.file_path,
                        target_ref.line,
                        f"{target_ref.label}({target_ref.target_name})",
                    ),
                )
            for field_ref in proj.field_type_refs:
                loc = SourceLocation(
                    proj.file_path,
                    field_ref.line,
                    f"{field_ref.class_name}.{field_ref.field_name}",
                )
                for ref_name in field_ref.referenced_names:
                    field_edges[field_ref.class_name].append((ref_name, loc))

        reached_witness: dict[str, SourceLocation] = dict(codec_root_witness)
        queue: deque[str] = deque(codec_root_witness)
        while queue:
            owner_name = queue.popleft()
            for child_name, edge_loc in field_edges.get(owner_name, ()):
                if child_name not in reached_witness:
                    reached_witness[child_name] = edge_loc
                    queue.append(child_name)

        matches: list[tuple[str, tuple[SourceLocation, ...]]] = []
        for cls_name, entries in sorted(vulnerable_by_name.items()):
            witness = reached_witness.get(cls_name)
            if witness is None:
                continue
            for indexed, container_base in entries:
                if in_scope_paths and (
                    indexed.file_path not in in_scope_paths
                    and witness.file_path not in in_scope_paths
                ):
                    continue
                primary = SourceLocation(indexed.file_path, indexed.line, indexed.qualname)
                evidence = (primary,) if witness == primary else (primary, witness)
                summary = (
                    f"`{indexed.qualname}` is a `@dataclass` inheriting `{container_base}` "
                    f"without `WireValue`/`FieldRepresentation` while participating in "
                    f"`FieldCodec` serialization via `{witness.symbol}` (`FieldCodec` matches "
                    f"`{container_base}`'s container decoder ahead of dataclass decoding and "
                    f"silently decodes it back as a plain container); split the container view "
                    f"from the serialized record or inherit `WireValue`."
                )
                matches.append((summary, evidence))
        return matches


class NonNominalRecordDeclarationDetector(_NonNominalAndCodecDetector):
    """P169: Internal `TypedDict` / non-Numba `NamedTuple` declarations blocking nominal MRO."""

    detector_id = "non_nominal_record_declaration"

    finding_spec = finding_spec_template(
        PatternId.NON_NOMINAL_RECORD_DECLARATION,
        "Non-nominal structural record (`TypedDict` / `NamedTuple`) excluded from nominal MRO",
        "Internal `TypedDict` declarations (outside PEP 692 `Unpack` / `**kwargs` typing) and "
        "non-Numba `NamedTuple` domain records cannot inherit shared concrete bases or compose "
        "capabilities through Python's C3 MRO; promote them to `@dataclass(frozen=True, slots=True)` "
        "so NRA's inheritance graph can factor shared structure.",
        "a nominal `@dataclass(frozen=True, slots=True)` participating in the class hierarchy",
        "internal `TypedDict` or non-Numba `NamedTuple` structural record declaration",
        (CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.TYPE_LINEAGE),
        (ObservationTag.INTERFACE_IDENTITY,),
    )

    def _match_specs(
        self,
        class_index: CompactClassFamilyIndex,
        projections: Sequence[NonNominalAndCodecModuleProjection],
        in_scope_paths: frozenset[str],
    ) -> list[tuple[str, tuple[SourceLocation, ...]]]:
        del class_index
        all_kwargs_unpacked: set[str] = set()
        for proj in projections:
            all_kwargs_unpacked.update(proj.kwargs_unpacked_types)

        matches: list[tuple[str, tuple[SourceLocation, ...]]] = []
        for proj in sorted(projections, key=lambda item: item.file_path):
            if proj.is_test_module:
                continue
            if in_scope_paths and proj.file_path not in in_scope_paths:
                continue
            for td in proj.dict_records:
                if td.class_name in all_kwargs_unpacked:
                    continue
                if td.is_total_false and td.field_count < 2:
                    continue
                summary = (
                    f"`{proj.module_name}.{td.class_name}` declares a `{td.field_count}`-field "
                    f"`TypedDict` not used for `Unpack`/`**kwargs` typing; `TypedDict` is "
                    f"purely structural (`dict` at runtime) and cannot join nominal MRO "
                    f"hierarchies (Paper1 Thm 3.2). Promote to `@dataclass(frozen=True, slots=True)`."
                )
                matches.append(
                    (
                        summary,
                        (SourceLocation(proj.file_path, td.line, f"{proj.module_name}.{td.class_name}"),),
                    )
                )
            if proj.uses_numba:
                continue
            for nt in proj.tuple_records:
                if nt.field_count < _MIN_NAMEDTUPLE_FIELDS and not nt.has_mutable_field:
                    continue
                summary = (
                    f"`{proj.module_name}.{nt.class_name}` declares a `{nt.field_count}`-field "
                    f"`NamedTuple` outside a Numba kernel; `NamedTuple` cannot inherit shared "
                    f"concrete bases or capability mixins (IMPL-3). Promote to "
                    f"`@dataclass(frozen=True, slots=True)`."
                )
                matches.append(
                    (
                        summary,
                        (SourceLocation(proj.file_path, nt.line, f"{proj.module_name}.{nt.class_name}"),),
                    )
                )
        return matches


class FreeFunctionReceiverClusterDetector(_NonNominalAndCodecDetector):
    """P170: >=4 same-module top-level functions taking the same module-declared nominal class."""

    detector_id = "free_function_receiver_cluster"

    finding_spec = finding_spec_template(
        PatternId.FREE_FUNCTION_RECEIVER_CLUSTER,
        "Same-module free-function cluster slices behaviour off a nominal receiver class",
        "Four or more top-level functions in the same module take the same module-declared "
        "nominal class as parameter 1 and read it, keeping cohesive behaviour outside that "
        "class's MRO where subclasses cannot override or inherit it (Paper1 Thm 4.6).",
        "methods declared directly on the owning class in the same module",
        "cluster of >= 4 top-level functions sharing a same-module nominal receiver parameter",
        (CapabilityTag.TYPE_LINEAGE, CapabilityTag.NOMINAL_IDENTITY),
        (ObservationTag.INTERFACE_IDENTITY,),
    )

    def _focused_target_modules(
        self,
        modules: ParsedModuleSet,
        in_scope_modules: tuple[ParsedModule, ...],
    ) -> tuple[ParsedModule, ...]:
        del modules
        return in_scope_modules

    def _match_specs(
        self,
        class_index: CompactClassFamilyIndex,
        projections: Sequence[NonNominalAndCodecModuleProjection],
        in_scope_paths: frozenset[str],
    ) -> list[tuple[str, tuple[SourceLocation, ...]]]:
        del class_index
        matches: list[tuple[str, tuple[SourceLocation, ...]]] = []
        for proj in sorted(projections, key=lambda item: item.file_path):
            if proj.is_test_module:
                continue
            if in_scope_paths and proj.file_path not in in_scope_paths:
                continue
            by_receiver: dict[str, list[ReceiverFreeFuncItem]] = defaultdict(list)
            for item in proj.receiver_free_funcs:
                by_receiver[item.receiver_class].append(item)
            for receiver_cls, funcs in sorted(by_receiver.items()):
                if len(funcs) < _MIN_FREE_FUNCTION_RECEIVER_CLUSTER:
                    continue
                sample = ", ".join(f"`{f.func_name}`" for f in funcs[:5])
                extra = f" (+{len(funcs) - 5} more)" if len(funcs) > 5 else ""
                summary = (
                    f"`{proj.module_name}` defines {len(funcs)} top-level functions taking "
                    f"same-module `{receiver_cls}` as parameter 1 ({sample}{extra}); moving "
                    f"them onto `{receiver_cls}` is guaranteed acyclic and brings them into "
                    f"`{receiver_cls}`'s MRO for inheritance/override factoring (Paper1 Thm 4.6)."
                )
                evidence = tuple(
                    SourceLocation(proj.file_path, f.line, f"{proj.module_name}.{f.func_name}")
                    for f in funcs[:6]
                )
                matches.append((summary, evidence))
        return matches


__all__ = (
    "FreeFunctionReceiverClusterDetector",
    "MappingDataclassCodecLandmineDetector",
    "NonNominalAndCodecModuleFamily",
    "NonNominalAndCodecModuleProjection",
    "NonNominalRecordDeclarationDetector",
)
