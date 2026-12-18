"""Anti-slop-factory detectors killing horizontal mixin slicing and ceremony `(owner, arg)` wrappers.

Implements three structural detectors over a single shared per-module projection:
1. `SingleConsumerMixinDetector` (P141): flags any non-protocol/non-family helper or abstract base
   with exact count == 1 concrete subclass in the repository (horizontal monolith slicing), paired
   with `nra codemod collapse-mixin` and an explicit ban on 1-caller pass-through facades.
2. `MroDepthCeilingDetector` (P142): enforces a hard ceiling (> 8 repository-declared ancestor bases)
   on concrete class MRO depth.
3. `CeremonyBoundWrapperDetector` (P143): structurally flags any frozen/slotted 2-field wrapper
   holding `(owner, arg)` whose methods forward `self.<arg>` to `self.<owner>.<method>(...)` and
   that is instantiated at <= 2 distinct call sites or wraps <= 3 methods.
"""

from __future__ import annotations

import ast
import re
from abc import abstractmethod
from collections import defaultdict
from collections.abc import Mapping, Callable, Sequence
from dataclasses import dataclass
from functools import singledispatch
from enum import Enum, IntEnum, StrEnum
from pathlib import Path
from typing import Protocol

from nominal_refactor_advisor.ast_tools import (
    CollectedFamily,
    CollectedFamilyCacheContext,
    ParsedModule,
    ParsedModuleSet,
    collect_family_items,
)
from nominal_refactor_advisor.declared_family import DeclaredFamily
from nominal_refactor_advisor.class_index import (
    NoDataclassDeclaration,
    CompactClassFamilyIndex,
    CompactIndexedClass,
    CompactModuleClassProjectionFamily,
)
from nominal_refactor_advisor.detectors._base import (
    CompactClassIndexMultiProjectionDetector,
    CompactProjectionGroups,
    DetectorConfig,
    finding_spec_template,
)
from nominal_refactor_advisor.detectors._relocation_escapes import is_test_module_path
from nominal_refactor_advisor.models import RefactorFinding, SourceLocation
from nominal_refactor_advisor.codemod_runtime import FindingRecipeEvaluation
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.registration_facets import _string_constant
from nominal_refactor_advisor.refactors.anti_cheat_codemods import (
    evaluate_inline_delegating_wrapper_finding,
)
from nominal_refactor_advisor.refactors.collapse_mixin import (
    evaluate_collapse_mixin_finding,
)
from nominal_refactor_advisor.needed_input import NeededInput
from nominal_refactor_advisor.refactors.collapse_mixin import evaluate_collapse_mixin_finding
from nominal_refactor_advisor.refactors.finding_recipes import (
    FindingRecipeSynthesizer,
    PrimaryEvidenceActionKeysMixin,
)
from nominal_refactor_advisor.codemod_operations import RefactorRecipeOperation
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.refactors.collapse_mixin import CollapseSingleConsumerMixinOperation
from nominal_refactor_advisor.refactors.false_distinctions import ClassTargetFindingRecipeSynthesizer
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag
from nominal_refactor_advisor.value_graph import FastSlottedState

_MAX_CEREMONY_CALL_SITES = 2
_MAX_CEREMONY_METHODS = 3
_REQUIRED_DATACLASS_FLAGS = frozenset({"frozen", "slots"})
_EXCLUDED_BASE_MARKERS = frozenset(
    {
        DeclaredFamily.__name__,
        "NullMember",
        Protocol.__name__,
        Enum.__name__,
        IntEnum.__name__,
        StrEnum.__name__,
    }
)
_OPEN_EXTENSION_KEYWORDS = frozenset({"open_extension", "extensible"})
_OPEN_EXTENSION_NAME_MARKERS = ("Extension", "Plugin", "Hook")


@dataclass(frozen=True, slots=True)
class DelegatingWrapperCandidateRecord(FastSlottedState):
    """Structural facts for a frozen/slotted 2-field delegating wrapper class."""

    class_symbol: str
    location: SourceLocation
    field_names: tuple[str, ...]
    field_type_names: tuple[str, ...]
    delegated_owner_fields: tuple[str, ...]
    non_dunder_method_count: int
    is_family_member: bool
    class_line_span: int


@dataclass(frozen=True, slots=True)
class ClassInstantiationRecord(FastSlottedState):
    """A call expression that may instantiate a class by simple name."""

    called_name: str
    location: SourceLocation


@dataclass(frozen=True, slots=True)
class SlopFactoryModuleProjection(FastSlottedState):
    """Per-module projection of frozen/slotted delegating wrappers and instantiation sites."""

    file_path: str
    module_name: str
    wrapper_candidates: tuple[DelegatingWrapperCandidateRecord, ...]
    instantiations: tuple[ClassInstantiationRecord, ...]
    open_extension_symbols: tuple[str, ...]
    direct_value_references: tuple[tuple[str, str], ...] = ()
    substantive_class_symbols: tuple[str, ...] = ()


def _base_simple_name(base: ast.expr) -> str:
    current: ast.expr = base
    if isinstance(current, ast.Subscript):
        current = current.value
    if isinstance(current, ast.Name):
        return current.id
    if isinstance(current, ast.Attribute):
        return current.attr
    return ""


def _annotation_simple_name(annotation: ast.expr) -> str:
    if isinstance(annotation, ast.Name):
        return annotation.id
    if isinstance(annotation, ast.Attribute):
        return annotation.attr
    if isinstance(annotation, ast.Subscript):
        return _annotation_simple_name(annotation.value)
    return ""


def _is_true_constant(expr: ast.expr) -> bool:
    return isinstance(expr, ast.Constant) and expr.value is True


def _decorator_is_frozen_slotted_dataclass(decorators: Sequence[ast.expr]) -> bool:
    for dec in decorators:
        if not isinstance(dec, ast.Call):
            continue
        if _base_simple_name(dec.func) != "dataclass":
            continue
        true_flags = {
            kw.arg
            for kw in dec.keywords
            if kw.arg in _REQUIRED_DATACLASS_FLAGS and _is_true_constant(kw.value)
        }
        if true_flags >= _REQUIRED_DATACLASS_FLAGS:
            return True
    return False


def _has_open_extension_keyword(stmt: ast.ClassDef) -> bool:
    return any(
        kw.arg in _OPEN_EXTENSION_KEYWORDS and _is_true_constant(kw.value)
        for kw in stmt.keywords
    )


_HOLLOW_MAX_BODY_STMTS = 3
_HOLLOW_MAX_BODY_SPAN_LINES = 10


@singledispatch
def _is_str_literal_value(_value: object) -> bool:
    return False


@_is_str_literal_value.register(str)
def _is_str_literal_value_str(_value: str) -> bool:
    return True


@singledispatch
def _is_str_constant_expr(_expr: ast.expr) -> bool:
    return False


@_is_str_constant_expr.register(ast.Constant)
def _is_str_constant_expr_const(expr: ast.Constant) -> bool:
    return _is_str_literal_value(expr.value)


@singledispatch
def _is_docstring_stmt(_stmt: ast.stmt) -> bool:
    return False


@_is_docstring_stmt.register(ast.Expr)
def _is_docstring_stmt_expr(stmt: ast.Expr) -> bool:
    return _is_str_constant_expr(stmt.value)


@singledispatch
def _node_is_control_or_comprehension(_node: ast.AST) -> bool:
    return False


@_node_is_control_or_comprehension.register(ast.If)
@_node_is_control_or_comprehension.register(ast.For)
@_node_is_control_or_comprehension.register(ast.AsyncFor)
@_node_is_control_or_comprehension.register(ast.While)
@_node_is_control_or_comprehension.register(ast.Try)
@_node_is_control_or_comprehension.register(ast.TryStar)
@_node_is_control_or_comprehension.register(ast.Match)
@_node_is_control_or_comprehension.register(ast.With)
@_node_is_control_or_comprehension.register(ast.AsyncWith)
@_node_is_control_or_comprehension.register(ast.ListComp)
@_node_is_control_or_comprehension.register(ast.DictComp)
@_node_is_control_or_comprehension.register(ast.SetComp)
@_node_is_control_or_comprehension.register(ast.GeneratorExp)
@_node_is_control_or_comprehension.register(ast.FunctionDef)
@_node_is_control_or_comprehension.register(ast.AsyncFunctionDef)
def _node_is_control_or_comprehension_hit(_node: ast.AST) -> bool:
    return True


def _method_has_substantive_body(method: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    body = list(method.body)
    if body and _is_docstring_stmt(body[0]):
        body = body[1:]
    if not body:
        return False
    if len(body) > _HOLLOW_MAX_BODY_STMTS:
        return True
    start_line = body[0].lineno
    end_line = body[-1].end_lineno or body[-1].lineno
    if end_line - start_line >= _HOLLOW_MAX_BODY_SPAN_LINES:
        return True
    return any(
        _node_is_control_or_comprehension(node)
        for stmt in body
        for node in ast.walk(stmt)
    )


@singledispatch
def _stmt_is_substantive_method(_stmt: ast.stmt) -> bool:
    return False


@_stmt_is_substantive_method.register(ast.FunctionDef)
@_stmt_is_substantive_method.register(ast.AsyncFunctionDef)
def _stmt_is_substantive_method_fn(stmt: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    return _method_has_substantive_body(stmt)


def _class_has_substantive_method(cls_node: ast.ClassDef) -> bool:
    return any(_stmt_is_substantive_method(stmt) for stmt in cls_node.body)


def _called_simple_name(call: ast.Call) -> str:
    func = call.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return ""


def _self_attr_name(expr: ast.expr) -> str:
    if not isinstance(expr, ast.Attribute):
        return ""
    if not isinstance(expr.value, ast.Name):
        return ""
    return expr.attr if expr.value.id == "self" else ""


def _delegated_fields_in_methods(
    methods: Sequence[ast.FunctionDef | ast.AsyncFunctionDef],
    field_names: frozenset[str],
) -> tuple[str, ...]:
    """Return owner field names `f` where methods forward `self.<arg>` into `self.<f>.<m>(...)`."""

    if len(field_names) != 2:
        return ()
    ordered = tuple(sorted(field_names))
    delegated: set[str] = set()
    for method in methods:
        for node in ast.walk(method):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if not isinstance(func, ast.Attribute):
                continue
            owner_field = _self_attr_name(func.value)
            if owner_field not in field_names:
                continue
            arg_field = ordered[1] if owner_field == ordered[0] else ordered[0]
            call_arg_exprs = (*node.args, *(kw.value for kw in node.keywords))
            if any(_self_attr_name(arg_expr) == arg_field for arg_expr in call_arg_exprs):
                delegated.add(owner_field)
    return tuple(sorted(delegated)) if len(delegated) == 1 else ()


def _wrapper_candidate_from_class(
    stmt: ast.ClassDef,
    *,
    class_symbol: str,
    file_path: str,
) -> DelegatingWrapperCandidateRecord | None:
    if not _decorator_is_frozen_slotted_dataclass(stmt.decorator_list):
        return None
    field_names: list[str] = []
    field_type_names: list[str] = []
    methods: list[ast.FunctionDef | ast.AsyncFunctionDef] = []
    for item in stmt.body:
        if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
            ann_name = _annotation_simple_name(item.annotation)
            if ann_name == "ClassVar":
                continue
            field_names.append(item.target.id)
            field_type_names.append(ann_name)
        elif isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if not (item.name.startswith("__") and item.name.endswith("__")):
                methods.append(item)
    if len(field_names) != 2 or not methods:
        return None
    delegated_owner_fields = _delegated_fields_in_methods(methods, frozenset(field_names))
    if not delegated_owner_fields:
        return None
    base_names = {_base_simple_name(base) for base in stmt.bases}
    is_family_member = bool(base_names & _EXCLUDED_BASE_MARKERS) or any(
        kw.arg == "declared_name" for kw in stmt.keywords
    )
    end_lineno = stmt.end_lineno or stmt.lineno
    return DelegatingWrapperCandidateRecord(
        class_symbol=class_symbol,
        location=SourceLocation(file_path, stmt.lineno, stmt.name),
        field_names=tuple(field_names),
        field_type_names=tuple(field_type_names),
        delegated_owner_fields=delegated_owner_fields,
        non_dunder_method_count=len(methods),
        is_family_member=is_family_member,
        class_line_span=max(1, end_lineno - stmt.lineno + 1),
    )


_TYPE_REF_NAME_RE = re.compile(r"\b_?[A-Z][A-Za-z0-9_]*\b")


class _AnnotationTypeNameCollector(ast.NodeVisitor):
    """Collect CamelCase class names referenced inside type annotations (including forward-ref strings)."""

    def __init__(self) -> None:
        self.names: set[str] = set()

    def visit_Name(self, node: ast.Name) -> None:
        stripped = node.id.lstrip("_")
        if stripped and stripped[0].isupper():
            self.names.add(node.id)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        stripped = node.attr.lstrip("_")
        if stripped and stripped[0].isupper():
            self.names.add(node.attr)
        self.visit(node.value)

    def visit_Constant(self, node: ast.Constant) -> None:
        text = _string_constant(node)
        if text:
            self.names.update(_TYPE_REF_NAME_RE.findall(text))


class SlopFactoryModuleFamily(CollectedFamily[SlopFactoryModuleProjection]):
    """Per-module projection of frozen/slotted delegating wrappers and instantiation sites."""

    item_type = SlopFactoryModuleProjection
    focused_report_local_only = False

    @classmethod
    def collect(cls, parsed_module: ParsedModule) -> list[SlopFactoryModuleProjection]:
        if is_test_module_path(parsed_module.file_path):
            return []

        wrappers: list[DelegatingWrapperCandidateRecord] = []
        instantiations: list[ClassInstantiationRecord] = []
        open_ext: list[str] = []
        substantive_classes: list[str] = []

        def visit_body(statements: Sequence[ast.stmt], class_stack: tuple[str, ...]) -> None:
            for stmt in statements:
                if isinstance(stmt, ast.ClassDef):
                    next_stack = (*class_stack, stmt.name)
                    class_symbol = f"{parsed_module.module_name}.{'.'.join(next_stack)}"
                    if _has_open_extension_keyword(stmt):
                        open_ext.append(class_symbol)
                    if _class_has_substantive_method(stmt):
                        substantive_classes.append(class_symbol)
                    candidate = _wrapper_candidate_from_class(
                        stmt,
                        class_symbol=class_symbol,
                        file_path=parsed_module.file_path,
                    )
                    if candidate is not None:
                        wrappers.append(candidate)
                    visit_body(stmt.body, next_stack)

        visit_body(parsed_module.module.body, ())
        direct_refs: set[tuple[str, str]] = set()
        module_name = parsed_module.module_name

        class _RuntimeClassRefVisitor(ast.NodeVisitor):
            def __init__(self) -> None:
                self._class_stack: list[str] = []

            def _enclosing(self) -> str:
                if not self._class_stack:
                    return ""
                return f"{module_name}.{'.'.join(self._class_stack)}"

            def visit_Import(self, node: ast.Import) -> None:
                return

            def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
                return

            def visit_If(self, node: ast.If) -> None:
                if ast.unparse(node.test).rsplit(".", 1)[-1] == "TYPE_CHECKING":
                    for stmt in node.orelse:
                        self.visit(stmt)
                    return
                self.generic_visit(node)

            def visit_ClassDef(self, node: ast.ClassDef) -> None:
                for dec in node.decorator_list:
                    self.visit(dec)
                self._class_stack.append(node.name)
                for stmt in node.body:
                    self.visit(stmt)
                self._class_stack.pop()

            def _record_annotation(self, expr: ast.expr | None) -> None:
                if not expr:
                    return
                collector = _AnnotationTypeNameCollector()
                collector.visit(expr)
                owner = self._enclosing()
                for name in collector.names:
                    direct_refs.add((name, owner))

            def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
                self._record_annotation(node.annotation)
                if node.value:
                    self.visit(node.value)

            def visit_Assign(self, node: ast.Assign) -> None:
                self.visit(node.value)

            def visit_AugAssign(self, node: ast.AugAssign) -> None:
                self.visit(node.value)

            def visit_Delete(self, node: ast.Delete) -> None:
                return

            def _visit_func(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
                for dec in node.decorator_list:
                    self.visit(dec)
                for arg in (
                    *node.args.posonlyargs,
                    *node.args.args,
                    *node.args.kwonlyargs,
                ):
                    self._record_annotation(arg.annotation)
                if node.args.vararg:
                    self._record_annotation(node.args.vararg.annotation)
                if node.args.kwarg:
                    self._record_annotation(node.args.kwarg.annotation)
                self._record_annotation(node.returns)
                for default in node.args.defaults:
                    self.visit(default)
                for kw_default in node.args.kw_defaults:
                    if kw_default is not None:
                        self.visit(kw_default)
                for stmt in node.body:
                    self.visit(stmt)

            def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
                self._visit_func(node)

            def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
                self._visit_func(node)

            def visit_Call(self, node: ast.Call) -> None:
                called = _called_simple_name(node)
                stripped = called.lstrip("_")
                if stripped and stripped[0].isupper():
                    instantiations.append(
                        ClassInstantiationRecord(
                            called_name=called,
                            location=SourceLocation(
                                parsed_module.file_path, node.lineno, called
                            ),
                        )
                    )
                self.generic_visit(node)

            def visit_Name(self, node: ast.Name) -> None:
                stripped = node.id.lstrip("_")
                if stripped and stripped[0].isupper():
                    direct_refs.add((node.id, self._enclosing()))

            def visit_Attribute(self, node: ast.Attribute) -> None:
                stripped = node.attr.lstrip("_")
                if stripped and stripped[0].isupper():
                    direct_refs.add((node.attr, self._enclosing()))
                self.visit(node.value)

        _RuntimeClassRefVisitor().visit(parsed_module.module)
        if not any((wrappers, instantiations, open_ext, direct_refs, substantive_classes)):
            return []
        return [
            SlopFactoryModuleProjection(
                file_path=parsed_module.file_path,
                module_name=parsed_module.module_name,
                wrapper_candidates=tuple(wrappers),
                instantiations=tuple(instantiations),
                open_extension_symbols=tuple(open_ext),
                direct_value_references=tuple(sorted(direct_refs)),
                substantive_class_symbols=tuple(substantive_classes),
            )
        ]


def _is_declared_family_or_protocol(
    cls: CompactIndexedClass, class_index: CompactClassFamilyIndex
) -> bool:
    own_bases = {base.rsplit(".", 1)[-1] for base in cls.declared_base_names}
    if own_bases & _EXCLUDED_BASE_MARKERS:
        return True
    for anc_sym in class_index.ancestor_symbols(cls.symbol):
        anc = class_index.classes_by_symbol.get(anc_sym)
        if anc is None:
            continue
        anc_bases = {base.rsplit(".", 1)[-1] for base in anc.declared_base_names}
        if anc_bases & _EXCLUDED_BASE_MARKERS:
            return True
    return False


_FRAMEWORK_MRO_MARKERS = frozenset(
    {
        DeclaredFamily.__name__,
        Enum.__name__,
        IntEnum.__name__,
        StrEnum.__name__,
        "ExternalField",
        "ExternalNullMember",
        "FieldRepresentation",
        "JsonSchemaOwner",
        "MemberUnion",
        "NullMember",
        "SubclassUnion",
        "TaggedPayload",
        "WireValue",
    }
)



def _is_indirect_abstract_base(
    cls: CompactIndexedClass, sole_child: CompactIndexedClass
) -> bool:
    if not cls.is_abstract or "Mixin" in cls.simple_name:
        return False
    return cls.symbol not in sole_child.resolved_base_symbols


def _is_single_consumer_mixin_candidate(
    cls: CompactIndexedClass,
    sole_child: CompactIndexedClass,
    class_index: CompactClassFamilyIndex,
    open_ext_symbols: frozenset[str],
    instantiated_names: frozenset[str],
    value_ref_owners_by_name: Mapping[str, frozenset[str]],
) -> bool:
    if cls.symbol in open_ext_symbols:
        return False
    if any(marker in cls.simple_name for marker in _OPEN_EXTENSION_NAME_MARKERS):
        return False
    if _is_declared_family_or_protocol(cls, class_index):
        return False
    if cls.simple_name in instantiated_names:
        return False
    ref_owners = value_ref_owners_by_name.get(cls.simple_name, frozenset())
    if any(owner not in {cls.symbol, sole_child.symbol} for owner in ref_owners):
        return False
    if _is_indirect_abstract_base(cls, sole_child):
        return False
    if cls.is_abstract:
        return True
    if len(sole_child.declared_base_names) >= 2:
        return True
    if any(base in class_index.classes_by_symbol for base in cls.resolved_base_symbols):
        return True
    return "Mixin" in cls.simple_name


def _path_outside_scope(paths: tuple[str, ...], in_scope_paths: frozenset[str]) -> bool:
    return bool(in_scope_paths) and not any(path in in_scope_paths for path in paths)


class _SlopFactoryDetector(CompactClassIndexMultiProjectionDetector):
    """Shared substrate for anti-slop-factory detectors."""

    supports_focused_report_scope = True
    module_projection_families = (
        SlopFactoryModuleFamily,
        CompactModuleClassProjectionFamily,
    )

    @abstractmethod
    def _match_specs(
        self,
        class_index: CompactClassFamilyIndex,
        projections: Sequence[SlopFactoryModuleProjection],
        in_scope_paths: frozenset[str],
    ) -> list[tuple[str, tuple[SourceLocation, ...]]]:
        raise NotImplementedError

    def _build_all(
        self,
        class_index: CompactClassFamilyIndex,
        projections: Sequence[SlopFactoryModuleProjection],
        in_scope_paths: frozenset[str],
    ) -> list[RefactorFinding]:
        return [
            self.build_finding(summary, evidence)
            for summary, evidence in self._match_specs(
                class_index, projections, in_scope_paths
            )
        ]

    def _findings_from_compact_projection_groups_context(
        self,
        projections_by_family: CompactProjectionGroups,
        context: object | None,
        config: DetectorConfig,
    ) -> list[RefactorFinding]:
        del config
        class_index = CompactClassFamilyIndex.require(context)
        projections = SlopFactoryModuleFamily.modules_in(projections_by_family)
        return self._build_all(class_index, projections, frozenset())

    def detect_focused_report_scope(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
        includes_path: Callable[[Path], bool],
    ) -> list[RefactorFinding]:
        del config
        in_scope_paths = frozenset(
            module.file_path for module in modules if includes_path(module.path)
        )
        if not in_scope_paths:
            return []
        class_index = CompactClassFamilyIndex.from_modules(modules.modules)
        CollectedFamilyCacheContext.preload_family_batches(
            modules.modules,
            SlopFactoryModuleFamily,
        )
        projections = tuple(
            projection
            for module in modules.modules
            for projection in collect_family_items(module, SlopFactoryModuleFamily)
        )
        return self._build_all(class_index, projections, in_scope_paths)


class SingleConsumerMixinDetector(
    _SlopFactoryDetector,
    ClassTargetFindingRecipeSynthesizer,
):
    """Flag any uninstantiated mixin/helper base with exactly 1 concrete subclass."""

    detector_id = "single_consumer_mixin"
    recipe_reason = "Fold single-consumer mixin back into its sole concrete owner."

    collapse_operation_type = CollapseSingleConsumerMixinOperation

    finding_spec = finding_spec_template(
        PatternId.SINGLE_CONSUMER_MIXIN,
        "Single-consumer mixin horizontally slices one concrete owner",
        "An uninstantiated mixin or horizontal-slice base class with exactly one concrete "
        "subclass in the repository inflates MRO depth without sharing behavior across a family. "
        "Fold it back into its sole owner with `nra codemod collapse-mixin` or extract a "
        "composed collaborator field — never replace it with a 1-caller pass-through facade.",
        "methods folded into the sole concrete owner (`nra codemod collapse-mixin`) or a genuine "
        "composed collaborator field (never a 1-caller pass-through facade)",
        "an uninstantiated base/mixin class with exactly 1 concrete subclass",
        (CapabilityTag.MRO_ORDERING, CapabilityTag.TYPE_LINEAGE),
        (ObservationTag.CLASS_FAMILY,),
    )

    def _match_specs(
        self,
        class_index: CompactClassFamilyIndex,
        projections: Sequence[SlopFactoryModuleProjection],
        in_scope_paths: frozenset[str],
    ) -> list[tuple[str, tuple[SourceLocation, ...]]]:
        classes_by_symbol = class_index.classes_by_symbol
        if in_scope_paths:
            in_scope_syms = {
                sym
                for sym, cls_decl in classes_by_symbol.items()
                if cls_decl.file_path in in_scope_paths
                and not is_test_module_path(cls_decl.file_path)
            }
            candidate_set = set(in_scope_syms)
            for sym in in_scope_syms:
                for anc in class_index.ancestor_symbols(sym):
                    if anc in classes_by_symbol:
                        candidate_set.add(anc)
            candidate_syms = sorted(candidate_set)
        else:
            candidate_syms = sorted(classes_by_symbol)

        raw_pairs: list[tuple[CompactIndexedClass, CompactIndexedClass]] = []
        for sym in candidate_syms:
            cls = classes_by_symbol[sym]
            if is_test_module_path(cls.file_path):
                continue
            concrete_descendants = [
                desc_cls
                for desc_sym in class_index.descendant_symbols(sym)
                if (desc_cls := classes_by_symbol.get(desc_sym)) is not None
                and not desc_cls.is_abstract
                and not is_test_module_path(desc_cls.file_path)
            ]
            if len(concrete_descendants) != 1:
                continue
            sole_child = concrete_descendants[0]
            if _path_outside_scope((cls.file_path, sole_child.file_path), in_scope_paths):
                continue
            raw_pairs.append((cls, sole_child))

        if not raw_pairs:
            return []

        open_ext = frozenset(
            sym for proj in projections for sym in proj.open_extension_symbols
        )
        instantiated_names = frozenset(
            inst.called_name for proj in projections for inst in proj.instantiations
        )
        ref_owners_mut: dict[str, set[str]] = {}
        for proj in projections:
            if is_test_module_path(proj.file_path):
                continue
            for ref_name, owner_sym in proj.direct_value_references:
                ref_owners_mut.setdefault(ref_name, set()).add(owner_sym)
        value_ref_owners_by_name = {
            name: frozenset(owners) for name, owners in ref_owners_mut.items()
        }
        matches: list[tuple[str, tuple[SourceLocation, ...]]] = []
        for cls, sole_child in raw_pairs:
            if not _is_single_consumer_mixin_candidate(
                cls,
                sole_child,
                class_index,
                open_ext,
                instantiated_names,
                value_ref_owners_by_name,
            ):
                continue
            summary = (
                f"`{cls.simple_name}` is a single-consumer mixin/helper with exactly 1 concrete "
                f"subclass (`{sole_child.simple_name}`): fold it back into `{sole_child.simple_name}` "
                f"via `nra codemod collapse-mixin {cls.file_path} {cls.qualname}` or extract a "
                "composed collaborator field — never replace it with a 1-caller pass-through facade."
            )
            evidence = (
                SourceLocation(cls.file_path, cls.line, cls.qualname),
                SourceLocation(sole_child.file_path, sole_child.line, sole_child.qualname),
            )
            matches.append((summary, evidence))
        return matches



_CLASSITIS_MIN_HOLLOW_SUBCLASSES = 6
_CLASSITIS_MIN_HOLLOW_RATIO = 0.75
_CLASSITIS_MAX_HOLLOW_METHODS = 1
_CLASSITIS_MAX_HOLLOW_ATTRS = 2
_CLASSITIS_EXCLUDED_BASE_NAMES: frozenset[str] = frozenset(
    {
        "Enum",
        "IntEnum",
        "StrEnum",
        "Flag",
        "IntFlag",
        "Exception",
        "BaseException",
        "Protocol",
        "TypedDict",
        "NamedTuple",
    }
)


def _is_excluded_classitis_base(
    cls: CompactIndexedClass,
    class_index: CompactClassFamilyIndex,
) -> bool:
    if cls.simple_name in _CLASSITIS_EXCLUDED_BASE_NAMES:
        return True
    if any(base in _CLASSITIS_EXCLUDED_BASE_NAMES for base in cls.declared_base_names):
        return True
    for anc_sym in class_index.ancestors_by_symbol.get(cls.symbol, ()):
        anc = class_index.classes_by_symbol.get(anc_sym)
        if anc is not None and anc.simple_name in _CLASSITIS_EXCLUDED_BASE_NAMES:
            return True
    return False


def _is_hollow_leaf_subclass(
    child: CompactIndexedClass,
    class_index: CompactClassFamilyIndex,
    substantive_class_symbols: frozenset[str] = frozenset(),
) -> bool:
    if child.is_abstract or child.dataclass_declaration != NoDataclassDeclaration():
        return False
    if child.symbol in substantive_class_symbols:
        return False
    if class_index.children_by_symbol.get(child.symbol):
        return False
    if len(child.callable_member_declarations) > _CLASSITIS_MAX_HOLLOW_METHODS:
        return False
    if len(child.direct_member_declarations) > _CLASSITIS_MAX_HOLLOW_ATTRS:
        return False
    return True


class HorizontalSubclassExplosionDetector(_SlopFactoryDetector):
    """P158: Base class with a horizontal explosion of tiny hollow subclasses (classitis)."""

    detector_id = "horizontal_subclass_explosion"

    finding_spec = finding_spec_template(
        PatternId.HORIZONTAL_SUBCLASS_EXPLOSION,
        "Base class has horizontal explosion of tiny hollow subclasses",
        "A base class with many tiny leaf subclasses that each override at most 1 method and "
        "bind at most 2 attributes creates classitis boilerplate; collapse hollow wrappers into "
        "a parameterized instance, mixin on the authority, or declarative registration.",
        "parameterized authority or declarative registration instead of tiny hollow subclasses",
        "a base class with >= 6 tiny hollow leaf subclasses",
        (CapabilityTag.TYPE_LINEAGE, CapabilityTag.NOMINAL_IDENTITY),
        (ObservationTag.CLASS_FAMILY,),
    )

    def _match_specs(
        self,
        class_index: CompactClassFamilyIndex,
        projections: Sequence[SlopFactoryModuleProjection],
        in_scope_paths: frozenset[str],
    ) -> list[tuple[str, tuple[SourceLocation, ...]]]:
        substantive_symbols = frozenset(
            sym for proj in projections for sym in proj.substantive_class_symbols
        )
        matches: list[tuple[str, tuple[SourceLocation, ...]]] = []
        for sym in sorted(class_index.classes_by_symbol):
            cls = class_index.classes_by_symbol[sym]
            if is_test_module_path(cls.file_path):
                continue
            if _is_excluded_classitis_base(cls, class_index):
                continue
            direct_concrete = [
                child_cls
                for child_sym in class_index.children_by_symbol.get(sym, ())
                if (child_cls := class_index.classes_by_symbol.get(child_sym)) is not None
                and not child_cls.is_abstract
                and not is_test_module_path(child_cls.file_path)
            ]
            if len(direct_concrete) < _CLASSITIS_MIN_HOLLOW_SUBCLASSES:
                continue
            hollow = [
                child_cls
                for child_cls in direct_concrete
                if _is_hollow_leaf_subclass(child_cls, class_index, substantive_symbols)
            ]
            if len(hollow) < _CLASSITIS_MIN_HOLLOW_SUBCLASSES:
                continue
            ratio = len(hollow) / len(direct_concrete)
            if ratio < _CLASSITIS_MIN_HOLLOW_RATIO:
                continue
            involved = (cls.file_path, *(child.file_path for child in hollow[:4]))
            if _path_outside_scope(involved, in_scope_paths):
                continue
            sample_names = ", ".join(f"`{child.simple_name}`" for child in hollow[:4])
            summary = (
                f"Base class `{cls.simple_name}` has horizontal subclass explosion: "
                f"{len(hollow)}/{len(direct_concrete)} direct concrete subclasses are tiny hollow "
                f"wrappers (<= {_CLASSITIS_MAX_HOLLOW_METHODS} method, <= {_CLASSITIS_MAX_HOLLOW_ATTRS} "
                f"attrs), e.g. {sample_names}. Collapse hollow subclasses via "
                f"`nra codemod collapse-hollow-subclasses {cls.file_path} {cls.qualname}` "
                "(or into a parameterized instance, mixin, or declarative registration on the authority)."
            )
            evidence = (
                SourceLocation(cls.file_path, cls.line, cls.qualname),
                *(
                    SourceLocation(child.file_path, child.line, child.qualname)
                    for child in hollow
                ),
            )
            matches.append((summary, evidence))
        return matches


class CeremonyBoundWrapperDetector(_SlopFactoryDetector):
    """Structurally flag frozen/slotted 2-field `(owner, arg)` delegating ceremony wrappers."""

    detector_id = "ceremony_bound_wrapper"

    finding_spec = finding_spec_template(
        PatternId.CEREMONY_BOUND_WRAPPER,
        "Ceremony `(owner, arg)` wrapper adds net-positive LOC over too few call sites or methods",
        "A frozen/slotted 2-field wrapper class that forwards `self.<arg>` into `self.<owner>.<m>(...)` "
        "and is instantiated at <= 2 distinct call sites or wraps <= 3 methods adds ceremony indirection "
        "without a real multi-caller cluster. Inline it back onto the owner or pass the argument "
        "directly.",
        "direct owner methods or a genuine multi-caller bound object (>= 4 methods and >= 3 call sites)",
        "a frozen/slotted 2-field delegating wrapper with <= 2 instantiation sites or <= 3 methods",
        (CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.TYPE_LINEAGE),
        (ObservationTag.CLASS_FAMILY,),
    )

    def _match_specs(
        self,
        class_index: CompactClassFamilyIndex,
        projections: Sequence[SlopFactoryModuleProjection],
        in_scope_paths: frozenset[str],
    ) -> list[tuple[str, tuple[SourceLocation, ...]]]:
        instantiations_by_name: dict[str, list[ClassInstantiationRecord]] = defaultdict(list)
        candidates: list[DelegatingWrapperCandidateRecord] = []
        for proj in projections:
            candidates.extend(proj.wrapper_candidates)
            for inst in proj.instantiations:
                instantiations_by_name[inst.called_name].append(inst)

        matches: list[tuple[str, tuple[SourceLocation, ...]]] = []
        for cand in sorted(
            candidates, key=lambda item: (item.location.file_path, item.location.line)
        ):
            if cand.is_family_member or _path_outside_scope((cand.location.file_path,), in_scope_paths):
                continue
            indexed = class_index.classes_by_symbol.get(cand.class_symbol)
            if indexed is not None and _is_declared_family_or_protocol(indexed, class_index):
                continue
            delegates_to_repo_owner = any(
                bool(class_index.symbols_by_simple_name.get(ftype))
                for fname, ftype in zip(cand.field_names, cand.field_type_names)
                if fname in cand.delegated_owner_fields and ftype
            )
            if not delegates_to_repo_owner:
                continue

            call_sites = instantiations_by_name.get(cand.location.symbol, [])
            distinct_call_sites = len(
                {(site.location.file_path, site.location.line) for site in call_sites}
            )
            too_few_calls = distinct_call_sites <= _MAX_CEREMONY_CALL_SITES
            too_few_methods = cand.non_dunder_method_count <= _MAX_CEREMONY_METHODS
            if not (too_few_calls or too_few_methods):
                continue

            reasons: list[str] = []
            if too_few_calls:
                reasons.append(f"instantiated at only {distinct_call_sites} call site(s)")
            if too_few_methods:
                reasons.append(
                    f"wraps only {cand.non_dunder_method_count} method(s) across {cand.class_line_span} LOC"
                )
            delegated = ", ".join(f"`self.{f}`" for f in cand.delegated_owner_fields)
            summary = (
                f"`{cand.location.symbol}` is a ceremony frozen/slotted delegating wrapper over "
                f"{delegated} ({'; '.join(reasons)}): inline it back onto the owner or pass the "
                "argument directly (only bind when >= 4 methods AND >= 3 distinct call sites "
                "share the argument)."
            )
            evidence_locs = (cand.location, *(site.location for site in call_sites[:3]))
            matches.append((summary, evidence_locs))
        return matches



__all__ = (
    "CeremonyBoundWrapperDetector",
    "ClassInstantiationRecord",
    "DelegatingWrapperCandidateRecord",
    "HorizontalSubclassExplosionDetector",
    "SingleConsumerMixinDetector",
    "SlopFactoryModuleFamily",
    "SlopFactoryModuleProjection",
)


class SingleConsumerMixinFindingRecipeSynthesizer(
    PrimaryEvidenceActionKeysMixin,
    FindingRecipeSynthesizer,
):
    """Standalone proof-bearing synthesizer for P141 single-consumer mixins."""

    @classmethod
    def target_detector_types(cls) -> tuple[type[SingleConsumerMixinDetector], ...]:
        return (SingleConsumerMixinDetector,)

    def evaluate_recipe_for_finding(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext | None = None,
    ) -> FindingRecipeEvaluation:
        if context is None:
            return self.rejected_evaluation(
                "collapsing a single-consumer mixin requires source context",
                (NeededInput.PROOF,),
            )
        return evaluate_collapse_mixin_finding(self, finding, context)

from nominal_refactor_advisor.refactors import inheritance_family_recipes as _inheritance_family_recipes  # noqa: F401
from nominal_refactor_advisor.refactors import dispatch_registry_family_recipes as _dispatch_registry_family_recipes  # noqa: F401
from nominal_refactor_advisor.refactors import wire_projection_builder_family_recipes as _wire_projection_builder_family_recipes  # noqa: F401
from nominal_refactor_advisor.refactors import hollow_enum_collapse as _hollow_enum_collapse  # noqa: F401
