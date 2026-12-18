"""What each method of a class reads, writes and requires of its receiver."""

from __future__ import annotations

import ast
from abc import ABC, abstractmethod
import hashlib
from collections import (
    defaultdict,
    deque,
)
from collections.abc import Mapping
from dataclasses import dataclass, replace
from enum import StrEnum
from functools import cached_property
from typing import (
    Callable,
    Self,
    TypeAlias,
)

from nominal_refactor_advisor.ast_field_decoders import (
    statement_start_line,
    ParameterAnnotations,
    declared_annotations,
    variadic_parameters,
)
from nominal_refactor_advisor.ast_tools import ParsedModule, fast_ast_dump
from nominal_refactor_advisor.scan_cache import ScanCache
from nominal_refactor_advisor.class_namespace import PROMOTABLE_METHOD_DECORATOR_IDENTITIES
from nominal_refactor_advisor.class_symbols import (
    ClassSymbolResolutionAuthority,
    _terminal_reference_name,
)
from nominal_refactor_advisor.class_syntax_facets import _trim_leading_docstring
from nominal_refactor_advisor.declaration_dependencies import ClassScopeDependency
from nominal_refactor_advisor.foreign_family import FunctionDefinition
from nominal_refactor_advisor.lexical_bindings import LEXICAL_SCOPE_BINDING_AUTHORITY

class DecoratorBindings(ABC):
    """What the bindings at a class statement's line say each decorator names. The
    module's binding snapshot is one; this module asks only this question of it."""

    @abstractmethod
    def decorators_bound_to(
        self, definition: ast.FunctionDef | ast.AsyncFunctionDef, identities: frozenset[str]
    ) -> tuple[bool, ...]:
        """For each decorator of the definition, in order, whether it is a name path the
        bindings resolve to one of the identities."""
        raise NotImplementedError


class MethodFamilyResidueRole(StrEnum):
    """Declaration role required to absorb one varying method coordinate."""

    CLASS_VARIABLE = "class_variable"
    PROPERTY_HOOK = "property_hook"
    BEHAVIOR_HOOK = "behavior_hook"


MethodFamilyResidueNameBuilder: TypeAlias = Callable[[str, int], str]


class CompactMethodSemanticCoordinateKind(StrEnum):
    """Closed coordinate grammar with declaration-owned residue semantics."""

    CONSTANT = (
        "constant",
        MethodFamilyResidueRole.CLASS_VARIABLE,
        lambda method_name, index: f"{method_name}_constant_{index}".upper(),
    )
    NAME = (
        "name",
        MethodFamilyResidueRole.PROPERTY_HOOK,
        lambda method_name, index: f"{method_name}_value_{index}",
    )
    SELF_ATTRIBUTE = (
        "self_attr",
        MethodFamilyResidueRole.PROPERTY_HOOK,
        lambda method_name, index: f"{method_name}_property_{index}",
    )
    ATTRIBUTE = (
        "attribute",
        MethodFamilyResidueRole.PROPERTY_HOOK,
        lambda method_name, index: f"{method_name}_value_{index}",
    )
    CALL = (
        "call",
        MethodFamilyResidueRole.BEHAVIOR_HOOK,
        lambda method_name, index: f"_{method_name}_operation_{index}",
    )

    residue_role: MethodFamilyResidueRole
    _residue_name_builder: MethodFamilyResidueNameBuilder

    def __new__(
        cls,
        value: str,
        residue_role: MethodFamilyResidueRole,
        residue_name_builder: MethodFamilyResidueNameBuilder,
    ) -> Self:
        member = str.__new__(cls, value)
        member._value_ = value
        member.residue_role = residue_role
        member._residue_name_builder = residue_name_builder
        return member

    def residue_name(self, method_name: str, index: int) -> str:
        return self._residue_name_builder(method_name, index)


@dataclass(frozen=True)
class CompactMethodSemanticCoordinate:
    """One typed varying value in a normalized method body."""

    path: tuple[str, ...]
    kind: CompactMethodSemanticCoordinateKind
    value: str


@dataclass(frozen=True)
class CompactClassMethodSemanticProfile:
    """Semantic body profile derived lazily from one compact class method."""

    skeleton: tuple[str, ...]
    coordinates: tuple[CompactMethodSemanticCoordinate, ...]


@dataclass(frozen=True)
class MethodPromotionInspection:
    """Current method syntax and lexical bindings relevant to promotion safety."""

    method: ast.FunctionDef | ast.AsyncFunctionDef
    binding_snapshot: DecoratorBindings
    """The module's bindings where the method's class statement runs, which is when its
    decorators and annotations are evaluated."""
    class_bound_names: frozenset[str]
    source_lines: tuple[str, ...]
    admitted_decorators: frozenset[str]
    """What each decorator may resolve to and still promote onto the receiving class."""
    admit_mro_pickle_hooks: bool = False
    """Whether MRO-inherited pickle protocol hooks are admitted for plain classes."""


@dataclass(frozen=True)
class ClassMethodReceiverRequirements:
    """Receiver members required directly or through local aliases."""

    member_names: frozenset[str]

    @classmethod
    def from_method(
        cls,
        method: ast.FunctionDef | ast.AsyncFunctionDef,
    ) -> ClassMethodReceiverRequirements:
        receiver_name = cls.receiver_name(method)
        if receiver_name is None:
            return cls(frozenset())
        aliases = cls.receiver_aliases(method, receiver_name)
        return cls(
            frozenset(
                node.attr
                for node in ast.walk(method)
                if isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name)
                and node.value.id in aliases
            )
        )

    @staticmethod
    def receiver_aliases(
        method: ast.FunctionDef | ast.AsyncFunctionDef,
        receiver_name: str,
    ) -> frozenset[str]:
        alias_targets_by_source: dict[str, set[str]] = defaultdict(set)
        for node in ast.walk(method):
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Name):
                alias_targets_by_source[node.value.id].update(
                    target.id for target in node.targets if isinstance(target, ast.Name)
                )
            elif (
                isinstance(node, ast.AnnAssign | ast.NamedExpr)
                and isinstance(node.target, ast.Name)
                and isinstance(node.value, ast.Name)
            ):
                alias_targets_by_source[node.value.id].add(node.target.id)

        aliases = {receiver_name}
        pending = deque((receiver_name,))
        while pending:
            source_name = pending.popleft()
            for target_name in alias_targets_by_source[source_name]:
                if target_name in aliases:
                    continue
                aliases.add(target_name)
                pending.append(target_name)
        return frozenset(aliases)

    @staticmethod
    def receiver_name(
        method: ast.FunctionDef | ast.AsyncFunctionDef,
    ) -> str | None:
        if any(
            isinstance(decorator, ast.Name) and decorator.id == "staticmethod"
            for decorator in method.decorator_list
        ):
            return None
        positional_parameters = (*method.args.posonlyargs, *method.args.args)
        return positional_parameters[0].arg if positional_parameters else None


@dataclass(frozen=True, slots=True)
class ClassMethodReceiverSteps:
    """What a method does through its receiver: the members it reads on it and the calls it
    makes along them, by member path (`self.submissions.settle()` is `submissions.settle`,
    `self.settle()` is `settle`).

    Kept for every method, whatever its size: two classes that override one inherited method
    differently are compared by the steps each takes (`SiblingOverrideStepDetector`), and a
    hook that is one statement long is where a step goes missing.
    """

    members: frozenset[str]
    calls: tuple[str, ...]

    @classmethod
    def from_method(cls, method: ast.FunctionDef | ast.AsyncFunctionDef) -> ClassMethodReceiverSteps:
        receiver_name = ClassMethodReceiverRequirements.receiver_name(method)
        if receiver_name is None:
            return cls(frozenset(), ())
        alias_targets_by_source: dict[str, set[str]] = defaultdict(set)
        attribute_reads: list[tuple[str, str]] = []
        call_callees: list[ast.Attribute] = []
        stack: list[ast.AST] = list(method.body)
        ast_type = ast.AST
        list_type = list
        attr_type = ast.Attribute
        name_type = ast.Name
        call_type = ast.Call
        assign_type = ast.Assign
        ann_assign_type = ast.AnnAssign
        named_expr_type = ast.NamedExpr
        stack_pop = stack.pop
        stack_append = stack.append
        while stack:
            node = stack_pop()
            node_type = type(node)
            if node_type is attr_type:
                if type(node.value) is name_type:  # type: ignore[attr-defined]
                    attribute_reads.append((node.value.id, node.attr))  # type: ignore[attr-defined]
            elif node_type is call_type:
                if type(node.func) is attr_type:  # type: ignore[attr-defined]
                    call_callees.append(node.func)  # type: ignore[attr-defined]
            elif node_type is assign_type:
                if type(node.value) is name_type:  # type: ignore[attr-defined]
                    source_targets = alias_targets_by_source[node.value.id]  # type: ignore[attr-defined]
                    for target in node.targets:  # type: ignore[attr-defined]
                        if type(target) is name_type:
                            source_targets.add(target.id)
            elif node_type is ann_assign_type or node_type is named_expr_type:
                if type(node.target) is name_type and type(node.value) is name_type:  # type: ignore[attr-defined]
                    alias_targets_by_source[node.value.id].add(node.target.id)  # type: ignore[attr-defined]
            node_dict = node.__dict__
            for field_name in node_type._fields:
                child = node_dict.get(field_name)
                if child is None:
                    continue
                child_type = type(child)
                if child_type is list_type:
                    for item in child:
                        if isinstance(item, ast_type):
                            stack_append(item)
                elif isinstance(child, ast_type):
                    stack_append(child)
        if receiver_name in alias_targets_by_source:
            aliases_set = {receiver_name}
            pending = deque((receiver_name,))
            while pending:
                source_name = pending.popleft()
                for target_name in alias_targets_by_source.get(source_name, ()):
                    if target_name in aliases_set:
                        continue
                    aliases_set.add(target_name)
                    pending.append(target_name)
            aliases = frozenset(aliases_set)
        else:
            aliases = frozenset((receiver_name,))
        members = frozenset(attr for root, attr in attribute_reads if root in aliases)
        calls = tuple(
            sorted(
                {
                    path
                    for callee in call_callees
                    if (path := cls.member_path(callee, aliases)) is not None
                }
            )
        )
        return cls(members, calls)

    @staticmethod
    def member_path(callee: ast.expr, aliases: frozenset[str]) -> str | None:
        """The member path a callee names on the receiver, when it is nothing else."""

        names: list[str] = []
        while isinstance(callee, ast.Attribute):
            names.append(callee.attr)
            callee = callee.value
        if not names or not isinstance(callee, ast.Name) or callee.id not in aliases:
            return None
        return ".".join(reversed(names))


MethodPromotionHazardPredicate: TypeAlias = Callable[[MethodPromotionInspection], bool]


def _decorator_head(decorator: ast.expr) -> str | None:
    """The name a decorator path starts from, when the decorator is a name path."""

    while isinstance(decorator, ast.Attribute):
        decorator = decorator.value
    return decorator.id if isinstance(decorator, ast.Name) else None


def _has_custom_method_decorator(inspection: MethodPromotionInspection) -> bool:
    """A decorator promotes only when it is a name path the class statement's bindings
    resolve to a declaration the receiving class admits; a name the class body binds
    first is the class's."""

    bound = inspection.binding_snapshot.decorators_bound_to(
        inspection.method, inspection.admitted_decorators
    )
    return any(
        (head := _decorator_head(decorator)) is None
        or head in inspection.class_bound_names
        or not promotable
        for decorator, promotable in zip(inspection.method.decorator_list, bound, strict=True)
    )


MRO_LOOKUP_PICKLE_HOOKS: frozenset[str] = frozenset(
    {
        "__getstate__",
        "__setstate__",
        "__getnewargs__",
        "__getnewargs_ex__",
        "__reduce__",
        "__reduce_ex__",
    }
)


def _is_direct_namespace_sensitive(inspection: MethodPromotionInspection) -> bool:
    name = inspection.method.name
    if not (name.startswith("__") and name.endswith("__")):
        return False
    if inspection.admit_mro_pickle_hooks and name in MRO_LOOKUP_PICKLE_HOOKS:
        return False
    return True


def _is_pure_constant_default(expression: ast.expr) -> bool:
    """Whether a default argument expression is a pure immutable literal with
    no evaluation-scope or aliasing hazard when promoted onto another class."""

    match expression:
        case ast.Constant():
            return True
        case ast.UnaryOp(op=(ast.UAdd() | ast.USub() | ast.Not()), operand=operand):
            return _is_pure_constant_default(operand)
        case ast.Tuple(elts=elements):
            return all(_is_pure_constant_default(element) for element in elements)
        case _:
            return False


def _has_evaluated_default(inspection: MethodPromotionInspection) -> bool:
    defaults = (
        *inspection.method.args.defaults,
        *(
            default
            for default in inspection.method.args.kw_defaults
            if default is not None
        ),
    )
    return any(not _is_pure_constant_default(default) for default in defaults)


def _method_annotation_nodes(
    method: ast.FunctionDef | ast.AsyncFunctionDef,
) -> tuple[ast.expr, ...]:
    arguments = (
        *method.args.posonlyargs,
        *method.args.args,
        *method.args.kwonlyargs,
        *variadic_parameters(method.args),
    )
    return (
        *(
            argument.annotation
            for argument in ParameterAnnotations.of(arguments).annotated
        ),
        *declared_annotations(method),
    )


def _has_class_local_annotation_reference(
    inspection: MethodPromotionInspection,
) -> bool:
    return any(
        isinstance(node, ast.Name) and node.id in inspection.class_bound_names
        for annotation in _method_annotation_nodes(inspection.method)
        for node in ast.walk(annotation)
    )


def _has_attached_leading_comment(inspection: MethodPromotionInspection) -> bool:
    start_line = statement_start_line(inspection.method)
    if start_line <= 1 or start_line > len(inspection.source_lines):
        return False
    method_line = inspection.source_lines[start_line - 1]
    preceding_line = inspection.source_lines[start_line - 2]
    method_indent = method_line[: len(method_line) - len(method_line.lstrip())]
    preceding_indent = preceding_line[
        : len(preceding_line) - len(preceding_line.lstrip())
    ]
    return preceding_indent == method_indent and preceding_line.lstrip().startswith("#")


class MethodPromotionHazard(StrEnum):
    """One promotion hazard carrying its own syntax recognition behavior."""

    CUSTOM_METHOD_DECORATOR = (
        "custom_method_decorator",
        _has_custom_method_decorator,
        "prove the decorator's binding and application at both class definitions",
    )
    DIRECT_NAMESPACE_SENSITIVE_METHOD = (
        "direct_namespace_sensitive_method",
        _is_direct_namespace_sensitive,
        "prove preservation of the directly declared class namespace and generated methods; "
        "MRO-inherited pickle hooks (__getstate__, __setstate__, __getnewargs__, "
        "__getnewargs_ex__, __reduce__, __reduce_ex__) are admitted automatically on plain "
        "undecorated classes without a custom metaclass keyword",
    )
    EVALUATED_DEFAULT = (
        "evaluated_default",
        _has_evaluated_default,
        "prove the moved defaults retain their definition-time values and effects",
    )
    CLASS_LOCAL_ANNOTATION_REFERENCE = (
        "class_local_annotation_reference",
        _has_class_local_annotation_reference,
        "preserve annotation bindings to the original class namespace",
    )
    ATTACHED_LEADING_COMMENT = (
        "attached_leading_comment",
        _has_attached_leading_comment,
        "retain the attached source comment with its declaration",
    )

    predicate: MethodPromotionHazardPredicate
    promotion_requirement: str

    def __new__(
        cls,
        value: str,
        predicate: MethodPromotionHazardPredicate,
        promotion_requirement: str,
    ) -> Self:
        member = str.__new__(cls, value)
        member._value_ = value
        member.predicate = predicate
        member.promotion_requirement = promotion_requirement
        return member

    def is_present(self, inspection: MethodPromotionInspection) -> bool:
        return self.predicate(inspection)


@dataclass(frozen=True)
class ClassMethodPromotionSafetyProfile:
    """Complete promotion hazards derived from one current method declaration."""

    hazards: tuple[ClassScopeDependency | MethodPromotionHazard, ...]

    def failure_at(self, *, qualname: str, file_path: str, line: int) -> str:
        """Explain present hazards at the original declaration, not another owner."""
        requirements = "; ".join(
            f"{hazard.value}: {hazard.promotion_requirement}" for hazard in self.hazards
        )
        return (
            f"Class method {qualname} at {file_path}:{line} "
            f"needs promotion evidence: {requirements}"
        )

    @classmethod
    def from_method(
        cls,
        method: ast.FunctionDef | ast.AsyncFunctionDef,
        binding_snapshot: DecoratorBindings,
        class_bound_names: frozenset[str] = frozenset(),
        *,
        source_lines: tuple[str, ...],
        admitted_decorators: frozenset[str] = PROMOTABLE_METHOD_DECORATOR_IDENTITIES,
        admit_zero_arg_super: bool = False,
        admit_mro_pickle_hooks: bool = False,
    ) -> ClassMethodPromotionSafetyProfile:
        inspection = MethodPromotionInspection(
            method,
            binding_snapshot,
            class_bound_names,
            source_lines,
            admitted_decorators,
            admit_mro_pickle_hooks,
        )
        return cls(
            ClassScopeDependency.from_node(method, admit_zero_arg_super=admit_zero_arg_super)
            + tuple(
                hazard
                for hazard in MethodPromotionHazard
                if hazard.is_present(inspection)
            )
        )


@dataclass(frozen=True)
class CompactClassMethod:
    """AST-free method fact shared by exact promotion and anti-unification."""

    class_symbol: str
    method_name: str
    line: int
    line_count: int
    body_statement_count: int
    statement_sources: tuple[str, ...]
    exact_source_digest: str | None
    promotion_hazards: tuple[ClassScopeDependency | MethodPromotionHazard, ...]
    receiver_member_names: frozenset[str]
    receiver_steps: ClassMethodReceiverSteps = ClassMethodReceiverSteps(frozenset(), ())
    """The members read and the calls made through the receiver, for a method of any size
    (`receiver_member_names` is exact promotion's and is kept for a tiny method only)."""

    @property
    def statement_count(self) -> int:
        return self.body_statement_count

    @property
    def exact_promotion_source_digest(self) -> str | None:
        """Return the source identity only when exact promotion is safe."""

        return None if self.promotion_hazards else self.exact_source_digest

    @cached_property
    def semantic_profile(self) -> CompactClassMethodSemanticProfile:
        statements = _compact_class_method_statements_from_sources(
            self.statement_sources
        )
        coordinates = tuple(
            coordinate
            for statement_index, statement in enumerate(statements)
            for coordinate in _compact_class_method_coordinates(
                statement,
                ("body", statement_index),
            )
        )
        return CompactClassMethodSemanticProfile(
            skeleton=tuple(
                _compact_class_method_statement_skeleton(statement)
                for statement in statements
            ),
            coordinates=coordinates,
        )


class _CompactClassMethodSemanticSkeletonNormalizer(ast.NodeTransformer):
    def visit_arg(self, node: ast.arg) -> ast.arg:
        del node
        return ast.arg(arg="ARG", annotation=None, type_comment=None)

    def visit_Name(self, node: ast.Name) -> ast.AST:
        return ast.copy_location(ast.Name(id="VAR", ctx=node.ctx), node)

    def visit_Attribute(self, node: ast.Attribute) -> ast.AST:
        return ast.copy_location(
            ast.Attribute(
                value=self.visit(node.value),
                attr="ATTR",
                ctx=node.ctx,
            ),
            node,
        )

    def visit_Constant(self, node: ast.Constant) -> ast.AST:
        return ast.copy_location(ast.Constant(value="CONST"), node)


def _compact_class_method_statement_skeleton(statement: ast.stmt) -> str:
    normalized = _CompactClassMethodSemanticSkeletonNormalizer().visit(statement)
    return fast_ast_dump(normalized)


def _compact_class_method_coordinates(
    node: ast.AST,
    path: tuple[object, ...] = (),
) -> tuple[CompactMethodSemanticCoordinate, ...]:
    coordinates: list[CompactMethodSemanticCoordinate] = []
    coordinate_path = tuple(str(item) for item in path)
    if isinstance(node, ast.Constant):
        coordinates.append(
            CompactMethodSemanticCoordinate(
                coordinate_path,
                CompactMethodSemanticCoordinateKind.CONSTANT,
                repr(node.value),
            )
        )
    elif isinstance(node, ast.Name):
        coordinates.append(
            CompactMethodSemanticCoordinate(
                coordinate_path,
                CompactMethodSemanticCoordinateKind.NAME,
                node.id,
            )
        )
    elif isinstance(node, ast.Attribute):
        if isinstance(node.value, ast.Name) and node.value.id == "self":
            coordinates.append(
                CompactMethodSemanticCoordinate(
                    coordinate_path,
                    CompactMethodSemanticCoordinateKind.SELF_ATTRIBUTE,
                    node.attr,
                )
            )
        else:
            coordinates.append(
                CompactMethodSemanticCoordinate(
                    coordinate_path,
                    CompactMethodSemanticCoordinateKind.ATTRIBUTE,
                    ast.unparse(node),
                )
            )
    elif isinstance(node, ast.Call):
        coordinates.append(
            CompactMethodSemanticCoordinate(
                tuple(str(item) for item in (*path, "func")),
                CompactMethodSemanticCoordinateKind.CALL,
                ast.unparse(node.func),
            )
        )
    skipped_fields = {"func"} if isinstance(node, ast.Call) else set()
    for field_name, value in ast.iter_fields(node):
        if field_name in skipped_fields:
            continue
        if isinstance(value, ast.AST):
            coordinates.extend(
                _compact_class_method_coordinates(value, (*path, field_name))
            )
        elif isinstance(value, list):
            for index, item in enumerate(value):
                if isinstance(item, ast.AST):
                    coordinates.extend(
                        _compact_class_method_coordinates(
                            item,
                            (*path, field_name, index),
                        )
                    )
    return tuple(coordinates)


def _compact_class_method_statements_from_sources(
    statement_sources: tuple[str, ...],
) -> tuple[ast.stmt, ...]:
    statements = tuple(ast.parse("\n".join(statement_sources)).body)
    if len(statements) != len(statement_sources):
        raise ValueError("Method-family statement source lost its AST boundary")
    return statements


def _compact_class_method(
    class_symbol: str,
    method: ast.FunctionDef | ast.AsyncFunctionDef,
    source_lines: tuple[str, ...],
    binding_snapshot: DecoratorBindings,
    class_bound_names: frozenset[str],
    *,
    include_family_semantics: bool,
    body: list[ast.stmt],
) -> CompactClassMethod:
    start_line = statement_start_line(method)
    is_tiny_role = len(body) <= 2
    safety_profile = (
        ClassMethodPromotionSafetyProfile.from_method(
            method,
            binding_snapshot,
            class_bound_names,
            source_lines=source_lines,
        )
        if is_tiny_role
        else None
    )
    receiver_steps = ClassMethodReceiverSteps.from_method(method)
    return CompactClassMethod(
        class_symbol=class_symbol,
        method_name=method.name,
        line=start_line,
        line_count=max(1, (method.end_lineno or method.lineno) - start_line + 1),
        body_statement_count=len(body),
        statement_sources=(
            tuple(ast.unparse(statement) for statement in body)
            if include_family_semantics and len(body) >= 3
            else ()
        ),
        exact_source_digest=(
            hashlib.blake2s(
                "".join(
                    source_lines[start_line - 1 : (method.end_lineno or method.lineno)]
                ).encode("utf-8"),
                digest_size=16,
            ).hexdigest()
            if is_tiny_role
            else None
        ),
        promotion_hazards=() if safety_profile is None else safety_profile.hazards,
        receiver_member_names=receiver_steps.members if is_tiny_role else frozenset(),
        receiver_steps=receiver_steps,
    )


@ScanCache.cached
def _cached_class_methods() -> dict[
    tuple[str, str, frozenset[str] | None, tuple[tuple[bool, ...], ...]],
    tuple[int, tuple[CompactClassMethod, ...]],
]:
    """Reuse compact method facets for unchanged classes across virtual snapshots."""

    return {}


def _compact_class_methods(
    parsed_module: ParsedModule,
    indexed_class_nodes: tuple[tuple[str, ast.ClassDef], ...],
    binding_snapshots: Mapping[int | None, DecoratorBindings],
    *,
    method_names: frozenset[str] | None = None,
) -> tuple[CompactClassMethod, ...]:
    methods: list[CompactClassMethod] = []
    source_lines = parsed_module.source_segments.lines
    cache = _cached_class_methods() if ScanCache.active() is not None else None
    for qualname, node in indexed_class_nodes:
        class_symbol = f"{parsed_module.module_name}.{qualname}"
        fn_stmts = tuple(
            statement
            for statement in FunctionDefinition.within(node.body)
            if method_names is None or statement.name in method_names
        )
        if not fn_stmts:
            continue
        bindings = binding_snapshots[node.lineno]
        if cache is not None and node.end_lineno is not None:
            class_src = "".join(source_lines[node.lineno - 1 : node.end_lineno])
            decorator_flags = tuple(
                bindings.decorators_bound_to(
                    statement, PROMOTABLE_METHOD_DECORATOR_IDENTITIES
                )
                if statement.decorator_list
                else ()
                for statement in fn_stmts
            )
            key = (class_symbol, class_src, method_names, decorator_flags)
            cached = cache.get(key)
            if cached is not None:
                cached_lineno, cached_methods = cached
                delta = node.lineno - cached_lineno
                if delta == 0:
                    methods.extend(cached_methods)
                else:
                    methods.extend(
                        replace(method, line=method.line + delta)
                        for method in cached_methods
                    )
                continue
        class_bound_names = LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names(node.body)
        establishes_nominal_family = any(
            ClassSymbolResolutionAuthority.establishes_nominal_family(declared_name)
            for base in node.bases
            if (
                declared_name := ClassSymbolResolutionAuthority.declared_base_name(base)
            )
            is not None
        )
        class_methods: list[CompactClassMethod] = []
        for statement in fn_stmts:
            body = _trim_leading_docstring(list(statement.body))
            if not establishes_nominal_family and len(body) > 2:
                continue
            class_methods.append(
                _compact_class_method(
                    class_symbol,
                    statement,
                    source_lines,
                    bindings,
                    class_bound_names,
                    include_family_semantics=establishes_nominal_family,
                    body=body,
                )
            )
        if cache is not None and node.end_lineno is not None:
            cache[key] = (node.lineno, tuple(class_methods))
        methods.extend(class_methods)
    return tuple(methods)


def _is_classmethod(method: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    return any(
        _terminal_reference_name(decorator) == "classmethod"
        for decorator in method.decorator_list
    )
