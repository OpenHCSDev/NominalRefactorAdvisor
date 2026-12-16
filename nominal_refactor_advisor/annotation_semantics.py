"""Nominal authorities for Python annotation syntax semantics."""

from __future__ import annotations

import ast
import re
import typing
from dataclasses import dataclass
from enum import Enum
from functools import cached_property, singledispatch

from nominal_refactor_advisor.builtin_calls import BuiltinCallName
from nominal_refactor_advisor.lexical_bindings import LEXICAL_SCOPE_BINDING_AUTHORITY


class TypeWrapper(Enum):
    """A typing subscript whose slice is the type it annotates, by its spellings.

    ``type[X]`` and ``typing.Type[X]`` are one wrapper, the class object of
    ``X``, spelled twice.
    """

    OPTIONAL = ("Optional",)
    REQUIRED = ("Required",)
    NOT_REQUIRED = ("NotRequired",)
    CLASS_OBJECT = (BuiltinCallName.TYPE.value, "Type")

    def spelled_by(self, name: str | None) -> bool:
        return name in self.value

    @classmethod
    def wraps(cls, name: str | None) -> bool:
        """Whether a subscript rooted at ``name`` annotates its slice's type."""

        return any(wrapper.spelled_by(name) for wrapper in cls)


TYPING_MODULES = frozenset((typing.__name__, "typing_extensions"))
"""The modules exporting the typing special forms."""


class TypeQualifier(Enum):
    """A typing subscript qualifying a variable that holds a value of its slice's type.

    ``x: ClassVar[E]`` and ``x: Final[E]`` hold an ``E``; unlike a
    ``TypeWrapper`` such as ``type[E]``, the qualifier never changes what the
    value is.
    """

    CLASS_VARIABLE = "ClassVar"
    FINAL = "Final"

    @property
    def qualified_names(self) -> frozenset[str]:
        """The qualifier as each of `TYPING_MODULES` exports it."""

        return frozenset(f"{module}.{self.value}" for module in TYPING_MODULES)

    @classmethod
    def qualifies(cls, qualified: str) -> bool:
        """Whether a qualified name is one of the qualifiers a typing module exports."""

        return any(qualified in qualifier.qualified_names for qualifier in cls)


@dataclass(frozen=True)
class ClassVarAnnotationAuthority:
    """Own recognition of typing.ClassVar annotation roots."""

    root_name: str = TypeQualifier.CLASS_VARIABLE.value

    def matches(self, annotation: ast.AST) -> bool:
        return self.annotation_root_name(annotation) == self.root_name

    def matches_source(self, annotation_source: str) -> bool:
        return self.annotation_source_root_name(annotation_source) == self.root_name

    def annotation_root_name(self, annotation: ast.AST) -> str | None:
        if isinstance(annotation, ast.Name):
            return annotation.id
        if isinstance(annotation, ast.Attribute):
            return annotation.attr
        if isinstance(annotation, ast.Subscript):
            return self.annotation_root_name(annotation.value)
        return None

    @staticmethod
    def annotation_source_root_name(annotation_source: str) -> str:
        annotation_root = annotation_source.partition("[")[0].strip()
        return annotation_root.rsplit(".", maxsplit=1)[-1]


CLASSVAR_ANNOTATION_AUTHORITY = ClassVarAnnotationAuthority()


@dataclass(frozen=True)
class NominalAnnotationSourceAuthority:
    """Own source projection for annotations that name one concrete type."""

    erased_type_names: frozenset[str] = frozenset(("Any", "object"))

    def source_or_none(self, annotation: ast.AST) -> str | None:
        reference = self.reference_or_none(annotation)
        if reference is None:
            return None
        if self.terminal_name(reference) in self.erased_type_names:
            return None
        return ast.unparse(reference)

    def deferred_source_or_none(self, annotation: ast.AST) -> str | None:
        """Return an evaluation-safe forward-reference source projection."""

        source = self.source_or_none(annotation)
        return f'"{source}"' if source is not None else None

    @classmethod
    def reference_or_none(
        cls,
        annotation: ast.AST,
    ) -> ast.Name | ast.Attribute | None:
        reference = cls.expression_or_none(annotation)
        return (
            reference
            if isinstance(reference, ast.Name | ast.Attribute)
            and cls.reference_parts(reference) is not None
            else None
        )

    @staticmethod
    def expression_or_none(annotation: ast.AST) -> ast.AST | None:
        if isinstance(annotation, ast.Constant) and isinstance(annotation.value, str):
            try:
                return ast.parse(annotation.value, mode="eval").body
            except SyntaxError:
                return None
        return annotation

    @classmethod
    def subscript_or_none(cls, annotation: ast.AST) -> ast.Subscript | None:
        expression = cls.expression_or_none(annotation)
        return expression if isinstance(expression, ast.Subscript) else None

    def reference_parts_or_none(
        self,
        annotation: ast.AST,
    ) -> tuple[str, ...] | None:
        reference = self.reference_or_none(annotation)
        if reference is None or self.terminal_name(reference) in self.erased_type_names:
            return None
        return self.reference_parts(reference)

    def reference_parts_from_source(
        self,
        annotation_source: str,
    ) -> tuple[str, ...] | None:
        try:
            annotation = ast.parse(annotation_source, mode="eval").body
        except SyntaxError:
            return None
        return self.reference_parts_or_none(annotation)

    def annotation_allows_callable(self, annotation_source: str) -> bool:
        """Whether a type annotation permits a callable value (`Callable[...]`, qualifiers, or unions)."""

        try:
            annotation = ast.parse(annotation_source, mode="eval").body
        except SyntaxError:
            return False
        return _ast_annotation_allows_callable(annotation)

    @classmethod
    def reference_parts(
        cls,
        reference: ast.Name | ast.Attribute,
    ) -> tuple[str, ...] | None:
        if isinstance(reference, ast.Name):
            return (reference.id,)
        parent = (
            cls.reference_parts(reference.value)
            if isinstance(reference.value, ast.Name | ast.Attribute)
            else None
        )
        return None if parent is None else (*parent, reference.attr)

    @staticmethod
    def terminal_name(annotation: ast.Name | ast.Attribute) -> str:
        return annotation.id if isinstance(annotation, ast.Name) else annotation.attr


NOMINAL_ANNOTATION_SOURCE_AUTHORITY = NominalAnnotationSourceAuthority()

_TRANSPARENT_CALLABLE_WRAPPER_ROOTS = frozenset(
    (
        TypeQualifier.CLASS_VARIABLE.value,
        TypeQualifier.FINAL.value,
        "Optional",
        "Required",
        "NotRequired",
        "Union",
    )
)


@singledispatch
def _ast_annotation_allows_callable(node: ast.AST) -> bool:
    del node
    return False


@_ast_annotation_allows_callable.register
def _ast_name_allows_callable(node: ast.Name) -> bool:
    return node.id == "Callable"


@_ast_annotation_allows_callable.register
def _ast_attribute_allows_callable(node: ast.Attribute) -> bool:
    return node.attr == "Callable"


@_ast_annotation_allows_callable.register
def _ast_constant_allows_callable(node: ast.Constant) -> bool:
    parsed = NominalAnnotationSourceAuthority.expression_or_none(node)
    if parsed is None or parsed is node:
        return False
    return _ast_annotation_allows_callable(parsed)


@_ast_annotation_allows_callable.register
def _ast_binop_allows_callable(node: ast.BinOp) -> bool:
    return _ast_annotation_allows_callable(node.left) or _ast_annotation_allows_callable(
        node.right
    )


@_ast_annotation_allows_callable.register
def _ast_subscript_allows_callable(node: ast.Subscript) -> bool:
    if _ast_annotation_allows_callable(node.value):
        return True
    root_name = CLASSVAR_ANNOTATION_AUTHORITY.annotation_root_name(node.value)
    parameters = _StringizedAnnotationLiteralCollector._subscript_parameters(node.slice)
    if root_name in _StringizedAnnotationLiteralCollector._TYPE_THEN_VALUE_PARAMETER_ROOTS:
        return bool(parameters) and _ast_annotation_allows_callable(parameters[0])
    if root_name in _TRANSPARENT_CALLABLE_WRAPPER_ROOTS:
        return any(_ast_annotation_allows_callable(part) for part in parameters)
    return False


@dataclass(frozen=True)
class ModuleNameReferenceScope:
    """Class scopes governing whether a name resolves from a module."""

    owner_classes: tuple[ast.ClassDef, ...]

    def resolves_module_name(
        self,
        name: str,
        self_binding_owner: ast.ClassDef | None,
    ) -> bool:
        return all(
            owner is self_binding_owner
            or name not in LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names(owner.body)
            for owner in self.owner_classes
        )


@dataclass(frozen=True)
class StringizedAnnotationSurface(ModuleNameReferenceScope):
    """One string literal parsed as annotation syntax in its class scope."""

    literal: ast.Constant

    @classmethod
    def from_annotation(
        cls,
        expression: ast.expr,
        *,
        owner_classes: tuple[ast.ClassDef, ...] = (),
    ) -> tuple[StringizedAnnotationSurface, ...]:
        """Project string literals occupying type-expression positions."""

        return tuple(
            cls(literal=literal, owner_classes=owner_classes)
            for literal in _StringizedAnnotationLiteralCollector.collect(expression)
        )

    @cached_property
    def expression(self) -> ast.expr | None:
        try:
            expression = ast.parse(self.literal.value, mode="eval").body
        except SyntaxError:
            return None
        return expression

    def reference_count(self, name: str) -> int:
        expression = self.expression
        if expression is None:
            return 0
        return _StringizedAnnotationNameCollector.count(expression, name)

    def renamed_source(
        self,
        literal_source: str,
        *,
        old_name: str,
        new_name: str,
    ) -> str:
        """Rename exactly the parsed name references in one literal token."""

        expected_count = self.reference_count(old_name)
        if expected_count == 0:
            raise ValueError(
                f"Stringized annotation does not reference {old_name!r}"
            )
        name_pattern = re.compile(rf"(?<![\w]){re.escape(old_name)}(?![\w])")
        if len(tuple(name_pattern.finditer(literal_source))) != expected_count:
            raise ValueError(
                "Stringized annotation source does not reconstruct its parsed names"
            )
        return name_pattern.sub(new_name, literal_source)


class _StringizedAnnotationLiteralCollector:
    """Identify deferred type expressions without treating values as types."""

    _VALUE_PARAMETER_ROOTS = frozenset(("Literal",))
    _TYPE_THEN_VALUE_PARAMETER_ROOTS = frozenset(("Annotated",))

    def __init__(self) -> None:
        self.literals: list[ast.Constant] = []

    @classmethod
    def collect(cls, expression: ast.expr) -> tuple[ast.Constant, ...]:
        collector = cls()
        collector.visit_type_expression(expression)
        return tuple(collector.literals)

    def visit_type_expression(self, expression: ast.expr) -> None:
        if isinstance(expression, ast.Constant):
            if isinstance(expression.value, str):
                self.literals.append(expression)
            return
        if isinstance(expression, ast.Subscript):
            root_reference = NOMINAL_ANNOTATION_SOURCE_AUTHORITY.reference_or_none(
                expression.value
            )
            root_name = (
                NOMINAL_ANNOTATION_SOURCE_AUTHORITY.terminal_name(root_reference)
                if root_reference is not None
                else None
            )
            parameters = self._subscript_parameters(expression.slice)
            if root_name in self._VALUE_PARAMETER_ROOTS:
                return
            if root_name in self._TYPE_THEN_VALUE_PARAMETER_ROOTS:
                if parameters:
                    self.visit_type_expression(parameters[0])
                return
        if isinstance(expression, ast.Call):
            return
        for child in ast.iter_child_nodes(expression):
            if isinstance(child, ast.expr):
                self.visit_type_expression(child)

    @staticmethod
    def _subscript_parameters(expression: ast.expr) -> tuple[ast.expr, ...]:
        if isinstance(expression, ast.Tuple):
            return tuple(expression.elts)
        return (expression,)


class _StringizedAnnotationNameCollector:
    """Count names recursively exposed by deferred type expressions."""

    @classmethod
    def count(cls, expression: ast.expr, name: str) -> int:
        direct_count = sum(
            isinstance(node, ast.Name) and node.id == name
            for node in ast.walk(expression)
        )
        return direct_count + sum(
            cls.count(nested_expression, name)
            for surface in StringizedAnnotationSurface.from_annotation(expression)
            for nested_expression in (surface.expression,)
            if nested_expression is not None
        )
