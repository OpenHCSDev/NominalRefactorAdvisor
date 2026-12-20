from __future__ import annotations

import sys

import ast
from abc import (
    ABC,
    abstractmethod,
)
from collections.abc import (
    Hashable,
    Mapping,
)
from dataclasses import dataclass

from nominal_refactor_advisor.resident_store import sheddable_lru_cache
from functools import singledispatch
from typing import (
    Generic,
    Self,
    TypeAlias,
    TypeVar,
    cast,
)

from nominal_refactor_advisor.value_graph import FastSlottedState

ValueExpressionNode: TypeAlias = ast.expr | ast.Slice
WriteT = TypeVar("WriteT")


@dataclass(frozen=True)
class LiteralExpressionEffects:
    """Literal-only evaluation and release cannot invoke repository objects.

    This proves expression effects, not the identity of the target runtime value.
    The native literal parser rejects names, calls and overloaded operations.
    """

    node: ValueExpressionNode

    @property
    def hashable_value(self) -> Hashable:
        """Exact literal values can establish native key equality without user hooks."""
        value = self.value
        try:
            hash(value)
        except TypeError as error:
            raise ValueError("Literal value is not a native mapping key") from error
        return cast(Hashable, value)

    @property
    def value(self) -> object:
        if isinstance(self.node, ast.Constant):
            return self.node.value
        return ast.literal_eval(self.node)

    def require_closed(self) -> None:
        _ = self.value


ResolutionContextT = TypeVar("ResolutionContextT")
TargetResolutionT = TypeVar("TargetResolutionT")


class MappingKeyResolverABC(ABC, Generic[ResolutionContextT]):
    """Resolve nonliteral mapping keys through their nominal declaration owner."""

    @abstractmethod
    def _lexical_mapping_key(
        self,
        reference: LexicalValueReference,
        context: ResolutionContextT,
    ) -> Hashable:
        raise NotImplementedError


class ValueExpressionResolverABC(ABC, Generic[ResolutionContextT, TargetResolutionT]):
    """Resolve lexical and opaque expressions without depending on source flow."""

    @abstractmethod
    def _lexical_value_resolution(
        self,
        reference: LexicalValueReference,
        context: ResolutionContextT,
    ) -> TargetResolutionT:
        raise NotImplementedError

    @abstractmethod
    def _unproved_value_resolution(
        self, context: ResolutionContextT
    ) -> TargetResolutionT:
        raise NotImplementedError

    def _function_expression_resolution(
        self,
        context: ResolutionContextT,
    ) -> TargetResolutionT:
        """A function expression needs its original creation and activation proof."""
        return self._unproved_value_resolution(context)

    def _empty_dictionary_resolution(
        self,
        context: ResolutionContextT,
    ) -> TargetResolutionT:
        """Source shape alone proves no dictionary creation or object identity."""
        return self._unproved_value_resolution(context)


class ValueExpressionShapeABC(ABC):
    """Retained lexical shape, independent of interpreter requirements."""

    __slots__ = ()

    @property
    def lexical_reference(self) -> LexicalValueReference | None:
        return None

    @property
    def constant_string(self) -> str | None:
        return None

    @property
    def pair_key(self) -> str | None:
        """A declared key in a two-element key/value pair, when known."""
        return None

    def pair_key_from(self, first: ValueExpressionShapeABC) -> str | None:
        """Use the first literal unless this second member is a string literal."""
        if self.constant_string is not None:
            return None
        return first.constant_string

    @property
    def iterated_pair_keys(self) -> frozenset[str]:
        return frozenset()

    @property
    def iterated_mapping_keys(self) -> frozenset[str]:
        return frozenset()


class NonLexicalValueShape(ValueExpressionShapeABC):
    """A value without an exact lexical reference."""

    __slots__ = ()


class CompactValueExpression(FastSlottedState, ValueExpressionShapeABC):
    """AST-free value shape used by signatures and call projections."""

    __slots__ = ()

    def require_mapping_key(self) -> Hashable:
        """Require native literal equality; lexical spelling supplies no such proof."""
        raise ValueError("Source mapping key equality remains unproved")

    def resolve_mapping_key(
        self,
        resolver: MappingKeyResolverABC[ResolutionContextT],
        context: ResolutionContextT,
    ) -> Hashable:
        """Resolve literals locally and delegate declaration-owned key semantics."""

        del resolver, context
        return self.require_mapping_key()

    @property
    def constant_strings(self) -> tuple[str, ...]:
        """The string this expression is, or none."""

        return tuple(string for string in (self.constant_string,) if string is not None)

    @property
    def value_is_none_literal(self) -> bool:
        return False

    @abstractmethod
    def resolve_value(
        self,
        resolver: ValueExpressionResolverABC[ResolutionContextT, TargetResolutionT],
        context: ResolutionContextT,
    ) -> TargetResolutionT:
        """Project this retained expression through the complete compact value family."""
        raise NotImplementedError

    @staticmethod
    def project(expression: ValueExpressionNode) -> CompactValueExpression:
        return _project_value_expression(expression)

    def record_write(self, writes: dict[str, WriteT], name: str, row: WriteT) -> None:
        """An assigned value is the latest direct write of its name."""
        writes[name] = row

    def matches_reference_parts(self, owner):
        """Check whether this value expression is a lexical reference in accepted parts."""
        return False


@sheddable_lru_cache(maxsize=131072)
def _intern_lexical_value_reference(
    root_name: str,
    attribute_path: tuple[str, ...],
) -> LexicalValueReference:
    obj = object.__new__(LexicalValueReference)
    object.__setattr__(obj, "root_name", sys.intern(root_name))
    object.__setattr__(
        obj,
        "attribute_path",
        tuple(sys.intern(part) for part in attribute_path) if attribute_path else (),
    )
    return obj


@dataclass(frozen=True, slots=True, init=False)
class LexicalValueReference(CompactValueExpression):
    """An exact Name/Attribute chain rooted in one lexical binding."""

    root_name: str
    attribute_path: tuple[str, ...] = ()

    def __new__(
        cls,
        root_name: str,
        attribute_path: tuple[str, ...] = (),
    ) -> LexicalValueReference:
        return _intern_lexical_value_reference(root_name, attribute_path)

    def __reduce__(self) -> tuple[object, tuple[str, tuple[str, ...]]]:
        return (_intern_lexical_value_reference, (self.root_name, self.attribute_path))

    def resolve_mapping_key(
        self,
        resolver: MappingKeyResolverABC[ResolutionContextT],
        context: ResolutionContextT,
    ) -> Hashable:
        return resolver._lexical_mapping_key(self, context)

    def resolve_value(
        self,
        resolver: ValueExpressionResolverABC[ResolutionContextT, TargetResolutionT],
        context: ResolutionContextT,
    ) -> TargetResolutionT:
        return resolver._lexical_value_resolution(self, context)

    def names_attribute(self, name: str) -> bool:
        """Whether this path selects the named attribute, not a same-spelled root."""
        return bool(self.attribute_path and self.attribute_path[-1] == name)

    def is_prefix_of(self, other: LexicalValueReference) -> bool:
        """Whether replacing this reference can replace the other's value."""
        return (
            self.root_name == other.root_name
            and other.attribute_path[: len(self.attribute_path)] == self.attribute_path
        )

    def select_expression(
        self,
        root: ast.Name,
        parent_by_node: Mapping[ast.AST, ast.AST],
    ) -> ast.expr | None:
        """Select this exact access prefix from an already-owned root."""
        if root.id != self.root_name:
            return None
        expression: ast.expr = root
        for attribute_name in self.attribute_path:
            parent = parent_by_node[expression]
            if not (
                isinstance(parent, ast.Attribute)
                and parent.value is expression
                and parent.attr == attribute_name
            ):
                return None
            expression = parent
        return expression

    @classmethod
    def from_expression(cls, expression: ValueExpressionNode) -> Self | None:
        parts: list[str] = []
        current = expression
        while isinstance(current, ast.Attribute):
            parts.append(current.attr)
            current = current.value
        if not isinstance(current, ast.Name):
            return None
        return cls(current.id, tuple(reversed(parts)))

    @property
    def lexical_reference(self) -> Self:
        return self

    @property
    def terminal_name(self) -> str:
        return self.attribute_path[-1] if self.attribute_path else self.root_name

    @property
    def parts(self) -> tuple[str, ...]:
        return (self.root_name, *self.attribute_path)

    def as_expression(self) -> ast.expr:
        expression: ast.expr = ast.Name(id=self.root_name, ctx=ast.Load())
        for attribute_name in self.attribute_path:
            expression = ast.Attribute(
                value=expression,
                attr=attribute_name,
                ctx=ast.Load(),
            )
        return expression

    def matches_reference_parts(self, owner):
        return self.parts in owner._accepted_reference_parts


@dataclass(frozen=True, slots=True)
class OpaqueValueExpression(NonLexicalValueShape, CompactValueExpression):
    """A value whose identity is transformed or dynamically computed."""

    def resolve_value(
        self,
        resolver: ValueExpressionResolverABC[ResolutionContextT, TargetResolutionT],
        context: ResolutionContextT,
    ) -> TargetResolutionT:
        return resolver._unproved_value_resolution(context)


@dataclass(frozen=True, slots=True)
class UnassignedValueExpression(OpaqueValueExpression):
    """A declaration that assigns nothing (a bare annotation): no key, no write."""

    def require_mapping_key(self) -> Hashable:
        raise ValueError("Class member has no assigned key value")

    def resolve_mapping_key(
        self,
        resolver: MappingKeyResolverABC[ResolutionContextT],
        context: ResolutionContextT,
    ) -> Hashable:
        raise ValueError("Class member has no assigned key value")

    def record_write(self, writes: dict[str, WriteT], name: str, row: WriteT) -> None:
        return None


@dataclass(frozen=True, slots=True)
class EmptyDictionaryExpression(OpaqueValueExpression):
    """Original empty dictionary syntax, not its activation or resulting object."""

    def resolve_value(
        self,
        resolver: ValueExpressionResolverABC[ResolutionContextT, TargetResolutionT],
        context: ResolutionContextT,
    ) -> TargetResolutionT:
        return resolver._empty_dictionary_resolution(context)


@dataclass(frozen=True, slots=True)
class LiteralKeyExpression(OpaqueValueExpression):
    """Exact literal key semantics, not the identity of an analyzed runtime object.

    Produced by the shared literal evaluator from an original expression node.
    Ordinary value resolution deliberately retains the inherited unknown identity.
    """

    value: Hashable

    def require_mapping_key(self) -> Hashable:
        return self.value

    @property
    def constant_string(self) -> str | None:
        return self.value if isinstance(self.value, str) else None

    @property
    def value_is_none_literal(self) -> bool:
        return self.value is None


@dataclass(frozen=True, slots=True)
class FunctionExpression(OpaqueValueExpression):
    """Function-creating syntax; neither invocation nor installation is implied."""

    def resolve_value(
        self,
        resolver: ValueExpressionResolverABC[ResolutionContextT, TargetResolutionT],
        context: ResolutionContextT,
    ) -> TargetResolutionT:
        return resolver._function_expression_resolution(context)


@singledispatch
def _project_value_expression(node: ast.AST) -> CompactValueExpression:
    """External syntax dispatch derives from each projection's argument type."""
    del node
    return OpaqueValueExpression()


@_project_value_expression.register
def _project_constant_expression(node: ast.Constant) -> CompactValueExpression:
    try:
        hash(node.value)
    except TypeError:
        return OpaqueValueExpression()
    return LiteralKeyExpression(cast(Hashable, node.value))


@_project_value_expression.register
def _project_literal_compound_expression(
    node: ast.Tuple | ast.UnaryOp | ast.BinOp,
) -> CompactValueExpression:
    try:
        return LiteralKeyExpression(LiteralExpressionEffects(node).hashable_value)
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
        return OpaqueValueExpression()


@_project_value_expression.register
def _project_lexical_expression(
    node: ast.Name | ast.Attribute,
) -> CompactValueExpression:
    reference = LexicalValueReference.from_expression(node)
    return OpaqueValueExpression() if reference is None else reference


@_project_value_expression.register
def _project_dictionary_expression(node: ast.Dict) -> CompactValueExpression:
    return OpaqueValueExpression() if node.keys else EmptyDictionaryExpression()


@_project_value_expression.register
def _project_function_expression(node: ast.Lambda) -> CompactValueExpression:
    return FunctionExpression()
