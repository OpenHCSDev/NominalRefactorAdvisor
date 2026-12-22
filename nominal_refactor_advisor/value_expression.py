from __future__ import annotations
from nominal_refactor_advisor.class_families.declarative import declare_record
import sys
import ast
from abc import ABC, abstractmethod
from collections.abc import Hashable, Mapping
from dataclasses import dataclass
from nominal_refactor_advisor.resident_store import sheddable_lru_cache
from typing import Generic, Self, TypeAlias, TypeVar, cast
from nominal_refactor_advisor.value_graph import FastSlottedState
from nominal_refactor_advisor.descriptor_algebra import ConstantProperty
ValueExpressionNode: TypeAlias = ast.expr | ast.Slice
WriteT = TypeVar('WriteT')

@dataclass(frozen=True)
class LiteralExpressionEffects:
    node: ValueExpressionNode
    @property
    def hashable_value(self) -> Hashable:
        value = self.value
        try: hash(value)
        except TypeError as error: raise ValueError('Literal value is not a native mapping key') from error
        return cast(Hashable, value)
    @property
    def value(self) -> object: return self.node.value if isinstance(self.node, ast.Constant) else ast.literal_eval(self.node)
    def require_closed(self) -> None: _ = self.value
ResolutionContextT = TypeVar('ResolutionContextT')
TargetResolutionT = TypeVar('TargetResolutionT')

class MappingKeyResolverABC(ABC, Generic[ResolutionContextT]):
    @abstractmethod
    def _lexical_mapping_key(self, reference: LexicalValueReference, context: ResolutionContextT) -> Hashable: raise NotImplementedError

class ValueExpressionResolverABC(ABC, Generic[ResolutionContextT, TargetResolutionT]):
    @abstractmethod
    def _lexical_value_resolution(self, reference: LexicalValueReference, context: ResolutionContextT) -> TargetResolutionT: raise NotImplementedError
    @abstractmethod
    def _unproved_value_resolution(self, context: ResolutionContextT) -> TargetResolutionT: raise NotImplementedError
    def _function_expression_resolution(self, context: ResolutionContextT) -> TargetResolutionT: return self._unproved_value_resolution(context)
    def _empty_dictionary_resolution(self, context: ResolutionContextT) -> TargetResolutionT: return self._unproved_value_resolution(context)

class ValueExpressionShapeABC(ABC):
    __slots__ = ()
    lexical_reference = ConstantProperty(None)
    constant_string = ConstantProperty[str | None](None)
    pair_key = ConstantProperty[str | None](None)
    def pair_key_from(self, first: ValueExpressionShapeABC) -> str | None: return None if self.constant_string is not None else first.constant_string
    @property
    def iterated_pair_keys(self) -> frozenset[str]: return frozenset()
    @property
    def iterated_mapping_keys(self) -> frozenset[str]: return frozenset()

class NonLexicalValueShape(ValueExpressionShapeABC):
    __slots__ = ()

class CompactValueExpression(FastSlottedState, ValueExpressionShapeABC):
    __slots__ = ()
    def require_mapping_key(self) -> Hashable: raise ValueError('Source mapping key equality remains unproved')
    def resolve_mapping_key(self, resolver: MappingKeyResolverABC[ResolutionContextT], context: ResolutionContextT) -> Hashable: return self.require_mapping_key()
    @property
    def constant_strings(self) -> tuple[str, ...]: return tuple((string for string in (self.constant_string,) if string is not None))
    value_is_none_literal = ConstantProperty[bool](False)
    @abstractmethod
    def resolve_value(self, resolver: ValueExpressionResolverABC[ResolutionContextT, TargetResolutionT], context: ResolutionContextT) -> TargetResolutionT: raise NotImplementedError
    @staticmethod
    def project(expression: ValueExpressionNode) -> CompactValueExpression:
        node = expression
        match node:
            case ast.Constant():
                try: hash(node.value)
                except TypeError: return OpaqueValueExpression()
                return LiteralKeyExpression(cast(Hashable, node.value))
            case ast.Tuple() | ast.UnaryOp() | ast.BinOp():
                try: return LiteralKeyExpression(LiteralExpressionEffects(node).hashable_value)
                except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError): return OpaqueValueExpression()
            case ast.Name() | ast.Attribute(): return OpaqueValueExpression() if (reference := LexicalValueReference.from_expression(node)) is None else reference
            case ast.Dict(): return OpaqueValueExpression() if node.keys else EmptyDictionaryExpression()
            case ast.Lambda(): return FunctionExpression()
            case _: return OpaqueValueExpression()
    def record_write(self, writes: dict[str, WriteT], name: str, row: WriteT) -> None: writes[name] = row
    def matches_reference_parts(self, owner): return False

@sheddable_lru_cache(maxsize=131072)
def _intern_lexical_value_reference(root_name: str, attribute_path: tuple[str, ...]) -> LexicalValueReference:
    obj = object.__new__(LexicalValueReference)
    object.__setattr__(obj, 'root_name', sys.intern(root_name))
    object.__setattr__(obj, 'attribute_path', tuple((sys.intern(part) for part in attribute_path)) if attribute_path else ())
    return obj

@dataclass(frozen=True, slots=True, init=False)
class LexicalValueReference(CompactValueExpression):
    root_name: str
    attribute_path: tuple[str, ...] = ()
    def __new__(cls, root_name: str, attribute_path: tuple[str, ...]=()) -> LexicalValueReference: return _intern_lexical_value_reference(root_name, attribute_path)
    def __reduce__(self) -> tuple[object, tuple[str, tuple[str, ...]]]: return (_intern_lexical_value_reference, (self.root_name, self.attribute_path))
    def resolve_mapping_key(self, resolver: MappingKeyResolverABC[ResolutionContextT], context: ResolutionContextT) -> Hashable: return resolver._lexical_mapping_key(self, context)
    def resolve_value(self, resolver: ValueExpressionResolverABC[ResolutionContextT, TargetResolutionT], context: ResolutionContextT) -> TargetResolutionT: return resolver._lexical_value_resolution(self, context)
    def names_attribute(self, name: str) -> bool: return bool(self.attribute_path and self.attribute_path[-1] == name)
    def is_prefix_of(self, other: LexicalValueReference) -> bool: return self.root_name == other.root_name and other.attribute_path[:len(self.attribute_path)] == self.attribute_path
    def select_expression(self, root: ast.Name, parent_by_node: Mapping[ast.AST, ast.AST]) -> ast.expr | None:
        if root.id != self.root_name: return None
        expression: ast.expr = root
        for attribute_name in self.attribute_path:
            if not (isinstance((parent := parent_by_node[expression]), ast.Attribute) and parent.value is expression and (parent.attr == attribute_name)): return None
            expression = parent
        return expression
    @classmethod
    def from_expression(cls, expression: ValueExpressionNode) -> Self | None:
        parts: list[str] = []
        current = expression
        while isinstance(current, ast.Attribute):
            parts.append(current.attr)
            current = current.value
        return None if not isinstance(current, ast.Name) else cls(current.id, tuple(reversed(parts)))
    @property
    def lexical_reference(self) -> Self: return self
    @property
    def terminal_name(self) -> str: return self.attribute_path[-1] if self.attribute_path else self.root_name
    @property
    def parts(self) -> tuple[str, ...]: return (self.root_name, *self.attribute_path)
    def as_expression(self) -> ast.expr:
        expression: ast.expr = ast.Name(id=self.root_name, ctx=ast.Load())
        for attribute_name in self.attribute_path: expression = ast.Attribute(value=expression, attr=attribute_name, ctx=ast.Load())
        return expression
    def matches_reference_parts(self, owner): return self.parts in owner._accepted_reference_parts
OpaqueValueExpression = declare_record('OpaqueValueExpression', _bases=(NonLexicalValueShape, CompactValueExpression), slots=True, namespace={'resolve_value': lambda self, resolver, context: resolver._unproved_value_resolution(context)})

@dataclass(frozen=True, slots=True)
class UnassignedValueExpression(OpaqueValueExpression):
    def require_mapping_key(self) -> Hashable: raise ValueError('Class member has no assigned key value')
    def resolve_mapping_key(self, resolver: MappingKeyResolverABC[ResolutionContextT], context: ResolutionContextT) -> Hashable: raise ValueError('Class member has no assigned key value')
    def record_write(self, writes: dict[str, WriteT], name: str, row: WriteT) -> None: return None
EmptyDictionaryExpression = declare_record('EmptyDictionaryExpression', _bases=(OpaqueValueExpression,), slots=True, namespace={'resolve_value': lambda self, resolver, context: resolver._empty_dictionary_resolution(context)})
LiteralKeyExpression = declare_record('LiteralKeyExpression', [('value', 'Hashable')], _bases=(OpaqueValueExpression,), slots=True, namespace={'require_mapping_key': lambda self: self.value, 'constant_string': property(lambda self: self.value if isinstance(self.value, str) else None), 'value_is_none_literal': property(lambda self: self.value is None)})
FunctionExpression = declare_record('FunctionExpression', _bases=(OpaqueValueExpression,), slots=True, namespace={'resolve_value': lambda self, resolver, context: resolver._function_expression_resolution(context)})
