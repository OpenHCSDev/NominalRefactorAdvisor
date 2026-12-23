from __future__ import annotations
import ast
from collections.abc import Container, Iterable
from dataclasses import dataclass
from enum import StrEnum
from typing import Callable
from nominal_refactor_advisor.ast_projection import ExpressionReference

class BuiltinCallName(StrEnum):
    ABS = 'abs'
    ALL = 'all'
    ANY = 'any'
    BOOL = 'bool'
    BYTEARRAY = 'bytearray'
    BYTES = 'bytes'
    CALLABLE = 'callable'
    DICT = 'dict'
    ENUMERATE = 'enumerate'
    FLOAT = 'float'
    DELATTR = 'delattr'
    FROZENSET = 'frozenset'
    GETATTR = 'getattr'
    GLOBALS = 'globals'
    HASATTR = 'hasattr'
    INT = 'int'
    ISINSTANCE = 'isinstance'
    ISSUBCLASS = 'issubclass'
    ITER = 'iter'
    LEN = 'len'
    LIST = 'list'
    LOCALS = 'locals'
    MAP = 'map'
    MAX = 'max'
    MEMORYVIEW = 'memoryview'
    MIN = 'min'
    NEXT = 'next'
    OBJECT = 'object'
    OPEN = 'open'
    PRINT = 'print'
    RANGE = 'range'
    SET = 'set'
    SETATTR = 'setattr'
    SORTED = 'sorted'
    STR = 'str'
    SUM = 'sum'
    TUPLE = 'tuple'
    TYPE = 'type'
    VARS = 'vars'
    ZIP = 'zip'

    @classmethod
    def set_constructor_names(cls) -> frozenset[BuiltinCallName]: return frozenset((cls.SET, cls.FROZENSET))
    @classmethod
    def key_view_wrapper_names(cls) -> frozenset[BuiltinCallName]: return cls.set_constructor_names() | frozenset((cls.SORTED, cls.LIST, cls.TUPLE))
    @classmethod
    def type_test_names(cls) -> frozenset[BuiltinCallName]: return frozenset((cls.ISINSTANCE, cls.ISSUBCLASS))
    @classmethod
    def is_isinstance_callee(cls, func: ast.AST | None) -> bool: return cls.ISINSTANCE.is_callee(func)
    @classmethod
    def is_isinstance_name(cls, name: str | None) -> bool: return name == cls.ISINSTANCE
    @classmethod
    def mentions_isinstance(cls, text: str) -> bool: return cls.ISINSTANCE in text
    @classmethod
    def isinstance_arguments(cls, node: ast.AST) -> tuple[ast.expr, ast.expr] | None:
        match node:
            case ast.Call(func=callee, args=[subject, type_argument], keywords=[]):
                if cls.is_isinstance_name(ExpressionReference.decoded(callee).terminal_name): return (subject, type_argument)
        return None
    def is_callee(self, func: ast.AST | None) -> bool: return isinstance(func, ast.Name) and func.id == self
    def is_unshadowed(self, resolves_unshadowed_builtin: Callable[[str], bool], local_scopes: Iterable[Container[str]] = ()) -> bool: return not any((self in scope for scope in local_scopes)) and resolves_unshadowed_builtin(self)
    def resolves_unshadowed(self, func: ast.AST | None, resolves_unshadowed_builtin: Callable[[str], bool], local_scopes: Iterable[Container[str]] = ()) -> bool: return self.is_callee(func) and self.is_unshadowed(resolves_unshadowed_builtin, local_scopes)
    @classmethod
    def type_test_arguments(cls, node: ast.AST) -> tuple[ast.expr, ast.expr] | None:
        callee_names = cls.type_test_names()
        match node:
            case ast.Call(func=callee, args=[subject, type_argument], keywords=[]):
                if ExpressionReference.decoded(callee).terminal_name in callee_names: return (subject, type_argument)
        return None
    @classmethod
    def sequence_wrapper_names(cls) -> frozenset[BuiltinCallName]: return frozenset((cls.TUPLE, cls.LIST, cls.SET))
    @classmethod
    def collection_factory_names(cls) -> frozenset[BuiltinCallName]: return frozenset((cls.TUPLE, cls.LIST, cls.SET, cls.FROZENSET))
    @classmethod
    def schema_accessor_copy_call_names(cls) -> frozenset[BuiltinCallName]: return frozenset((cls.DICT, cls.LIST, cls.SET, cls.TUPLE))

_ATTR_ACCESS_SIGNATURES: frozenset[tuple[BuiltinCallName, int]] = frozenset((
    (BuiltinCallName.GETATTR, 2),
    (BuiltinCallName.GETATTR, 3),
    (BuiltinCallName.HASATTR, 2),
    (BuiltinCallName.SETATTR, 3),
    (BuiltinCallName.DELATTR, 2),
))
_ATTR_LOOKUP_SIGNATURES: frozenset[tuple[BuiltinCallName, int]] = frozenset((
    (BuiltinCallName.GETATTR, 2),
    (BuiltinCallName.GETATTR, 3),
    (BuiltinCallName.HASATTR, 2),
))
_NAMESPACE_SIGNATURES: frozenset[tuple[BuiltinCallName, int]] = frozenset((
    (BuiltinCallName.GLOBALS, 0),
    (BuiltinCallName.LOCALS, 0),
))
_KNOWN_BUILTIN_SIGNATURES: dict[tuple[str, int], tuple[BuiltinCallName, int]] = {
    (sig[0].value, sig[1]): sig
    for sig in (
        *_ATTR_ACCESS_SIGNATURES,
        *_NAMESPACE_SIGNATURES,
        (BuiltinCallName.TYPE, 1),
        (BuiltinCallName.TYPE, 3),
    )
}

@dataclass(frozen=True, slots=True)
class BuiltinCall:
    node: ast.Call
    signature: tuple[BuiltinCallName, int] | None = None

    @classmethod
    def decoded(cls, node: ast.Call) -> BuiltinCall:
        match node.func:
            case ast.Name(id=name) | ast.Attribute(value=ast.Name(id='builtins'), attr=name):
                if (sig := _KNOWN_BUILTIN_SIGNATURES.get((name, len(node.args)))) is not None:
                    return cls(node, sig)
        return cls(node, None)

    @property
    def builtin(self) -> BuiltinCallName:
        assert self.signature is not None
        return self.signature[0]

    @property
    def is_globals(self) -> bool: return self.signature == (BuiltinCallName.GLOBALS, 0)
    @property
    def is_type_call(self) -> bool: return self.signature is not None and self.signature[0] is BuiltinCallName.TYPE
    @property
    def is_type_query(self) -> bool: return self.signature == (BuiltinCallName.TYPE, 1)
    @property
    def looks_up(self) -> bool: return self.signature in _ATTR_LOOKUP_SIGNATURES
    @property
    def assigns(self) -> bool: return self.signature == (BuiltinCallName.SETATTR, 3)
    @property
    def carries_default(self) -> bool: return self.signature == (BuiltinCallName.GETATTR, 3)
    @property
    def object_argument(self) -> ast.expr: return self.node.args[0]
    @property
    def name_argument(self) -> ast.expr: return self.node.args[1]
    @property
    def description(self) -> str: return f'{self.builtin} with default' if self.carries_default else str(self.builtin)

    def as_attribute_access(self) -> BuiltinCall | None: return self if self.signature in _ATTR_ACCESS_SIGNATURES else None
    def attribute_access_arguments(self) -> tuple[ast.expr, ast.expr] | None: return (self.node.args[0], self.node.args[1]) if self.signature in _ATTR_ACCESS_SIGNATURES else None
    def attribute_lookup_arguments(self) -> tuple[ast.expr, ast.expr] | None: return (self.node.args[0], self.node.args[1]) if self.signature in _ATTR_LOOKUP_SIGNATURES else None
    def getattr_arguments(self) -> tuple[ast.expr, ast.expr] | None: return (self.node.args[0], self.node.args[1]) if self.signature in ((BuiltinCallName.GETATTR, 2), (BuiltinCallName.GETATTR, 3)) else None
    def getattr_without_default_arguments(self) -> tuple[ast.expr, ast.expr] | None: return (self.node.args[0], self.node.args[1]) if self.signature == (BuiltinCallName.GETATTR, 2) else None
    def namespace_subscript_shape(self, slice_node: ast.AST) -> tuple[str, str, ast.AST] | None:
        return (f'{self.builtin}[]', f'{self.builtin}()', slice_node) if self.signature in _NAMESPACE_SIGNATURES else None
    def type_setattr_injection_mutators(self) -> tuple[BuiltinCallName, ...]:
        if self.signature == (BuiltinCallName.SETATTR, 3):
            match self.node.args[0]:
                case ast.Name(id=target) if target.endswith('type'): return (self.builtin,)
        return ()
    @property
    def queried(self) -> ast.expr: return self.node.args[0]
    @property
    def queried_type_subject(self) -> ast.expr | None: return self.node.args[0] if self.signature == (BuiltinCallName.TYPE, 1) else None
    @classmethod
    def type_query_subject(cls, node: ast.AST | None) -> ast.expr | None:
        return cls.decoded(node).queried_type_subject if isinstance(node, ast.Call) else None
    @property
    def created_class_bases(self) -> tuple[ast.expr, ...]:
        if self.signature == (BuiltinCallName.TYPE, 3):
            match self.node.args[1]:
                case ast.Tuple(elts=bases): return tuple(bases)
        return ()
    def setattr_receiver_for_constant_name(self, expected_name: str) -> ast.expr | None:
        if self.signature == (BuiltinCallName.SETATTR, 3):
            match self.node.args[1]:
                case ast.Constant(value=written_name) if written_name == expected_name: return self.node.args[0]
        return None
