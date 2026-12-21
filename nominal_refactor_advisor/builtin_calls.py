"""Syntax-only Python builtin call identities and decoded argument shapes."""

from __future__ import annotations
from nominal_refactor_advisor.class_families.declarative import declare_record

import ast
from abc import ABC
from collections.abc import Container, Iterable
from dataclasses import dataclass
from enum import StrEnum
from typing import Callable, ClassVar

from metaclass_registry import AutoRegisterMeta

from nominal_refactor_advisor.ast_projection import ExpressionReference
from nominal_refactor_advisor.descriptor_algebra import AliasProperty, ConstantProperty


class BuiltinCallName(StrEnum):
    """Built-in call names that detector and AST helpers treat semantically."""

    ABS = "abs"
    ALL = "all"
    ANY = "any"
    BOOL = "bool"
    BYTEARRAY = "bytearray"
    BYTES = "bytes"
    CALLABLE = "callable"
    DICT = "dict"
    ENUMERATE = "enumerate"
    FLOAT = "float"
    DELATTR = "delattr"
    FROZENSET = "frozenset"
    GETATTR = "getattr"
    GLOBALS = "globals"
    HASATTR = "hasattr"
    INT = "int"
    ISINSTANCE = "isinstance"
    ISSUBCLASS = "issubclass"
    ITER = "iter"
    LEN = "len"
    LIST = "list"
    LOCALS = "locals"
    MAP = "map"
    MAX = "max"
    MEMORYVIEW = "memoryview"
    MIN = "min"
    NEXT = "next"
    OBJECT = "object"
    OPEN = "open"
    PRINT = "print"
    RANGE = "range"
    SET = "set"
    SETATTR = "setattr"
    SORTED = "sorted"
    STR = "str"
    SUM = "sum"
    TUPLE = "tuple"
    TYPE = "type"
    VARS = "vars"
    ZIP = "zip"

    @classmethod
    def set_constructor_names(cls) -> frozenset[BuiltinCallName]:
        """The builtins that build a set from one argument."""

        return frozenset((cls.SET, cls.FROZENSET))

    @classmethod
    def key_view_wrapper_names(cls) -> frozenset[BuiltinCallName]:
        """The builtins that collect one argument's items into a set, list or tuple."""

        return cls.set_constructor_names() | frozenset((cls.SORTED, cls.LIST, cls.TUPLE))

    @classmethod
    def type_test_names(cls) -> frozenset[BuiltinCallName]:
        return frozenset((cls.ISINSTANCE, cls.ISSUBCLASS))

    @classmethod
    def is_isinstance_callee(cls, func: ast.AST | None) -> bool:
        """Whether a call target is the bare `isinstance` name."""

        return cls.ISINSTANCE.is_callee(func)

    @classmethod
    def is_isinstance_name(cls, name: str | None) -> bool:
        return name == cls.ISINSTANCE

    @classmethod
    def mentions_isinstance(cls, text: str) -> bool:
        return cls.ISINSTANCE in text

    @classmethod
    def isinstance_arguments(cls, node: ast.AST) -> tuple[ast.expr, ast.expr] | None:
        """Return (subject, type argument) of a two-argument `isinstance` call."""

        match node:
            case ast.Call(func=callee, args=[subject, type_argument], keywords=[]):
                if cls.is_isinstance_name(ExpressionReference.decoded(
                    callee
                ).terminal_name):
                    return subject, type_argument
        return None

    def is_callee(self, func: ast.AST | None) -> bool:
        """Whether a call target is exactly this builtin's bare name."""

        return isinstance(func, ast.Name) and func.id == self

    def is_unshadowed(
        self,
        resolves_unshadowed_builtin: Callable[[str], bool],
        local_scopes: Iterable[Container[str]] = (),
    ) -> bool:
        """Whether this name still means the builtin under these bindings."""

        return not any(self in scope for scope in local_scopes) and (
            resolves_unshadowed_builtin(self)
        )

    def resolves_unshadowed(
        self,
        func: ast.AST | None,
        resolves_unshadowed_builtin: Callable[[str], bool],
        local_scopes: Iterable[Container[str]] = (),
    ) -> bool:
        """Whether a call target is this builtin, bare and not shadowed."""

        return self.is_callee(func) and self.is_unshadowed(
            resolves_unshadowed_builtin, local_scopes
        )

    @classmethod
    def type_test_arguments(cls, node: ast.AST) -> tuple[ast.expr, ast.expr] | None:
        """Return (subject, type argument) of an `isinstance` or `issubclass` call."""

        return cls._two_argument_call(node, cls.type_test_names())

    @classmethod
    def _two_argument_call(
        cls, node: ast.AST, callee_names: frozenset[BuiltinCallName]
    ) -> tuple[ast.expr, ast.expr] | None:
        match node:
            case ast.Call(func=callee, args=[subject, type_argument], keywords=[]):
                if ExpressionReference.decoded(callee).terminal_name in callee_names:
                    return subject, type_argument
        return None

    @classmethod
    def sequence_wrapper_names(cls) -> frozenset[BuiltinCallName]:
        return frozenset((cls.TUPLE, cls.LIST, cls.SET))

    @classmethod
    def collection_factory_names(cls) -> frozenset[BuiltinCallName]:
        return frozenset((cls.TUPLE, cls.LIST, cls.SET, cls.FROZENSET))

    @classmethod
    def mutable_collection_factory_names(cls) -> frozenset[BuiltinCallName]:
        return cls.schema_accessor_copy_call_names() - frozenset((cls.TUPLE,))

    @classmethod
    def return_collection_kind_names(cls) -> frozenset[BuiltinCallName]:
        return frozenset((cls.TUPLE, cls.LIST, cls.DICT))

    @classmethod
    def non_helper_call_names(cls) -> frozenset[BuiltinCallName]:
        return frozenset(
            (
                cls.ALL,
                cls.ANY,
                cls.BOOL,
                cls.DICT,
                cls.FROZENSET,
                cls.INT,
                cls.LEN,
                cls.LIST,
                cls.MAX,
                cls.MIN,
                cls.SET,
                cls.SORTED,
                cls.STR,
                cls.SUM,
                cls.TUPLE,
            )
        )

    @classmethod
    def integer_result_call_names(cls) -> frozenset[BuiltinCallName]:
        return frozenset((cls.LEN, cls.MAX, cls.MIN, cls.SUM))

    @classmethod
    def structural_alias_leaf_names(cls) -> frozenset[BuiltinCallName]:
        return frozenset(
            (
                cls.BOOL,
                cls.BYTES,
                cls.DICT,
                cls.FLOAT,
                cls.FROZENSET,
                cls.INT,
                cls.LIST,
                cls.SET,
                cls.STR,
                cls.TUPLE,
            )
        )

    @classmethod
    def schema_accessor_copy_call_names(cls) -> frozenset[BuiltinCallName]:
        return frozenset((cls.DICT, cls.LIST, cls.SET, cls.TUPLE))

    @classmethod
    def formula_builtin_callee_names(cls) -> frozenset[BuiltinCallName]:
        return frozenset((cls.ABS, cls.ALL, cls.ANY, cls.MAX, cls.MIN, cls.SUM))

    @classmethod
    def normalized_template_stable_builtin_names(cls) -> frozenset[BuiltinCallName]:
        return frozenset(
            (
                cls.DICT,
                cls.ENUMERATE,
                cls.FLOAT,
                cls.INT,
                cls.LEN,
                cls.LIST,
                cls.MAX,
                cls.MIN,
                cls.OPEN,
                cls.PRINT,
                cls.RANGE,
                cls.SET,
                cls.SORTED,
                cls.STR,
                cls.SUM,
                cls.TUPLE,
            )
        )


@dataclass(frozen=True)
class BuiltinCall(ABC, metaclass=AutoRegisterMeta):
    """A call decoded once by the builtin it names and its positional arity.

    The decoded class answers what the call does, so consumers ask it instead
    of comparing the callee's name. The callee is a builtin when it is a bare
    name or ``builtins.<name>``; whether a bare name is shadowed stays the
    consumer's binding question (``BuiltinCallName.resolves_unshadowed``).
    """

    __registry_key__ = "signature"
    __skip_if_no_key__ = True

    __registry__: ClassVar[dict[tuple[str, int], type[BuiltinCall]]]
    signature: ClassVar[tuple[BuiltinCallName, int]]
    is_globals: ClassVar[bool] = False
    is_type_call: ClassVar[bool] = False
    node: ast.Call

    @classmethod
    def decoded(cls, node: ast.Call) -> BuiltinCall:
        """The call's builtin member, or ``NonBuiltinCall`` for any other call."""

        match node.func:
            case ast.Name(id=name) | ast.Attribute(
                value=ast.Name(id="builtins"), attr=name
            ):
                key = (name, len(node.args))
                if key in BuiltinCall.__registry__:
                    return BuiltinCall.__registry__[key](node)
        return NonBuiltinCall(node)

    @property
    def builtin(self) -> BuiltinCallName:
        return self.signature[0]

    def as_attribute_access(self) -> AttributeAccessCall | None:
        return None

    def attribute_access_arguments(self) -> tuple[ast.expr, ast.expr] | None:
        return None

    def attribute_lookup_arguments(self) -> tuple[ast.expr, ast.expr] | None:
        return None

    def getattr_arguments(self) -> tuple[ast.expr, ast.expr] | None:
        return None

    def getattr_without_default_arguments(self) -> tuple[ast.expr, ast.expr] | None:
        return None

    def namespace_subscript_shape(
        self, slice_node: ast.AST
    ) -> tuple[str, str, ast.AST] | None:
        del slice_node
        return None

    def type_setattr_injection_mutators(self) -> tuple[BuiltinCallName, ...]:
        """Mutators this call uses for dynamic type method injection."""
        return ()

    queried_type_subject = ConstantProperty[ast.expr | None](None)

    @classmethod
    def type_query_subject(cls, node: ast.AST | None) -> ast.expr | None:
        """The object a `type(x)` or `builtins.type(x)` call reads; none for any other node."""

        match node:
            case ast.Call():
                return cls.decoded(node).queried_type_subject
        return None

    @property
    def created_class_bases(self) -> tuple[ast.expr, ...]:
        """The bases a class this call creates names: none unless it creates one."""

        return ()

    def setattr_receiver_for_constant_name(
        self, expected_name: str
    ) -> ast.expr | None:
        del expected_name
        return None


@dataclass(frozen=True)
class NonBuiltinCall(BuiltinCall):
    """A call whose callee and arity name none of the decoded builtins."""


@dataclass(frozen=True)
class AttributeAccessCall(BuiltinCall):
    """A call that reaches an object's attribute through a runtime name.

    `looks_up` is whether it only reads or probes the attribute; `assigns`
    whether it binds the attribute to a value."""

    looks_up: ClassVar[bool]
    assigns: ClassVar[bool] = False

    @property
    def object_argument(self) -> ast.expr:
        return self.node.args[0]

    @property
    def name_argument(self) -> ast.expr:
        return self.node.args[1]

    description = AliasProperty[str]('builtin')

    def as_attribute_access(self) -> AttributeAccessCall:
        return self

    def attribute_access_arguments(self) -> tuple[ast.expr, ast.expr]:
        return (self.object_argument, self.name_argument)


@dataclass(frozen=True)
class AttributeLookup(AttributeAccessCall):
    """Reads or probes the attribute without changing the object."""

    looks_up = True

    def attribute_lookup_arguments(self) -> tuple[ast.expr, ast.expr]:
        return (self.object_argument, self.name_argument)


@dataclass(frozen=True)
class Getattr(AttributeLookup):
    signature = (BuiltinCallName.GETATTR, 2)
    carries_default: ClassVar[bool] = False

    def getattr_arguments(self) -> tuple[ast.expr, ast.expr]:
        return (self.object_argument, self.name_argument)

    def getattr_without_default_arguments(self) -> tuple[ast.expr, ast.expr] | None:
        return (self.object_argument, self.name_argument)


@dataclass(frozen=True)
class GetattrWithDefault(Getattr):
    signature = (BuiltinCallName.GETATTR, 3)
    carries_default = True

    def getattr_without_default_arguments(self) -> None:
        return None

    @property
    def description(self) -> str:
        return f"{self.builtin} with default"


@dataclass(frozen=True)
class Hasattr(AttributeLookup):
    signature = (BuiltinCallName.HASATTR, 2)


AttributeMutation = declare_record('AttributeMutation', _bases=(AttributeAccessCall,), namespace={'looks_up': False})


@dataclass(frozen=True)
class Setattr(AttributeMutation):
    signature = (BuiltinCallName.SETATTR, 3)
    assigns = True

    def setattr_receiver_for_constant_name(
        self, expected_name: str
    ) -> ast.expr | None:
        match self.name_argument:
            case ast.Constant(value=written_name) if written_name == expected_name:
                return self.object_argument
        return None

    def type_setattr_injection_mutators(self) -> tuple[BuiltinCallName, ...]:
        match self.object_argument:
            case ast.Name(id=target) if target.endswith('type'):
                return (self.builtin,)
        return ()


@dataclass(frozen=True)
class Delattr(AttributeMutation):
    signature = (BuiltinCallName.DELATTR, 2)


@dataclass(frozen=True)
class NamespaceCall(BuiltinCall):
    """Returns the calling scope's namespace as a dictionary."""

    def namespace_subscript_shape(
        self, slice_node: ast.AST
    ) -> tuple[str, str, ast.AST]:
        return (f"{self.builtin}[]", f"{self.builtin}()", slice_node)


Globals = declare_record('Globals', _bases=(NamespaceCall,), namespace={'signature': (BuiltinCallName.GLOBALS, 0), 'is_globals': True})


@dataclass(frozen=True)
class Locals(NamespaceCall):
    signature = (BuiltinCallName.LOCALS, 0)


TypeCall = declare_record('TypeCall', _bases=(BuiltinCall,), namespace={'is_type_call': True})


@dataclass(frozen=True)
class TypeQuery(TypeCall):
    signature = (BuiltinCallName.TYPE, 1)

    @property
    def queried(self) -> ast.expr:
        return self.node.args[0]

    queried_type_subject = AliasProperty[ast.expr]('queried')


@dataclass(frozen=True)
class ClassCreation(TypeCall):
    signature = (BuiltinCallName.TYPE, 3)

    @property
    def created_class_bases(self) -> tuple[ast.expr, ...]:
        match self.node.args[1]:
            case ast.Tuple(elts=bases):
                return tuple(bases)
        return ()
