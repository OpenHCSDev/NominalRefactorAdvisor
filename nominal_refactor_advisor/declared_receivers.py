"""What a receiver expression is declared to be, from annotations alone.

A receiver is the object an attribute is read from. Its declared type comes
from the declarations the scan holds and nothing else: a parameter's
annotation, the method's own class, a member's annotation, a property's or a
function's declared return, the element type of a declared collection, and a
local bound from any of these. The type checker is never run and a name is
never matched to a class by spelling.

Typing happens in two halves. Per module, `ReceiverPathBuilder` turns the
receiver expression into a `ReceiverPath`: a root (an annotation, the method's
class, a module-level reference, a call of one) and the steps taken from it
(attribute, method call, iteration, subscript). The path is AST-free, so a
module projection stores it. Across the scan, `DeclaredReceiverTyping`
evaluates the path over the class index: members are looked up through the
declared MRO (`CompactClassFamilyIndex.declared_member`), returns through the
declared return annotations the class projections carry. The result is a
`DeclaredType`; anything not declared is an `UndeclaredType` naming why.

A class the scan does not hold is read from the installed typeshed stub that
declares it (`StubDeclarations`): `ast.AnnAssign.value` is the stub's
`expr | None`. The stub modules a scan reaches are indexed apart from the
scan's, declaration-only; a name the scan binds is always the scan's.
"""

from __future__ import annotations

import ast
import builtins
import importlib
import importlib.util
import sys
import types
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from functools import cached_property, lru_cache
from typing import ClassVar, Self, cast

from nominal_refactor_advisor.ast_field_decoders import (
    declared_annotations,
    variadic_parameters,
)
from nominal_refactor_advisor.ast_projection import (
    ExpressionReference,
    ShallowAstNodeProbe,
)
from nominal_refactor_advisor.ast_tools import (
    AstParentIndex,
    CollectedFamily,
    CollectedFamilyCacheContext,
    ParsedModule,
    ParsedModuleSet,
    ScanCache,
    collect_family_items,
    suspend_cyclic_gc,
)
from nominal_refactor_advisor.class_index import (
    ClassMemberAnswersABC,
    CompactAnnotatedFunctionReturn,
    CompactAnnotatedMethod,
    CompactAnnotatedProperty,
    CompactClassFamilyIndex,
    CompactClassReferenceResolver,
    CompactIndexedClass,
    CompactModuleClassHeader,
    CompactModuleClassProjection,
    CompactModuleClassProjectionFamily,
    CompactRepositoryPublicExposureIndex,
    CompactUnannotatedCallable,
    _module_type_aliases,
    _module_type_variable_names,
    build_compact_class_family_index,
    import_aliases_map,
    is_nominal_non_protocol_class,
    native_identity,
)
from nominal_refactor_advisor.class_syntax_facets import CompactClassMemberDeclaration
from nominal_refactor_advisor.declared_family import ForeignAdapter
from nominal_refactor_advisor.lexical_bindings import ImportBoundNameProjection
from nominal_refactor_advisor.resident_store import sheddable_lru_cache
from nominal_refactor_advisor.typeshed_stubs import (
    AnswerT,
    StubAnswers,
    StubRoot,
    installed_stub_root,
)

FunctionNode = ast.FunctionDef | ast.AsyncFunctionDef


# --- declared types ----------------------------------------------------------


class ContainerClass(ABC):
    """The class a declared collection is an instance of, as its declaration
    names it: never an abstract base it only reaches by `register()`."""

    def class_symbols(self) -> tuple[str, ...]:
        return ()

    def joined(self, other: ContainerClass) -> ContainerClass:
        return self if self == other else UNNAMED_CONTAINER


@dataclass(frozen=True)
class NamedContainer(ContainerClass):
    """The container's own class, by the qualified name of the class object."""

    qualified_name: str

    def class_symbols(self) -> tuple[str, ...]:
        return (self.qualified_name,)


@dataclass(frozen=True)
class UnnamedContainer(ContainerClass):
    """No declaration names the container's class (a view, `sorted(...)`, a join
    of two container classes)."""


UNNAMED_CONTAINER = UnnamedContainer()


def container_of(value: object) -> ContainerClass:
    """The class an object constructs: a class constructs itself, a typing alias
    its origin class; a function declares no class here."""

    match value:
        case type() as constructed:
            return NamedContainer(native_identity(constructed))
    match getattr(value, "__origin__", None):
        case type() as origin:
            return NamedContainer(native_identity(origin))
    return UNNAMED_CONTAINER


def container_named(qualified: str) -> ContainerClass:
    """The container class an annotation head's qualified name binds, read off
    the module that defines it; a module not installed names no class."""

    module, _, name = qualified.rpartition(".")
    if importlib.util.find_spec(module) is None:
        return UNNAMED_CONTAINER
    return container_of(vars(importlib.import_module(module)).get(name))


class DeclaredType(ABC):
    """What a receiver is declared to be; each operation answers the type it yields."""

    def declared_items(self) -> tuple[DeclaredType, ...]:
        """Singleton tuple for a declared type, empty for an undeclared one."""
        return (self,)

    def attribute(self, typing: DeclaredReceiverTyping, name: str) -> DeclaredType:
        return UndeclaredType(f"{self.spelled()} has no declared attribute `{name}`")

    def called(self, typing: DeclaredReceiverTyping, name: str) -> DeclaredType:
        return UndeclaredType(f"{self.spelled()} has no declared method `{name}`")

    def awaited_called(self, typing: DeclaredReceiverTyping, name: str) -> DeclaredType:
        return UndeclaredType(f"{self.spelled()} has no declared async method `{name}`")

    def reaches_method_owner(
        self,
        reaching_symbols: frozenset[str],
        reaching_ancestors: frozenset[str],
        is_nominal_class: Callable[[str], bool],
    ) -> bool | None:
        """Whether this declared type can reach `reaching_symbols`, or `None` if unproved."""
        del reaching_symbols, reaching_ancestors, is_nominal_class
        return None

    def element(self, typing: DeclaredReceiverTyping) -> DeclaredType:
        return UndeclaredType(f"{self.spelled()} is not a declared collection")

    def indexed(self, position: int) -> DeclaredType:
        return UndeclaredType(f"{self.spelled()} is not a declared sequence")

    def subscripted(self, typing: DeclaredReceiverTyping) -> DeclaredType:
        return UndeclaredType(f"{self.spelled()} is not a declared collection")

    def sliced(self, typing: DeclaredReceiverTyping) -> DeclaredType:
        return UndeclaredType(f"{self.spelled()} is not a declared sequence")

    def class_symbols(self) -> tuple[str, ...]:
        """The scanned classes a value of this type is an instance of: none unless a class."""
        return ()

    def carried_types(self) -> tuple[DeclaredType, ...]:
        """Value types contained in a declared collection, without merging them."""
        return ()

    def carried_class_symbols(self) -> tuple[str, ...]:
        """Classes exposed by this value, including nested collection contents."""
        return (
            *self.class_symbols(),
            *(symbol for item in self.carried_types() for symbol in item.carried_class_symbols()),
        )

    def class_object(self) -> DeclaredType:
        """`type[T]` for this T: the class object, when T is one scanned class."""
        return UndeclaredType(f"`type[...]` of {self.spelled()} is no scanned class object")

    def instance_symbols(self) -> tuple[str, ...]:
        """The classes every value of this type is an instance of, none unless it is
        known to be an instance (a class object is not one of its own instances)."""
        return ()

    def outside_family_symbols(self, family: frozenset[str]) -> tuple[str, ...] | None:
        """Non-`family` class symbols of this declared type, `()` when all lie in `family`
        or represent `None`, and `None` when no declared class symbols are known."""
        symbols = self.class_symbols()
        if not symbols:
            return None
        return tuple(sym for sym in symbols if sym not in family)

    def why_no_class(self) -> str:
        """Why a value of this type is no instance of a scanned class."""
        return f"the receiver is declared as {self.spelled()}, no scanned class instance"

    @abstractmethod
    def spelled(self) -> str:
        raise NotImplementedError

    # A union or rebinding joins two declared types. Double dispatch: each
    # type answers how it joins every other kind, by default as a refusal.

    @abstractmethod
    def join(self, other: DeclaredType, typing: DeclaredReceiverTyping) -> DeclaredType:
        raise NotImplementedError

    def join_instance(
        self, other: DeclaredInstance, typing: DeclaredReceiverTyping
    ) -> DeclaredType:
        return self.heterogeneous(other)

    def join_collection(
        self, other: DeclaredCollection, typing: DeclaredReceiverTyping
    ) -> DeclaredType:
        return self.heterogeneous(other)

    def join_tuple(
        self, other: DeclaredTuple, typing: DeclaredReceiverTyping
    ) -> DeclaredType:
        return self.heterogeneous(other)

    def join_mapping(
        self, other: DeclaredMapping, typing: DeclaredReceiverTyping
    ) -> DeclaredType:
        return self.heterogeneous(other)

    def join_class_object(
        self, other: DeclaredClassObject, typing: DeclaredReceiverTyping
    ) -> DeclaredType:
        return self.heterogeneous(other)

    def join_none(self, other: DeclaredNone) -> DeclaredType:
        return self

    def join_undeclared(self, other: UndeclaredType) -> DeclaredType:
        return other

    def join_foreign(self, other: DeclaredForeignInstance) -> DeclaredType:
        return self.heterogeneous(other)

    def heterogeneous(self, other: DeclaredType) -> DeclaredType:
        return UndeclaredType(
            f"a union of {self.spelled()} and {other.spelled()} is no one family"
        )


class DeclaredScannedClasses(DeclaredType):
    """Scanned classes of one family, as instances or as class objects: two of
    the same kind join when the scan gives their classes one common family."""

    symbols: tuple[str, ...]

    def class_symbols(self) -> tuple[str, ...]:
        return self.symbols

    def reaches_method_owner(
        self,
        reaching_symbols: frozenset[str],
        reaching_ancestors: frozenset[str],
        is_nominal_class: Callable[[str], bool],
    ) -> bool | None:
        if any(sym in reaching_symbols for sym in self.symbols):
            return True
        if self.symbols and all(
            sym not in reaching_ancestors and is_nominal_class(sym)
            for sym in self.symbols
        ):
            return False
        return None

    @abstractmethod
    def with_symbols(self, symbols: tuple[str, ...]) -> DeclaredType:
        raise NotImplementedError

    def family_joined(
        self, other: DeclaredScannedClasses, typing: DeclaredReceiverTyping
    ) -> DeclaredType:
        symbols = tuple(sorted({*self.symbols, *other.symbols}))
        if typing.one_family(symbols):
            return self.with_symbols(symbols)
        return self.heterogeneous(other)


@dataclass(frozen=True)
class DeclaredInstance(DeclaredScannedClasses):
    """An instance of one of these scanned classes, all of one family."""

    symbols: tuple[str, ...]

    def attribute(self, typing: DeclaredReceiverTyping, name: str) -> DeclaredType:
        return typing.joined(
            typing.member_read(symbol, name, self) for symbol in self.symbols
        )

    def called(self, typing: DeclaredReceiverTyping, name: str) -> DeclaredType:
        return typing.joined(
            typing.method_call(symbol, name, self) for symbol in self.symbols
        )

    def awaited_called(self, typing: DeclaredReceiverTyping, name: str) -> DeclaredType:
        return typing.joined(
            typing.awaited_method_call(symbol, name, self) for symbol in self.symbols
        )

    def with_symbols(self, symbols: tuple[str, ...]) -> DeclaredType:
        return DeclaredInstance(symbols)

    def instance_symbols(self) -> tuple[str, ...]:
        return self.symbols

    def class_object(self) -> DeclaredType:
        return DeclaredClassObject(self.symbols)

    def spelled(self) -> str:
        return " | ".join(f"`{symbol}`" for symbol in self.symbols)

    def join(self, other: DeclaredType, typing: DeclaredReceiverTyping) -> DeclaredType:
        return other.join_instance(self, typing)

    def join_instance(self, other: DeclaredInstance, typing: DeclaredReceiverTyping) -> DeclaredType:
        return self.family_joined(other, typing)


@dataclass(frozen=True)
class DeclaredForeignInstance(DeclaredType):
    """An instance of a class neither the scan nor an installed stub declares,
    by its qualified name.

    Its members are declared nowhere NRA reads, so nothing past it is typed;
    but it is declared, so it is no class of the scan's.
    """

    qualified_names: tuple[str, ...]

    def class_symbols(self) -> tuple[str, ...]:
        return self.qualified_names

    def reaches_method_owner(
        self,
        reaching_symbols: frozenset[str],
        reaching_ancestors: frozenset[str],
        is_nominal_class: Callable[[str], bool],
    ) -> bool | None:
        del reaching_symbols
        if self.qualified_names and all(
            fqn not in reaching_ancestors and is_nominal_class(fqn)
            for fqn in self.qualified_names
        ):
            return False
        return None

    def spelled(self) -> str:
        return " | ".join(f"`{name}`" for name in self.qualified_names)

    def join(self, other: DeclaredType, typing: DeclaredReceiverTyping) -> DeclaredType:
        return other.join_foreign(self)

    def join_foreign(self, other: DeclaredForeignInstance) -> DeclaredType:
        """Classes outside the scan make no family claim: their union is just declared."""

        return DeclaredForeignInstance(
            tuple(sorted({*self.qualified_names, *other.qualified_names}))
        )


@dataclass(frozen=True)
class DeclaredClassObject(DeclaredScannedClasses):
    """Scanned classes themselves, not instances: calling their methods passes
    the class as `cls`. Their `class_symbols` are the classes they denote, so a
    class-level answer read off one is that class's."""

    symbols: tuple[str, ...]

    def attribute(self, typing: DeclaredReceiverTyping, name: str) -> DeclaredType:
        return typing.joined(
            typing.class_member_read(symbol, name, DeclaredInstance((symbol,)))
            for symbol in self.symbols
        )

    def called(self, typing: DeclaredReceiverTyping, name: str) -> DeclaredType:
        return typing.joined(
            typing.method_call(symbol, name, DeclaredInstance((symbol,)))
            for symbol in self.symbols
        )

    def awaited_called(self, typing: DeclaredReceiverTyping, name: str) -> DeclaredType:
        return typing.joined(
            typing.awaited_method_call(symbol, name, DeclaredInstance((symbol,)))
            for symbol in self.symbols
        )

    def element(self, typing: DeclaredReceiverTyping) -> DeclaredType:
        """Iterating an enum class yields its members."""
        return typing.joined(typing.enum_members(symbol) for symbol in self.symbols)

    def with_symbols(self, symbols: tuple[str, ...]) -> DeclaredType:
        return DeclaredClassObject(symbols)

    def spelled(self) -> str:
        return " | ".join(f"the class `{symbol}`" for symbol in self.symbols)

    def join(self, other: DeclaredType, typing: DeclaredReceiverTyping) -> DeclaredType:
        return other.join_class_object(self, typing)

    def join_class_object(
        self, other: DeclaredClassObject, typing: DeclaredReceiverTyping
    ) -> DeclaredType:
        return self.family_joined(other, typing)


class _DeclaredContainerType(DeclaredType):
    """A declared container type whose class symbols come from its container."""

    container: ContainerClass

    def class_symbols(self) -> tuple[str, ...]:
        return self.container.class_symbols()


class _SelfSlicingDeclaredType(DeclaredType):
    """A declared type that slicing preserves unchanged."""

    def sliced(self, typing: DeclaredReceiverTyping) -> DeclaredType:
        return self


@dataclass(frozen=True)
class DeclaredCollection(_DeclaredContainerType, _SelfSlicingDeclaredType):
    """An iterable whose every element is declared as one type."""

    item: DeclaredType
    container: ContainerClass

    def carried_types(self) -> tuple[DeclaredType, ...]:
        return (self.item,)

    def element(self, typing: DeclaredReceiverTyping) -> DeclaredType:
        return self.item

    def indexed(self, position: int) -> DeclaredType:
        return self.item

    def subscripted(self, typing: DeclaredReceiverTyping) -> DeclaredType:
        return self.item

    def spelled(self) -> str:
        return f"a collection of {self.item.spelled()}"

    def join(self, other: DeclaredType, typing: DeclaredReceiverTyping) -> DeclaredType:
        return other.join_collection(self, typing)

    def join_collection(self, other: DeclaredCollection, typing: DeclaredReceiverTyping) -> DeclaredType:
        return DeclaredCollection(
            self.item.join(other.item, typing), self.container.joined(other.container)
        )


@dataclass(frozen=True)
class DeclaredTuple(DeclaredType):
    """`tuple[A, B, ...]` with one declared type per position."""

    items: tuple[DeclaredType, ...]

    def carried_types(self) -> tuple[DeclaredType, ...]:
        return self.items

    def element(self, typing: DeclaredReceiverTyping) -> DeclaredType:
        return typing.joined(self.items)

    def indexed(self, position: int) -> DeclaredType:
        if -len(self.items) <= position < len(self.items):
            return self.items[position]
        return UndeclaredType(f"{self.spelled()} has no position {position}")

    def subscripted(self, typing: DeclaredReceiverTyping) -> DeclaredType:
        return typing.joined(self.items)

    def sliced(self, typing: DeclaredReceiverTyping) -> DeclaredType:
        return DeclaredCollection(typing.joined(self.items), TUPLE_CONTAINER)

    def class_symbols(self) -> tuple[str, ...]:
        return TUPLE_CONTAINER.class_symbols()

    def spelled(self) -> str:
        return f"tuple[{', '.join(item.spelled() for item in self.items)}]"

    def join(self, other: DeclaredType, typing: DeclaredReceiverTyping) -> DeclaredType:
        return other.join_tuple(self, typing)

    def join_tuple(self, other: DeclaredTuple, typing: DeclaredReceiverTyping) -> DeclaredType:
        if len(self.items) != len(other.items):
            return self.heterogeneous(other)
        return DeclaredTuple(
            tuple(
                mine.join(theirs, typing)
                for mine, theirs in zip(self.items, other.items, strict=True)
            )
        )


@dataclass(frozen=True)
class DeclaredMapping(_DeclaredContainerType):
    """A mapping with declared key and value types."""

    key: DeclaredType
    value: DeclaredType
    container: ContainerClass

    def carried_types(self) -> tuple[DeclaredType, ...]:
        return self.key, self.value

    def element(self, typing: DeclaredReceiverTyping) -> DeclaredType:
        return self.key

    def subscripted(self, typing: DeclaredReceiverTyping) -> DeclaredType:
        return self.value

    def called(self, typing: DeclaredReceiverTyping, name: str) -> DeclaredType:
        for view in MappingMethod.__subclasses__():
            if name in view.names:
                return view.of(self)
        return super().called(typing, name)

    def spelled(self) -> str:
        return f"a mapping of {self.key.spelled()} to {self.value.spelled()}"

    def join(self, other: DeclaredType, typing: DeclaredReceiverTyping) -> DeclaredType:
        return other.join_mapping(self, typing)

    def join_mapping(self, other: DeclaredMapping, typing: DeclaredReceiverTyping) -> DeclaredType:
        return DeclaredMapping(
            self.key.join(other.key, typing),
            self.value.join(other.value, typing),
            self.container.joined(other.container),
        )


class MappingMethod(ABC):
    """A `Mapping` method by its names, and the type it returns."""

    names: ClassVar[frozenset[str]]

    @staticmethod
    @abstractmethod
    def of(mapping: DeclaredMapping) -> DeclaredType:
        raise NotImplementedError


class MappingKeys(MappingMethod):
    names = frozenset(("keys",))

    @staticmethod
    def of(mapping: DeclaredMapping) -> DeclaredType:
        return DeclaredCollection(mapping.key, UNNAMED_CONTAINER)


class MappingValues(MappingMethod):
    names = frozenset(("values",))

    @staticmethod
    def of(mapping: DeclaredMapping) -> DeclaredType:
        return DeclaredCollection(mapping.value, UNNAMED_CONTAINER)


class MappingItems(MappingMethod):
    names = frozenset(("items",))

    @staticmethod
    def of(mapping: DeclaredMapping) -> DeclaredType:
        return DeclaredCollection(
            DeclaredTuple((mapping.key, mapping.value)), UNNAMED_CONTAINER
        )


class MappingValueLookup(MappingMethod):
    """`get`, `pop`, `setdefault`: a value, or the absent arm a receiver read excludes."""

    names = frozenset(("get", "pop", "setdefault"))

    @staticmethod
    def of(mapping: DeclaredMapping) -> DeclaredType:
        return mapping.value


@dataclass(frozen=True)
class DeclaredNone(DeclaredType):
    """`None`: the absent arm of an `X | None`, which reading a receiver excludes."""

    def outside_family_symbols(self, family: frozenset[str]) -> tuple[str, ...] | None:
        del family
        return ()

    def spelled(self) -> str:
        return "`None`"

    def join(self, other: DeclaredType, typing: DeclaredReceiverTyping) -> DeclaredType:
        return other.join_none(self)

    def join_instance(self, other: DeclaredInstance, typing: DeclaredReceiverTyping) -> DeclaredType:
        return other

    def join_collection(self, other: DeclaredCollection, typing: DeclaredReceiverTyping) -> DeclaredType:
        return other

    def join_tuple(self, other: DeclaredTuple, typing: DeclaredReceiverTyping) -> DeclaredType:
        return other

    def join_mapping(self, other: DeclaredMapping, typing: DeclaredReceiverTyping) -> DeclaredType:
        return other

    def join_class_object(
        self, other: DeclaredClassObject, typing: DeclaredReceiverTyping
    ) -> DeclaredType:
        return other

    def join_foreign(self, other: DeclaredForeignInstance) -> DeclaredType:
        return other


@dataclass(frozen=True)
class UndeclaredType(_SelfSlicingDeclaredType):
    """Nothing the scan declares fixes the type; the reason names which step failed."""

    reason: str

    def declared_items(self) -> tuple[DeclaredType, ...]:
        return ()

    def attribute(self, typing: DeclaredReceiverTyping, name: str) -> DeclaredType:
        return self

    def called(self, typing: DeclaredReceiverTyping, name: str) -> DeclaredType:
        return self

    def element(self, typing: DeclaredReceiverTyping) -> DeclaredType:
        return self

    def indexed(self, position: int) -> DeclaredType:
        return self

    def subscripted(self, typing: DeclaredReceiverTyping) -> DeclaredType:
        return self

    def spelled(self) -> str:
        return "an undeclared type"

    def why_no_class(self) -> str:
        return self.reason

    def join(self, other: DeclaredType, typing: DeclaredReceiverTyping) -> DeclaredType:
        return other.join_undeclared(self)

    def join_instance(self, other: DeclaredInstance, typing: DeclaredReceiverTyping) -> DeclaredType:
        return self

    def join_collection(self, other: DeclaredCollection, typing: DeclaredReceiverTyping) -> DeclaredType:
        return self

    def join_tuple(self, other: DeclaredTuple, typing: DeclaredReceiverTyping) -> DeclaredType:
        return self

    def join_mapping(self, other: DeclaredMapping, typing: DeclaredReceiverTyping) -> DeclaredType:
        return self

    def join_class_object(
        self, other: DeclaredClassObject, typing: DeclaredReceiverTyping
    ) -> DeclaredType:
        return self

    def join_undeclared(self, other: UndeclaredType) -> DeclaredType:
        return self

    def join_foreign(self, other: DeclaredForeignInstance) -> DeclaredType:
        return self


# --- annotation heads ----------------------------------------------------------


class AnnotationHead(ABC):
    """A typing or builtin subscript head, by the qualified names that spell it,
    and the type its subscript declares."""

    spellings: ClassVar[frozenset[str]]

    def __init__(self, qualified: str) -> None:
        self.qualified = qualified

    @cached_property
    def container(self) -> ContainerClass:
        """The class the head's spelling binds, when it declares a collection."""

        return container_named(self.qualified)

    @abstractmethod
    def declared(
        self,
        items: Sequence[ast.expr],
        typed: Sequence[DeclaredType],
        typing: DeclaredReceiverTyping,
        named: Callable[[], DeclaredType],
    ) -> DeclaredType:
        """`named` is the head read as a plain class annotation."""
        raise NotImplementedError

    @classmethod
    def spelled_as(cls, qualified: str) -> AnnotationHead:
        """The head a qualified name spells; a scanned generic class names itself."""

        for head in cls.__subclasses__():
            if qualified in head.spellings:
                return head(qualified)
        return ClassHead(qualified)


def _typing_names(*names: str) -> frozenset[str]:
    return frozenset(
        f"{module}.{name}" for module in ("typing", "typing_extensions") for name in names
    )


class OptionalHead(AnnotationHead):
    spellings = _typing_names("Optional")

    def declared(self, items: Sequence[ast.expr], typed: Sequence[DeclaredType], typing: DeclaredReceiverTyping, named: Callable[[], DeclaredType]) -> DeclaredType:
        return typed[0].join(DeclaredNone(), typing)


class UnionHead(AnnotationHead):
    spellings = _typing_names("Union")

    def declared(self, items: Sequence[ast.expr], typed: Sequence[DeclaredType], typing: DeclaredReceiverTyping, named: Callable[[], DeclaredType]) -> DeclaredType:
        return typing.joined(typed)


class QualifierHead(AnnotationHead):
    """`ClassVar[T]`, `Final[T]`, `Annotated[T, ...]`: a value of T."""

    spellings = _typing_names("ClassVar", "Final", "Annotated")

    def declared(self, items: Sequence[ast.expr], typed: Sequence[DeclaredType], typing: DeclaredReceiverTyping, named: Callable[[], DeclaredType]) -> DeclaredType:
        return typed[0]


class ClassObjectHead(AnnotationHead):
    spellings = frozenset(("builtins.type", "typing.Type"))

    def declared(self, items: Sequence[ast.expr], typed: Sequence[DeclaredType], typing: DeclaredReceiverTyping, named: Callable[[], DeclaredType]) -> DeclaredType:
        return typed[0].class_object()


class HomogeneousHead(AnnotationHead):
    """A collection whose every element is its first argument."""

    spellings = frozenset(
        (
            *(f"builtins.{name}" for name in ("list", "set", "frozenset")),
            *_typing_names(
                "List",
                "Set",
                "FrozenSet",
                "Sequence",
                "MutableSequence",
                "Iterable",
                "Iterator",
                "Collection",
                "AbstractSet",
                "MutableSet",
                "Reversible",
                "Deque",
                "Generator",
            ),
            *(
                f"collections.abc.{name}"
                for name in (
                    "Sequence",
                    "MutableSequence",
                    "Iterable",
                    "Iterator",
                    "Collection",
                    "Set",
                    "MutableSet",
                    "Reversible",
                    "Generator",
                )
            ),
            "collections.deque",
        )
    )

    def declared(self, items: Sequence[ast.expr], typed: Sequence[DeclaredType], typing: DeclaredReceiverTyping, named: Callable[[], DeclaredType]) -> DeclaredType:
        return DeclaredCollection(typed[0], self.container)


class TupleHead(AnnotationHead):
    """`tuple[A, ...]` is homogeneous; `tuple[A, B]` positional."""

    spellings = frozenset(("builtins.tuple", "typing.Tuple"))

    def declared(self, items: Sequence[ast.expr], typed: Sequence[DeclaredType], typing: DeclaredReceiverTyping, named: Callable[[], DeclaredType]) -> DeclaredType:
        match items:
            case [_, ast.Constant(value=builtins.Ellipsis)]:
                return DeclaredCollection(typed[0], self.container)
        return DeclaredTuple(tuple(typed))


class MappingHead(AnnotationHead):
    spellings = frozenset(
        (
            "builtins.dict",
            *_typing_names("Dict", "Mapping", "MutableMapping", "DefaultDict", "OrderedDict"),
            "collections.abc.Mapping",
            "collections.abc.MutableMapping",
            "collections.defaultdict",
            "collections.OrderedDict",
            "types.MappingProxyType",
        )
    )

    def declared(self, items: Sequence[ast.expr], typed: Sequence[DeclaredType], typing: DeclaredReceiverTyping, named: Callable[[], DeclaredType]) -> DeclaredType:
        if len(typed) != 2:
            return UndeclaredType("a mapping annotation takes a key and a value type")
        return DeclaredMapping(typed[0], typed[1], self.container)


class ClassHead(AnnotationHead):
    """A subscripted class (`Family[Key]`): an instance of the class itself."""

    spellings = frozenset()

    def declared(self, items: Sequence[ast.expr], typed: Sequence[DeclaredType], typing: DeclaredReceiverTyping, named: Callable[[], DeclaredType]) -> DeclaredType:
        return named()


SELF_SPELLINGS = _typing_names("Self")
ANY_SPELLINGS = _typing_names("Any")


# --- evaluation ---------------------------------------------------------------------


_EMPTY_EXPOSURE_INDEX = CompactRepositoryPublicExposureIndex(())


def _is_installed_external_class(
    qualified: str, scanned_roots: frozenset[str]
) -> bool:
    return (
        qualified.partition(".")[0] not in scanned_roots
        and is_nominal_non_protocol_class(
            qualified, _EMPTY_EXPOSURE_INDEX
        )
    )


@lru_cache(maxsize=16384)
def _parse_annotation_expr(source: str) -> ast.expr | None:
    try:
        return ast.parse(source, mode="eval").body
    except SyntaxError:
        return None


@ScanCache.cached_for_families(CompactModuleClassProjectionFamily)
def _from_projections_typing_cache() -> dict[
    tuple[int, tuple[int, ...], StubRoot],
    tuple[
        CompactClassFamilyIndex,
        tuple[CompactModuleClassProjection, ...],
        DeclaredReceiverTyping,
    ],
]:
    return {}


@dataclass(frozen=True)
class DeclaredReceiverTyping:
    """Evaluates receiver paths over the scan's class index and declared returns."""

    class_index: CompactClassFamilyIndex
    resolver: CompactClassReferenceResolver
    aliases_by_module: Mapping[str, Mapping[str, str]]
    definitions_by_module: Mapping[str, frozenset[str]]
    function_returns: Mapping[str, tuple[CompactAnnotatedFunctionReturn, ...]]
    type_variables_by_module: Mapping[str, tuple[str, ...]]
    declarations: StubDeclarations
    type_aliases_by_module: Mapping[str, Mapping[str, str]] = field(default_factory=dict)
    annotation_aliases_by_module: Mapping[str, Mapping[str, str]] = field(
        default_factory=dict
    )
    resolve_external_constructors: bool = True
    allowed_stub_roots: frozenset[str] | None = None
    _type_parameters_cache: dict[str, tuple[str, ...]] = field(
        default_factory=dict, init=False, repr=False, compare=False, hash=False
    )
    _generic_arguments_cache: dict[tuple[str, str], Mapping[str, DeclaredType]] = field(
        default_factory=dict, init=False, repr=False, compare=False, hash=False
    )
    _chased_cache: dict[str, ScannedClassLookup] = field(
        default_factory=dict, init=False, repr=False, compare=False, hash=False
    )
    _function_result_cache: dict[str, DeclaredType] = field(
        default_factory=dict, init=False, repr=False, compare=False, hash=False
    )
    _outside_annotation_cache: dict[tuple[str, str], DeclaredType] = field(
        default_factory=dict, init=False, repr=False, compare=False, hash=False
    )
    _member_read_cache: dict[tuple[str, str, DeclaredInstance], DeclaredType] = field(
        default_factory=dict, init=False, repr=False, compare=False, hash=False
    )
    _class_member_read_cache: dict[tuple[str, str, DeclaredInstance], DeclaredType] = field(
        default_factory=dict, init=False, repr=False, compare=False, hash=False
    )
    _method_call_cache: dict[tuple[str, str, DeclaredInstance], DeclaredType] = field(
        default_factory=dict, init=False, repr=False, compare=False, hash=False
    )
    _awaited_method_call_cache: dict[tuple[str, str, DeclaredInstance], DeclaredType] = field(
        default_factory=dict, init=False, repr=False, compare=False, hash=False
    )

    def scanned_instance_typing(
        self, *, allowed_stub_roots: frozenset[str]
    ) -> DeclaredReceiverTyping:
        """Share this typing's indexes while skipping external constructors and
        unrelated stubs when only scanned instance class symbols are needed."""

        return DeclaredReceiverTyping(
            class_index=self.class_index,
            resolver=self.resolver,
            aliases_by_module=self.aliases_by_module,
            definitions_by_module=self.definitions_by_module,
            function_returns=self.function_returns,
            type_variables_by_module=self.type_variables_by_module,
            declarations=self.declarations,
            type_aliases_by_module=self.type_aliases_by_module,
            annotation_aliases_by_module=self.annotation_aliases_by_module,
            resolve_external_constructors=False,
            allowed_stub_roots=allowed_stub_roots,
        )

    @classmethod
    def from_modules(
        cls,
        modules: ParsedModuleSet,
        class_index: CompactClassFamilyIndex | None = None,
    ) -> DeclaredReceiverTyping:
        """Scan-cached typing built from lightweight `CompactModuleClassHeader` + top-level AST
        declarations without collecting whole-repo `CompactModuleClassProjectionFamily`."""
        del class_index
        return _declared_receiver_typing_from_modules(modules)

    @classmethod
    def from_projections(
        cls,
        projections: Sequence[CompactModuleClassProjection],
        class_index: CompactClassFamilyIndex,
    ) -> DeclaredReceiverTyping:
        """The scan's typing; a class it does not hold is read from the installed stubs."""

        stub_root = installed_stub_root()
        if ScanCache.active() is not None:
            proj_tuple = (
                projections
                if isinstance(projections, tuple)
                else tuple(projections)
            )
            cache = _from_projections_typing_cache()
            cache_key = (
                id(class_index),
                tuple(id(projection) for projection in proj_tuple),
                stub_root,
            )
            cached = cache.get(cache_key)
            if cached is not None:
                return cached[2]
            built = cls.declared_over(
                proj_tuple,
                class_index,
                StubDeclarations(
                    stub_root,
                    frozenset(
                        projection.module_name.partition(".")[0]
                        for projection in proj_tuple
                    ),
                ),
            )
            cache[cache_key] = (class_index, proj_tuple, built)
            return built
        return cls.declared_over(
            projections,
            class_index,
            StubDeclarations(
                stub_root,
                frozenset(
                    projection.module_name.partition(".")[0] for projection in projections
                ),
            ),
        )

    @classmethod
    def declared_over(
        cls,
        projections: Sequence[CompactModuleClassProjection],
        class_index: CompactClassFamilyIndex,
        declarations: StubDeclarations,
    ) -> DeclaredReceiverTyping:
        returns: dict[str, list[CompactAnnotatedFunctionReturn]] = {}
        for projection in projections:
            for declared in projection.annotated_function_returns:
                returns.setdefault(
                    f"{projection.module_name}.{declared.name}", []
                ).append(declared)
        return cls(
            class_index=class_index,
            resolver=CompactClassReferenceResolver.from_index(projections, class_index),
            aliases_by_module={
                projection.module_name: dict(projection.import_aliases)
                for projection in projections
            },
            definitions_by_module={
                projection.module_name: frozenset(
                    name for name, _line in projection.top_level_definitions
                )
                for projection in projections
            },
            function_returns={name: tuple(found) for name, found in returns.items()},
            type_variables_by_module={
                projection.module_name: projection.type_variable_names
                for projection in projections
            },
            declarations=declarations,
            type_aliases_by_module={
                projection.module_name: dict(projection.type_aliases)
                for projection in projections
                if projection.type_aliases
            },
            annotation_aliases_by_module={
                projection.module_name: {
                    **dict(projection.type_checking_import_aliases),
                    **dict(projection.import_aliases),
                }
                for projection in projections
            },
        )

    # members and calls ---------------------------------------------------

    def declaring(self, symbol: str) -> DeclaredReceiverTyping:
        """The typing whose index holds `symbol`: this one, else the stubs'.

        `chased` yields only symbols one of the two holds."""

        if symbol in self.class_index.classes_by_symbol:
            return self
        return self.declarations.typing

    def member_read(
        self, symbol: str, name: str, receiver: DeclaredInstance
    ) -> DeclaredType:
        key = (symbol, name, receiver)
        cached = self._member_read_cache.get(key)
        if cached is not None:
            return cached
        typing = self.declaring(symbol)
        result = typing.class_index.declared_member(symbol, name).answer(
            _InstanceMemberRead(typing, symbol, name, receiver)
        )
        self._member_read_cache[key] = result
        return result

    def class_member_read(
        self, symbol: str, name: str, receiver: DeclaredInstance
    ) -> DeclaredType:
        key = (symbol, name, receiver)
        cached = self._class_member_read_cache.get(key)
        if cached is not None:
            return cached
        typing = self.declaring(symbol)
        result = typing.class_index.declared_member(symbol, name).answer(
            _MemberRead(typing, symbol, name, receiver)
        )
        self._class_member_read_cache[key] = result
        return result

    def method_call(
        self, symbol: str, name: str, receiver: DeclaredInstance
    ) -> DeclaredType:
        key = (symbol, name, receiver)
        cached = self._method_call_cache.get(key)
        if cached is not None:
            return cached
        typing = self.declaring(symbol)
        result = typing.class_index.declared_member(symbol, name).answer(
            _MethodCall(typing, symbol, name, receiver)
        )
        self._method_call_cache[key] = result
        return result

    def awaited_method_call(
        self, symbol: str, name: str, receiver: DeclaredInstance
    ) -> DeclaredType:
        key = (symbol, name, receiver)
        cached = self._awaited_method_call_cache.get(key)
        if cached is not None:
            return cached
        typing = self.declaring(symbol)
        result = typing.class_index.declared_member(symbol, name).answer(
            _AwaitedMethodCall(typing, symbol, name, receiver)
        )
        self._awaited_method_call_cache[key] = result
        return result

    def function_result(self, function_symbol: str) -> DeclaredType:
        cached = self._function_result_cache.get(function_symbol)
        if cached is not None:
            return cached
        module = function_symbol.rpartition(".")[0]
        declared = self.function_returns.get(function_symbol, ())
        if len(declared) != 1:
            result: DeclaredType = UndeclaredType(
                f"`{function_symbol}` declares no single return annotation"
            )
        else:
            result = self.annotation_source_type(
                module, declared[0].return_annotation_expression, OUTSIDE_METHOD
            )
        self._function_result_cache[function_symbol] = result
        return result

    @cached_property
    def type_variables(self) -> frozenset[str]:
        return frozenset(
            f"{module}.{name}"
            for module, names in self.type_variables_by_module.items()
            for name in names
        )

    def type_parameters(self, symbol: str) -> tuple[str, ...]:
        """A generic class's type variables, qualified, in declaration order.

        `class C[T]:` declares them; otherwise a `Generic[...]` or
        `Protocol[...]` base lists them; otherwise they are the type variables
        its bases' arguments name, in order.
        """

        cached = self._type_parameters_cache.get(symbol)
        if cached is not None:
            return cached
        declaration = self.class_index.class_for(symbol)
        if declaration is None:
            self._type_parameters_cache[symbol] = ()
            return ()
        module = declaration.module_name
        if declaration.type_parameter_names:
            result = tuple(f"{module}.{name}" for name in declaration.type_parameter_names)
            self._type_parameters_cache[symbol] = result
            return result
        named: list[str] = []
        for reference, arguments in zip(
            declaration.base_references, declaration.base_argument_sources, strict=False
        ):
            variables = [
                qualified
                for argument in arguments
                if (expr := _parse_annotation_expr(argument)) is not None
                and (parts := _reference_parts(expr))
                and (qualified := self.qualified(module, parts)) in self.type_variables
            ]
            if reference.qualified_name in GENERIC_DECLARERS:
                result = tuple(variables)
                self._type_parameters_cache[symbol] = result
                return result
            named.extend(variable for variable in variables if variable not in named)
        result = tuple(named)
        self._type_parameters_cache[symbol] = result
        return result

    def generic_arguments(self, symbol: str, owner_symbol: str) -> Mapping[str, DeclaredType]:
        """The types `symbol`'s bases bind `owner_symbol`'s type variables to.

        Walks the declared bases from `symbol` up to the owner, evaluating each
        subscripted base's arguments where the subscript is written, under the
        bindings already made below it.
        """

        key = (symbol, owner_symbol)
        cached = self._generic_arguments_cache.get(key)
        if cached is not None:
            return cached
        pending: deque[tuple[str, Mapping[str, DeclaredType]]] = deque([(symbol, {})])
        seen: set[str] = set()
        for _step in range(len(self.class_index.classes_by_symbol) + 1):
            if not pending:
                break
            current, bound = pending.popleft()
            if current == owner_symbol:
                self._generic_arguments_cache[key] = bound
                return bound
            if current in seen:
                continue
            seen.add(current)
            declaration = self.class_index.class_for(current)
            if declaration is None:
                continue
            scope = AnnotationScope(DeclaredInstance((symbol,)), bound)
            for reference, arguments in zip(
                declaration.base_references, declaration.base_argument_sources, strict=False
            ):
                def bindings(
                    parameters: tuple[str, ...],
                    arguments: tuple[str, ...] = arguments,
                    module: str = declaration.module_name,
                    scope: AnnotationScope = scope,
                ) -> Mapping[str, DeclaredType]:
                    if len(parameters) != len(arguments):
                        return {}
                    return {
                        parameter: self.annotation_source_type(module, argument, scope)
                        for parameter, argument in zip(parameters, arguments, strict=True)
                    }

                self.chased(reference.qualified_name).pend_base(pending, bindings, self)
        self._generic_arguments_cache[key] = {}
        return {}

    def enum_members(self, symbol: str) -> DeclaredType:
        declaration = self.declaring(symbol).class_index.class_for(symbol)
        if declaration is not None and declaration.direct_enum_member_names:
            return DeclaredInstance((symbol,))
        return UndeclaredType(f"the class `{symbol}` is no enum, not a declared collection")

    def class_symbol(self, module_name: str, parts: tuple[str, ...]) -> ScannedClassLookup:
        """The scanned class a module-level name chain names, through re-exports.

        An import of `pkg.Name` where `pkg` itself imports `Name` from
        `pkg._impl` names `pkg._impl.Name`: each hop follows a binding the
        importing module declares, never a spelling.
        """

        match self.resolver.symbol_for(
            module_name=module_name,
            reference_parts=parts,
            allow_unique_unqualified=False,
        ):
            case str() as symbol:
                return ScannedClass(symbol)
        return self.chased(self.qualified(module_name, parts))

    def chased(self, qualified: str) -> ScannedClassLookup:
        """The class a qualified name binds: the scan's when the scan binds it,
        else the class an installed stub declares by it."""

        cached = self._chased_cache.get(qualified)
        if cached is not None:
            return cached
        bound = self.bound(qualified)
        if (
            isinstance(bound, UnscannedName)
            and self.allowed_stub_roots is not None
            and qualified.partition(".")[0] not in self.allowed_stub_roots
        ):
            result: ScannedClassLookup = bound
        else:
            result = bound.declared_by(self.declarations)
        self._chased_cache[qualified] = result
        return result

    def bound(self, qualified: str) -> ScannedClassLookup:
        """The class this typing's own index binds a qualified name to,
        following re-exporting imports."""

        spelled = qualified
        for _hop in range(REEXPORT_HOPS):
            if qualified in self.class_index.classes_by_symbol:
                return ScannedClass(qualified)
            owner, _, name = qualified.rpartition(".")
            following = self.aliases_by_module.get(owner, {}).get(name)
            if following is None:
                following = self.annotation_aliases_by_module.get(owner, {}).get(
                    name, qualified
                )
            if following == qualified:
                break
            qualified = following
        return UnscannedName(spelled)

    def unscanned(self, qualified: str) -> DeclaredType:
        """A name no scanned or stub class binds: undeclared inside the scanned
        packages and the stub modules, a declared foreign class outside them."""

        if qualified.partition(".")[0] in self.scanned_roots:
            return UndeclaredType(f"`{qualified}` names no scanned class")
        return self.declarations.unbound(qualified)

    def resolve_type_alias(self, qualified: str) -> tuple[str, str, str] | None:
        """Follow re-exports to a module-level type alias `(symbol, module, expr)`."""

        current = qualified
        for _hop in range(REEXPORT_HOPS):
            owner, _, name = current.rpartition(".")
            if not owner:
                return None
            alias_expr = self.type_aliases_by_module.get(owner, {}).get(name)
            if alias_expr is not None:
                return current, owner, alias_expr
            following = self.aliases_by_module.get(owner, {}).get(name, current)
            if following == current:
                break
            current = following
        return None

    def unscanned_annotation(
        self, qualified: str, scope: AnnotationScope
    ) -> DeclaredType:
        """Resolve an unscanned annotation name via declared type aliases before failing."""

        resolved = self.resolve_type_alias(qualified)
        if resolved is None and self.declarations.typing is not self:
            resolved = self.declarations.typing.resolve_type_alias(qualified)
            if resolved is not None:
                alias_symbol, alias_module, alias_source = resolved
                if alias_symbol not in scope.seen_aliases:
                    return self.declarations.typing.annotation_source_type(
                        alias_module,
                        alias_source,
                        AnnotationScope(
                            scope.self_type,
                            scope.parameters,
                            scope.seen_aliases | {alias_symbol},
                        ),
                    )
        if resolved is not None:
            alias_symbol, alias_module, alias_source = resolved
            if alias_symbol not in scope.seen_aliases:
                return self.annotation_source_type(
                    alias_module,
                    alias_source,
                    AnnotationScope(
                        scope.self_type,
                        scope.parameters,
                        scope.seen_aliases | {alias_symbol},
                    ),
                )
        return self.unscanned(qualified)

    # references -------------------------------------------------------------

    def reference(self, module_name: str, parts: tuple[str, ...]) -> DeclaredType:
        """A module-level name chain: a scanned class, as the class object."""

        return self.class_symbol(module_name, parts).class_object(self)

    def called_reference(
        self, module_name: str, parts: tuple[str, ...]
    ) -> DeclaredType:
        """`C(...)` constructs a C; `f(...)` is f's declared return; `C.m(...)` is m's."""

        return self.class_symbol(module_name, parts).constructed(self, module_name, parts)

    def called_unscanned(
        self, module_name: str, parts: tuple[str, ...]
    ) -> DeclaredType:
        """A call of a name no scanned class binds: a declared function's return,
        an installed external class constructor, or a method of the reference before it."""

        function = self.qualified(module_name, parts)
        if function in self.function_returns:
            return self.function_result(function)
        if self.resolve_external_constructors and _is_installed_external_class(
            function, self.scanned_roots
        ):
            return DeclaredForeignInstance((function,))
        if len(parts) > 1:
            return self.reference(module_name, parts[:-1]).called(self, parts[-1])
        return UndeclaredType(
            f"`{'.'.join(parts)}(...)` calls no scanned class or annotated function"
        )

    def awaited_called_reference(
        self, module_name: str, parts: tuple[str, ...]
    ) -> DeclaredType:
        """`await f(...)` or `await C.m(...)` for an `async def` function or method."""

        function = self.qualified(module_name, parts)
        declared = self.function_returns.get(function, ())
        if declared:
            if len(declared) == 1 and declared[0].is_async:
                return self.function_result(function)
            return UndeclaredType(f"`{function}` is not a single async function")
        if len(parts) > 1:
            return self.reference(module_name, parts[:-1]).awaited_called(self, parts[-1])
        return UndeclaredType(
            f"`await {'.'.join(parts)}(...)` calls no annotated async function"
        )

    def _qualified_in(
        self,
        module_name: str,
        parts: tuple[str, ...],
        aliases_map: Mapping[str, Mapping[str, str]],
    ) -> str:
        head, *rest = parts
        aliases = aliases_map.get(module_name)
        if aliases is None:
            aliases = (
                import_aliases_map(module_name)
                if module_name.partition(".")[0] not in self.scanned_roots
                else {}
            )
        if head in aliases:
            return ".".join((aliases[head], *rest))
        if head in self.definitions_by_module.get(module_name, frozenset()) or not hasattr(
            builtins, head
        ):
            return ".".join((module_name, *parts))
        return ".".join(("builtins", *parts))

    def qualified(self, module_name: str, parts: tuple[str, ...]) -> str:
        """The qualified name a module-level name chain spells at runtime."""

        return self._qualified_in(module_name, parts, self.aliases_by_module)

    def annotation_qualified(self, module_name: str, parts: tuple[str, ...]) -> str:
        """The qualified name a module-level annotation spells, including `if TYPE_CHECKING:` imports."""

        return self._qualified_in(
            module_name,
            parts,
            self.annotation_aliases_by_module or self.aliases_by_module,
        )

    def annotation_class_symbol(
        self, module_name: str, parts: tuple[str, ...]
    ) -> ScannedClassLookup:
        """The scanned or stub class an annotation name chain names, including `if TYPE_CHECKING:` imports."""

        match self.resolver.symbol_for(
            module_name=module_name,
            reference_parts=parts,
            allow_unique_unqualified=False,
        ):
            case str() as symbol:
                return ScannedClass(symbol)
        return self.chased(self.annotation_qualified(module_name, parts))

    @cached_property
    def scanned_roots(self) -> frozenset[str]:
        return frozenset(module.partition(".")[0] for module in self.aliases_by_module)

    # annotations ---------------------------------------------------------------

    def annotation_source_type(
        self, module_name: str, source: str, scope: AnnotationScope
    ) -> DeclaredType:
        if scope is OUTSIDE_METHOD:
            key = (module_name, source)
            cached = self._outside_annotation_cache.get(key)
            if cached is not None:
                return cached
            expression = _parse_annotation_expr(source)
            if expression is None:
                result: DeclaredType = UndeclaredType(
                    f"annotation `{source}` does not parse"
                )
            else:
                result = self.annotation_type(module_name, expression, scope)
            self._outside_annotation_cache[key] = result
            return result
        expression = _parse_annotation_expr(source)
        if expression is None:
            return UndeclaredType(f"annotation `{source}` does not parse")
        return self.annotation_type(module_name, expression, scope)

    def annotation_type(
        self, module_name: str, annotation: ast.expr, scope: AnnotationScope
    ) -> DeclaredType:
        match annotation:
            case ast.Constant(value=str() as source):
                return self.annotation_source_type(module_name, source, scope)
            case ast.Constant(value=None):
                return DeclaredNone()
            case ast.BinOp(left=left, op=ast.BitOr(), right=right):
                return self.annotation_type(module_name, left, scope).join(
                    self.annotation_type(module_name, right, scope), self
                )
            case ast.Subscript(value=head, slice=arguments):
                return self.subscripted_type(module_name, head, arguments, scope)
            case ast.Name() | ast.Attribute():
                return self.named_type(module_name, annotation, scope)
        return UndeclaredType(f"annotation `{ast.unparse(annotation)}` names no type")

    def named_type(
        self,
        module_name: str,
        annotation: ast.Name | ast.Attribute,
        scope: AnnotationScope,
    ) -> DeclaredType:
        parts = _reference_parts(annotation)
        if not parts:
            return UndeclaredType(f"annotation `{ast.unparse(annotation)}` names no type")
        qualified = self.annotation_qualified(module_name, parts)
        if qualified in scope.parameters:
            return scope.parameters[qualified]
        if qualified in SELF_SPELLINGS:
            return scope.self_type
        if qualified in ANY_SPELLINGS:
            return UndeclaredType("`Any` declares no type")
        return self.annotation_class_symbol(module_name, parts).annotation_instance(
            self, scope
        )

    def subscripted_type(
        self,
        module_name: str,
        head: ast.expr,
        arguments: ast.expr,
        scope: AnnotationScope,
    ) -> DeclaredType:
        items = list(arguments.elts) if isinstance(arguments, ast.Tuple) else [arguments]
        parts = _reference_parts(head)
        if not parts:
            return UndeclaredType(f"annotation `{ast.unparse(head)}[...]` names no type")
        typed = [self.annotation_type(module_name, item, scope) for item in items]
        assert isinstance(head, ast.Name | ast.Attribute)
        return AnnotationHead.spelled_as(
            self.annotation_qualified(module_name, parts)
        ).declared(
            items, typed, self, lambda: self.named_type(module_name, head, scope)
        )

    def inherited_parameter_type(
        self,
        class_symbol: str,
        method_name: str,
        param_index: int,
        param_name: str,
    ) -> DeclaredType:
        """Inherit a base method's parameter annotation for an unannotated override."""

        mro_type = self.class_index.declared_mro_authority.resolve(class_symbol).mro_type
        ancestor_symbols = (
            tuple(decl.symbol for decl in mro_type.declarations[1:])
            if mro_type is not None
            else tuple(self.class_index.ancestor_symbols(class_symbol))
        )
        scope = AnnotationScope(DeclaredInstance((class_symbol,)))
        matched_owners: list[str] = []
        inherited_types: list[DeclaredType] = []
        for ancestor_symbol in ancestor_symbols:
            if any(
                ancestor_symbol in self.declaring(seen).class_index.ancestor_symbols(seen)
                for seen in matched_owners
            ):
                continue
            ancestor_typing = self.declaring(ancestor_symbol)
            ancestor = ancestor_typing.class_index.class_for(ancestor_symbol)
            if ancestor is None:
                continue
            decl_expr: str | None = None
            for declaration in ancestor.callable_member_declarations:
                if declaration.name != method_name or not declaration.parameter_annotations:
                    continue
                by_name = next(
                    (
                        expr
                        for _idx, pname, expr in declaration.parameter_annotations
                        if pname == param_name
                    ),
                    None,
                )
                if by_name is not None:
                    decl_expr = by_name
                    break
                by_index = next(
                    (
                        expr
                        for idx, _pname, expr in declaration.parameter_annotations
                        if idx == param_index
                    ),
                    None,
                )
                if by_index is not None:
                    decl_expr = by_index
                    break
            if decl_expr is None:
                continue
            resolved = ancestor_typing.annotation_source_type(
                ancestor.module_name, decl_expr, scope
            )
            for declared_item in resolved.declared_items():
                matched_owners.append(ancestor_symbol)
                inherited_types.append(declared_item)
        if inherited_types:
            return self.joined(inherited_types)
        return UndeclaredType(f"`{param_name}` declares no annotation")

    # joins -----------------------------------------------------------------------

    def joined(self, types: Iterator[DeclaredType] | Sequence[DeclaredType]) -> DeclaredType:
        found = list(types)
        if not found:
            return UndeclaredType("nothing declares a type")
        result, *rest = found
        for other in rest:
            result = result.join(other, self)
        return result

    def one_family(self, symbols: tuple[str, ...]) -> bool:
        """Whether the scan gives these classes one common class family."""

        return bool(
            set.intersection(
                *(
                    {symbol, *self.declaring(symbol).class_index.ancestor_symbols(symbol)}
                    for symbol in symbols
                )
            )
        )


@dataclass(frozen=True, slots=True)
class ModuleReceiverTypingSummary:
    """Disk-cached top-level declarations read by `DeclaredReceiverTyping.from_modules`."""

    module_name: str
    top_level_names: tuple[str, ...]
    annotated_function_returns: tuple[CompactAnnotatedFunctionReturn, ...]
    type_variable_names: tuple[str, ...]
    type_aliases: tuple[tuple[str, str], ...]


class ModuleReceiverTypingSummaryFamily(
    CollectedFamily[ModuleReceiverTypingSummary]
):
    """Per-module top-level receiver-typing summary cached in `entries-v2.sqlite3`."""

    item_type = ModuleReceiverTypingSummary
    focused_report_local_only = False
    cache_payload_max_bytes = CompactModuleClassProjectionFamily.cache_payload_max_bytes

    @classmethod
    def collect(
        cls, parsed_module: ParsedModule
    ) -> list[ModuleReceiverTypingSummary]:
        top_level_names: list[str] = []
        returns: list[CompactAnnotatedFunctionReturn] = []
        for node in parsed_module.module.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                top_level_names.append(node.name)
                for ret_ann in declared_annotations(node):
                    returns.append(
                        CompactAnnotatedFunctionReturn(
                            node.name,
                            node.lineno,
                            ast.unparse(ret_ann),
                            is_async=isinstance(node, ast.AsyncFunctionDef),
                        )
                    )
            elif isinstance(node, ast.ClassDef):
                top_level_names.append(node.name)
        return [
            ModuleReceiverTypingSummary(
                module_name=parsed_module.module_name,
                top_level_names=tuple(top_level_names),
                annotated_function_returns=tuple(returns),
                type_variable_names=_module_type_variable_names(parsed_module),
                type_aliases=_module_type_aliases(parsed_module),
            )
        ]


@ScanCache.cached_for_families(CompactModuleClassProjectionFamily)
def _declared_receiver_typing_from_modules(
    modules: ParsedModuleSet,
) -> DeclaredReceiverTyping:
    module_tuple = modules.modules
    class_index = CompactClassFamilyIndex.from_modules(module_tuple)
    headers = CompactModuleClassHeader.from_modules(module_tuple)
    returns: dict[str, list[CompactAnnotatedFunctionReturn]] = {}
    definitions_by_module: dict[str, frozenset[str]] = {}
    type_variables_by_module: dict[str, tuple[str, ...]] = {}
    type_aliases_by_module: dict[str, Mapping[str, str]] = {}
    with suspend_cyclic_gc():
        CollectedFamilyCacheContext.preload_family_batches(
            module_tuple, ModuleReceiverTypingSummaryFamily
        )
        for parsed_module in module_tuple:
            summary = collect_family_items(
                parsed_module, ModuleReceiverTypingSummaryFamily
            )[0]
            mod_name = summary.module_name
            definitions_by_module[mod_name] = frozenset(summary.top_level_names)
            for ret in summary.annotated_function_returns:
                returns.setdefault(f"{mod_name}.{ret.name}", []).append(ret)
            type_variables_by_module[mod_name] = summary.type_variable_names
            if summary.type_aliases:
                type_aliases_by_module[mod_name] = dict(summary.type_aliases)
    return DeclaredReceiverTyping(
        class_index=class_index,
        resolver=CompactClassReferenceResolver.from_index(headers, class_index),
        aliases_by_module={
            header.module_name: dict(header.import_aliases) for header in headers
        },
        definitions_by_module=definitions_by_module,
        function_returns={name: tuple(found) for name, found in returns.items()},
        type_variables_by_module=type_variables_by_module,
        declarations=StubDeclarations(
            installed_stub_root(),
            frozenset(
                header.module_name.partition(".")[0] for header in headers
            ),
        ),
        type_aliases_by_module=type_aliases_by_module,
        annotation_aliases_by_module={
            header.module_name: {
                **dict(header.type_checking_import_aliases),
                **dict(header.import_aliases),
            }
            for header in headers
        },
    )


class ScannedClassLookup(ABC):
    """Which scanned class a name chain binds, if any; each use asks it for the
    type it declares."""

    @abstractmethod
    def instance(self, typing: DeclaredReceiverTyping) -> DeclaredType:
        """The name used as an annotation."""

    def annotation_instance(
        self, typing: DeclaredReceiverTyping, scope: AnnotationScope
    ) -> DeclaredType:
        """The name used as an annotation, allowing type alias expansion."""
        del scope
        return self.instance(typing)

    @abstractmethod
    def class_object(self, typing: DeclaredReceiverTyping) -> DeclaredType:
        """The name read as a value."""

    @abstractmethod
    def constructed(
        self, typing: DeclaredReceiverTyping, module_name: str, parts: tuple[str, ...]
    ) -> DeclaredType:
        """The name called."""

    def pend_base(
        self,
        pending: deque[tuple[str, Mapping[str, DeclaredType]]],
        bindings: Callable[[tuple[str, ...]], Mapping[str, DeclaredType]],
        typing: DeclaredReceiverTyping,
    ) -> None:
        """Queue this base for a generic-argument walk: a base outside the scan
        binds nothing the walk can follow."""

    @abstractmethod
    def declared_by(self, declarations: StubDeclarations) -> ScannedClassLookup:
        """This lookup, or the stub class the declarations hold where the scan binds none."""


@dataclass(frozen=True)
class ScannedClass(ScannedClassLookup):
    symbol: str

    def instance(self, typing: DeclaredReceiverTyping) -> DeclaredType:
        return DeclaredInstance((self.symbol,))

    def class_object(self, typing: DeclaredReceiverTyping) -> DeclaredType:
        return DeclaredClassObject((self.symbol,))

    def constructed(
        self, typing: DeclaredReceiverTyping, module_name: str, parts: tuple[str, ...]
    ) -> DeclaredType:
        return DeclaredInstance((self.symbol,))

    def pend_base(
        self,
        pending: deque[tuple[str, Mapping[str, DeclaredType]]],
        bindings: Callable[[tuple[str, ...]], Mapping[str, DeclaredType]],
        typing: DeclaredReceiverTyping,
    ) -> None:
        pending.append((self.symbol, bindings(typing.type_parameters(self.symbol))))

    def declared_by(self, declarations: StubDeclarations) -> ScannedClassLookup:
        return self


@dataclass(frozen=True)
class UnscannedName(ScannedClassLookup):
    qualified: str

    def instance(self, typing: DeclaredReceiverTyping) -> DeclaredType:
        return typing.unscanned(self.qualified)

    def annotation_instance(
        self, typing: DeclaredReceiverTyping, scope: AnnotationScope
    ) -> DeclaredType:
        return typing.unscanned_annotation(self.qualified, scope)

    def class_object(self, typing: DeclaredReceiverTyping) -> DeclaredType:
        return typing.unscanned(self.qualified)

    def constructed(
        self, typing: DeclaredReceiverTyping, module_name: str, parts: tuple[str, ...]
    ) -> DeclaredType:
        return typing.called_unscanned(module_name, parts)

    def declared_by(self, declarations: StubDeclarations) -> ScannedClassLookup:
        return declarations.chased(self.qualified)


@dataclass
class StubDeclarations:
    """The installed stub modules a scan's names reach, indexed apart from the scan.

    A stub module is loaded when a name the scan does not bind lives in it,
    with the stub modules its classes' bases live in, so each stub class's
    declared MRO is as closed as the stubs make it. A top-level package the
    scan holds is never read from a stub: the scan's own module wins. Stub
    classes are read here and nowhere else: they are never scanned modules,
    so no detector or codemod sees them.
    """

    root: StubRoot
    shadowed_roots: frozenset[str]
    projections: dict[str, CompactModuleClassProjection] = field(default_factory=dict)
    built: list[DeclaredReceiverTyping] = field(default_factory=list)
    _chased_cache: dict[str, ScannedClassLookup] = field(default_factory=dict)
    _unbound_cache: dict[str, DeclaredType] = field(default_factory=dict)
    _stub_symbols: set[str] = field(default_factory=set)
    _stub_aliases_by_module: dict[str, dict[str, str]] = field(default_factory=dict)
    _stub_annotation_aliases_by_module: dict[str, dict[str, str]] = field(
        default_factory=dict
    )

    def answered(self, qualified: str, answers: StubAnswers[AnswerT]) -> AnswerT:
        """The stub root's answer for a name, unless the scan holds its package."""

        if qualified.partition(".")[0] in self.shadowed_roots:
            return answers.undeclared(qualified)
        return self.root.answer(qualified, answers)

    def chased(self, qualified: str) -> ScannedClassLookup:
        cached = self._chased_cache.get(qualified)
        if cached is not None:
            return cached
        resolved = self.answered(qualified, StubChase(self))
        self._chased_cache[qualified] = resolved
        return resolved

    def unbound(self, qualified: str) -> DeclaredType:
        """A name neither the scan nor a stub binds to a class."""

        cached = self._unbound_cache.get(qualified)
        if cached is not None:
            return cached
        resolved = self.answered(qualified, StubUnbound())
        self._unbound_cache[qualified] = resolved
        return resolved

    def bound_loaded(self, qualified: str) -> ScannedClassLookup:
        """Resolve `qualified` across loaded stubs without rebuilding full `typing`."""

        spelled = qualified
        for _hop in range(REEXPORT_HOPS):
            if qualified in self._stub_symbols:
                return ScannedClass(qualified)
            owner, _, name = qualified.rpartition(".")
            following = self._stub_aliases_by_module.get(owner, {}).get(name)
            if following is None:
                following = self._stub_annotation_aliases_by_module.get(owner, {}).get(
                    name, qualified
                )
            if following == qualified:
                break
            qualified = following
        return UnscannedName(spelled)

    def load(self, stub: ParsedModule) -> None:
        """Index `stub`, and the stubs its classes' bases live in."""

        if stub.module_name in self.projections:
            return
        with suspend_cyclic_gc():
            pending = [stub]
            for module in iter(pending):
                if module.module_name in self.projections:
                    continue
                projection = stub_projection(module)
                self.projections[module.module_name] = projection
                self.built.clear()
                for indexed_class in projection.classes:
                    self._stub_symbols.add(indexed_class.symbol)
                self._stub_aliases_by_module[projection.module_name] = dict(
                    projection.import_aliases
                )
                self._stub_annotation_aliases_by_module[projection.module_name] = {
                    **dict(projection.type_checking_import_aliases),
                    **dict(projection.import_aliases),
                }
                pending.extend(
                    base_stub
                    for indexed_class in projection.classes
                    for reference in indexed_class.base_references
                    for base_stub in self.answered(
                        reference.qualified_name, StubModules()
                    )
                )

    @property
    def typing(self) -> DeclaredReceiverTyping:
        """The typing over the stub modules loaded so far, rebuilt when one is added."""

        if not self.built:
            with suspend_cyclic_gc():
                projections = tuple(self.projections.values())
                self.built.append(
                    DeclaredReceiverTyping.declared_over(
                        projections, build_compact_class_family_index(projections), self
                    )
                )
        return self.built[0]


@dataclass(frozen=True)
class StubChase(StubAnswers[ScannedClassLookup]):
    """The stub class a name binds: its module loaded, then bound in the stubs' index."""

    declarations: StubDeclarations

    def declared_in(self, stub: ParsedModule, qualified: str) -> ScannedClassLookup:
        self.declarations.load(stub)
        return self.declarations.bound_loaded(qualified)

    def undeclared(self, qualified: str) -> ScannedClassLookup:
        return UnscannedName(qualified)

    def unstubbed(self, qualified: str, reason: str) -> ScannedClassLookup:
        return UnscannedName(qualified)


class StubUnbound(StubAnswers[DeclaredType]):
    """What a name no class binds is: a stub module's non-class name is
    undeclared, a stdlib name without stubs says so, anything else is foreign."""

    def declared_in(self, stub: ParsedModule, qualified: str) -> DeclaredType:
        if stub.module_name == qualified:
            return DeclaredForeignInstance((qualified,))
        return UndeclaredType(
            f"`{qualified}` names no class the `{stub.module_name}` stub declares"
        )

    def undeclared(self, qualified: str) -> DeclaredType:
        return DeclaredForeignInstance((qualified,))

    def unstubbed(self, qualified: str, reason: str) -> DeclaredType:
        return UndeclaredType(reason)


class StubModules(StubAnswers[tuple[ParsedModule, ...]]):
    """The stub module a name lives in, as the stubs to load for it."""

    def declared_in(self, stub: ParsedModule, qualified: str) -> tuple[ParsedModule, ...]:
        return (stub,)

    def undeclared(self, qualified: str) -> tuple[ParsedModule, ...]:
        return ()

    def unstubbed(self, qualified: str, reason: str) -> tuple[ParsedModule, ...]:
        return ()


class StubClassProjectionFamily(
    CollectedFamily[CompactModuleClassProjection]
):
    """Disk-cached typeshed stub projection keyed by Python version and platform."""

    item_type = CompactModuleClassProjection
    cache_payload_max_bytes = CompactModuleClassProjectionFamily.cache_payload_max_bytes

    @classmethod
    def collect(
        cls, parsed_module: ParsedModule
    ) -> list[CompactModuleClassProjection]:
        return [CompactModuleClassProjectionFamily.collect_stub(parsed_module)]


_STUB_DEMAND_SIGNATURE = (
    f"py{sys.version_info[0]}.{sys.version_info[1]}:{sys.platform}"
)


@sheddable_lru_cache(maxsize=2048)
def stub_projection(stub: ParsedModule) -> CompactModuleClassProjection:
    """A stub module's class declarations, projected once per process and cached on disk."""

    cache_ctx = stub.collected_family_cache
    cached = cache_ctx.load_items(StubClassProjectionFamily, _STUB_DEMAND_SIGNATURE)
    if cached:
        return cached[0]
    projection = CompactModuleClassProjectionFamily.collect_stub(stub)
    cache_ctx.store_items(
        StubClassProjectionFamily, (projection,), _STUB_DEMAND_SIGNATURE
    )
    return projection


REEXPORT_HOPS = 8
GENERIC_DECLARERS = frozenset(
    f"{module}.{name}"
    for module in ("typing", "typing_extensions")
    for name in ("Generic", "Protocol")
)
@dataclass(frozen=True)
class AnnotationScope:
    """What an annotation's free type names mean where it is read.

    `self_type` is what `Self` names; `parameters` maps a generic class's type
    variables, by qualified name, to the types a subclass's base arguments
    bind them to.
    """

    self_type: DeclaredType
    parameters: Mapping[str, DeclaredType] = field(default_factory=dict)
    seen_aliases: frozenset[str] = frozenset()


OUTSIDE_METHOD = AnnotationScope(UndeclaredType("`Self` outside a method names no class"))


@dataclass(frozen=True)
class _MemberRead(ClassMemberAnswersABC[DeclaredType]):
    """Reading `receiver.name`: an assignment's annotation or a property's return."""

    typing: DeclaredReceiverTyping
    symbol: str
    name: str
    receiver: DeclaredInstance

    def assigned(self, owner: CompactIndexedClass, declaration: CompactClassMemberDeclaration) -> DeclaredType:
        if self.name in owner.direct_enum_member_names:
            return DeclaredInstance((owner.symbol,))
        match declaration.annotation_expression:
            case str() as source:
                return self.typing.annotation_source_type(
                    owner.module_name, source, self.scope(owner)
                )
        return UndeclaredType(
            f"`{owner.symbol}.{self.name}` is assigned without an annotation"
        )

    def scope(self, owner: CompactIndexedClass) -> AnnotationScope:
        """`Self` is the receiver; the owner's type variables are what the receiver's bases bind."""

        return AnnotationScope(
            self.receiver, self.typing.generic_arguments(self.symbol, owner.symbol)
        )

    def annotated_property(self, owner: CompactIndexedClass, declaration: CompactAnnotatedProperty) -> DeclaredType:
        return self.typing.annotation_source_type(
            owner.module_name, declaration.return_annotation_expression, self.scope(owner)
        )

    def annotated_method(self, owner: CompactIndexedClass, declaration: CompactAnnotatedMethod) -> DeclaredType:
        return UndeclaredType(f"`{self.name}` read uncalled is a bound method")

    def unannotated_callable(self, owner: CompactIndexedClass, declaration: CompactUnannotatedCallable) -> DeclaredType:
        return UndeclaredType(
            f"`{owner.symbol}.{self.name}` declares no return annotation"
        )

    def missing(self) -> DeclaredType:
        return UndeclaredType(f"no class in `{self.symbol}`'s MRO declares `{self.name}`")

    def ambiguous(self) -> DeclaredType:
        return UndeclaredType(f"`{self.name}` is bound more than once on `{self.symbol}`")

    def open(self) -> DeclaredType:
        return UndeclaredType(f"`{self.symbol}`'s MRO is open before `{self.name}`")


@dataclass(frozen=True)
class _InstanceMemberRead(_MemberRead):
    """Reading `instance.name`: falls back to `__init__` `self.<name>: T` annotations
    along the resolved MRO prefix when no class-body declaration binds `name`."""

    def _from_init(self) -> DeclaredType | None:
        authority = self.typing.class_index.declared_mro_authority
        mro = authority.resolve(self.symbol).mro_type
        if mro is not None:
            owners = mro.declarations_before(
                lambda entry: authority.bases.stops_lookup(entry, self.name)
            )
        else:
            direct = self.typing.class_index.class_for(self.symbol)
            owners = (direct,) if direct is not None else ()
        for owner in owners:
            for attr_name, source in owner.init_attribute_annotations:
                if attr_name == self.name:
                    return self.typing.annotation_source_type(
                        owner.module_name, source, self.scope(owner)
                    )
            for attr_name, callee_parts in owner.init_attribute_calls:
                if attr_name == self.name:
                    return self.typing.called_reference(owner.module_name, callee_parts)
        return None

    def missing(self) -> DeclaredType:
        found = self._from_init()
        return found if found is not None else super().missing()

    def open(self) -> DeclaredType:
        found = self._from_init()
        return found if found is not None else super().open()


@dataclass(frozen=True)
class _MethodCall(_MemberRead):
    """Calling `receiver.name(...)`: the method's declared return, `Self` the receiver."""

    def assigned(self, owner: CompactIndexedClass, declaration: CompactClassMemberDeclaration) -> DeclaredType:
        return UndeclaredType(f"`{self.name}` is assigned, not a declared method")

    def annotated_property(self, owner: CompactIndexedClass, declaration: CompactAnnotatedProperty) -> DeclaredType:
        return UndeclaredType(f"`{self.name}` is a property; calling its value")

    def annotated_method(self, owner: CompactIndexedClass, declaration: CompactAnnotatedMethod) -> DeclaredType:
        return self.typing.annotation_source_type(
            owner.module_name, declaration.return_annotation_expression, self.scope(owner)
        )


@dataclass(frozen=True)
class _AwaitedMethodCall(_MethodCall):
    """Awaiting `await receiver.name(...)`: only `async def` methods unwrap here."""

    def annotated_method(self, owner: CompactIndexedClass, declaration: CompactAnnotatedMethod) -> DeclaredType:
        if not declaration.is_async:
            return UndeclaredType(f"`{owner.symbol}.{self.name}` is not an async method")
        return super().annotated_method(owner, declaration)


def _reference_parts(node: ast.expr) -> tuple[str, ...]:
    match node:
        case ast.Name(id=name):
            return (name,)
        case ast.Attribute(value=value, attr=attribute):
            parent = _reference_parts(value)
            return (*parent, attribute) if parent else ()
    return ()


# --- paths --------------------------------------------------------------------------


class ReceiverRoot(ABC):
    """Where a receiver path starts."""

    @abstractmethod
    def declared(self, typing: DeclaredReceiverTyping) -> DeclaredType:
        raise NotImplementedError

    def attribute_of(self, path: ReceiverPath, name: str) -> ReceiverPath:
        """`P.name`, for a path P starting here."""
        return path.then(AttributeStep(name))

    def method_call_of(self, path: ReceiverPath, name: str) -> ReceiverPath:
        """`P.name(...)`, for a path P starting here."""
        return path.then(CallStep(name))

    def awaited_method_call_of(self, path: ReceiverPath, name: str) -> ReceiverPath:
        """`await P.name(...)`, for a path P starting here."""
        return path.then(AwaitCallStep(name))

    def awaited_call_of(self, path: ReceiverPath) -> ReceiverPath:
        """`await P(...)`, for a path P starting here."""
        del path
        return unresolved("the awaited call's callee is not a declared async callable")

    def call_of(
        self,
        path: ReceiverPath,
        builder: ReceiverPathBuilder,
        arguments: Sequence[ast.expr],
        pending: Pending,
    ) -> ReceiverPath:
        """`P(...)`, for a path P starting here: only a declared callable has a type."""
        return unresolved("the call's callee is not a declared callable")

    def cast_roots(self) -> tuple[CastRoot, ...]:
        """Any `cast(...)` roots contributing to this receiver root."""
        return ()

    def branch_paths(self, trailing_steps: tuple[ReceiverStep, ...]) -> tuple[ReceiverPath, ...]:
        """Linearized concrete receiver paths represented by this root plus `trailing_steps`."""
        return (ReceiverPath(self, trailing_steps),)

    def qualified_reference(self, typing: DeclaredReceiverTyping) -> str:
        return ""

    def reference_name(self) -> str:
        return ""

    def reference_visible_from(self, module: str, uncertain: frozenset[str]) -> bool:
        return True

    def carried_parts(self) -> tuple[ReceiverPath, ...]:
        """Component values held by a literal container before a type join."""
        return ()

    def carried_paths(self, path: ReceiverPath) -> tuple[ReceiverPath, ...]:
        if path.steps:
            return (path,)
        return (
            path,
            *(value for part in self.carried_parts() for value in part.carried_paths()),
        )

    def called_holder_symbols(self, typing: DeclaredReceiverTyping) -> tuple[str, ...]:
        """Scanned class symbols whose method/classmethod call forms this root."""
        del typing
        return ()


@dataclass(frozen=True)
class AnnotatedRoot(ReceiverRoot):
    """A value declared by an annotation, read in its module."""

    module_name: str
    annotation: str

    def declared(self, typing: DeclaredReceiverTyping) -> DeclaredType:
        return typing.annotation_source_type(
            self.module_name, self.annotation, OUTSIDE_METHOD
        )


@dataclass(frozen=True)
class CastRoot(AnnotatedRoot):
    """`cast(T, value)`: declares `T` while retaining `value`'s path for soundness checks."""

    value: ReceiverPath

    def cast_roots(self) -> tuple[CastRoot, ...]:
        return (self,)


@dataclass(frozen=True)
class MethodAnnotatedRoot(AnnotatedRoot):
    """An annotation inside a method, where `Self` is the method's class."""

    class_symbol: str

    def declared(self, typing: DeclaredReceiverTyping) -> DeclaredType:
        return typing.annotation_source_type(
            self.module_name,
            self.annotation,
            AnnotationScope(DeclaredInstance((self.class_symbol,))),
        )


@dataclass(frozen=True)
class InheritedParameterRoot(ReceiverRoot):
    """An unannotated override parameter inheriting its base method's declared annotation."""

    class_symbol: str
    method_name: str
    param_index: int
    param_name: str

    def declared(self, typing: DeclaredReceiverTyping) -> DeclaredType:
        return typing.inherited_parameter_type(
            self.class_symbol,
            self.method_name,
            self.param_index,
            self.param_name,
        )


@dataclass(frozen=True)
class OwnInstanceRoot(ReceiverRoot):
    """A method's own first parameter, or `cls(...)` in a classmethod: an instance of the class."""

    class_symbol: str

    def declared(self, typing: DeclaredReceiverTyping) -> DeclaredType:
        return DeclaredInstance((self.class_symbol,))


@dataclass(frozen=True)
class OwnClassRoot(ReceiverRoot):
    """A classmethod's first parameter: its class object."""

    class_symbol: str

    def declared(self, typing: DeclaredReceiverTyping) -> DeclaredType:
        return DeclaredClassObject((self.class_symbol,))

    def call_of(self, path: ReceiverPath, builder: ReceiverPathBuilder, arguments: Sequence[ast.expr], pending: Pending) -> ReceiverPath:
        if path.steps:
            return super().call_of(path, builder, arguments, pending)
        return ReceiverPath(OwnInstanceRoot(self.class_symbol))


@dataclass(frozen=True)
class ReferenceRoot(ReceiverRoot):
    """A module-level or builtin name chain."""

    module_name: str
    parts: tuple[str, ...]

    def declared(self, typing: DeclaredReceiverTyping) -> DeclaredType:
        return typing.reference(self.module_name, self.parts)

    def qualified_reference(self, typing: DeclaredReceiverTyping) -> str:
        return typing.qualified(self.module_name, self.parts)

    def reference_name(self) -> str:
        return self.parts[-1]

    def reference_visible_from(self, module: str, uncertain: frozenset[str]) -> bool:
        return self.module_name != module or self.parts[0] not in uncertain

    def attribute_of(self, path: ReceiverPath, name: str) -> ReceiverPath:
        if path.steps:
            return super().attribute_of(path, name)
        return ReceiverPath(ReferenceRoot(self.module_name, (*self.parts, name)))

    def method_call_of(self, path: ReceiverPath, name: str) -> ReceiverPath:
        if path.steps:
            return super().method_call_of(path, name)
        return ReceiverPath(CalledReferenceRoot(self.module_name, (*self.parts, name)))

    def awaited_method_call_of(self, path: ReceiverPath, name: str) -> ReceiverPath:
        if path.steps:
            return super().awaited_method_call_of(path, name)
        return ReceiverPath(AwaitedCalledReferenceRoot(self.module_name, (*self.parts, name)))

    def awaited_call_of(self, path: ReceiverPath) -> ReceiverPath:
        if path.steps:
            return super().awaited_call_of(path)
        return ReceiverPath(AwaitedCalledReferenceRoot(self.module_name, self.parts))

    def call_of(self, path: ReceiverPath, builder: ReceiverPathBuilder, arguments: Sequence[ast.expr], pending: Pending) -> ReceiverPath:
        if path.steps:
            return super().call_of(path, builder, arguments, pending)
        return builder.module_call(self.parts, arguments, pending)


@dataclass(frozen=True)
class CalledReferenceRoot(ReceiverRoot):
    """A call of a module-level name chain."""

    module_name: str
    parts: tuple[str, ...]

    def declared(self, typing: DeclaredReceiverTyping) -> DeclaredType:
        return typing.called_reference(self.module_name, self.parts)

    def called_holder_symbols(self, typing: DeclaredReceiverTyping) -> tuple[str, ...]:
        if len(self.parts) < 2:
            return ()
        return typing.reference(self.module_name, self.parts[:-1]).class_symbols()


@dataclass(frozen=True)
class AwaitedCalledReferenceRoot(ReceiverRoot):
    """An awaited call of a module-level async function or class method."""

    module_name: str
    parts: tuple[str, ...]

    def declared(self, typing: DeclaredReceiverTyping) -> DeclaredType:
        return typing.awaited_called_reference(self.module_name, self.parts)


@dataclass(frozen=True)
class AgreeingRoot(ReceiverRoot):
    """A local bound more than once: the join of every binding's declared type."""

    name: str
    bindings: tuple[ReceiverPath, ...]

    def declared(self, typing: DeclaredReceiverTyping) -> DeclaredType:
        """Its bindings join as a union does; a binding to `None` is the absent
        arm, which reading the receiver excludes."""

        return typing.joined(binding.declared(typing) for binding in self.bindings)

    def cast_roots(self) -> tuple[CastRoot, ...]:
        return tuple(root for binding in self.bindings for root in binding.root.cast_roots())

    def branch_paths(self, trailing_steps: tuple[ReceiverStep, ...]) -> tuple[ReceiverPath, ...]:
        return tuple(
            sub
            for binding in self.bindings
            for sub in binding.branch_paths_with(trailing_steps)
        )


@dataclass(frozen=True)
class NoneRoot(ReceiverRoot):
    """The literal `None`."""

    def declared(self, typing: DeclaredReceiverTyping) -> DeclaredType:
        return DeclaredNone()


@dataclass(frozen=True)
class UnionRoot(ReceiverRoot):
    """`A if test else B`: either arm, joined as a union is."""

    arms: tuple[ReceiverPath, ...]

    def declared(self, typing: DeclaredReceiverTyping) -> DeclaredType:
        return typing.joined(arm.declared(typing) for arm in self.arms)

    def cast_roots(self) -> tuple[CastRoot, ...]:
        return tuple(root for arm in self.arms for root in arm.root.cast_roots())

    def branch_paths(self, trailing_steps: tuple[ReceiverStep, ...]) -> tuple[ReceiverPath, ...]:
        return tuple(
            sub for arm in self.arms for sub in arm.branch_paths_with(trailing_steps)
        )


@dataclass(frozen=True)
class MappingItemsRoot(ReceiverRoot):
    """Dictionary display components, without claiming a homogeneous type."""

    parts: tuple[ReceiverPath, ...]

    def carried_parts(self) -> tuple[ReceiverPath, ...]:
        return self.parts

    def declared(self, typing: DeclaredReceiverTyping) -> DeclaredType:
        return UndeclaredType("dictionary display key/value types are not projected")


@dataclass(frozen=True)
class TupleDisplayRoot(ReceiverRoot):
    """`(a, b)`: a tuple with each position's own type."""

    items: tuple[ReceiverPath, ...]

    def carried_parts(self) -> tuple[ReceiverPath, ...]:
        return self.items

    def declared(self, typing: DeclaredReceiverTyping) -> DeclaredType:
        return DeclaredTuple(tuple(item.declared(typing) for item in self.items))


@dataclass(frozen=True)
class CollectionDisplayRoot(ReceiverRoot):
    """`[a, b]`, `{a, b}`, or a comprehension: a collection of its elements' joined type."""

    elements: tuple[ReceiverPath, ...]
    container: ContainerClass

    def carried_parts(self) -> tuple[ReceiverPath, ...]:
        return self.elements

    def declared(self, typing: DeclaredReceiverTyping) -> DeclaredType:
        return DeclaredCollection(
            typing.joined(element.declared(typing) for element in self.elements),
            self.container,
        )


@dataclass(frozen=True)
class LiteralRoot(ReceiverRoot):
    """A literal: an instance of its builtin class."""

    qualified_name: str

    def declared(self, typing: DeclaredReceiverTyping) -> DeclaredType:
        return typing.chased(self.qualified_name).instance(typing)


@dataclass(frozen=True)
class MappingDisplayRoot(ReceiverRoot):
    """A dict comprehension: a mapping of its key's type to its value's."""

    key: ReceiverPath
    value: ReceiverPath

    def carried_parts(self) -> tuple[ReceiverPath, ...]:
        return self.key, self.value

    def declared(self, typing: DeclaredReceiverTyping) -> DeclaredType:
        return DeclaredMapping(
            self.key.declared(typing), self.value.declared(typing), DICT_CONTAINER
        )


@dataclass(frozen=True)
class UnresolvedRoot(ReceiverRoot):
    """No declaration fixes the receiver's root; the reason says why."""

    reason: str

    def declared(self, typing: DeclaredReceiverTyping) -> DeclaredType:
        return UndeclaredType(self.reason)


class ReceiverStep(ABC):
    """One step from a receiver path's value to the next."""

    @abstractmethod
    def applied(
        self, declared: DeclaredType, typing: DeclaredReceiverTyping
    ) -> DeclaredType:
        raise NotImplementedError

    def collect_holder_fields(
        self,
        current: DeclaredType,
        scanned_classes: Mapping[str, CompactIndexedClass],
        family_fields_for: Callable[[str], tuple[tuple[str, str], ...]],
        out: list[tuple[str, str]],
    ) -> None:
        """Record `(holder_symbol, field_name)` pairs through which this step produces a value."""
        del current, scanned_classes, family_fields_for, out


@dataclass(frozen=True)
class AttributeStep(ReceiverStep):
    name: str

    def applied(self, declared: DeclaredType, typing: DeclaredReceiverTyping) -> DeclaredType:
        return declared.attribute(typing, self.name)

    def collect_holder_fields(
        self,
        current: DeclaredType,
        scanned_classes: Mapping[str, CompactIndexedClass],
        family_fields_for: Callable[[str], tuple[tuple[str, str], ...]],
        out: list[tuple[str, str]],
    ) -> None:
        del family_fields_for
        for holder_sym in current.class_symbols():
            if holder_sym in scanned_classes:
                out.append((holder_sym, self.name))


@dataclass(frozen=True)
class CallStep(ReceiverStep):
    name: str

    def applied(self, declared: DeclaredType, typing: DeclaredReceiverTyping) -> DeclaredType:
        return declared.called(typing, self.name)

    def collect_holder_fields(
        self,
        current: DeclaredType,
        scanned_classes: Mapping[str, CompactIndexedClass],
        family_fields_for: Callable[[str], tuple[tuple[str, str], ...]],
        out: list[tuple[str, str]],
    ) -> None:
        for holder_sym in current.class_symbols():
            if holder_sym in scanned_classes:
                out.extend(family_fields_for(holder_sym))


@dataclass(frozen=True)
class AwaitCallStep(CallStep):
    def applied(self, declared: DeclaredType, typing: DeclaredReceiverTyping) -> DeclaredType:
        return declared.awaited_called(typing, self.name)


@dataclass(frozen=True)
class ElementStep(ReceiverStep):
    """Iterating the value: `for x in E` binds an element of E."""

    def applied(self, declared: DeclaredType, typing: DeclaredReceiverTyping) -> DeclaredType:
        return declared.element(typing)


@dataclass(frozen=True)
class IndexStep(ReceiverStep):
    """`E[k]` with a constant integer k."""

    position: int

    def applied(self, declared: DeclaredType, typing: DeclaredReceiverTyping) -> DeclaredType:
        return declared.indexed(self.position)


@dataclass(frozen=True)
class SubscriptStep(ReceiverStep):
    """`E[k]` with any other key: a collection's element or a mapping's value."""

    def applied(self, declared: DeclaredType, typing: DeclaredReceiverTyping) -> DeclaredType:
        return declared.subscripted(typing)


@dataclass(frozen=True)
class SliceStep(ReceiverStep):
    """`E[i:j]`: a sequence of E's elements."""

    def applied(self, declared: DeclaredType, typing: DeclaredReceiverTyping) -> DeclaredType:
        return declared.sliced(typing)


@dataclass(frozen=True)
class CollectedStep(ReceiverStep):
    """`sorted(E)`, `list(E)`, `tuple(E)`, `set(E)`, `frozenset(E)`, `reversed(E)`,
    `iter(E)`: E's elements, in the class the call constructs."""

    container: ContainerClass

    def applied(self, declared: DeclaredType, typing: DeclaredReceiverTyping) -> DeclaredType:
        return DeclaredCollection(declared.element(typing), self.container)


@dataclass(frozen=True)
class EnumeratedStep(ReceiverStep):
    """`enumerate(E)`: pairs of a count and an element of E."""

    def applied(self, declared: DeclaredType, typing: DeclaredReceiverTyping) -> DeclaredType:
        return DeclaredCollection(
            DeclaredTuple((UndeclaredType("an enumerate count"), declared.element(typing))),
            container_of(enumerate),
        )


@dataclass(frozen=True)
class ReceiverPath:
    """A receiver's root and the steps taken from it, stored without AST."""

    root: ReceiverRoot
    steps: tuple[ReceiverStep, ...] = ()

    def then(self, step: ReceiverStep) -> ReceiverPath:
        return ReceiverPath(self.root, (*self.steps, step))

    def attribute(self, name: str) -> ReceiverPath:
        return self.root.attribute_of(self, name)

    def method_call(self, name: str) -> ReceiverPath:
        return self.root.method_call_of(self, name)

    def awaited_method_call(self, name: str) -> ReceiverPath:
        return self.root.awaited_method_call_of(self, name)

    def awaited_call(self) -> ReceiverPath:
        return self.root.awaited_call_of(self)

    def call(
        self,
        builder: ReceiverPathBuilder,
        arguments: Sequence[ast.expr],
        pending: Pending,
    ) -> ReceiverPath:
        return self.root.call_of(self, builder, arguments, pending)

    def declared(self, typing: DeclaredReceiverTyping) -> DeclaredType:
        declared = self.root.declared(typing)
        for step in self.steps:
            declared = step.applied(declared, typing)
        return declared

    def qualified_reference(self, typing: DeclaredReceiverTyping) -> str:
        return "" if self.steps else self.root.qualified_reference(typing)

    def reference_name(self) -> str:
        return "" if self.steps else self.root.reference_name()

    def reference_visible_from(self, module: str, uncertain: frozenset[str]) -> bool:
        return not self.steps and self.root.reference_visible_from(module, uncertain)

    def carried_paths(self) -> tuple[ReceiverPath, ...]:
        """Keep concrete container components when heterogeneous joins are unknown."""
        return tuple(
            value
            for branch in self.branch_paths_with()
            for value in branch.root.carried_paths(branch)
        )

    def branch_paths_with(
        self, trailing_steps: tuple[ReceiverStep, ...] = ()
    ) -> tuple[ReceiverPath, ...]:
        """Linearized concrete receiver paths combining this path with `trailing_steps`."""
        return self.root.branch_paths((*self.steps, *trailing_steps))


def unresolved(reason: str) -> ReceiverPath:
    return ReceiverPath(UnresolvedRoot(reason))


# --- building paths from a module ------------------------------------------------------


Pending = frozenset[tuple[int, str]]
PathThunk = Callable[[], ReceiverPath]
TUPLE_CONTAINER = container_of(tuple)
DICT_CONTAINER = container_of(dict)
DISPLAY_CLASSES: Mapping[type[ast.expr], type] = {
    ast.List: list,
    ast.ListComp: list,
    ast.Set: set,
    ast.SetComp: set,
    ast.Tuple: tuple,
    ast.GeneratorExp: types.GeneratorType,
}
"""The class each display or comprehension constructs."""
COLLECTING_BUILTINS = frozenset(
    ("sorted", "list", "tuple", "set", "frozenset", "reversed")
)
ENUMERATE_BUILTIN = "enumerate"
ELEMENT_BUILTINS = frozenset(("next",))
CAST_FUNCTIONS = frozenset(("typing.cast", "typing_extensions.cast"))
TYPED_DECODE_METHODS = frozenset(
    (
        "agent_comms.nominal.field_codec.FieldCodec.decode",
        "agent_comms.nominal.FieldCodec.decode",
    )
)


class _FunctionScopeFactsCollector(ShallowAstNodeProbe):
    """Index function-local bound names, binding nodes, and global/nonlocal names in one pass."""

    def __init__(self) -> None:
        self.bound: set[str] = set()
        self.globals_nonlocals: set[str] = set()
        self.binding_lists: dict[str, list[ast.AST]] = {}

    def _index(self, name: str, node: ast.AST) -> None:
        bucket = self.binding_lists.get(name)
        if bucket is None:
            self.binding_lists[name] = [node]
        else:
            bucket.append(node)

    def _index_targets(self, targets: Sequence[ast.expr], node: ast.AST) -> None:
        for name in _target_names(targets):
            self._index(name, node)

    def _record_named(self, name: str | None, node: ast.AST) -> None:
        if name:
            self.bound.add(name)
            self._index(name, node)

    def visit_Name(self, node: ast.Name) -> None:
        probe = _StoreOrDelContextProbe()
        probe.visit(node.ctx)
        if probe.is_binding:
            self.bound.add(node.id)

    def visit_Assign(self, node: ast.Assign) -> None:
        self._index_targets(node.targets, node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        self._index_targets((node.target,), node)

    def visit_NamedExpr(self, node: ast.NamedExpr) -> None:
        self._index_targets((node.target,), node)

    def visit_For(self, node: ast.For) -> None:
        self._index_targets((node.target,), node)

    def visit_AsyncFor(self, node: ast.AsyncFor) -> None:
        self._index_targets((node.target,), node)

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        self._index_targets((node.target,), node)

    def visit_withitem(self, node: ast.withitem) -> None:
        target = node.optional_vars
        if target:
            self._index_targets((target,), node)

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
        self._record_named(node.name, node)

    def _record_import(self, node: ast.Import | ast.ImportFrom) -> None:
        for name in ImportBoundNameProjection(node).names():
            self._record_named(name, node)

    def visit_Import(self, node: ast.Import) -> None:
        self._record_import(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        self._record_import(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._record_named(node.name, node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._record_named(node.name, node)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._record_named(node.name, node)

    def visit_Delete(self, node: ast.Delete) -> None:
        self._index_targets(node.targets, node)

    def visit_MatchAs(self, node: ast.MatchAs) -> None:
        self._record_named(node.name, node)

    def visit_MatchStar(self, node: ast.MatchStar) -> None:
        self._record_named(node.name, node)

    def visit_MatchMapping(self, node: ast.MatchMapping) -> None:
        self._record_named(node.rest, node)

    def visit_Global(self, node: ast.Global) -> None:
        self.globals_nonlocals.update(node.names)

    def visit_Nonlocal(self, node: ast.Nonlocal) -> None:
        self.globals_nonlocals.update(node.names)


class _StoreOrDelContextProbe(ShallowAstNodeProbe):
    """True when an expression context is `ast.Store` or `ast.Del`."""

    def __init__(self) -> None:
        self.is_binding = False

    def visit_Store(self, node: ast.Store) -> None:
        del node
        self.is_binding = True

    def visit_Del(self, node: ast.Del) -> None:
        del node
        self.is_binding = True


class AssignmentScopeReference(ForeignAdapter):
    """The assignment contract of one foreign lexical scope."""

    __registry_key__ = "adapts"

    @classmethod
    def decoded(cls, node: object) -> Self:
        return cast(Self, super().decoded(node))

    def admits_local_target(self, builder: ReceiverPathBuilder, reference: ExpressionReference) -> bool:
        return False


class FunctionAssignmentScope(AssignmentScopeReference):
    adapts: ClassVar[type[ast.AST]] = ast.FunctionDef
    node: FunctionNode

    def admits_local_target(self, builder: ReceiverPathBuilder, reference: ExpressionReference) -> bool:
        _bindings, _bound, external, _parameters = builder._function_scope_facts(self.node)
        return reference.binds_in_local_scope(external)


class AsyncFunctionAssignmentScope(FunctionAssignmentScope):
    adapts = ast.AsyncFunctionDef


class LambdaAssignmentScope(AssignmentScopeReference):
    adapts = ast.Lambda

    def admits_local_target(self, builder: ReceiverPathBuilder, reference: ExpressionReference) -> bool:
        return reference.binds_in_local_scope(frozenset())


class ExternalAssignmentScope(AssignmentScopeReference):
    adapts = object


@dataclass
class ReceiverPathBuilder:
    """Builds receiver paths for the expressions of one module.

    A local is typed by its bindings in its own scope: a parameter's
    annotation (a method's first parameter is its class), an assignment's
    value, an annotated assignment's annotation, a loop or comprehension
    target's iterable element, destructured by position. A local bound more
    than once is declared only when every binding declares the same type;
    any binding this typing cannot read (augmented assignment, `with`,
    `except`, a match capture, an import, a nested definition, `del`,
    `global`/`nonlocal`) leaves it unresolved, with the reason.
    """

    module_name: str
    module: ast.Module
    aliases: Mapping[str, str]
    parents: AstParentIndex
    _bindings: dict[tuple[int, str], ReceiverPath] = field(default_factory=dict)
    _active_cycle_keys: set[tuple[int, str]] = field(default_factory=set)
    _function_scopes: dict[
        int,
        tuple[
            dict[str, tuple[ast.AST, ...]],
            frozenset[str],
            frozenset[str],
            frozenset[str],
        ],
    ] = field(default_factory=dict)
    _loop_bound_names: dict[int, frozenset[str]] = field(default_factory=dict)

    def _function_scope_facts(
        self, function: FunctionNode
    ) -> tuple[
        dict[str, tuple[ast.AST, ...]],
        frozenset[str],
        frozenset[str],
        frozenset[str],
    ]:
        key = id(function)
        cached = self._function_scopes.get(key)
        if cached is not None:
            return cached
        collector = _FunctionScopeFactsCollector()
        for node in _own_nodes(function):
            collector.visit(node)
        bindings_by_name = {
            name: tuple(nodes) for name, nodes in collector.binding_lists.items()
        }
        facts = (
            bindings_by_name,
            frozenset(collector.bound),
            frozenset(collector.globals_nonlocals),
            _parameter_names(function.args),
        )
        self._function_scopes[key] = facts
        return facts

    @cached_property
    def module_names(self) -> frozenset[str]:
        """Names the module binds at top level: defs, classes, assignments, imports."""

        names: set[str] = set(self.aliases)
        for statement in self.module.body:
            match statement:
                case ast.FunctionDef(name=name) | ast.AsyncFunctionDef(
                    name=name
                ) | ast.ClassDef(name=name):
                    names.add(name)
                case ast.Assign(targets=targets):
                    names.update(_target_names(targets))
                case ast.AnnAssign(target=ast.Name(id=name)):
                    names.add(name)
        return frozenset(names)

    @cached_property
    def class_qualnames(self) -> dict[int, str]:
        """Each class statement's dotted qualname within the module."""

        found: dict[int, str] = {}

        def walk(node: ast.AST, prefix: str) -> None:
            for child in ast.iter_child_nodes(node):
                match child:
                    case ast.ClassDef(name=name):
                        found[id(child)] = f"{prefix}{name}"
                        walk(child, f"{prefix}{name}.")
                    case ast.FunctionDef(name=name) | ast.AsyncFunctionDef(name=name):
                        walk(child, f"{prefix}{name}.<locals>.")
                    case _:
                        walk(child, prefix)

        walk(self.module, "")
        return found

    # expressions -------------------------------------------------------------

    def path_of(self, expression: ast.expr) -> ReceiverPath:
        if expression not in self.parents:
            return unresolved(f"`{ast.unparse(expression)}` is not in this module's tree")
        return self._path(expression, frozenset())

    def _path(self, expression: ast.expr, pending: Pending) -> ReceiverPath:
        reference = ExpressionReference.decoded(expression)
        mapping_items = reference.mapping_items
        if mapping_items is not None:
            return ReceiverPath(MappingItemsRoot(tuple(self._path(item, pending) for item in mapping_items)))
        if selected_values := reference.selected_values:
            return ReceiverPath(UnionRoot(tuple(self._path(value, pending) for value in selected_values)))
        match expression:
            case ast.Name(id=name):
                return self._name(expression, name, pending)
            case ast.Attribute(value=value, attr=attribute):
                return self._path(value, pending).attribute(attribute)
            case ast.Call(func=ast.Attribute(value=value, attr=method), args=arguments):
                if (
                    arguments
                    and (callee := _reference_parts(expression.func))
                    and self._qualified_reference(callee) in TYPED_DECODE_METHODS
                ):
                    return ReceiverPath(
                        AnnotatedRoot(self.module_name, ast.unparse(arguments[0]))
                    )
                return self._path(value, pending).method_call(method)
            case ast.Call(func=func, args=arguments):
                return self._path(func, pending).call(self, arguments, pending)
            case ast.Await(value=ast.Call(func=ast.Attribute(value=value, attr=method))):
                return self._path(value, pending).awaited_method_call(method)
            case ast.Await(value=ast.Call(func=func)):
                return self._path(func, pending).awaited_call()
            case ast.Subscript(value=value, slice=key):
                base = self._path(value, pending)
                match key:
                    case ast.Constant(value=bool()):
                        return base.then(SubscriptStep())
                    case ast.Constant(value=int() as position):
                        return base.then(IndexStep(position))
                    case ast.UnaryOp(
                        op=ast.USub(), operand=ast.Constant(value=int() as position)
                    ):
                        return base.then(IndexStep(-position))
                    case ast.Slice():
                        return base.then(SliceStep())
                return base.then(SubscriptStep())
            case ast.Constant(value=None):
                return ReceiverPath(NoneRoot())
            case ast.Constant(value=value):
                return ReceiverPath(LiteralRoot(f"builtins.{type(value).__name__}"))
            case ast.JoinedStr():
                return ReceiverPath(LiteralRoot("builtins.str"))
            case ast.DictComp(key=key, value=value):
                return ReceiverPath(
                    MappingDisplayRoot(self._path(key, pending), self._path(value, pending))
                )
            case ast.IfExp(body=body, orelse=orelse):
                left = self._path(body, pending)
                right = self._path(orelse, pending)
                return left if left == right else ReceiverPath(UnionRoot((left, right)))
            case ast.Tuple(elts=items) if not any(
                isinstance(item, ast.Starred) for item in items
            ):
                return ReceiverPath(
                    TupleDisplayRoot(tuple(self._path(item, pending) for item in items))
                )
            case ast.List(elts=items) | ast.Set(elts=items) | ast.Tuple(elts=items) if items:
                return ReceiverPath(
                    CollectionDisplayRoot(
                        tuple(self._display_element(item, pending) for item in items),
                        container_of(DISPLAY_CLASSES[type(expression)]),
                    )
                )
            case ast.ListComp(elt=element) | ast.SetComp(elt=element) | ast.GeneratorExp(
                elt=element
            ):
                return ReceiverPath(
                    CollectionDisplayRoot(
                        (self._path(element, pending),),
                        container_of(DISPLAY_CLASSES[type(expression)]),
                    )
                )
        return unresolved(
            f"`{ast.unparse(expression)}` is a {type(expression).__name__} expression"
        )

    def _qualified_reference(self, parts: tuple[str, ...]) -> str:
        head, *rest = parts
        target = self.aliases.get(head)
        if target is None:
            return ".".join(parts)
        return ".".join((target, *rest))

    def _display_element(self, item: ast.expr, pending: Pending) -> ReceiverPath:
        """A display item's element type: a starred iterable contributes its elements."""

        match item:
            case ast.Starred(value=iterable):
                return self._path(iterable, pending).then(ElementStep())
        return self._path(item, pending)

    def module_call(
        self,
        parts: tuple[str, ...],
        arguments: Sequence[ast.expr],
        pending: Pending,
    ) -> ReceiverPath:
        """A call of a module-level or builtin name."""

        if len(parts) != 1:
            return ReceiverPath(CalledReferenceRoot(self.module_name, parts))
        (name,) = parts
        if name not in self.module_names and name in COLLECTING_BUILTINS:
            if len(arguments) != 1:
                return unresolved(f"`{name}(...)` takes no single iterable")
            return self._path(arguments[0], pending).then(
                CollectedStep(container_of(vars(builtins)[name]))
            )
        if name not in self.module_names and name in ELEMENT_BUILTINS:
            match arguments:
                case [iterable] | [iterable, ast.Constant(value=None)]:
                    return self._path(iterable, pending).then(ElementStep())
            return unresolved(f"`{name}(...)` has a default of another type")
        if name not in self.module_names and name == "iter" and len(arguments) == 1:
            return self._path(arguments[0], pending).then(
                CollectedStep(container_of(vars(builtins)[name]))
            )
        if name not in self.module_names and name == ENUMERATE_BUILTIN:
            if not arguments:
                return unresolved("`enumerate()` has no iterable")
            return self._path(arguments[0], pending).then(EnumeratedStep())
        if self.aliases.get(name) in CAST_FUNCTIONS and len(arguments) == 2:
            return ReceiverPath(
                CastRoot(
                    self.module_name,
                    ast.unparse(arguments[0]),
                    self._path(arguments[1], pending),
                )
            )
        return ReceiverPath(CalledReferenceRoot(self.module_name, parts))

    # names -----------------------------------------------------------------

    def scopes(self, node: ast.AST) -> Iterator[ast.AST]:
        """The scopes `node` is evaluated in, innermost first, ending at the module.

        A comprehension's first iterable, a def's decorators, defaults and
        annotations, and a class's bases are evaluated in the enclosing scope;
        a class body is no scope for the functions inside it.
        """

        trail: list[ast.AST] = [node]
        current = self.parents.get(node)
        for _depth in range(len(self.parents) + 1):
            if current is None:
                break
            child = trail[-1]
            match current:
                case ast.ListComp() | ast.SetComp() | ast.DictComp() | ast.GeneratorExp():
                    first = current.generators[0]
                    grandchild = trail[-2] if len(trail) > 1 else child
                    if not (child is first and grandchild is first.iter):
                        yield current
                case ast.Lambda(body=body) if child is body:
                    yield current
                case ast.FunctionDef(body=body) | ast.AsyncFunctionDef(body=body) if any(
                    statement is child for statement in body
                ):
                    yield current
                case ast.ClassDef(body=body) if any(statement is child for statement in body):
                    yield current
            trail.append(current)
            current = self.parents.get(current)
        yield self.module

    def assignment_targets_are_local(self, targets: Sequence[ast.expr]) -> bool:
        """Prove storage remains in the executing function's own bindings."""
        return all(
            AssignmentScopeReference.decoded(next(self.scopes(target))).admits_local_target(
                self, ExpressionReference.decoded(target),
            )
            for target in targets
        )

    def _name(self, node: ast.Name, name: str, pending: Pending) -> ReceiverPath:
        for scope in self.scopes(node):
            match scope:
                case ast.Module():
                    return ReceiverPath(ReferenceRoot(self.module_name, (name,)))
                case ast.Lambda(args=arguments):
                    if name in _parameter_names(arguments):
                        return unresolved(f"`{name}` is a lambda parameter")
                case ast.ListComp() | ast.SetComp() | ast.DictComp() | ast.GeneratorExp():
                    for generator in scope.generators:
                        found = self._target_path(
                            generator.target,
                            name,
                            _element_thunk(self, generator.iter, pending),
                        )
                        if found:
                            return found[0]
                case ast.FunctionDef() | ast.AsyncFunctionDef():
                    _nodes, bound_names, globals_nonlocals, param_names = (
                        self._function_scope_facts(scope)
                    )
                    if name in globals_nonlocals:
                        return unresolved(f"`{name}` is declared global or nonlocal")
                    if name in param_names or name in bound_names:
                        loop_path = self._enclosing_loop_binding(
                            scope, node, name, pending
                        )
                        if loop_path is not None:
                            return loop_path
                        return self._function_binding(scope, name, pending)
        return unresolved(f"`{name}` is bound by no scope")

    def _enclosing_loop_binding(
        self,
        function: FunctionNode,
        node: ast.AST,
        name: str,
        pending: Pending,
    ) -> ReceiverPath | None:
        """If `node` is evaluated directly inside a `for`/`async for` body in
        `function` whose target binds `name` and whose body never rebinds or
        deletes `name`, resolve `name` to that loop's target path rather than
        merging unrelated sibling loops."""

        child = node
        current = self.parents.get(node)
        for _depth in range(len(self.parents) + 1):
            if current is None or current is function:
                return None
            if isinstance(
                current,
                (
                    ast.FunctionDef,
                    ast.AsyncFunctionDef,
                    ast.ClassDef,
                    ast.Lambda,
                    ast.GeneratorExp,
                ),
            ):
                return None
            if isinstance(current, (ast.For, ast.AsyncFor)) and any(
                statement is child for statement in current.body
            ):
                if name in _target_names([current.target]):
                    if name in self._loop_bound_names_for(current):
                        return None
                    key = (id(current), name)
                    if key in pending:
                        return None
                    found = self._target_path(
                        current.target,
                        name,
                        _element_thunk(self, current.iter, pending | {key}),
                    )
                    if found:
                        return found[0]
                    return None
            child = current
            current = self.parents.get(current)
        return None

    def _loop_bound_names_for(
        self, loop: ast.For | ast.AsyncFor
    ) -> frozenset[str]:
        """All names bound or deleted directly inside `loop.body` (excluding nested scopes),
        cached once per loop node."""

        key = id(loop)
        cached = self._loop_bound_names.get(key)
        if cached is not None:
            return cached
        bound_names: set[str] = set()
        stack: list[ast.AST] = list(loop.body)
        while stack:
            item = stack.pop()
            item_type = type(item)
            if item_type is ast.Name:
                ctx_type = type(item.ctx)  # type: ignore[attr-defined]
                if ctx_type is ast.Store or ctx_type is ast.Del:
                    bound_names.add(item.id)  # type: ignore[attr-defined]
                continue
            if item_type is ast.FunctionDef or item_type is ast.AsyncFunctionDef or item_type is ast.ClassDef:
                bound_names.add(item.name)  # type: ignore[attr-defined]
                continue
            if (
                item_type is ast.Lambda
                or item_type is ast.ListComp
                or item_type is ast.SetComp
                or item_type is ast.DictComp
                or item_type is ast.GeneratorExp
            ):
                continue
            if item_type is ast.ExceptHandler:
                eh_name = item.name  # type: ignore[attr-defined]
                if isinstance(eh_name, str):
                    bound_names.add(eh_name)
            elif item_type is ast.Import or item_type is ast.ImportFrom:
                bound_names.update(ImportBoundNameProjection(item).names())  # type: ignore[arg-type]
                continue
            elif item_type is ast.MatchAs or item_type is ast.MatchStar:
                m_name = item.name  # type: ignore[attr-defined]
                if isinstance(m_name, str):
                    bound_names.add(m_name)
            elif item_type is ast.MatchMapping:
                m_rest = item.rest  # type: ignore[attr-defined]
                if isinstance(m_rest, str):
                    bound_names.add(m_rest)
            node_dict = item.__dict__
            for field_name in item_type._fields:
                child = node_dict.get(field_name)
                if isinstance(child, list):
                    for sub in child:
                        if isinstance(sub, ast.AST):
                            stack.append(sub)
                elif isinstance(child, ast.AST):
                    stack.append(child)
        result = frozenset(bound_names)
        self._loop_bound_names[key] = result
        return result

    def _function_binding(
        self, function: FunctionNode, name: str, pending: Pending
    ) -> ReceiverPath:
        key = (id(function), name)
        if key in pending:
            self._active_cycle_keys.add(key)
            return unresolved(f"`{name}` is rebound from its own value")
        if key in self._bindings:
            return self._bindings[key]
        inner = pending | {key}
        binding_nodes = self._function_scope_facts(function)[0].get(name, ())
        saved_cycles = self._active_cycle_keys
        local_cycles: set[tuple[int, str]] = set()
        self._active_cycle_keys = local_cycles
        try:
            paths = [
                *self._parameter_paths(function, name),
                *(
                    path
                    for node in binding_nodes
                    for path in self._binding_paths(function, node, name, inner)
                ),
            ]
        finally:
            self._active_cycle_keys = saved_cycles
        unique_paths = tuple(dict.fromkeys(paths))
        match unique_paths:
            case ():
                path = unresolved(f"`{name}` has no binding this typing reads")
            case (only,):
                path = only
            case _:
                path = ReceiverPath(AgreeingRoot(name, unique_paths))
        local_cycles.discard(key)
        if not local_cycles:
            self._bindings[key] = path
        else:
            saved_cycles.update(local_cycles)
        return path

    def _parameter_paths(self, function: FunctionNode, name: str) -> list[ReceiverPath]:
        arguments = function.args
        placement = self._placement(function)
        for index, parameter in enumerate(
            (*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs)
        ):
            if parameter.arg != name:
                continue
            if index == 0:
                for own in placement.first_parameter(function):
                    return [own]
            return [
                self._annotated(function, annotation)
                for annotation in declared_annotations(parameter)
            ] or [placement.unannotated_parameter(function, index, name)]
        if any(parameter.arg == name for parameter in variadic_parameters(arguments)):
            return [unresolved(f"`{name}` collects variadic arguments")]
        return []

    def _annotated(self, function: FunctionNode, annotation: ast.expr) -> ReceiverPath:
        return ReceiverPath(
            self._placement(function).annotated(self.module_name, ast.unparse(annotation))
        )

    def _placement(self, function: FunctionNode) -> FunctionPlacement:
        match self.parents.get(function):
            case ast.ClassDef() as owner:
                return MethodPlacement(
                    f"{self.module_name}.{self.class_qualnames[id(owner)]}"
                )
        return FreeFunctionPlacement()

    def _binding_paths(
        self, function: FunctionNode, node: ast.AST, name: str, pending: Pending
    ) -> Iterator[ReceiverPath]:
        match node:
            case ast.Assign(targets=targets, value=value):
                for target in targets:
                    yield from self._target_path(
                        target, name, _value_thunk(self, value, pending)
                    )
            case ast.AnnAssign(target=ast.Name(id=bound), annotation=annotation) if (
                bound == name
            ):
                yield self._annotated(function, annotation)
            case ast.NamedExpr(target=ast.Name(id=bound), value=value) if bound == name:
                yield self._path(value, pending)
            case ast.For(target=target, iter=iterable) | ast.AsyncFor(
                target=target, iter=iterable
            ):
                yield from self._target_path(
                    target, name, _element_thunk(self, iterable, pending)
                )
            case ast.AugAssign(target=ast.Name(id=bound)) if bound == name:
                yield unresolved(f"`{name}` is rebound by augmented assignment")
            case ast.withitem(optional_vars=ast.expr() as target) if name in _target_names(
                [target]
            ):
                yield unresolved(f"`{name}` is bound by a `with` statement")
            case ast.ExceptHandler(name=str() as bound) if bound == name:
                yield unresolved(f"`{name}` is bound by an `except` clause")
            case ast.Import() | ast.ImportFrom() if name in ImportBoundNameProjection(
                node
            ).names():
                yield unresolved(f"`{name}` is bound by an import")
            case ast.FunctionDef(name=bound) | ast.AsyncFunctionDef(
                name=bound
            ) | ast.ClassDef(name=bound) if bound == name:
                yield unresolved(f"`{name}` is bound by a nested definition")
            case ast.Delete(targets=targets) if name in _target_names(targets):
                yield unresolved(f"`{name}` is deleted in its function")
            case ast.MatchAs(name=str() as bound) | ast.MatchStar(
                name=str() as bound
            ) if bound == name:
                yield unresolved(f"`{name}` is bound by a match pattern")
            case ast.MatchMapping(rest=str() as bound) if bound == name:
                yield unresolved(f"`{name}` is bound by a match pattern")

    def _target_path(
        self, target: ast.expr, name: str, value: PathThunk
    ) -> list[ReceiverPath]:
        """The path a binding target gives `name`, through tuple destructuring."""

        match target:
            case ast.Name(id=bound):
                return [value()] if bound == name else []
            case ast.Tuple(elts=items) | ast.List(elts=items):
                for index, item in enumerate(items):
                    match item:
                        case ast.Starred(value=starred):
                            if name in _target_names([starred]):
                                return [unresolved(f"`{name}` is a starred target")]
                            continue
                    found = self._target_path(item, name, _index_thunk(value, index))
                    if found and any(isinstance(other, ast.Starred) for other in items[:index]):
                        return [unresolved(f"`{name}` follows a starred target")]
                    if found:
                        return found
        return []


class FunctionPlacement(ABC):
    """Where a function is defined: what its first parameter and `Self` are."""

    @abstractmethod
    def first_parameter(self, function: FunctionNode) -> Iterator[ReceiverPath]:
        """The first parameter's path when the placement fixes it, else nothing."""
        raise NotImplementedError

    @abstractmethod
    def annotated(self, module_name: str, annotation: str) -> ReceiverRoot:
        raise NotImplementedError

    @abstractmethod
    def unannotated_parameter(
        self, function: FunctionNode, index: int, name: str
    ) -> ReceiverPath:
        raise NotImplementedError


@dataclass(frozen=True)
class MethodPlacement(FunctionPlacement):
    """A def in a class body: its first parameter is the instance, or the class for a classmethod."""

    class_symbol: str

    def first_parameter(self, function: FunctionNode) -> Iterator[ReceiverPath]:
        decorators = {_decorator_name(decorator) for decorator in function.decorator_list}
        if "staticmethod" in decorators:
            return
        if "classmethod" in decorators:
            yield ReceiverPath(OwnClassRoot(self.class_symbol))
            return
        yield ReceiverPath(OwnInstanceRoot(self.class_symbol))

    def annotated(self, module_name: str, annotation: str) -> ReceiverRoot:
        return MethodAnnotatedRoot(module_name, annotation, self.class_symbol)

    def unannotated_parameter(
        self, function: FunctionNode, index: int, name: str
    ) -> ReceiverPath:
        return ReceiverPath(
            InheritedParameterRoot(self.class_symbol, function.name, index, name)
        )


class FreeFunctionPlacement(FunctionPlacement):
    """A def outside a class body: no parameter is fixed and `Self` names nothing."""

    def first_parameter(self, function: FunctionNode) -> Iterator[ReceiverPath]:
        return iter(())

    def annotated(self, module_name: str, annotation: str) -> ReceiverRoot:
        return AnnotatedRoot(module_name, annotation)

    def unannotated_parameter(
        self, function: FunctionNode, index: int, name: str
    ) -> ReceiverPath:
        del function, index
        return unresolved(f"`{name}` declares no annotation")


def _value_thunk(
    builder: ReceiverPathBuilder, value: ast.expr, pending: Pending
) -> PathThunk:
    return lambda: builder._path(value, pending)


def _element_thunk(
    builder: ReceiverPathBuilder, iterable: ast.expr, pending: Pending
) -> PathThunk:
    return lambda: builder._path(iterable, pending).then(ElementStep())


def _index_thunk(value: PathThunk, index: int) -> PathThunk:
    return lambda: value().then(IndexStep(index))


def _parameter_names(arguments: ast.arguments) -> frozenset[str]:
    return frozenset(
        parameter.arg
        for parameter in (
            *arguments.posonlyargs,
            *arguments.args,
            *arguments.kwonlyargs,
            *variadic_parameters(arguments),
        )
    )


def _own_nodes(function: FunctionNode) -> Iterator[ast.AST]:
    """Nodes of a function's own scope: not inside nested defs, classes, lambdas or
    comprehensions, except a comprehension's first iterable and its walruses, which
    belong to the function."""

    stack: list[ast.AST] = list(function.body)
    while stack:
        node = stack.pop()
        yield node
        node_type = type(node)
        if (
            node_type is ast.FunctionDef
            or node_type is ast.AsyncFunctionDef
            or node_type is ast.ClassDef
        ):
            stack.extend(node.decorator_list)  # type: ignore[attr-defined]
        elif node_type is ast.Lambda:
            pass
        elif (
            node_type is ast.ListComp
            or node_type is ast.SetComp
            or node_type is ast.DictComp
            or node_type is ast.GeneratorExp
        ):
            stack.extend(
                walrus for walrus in ast.walk(node) if isinstance(walrus, ast.NamedExpr)
            )
            stack.append(node.generators[0].iter)  # type: ignore[attr-defined]
        else:
            node_dict = node.__dict__
            for field_name in node_type._fields:
                child = node_dict.get(field_name)
                if isinstance(child, list):
                    for sub in child:
                        if isinstance(sub, ast.AST):
                            stack.append(sub)
                elif isinstance(child, ast.AST):
                    stack.append(child)


def _target_names(targets: Sequence[ast.expr]) -> frozenset[str]:
    return frozenset(
        node.id
        for target in targets
        for node in ast.walk(target)
        if isinstance(node, ast.Name)
    )


def _decorator_name(decorator: ast.expr) -> str:
    match decorator:
        case ast.Name(id=name):
            return name
        case ast.Attribute(attr=name):
            return name
        case ast.Call(func=func):
            return _decorator_name(func)
    return ast.unparse(decorator)


__all__ = (
    "AgreeingRoot",
    "AnnotatedRoot",
    "AttributeStep",
    "CallStep",
    "CalledReferenceRoot",
    "CastRoot",
    "DeclaredClassObject",
    "DeclaredCollection",
    "DeclaredInstance",
    "DeclaredMapping",
    "DeclaredNone",
    "DeclaredReceiverTyping",
    "DeclaredTuple",
    "DeclaredType",
    "ReceiverPath",
    "ReceiverPathBuilder",
    "ReferenceRoot",
    "UndeclaredType",
    "UnionRoot",
)
