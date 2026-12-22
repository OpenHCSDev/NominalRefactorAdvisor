from __future__ import annotations
from nominal_refactor_advisor.class_families.declarative import declare_member, declare_record
import builtins
import itertools
from abc import ABC, ABCMeta, abstractmethod
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from functools import cache
from typing import Generic, TYPE_CHECKING, TypeVar, cast
from nominal_refactor_advisor.native_declarations import QualifiedDeclaration
from nominal_refactor_advisor.descriptor_algebra import AliasProperty, ConstantProperty
from nominal_refactor_advisor.taxonomy import AttributedStrEnum
if TYPE_CHECKING:
    from nominal_refactor_advisor.class_index import CompactIndexedClass

class NativeMroBase(AttributedStrEnum):
    OBJECT = ('builtins.object', object)
    ABSTRACT_ROOT = ('abc.ABC', ABC)
    python_type: type
    @classmethod
    def for_qualified_name(cls, qualified_name: str) -> NativeMroBase | None: return _NATIVE_MRO_BASE_BY_NAME.get(qualified_name)
    @classmethod
    def for_python_type(cls, python_type: type) -> NativeMroBase | None: return next((member for member in cls if python_type is member.python_type), None)

def _pure_builtin_types() -> tuple[type, ...]: return tuple({value: None for value in vars(builtins).values() if isinstance(value, type) and value is not object and (value.__module__ == 'builtins') and (type(value) is type) and all((ancestor.__module__ == 'builtins' and type(ancestor) is type for ancestor in value.__mro__))})
NAMESPACE_READ_NATIVES: tuple[type, ...] = (Generic, *_pure_builtin_types())
"Natively implemented terminal bases with no `.py` source to read: each one's\nown namespace (`vars()`) names every member it binds, and its bases stay inside\n`NAMESPACE_READ_NATIVES` and `object`. `Generic`'s creation hook reads just the\ntype parameters its subclass's `__orig_bases__` name, which a base declaring\nnone leaves as they were."
_NATIVE_MRO_BASE_BY_NAME: dict[str, NativeMroBase] = {**{member.value: member for member in NativeMroBase}, 'object': NativeMroBase.OBJECT}
_NATIVE_MRO_BASE_BY_TYPE: dict[type, NativeMroBase] = {member.python_type: member for member in NativeMroBase}
_NAMESPACE_READ_NATIVE_BY_NAME: dict[str, type] = {**{f'{native.__module__}.{native.__qualname__}': native for native in NAMESPACE_READ_NATIVES}, **{native.__qualname__: native for native in NAMESPACE_READ_NATIVES if builtins.__dict__.get(native.__qualname__) is native}, 'typing.Generic': Generic, '_typing.Generic': Generic, 'typing_extensions.Generic': Generic}
_NATIVE_ROOT_TYPE_BY_NAME: dict[str, type] = {**{name: member.python_type for name, member in _NATIVE_MRO_BASE_BY_NAME.items()}, **_NAMESPACE_READ_NATIVE_BY_NAME}
_GENERIC_ALIAS_NAMES: frozenset[str] = frozenset({'typing.Generic', '_typing.Generic', 'typing_extensions.Generic'})

def namespace_read_native(qualified_name: str) -> type | None: return _NAMESPACE_READ_NATIVE_BY_NAME.get(qualified_name)

@dataclass(frozen=True)
class NativeStandIn:
    entry: type
    names: frozenset[str]
    @staticmethod
    @cache
    def for_qualified_name(qualified_name: str) -> NativeStandIn | None:
        if qualified_name in _GENERIC_ALIAS_NAMES and qualified_name != 'typing.Generic':
            return NativeStandIn.for_qualified_name('typing.Generic')
        if (native := _NAMESPACE_READ_NATIVE_BY_NAME.get(qualified_name)) is None: return None
        stand_in_bases = tuple((base_stand_in.entry for base in native.__bases__ if base is not object and (base_stand_in := NativeStandIn.for_qualified_name(f'{base.__module__}.{base.__qualname__}')) is not None))
        return NativeStandIn(type(qualified_name, stand_in_bases, {}), native_declared_names(native))
    @staticmethod
    def stops(entry: type, member_name: str) -> bool | None: return None if (stand_in := NativeStandIn.for_qualified_name(entry.__name__)) is None or stand_in.entry is not entry else member_name in stand_in.names

def native_root_type(qualified_name: str) -> type | None: return _NATIVE_ROOT_TYPE_BY_NAME.get(qualified_name)

def native_declared_names(native: type) -> frozenset[str]: return frozenset(vars(native)) - frozenset(vars(type('Plain', (), {})))
MroDeclarationT = TypeVar('MroDeclarationT', bound=QualifiedDeclaration)

class DeclarationMroType(ABCMeta, Generic[MroDeclarationT]):
    declaration: MroDeclarationT
    _declarations: tuple[MroDeclarationT, ...]
    def __init__(cls, name: str, bases: tuple[type, ...], namespace: dict[str, object]) -> None:
        super().__init__(name, bases, namespace)
        cls._declarations = tuple((owner.declaration for owner in cls.__mro__ if isinstance(owner, DeclarationMroType)))
    @classmethod
    def from_declaration(cls, declaration: MroDeclarationT, bases: tuple[type, ...]) -> DeclarationMroType[MroDeclarationT]: return cls(declaration.qualified_name, bases, {'declaration': declaration})
    @property
    def declared_mro_entries(self) -> tuple[DeclarationMroType[MroDeclarationT], ...]: return tuple((entry for entry in self.__mro__ if isinstance(entry, DeclarationMroType)))
    @property
    def declared_base_entries(self) -> tuple[DeclarationMroType[MroDeclarationT], ...]: return tuple((entry for entry in self.__mro__[1:] if isinstance(entry, DeclarationMroType)))
    declarations = AliasProperty[tuple[MroDeclarationT, ...]]('_declarations')
    def declarations_before(self, stops: Callable[[type], bool]) -> tuple[MroDeclarationT, ...]: return tuple((owner.declaration for owner in itertools.takewhile(lambda entry: not stops(entry), self.__mro__) if isinstance(owner, DeclarationMroType)))
    def supports_generic_subscript(self, generic_entry: type) -> bool: return generic_entry in self.__mro__ and (not any(('__class_getitem__' in decl.member_binding_names or '__mro_entries__' in decl.member_binding_names for decl in self.declarations)))

@dataclass(frozen=True)
class ClassMroResolution(ABC):
    class_symbol: str
    @property
    @abstractmethod
    def mro_type(self) -> DeclarationMroType[CompactIndexedClass] | None: raise NotImplementedError
    @abstractmethod
    def known_prefix(self, authority: ClassMroAuthority, symbol: str) -> tuple[CompactIndexedClass, ...]: pass
    def append_mro_type_or_failure(self, bases: list[type]) -> ClassMroResolution | None: return self
    def require_mro_type(self) -> DeclarationMroType[CompactIndexedClass]: raise ValueError('Class value lookup requires a closed MRO')

@dataclass(frozen=True)
class ResolvedClassMro(ClassMroResolution):
    declaration_type: DeclarationMroType[CompactIndexedClass]
    mro_type = AliasProperty['DeclarationMroType[CompactIndexedClass]']('declaration_type')
    def known_prefix(self, authority: ClassMroAuthority, symbol: str) -> tuple[CompactIndexedClass, ...]: return self.declaration_type.declarations
    def append_mro_type_or_failure(self, bases: list[type]) -> ClassMroResolution | None:
        bases.append(self.declaration_type)
        return None
    def require_mro_type(self) -> DeclarationMroType[CompactIndexedClass]: return self.declaration_type
OpenClassMro = declare_record('OpenClassMro', _bases=(ClassMroResolution,), namespace={'mro_type': ConstantProperty[None](None), 'known_prefix': lambda self, authority, symbol: authority.single_base_prefix(symbol)})
MissingDeclaration = declare_member('MissingDeclaration', (OpenClassMro,))
UnresolvedBases = declare_member('UnresolvedBases', (OpenClassMro,))
DynamicClassDeclaration = declare_member('DynamicClassDeclaration', (OpenClassMro,))
HierarchyViolation = declare_member('HierarchyViolation', (OpenClassMro,), known_prefix=lambda self, authority, symbol: ())
CyclicHierarchy = declare_member('CyclicHierarchy', (HierarchyViolation,))
InconsistentHierarchy = declare_member('InconsistentHierarchy', (HierarchyViolation,))

class MroBasePolicy(ABC):
    @abstractmethod
    def creation_is_static(self, declaration: CompactIndexedClass) -> bool: raise NotImplementedError
    def creation_may_keep_order(self, declaration: CompactIndexedClass) -> bool: return False
    def creation_keeps_order(self, declaration: CompactIndexedClass, ancestry: tuple[CompactIndexedClass, ...]) -> bool: return False
    def foreign_base(self, qualified_name: str) -> type | None: return native.python_type if (native := NativeMroBase.for_qualified_name(qualified_name)) is not None else None if (stand_in := NativeStandIn.for_qualified_name(qualified_name)) is None else stand_in.entry
    def subscripted_bases_failure(self, declaration: CompactIndexedClass, bases: list[type]) -> DynamicClassDeclaration | None:
        if (generic_entry := (None if (generic_stand_in := NativeStandIn.for_qualified_name('typing.Generic')) is None else generic_stand_in.entry)) is None or not self.is_opaque(generic_entry):
            for pos in declaration.subscripted_base_positions:
                if pos >= len(bases): return DynamicClassDeclaration(declaration.symbol)
                if (sub_base := bases[pos]) is generic_entry: continue
                if generic_entry is None or not (isinstance(sub_base, DeclarationMroType) and sub_base.supports_generic_subscript(generic_entry)): return DynamicClassDeclaration(declaration.symbol)
        return None
    def is_opaque(self, entry: type) -> bool: return False
    def stops_lookup(self, entry: type, member_name: str) -> bool: return self.is_opaque(entry) if (native := NativeStandIn.stops(entry, member_name)) is None else native
RuntimeProofBases = declare_member('RuntimeProofBases', (MroBasePolicy,), creation_is_static=lambda self, declaration: (declaration.mro_bases_are_static or declaration.mro_bases_are_named_or_subscripted) and (not declaration.class_keyword_names) and declaration.class_decorators_are_promotion_safe and (not declaration.has_class_creation_hook))
ProvedCreationBases = declare_record('ProvedCreationBases', [('keeps_order', 'Callable[[CompactIndexedClass, tuple[CompactIndexedClass, ...]], bool]')], _bases=(RuntimeProofBases,), namespace={'creation_may_keep_order': lambda self, declaration: (declaration.mro_bases_are_static or declaration.mro_bases_are_named_or_subscripted) and declaration.class_decorators_are_promotion_safe, 'creation_keeps_order': lambda self, declaration, ancestry: self.keeps_order(declaration, ancestry)})

@dataclass
class DeclaredBases(MroBasePolicy):
    installed: Callable[[str], CompactIndexedClass | None] = lambda qualified_name: None
    _placeholders: dict[str, type] = field(default_factory=dict)
    _installed: dict[str, DeclarationMroType[CompactIndexedClass] | None] = field(default_factory=dict)
    def creation_is_static(self, declaration: CompactIndexedClass) -> bool: return True
    def subscripted_bases_failure(self, declaration: CompactIndexedClass, bases: list[type]) -> DynamicClassDeclaration | None: return None
    def foreign_base(self, qualified_name: str) -> type | None: return super().foreign_base(qualified_name) or self.installed_base(qualified_name) or self._placeholders.setdefault(qualified_name, type(qualified_name, (), {}))
    def installed_base(self, qualified_name: str) -> DeclarationMroType[CompactIndexedClass] | None:
        if qualified_name in self._installed: return self._installed[qualified_name]
        self._installed[qualified_name] = None
        if (declaration := self.installed(qualified_name)) is None or not declaration.base_references_are_complete: return None
        bases = tuple((self.foreign_base(reference.qualified_name) for reference in declaration.base_references))
        if any((self.is_opaque(base) for base in bases if base is not None)) or None in bases: return None
        try: entry = DeclarationMroType.from_declaration(declaration, cast(tuple[type, ...], bases))
        except TypeError: return None
        self._installed[qualified_name] = entry
        return entry
    def is_opaque(self, entry: type) -> bool: return self._placeholders.get(entry.__name__) is entry

@dataclass(frozen=True)
class ClassMroAuthority:
    classes_by_symbol: Mapping[str, CompactIndexedClass]
    bases: MroBasePolicy = field(default_factory=RuntimeProofBases)
    _resolutions: dict[str, ClassMroResolution] = field(default_factory=dict, init=False, repr=False, compare=False)
    _lookup_prefixes: dict[str, tuple[CompactIndexedClass, ...]] = field(default_factory=dict, init=False, repr=False, compare=False)
    def resolve(self, symbol: str) -> ClassMroResolution: return self._resolve(symbol, frozenset())
    def _resolve(self, symbol: str, pending: frozenset[str]) -> ClassMroResolution:
        if symbol in self._resolutions: return self._resolutions[symbol]
        if symbol in pending: return CyclicHierarchy(symbol)
        resolution = self._derive(symbol, pending | {symbol})
        self._resolutions[symbol] = resolution
        return resolution
    def lookup_prefix(self, symbol: str) -> tuple[CompactIndexedClass, ...]:
        if (cached := self._lookup_prefixes.get(symbol)) is not None: return cached
        prefix = self.resolve(symbol).known_prefix(self, symbol)
        self._lookup_prefixes[symbol] = prefix
        return prefix
    def single_base_prefix(self, symbol: str) -> tuple[CompactIndexedClass, ...]:
        prefix = []
        pending = set()
        while symbol not in pending:
            pending.add(symbol)
            if (declaration := self.classes_by_symbol.get(symbol)) is None: break
            prefix.append(declaration)
            if not self.bases.creation_is_static(declaration) or not declaration.base_references_are_complete or declaration.direct_base_count != 1 or (len(declaration.resolved_base_symbols) != 1): break
            symbol = declaration.resolved_base_symbols[0]
        return tuple(prefix)
    def _derive(self, symbol: str, pending: frozenset[str]) -> ClassMroResolution:
        if (declaration := self.classes_by_symbol.get(symbol)) is None: return MissingDeclaration(symbol)
        if not (static := self.bases.creation_is_static(declaration)) and (not self.bases.creation_may_keep_order(declaration)): return DynamicClassDeclaration(symbol)
        native_bases = tuple((None if reference.qualified_name in self.classes_by_symbol else self.bases.foreign_base(reference.qualified_name) for reference in declaration.base_references))
        if (not declaration.base_references_are_complete or len(declaration.resolved_base_symbols) != sum((base is None for base in native_bases))) or declaration.base_bindings.unbound: return UnresolvedBases(symbol)
        source_bases = iter(declaration.resolved_base_symbols)
        bases = []
        for native_base in native_bases:
            if native_base is not None:
                bases.append(native_base)
                continue
            if (failure := self._resolve(next(source_bases), pending).append_mro_type_or_failure(bases)) is not None: return failure
        if (implicit_base_name := declaration.implicit_base_name) is not None:
            if (implicit := self.bases.foreign_base(implicit_base_name)) is None: return UnresolvedBases(symbol)
            bases.append(implicit)
        if declaration.subscripted_base_positions and (subscript_failure := self.bases.subscripted_bases_failure(declaration, bases)) is not None: return subscript_failure
        try: projected = DeclarationMroType.from_declaration(declaration, tuple(bases))
        except TypeError: return InconsistentHierarchy(symbol)
        return DynamicClassDeclaration(symbol) if not static and (not self.bases.creation_keeps_order(declaration, projected.declarations)) else ResolvedClassMro(symbol, projected)
