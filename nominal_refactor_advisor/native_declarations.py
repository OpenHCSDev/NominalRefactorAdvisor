"""Identity and source derived from a native Python declaration."""
from __future__ import annotations
from nominal_refactor_advisor.descriptor_algebra import AliasProperty
import ast
import __future__
import builtins
import contextlib
import functools
import sys
import types
import dataclasses
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from functools import cached_property, lru_cache
import inspect
from textwrap import dedent
from types import FunctionType, ModuleType
from typing import ClassVar, Self, TYPE_CHECKING, TypeAlias, cast, get_args
from nominal_refactor_advisor.case_root import Case
from nominal_refactor_advisor.semantic_match import loaded_concrete_nominal_descendants

class DataclassRuntimeDeclaration(StrEnum):
    DATACLASS = (dataclasses.dataclass, True, False)
    FIELD = (dataclasses.field, False, True)
    declaration: Callable[..., object]
    def __new__(cls, declaration: Callable[..., object], is_dataclass_decorator: bool, is_field_factory: bool) -> Self:
        name = declaration.__name__
        member = str.__new__(cls, name)
        member._value_ = name
        member.declaration = declaration
        member._is_dataclass_decorator = is_dataclass_decorator
        member._is_field_factory = is_field_factory
        return member
    @cached_property
    def native_declaration(self) -> NativeDeclaration: return NativeDeclaration(self.declaration)
    qualified_name = AliasProperty('native_declaration.qualified_name')
    is_dataclass_decorator = AliasProperty('_is_dataclass_decorator')
    is_field_factory = AliasProperty('_is_field_factory')
    def matches(self, qualified_name: str | None) -> bool: return qualified_name == self.qualified_name
    def matches_reference_name(self, reference_name: str | None) -> bool: return reference_name in (self.value, self.qualified_name)
    @classmethod
    def for_qualified_name(cls, qualified_name: str | None) -> Self | None: return next((member for member in cls if member.matches(qualified_name)), None)
    @classmethod
    def for_reference_name(cls, reference_name: str | None) -> Self | None: return next((member for member in cls if member.matches_reference_name(reference_name)), None)
    @classmethod
    def dataclass_decorator_for_name(cls, reference_name: str | None) -> Self | None: return next((member for member in cls if member.is_dataclass_decorator and member.matches_reference_name(reference_name)), None)
if TYPE_CHECKING:
    from nominal_refactor_advisor.captured_reference import CapturedReferenceResolution
NativeScalar: TypeAlias = str | int | bool | None
NativeDictionaryKey: TypeAlias = NativeScalar | type
NativeConstantAtom: TypeAlias = NativeScalar | types.EllipsisType
_NATIVE_SCALAR_TYPES: tuple[type, ...] = tuple(get_args(NativeScalar))
_NATIVE_SCALAR_TYPE_IDS: frozenset[int] = frozenset(map(id, _NATIVE_SCALAR_TYPES))
_NATIVE_CONSTANT_ATOM_TYPES: tuple[type, ...] = tuple(get_args(NativeConstantAtom))
_NATIVE_CONSTANT_ATOM_TYPE_IDS: frozenset[int] = frozenset(map(id, _NATIVE_CONSTANT_ATOM_TYPES))

class NativeConstantContentsABC(ABC):
    __slots__ = ()
    @staticmethod
    def supports_scalar(value: object) -> bool: return id(type(value)) in _NATIVE_SCALAR_TYPE_IDS
    def _native_constant_value(self) -> object: raise ValueError('Native constant contents remain unproved')
    @staticmethod
    def _require_same_constant(left: object, right: object) -> None:
        if (left_type := type(left)) is not type(right): raise ValueError('Native constant types differ')
        if id(left_type) in _NATIVE_CONSTANT_ATOM_TYPE_IDS:
            if left != right: raise ValueError('Native constant contents differ')
            return
        pending = [(left, right)]
        examined: set[tuple[int, int]] = set()
        while pending:
            actual, expected = pending.pop()
            if (pair := (id(actual), id(expected))) in examined: continue
            examined.add(pair)
            if (actual_type := type(actual)) is not type(expected): raise ValueError('Native constant types differ')
            if actual_type is tuple:
                actual_tuple = cast(tuple[object, ...], actual)
                expected_tuple = cast(tuple[object, ...], expected)
                if len(actual_tuple) != len(expected_tuple): raise ValueError('Native constant tuple lengths differ')
                pending.extend(zip(actual_tuple, expected_tuple, strict=True))
                continue
            if id(actual_type) not in _NATIVE_CONSTANT_ATOM_TYPE_IDS: raise ValueError('Native constant requires admitted exact contents')
            if actual != expected: raise ValueError('Native constant contents differ')
    @classmethod
    def supports_constant(cls, value: object) -> bool:
        if id((value_type := type(value))) in _NATIVE_CONSTANT_ATOM_TYPE_IDS: return True
        if value_type is not tuple: return False
        pending: list[object] = list(cast(tuple[object, ...], value))
        examined: set[int] = {id(value)}
        while pending:
            if id((item_type := type((item := pending.pop())))) in _NATIVE_CONSTANT_ATOM_TYPE_IDS: continue
            if item_type is not tuple: return False
            if (item_id := id(item)) in examined: continue
            examined.add(item_id)
            pending.extend(cast(tuple[object, ...], item))
        return True
    def require_constant_contents(self, expected: object) -> None: self._require_same_constant(self._native_constant_value(), expected)
    def require_same_native_constant(self, other: NativeConstantContentsABC) -> None: self.require_constant_contents(other._native_constant_value())

@dataclass(frozen=True, eq=False, slots=True)
class NativeParameterDefault(NativeConstantContentsABC):
    parameter_name: str
    value: object = field(repr=False)
    def _native_constant_value(self) -> object: return self.value
    @classmethod
    def from_function(cls, function: FunctionType) -> tuple[Self, ...]:
        if type(function) is not FunctionType: raise ValueError('Native defaults require an exact function')
        code = function.__code__
        positional_storage = function.__defaults__
        keyword_storage = function.__kwdefaults__
        positional = () if positional_storage is None else tuple.__getitem__(positional_storage, slice(None))
        keyword_items = () if keyword_storage is None else tuple(dict.items(keyword_storage))
        if any((type(name) is not str for name, _ in keyword_items)): raise ValueError('Native keyword default keys require exact string storage')
        names = code.co_varnames[:code.co_argcount]
        keyword_names = frozenset(code.co_varnames[code.co_argcount:code.co_argcount + code.co_kwonlyargcount])
        return tuple((cls(name, value) for name, value in zip(names[max(0, len(names) - len(positional)):], positional[max(0, len(positional) - len(names)):], strict=True))) + tuple((cls(name, value) for name, value in keyword_items if name in keyword_names))

class NativeScalarValueABC(NativeConstantContentsABC):
    __slots__ = ()
    def _native_constant_value(self) -> object: return self.require_native_scalar()
    def _native_scalar_value(self) -> object: raise ValueError('Native scalar contents remain unproved')
    def require_native_scalar(self) -> NativeScalar:
        if not self.supports_scalar((value := self._native_scalar_value())): raise ValueError('Native scalar requires an admitted exact primitive')
        return cast(NativeScalar, value)
    def require_native_text(self) -> str:
        if type((value := self.require_native_scalar())) is not str: raise ValueError('Native text requires an exact Unicode value')
        return cast(str, value)

class QualifiedDeclaration(ABC):
    __slots__ = ()
    @property
    @abstractmethod
    def qualified_name(self) -> str: raise NotImplementedError

class ClassNamespaceDeclaration(QualifiedDeclaration):
    __slots__ = ()
    @property
    @abstractmethod
    def member_binding_names(self) -> frozenset[str]: raise NotImplementedError

@dataclass(frozen=True, eq=False)
class NativeLanguageFeature(QualifiedDeclaration):
    declaration: __future__._Feature
    module: ClassVar[ModuleType] = __future__
    @cached_property
    def export_name(self) -> str:
        namespace = vars(self.module)
        if len((matches := tuple((name for name in self.module.all_feature_names if namespace[name] is self.declaration)))) != 1: raise ValueError('Native language feature has no unique declared export')
        return matches[0]
    @property
    def qualified_name(self) -> str: return f'{self.module.__name__}.{self.export_name}'
    @property
    def import_source(self) -> str: return f'from {self.module.__name__} import {self.export_name}\n'
    def imported_by(self, module: ast.Module) -> bool: return any((isinstance(statement, ast.ImportFrom) and statement.level == 0 and (statement.module == self.module.__name__) and any((alias.name == self.export_name for alias in statement.names)) for statement in module.body))

@dataclass(frozen=True, eq=False)
class NativeDeclaration(QualifiedDeclaration):
    declaration: type | Callable[..., object]
    def __hash__(self) -> int: return id(self.declaration)
    def __eq__(self, other: object) -> bool: return NotImplemented if type(self) is not type(other) else self.declaration is cast(NativeDeclaration, other).declaration
    @property
    def qualified_name(self) -> str:
        if type((module := self.declaration.__module__)) is not str or type((qualname := self.declaration.__qualname__)) is not str: raise ValueError('Native declaration qualification requires exact text')
        return f'{module}.{qualname}'
    @property
    @lru_cache(maxsize=None)
    def node(self) -> ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef:
        try: source = inspect.getsource(self.declaration)
        except (OSError, TypeError) as error: raise ValueError('Native declaration has no inspectable source') from error
        if len((statements := ast.parse(dedent(source)).body)) != 1 or not isinstance(statements[0], (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            raise ValueError('Native source does not identify one declaration')
        return statements[0]
    def source_matches(self, node: ast.AST) -> bool: return ast.dump(self.node, include_attributes=False) == ast.dump(node, include_attributes=False)
    def require_source_matches(self, node: ast.AST) -> None:
        if not self.source_matches(node): raise ValueError(f'Source does not match native declaration {self.qualified_name!r}')

class NativeDeclarationFamily(ABC):
    __slots__ = ()
    native_declarations: ClassVar[tuple[NativeDeclaration, ...]]
    @classmethod
    def admitted_native_declarations(cls) -> tuple[NativeDeclaration, ...]: return tuple((declaration for authority in loaded_concrete_nominal_descendants(cls) for declaration in authority.native_declarations))
    @classmethod
    def select_from_capture(cls, captured: CapturedReferenceResolution) -> type[Self]: return cls.select(captured.require_native(cls.admitted_native_declarations()))
    @classmethod
    def select(cls, native: NativeDeclaration) -> type[Self]:
        matches = tuple((authority for authority in loaded_concrete_nominal_descendants(cls) if native in authority.native_declarations))
        if len((refinements := tuple((authority for authority in matches if not any((authority in other.__mro__[1:] for other in matches)))))) != 1:
            raise ValueError('Native operation has no unique most-specific declaration-owned protocol')
        return refinements[0]

class OwnerIndependentMethodDecorator(NativeDeclarationFamily):
    __slots__ = ()
    @classmethod
    def modules(cls) -> tuple[ModuleType, ...]: return tuple(dict.fromkeys((sys.modules[native.declaration.__module__] for native in cls.admitted_native_declarations())))
    @classmethod
    @abstractmethod
    def require_current_source(cls) -> None: raise NotImplementedError

class OwnerIndependentMethodWrapper(Case, OwnerIndependentMethodDecorator):
    __slots__ = ()
    native_declarations: ClassVar[tuple[NativeDeclaration, ...]] = ()
    manager: ClassVar[str]
    read_attributes: ClassVar[tuple[str, ...]] = ('__module__', '__name__', '__qualname__', '__doc__', '__annotate__', '__type_params__')
    updated_attributes: ClassVar[tuple[str, ...]] = ('__dict__',)
    @classmethod
    def require_current_source(cls) -> None:
        native, = cls.native_declarations
        if type((decorator := native.declaration)) is not FunctionType: raise ValueError('Owner-independent wrapper is not an exact Python function')
        if functools.WRAPPER_ASSIGNMENTS != cls.read_attributes or functools.WRAPPER_UPDATES != cls.updated_attributes or functools.wraps.__defaults__ != (cls.read_attributes, cls.updated_attributes) or (functools.update_wrapper.__defaults__ != (cls.read_attributes, cls.updated_attributes)) or (decorator.__globals__.get('wraps') is not functools.wraps) or (functools.wraps.__globals__.get('partial') is not functools.partial) or (functools.wraps.__globals__.get('update_wrapper') is not functools.update_wrapper):
            raise ValueError('Owner-independent wrapper differs from its claimed functools contract')
        cls._require_decorator_shape(_docless_body(NativeDeclaration(decorator).node))
        _require_wraps_shape(_docless_body(NativeDeclaration(functools.wraps).node))
        node = NativeDeclaration(functools.update_wrapper).node
        for child in ast.walk(node):
            match child:
                case ast.Call(func=ast.Name(id='getattr' | 'setattr')) | ast.Call(func=ast.Attribute(attr='update', value=ast.Call(func=ast.Name(id='getattr')))): continue
                case ast.Call(): raise ValueError('functools.update_wrapper calls outside its claimed contract')
                case ast.Attribute(ctx=ast.Store()) if not (child.attr == '__wrapped__' and isinstance(child.value, ast.Name) and (child.value.id == 'wrapper')):
                    raise ValueError('functools.update_wrapper stores outside its claimed contract')
                case ast.Lambda() | ast.FunctionDef() | ast.AsyncFunctionDef() | ast.Yield() | ast.Await() if child is not node: raise ValueError('functools.update_wrapper has code outside its claimed contract')
    @classmethod
    def _require_decorator_shape(cls, body: tuple[ast.stmt, ...]) -> None:
        match body:
            case [ast.FunctionDef(name=helper, decorator_list=[ast.Call(func=ast.Name(id='wraps'), args=[ast.Name(id=wrapped)], keywords=[])], args=ast.arguments(posonlyargs=[], args=[], kwonlyargs=[], defaults=[], kw_defaults=[], vararg=ast.arg(arg=positional, annotation=None), kwarg=ast.arg(arg=keyword, annotation=None)), returns=None, type_params=[], body=[ast.Return(value=ast.Call(func=ast.Name(id=manager), args=[ast.Name(id=called), ast.Name(id=passed_positional), ast.Name(id=passed_keyword)], keywords=[]))]), ast.Return(value=ast.Name(id=returned))] if manager == cls.manager and returned == helper and (called == wrapped) and ((passed_positional, passed_keyword) == (positional, keyword)):
                return
        raise ValueError('Owner-independent wrapper source differs from its claimed shape')

def _docless_body(node: ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef) -> tuple[ast.stmt, ...]:
    match (body := tuple(node.body)):
        case [ast.Expr(value=ast.Constant(value=str())), *rest]: return tuple(rest)
    return body

def _require_wraps_shape(body: tuple[ast.stmt, ...]) -> None:
    match body:
        case [ast.Return(value=ast.Call(func=ast.Name(id='partial'), args=[ast.Name(id='update_wrapper')], keywords=keywords))] if all((isinstance(keyword.value, ast.Name) for keyword in keywords)): return
    raise ValueError('functools.wraps differs from its claimed shape')

class ContextManagerWrapper(OwnerIndependentMethodWrapper):
    __slots__ = ()
    value = 'contextmanager'
    native_declarations = (NativeDeclaration(contextlib.contextmanager),)
    manager = '_GeneratorContextManager'

class AsyncContextManagerWrapper(OwnerIndependentMethodWrapper):
    __slots__ = ()
    value = 'asynccontextmanager'
    native_declarations = (NativeDeclaration(contextlib.asynccontextmanager),)
    manager = '_AsyncGeneratorContextManager'

@dataclass(frozen=True, eq=False)
class NativeTypeDeclaration(NativeDeclaration):
    declaration: type
    native_modules: ClassVar[tuple[ModuleType, ...]] = (builtins, types)
    @property
    @lru_cache(maxsize=None)
    def qualified_name(self) -> str:
        if not (exports := tuple((f'{module.__name__}.{name}' for module in self.native_modules for name, value in vars(module).items() if value is self.declaration))):
            raise ValueError('Native type has no proved standard-library export')
        return min(exports)
    @classmethod
    def from_qualified_name(cls, qualified_name: str) -> NativeTypeDeclaration:
        module_name, _, name = qualified_name.rpartition('.')
        if type((declaration := vars(next((module for module in cls.native_modules if module.__name__ == module_name)))[name])) is not type: raise ValueError('Native export does not identify an exact type')
        return cls(declaration)
    def __reduce__(self) -> tuple[Callable[[str], NativeTypeDeclaration], tuple[str]]: return (type(self).from_qualified_name, (self.qualified_name,))
