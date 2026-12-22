from __future__ import annotations
from nominal_refactor_advisor.class_families.declarative import declare_record
import ast
import re
from collections.abc import Hashable, Mapping
from dataclasses import dataclass
from functools import cached_property
from typing import ClassVar, TYPE_CHECKING, TypeVar
from metaclass_registry import AutoRegisterMeta, DuplicateRegistryKeyError
from nominal_refactor_advisor.assignment_projection import SingleAssignmentAndValueNameProjection
from nominal_refactor_advisor.ast_projection import require_explicit_metaclass
from nominal_refactor_advisor.native_declarations import NativeDeclaration
from nominal_refactor_advisor.value_expression import LiteralExpressionEffects
RegisteredDeclarationT = TypeVar('RegisteredDeclarationT')
RegisteredValueT = TypeVar('RegisteredValueT')
DEFAULT_REGISTRY_KEY_ATTRIBUTE = 'registry_key'
AUTOREGISTER_META_NAME = AutoRegisterMeta.__name__
REGISTRY_ATTRIBUTE_NAME = '__registry__'
REGISTRY_KEY_ATTRIBUTE_NAME = '__registry_key__'
KEY_EXTRACTOR_ATTRIBUTE_NAME = '__key_extractor__'
SKIP_IF_NO_KEY_ATTRIBUTE_NAME = '__skip_if_no_key__'
INHERITABLE_AUTOREGISTER_CONFIGURATION_ATTRIBUTE_NAMES = (KEY_EXTRACTOR_ATTRIBUTE_NAME, REGISTRY_KEY_ATTRIBUTE_NAME, SKIP_IF_NO_KEY_ATTRIBUTE_NAME)
AUTOREGISTER_CONFIGURATION_ATTRIBUTE_NAMES = frozenset({REGISTRY_ATTRIBUTE_NAME, REGISTRY_KEY_ATTRIBUTE_NAME, KEY_EXTRACTOR_ATTRIBUTE_NAME, SKIP_IF_NO_KEY_ATTRIBUTE_NAME})

def mro_registry_value(registry: Mapping[type[RegisteredDeclarationT], RegisteredValueT], declaration_type: type[RegisteredDeclarationT]) -> RegisteredValueT | None: return next((registry[owner] for owner in declaration_type.__mro__ if owner in registry), None)

def class_name_registry_key(name: str, cls: type[object]) -> str:
    tokens = re.findall('[A-Z]+(?=[A-Z][a-z0-9]|$)|[A-Z]?[a-z0-9]+', name)
    return '_'.join((token.lower() for token in tokens))

def suffix_trimmed_class_name_registry_key(name: str, cls: type[object]) -> str: return class_name_registry_key(name.removesuffix(cls.registry_key_suffix), cls)

class RegistryProtocolMixin:
    __registry_key__ = DEFAULT_REGISTRY_KEY_ATTRIBUTE
    __key_extractor__ = class_name_registry_key
    __skip_if_no_key__ = True

if TYPE_CHECKING:
    from nominal_refactor_advisor.native_reference import NativeReferenceEnvironment

@dataclass(frozen=True)
class AutoRegisterClassAuthority:
    node: ast.ClassDef
    native_metaclass: ClassVar[NativeDeclaration] = NativeDeclaration(AutoRegisterMeta)
    @property
    def metaclass_operand(self) -> ast.expr: return require_explicit_metaclass(self.node)
    def require_native_metaclass(self, environment: NativeReferenceEnvironment) -> None: environment.require_native(self.metaclass_operand, (self.native_metaclass,))
    def require_requested_key_compatibility(self, entries: tuple[tuple[str, Hashable], ...]) -> None:
        if (key_attribute := self.registry_key_attribute) is None: raise ValueError('Requested registration has no declared key attribute')
        storage: dict[Hashable, type] = {}
        try:
            attributes = {name: LiteralExpressionEffects(value).value for name, value in self.assignment_pairs if name in AUTOREGISTER_CONFIGURATION_ATTRIBUTE_NAMES and name != REGISTRY_ATTRIBUTE_NAME}
            attributes[REGISTRY_ATTRIBUTE_NAME] = storage
            native_entries = entries
            base = self.native_metaclass.declaration(self.node.name, (), attributes)
            classes = tuple((self.native_metaclass.declaration(name, (base,), {key_attribute: key}) for name, key in native_entries))
        except DuplicateRegistryKeyError as error: raise ValueError('Requested native registration does not preserve source entries') from error
        except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError) as error: raise ValueError('Requested native registration policy is incompatible') from error
        if base.__registry__ is not storage or tuple(storage) != tuple((key for _name, key in native_entries)) or any((actual is not expected for actual, expected in zip(storage.values(), classes, strict=True))):
            raise ValueError('Requested native registration does not preserve source entries')
    @classmethod
    def for_registration(cls, name: str, registry: ast.expr) -> AutoRegisterClassAuthority:
        assignments = ((REGISTRY_ATTRIBUTE_NAME, registry), (REGISTRY_KEY_ATTRIBUTE_NAME, ast.Constant(DEFAULT_REGISTRY_KEY_ATTRIBUTE)), (SKIP_IF_NO_KEY_ATTRIBUTE_NAME, ast.Constant(True)), (DEFAULT_REGISTRY_KEY_ATTRIBUTE, ast.Constant(None)))
        return cls(ast.fix_missing_locations(ast.ClassDef(name=name, bases=[], keywords=[ast.keyword(arg='metaclass', value=ast.Name(id=AUTOREGISTER_META_NAME, ctx=ast.Load()))], body=[ast.Assign(targets=[ast.Name(id=attribute, ctx=ast.Store())], value=value) for attribute, value in assignments], decorator_list=[], type_params=[])))
    @cached_property
    def assignment_pairs(self) -> tuple[tuple[str, ast.AST], ...]: return tuple((assignment for statement in self.node.body for assignment in (SingleAssignmentAndValueNameProjection(statement).pair,) if assignment is not None))
    @property
    def declared_registry_shape(self) -> bool: return {REGISTRY_ATTRIBUTE_NAME, REGISTRY_KEY_ATTRIBUTE_NAME} <= {name for name, _ in self.assignment_pairs}
    @staticmethod
    def decoded(node: ast.ClassDef) -> AutoRegisterClassAuthority:
        declared = AutoRegisterClassAuthority(node)
        return declared if (key_attribute := declared.registry_key_attribute) is None or not any((keyword.arg == 'metaclass' for keyword in node.keywords)) else KeyedMetaclassFamily(node, key_attribute)
    def keyed_family(self) -> KeyedMetaclassFamily: raise ValueError(f'{self.node.name!r} declares no metaclass and registry key')
    @property
    def registry_key_attribute(self) -> str | None: return None if (value := self.assignment_value(REGISTRY_KEY_ATTRIBUTE_NAME)) is None else self.registry_key_value(value)
    @property
    def skips_missing_keys(self) -> bool: return isinstance((value := self.assignment_value(SKIP_IF_NO_KEY_ATTRIBUTE_NAME)), ast.Constant) and value.value is True
    @property
    def declares_key_extractor(self) -> bool: return any((name == KEY_EXTRACTOR_ATTRIBUTE_NAME for name, _value in self.assignment_pairs))
    @property
    def declares_registry(self) -> bool: return any((name == REGISTRY_ATTRIBUTE_NAME for name, _ in self.assignment_pairs))
    def declares_method(self, method_name: str) -> bool: return any((isinstance(statement, ast.FunctionDef | ast.AsyncFunctionDef) and statement.name == method_name for statement in self.node.body))
    def assignment_value(self, assignment_name: str) -> ast.AST | None: return values[0] if len((values := tuple((value for name, value in self.assignment_pairs if name == assignment_name)))) == 1 else None
    @staticmethod
    def registry_key_value(value: ast.AST) -> str | None: return value.value if isinstance(value, ast.Constant) and isinstance(value.value, str) else DEFAULT_REGISTRY_KEY_ATTRIBUTE if isinstance(value, ast.Name) and value.id == 'DEFAULT_REGISTRY_KEY_ATTRIBUTE' else None

KeyedMetaclassFamily = declare_record('KeyedMetaclassFamily', [('key_attribute', 'str')], _bases=(AutoRegisterClassAuthority,), namespace={'keyed_family': lambda self: self})
