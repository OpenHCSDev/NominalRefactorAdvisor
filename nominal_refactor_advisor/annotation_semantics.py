from __future__ import annotations
import ast
import re
import typing
from dataclasses import dataclass
from enum import Enum
from functools import cached_property
from nominal_refactor_advisor.builtin_calls import BuiltinCallName
from nominal_refactor_advisor.lexical_bindings import LEXICAL_SCOPE_BINDING_AUTHORITY

class TypeWrapper(Enum):
    OPTIONAL = ('Optional',)
    REQUIRED = ('Required',)
    NOT_REQUIRED = ('NotRequired',)
    CLASS_OBJECT = (BuiltinCallName.TYPE.value, 'Type')
    def spelled_by(self, name: str | None) -> bool: return name in self.value
    @classmethod
    def wraps(cls, name: str | None) -> bool: return any((wrapper.spelled_by(name) for wrapper in cls))
TYPING_MODULES = frozenset((typing.__name__, 'typing_extensions'))
'The modules exporting the typing special forms.'

class TypeQualifier(Enum):
    CLASS_VARIABLE = 'ClassVar'
    FINAL = 'Final'
    @property
    def qualified_names(self) -> frozenset[str]: return frozenset((f'{module}.{self.value}' for module in TYPING_MODULES))
    @classmethod
    def qualifies(cls, qualified: str) -> bool: return any((qualified in qualifier.qualified_names for qualifier in cls))
@dataclass(frozen=True)
class ClassVarAnnotationAuthority:
    root_name: str = TypeQualifier.CLASS_VARIABLE.value
    def matches(self, annotation): return self.annotation_root_name(annotation) == self.root_name
    def matches_source(self, annotation_source): return self.annotation_source_root_name(annotation_source) == self.root_name
    def annotation_root_name(self, annotation): return annotation.id if isinstance(annotation, ast.Name) else annotation.attr if isinstance(annotation, ast.Attribute) else self.annotation_root_name(annotation.value) if isinstance(annotation, ast.Subscript) else None
    @staticmethod
    def annotation_source_root_name(annotation_source): return annotation_source.partition('[')[0].strip().rsplit('.', maxsplit=1)[-1]

def _class_var_annotation_authority_annotation_root_name(self: object, annotation):
    return CLASSVAR_ANNOTATION_AUTHORITY.annotation_root_name(annotation)

CLASSVAR_ANNOTATION_AUTHORITY = ClassVarAnnotationAuthority()

@dataclass(frozen=True)
class NominalAnnotationSourceAuthority:
    erased_type_names: frozenset[str] = frozenset(('Any', 'object'))
    def source_or_none(self, annotation: ast.AST) -> str | None: return None if (reference := self.reference_or_none(annotation)) is None or self.terminal_name(reference) in self.erased_type_names else ast.unparse(reference)
    def deferred_source_or_none(self, annotation: ast.AST) -> str | None: return f'"{source}"' if (source := self.source_or_none(annotation)) is not None else None
    @classmethod
    def reference_or_none(cls, annotation: ast.AST) -> ast.Name | ast.Attribute | None: return reference if isinstance((reference := cls.expression_or_none(annotation)), ast.Name | ast.Attribute) and cls.reference_parts(reference) is not None else None
    @staticmethod
    def expression_or_none(annotation: ast.AST) -> ast.AST | None:
        if isinstance(annotation, ast.Constant) and isinstance(annotation.value, str):
            try: return ast.parse(annotation.value, mode='eval').body
            except SyntaxError: return None
        return annotation
    def reference_parts_or_none(self, annotation: ast.AST) -> tuple[str, ...] | None: return None if (reference := self.reference_or_none(annotation)) is None or self.terminal_name(reference) in self.erased_type_names else self.reference_parts(reference)
    def reference_parts_from_source(self, annotation_source: str) -> tuple[str, ...] | None:
        try: annotation = ast.parse(annotation_source, mode='eval').body
        except SyntaxError: return None
        return self.reference_parts_or_none(annotation)
    def annotation_allows_callable(self, annotation_source: str) -> bool:
        try: annotation = ast.parse(annotation_source, mode='eval').body
        except SyntaxError: return False
        return _ast_annotation_allows_callable(annotation)
    @classmethod
    def reference_parts(cls, reference: ast.Name | ast.Attribute) -> tuple[str, ...] | None: return (reference.id,) if isinstance(reference, ast.Name) else None if (parent := (cls.reference_parts(reference.value) if isinstance(reference.value, ast.Name | ast.Attribute) else None)) is None else (*parent, reference.attr)
    @staticmethod
    def terminal_name(annotation: ast.Name | ast.Attribute) -> str: return annotation.id if isinstance(annotation, ast.Name) else annotation.attr
NOMINAL_ANNOTATION_SOURCE_AUTHORITY = NominalAnnotationSourceAuthority()
_TRANSPARENT_CALLABLE_WRAPPER_ROOTS = frozenset((TypeQualifier.CLASS_VARIABLE.value, TypeQualifier.FINAL.value, 'Optional', 'Required', 'NotRequired', 'Union'))

def _ast_annotation_allows_callable(node: ast.AST) -> bool:
    match node:
        case ast.Name(): return node.id == 'Callable'
        case ast.Attribute(): return node.attr == 'Callable'
        case ast.Constant(): return False if (parsed := NominalAnnotationSourceAuthority.expression_or_none(node)) is None or parsed is node else _ast_annotation_allows_callable(parsed)
        case ast.BinOp(): return _ast_annotation_allows_callable(node.left) or _ast_annotation_allows_callable(node.right)
        case ast.Subscript():
            if _ast_annotation_allows_callable(node.value): return True
            root_name = _class_var_annotation_authority_annotation_root_name(CLASSVAR_ANNOTATION_AUTHORITY, node.value)
            parameters = _stringized_annotation_literal_collector_subscript_parameters(node.slice)
            return bool(parameters) and _ast_annotation_allows_callable(parameters[0]) if root_name in _STRINGIZED_ANNOTATION_LITERAL_COLLECTOR__TYPE_THEN_VALUE_PARAMETER_ROOTS else any((_ast_annotation_allows_callable(part) for part in parameters)) if root_name in _TRANSPARENT_CALLABLE_WRAPPER_ROOTS else False
        case _: return False

@dataclass(frozen=True)
class StringizedAnnotationSurface:
    owner_classes: tuple[ast.ClassDef, ...]
    literal: ast.Constant
    @classmethod
    def from_annotation(cls, expression: ast.expr, *, owner_classes: tuple[ast.ClassDef, ...]=()) -> tuple[StringizedAnnotationSurface, ...]: return tuple((cls(literal=literal, owner_classes=owner_classes) for literal in _stringized_annotation_literal_collector_collect(expression)))
    @cached_property
    def expression(self) -> ast.expr | None:
        if not isinstance(self.literal.value, str): return None
        try: expression = ast.parse(self.literal.value, mode='eval').body
        except SyntaxError: return None
        return expression
    def reference_count(self, name: str) -> int: return 0 if (expression := self.expression) is None else count(expression, name)
    def renamed_source(self, literal_source: str, *, old_name: str, new_name: str) -> str:
        if (expected_count := self.reference_count(old_name)) == 0: raise ValueError(f'Stringized annotation does not reference {old_name!r}')
        if len(tuple((name_pattern := re.compile(f'(?<![\\w]){re.escape(old_name)}(?![\\w])')).finditer(literal_source))) != expected_count:
            raise ValueError('Stringized annotation source does not reconstruct its parsed names')
        return name_pattern.sub(new_name, literal_source)

    def resolves_module_name(
        self,
        name,
        self_binding_owner,
    ): return all((owner is self_binding_owner or name not in LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names(owner.body) for owner in self.owner_classes))

_STRINGIZED_ANNOTATION_LITERAL_COLLECTOR__VALUE_PARAMETER_ROOTS = frozenset(('Literal',))

_STRINGIZED_ANNOTATION_LITERAL_COLLECTOR__TYPE_THEN_VALUE_PARAMETER_ROOTS = frozenset(('Annotated',))

def _stringized_annotation_literal_collector_collect(expression: ast.expr) -> tuple[ast.Constant, ...]:
    _collector_coll_literals: list[ast.Constant] = []
    _stringized_annotation_literal_collector_visit_type_expression(expression, _f_coll_literals=_collector_coll_literals)
    return tuple((_collector_coll_literals))

def _stringized_annotation_literal_collector_visit_type_expression(expression: ast.expr, *, _f_coll_literals: list[ast.Constant]) -> None:
    if isinstance(expression, ast.Constant):
        if isinstance(expression.value, str): _f_coll_literals.append(expression)
        return
    if isinstance(expression, ast.Subscript):
        root_reference = NOMINAL_ANNOTATION_SOURCE_AUTHORITY.reference_or_none(expression.value)
        root_name = NOMINAL_ANNOTATION_SOURCE_AUTHORITY.terminal_name(root_reference) if root_reference is not None else None
        parameters = _stringized_annotation_literal_collector_subscript_parameters(expression.slice)
        if root_name in _STRINGIZED_ANNOTATION_LITERAL_COLLECTOR__VALUE_PARAMETER_ROOTS: return
        if root_name in _STRINGIZED_ANNOTATION_LITERAL_COLLECTOR__TYPE_THEN_VALUE_PARAMETER_ROOTS:
            if parameters: _stringized_annotation_literal_collector_visit_type_expression(parameters[0], _f_coll_literals=_f_coll_literals)
            return
    if isinstance(expression, ast.Call): return
    for child in ast.iter_child_nodes(expression):
        if isinstance(child, ast.expr): _stringized_annotation_literal_collector_visit_type_expression(child, _f_coll_literals=_f_coll_literals)

def _stringized_annotation_literal_collector_subscript_parameters(expression: ast.expr) -> tuple[ast.expr, ...]:
    return tuple(expression.elts) if isinstance(expression, ast.Tuple) else (expression,)

def count(expression: ast.expr, name: str) -> int: return sum((isinstance(node, ast.Name) and node.id == name for node in ast.walk(expression))) + sum((count(nested_expression, name) for surface in StringizedAnnotationSurface.from_annotation(expression) for nested_expression in (surface.expression,) if nested_expression is not None))
