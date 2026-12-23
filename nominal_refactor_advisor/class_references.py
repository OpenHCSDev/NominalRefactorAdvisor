from __future__ import annotations
import ast
import builtins
from collections.abc import Mapping, Sequence
from enum import StrEnum
from typing import NamedTuple
from nominal_refactor_advisor.ast_projection import ExpressionReference
from nominal_refactor_advisor.foreign_family import CallExpression, ElementDisplay

class ClassReferenceRole(StrEnum):
    TYPE_TEST = 'type_test'
    CLASS_PATTERN = 'class_pattern'
    TYPE_KEY = 'type_key'
    CONSTRUCTION = 'construction'
    OTHER = 'other'
    @property
    def distinguishes_identity(self) -> bool: return self in (ClassReferenceRole.TYPE_TEST, ClassReferenceRole.CLASS_PATTERN, ClassReferenceRole.TYPE_KEY)
    def tells_twins_apart(self, parent: ast.AST | None) -> bool: return self is ClassReferenceRole.TYPE_KEY or (self is ClassReferenceRole.TYPE_TEST and (not any(CallExpression.within((parent,)))) and (not any(ElementDisplay.within((parent,)))))
    @property
    def binds_fields(self) -> bool: return self in (ClassReferenceRole.CONSTRUCTION, ClassReferenceRole.CLASS_PATTERN)
    def positional_bindings(self, parent: ast.AST | None) -> int: return len(parent.args) if self is ClassReferenceRole.CONSTRUCTION and isinstance(parent, ast.Call) else len(parent.patterns) if self is ClassReferenceRole.CLASS_PATTERN and isinstance(parent, ast.MatchClass) else 0
    @classmethod
    def of_reference(cls, node: ast.expr, parent: ast.AST | None, grandparent: ast.AST | None, import_aliases: Mapping[str, str], as_type: bool) -> ClassReferenceRole:
        if isinstance(parent, ast.Call) and parent.func is node: return cls.CONSTRUCTION
        if (parent.args[1] if isinstance(parent, ast.Call) and (_is_builtin_call(parent, 'isinstance') or _is_builtin_call(parent, 'issubclass')) and (len(parent.args) == 2) else None) is node or (isinstance(parent, ast.Tuple) and isinstance(grandparent, ast.Call) and (_is_builtin_call(grandparent, 'isinstance') or _is_builtin_call(grandparent, 'issubclass')) and (len(grandparent.args) == 2) and (grandparent.args[1] is parent)) or (isinstance(parent, ast.Compare) and any((isinstance(op, (ast.Is, ast.IsNot, ast.Eq, ast.NotEq)) for op in parent.ops)) and any((_is_builtin_call(operand, 'type') for operand in (parent.left, *parent.comparators)))):
            return cls.TYPE_TEST
        if isinstance(parent, ast.MatchClass) and parent.cls is node: return cls.CLASS_PATTERN
        if isinstance(parent, ast.Dict) and any((key is node for key in parent.keys)): return cls.TYPE_KEY
        if isinstance(parent, ast.Subscript) and parent.slice is node:
            if as_type: return cls.OTHER
            subscripted = ExpressionReference.decoded(parent.value).attribute_chain
            root = None if subscripted is None else import_aliases.get(subscripted[0], subscripted[0])
            return cls.OTHER if subscripted is not None and (subscripted[0] not in import_aliases and hasattr(builtins, subscripted[0]) or (root is not None and root.split('.', 1)[0] in _GENERIC_ALIAS_ROOTS)) else cls.TYPE_KEY
        return cls.OTHER

def reads_as_type(index: int, nodes: Sequence[ast.AST], parents: Sequence[int]) -> bool:
    child = nodes[index]
    position = parents[index]
    while position >= 0:
        if isinstance((parent := nodes[position]), (ast.arg, ast.AnnAssign)) and parent.annotation is child or (isinstance(parent, (ast.FunctionDef, ast.AsyncFunctionDef)) and parent.returns is child) or (isinstance(parent, ast.TypeVar) and parent.bound is child) or (isinstance(parent, ast.TypeAlias) and parent.value is child) or (isinstance(parent, ast.ClassDef) and child in parent.bases) or (isinstance(parent, ast.Subscript) and parent.slice is child and isinstance(parent.value, ast.Name) and (parent.value.id == 'type')):
            return True
        if isinstance(parent, ast.stmt): return False
        child, position = (parent, parents[position])
    return False

def subclass_test_subject(node: ast.expr, parent: ast.AST | None, grandparent: ast.AST | None) -> ast.expr | None:
    return None if not (_is_builtin_call((call := (grandparent if isinstance(parent, ast.Tuple) else parent)), 'issubclass') and len(call.args) == 2) else call.args[0] if (tested := call.args[1]) is node or (isinstance(tested, ast.Tuple) and tested is parent) else None

class CompactClassReference(NamedTuple):
    consumer: str
    reference_parts: tuple[str, ...]
    role: ClassReferenceRole
    line: int
    positional_arguments: int = 0
    unpacked_arguments: bool = False
    copied_fields: tuple[str, ...] = ()
    tested_subclass: tuple[str, ...] = ()

class CompactScriptScope(NamedTuple):
    module_name: str
    import_aliases: tuple[tuple[str, str], ...]
    class_references: tuple[CompactClassReference, ...]
_GENERIC_ALIAS_ROOTS = frozenset(('builtins', 'typing', 'typing_extensions', 'collections'))

def _is_builtin_call(node: ast.AST | None, name: str) -> bool: return isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and (node.func.id == name)
