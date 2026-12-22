from __future__ import annotations
import ast
import re
from collections import defaultdict
from nominal_refactor_advisor.ast_projection import ExpressionReference
from nominal_refactor_advisor.ast_tools import ParsedModule, is_docstring_statement, statements_without_docstring
from nominal_refactor_advisor.builtin_calls import BuiltinCall
from nominal_refactor_advisor.class_families.parsed_index import ClassFamilyIndex, IndexedClass
from nominal_refactor_advisor.collection_algebra import sorted_tuple
from nominal_refactor_advisor.foreign_family import FunctionDefinition
from nominal_refactor_advisor.name_algebra import CLASS_NAME_ALGEBRA
from nominal_refactor_advisor.semantic_match import is_dataclass_class as _is_dataclass_class
_IGNORED_BASE_NAMES = frozenset({'ABC', 'object'})
_IGNORED_ANCESTOR_NAMES = frozenset({'ABC', 'ABCMeta', 'object'})

def _selector_attribute_name(node: ast.AST) -> str | None:
    if not isinstance(node, ast.Attribute): return None
    if isinstance(node.value, ast.Name) and node.value.id in {'self', 'cls'}: return node.attr
    if isinstance(node.value, ast.Call):
        queried = BuiltinCall.decoded(node.value).queried_type_subject
        if isinstance(queried, ast.Name) and queried.id == 'self': return node.attr
    return None

def _is_dataclass_decorator(node: ast.AST) -> bool:
    if isinstance(node, ast.Name): return node.id == 'dataclass'
    if isinstance(node, ast.Call): return _is_dataclass_decorator(node.func)
    if isinstance(node, ast.Attribute): return node.attr == 'dataclass'
    return False

def _camel_case(value: str) -> str:
    if not value: return ''
    if value.isupper(): return value.title().replace('_', '')
    return ''.join((chunk[:1].upper() + chunk[1:] for chunk in re.split('_+', value) if chunk))

def _constant_string(node: ast.AST | None) -> str | None:
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None

def _declared_base_names(node: ast.ClassDef) -> tuple[str, ...]:
    return sorted_tuple({name for base in node.bases if (name := ExpressionReference.decoded(base).terminal_name) is not None})

def _direct_assignments(node: ast.ClassDef) -> dict[str, ast.AST | None]:
    assignments: dict[str, ast.AST | None] = {}
    for stmt in node.body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name): assignments[stmt.targets[0].id] = stmt.value
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name): assignments[stmt.target.id] = stmt.value
    return assignments

def _class_methods(node: ast.ClassDef) -> tuple[ast.FunctionDef | ast.AsyncFunctionDef, ...]:
    return tuple(FunctionDefinition.within(node.body))

def _method_named(node: ast.ClassDef, method_name: str) -> ast.FunctionDef | ast.AsyncFunctionDef | None:
    return next((stmt for stmt in FunctionDefinition.within(node.body) if stmt.name == method_name), None)

def _is_abstract_method(node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    return any((ExpressionReference.decoded(dec).terminal_name == 'abstractmethod' for dec in node.decorator_list))

def _is_abstract_class(node: ast.ClassDef) -> bool:
    if {'ABC', 'ABCMeta'} & set(_declared_base_names(node)): return True
    return any((_is_abstract_method(stmt) for stmt in FunctionDefinition.within(node.body)))

def _class_ancestor_name_map(base_lookup: dict[str, set[str]]) -> dict[str, tuple[str, ...]]:
    result: dict[str, tuple[str, ...]] = {}
    for class_name in sorted(base_lookup):
        seen: set[str] = set()
        stack = list(base_lookup[class_name])
        while stack:
            base_name = stack.pop()
            if base_name in seen or base_name == class_name: continue
            seen.add(base_name)
            if base_name in base_lookup: stack.extend(sorted(base_lookup[base_name] - seen))
        result[class_name] = tuple(sorted(seen))
    return result

def _module_class_defs_by_name(module: ParsedModule) -> dict[str, ast.ClassDef]:
    return {node.name: node for node in module.syntax_index.breadth_first_nodes if isinstance(node, ast.ClassDef)}

def _descendant_names(class_defs_by_name: dict[str, ast.ClassDef], base_name: str) -> tuple[str, ...]:
    children_by_base: dict[str, set[str]] = defaultdict(set)
    for class_name, node in class_defs_by_name.items():
        for declared_base in _declared_base_names(node): children_by_base[declared_base].add(class_name)
    descendants: list[str] = []
    queue = sorted(children_by_base.get(base_name, ()))
    seen: set[str] = set()
    while queue:
        current = queue.pop(0)
        if current in seen: continue
        seen.add(current)
        descendants.append(current)
        queue.extend((child for child in sorted(children_by_base.get(current, ())) if child not in seen))
    return tuple(descendants)

def _display_name(indexed_class: IndexedClass, class_index: ClassFamilyIndex) -> str:
    simple = indexed_class.simple_name
    return simple if len(class_index.symbols_by_simple_name.get(simple, ())) <= 1 else indexed_class.symbol

def _display_names(indexed_classes: tuple[IndexedClass, ...], class_index: ClassFamilyIndex) -> tuple[str, ...]:
    return sorted_tuple((_display_name(cls, class_index) for cls in indexed_classes))

def _descendant_classes(class_index: ClassFamilyIndex, base_symbol: str) -> tuple[IndexedClass, ...]:
    return tuple((cls for sym in class_index.descendant_symbols(base_symbol) if (cls := class_index.class_for(sym)) is not None))

def _is_private_symbol_name(name: str) -> bool: return name.startswith('_') and (not (name.startswith('__') and name.endswith('__')))
__all__ = ('_camel_case', '_constant_string', 'is_docstring_statement', 'statements_without_docstring', '_is_dataclass_decorator', '_declared_base_names', '_direct_assignments', '_class_methods', '_method_named', '_is_abstract_class', '_is_abstract_method', '_is_dataclass_class', '_selector_attribute_name', 'CLASS_NAME_ALGEBRA', '_IGNORED_BASE_NAMES', '_IGNORED_ANCESTOR_NAMES', '_module_class_defs_by_name', '_descendant_names', '_display_name', '_display_names', '_descendant_classes', '_is_private_symbol_name', '_class_ancestor_name_map')
