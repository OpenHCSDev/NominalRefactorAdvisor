from __future__ import annotations
from dataclasses import dataclass
from nominal_refactor_advisor.descriptor_algebra import AliasProperty
from typing import TypeAlias
import ast
from collections.abc import Callable, Iterable, Iterator
from nominal_refactor_advisor.codemod_import_graph import SourceModuleImportGraph
from nominal_refactor_advisor.lexical_bindings import ImportBoundNameProjection
from nominal_refactor_advisor.taxonomy import AttributedStrEnum
ImportStatement: TypeAlias = ast.Import | ast.ImportFrom

def _runtime_import_statements(module: ast.Module) -> tuple[ImportStatement, ...]: return tuple((statement for statement in module.body if isinstance(statement, (ast.Import, ast.ImportFrom))))

def _type_checking_import_statements(module: ast.Module) -> tuple[ImportStatement, ...]: return tuple((statement for guard in TypeCheckingGuardProjection.from_module(module).guards for statement in guard.body if isinstance(statement, (ast.Import, ast.ImportFrom))))

def _runtime_module_reference(import_graph: SourceModuleImportGraph, importing_file_path: str, imported_file_path: str, imported_name: str) -> str: return import_graph.required_import_module_reference(importing_file_path=importing_file_path, imported_file_path=imported_file_path, imported_name=imported_name)

def _guarded_module_reference(import_graph: SourceModuleImportGraph, importing_file_path: str, imported_file_path: str, imported_name: str) -> str:
    if (module_reference := import_graph.import_module_reference(importing_file_path=importing_file_path, imported_file_path=imported_file_path, imported_name=imported_name)) is None:
        raise ValueError(f'No canonical import exists for {imported_name!r} from {imported_file_path!r} into {importing_file_path!r}')
    return module_reference

class ModuleImportScope(AttributedStrEnum):
    RUNTIME = ('runtime', 0, False, _runtime_import_statements, _runtime_module_reference)
    TYPE_CHECKING = ('type_checking', 1, True, _type_checking_import_statements, _guarded_module_reference)
    _canonical_rank: int
    _is_guarded: bool
    _statement_projection: Callable[[ast.Module], tuple[ImportStatement, ...]]
    _module_reference_resolver: Callable[[SourceModuleImportGraph, str, str, str], str]
    canonical_rank = AliasProperty('_canonical_rank')
    is_guarded = AliasProperty('_is_guarded')
    def import_statements(self, module: ast.Module) -> tuple[ImportStatement, ...]: return self._statement_projection(module)
    def bindings(self, module: ast.Module) -> Iterator[str]:
        for statement in self.import_statements(module): yield from ImportBoundNameProjection(statement).names()
    @staticmethod
    def bound_in(module: ast.Module, names: Iterable[str]) -> Iterator[tuple[ModuleImportScope, tuple[str, ...]]]:
        requested = tuple(dict.fromkeys(names))
        for scope in ModuleImportScope:
            bound = frozenset(scope.bindings(module))
            if (matched := tuple((name for name in requested if name in bound))): yield (scope, matched)
    def required_module_reference(self, import_graph: SourceModuleImportGraph, *, importing_file_path: str, imported_file_path: str, imported_name: str) -> str: return self._module_reference_resolver(import_graph, importing_file_path, imported_file_path, imported_name)
    def is_satisfied_by(self, available_scope: ModuleImportScope) -> bool: return self.is_guarded or not available_scope.is_guarded
@dataclass(frozen=True)
class TypeCheckingGuardReference:
    expression: ast.expr
    @property
    def source(self): return ast.unparse(self.expression)
    def matches(self, expression): return ast.dump(self.expression, include_attributes=False) == ast.dump(expression, include_attributes=False)
@dataclass(frozen=True)
class TypeCheckingGuardProjection:
    references: tuple[TypeCheckingGuardReference, ...]
    guards: tuple[ast.If, ...]
    @classmethod
    def from_module(cls, module): return cls(references=(references := cls._references(module)), guards=tuple((statement for statement in module.body if isinstance(statement, ast.If) and any((reference.matches(statement.test) for reference in references)))))
    @classmethod
    def _references(cls, module): return tuple((reference for statement in module.body if isinstance(statement, (ast.Import, ast.ImportFrom)) for reference in cls._references_for_statement(statement)))
    @staticmethod
    def _references_for_statement(statement): return tuple((TypeCheckingGuardReference(ast.Name(id=ImportBoundNameProjection(statement).alias_bound_name(alias), ctx=ast.Load())) for alias in statement.names if alias.name == 'TYPE_CHECKING')) if isinstance(statement, ast.ImportFrom) and statement.level == 0 and (statement.module == 'typing') else tuple((TypeCheckingGuardReference(ast.Attribute(value=ast.Name(id=ImportBoundNameProjection(statement).alias_bound_name(alias), ctx=ast.Load()), attr='TYPE_CHECKING', ctx=ast.Load())) for alias in statement.names if alias.name == 'typing')) if isinstance(statement, ast.Import) else ()
    @property
    def preferred_reference_source(self): return None if not self.references else self.references[0].source
