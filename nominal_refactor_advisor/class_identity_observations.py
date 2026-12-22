from __future__ import annotations
from nominal_refactor_advisor.ast_projection import visit_children, CallKeywords, ShallowAstNodeProbe, StatementValues, FunctionDefVisitorMixin
from nominal_refactor_advisor.class_families.declarative import declare_member, declare_record
import ast
import builtins
import enum
import sys
from abc import ABC, abstractmethod
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import cached_property
from pathlib import Path
from typing import ClassVar
from nominal_refactor_advisor.builtin_calls import BuiltinCall
from nominal_refactor_advisor.foreign_family import FunctionDefinition
from nominal_refactor_advisor.lexical_bindings import LEXICAL_SCOPE_BINDING_AUTHORITY, ImportBoundNameProjection
from nominal_refactor_advisor.name_algebra import CLASS_NAME_ALGEBRA
from nominal_refactor_advisor.resident_store import sheddable_lru_cache
from nominal_refactor_advisor.ast_tools import ModuleSyntaxIndex, ParsedModule, ParsedModuleFact
from nominal_refactor_advisor.class_index import module_import_aliases
from nominal_refactor_advisor.declared_family import DeclaredFamily
from nominal_refactor_advisor.declared_root import DeclaredRoot, DerivedSpelling
from nominal_refactor_advisor.installed_source import InstalledModule
from nominal_refactor_advisor.annotation_semantics import TypeQualifier
from nominal_refactor_advisor.quoted_reference import DeclaredInterpreter, ModuleReferenceScope, ReferenceRewrite, SpelledModules
from nominal_refactor_advisor.observation_families import ShapeFamily
from nominal_refactor_advisor.restated_fact_observations import RestatingSiteFamily, RestatingSiteModule
from nominal_refactor_advisor.observation_shapes import RestatingSite
from nominal_refactor_advisor.scan_cache import ScanCache
from nominal_refactor_advisor.source_location import SourceLocation
from nominal_refactor_advisor.semantic_match import is_ast
DeclaredClass = declare_record('DeclaredClass', [('name', 'str'), ('line', 'int'), ('base_names', 'tuple[str, ...]'), ('keywords', 'tuple[tuple[str, str], ...]'), ('consumed_keywords', 'tuple[str, ...]'), ('slots', 'tuple[str, ...]'), ('constants', 'tuple[tuple[str, str], ...]'), ('instance_attributes', 'tuple[str, ...]'), ('lookups', 'tuple[str, ...]'), ('defines', 'tuple[str, ...]', ()), ('unnamed_keywords', 'tuple[str, ...]', ()), ('enumerators', 'tuple[str, ...]', ()), ('top_level', 'bool', False), ('decorators', 'tuple[str, ...]', ()), ('origins', 'tuple[str, ...]', ()), ('writes_name', 'bool', False), ('class_constants', 'tuple[tuple[str, str], ...]', ()), ('stored_keywords', 'tuple[str, ...]', ())], slots=True)

class _NameBindingsNodeProbe(FunctionDefVisitorMixin, ShallowAstNodeProbe):
    def __init__(self, qualified_names: QualifiedNames) -> None:
        self._qualified_names = qualified_names
        self.counts: Counter[str] = Counter()
        self.from_targets: dict[str, set[str]] = defaultdict(set)
        self.non_from_bound: set[str] = set()
        self.named: set[str] = set()
        self.typed: set[str] = set()
        self.starred = False
        self.stmt_from_counts: dict[int, Counter[str]] = {}
        self.stmt_index: int = -1
    def _record_non_from_bound(self, bound_name: str) -> None:
        self.counts[bound_name] += 1
        self.named.add(bound_name)
        self.non_from_bound.add(bound_name)
    def _record_annotation(self, annotation: ast.expr | None) -> None:
        if (declared := self._qualified_names.declared_name(annotation)): self.typed.add(declared)
    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        projection = ImportBoundNameProjection(node)
        is_direct_module = bool(node.level == 0 and node.module)
        for alias in node.names:
            if (is_star := (alias.name == DeclaredIdentityFamily.STAR)): self.starred = True
            bound_name = projection.alias_bound_name(alias)
            self.counts[bound_name] += 1
            self.named.add(bound_name)
            if is_direct_module and (not alias.asname):
                if not is_star:
                    self.from_targets[bound_name].add(f'{node.module}.{alias.name}')
                    self.stmt_from_counts.setdefault(self.stmt_index, Counter())[bound_name] += 1
                else: self.non_from_bound.add(bound_name)
            else: self.non_from_bound.add(bound_name)
    def visit_Import(self, node: ast.Import) -> None:
        for bound_name in ModuleReferenceScope.bound_names(node): self._record_non_from_bound(bound_name)
    def visit_Name(self, node: ast.Name) -> None:
        self.named.add(node.id)
        if not isinstance(node.ctx, ast.Load):
            self.counts[node.id] += 1
            self.non_from_bound.add(node.id)
    def visit_ClassDef(self, node: ast.ClassDef) -> None: self._record_non_from_bound(node.name)
    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._record_non_from_bound(node.name)
        self._record_annotation(node.returns)
    def visit_arg(self, node: ast.arg) -> None:
        self._record_non_from_bound(node.arg)
        self._record_annotation(node.annotation)
    def visit_AnnAssign(self, node: ast.AnnAssign) -> None: self._record_annotation(node.annotation)

def _top_level_uniform_import_probe(node: ast.AST, index: int, uniform_map: dict[str, str], uniform_names: frozenset[str], top_from: dict[str, tuple[int, str]], bound_in_stmt: list[tuple[int, frozenset[str]]]):
    match node:
        case ast.ImportFrom():
            _result = False
            _result = True
            if node.level == 0 and node.module:
                for alias in node.names:
                    if not alias.asname and alias.name in uniform_map and (alias.name not in top_from): top_from[alias.name] = (index, f'{node.module}.{alias.name}')
            if (stmt_bound := frozenset((b for b in ImportBoundNameProjection(node).names() if b in uniform_names))): bound_in_stmt.append((index, stmt_bound))
            return _result
        case ast.Import():
            _result = False
            _result = True
            if (stmt_bound := frozenset((b for b in ModuleReferenceScope.bound_names(node) if b in uniform_names))): bound_in_stmt.append((index, stmt_bound))
            return _result
        case _: return False

@dataclass(frozen=True)
class NameBindings(ParsedModuleFact):
    bound: tuple[tuple[str, int, str], ...] = ()
    named: frozenset[str] = frozenset()
    starred: bool = False
    typed: frozenset[str] = frozenset()
    uniform_from_imports: tuple[tuple[str, str], ...] = ()
    top_from_imports: tuple[tuple[str, int, str], ...] = ()
    bound_in_statement: tuple[tuple[int, frozenset[str]], ...] = ()
    direct_local_from_imports: tuple[tuple[int, str, int, str], ...] = ()
    @classmethod
    def derive(cls, parsed_module: ParsedModule) -> NameBindings:
        probe = _NameBindingsNodeProbe(parsed_module.fact(QualifiedNames))
        for index, statement in enumerate(parsed_module.module.body):
            probe.stmt_index = index
            stack: list[ast.AST] = [statement]
            while stack:
                if isinstance((node := stack.pop()), ast.Name):
                    probe.visit_Name(node)
                    continue
                if isinstance(node, ast.arg): probe.visit_arg(node)
                else:
                    if isinstance(node, ast.ImportFrom):
                        probe.visit_ImportFrom(node)
                        continue
                    if isinstance(node, ast.Import):
                        probe.visit_Import(node)
                        continue
                    if isinstance(node, ast.ClassDef): probe.visit_ClassDef(node)
                    elif isinstance(node, ast.FunctionDef): probe.visit_FunctionDef(node)
                    elif isinstance(node, ast.AsyncFunctionDef): probe.visit_AsyncFunctionDef(node)
                    elif isinstance(node, ast.AnnAssign): probe.visit_AnnAssign(node)
                stack.extend(ast.iter_child_nodes(node))
        counts = probe.counts
        imports = module_import_aliases(parsed_module)
        found: dict[str, tuple[int, str]] = {}
        for index, statement in enumerate(parsed_module.module.body):
            match statement:
                case ast.ClassDef(name=name): found[name] = (index, f'{parsed_module.module_name}.{name}')
                case ast.ImportFrom(names=aliases):
                    projection = ImportBoundNameProjection(statement)
                    for alias in aliases:
                        if (bound := projection.alias_bound_name(alias)) in imports: found[bound] = (index, imports[bound])
        uniform_map = {name: next(iter(targets)) for name, targets in probe.from_targets.items() if name not in probe.non_from_bound and len(targets) == 1 and (not hasattr(builtins, name))}
        top_from: dict[str, tuple[int, str]] = {}
        bound_in_stmt: list[tuple[int, frozenset[str]]] = []
        direct_local: list[tuple[int, str, int, str]] = []
        if uniform_map:
            uniform_names = frozenset(uniform_map)
            for index, statement in enumerate(parsed_module.module.body):
                if not _top_level_uniform_import_probe(statement, index, uniform_map, uniform_names, top_from, bound_in_stmt) and (stmt_counts := ({b: c for b, c in raw_stmt_counts.items() if b in uniform_names} if (raw_stmt_counts := probe.stmt_from_counts.get(index)) else {})):
                    bound_in_stmt.append((index, frozenset(stmt_counts)))
                    if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        for child in statement.body:
                            if isinstance(child, ast.ImportFrom) and child.level == 0 and child.module and (child.end_lineno is not None):
                                direct_local.extend(((index, alias.name, child.end_lineno, f'{child.module}.{alias.name}') for alias in child.names if alias.asname is None and stmt_counts.get(alias.name, 0) == 1))
        return cls(bound=tuple(((name, index, qualified) for name, (index, qualified) in sorted(found.items()) if counts[name] == 1)), named=frozenset(probe.named), starred=probe.starred, typed=frozenset(probe.typed), uniform_from_imports=tuple(sorted(uniform_map.items())), top_from_imports=tuple(((name, idx, qual) for name, (idx, qual) in sorted(top_from.items()))), bound_in_statement=tuple(bound_in_stmt), direct_local_from_imports=tuple(direct_local))
    @staticmethod
    def typed_annotations(node: ast.AST) -> Iterator[ast.expr | None]:
        match node:
            case ast.AnnAssign(annotation=annotation) | ast.arg(annotation=annotation): yield annotation
            case ast.FunctionDef(returns=returns) | ast.AsyncFunctionDef(returns=returns): yield returns
    @cached_property
    def by_name(self) -> dict[str, tuple[int, str]]: return {name: (index, qualified) for name, index, qualified in self.bound}
    @cached_property
    def uniform_from_by_name(self) -> dict[str, str]: return dict(self.uniform_from_imports)
    @cached_property
    def top_from_by_name(self) -> dict[str, tuple[int, str]]: return {name: (index, qualified) for name, index, qualified in self.top_from_imports}
    @cached_property
    def bound_in_statement_by_index(self) -> dict[int, frozenset[str]]: return dict(self.bound_in_statement)
    @cached_property
    def direct_local_from_by_key(self) -> dict[tuple[int, str], tuple[int, str]]: return {(index, name): (end_lineno, qualified) for index, name, end_lineno, qualified in self.direct_local_from_imports}
    def reference(self, holding: int | None, name: str, lineno: int=0) -> tuple[str, str]:
        return ('', '') if holding is None or self.starred else (bound[1] if bound[0] < holding else '', '') if (bound := self.by_name.get(name)) is not None else (((top[1] if top[0] < holding else '', '') if (top := self.top_from_by_name.get(name)) is not None else ('', str(holding))) if name not in self.bound_in_statement_by_index.get(holding, frozenset()) else (local[1], '') if lineno > 0 and (local := self.direct_local_from_by_key.get((holding, name))) is not None and (local[0] < lineno) else ('', '')) if self.uniform_from_by_name.get(name) is not None else ('', '') if name in self.named or hasattr(builtins, name) else ('', str(holding))

FromImport = declare_record('FromImport', [('index', 'int'), ('module', 'str'), ('names', 'tuple[str, ...]')], slots=True)
ModuleDeclarations = declare_record('ModuleDeclarations', [('module_name', 'str'), ('file_path', 'str'), ('classes', 'tuple[DeclaredClass, ...]'), ('imports', 'tuple[tuple[str, str], ...]', ()), ('from_imports', 'tuple[FromImport, ...]', ()), ('star_imports', 'tuple[str, ...]', ()), ('bound_after', 'tuple[tuple[str, int], ...]', ()), ('rebound', 'tuple[str, ...]', ()), ('renamed', 'tuple[str, ...]', ()), ('imported', 'tuple[tuple[str, tuple[str, ...]], ...]', ()), ('last_import', 'int', -1), ('names', 'NameBindings', NameBindings())])
def _is_ast_store(_ctx: ast.expr_context) -> bool: return is_ast(_ctx, ast.Store)

def _bare_name_id(expr: ast.expr) -> str:
    match expr:
        case ast.Name(): return expr.id
    return ''

def _module_name_write_scanner(_root, names: QualifiedNames, *, check_setattr: bool):
    _names = names
    _check_setattr = check_setattr
    (_enclosing_classes): list[int] = []
    (renamed): set[str] = set()
    (classes_writing_name): set[int] = set()
    def _visit(_node):
        match _node:
            case ast.ClassDef() as node:
                _enclosing_classes.append(id(node))
                visit_children(node, _visit)
                _enclosing_classes.pop()
            case ast.Attribute() as node:
                if node.attr == DeclaredIdentityFamily.NAME and _is_ast_store(node.ctx):
                    if (qualified := _names.qualified(node.value)): renamed.add(qualified)
                    classes_writing_name.update(_enclosing_classes)
                visit_children(node, _visit)
            case ast.Name() as node:
                if not _enclosing_classes or node.id != DeclaredIdentityFamily.NAME: return
                if _is_ast_store(node.ctx): classes_writing_name.update(_enclosing_classes)
            case ast.Call() as node:
                if _check_setattr and (receiver := BuiltinCall.decoded(node).setattr_receiver_for_constant_name(DeclaredIdentityFamily.NAME)) is not None:
                    if (qualified := _names.qualified(receiver)): renamed.add(qualified)
                    classes_writing_name.update(_enclosing_classes)
                visit_children(node, _visit)
            case _: visit_children(_node, _visit)
    _visit(_root)
    return (renamed, classes_writing_name)

def _self_attribute_write_scanner(_roots, own: str):
    _own = own
    (found): list[str] = []
    def _visit(_node):
        match _node:
            case ast.Attribute() as node:
                if _is_ast_store(node.ctx) and _bare_name_id(node.value) == _own: found.append(node.attr)
                visit_children(node, _visit)
            case ast.Constant(): return
            case ast.Name(): return
            case _: visit_children(_node, _visit)
    for _item in _roots: _visit(_item)
    return found

class DeclaredIdentityFamily(ShapeFamily[ModuleDeclarations]):
    item_type = ModuleDeclarations
    focused_report_always_full_context = True
    SUBCLASS_HOOK = '__init_subclass__'
    @classmethod
    @sheddable_lru_cache(maxsize=2048)
    def _installed(cls, module_name: str, repo_root: Path | None) -> ModuleDeclarations | None:
        if (found := InstalledModule.family_items(module_name, InstalledDeclaredIdentityFamily, repo_root=repo_root)) is None: return None
        declared, = found
        return declared
    @classmethod
    def installed(cls, module_name: str, repo_root: Path | None=None) -> ModuleDeclarations | None: return cls._installed(module_name, repo_root if repo_root is not None else InstalledModule.current_repo_root())
    @staticmethod
    def _iter_class_defs(body: Sequence[ast.stmt]) -> Iterator[ast.ClassDef]:
        stack: list[Sequence[ast.stmt]] = [body]
        while stack:
            for stmt in stack.pop():
                if isinstance(stmt, ast.ClassDef):
                    yield stmt
                    stack.append(stmt.body)
                elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.With, ast.AsyncWith)): stack.append(stmt.body)
                elif isinstance(stmt, (ast.If, ast.For, ast.AsyncFor, ast.While)):
                    stack.append(stmt.body)
                    if stmt.orelse: stack.append(stmt.orelse)
                elif isinstance(stmt, (ast.Try, ast.TryStar)):
                    stack.append(stmt.body)
                    stack.extend((handler.body for handler in stmt.handlers))
                    if stmt.orelse: stack.append(stmt.orelse)
                    if stmt.finalbody: stack.append(stmt.finalbody)
                elif isinstance(stmt, ast.Match): stack.extend((case.body for case in stmt.cases))
    @classmethod
    def collect(cls, parsed_module: ParsedModule) -> list[ModuleDeclarations]:
        names = parsed_module.fact(QualifiedNames)
        if cls.NAME in parsed_module.source:
            _name_scanner_renamed, _name_scanner_classes_writing_name = _module_name_write_scanner(parsed_module.module, names, check_setattr='setattr' in parsed_module.source)
            renamed = tuple(sorted(_name_scanner_renamed))
            classes_writing_name: frozenset[int] = frozenset(_name_scanner_classes_writing_name)
        else:
            renamed = ()
            classes_writing_name = frozenset()
        top_level = {id(statement) for statement in parsed_module.module.body if isinstance(statement, ast.ClassDef)}
        class_nodes = tuple(cls._iter_class_defs(parsed_module.module.body)) if 'class ' in parsed_module.source else ()
        return [ModuleDeclarations(module_name=parsed_module.module_name, file_path=parsed_module.file_path, classes=tuple((cls.declared_class(node, names, id(node) in top_level, writes_name_override=id(node) in classes_writing_name) for node in class_nodes)), imports=tuple(sorted(names.imports.items())), from_imports=tuple(cls.from_imports(parsed_module)), star_imports=tuple(dict.fromkeys(cls.star_imports(parsed_module))), bound_after=tuple(sorted(ModuleReferenceScope(parsed_module.module).bound_after.items())), rebound=tuple(sorted((name for name, count in cls.module_scope_bindings(parsed_module.module).items() if count > 1))), renamed=renamed, imported=tuple(sorted(set(cls.imported(parsed_module)))), last_import=max((index for index, statement in enumerate(parsed_module.module.body) if isinstance(statement, (ast.Import, ast.ImportFrom))), default=-1), names=parsed_module.fact(NameBindings))]
    @staticmethod
    def imported(parsed_module: ParsedModule) -> Iterator[tuple[str, tuple[str, ...]]]:
        stack: list[Sequence[ast.stmt]] = [parsed_module.module.body]
        while stack:
            for stmt in stack.pop():
                if isinstance(stmt, ast.Import):
                    for alias in stmt.names: yield (alias.name, ())
                elif isinstance(stmt, ast.ImportFrom):
                    if (module := parsed_module.module_path_identity.resolve_import_from_module(imported_module=stmt.module, level=stmt.level)) is not None: yield (module, tuple((alias.name for alias in stmt.names)))
                elif isinstance(stmt, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef, ast.With, ast.AsyncWith)): stack.append(stmt.body)
                elif isinstance(stmt, (ast.If, ast.For, ast.AsyncFor, ast.While)):
                    stack.append(stmt.body)
                    if stmt.orelse: stack.append(stmt.orelse)
                elif isinstance(stmt, (ast.Try, ast.TryStar)):
                    stack.append(stmt.body)
                    stack.extend((handler.body for handler in stmt.handlers))
                    if stmt.orelse: stack.append(stmt.orelse)
                    if stmt.finalbody: stack.append(stmt.finalbody)
                elif isinstance(stmt, ast.Match): stack.extend((case.body for case in stmt.cases))
    NAME = '__name__'
    STAR = '*'
    @classmethod
    def from_imports(cls, parsed_module: ParsedModule) -> Iterator[FromImport]:
        for index, statement in enumerate(parsed_module.module.body):
            match statement:
                case ast.ImportFrom(module=imported, level=level, names=aliases) if all((alias.name != cls.STAR for alias in aliases)):
                    if (module := parsed_module.module_path_identity.resolve_import_from_module(imported_module=imported, level=level)) is not None:
                        yield FromImport(index, module, ImportBoundNameProjection(statement).names())
    @classmethod
    def star_imports(cls, parsed_module: ParsedModule) -> Iterator[str]:
        for statement in parsed_module.module.body:
            match statement:
                case ast.ImportFrom(module=imported, level=level, names=aliases) if any((alias.name == cls.STAR for alias in aliases)):
                    if (module := parsed_module.module_path_identity.resolve_import_from_module(imported_module=imported, level=level)) is not None: yield module
    SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
    @classmethod
    def module_scope_bindings(cls, module: ast.Module) -> Counter[str]:
        counts: Counter[str] = Counter()
        pending: list[ast.AST] = list(module.body)
        while pending:
            node = pending.pop()
            counts.update(ModuleReferenceScope.bound_names(node))
            if not isinstance(node, cls.SCOPES): pending.extend(ast.iter_child_nodes(node))
        return counts
    @classmethod
    def renamed_receivers(cls, node: ast.AST) -> Iterator[ast.expr]:
        match node:
            case ast.Attribute(value=receiver, attr=attribute, ctx=ast.Store()) if attribute == cls.NAME: yield receiver
            case ast.Call():
                if (receiver := BuiltinCall.decoded(node).setattr_receiver_for_constant_name(cls.NAME)) is not None: yield receiver
    @classmethod
    def writes_name(cls, node: ast.ClassDef) -> bool:
        for inner in ast.walk(node):
            if any((True for _receiver in cls.renamed_receivers(inner))): return True
            match inner:
                case ast.Name(id=name, ctx=ast.Store()) if name == cls.NAME: return True
                case ast.Subscript(slice=ast.Constant(value=key), ctx=ast.Store()) if key == cls.NAME: return True
        return False
    @classmethod
    def _class_keywords(cls, node: ast.ClassDef) -> tuple[tuple[str, str], ...]: return tuple(((keyword.name, keyword.value.value) for keyword in CallKeywords.of(node.keywords).named if isinstance(keyword.value, ast.Constant) and isinstance(keyword.value.value, str)))
    @classmethod
    def _class_defines(cls, node: ast.ClassDef, methods: Sequence[ast.FunctionDef | ast.AsyncFunctionDef]) -> tuple[str, ...]:
        return tuple(sorted({method.name for method in methods} | {target.id for statement in node.body if isinstance(statement, (ast.Assign, ast.AnnAssign)) for target in (statement.targets if isinstance(statement, ast.Assign) else (statement.target,)) if isinstance(target, ast.Name)}))
    @classmethod
    def _class_origins(cls, node: ast.ClassDef, names: QualifiedNames) -> tuple[str, ...]: return tuple((names.qualified(origin) for origin in (*node.bases, *(keyword.value for keyword in node.keywords if keyword.arg == 'metaclass'))))
    @classmethod
    def declared_class(cls, node: ast.ClassDef, names: QualifiedNames, top_level: bool, *, check_writes_name: bool=True, writes_name_override: bool | None=None) -> DeclaredClass:
        methods = [statement for statement in FunctionDefinition.within(node.body)]
        return DeclaredClass(name=node.name, line=node.lineno, base_names=tuple((name for base in node.bases if (name := cls.base_name(base)))), keywords=cls._class_keywords(node), consumed_keywords=tuple((argument.arg for method in methods if method.name == cls.SUBCLASS_HOOK for argument in (*method.args.posonlyargs[1:], *method.args.args[1:], *method.args.kwonlyargs))), slots=tuple((statement.target.id for statement, _bare in StatementValues.keyed(((statement, statement) for statement in node.body if isinstance(statement, ast.AnnAssign))).bare if isinstance(statement.target, ast.Name) and ClassVar.__name__ in ast.unparse(statement.annotation))), constants=tuple(cls.constants(node)), instance_attributes=tuple(sorted(set(cls.instance_attributes(node, methods)))), lookups=tuple((method.name for method in methods if cls.is_lookup(method, node.name))), enumerators=tuple((method.name for method in methods if cls.is_enumerator(method, node.name))), unnamed_keywords=tuple((keyword.name for keyword in CallKeywords.of(node.keywords).named if isinstance(keyword.value, ast.Constant) and keyword.value.value is None)), defines=cls._class_defines(node, methods), top_level=top_level, decorators=tuple((names.qualified(decorator) for decorator in node.decorator_list)), origins=cls._class_origins(node, names), writes_name=writes_name_override if writes_name_override is not None else cls.writes_name(node) if check_writes_name else False, class_constants=tuple(cls.class_constants(node)), stored_keywords=tuple(cls.stored_keywords(methods)))
    @classmethod
    def base_name(cls, base: ast.expr) -> str:
        match base:
            case ast.Name(id=name) | ast.Attribute(attr=name): return name
            case ast.Subscript(value=generic): return cls.base_name(generic)
        return ''
    @staticmethod
    def constants(node: ast.ClassDef) -> Iterator[tuple[str, str]]:
        for statement in node.body:
            match statement:
                case ast.Assign(targets=[ast.Name(id=name)], value=ast.Constant(value=str() as value)) | ast.AnnAssign(target=ast.Name(id=name), value=ast.Constant(value=str() as value)): yield (name, value)
    @staticmethod
    def class_constants(node: ast.ClassDef) -> Iterator[tuple[str, str]]:
        for statement in node.body:
            match statement:
                case ast.Assign(targets=[ast.Name(id=name)], value=ast.Constant(value=str() as value)): yield (name, value)
                case ast.AnnAssign(target=ast.Name(id=name), annotation=annotation, value=ast.Constant(value=str() as value)) if ClassVar.__name__ in ast.unparse(annotation): yield (name, value)
    @classmethod
    def stored_keywords(cls, methods: Sequence[ast.FunctionDef | ast.AsyncFunctionDef]) -> Iterator[str]:
        for method in methods:
            if method.name != cls.SUBCLASS_HOOK or not (positional := [*method.args.posonlyargs, *method.args.args]): continue
            cls_param = positional[0].arg
            if not (accepted := {argument.arg for argument in (*method.args.posonlyargs[1:], *method.args.args[1:], *method.args.kwonlyargs)}): continue
            found: set[str] = set()
            for inner in ast.walk(method):
                match inner:
                    case ast.Attribute(value=ast.Name(id=receiver), attr=attr, ctx=ast.Store()) if receiver == cls_param and attr in accepted: found.add(attr)
                    case ast.Call(func=ast.Name(id='setattr'), args=[ast.Name(id=receiver), ast.Constant(value=str() as attr), _]) if receiver == cls_param and attr in accepted: found.add(attr)
            yield from sorted(found)
    @staticmethod
    def instance_attributes(node: ast.ClassDef, methods: Sequence[ast.FunctionDef | ast.AsyncFunctionDef]) -> Iterator[str]:
        for statement in node.body:
            match statement:
                case ast.AnnAssign(target=ast.Name(id=name), annotation=annotation, value=None):
                    if ClassVar.__name__ not in ast.unparse(annotation): yield name
        for method in methods:
            if not (parameters := [*method.args.posonlyargs, *method.args.args]): continue
            _scanner_found = _self_attribute_write_scanner(method.body, parameters[0].arg)
            yield from _scanner_found
    @staticmethod
    def is_enumerator(function: ast.FunctionDef | ast.AsyncFunctionDef, owner: str) -> bool:
        decorated = any((isinstance(decorator, ast.Name) and decorator.id == classmethod.__name__ for decorator in function.decorator_list))
        match function.returns:
            case ast.Subscript(value=ast.Name(id=outer), slice=elements) if outer != 'type':
                return decorated and any((isinstance(inner, ast.Subscript) and isinstance(inner.value, ast.Name) and (inner.value.id == 'type') and (ast.unparse(inner.slice) in ('Self', owner)) for inner in ast.walk(elements)))
        return False
    @staticmethod
    def is_lookup(function: ast.FunctionDef | ast.AsyncFunctionDef, owner: str) -> bool:
        decorated = any((isinstance(decorator, ast.Name) and decorator.id == classmethod.__name__ for decorator in function.decorator_list))
        parameters = [*function.args.posonlyargs, *function.args.args]
        match function.returns:
            case ast.Subscript(value=ast.Name(id='type'), slice=ast.Name(id=returned) | ast.Constant(value=str() as returned)): return decorated and len(parameters) >= 2 and (returned in ('Self', owner))
        return False

class InstalledDeclaredIdentityFamily(DeclaredIdentityFamily):
    @classmethod
    def collect(cls, parsed_module: ParsedModule) -> list[ModuleDeclarations]:
        names = parsed_module.fact(QualifiedNames)
        has_name_attr = cls.NAME in parsed_module.source
        _names = names
        _has_name_attr = has_name_attr
        declared: list[DeclaredClass] = []
        for _node in parsed_module.module.body:
            match _node:
                case ast.ClassDef():
                    methods = [member for member in FunctionDefinition.within(_node.body)]
                    declared.append(DeclaredClass(name=_node.name, line=_node.lineno, base_names=(), keywords=DeclaredIdentityFamily._class_keywords(_node), consumed_keywords=(), slots=(), constants=tuple(DeclaredIdentityFamily.constants(_node)), instance_attributes=(), lookups=(), defines=DeclaredIdentityFamily._class_defines(_node, methods), top_level=True, decorators=tuple((_names.qualified(decorator) for decorator in _node.decorator_list)), origins=DeclaredIdentityFamily._class_origins(_node, _names), writes_name=DeclaredIdentityFamily.writes_name(_node) if _has_name_attr else False))
        classes = declared
        renamed: tuple[str, ...] = ()
        if has_name_attr: renamed = tuple(sorted({qualified for node in ast.walk(parsed_module.module) for receiver in cls.renamed_receivers(node) if (qualified := names.qualified(receiver))}))
        return [ModuleDeclarations(module_name=parsed_module.module_name, file_path=parsed_module.file_path, classes=tuple(classes), imports=tuple(sorted(names.imports.items())), star_imports=tuple(dict.fromkeys(cls.star_imports(parsed_module))), bound_after=tuple(sorted(ModuleReferenceScope(parsed_module.module).bound_after.items())), rebound=tuple(sorted((name for name, count in cls.module_scope_bindings(parsed_module.module).items() if count > 1))), renamed=renamed)]

@dataclass(frozen=True)
class QualifiedNames(ParsedModuleFact):
    module_name: str
    imports: dict[str, str]
    local: frozenset[str]
    @classmethod
    def derive(cls, parsed_module: ParsedModule) -> QualifiedNames: return cls(parsed_module.module_name, module_import_aliases(parsed_module), frozenset(ModuleReferenceScope(parsed_module.module).bound_after))
    def qualified(self, expression: ast.expr) -> str:
        match expression:
            case ast.Call(func=called): return self.qualified(called)
            case ast.Subscript(value=generic): return self.qualified(generic)
            case ast.Attribute(value=owner, attr=attribute): return f'{found}.{attribute}' if (found := self.qualified(owner)) else ''
            case ast.Name(id=name):
                if name in self.imports: return self.imports[name]
                if name in self.local: return f'{self.module_name}.{name}'
                if hasattr(builtins, name): return f'{builtins.__name__}.{name}'
        return ''
    def declared_name(self, annotation: ast.expr | None) -> str:
        match annotation:
            case ast.Subscript(value=qualifier, slice=inner) if TypeQualifier.qualifies(self.qualified(qualifier)): return self.declared_name(inner)
            case ast.Name(id=name): return name
        return ''

NameImport = declare_record('NameImport', [('name', 'str'), ('statement', 'int | None', None), ('created', 'str', '')])

@dataclass(frozen=True)
class ClassNameOwners:
    modules: dict[str, ModuleDeclarations]
    scanned: frozenset[str]
    STANDARD: ClassVar[frozenset[str]] = frozenset((*sys.stdlib_module_names, builtins.__name__))
    MAX_REEXPORTS: ClassVar[int] = 16
    MAX_INSTALLED: ClassVar[int] = 256
    """The most installed modules one scan reads, counted as each is read, not per round."""
    @classmethod
    def from_modules(cls, modules: Iterable[ModuleDeclarations]) -> ClassNameOwners:
        loaded = {module.module_name: module for module in modules}
        scanned = frozenset(loaded)
        scanned_roots = frozenset((name.partition('.')[0] for name in scanned))
        base_owners: ClassNameOwners | None = None
        if ScanCache.active() is not None and (base_entry := _base_declared_identities_slot()[0]) is not None: base_owners = base_entry.identities.class_names
        if base_owners is not None and base_owners.scanned == scanned:
            changed_mods = {name for name, mod in loaded.items() if (old := base_owners.modules.get(name)) is not mod and old != mod}
            if len(changed_mods) <= 64:
                for mod_name, inst_mod in base_owners.modules.items():
                    if mod_name not in scanned: loaded[mod_name] = inst_mod
                classes_cache: dict[str, DeclaredClass] = {qual: decl for qual, decl in base_owners.classes.items() if qual.rpartition('.')[0] not in changed_mods}
                imports_cache: dict[str, dict[str, str]] = dict(base_owners.imports)
                for mod_name in changed_mods:
                    mod = loaded[mod_name]
                    for declared in mod.classes:
                        if declared.top_level and declared.name not in mod.rebound: classes_cache[f'{mod_name}.{declared.name}'] = declared
                    imports_cache[mod_name] = dict(mod.imports)
                owners = cls(dict(loaded), scanned)
                owners.__dict__['scanned_roots'] = scanned_roots
                owners.__dict__['classes'] = classes_cache
                owners.__dict__['imports'] = imports_cache
                tried: set[str] = set(loaded) - scanned
                extra_missing: set[str] = set()
                for mod_name in changed_mods:
                    mod = loaded[mod_name]
                    for declared in mod.classes:
                        if declared.top_level and declared.name not in mod.rebound:
                            for origin in (*declared.decorators, *declared.origins):
                                if origin and (not owners.standard(origin)) and (owners.canonical(origin) is None): extra_missing.update((miss for miss in owners.missing_modules(origin) if miss not in tried))
                    mod_imports = imports_cache[mod_name]
                    for bound in mod.names.typed:
                        if (qualified := mod_imports.get(bound)) is not None and qualified.partition('.')[0] not in scanned_roots and (not owners.standard(qualified)) and (owners.canonical(qualified) is None):
                            extra_missing.update((miss for miss in owners.missing_modules(qualified) if miss not in tried))
                if not extra_missing: return owners
        classes_cache = {f'{module.module_name}.{declared.name}': declared for module in loaded.values() for declared in module.classes if declared.top_level and declared.name not in module.rebound}
        imports_cache = {name: dict(module.imports) for name, module in loaded.items()}
        owners = cls(dict(loaded), scanned)
        owners.__dict__['scanned_roots'] = scanned_roots
        owners.__dict__['classes'] = classes_cache
        owners.__dict__['imports'] = imports_cache
        tried = set()
        for _round in range(cls.MAX_REEXPORTS):
            if not (missing_counts := Counter((module for origin in (*owners.foreign_origins(), *owners.foreign_imports()) for module in owners.missing_modules(origin) if module not in tried))) or len(tried) >= cls.MAX_INSTALLED:
                break
            reading = [module for module, _count in sorted(missing_counts.items(), key=lambda item: (-item[1], item[0]))[:cls.MAX_INSTALLED - len(tried)]]
            tried.update(reading)
            added = False
            for module_name in reading:
                if (found := DeclaredIdentityFamily.installed(module_name)) is not None:
                    loaded[module_name] = found
                    for declared in found.classes:
                        if declared.top_level and declared.name not in found.rebound: classes_cache[f'{found.module_name}.{declared.name}'] = declared
                    imports_cache[module_name] = dict(found.imports)
                    added = True
            if added:
                owners = cls(dict(loaded), scanned)
                owners.__dict__['scanned_roots'] = scanned_roots
                owners.__dict__['classes'] = classes_cache
                owners.__dict__['imports'] = imports_cache
        return owners
    @cached_property
    def classes(self) -> dict[str, DeclaredClass]: return {f'{module.module_name}.{declared.name}': declared for module in self.modules.values() for declared in module.classes if declared.top_level and declared.name not in module.rebound}
    @cached_property
    def scanned_classes(self) -> dict[str, tuple[str, ...]]:
        found: dict[str, list[str]] = defaultdict(list)
        for qualified, declared in self.classes.items():
            if qualified.rpartition('.')[0] in self.scanned: found[declared.name].append(qualified)
        return {name: tuple(qualified) for name, qualified in found.items()}
    @cached_property
    def imports(self) -> dict[str, dict[str, str]]: return {name: dict(module.imports) for name, module in self.modules.items()}
    @cached_property
    def renamed(self) -> frozenset[str]: return frozenset(filter(None, (self.canonical(name) for module in self.modules.values() for name in module.renamed)))
    @cached_property
    def scanned_roots(self) -> frozenset[str]: return frozenset(name.partition(".")[0] for name in self.scanned)
    @cached_property
    def by_path(self) -> dict[str, ModuleDeclarations]: return {module.file_path: module for name, module in self.modules.items() if name in self.scanned}
    @cached_property
    def _dependency_graph(self) -> tuple[dict[str, frozenset[str]], dict[str, frozenset[str]]]:
        internal: dict[str, frozenset[str]] = {}
        external: dict[str, frozenset[str]] = {}
        non_third_party = self.STANDARD | self.scanned_roots
        for name in self.scanned:
            int_edges: set[str] = set()
            ext_pkgs: set[str] = set()
            for target, imported_names in self.modules[name].imported:
                if (matched_internal := (target in self.scanned)): int_edges.add(target)
                for imported_name in imported_names:
                    if (sub := f'{target}.{imported_name}') in self.scanned:
                        int_edges.add(sub)
                        matched_internal = True
                if not matched_internal and (top := target.partition('.')[0]) and (top not in non_third_party): ext_pkgs.add(top)
            for edge in tuple(int_edges):
                edge_parts = edge.split('.')
                int_edges.update((ancestor for i in range(1, len(edge_parts)) if (ancestor := '.'.join(edge_parts[:i])) in self.scanned))
            internal[name] = frozenset(int_edges)
            external[name] = frozenset(ext_pkgs)
        return (internal, external)
    @cached_property
    def _reachable_cache(self) -> dict[str, frozenset[str]]: return {}
    @cached_property
    def _transitive_external_cache(self) -> dict[str, frozenset[str]]: return {}
    def reachable_internal(self, module_name: str) -> frozenset[str]:
        if (cached := self._reachable_cache.get(module_name)) is not None: return cached
        internal, _external = self._dependency_graph
        seen: set[str] = set()
        stack = list(internal.get(module_name, ()))
        while stack:
            if (current := stack.pop()) in seen: continue
            seen.add(current)
            stack.extend(internal.get(current, ()))
        result = frozenset(seen)
        self._reachable_cache[module_name] = result
        return result
    def transitive_external(self, module_name: str) -> frozenset[str]:
        if (cached := self._transitive_external_cache.get(module_name)) is not None: return cached
        if module_name not in self.scanned: return frozenset()
        _internal, external = self._dependency_graph
        result = frozenset().union(external.get(module_name, ()), *(external.get(dep, ()) for dep in self.reachable_internal(module_name)))
        self._transitive_external_cache[module_name] = result
        return result
    def crosses_dependency_boundary(self, caller_path: str, target_paths: Iterable[str], *, is_module_spelling: bool) -> bool:
        if (caller_mod := self.by_path.get(caller_path)) is None: return False
        caller = caller_mod.module_name
        caller_reachable = self.reachable_internal(caller)
        caller_external = self.transitive_external(caller)
        targets = [target_mod.module_name for path in target_paths if (target_mod := self.by_path.get(path)) is not None]
        if not targets: return False
        for target in targets:
            if target == caller or caller.startswith(f'{target}.') or target in caller_reachable: return False
            if caller in self.reachable_internal(target): continue
            target_internal = self.reachable_internal(target)
            target_external = self.transitive_external(target)
            if not caller_reachable and target_internal: continue
            if is_module_spelling:
                if not target_external.issubset(caller_external): continue
                return False
            if not caller_external and target_external or (not caller_reachable and (not target_external.issubset(caller_external))): continue
            return False
        return True
    def foreign_origins(self) -> Iterator[str]:
        for declared in self.classes.values():
            for origin in (*declared.decorators, *declared.origins):
                if origin and (not self.standard(origin)) and (self.canonical(origin) is None): yield origin
    def foreign_imports(self) -> Iterator[str]:
        for name in self.scanned:
            imports = self.imports[name]
            for bound in self.modules[name].names.typed:
                if (qualified := imports.get(bound)) is not None and qualified.partition('.')[0] not in self.scanned_roots and (not self.standard(qualified)) and (self.canonical(qualified) is None): yield qualified
    def missing_modules(self, qualified: str) -> Iterator[str]:
        pending: list[tuple[str, int]] = [(qualified, 0)]
        seen: set[str] = {qualified}
        yielded: set[str] = set()
        while pending:
            current, depth = pending.pop(0)
            if current in self.classes or depth >= self.MAX_REEXPORTS: continue
            module, _dot, name = current.rpartition('.')
            if not module: continue
            if module not in self.modules:
                if module not in yielded:
                    yielded.add(module)
                    yield module
                continue
            if (reexported := self.imports[module].get(name)) is not None:
                if reexported not in seen:
                    seen.add(reexported)
                    pending.append((reexported, depth + 1))
                continue
            for star_module in self.modules[module].star_imports:
                if (candidate := f'{star_module}.{name}') not in seen:
                    seen.add(candidate)
                    pending.append((candidate, depth + 1))
    def canonical(self, qualified: str) -> str | None:
        cache: dict[str, str | None] | None = self.__dict__.get("_canonical_cache")
        if cache is None:
            cache = {}
            self.__dict__["_canonical_cache"] = cache
        sentinel = _MISSING_CACHE_ENTRY
        cached = cache.get(qualified, sentinel)
        if cached is not sentinel:
            return cached  # type: ignore[return-value]
        pending: list[tuple[str, int]] = [(qualified, 0)]
        seen: set[str] = {qualified}
        found: set[str] = set()
        while pending:
            current, depth = pending.pop(0)
            if current in self.classes:
                found.add(current)
                if len(found) > 1: break
                continue
            if depth >= self.MAX_REEXPORTS: continue
            module, _dot, name = current.rpartition(".")
            if not module: continue
            reexported = self.imports.get(module, {}).get(name)
            if reexported is not None:
                if reexported not in seen:
                    seen.add(reexported)
                    pending.append((reexported, depth + 1))
                continue
            mod_decl = self.modules.get(module)
            if mod_decl is not None:
                for star_module in mod_decl.star_imports:
                    candidate = f"{star_module}.{name}"
                    if candidate not in seen:
                        seen.add(candidate)
                        pending.append((candidate, depth + 1))
        result = next(iter(found)) if len(found) == 1 else None
        cache[qualified] = result
        return result
    def standard(self, qualified: str) -> bool: return (root := qualified.partition('.')[0]) in self.STANDARD and root not in self.scanned_roots
    def keeps_name(self, qualified: str, visiting: frozenset[str]=frozenset()) -> bool:
        if (cache := self.__dict__.get('_keeps_name_cache')) is None:
            cache = {}
            self.__dict__['_keeps_name_cache'] = cache
        if (cached := cache.get(qualified)) is not None: return cached
        if (declared := self.classes.get(qualified)) is None or qualified in visiting or qualified in self.renamed: return False
        if declared.writes_name:
            if not visiting: cache[qualified] = False
            return False
        if not all((self.standard(decorator) for decorator in declared.decorators)):
            if not visiting: cache[qualified] = False
            return False
        next_visiting = visiting | {qualified}
        for origin in declared.origins:
            if self.standard(origin): continue
            if (owner := self.canonical(origin)) is None or not self.keeps_name(owner, next_visiting):
                if not visiting: cache[qualified] = False
                return False
        cache[qualified] = True
        return True
    def derived_spellings(self) -> Iterator[tuple[str, str, SourceLocation]]:
        rules_by_dir: dict[str, tuple[DerivedSpelling, ...]] = {}
        for qualified, declared in self.classes.items():
            if (module_name := qualified.rpartition('.')[0]) not in self.scanned: continue
            if (rules := rules_by_dir.get((parent_dir := (module := self.modules[module_name]).file_path.rpartition('/')[0]))) is None:
                rules = DeclaredRoot.derived_spellings_for(Path(module.file_path))
                rules_by_dir[parent_dir] = rules
            if not rules: continue
            written = {*(name for name, _value in (*declared.keywords, *declared.constants)), *declared.unnamed_keywords}
            for derived in rules:
                if derived.spelling in written: continue
                for affix in self.member_affix(qualified, derived): yield (derived.spelling, derived.of(declared.name, affix), SourceLocation(module.file_path, declared.line, declared.name))
    def parents(self, qualified: str) -> tuple[str, ...]:
        if (cache := self.__dict__.get('_parents_cache')) is None:
            cache = {}
            self.__dict__['_parents_cache'] = cache
        if (cached := cache.get(qualified)) is not None: return cached
        result = tuple((found for origin in self.classes[qualified].origins if origin and (found := self.canonical(origin)) is not None))
        cache[qualified] = result
        return result
    def is_root(self, qualified: str, derived: DerivedSpelling) -> bool:
        declared = self.classes[qualified]
        return qualified != derived.family and (derived.family in self.parents(qualified) or any((name == derived.affix for name, _value in declared.keywords)))
    def _derived_roots(self, qualified: str, derived: DerivedSpelling) -> frozenset[str]:
        if (cache := self.__dict__.get('_derived_roots_cache')) is None:
            cache = {}
            self.__dict__['_derived_roots_cache'] = cache
        if (cached := cache.get((key := (qualified, derived)))) is not None: return cached
        cache[key] = frozenset()
        roots: set[str] = set()
        for parent in self.parents(qualified):
            if self.is_root(parent, derived): roots.add(parent)
            else: roots.update(self._derived_roots(parent, derived))
        result = frozenset(roots)
        cache[key] = result
        return result
    def member_affix(self, qualified: str, derived: DerivedSpelling) -> tuple[str, ...]:
        if self.is_root(qualified, derived) or len((found := self._derived_roots(qualified, derived))) != 1: return ()
        root, = found
        return (next((value for name, value in self.classes[root].keywords if name == derived.affix), ''),)
    def references(self, binding: str, literal: str) -> bool: return (owner := self.canonical(binding)) is not None and self.classes[owner].name == literal and self.keeps_name(owner)
    def importable(self, file_path: str, holding: int, literal: str, *, require_keeps_name: bool=True) -> FromImport | None:
        module = self.by_path.get(file_path)
        for statement in () if module is None else module.from_imports:
            if statement.index >= holding: continue
            source = self.modules.get(statement.module)
            bound = {} if source is None else dict(source.bound_after)
            line = bound.get(literal)
            qualified = f'{statement.module}.{literal}'
            if line is not None and (self.references(qualified, literal) if require_keeps_name else self.canonical(qualified) is not None) and any((bound.get(name, 0) > line for name in statement.names)):
                return statement
        return None
    ENUMS: ClassVar[frozenset[str]] = frozenset((f'{enum.__name__}.{name}' for name, value in vars(enum).items() if isinstance(value, type) and issubclass(value, enum.Enum) and (not value.__members__)))
    """The standard enum classes a class can extend: those with no members."""
    VALUE_ENUMS: ClassVar[frozenset[str]] = frozenset((f'{enum.__name__}.{name}' for name, value in vars(enum).items() if isinstance(value, type) and issubclass(value, enum.Enum) and (not value.__members__) and issubclass(value, str)))
    """The standard enums whose members answer `==`, `hash()`, `str()` and
    `format()` as their string values do (`StrEnum`). A `(str, Enum)` mixin's
    member is equal but formats as `Enum.MEMBER`; a plain `Enum`'s is not even
    equal. No member is its string: `type()`, `repr()`, pickling and `is` still
    tell them apart."""
    STRING_ANSWERS: ClassVar[frozenset[str]] = frozenset((method.__name__ for method in (str.__new__, str.__eq__, str.__hash__, str.__str__, str.__format__)))
    """The methods behind the answers a `VALUE_ENUMS` member shares with its
    string, and `__new__`, which decides the member's value."""
    def is_enum(self, qualified: str) -> bool: return self._is_enum_cached(qualified, frozenset())
    def _is_enum_cached(self, qualified: str, visiting: frozenset[str]) -> bool:
        if (cache := self.__dict__.get('_is_enum_cache')) is None:
            cache = {}
            self.__dict__['_is_enum_cache'] = cache
        if (cached := cache.get(qualified)) is not None: return cached
        if (declared := self.classes.get(qualified)) is None or qualified in visiting: return False
        next_visiting = visiting | {qualified}
        for origin in declared.origins:
            if origin in self.ENUMS:
                cache[qualified] = True
                return True
            if (found := self.canonical(origin)) is not None and self._is_enum_cached(found, next_visiting):
                cache[qualified] = True
                return True
        if not visiting: cache[qualified] = False
        return False
    def answers_as_string(self, qualified: str, visiting: frozenset[str]=frozenset()) -> bool:
        declared = self.classes.get(qualified)
        return False if declared is None or qualified in visiting or (not declared.origins) or (not self.STRING_ANSWERS.isdisjoint(declared.defines)) else all((origin in self.VALUE_ENUMS or ((found := self.canonical(origin)) is not None and self.answers_as_string(found, visiting | {qualified})) for origin in declared.origins))
    def reaches(self, qualified: str, standard: frozenset[str], visiting: frozenset[str]=frozenset()) -> bool:
        declared = self.classes.get(qualified)
        return False if declared is None or qualified in visiting else any((origin in standard or ((found := self.canonical(origin)) is not None and self.reaches(found, standard, visiting | {qualified})) for origin in declared.origins))
    def new_import(self, file_path: str, holding: int, literal: str, *, require_keeps_name: bool=True) -> str | None:
        module = self.by_path.get(file_path)
        if module is None or len((owners := self.scanned_classes.get(literal, ()))) != 1 or module.last_import < 0 or (holding <= module.last_import): return None
        owner, = owners
        return None if (owner_module := owner.rpartition('.')[0]) == module.module_name or (require_keeps_name and (not self.keeps_name(owner))) else None if self.imports_back(owner_module, module.module_name) else owner_module
    def imports_back(self, owner_module: str, module_name: str) -> bool:
        parts = module_name.split('.')
        running = frozenset(('.'.join(parts[:stop]) for stop in range(1, len(parts))))
        seen: set[str] = set()
        pending = [owner_module]
        for current in pending:
            current_parts = current.split('.')
            for stop in range(1, len(current_parts) + 1):
                if (runs := '.'.join(current_parts[:stop])) == module_name: return True
                if runs in running or runs not in self.scanned or runs in seen: continue
                seen.add(runs)
                for imported, names in self.modules[runs].imported:
                    submodules = [f'{imported}.{name}' for name in names]
                    if imported in running and any((submodule not in self.scanned for submodule in submodules)): return True
                    pending.extend((imported, *submodules))
        return False

_MISSING_CACHE_ENTRY: object = object()
IdentityBaselineAccumulator = declare_record('IdentityBaselineAccumulator', [('by_class_lit', 'dict[str, set[str]]', field(default_factory=lambda: defaultdict(set))), ('by_module_lit', 'dict[str, set[str]]', field(default_factory=lambda: defaultdict(set))), ('by_member_attr', 'dict[str, set[str]]', field(default_factory=lambda: defaultdict(set))), ('with_compared_word', 'set[str]', field(default_factory=set)), ('by_lookup_method', 'dict[str, set[str]]', field(default_factory=lambda: defaultdict(set))), ('by_enum_lit', 'dict[str, set[str]]', field(default_factory=lambda: defaultdict(set))), ('with_enum_value', 'set[str]', field(default_factory=set))])

class IdentitySpelling(ABC):
    tag: ClassVar[str] = ''
    rewrite_kind: ClassVar[type[IdentitySpelling]]
    'The rewrite a rewritable site of this position belongs to, one recipe per scan.'
    respects_target_import_boundary: ClassVar[bool] = False
    'Whether an unimported target module is exempt when importing it adds a cycle or third-party deps.'
    _positions_cache: ClassVar[tuple[int, dict[str, type[IdentitySpelling]]] | None] = None
    def __init_subclass__(cls, **kwargs: object) -> None:
        super().__init_subclass__(**kwargs)
        IdentitySpelling._positions_cache = None
    @classmethod
    def detail(cls, *values: str) -> tuple[str, ...]: return (cls.tag, *(str(value) for value in values))
    @classmethod
    def rewrite(cls, detail: Sequence[str], identities: DeclaredIdentities, file_path: str) -> ReferenceRewrite: return ReferenceRewrite.NONE
    @classmethod
    def rewrite_kind_for(cls, detail: Sequence[str], identities: DeclaredIdentities, file_path: str) -> type[IdentitySpelling]: return cls.rewrite_kind
    @classmethod
    def spelling(cls, detail: Sequence[str]) -> str: return repr(detail[-1])
    @classmethod
    def _all_tagged_subclasses(cls) -> list[type[IdentitySpelling]]:
        found: list[type[IdentitySpelling]] = []
        seen: set[type[IdentitySpelling]] = set()
        pending: list[type[IdentitySpelling]] = list(cls.__subclasses__())
        while pending:
            if (sub := pending.pop()) in seen: continue
            seen.add(sub)
            if sub.tag: found.append(sub)
            pending.extend(sub.__subclasses__())
        return found
    @classmethod
    def positions(cls) -> dict[str, type[IdentitySpelling]]:
        if (cached := cls._positions_cache) is not None: return cached[1]
        tagged = cls._all_tagged_subclasses()
        mapping = {position.tag: position for position in tagged}
        cls._positions_cache = (len(tagged), mapping)
        return mapping
    @classmethod
    def index_baseline_site(cls, site: RestatingSite, module_name: str, accumulator: IdentityBaselineAccumulator) -> None: """Record one collected site into its per-tag baseline invalidation buckets."""
    @classmethod
    @abstractmethod
    def resolve(cls, site: RestatingSite, identities: DeclaredIdentities) -> ResolvedIdentity | None: raise NotImplementedError

ResolvedIdentity = declare_record('ResolvedIdentity', [('identity', 'str'), ('declared_at', 'tuple[SourceLocation, ...]')], namespace={'restated_by': lambda self, site: replace(site, group=self.identity)})
DirectRewriteIdentitySpelling = declare_member('DirectRewriteIdentitySpelling', (IdentitySpelling,), rewrite=classmethod(lambda cls, detail, identities, file_path: ReferenceRewrite(detail[1])))
ClassLiteralSpelling = declare_member('ClassLiteralSpelling', (IdentitySpelling,), class_literal_tags=classmethod(lambda cls: frozenset((position.tag for position in cls._all_tagged_subclasses()))), resolve=classmethod(lambda cls, site, identities: identities.class_named(site.detail[-1])), index_baseline_site=classmethod(lambda cls, site, module_name, accumulator: (accumulator.by_class_lit[site.detail[-1]].add(module_name), None)[1]))
TypeSpelling = declare_member('TypeSpelling', (DirectRewriteIdentitySpelling, ClassLiteralSpelling), tag='type')

class LazyAnnotationSpelling(DirectRewriteIdentitySpelling, ClassLiteralSpelling):
    tag = 'annotation'
    @classmethod
    def resolve(cls, site, identities): return None if not ReferenceRewrite.LAZY_INTERPRETER.rewritable(DeclaredInterpreter.of(Path(site.file_path))) else super().resolve(site, identities)

TypeSpelling.rewrite_kind = TypeSpelling
LazyAnnotationSpelling.rewrite_kind = TypeSpelling
WordSpelling = declare_member('WordSpelling', (ClassLiteralSpelling,), tag='word', rewrite=classmethod(lambda cls, detail, identities, file_path: ClassNameSpelling.rewrite(detail, identities, file_path)))

class ComparedWordSpelling(ClassLiteralSpelling):
    tag = 'compared word'
    @classmethod
    def index_baseline_site(cls, site: RestatingSite, module_name: str, accumulator: IdentityBaselineAccumulator) -> None:
        super().index_baseline_site(site, module_name, accumulator)
        accumulator.with_compared_word.add(module_name)
    @classmethod
    def rewrite(cls, detail, identities, file_path): return (class_rw := ClassNameSpelling.rewrite(detail, identities, file_path)).rewrite(class_rw, identities, detail, file_path)
    @classmethod
    def rewrite_kind_for(cls, detail, identities, file_path): return ClassNameSpelling if ClassNameSpelling.rewrite(detail, identities, file_path) is not ReferenceRewrite.NONE else MemberSpelling
    @classmethod
    def resolve(cls, site, identities): return identities.class_named((literal := site.detail[-1])) or identities.member_named(literal)

class ClassNameSpelling(ClassLiteralSpelling):
    tag = 'class name'
    @classmethod
    def rewrite(cls, detail, identities, file_path):
        binding, holding, literal = detail[-3:]
        owners = identities.class_names
        if binding and owners.references(binding, literal): return ReferenceRewrite.ANY_INTERPRETER
        if not holding: return ReferenceRewrite.NONE
        module = owners.by_path.get(file_path)
        uniform = None if module is None else module.names.uniform_from_by_name.get(literal)
        if (statement := owners.importable(file_path, int(holding), literal)) is not None:
            target = owners.canonical(f'{statement.module}.{literal}')
            if uniform is None or owners.canonical(uniform) == target: return ReferenceRewrite.ANY_INTERPRETER
        if (created := owners.new_import(file_path, int(holding), literal)) is not None:
            target = owners.canonical(f'{created}.{literal}')
            if uniform is None or owners.canonical(uniform) == target: return ReferenceRewrite.ANY_INTERPRETER
        return ReferenceRewrite.NONE

@dataclass(frozen=True)
class Receiver:
    text: str
    name: str
    class_object: str
    instance: str
    def detail(self) -> tuple[str, ...]: return (self.text, self.name, self.class_object, self.instance)
    @classmethod
    def from_detail(cls, detail: Sequence[str]) -> Receiver:
        text, name, class_object, instance = detail
        return cls(text, name, class_object, instance)

MemberAttributeSpelling = declare_member('MemberAttributeSpelling', (IdentitySpelling,), index_baseline_site=classmethod(lambda cls, site, module_name, accumulator: (accumulator.by_member_attr[site.detail[1]].add(module_name), None)[1]))

class MemberSpelling(MemberAttributeSpelling):
    tag = 'member'
    @classmethod
    def rewrite(cls, detail, identities, file_path): return ReferenceRewrite.ANY_INTERPRETER if identities.member_spelling_reference(detail, file_path) is not None else ReferenceRewrite.NONE
    @classmethod
    def resolve(cls, site, identities):
        _tag, attribute, *receiver, _holding, literal = site.detail
        return None if (found := identities.member_attribute(attribute, Receiver.from_detail(receiver))) is None else found.spelled(literal)

class FlattenedSpelling(MemberAttributeSpelling):
    tag = 'flattened'
    @classmethod
    def spelling(cls, detail):
        _tag, attribute, text, *_receiver = detail
        return f'{text}.{attribute}'
    @classmethod
    def resolve(cls, site, identities):
        _tag, attribute, *receiver = site.detail
        if (found := identities.member_attribute(attribute, (read := Receiver.from_detail(receiver)))) is None: return None
        if (resolved := identities.resolved_class(read)):
            if not (own := tuple((location for _value, location in identities.own_spellings(resolved, found)))) and resolved in identities.classes: own = identities.classes[resolved]
            declared_at = own[:LISTED_DECLARATIONS]
        else: declared_at = ()
        return found.read_off(read.text, identities.reads_any_member(read, found), declared_at=declared_at)

ModuleSpelling = declare_member('ModuleSpelling', (DirectRewriteIdentitySpelling,), tag='module', respects_target_import_boundary=True, index_baseline_site=classmethod(lambda cls, site, module_name, accumulator: (accumulator.by_module_lit[site.detail[-1]].add(module_name), None)[1]), resolve=classmethod(lambda cls, site, identities: identities.module_named(site.detail[-1])))
ModuleSpelling.rewrite_kind = ModuleSpelling
ClassNameSpelling.rewrite_kind = ClassNameSpelling
WordSpelling.rewrite_kind = ClassNameSpelling
ComparedWordSpelling.rewrite_kind = ClassNameSpelling
MemberSpelling.rewrite_kind = MemberSpelling

class LookupSpelling(IdentitySpelling):
    tag = 'lookup'
    REGISTRY: ClassVar[str] = '__registry__'
    @classmethod
    def index_baseline_site(cls, site: RestatingSite, module_name: str, accumulator: IdentityBaselineAccumulator) -> None: accumulator.by_lookup_method[site.detail[2]].add(module_name)
    @classmethod
    def rewrite(cls, detail, identities, file_path):
        _tag, receiver, _method, holding, reads, literal = detail
        return ReferenceRewrite.NONE if not holding or identities.enumerates(receiver, frozenset(reads.split(','))) else ReferenceRewrite.NONE if (member := identities.own_member(receiver, literal)) is None or identities.class_import(file_path, int(holding), member) is None else ReferenceRewrite.ANY_INTERPRETER
    @classmethod
    def resolve(cls, site, identities):
        _tag, receiver, method, _holding, _reads, literal = site.detail
        return identities.member_looked_up(receiver, method, literal)

LookupSpelling.rewrite_kind = LookupSpelling

class EnumValueSpelling(IdentitySpelling):
    tag = 'enum value'
    @classmethod
    def index_baseline_site(cls, site: RestatingSite, module_name: str, accumulator: IdentityBaselineAccumulator) -> None:
        accumulator.by_enum_lit[site.detail[-1]].add(module_name)
        accumulator.with_enum_value.add(module_name)
    @classmethod
    def rewrite(cls, detail, identities, file_path):
        _tag, holding, name, literal = detail
        member = identities.typed_member(file_path, name, literal)
        return ReferenceRewrite.NONE if not holding or member is None else ReferenceRewrite.NONE if not identities.class_names.answers_as_string(member.enum) else ReferenceRewrite.NONE if not identities.binds(file_path, int(holding), name) else ReferenceRewrite.ANY_INTERPRETER
    @classmethod
    def resolve(cls, site, identities):
        _tag, _holding, name, literal = site.detail
        return None if (member := identities.typed_member(site.file_path, name, literal)) is None else member.resolved()

EnumValueSpelling.rewrite_kind = EnumValueSpelling
EnumMember = declare_record('EnumMember', [('enum', 'str'), ('member', 'str'), ('declared_at', 'SourceLocation')], namespace={'names_member': staticmethod(lambda name: not name.startswith('__') and (not (name.startswith('_') and name.endswith('_')))), 'resolved': lambda self: ResolvedIdentity(f"enum member `{self.enum.rpartition('.')[2]}.{self.member}`", (self.declared_at,))})
# A finding names this many declaring sites of one identity.
LISTED_DECLARATIONS = 4

@dataclass(frozen=True)
class MemberSpellings:
    attribute: str
    families: tuple[tuple[str, tuple[tuple[str, SourceLocation], ...]], ...]
    family_bases: frozenset[str]
    declared_by_keyword: bool
    slotted: bool
    declared_at: tuple[SourceLocation, ...]
    @cached_property
    def members(self) -> tuple[tuple[str, SourceLocation], ...]: return tuple(dict.fromkeys((member for _base, group in self.families for member in group)))
    @cached_property
    def member_set(self) -> frozenset[tuple[str, SourceLocation]]: return frozenset(self.members)
    @cached_property
    def member_values(self) -> frozenset[str]: return frozenset((value for value, _location in self.members))
    def families_spelling(self, literals: Iterable[str]) -> tuple[tuple[str, tuple[tuple[str, SourceLocation], ...]], ...]:
        wanted = frozenset(literals)
        return tuple(((base, group) for base, group in self.families if any((value in wanted for value, _location in group))))
    @property
    def identity(self) -> str: return f'the `{self.attribute}` spelling of a family member'
    CODEC_BOUNDARY = ' (codec boundary: needs judgment — the one wire decode may spell the tag)'
    def read_off(self, receiver: str, any_member: bool, *, declared_at: tuple[SourceLocation, ...] | None=None) -> ResolvedIdentity | None:
        return None if not self.declared_by_keyword else ResolvedIdentity(f"{self.identity}, read off `{receiver}` as text{(self.CODEC_BOUNDARY if any_member else '')}", self.declared_at[:LISTED_DECLARATIONS] if declared_at is None else declared_at)
    def spelled(self, literal: str) -> ResolvedIdentity | None: return self.spelled_among(literal, self.members)
    def spelled_among(self, literal: str, members: tuple[tuple[str, SourceLocation], ...]) -> ResolvedIdentity | None:
        return None if not (named := tuple(dict.fromkeys((location for value, location in members if value == literal)))) and (not self.declared_by_keyword) else ResolvedIdentity(f"{self.identity} {literal!r} ({(' and '.join((f'`{location.symbol}`' for location in named)) if named else 'a member whose spelling the family derives')})", (named or self.declared_at)[:LISTED_DECLARATIONS])

_DeclaredIdentitiesBaseline = declare_record('_DeclaredIdentitiesBaseline', [('by_path', 'dict[str, ModuleDeclarations]'), ('identities', 'DeclaredIdentities'), ('path_order', 'dict[str, int]'), ('paths_by_class_name', 'dict[str, tuple[str, ...]]')])

@ScanCache.cached
def _base_declared_identities_slot() -> list[_DeclaredIdentitiesBaseline | None]: return [None]

@dataclass(frozen=True)
class DeclaredIdentities:
    classes: dict[str, tuple[SourceLocation, ...]]
    modules: dict[str, SourceLocation]
    members: dict[str, MemberSpellings]
    lookups: dict[str, tuple[str, ...]]
    bases: dict[str, tuple[str, ...]]
    instance_attributes: dict[str, frozenset[str]]
    class_names: ClassNameOwners
    enumerators: dict[str, tuple[str, ...]] = field(default_factory=dict)
    enum_values: dict[str, tuple[EnumMember, ...]] = field(default_factory=dict)
    carriers: dict[tuple[str, str, str], tuple[str, ...]] = field(default_factory=dict)
    covered: dict[tuple[str, str, str], tuple[tuple[str, str], ...]] = field(default_factory=dict)
    rewritten_files: dict[str, tuple[str, ...]] = field(default_factory=dict)
    @classmethod
    def from_projection_groups(cls, groups: Mapping[type, Sequence[object]]) -> DeclaredIdentities: return cls.from_modules(DeclaredIdentityFamily.modules_in(groups))
    @classmethod
    def from_modules(cls, modules: Iterable[ModuleDeclarations]) -> DeclaredIdentities:
        modules = tuple(modules)
        base_entry: _DeclaredIdentitiesBaseline | None = None
        if ScanCache.active() is not None and (base_entry := _base_declared_identities_slot()[0]) is not None:
            base_by_path = base_entry.by_path
            base_identities = base_entry.identities
            changed_mods: list[ModuleDeclarations] = []
            cur_paths: set[str] = set()
            for m in modules:
                cur_paths.add(m.file_path)
                if (old_m := base_by_path.get(m.file_path)) is m or (old_m is not None and (old_m.module_name, old_m.classes, old_m.imports, old_m.star_imports, old_m.renamed, old_m.imported) == (m.module_name, m.classes, m.imports, m.star_imports, m.renamed, m.imported)):
                    continue
                changed_mods.append(m)
            removed_paths = frozenset() if len(cur_paths) == len(base_by_path) and (not any((m.file_path not in base_by_path for m in changed_mods))) else frozenset((p for p in base_by_path if p not in cur_paths))
            if not changed_mods and (not removed_paths): return base_identities
            if len(changed_mods) + len(removed_paths) <= 64:
                base_id = base_entry.identities
                _base_by_path = base_entry.by_path
                _class_names = ClassNameOwners.from_modules(modules)
                cur_by_path = {_m.file_path: _m for _m in modules}
                _path_order = {_m.file_path: _idx for _idx, _m in enumerate(modules)}
                members_may_change = bool(removed_paths)
                affected_names: set[str] = {_item for path in removed_paths for _item in (_declared_2.name for _declared_2 in _base_by_path[path].classes)}
                for _mod in changed_mods:
                    if (old_mod := _base_by_path.get(_mod.file_path)) is None: members_may_change = True
                    else:
                        if len(old_mod.classes) != len(_mod.classes) or any((oc.name != nc.name or oc.line != nc.line or oc.base_names != nc.base_names or (oc.keywords != nc.keywords) or (oc.consumed_keywords != nc.consumed_keywords) or (oc.slots != nc.slots) or (oc.constants != nc.constants) or (oc.unnamed_keywords != nc.unnamed_keywords) or (oc.origins != nc.origins) or (oc.top_level != nc.top_level) for oc, nc in zip(old_mod.classes, _mod.classes, strict=True))):
                            members_may_change = True
                        affected_names.update((_declared_2.name for _declared_2 in old_mod.classes))
                    affected_names.update((_declared_2.name for _declared_2 in _mod.classes))
                _classes = dict(base_id.classes)
                _lookups = dict(base_id.lookups)
                _enumerators = dict(base_id.enumerators)
                _bases = dict(base_id.bases)
                _instance_attributes = dict(base_id.instance_attributes)
                changed_by_name: dict[str, list[str]] = defaultdict(list)
                for _mod in changed_mods:
                    seen_local: set[str] = set()
                    for _declared_2 in _mod.classes:
                        if _declared_2.name not in seen_local:
                            seen_local.add(_declared_2.name)
                            changed_by_name[_declared_2.name].append(_mod.file_path)
                for cname in affected_names:
                    cand_paths: set[str] = {_p for _p in base_entry.paths_by_class_name.get(cname, ()) if _p in cur_by_path}
                    cand_paths.update(changed_by_name.get(cname, ()))
                    c_locs: list[SourceLocation] = []
                    c_lookups: set[str] = set()
                    c_enums: set[str] = set()
                    c_bases: set[str] = set()
                    c_inst: set[str] = set()
                    for _p in sorted(cand_paths, key=_path_order.__getitem__):
                        _mod = cur_by_path[_p]
                        for _declared_2 in _mod.classes:
                            if _declared_2.name == cname:
                                c_locs.append(SourceLocation(_mod.file_path, _declared_2.line, _declared_2.name))
                                c_lookups.update(_declared_2.lookups)
                                c_enums.update(_declared_2.enumerators)
                                c_bases.update(_declared_2.base_names)
                                c_inst.update(_declared_2.instance_attributes)
                    if c_locs:
                        _classes[cname] = tuple(c_locs)
                        _lookups[cname] = tuple(sorted(c_lookups))
                        _enumerators[cname] = tuple(sorted(c_enums))
                        _bases[cname] = tuple(sorted(c_bases))
                        _instance_attributes[cname] = frozenset(c_inst)
                    else:
                        _classes.pop(cname, None)
                        _lookups.pop(cname, None)
                        _enumerators.pop(cname, None)
                        _bases.pop(cname, None)
                        _instance_attributes.pop(cname, None)
                _module_locations = dict(base_id.modules)
                for path in removed_paths: _module_locations.pop(_base_by_path[path].module_name, None)
                for _mod in changed_mods:
                    if (old_mod := _base_by_path.get(_mod.file_path)) is not None and old_mod.module_name != _mod.module_name: _module_locations.pop(old_mod.module_name, None)
                    _module_locations[_mod.module_name] = SourceLocation(_mod.file_path, 1, _mod.module_name)
                enum_values = cls.enum_values_of(_class_names)
                if not members_may_change:
                    return cls(classes=_classes, modules=_module_locations, members=base_id.members, lookups=_lookups, bases=_bases, instance_attributes=_instance_attributes, class_names=_class_names, enumerators=_enumerators, enum_values=enum_values)
                _siblings: dict[tuple[str, str, bool], list[tuple[str, SourceLocation]]] = defaultdict(list)
                _consumers: dict[str, list[SourceLocation]] = defaultdict(list)
                _slots: dict[str, list[SourceLocation]] = defaultdict(list)
                _explicit: list[tuple[str, str, SourceLocation]] = []
                for _module in modules:
                    for _declared_2 in _module.classes:
                        if not _declared_2.consumed_keywords and (not _declared_2.slots) and (not _declared_2.keywords) and (not _declared_2.constants): continue
                        _location_2 = SourceLocation(_module.file_path, _declared_2.line, _declared_2.name)
                        for _keyword in _declared_2.consumed_keywords: _consumers[_keyword].append(_location_2)
                        for slot_name in _declared_2.slots: _slots[slot_name].append(_location_2)
                        for _by_keyword, _spellings in ((True, _declared_2.keywords), (False, _declared_2.constants)):
                            for _attribute, _value_2 in _spellings:
                                _explicit.append((_attribute, _value_2, _location_2))
                                for _base_2 in _declared_2.base_names: _siblings[_attribute, _base_2, _by_keyword].append((_value_2, _location_2))
                _families: dict[str, list[tuple[str, tuple[tuple[str, SourceLocation], ...]]]] = defaultdict(list)
                _family_bases: dict[str, set[str]] = defaultdict(set)
                _keyword_attributes: set[str] = set(_consumers)
                for (_attribute, _base_2, _by_keyword), _group in _siblings.items():
                    if len((_values := [_value_2 for _value_2, __location in _group])) >= 2 and len(set(_values)) == len(_values) and (not cls.protocol_name(_attribute)):
                        _families[_attribute].append((_base_2, tuple(_group)))
                        _family_bases[_attribute].add(_base_2)
                        if _by_keyword: _keyword_attributes.add(_attribute)
                for _declaring_by_attribute in (_consumers, _slots):
                    for _attribute, _declaring in _declaring_by_attribute.items():
                        if not cls.protocol_name(_attribute): _family_bases[_attribute].update((_location_2.symbol for _location_2 in _declaring))
                return cls(classes=_classes, modules=_module_locations, members={_attribute: MemberSpellings(attribute=_attribute, families=tuple(_families[_attribute]), family_bases=frozenset(_found), declared_by_keyword=_attribute in _keyword_attributes, slotted=_attribute in _slots, declared_at=(*_consumers.get(_attribute, ()), *_slots.get(_attribute, ()), *(_location_2 for __base, _group in _families[_attribute] for __value, _location_2 in _group))) for _attribute, _found in _family_bases.items()}, lookups=_lookups, bases=_bases, instance_attributes=_instance_attributes, class_names=_class_names, enumerators=_enumerators, enum_values=enum_values).with_family_values((*_explicit, *_class_names.derived_spellings()))
        class_names = ClassNameOwners.from_modules(modules)
        classes: dict[str, list[SourceLocation]] = defaultdict(list)
        module_locations: dict[str, SourceLocation] = {}
        siblings: dict[tuple[str, str, bool], list[tuple[str, SourceLocation]]] = defaultdict(list)
        consumers: dict[str, list[SourceLocation]] = defaultdict(list)
        slots: dict[str, list[SourceLocation]] = defaultdict(list)
        lookups: dict[str, set[str]] = defaultdict(set)
        enumerators: dict[str, set[str]] = defaultdict(set)
        bases: dict[str, set[str]] = defaultdict(set)
        instance_attributes: dict[str, set[str]] = defaultdict(set)
        explicit: list[tuple[str, str, SourceLocation]] = []
        for module in modules:
            module_locations[module.module_name] = SourceLocation(module.file_path, 1, module.module_name)
            for declared in module.classes:
                location = SourceLocation(module.file_path, declared.line, declared.name)
                classes[declared.name].append(location)
                lookups[declared.name].update(declared.lookups)
                enumerators[declared.name].update(declared.enumerators)
                bases[declared.name].update(declared.base_names)
                instance_attributes[declared.name].update(declared.instance_attributes)
                for keyword in declared.consumed_keywords: consumers[keyword].append(location)
                for slot in declared.slots: slots[slot].append(location)
                for by_keyword, spellings in ((True, declared.keywords), (False, declared.constants)):
                    for attribute, value in spellings:
                        explicit.append((attribute, value, location))
                        for base in declared.base_names: siblings[attribute, base, by_keyword].append((value, location))
        families: dict[str, list[tuple[str, tuple[tuple[str, SourceLocation], ...]]]] = defaultdict(list)
        family_bases: dict[str, set[str]] = defaultdict(set)
        keyword_attributes: set[str] = set(consumers)
        for (attribute, base, by_keyword), group in siblings.items():
            if len((values := [value for value, _location in group])) >= 2 and len(set(values)) == len(values) and (not cls.protocol_name(attribute)):
                families[attribute].append((base, tuple(group)))
                family_bases[attribute].add(base)
                if by_keyword: keyword_attributes.add(attribute)
        for declaring_by_attribute in (consumers, slots):
            for attribute, declaring in declaring_by_attribute.items():
                if not cls.protocol_name(attribute): family_bases[attribute].update((location.symbol for location in declaring))
        built = cls(classes={name: tuple(found) for name, found in classes.items()}, modules=module_locations, members={attribute: MemberSpellings(attribute=attribute, families=tuple(families[attribute]), family_bases=frozenset(found), declared_by_keyword=attribute in keyword_attributes, slotted=attribute in slots, declared_at=(*consumers.get(attribute, ()), *slots.get(attribute, ()), *(location for _base, group in families[attribute] for _value, location in group))) for attribute, found in family_bases.items()}, lookups={name: tuple(sorted(found)) for name, found in lookups.items()}, bases={name: tuple(sorted(found)) for name, found in bases.items()}, instance_attributes={name: frozenset(found) for name, found in instance_attributes.items()}, class_names=class_names, enumerators={name: tuple(sorted(found)) for name, found in enumerators.items()}, enum_values=cls.enum_values_of(class_names)).with_family_values((*explicit, *class_names.derived_spellings()))
        if ScanCache.active() is not None and len(modules) >= 20 and ((slot := _base_declared_identities_slot())[0] is None):
            by_path: dict[str, ModuleDeclarations] = {}
            path_order: dict[str, int] = {}
            paths_by_name: dict[str, list[str]] = defaultdict(list)
            for idx, mod in enumerate(modules):
                by_path[mod.file_path] = mod
                path_order[mod.file_path] = idx
                seen_in_mod: set[str] = set()
                for _declared in mod.classes:
                    if _declared.name not in seen_in_mod:
                        seen_in_mod.add(_declared.name)
                        paths_by_name[_declared.name].append(mod.file_path)
            slot[0] = _DeclaredIdentitiesBaseline(by_path=by_path, identities=built, path_order=path_order, paths_by_class_name={k: tuple(v) for k, v in paths_by_name.items()})
        return built
    @staticmethod
    def enum_values_of(owners: ClassNameOwners) -> dict[str, tuple[EnumMember, ...]]:
        found: dict[str, list[EnumMember]] = defaultdict(list)
        for qualified, declared in owners.classes.items():
            if not declared.constants or not owners.is_enum(qualified): continue
            location = SourceLocation(owners.modules[qualified.rpartition('.')[0]].file_path, declared.line, declared.name)
            for member, value in declared.constants:
                if EnumMember.names_member(member): found[value].append(EnumMember(qualified, member, location))
        return {value: tuple(members) for value, members in found.items()}
    def enum_named(self, file_path: str, name: str) -> str: return '' if (bound := (None if (module := self.class_names.by_path.get(file_path)) is None else module.names.by_name.get(name))) is None else found if (found := self.class_names.canonical(bound[1])) is not None and self.class_names.is_enum(found) else ''
    def typed_member(self, file_path: str, name: str, literal: str) -> EnumMember | None:
        enum = self.enum_named(file_path, name)
        return next((member for member in self.enum_values.get(literal, ()) if enum and member.enum == enum), None)
    def binds(self, file_path: str, holding: int, name: str) -> bool:
        if (module := self.class_names.by_path.get(file_path)) is None: return False
        binding, _unbound = module.names.reference(holding, name)
        return bool(binding) and self.class_names.canonical(binding) == self.enum_named(file_path, name)
    def with_family_values(self, explicit: Iterable[tuple[str, str, SourceLocation]]) -> DeclaredIdentities:
        added: dict[str, dict[str, list[tuple[str, SourceLocation]]]] = defaultdict(lambda: defaultdict(list))
        for attribute, value, location in explicit:
            if (spellings := self.members.get(attribute)) is not None and (spellings.declared_by_keyword or spellings.slotted) and ((value, location) not in spellings.member_set) and ((base := self.family_base(location.symbol, spellings)) is not None):
                added[attribute][base].append((value, location))
        return replace(self, members={attribute: replace(spellings, families=(*spellings.families, *((base, tuple(group)) for base, group in added.get(attribute, {}).items()))) for attribute, spellings in self.members.items()})
    @staticmethod
    def protocol_name(name: str) -> bool: return len(name) > 4 and name.startswith('__') and name.endswith('__')
    def member_named(self, literal: str) -> ResolvedIdentity | None: return None if self.protocol_name(literal) else next((spellings.spelled(literal) for spellings in self.members.values() if literal in spellings.member_values), None)
    def class_named(self, name: str) -> ResolvedIdentity | None: return None if (declared := self.classes.get(name)) is None else ResolvedIdentity(f'class `{name}`', declared[:LISTED_DECLARATIONS])
    def module_named(self, name: str) -> ResolvedIdentity | None: return None if (declared := self.modules.get(name)) is None else ResolvedIdentity(f'module `{name}`', (declared,))
    @cached_property
    def all_lookup_methods(self) -> frozenset[str]: return frozenset((method for methods in self.lookups.values() for method in methods))
    @cached_property
    def all_instance_attribute_names(self) -> frozenset[str]: return frozenset((attr for attrs in self.instance_attributes.values() for attr in attrs))
    def ancestors(self, name: str) -> tuple[str, ...]:
        if (cache := self.__dict__.get('_ancestors_cache')) is None:
            cache = {}
            self.__dict__['_ancestors_cache'] = cache
        if (cached := cache.get(name)) is not None: return cached
        found = {name: None}
        frontier = [name]
        for current in frontier:
            for base in self.bases.get(current, ()):
                if base not in found:
                    found[base] = None
                    frontier.append(base)
        result = tuple(found)
        cache[name] = result
        return result
    def family_base(self, name: str, spellings: MemberSpellings) -> str | None: return next((ancestor for ancestor in self.ancestors(name) if ancestor in spellings.family_bases), None)
    def in_family(self, name: str, spellings: MemberSpellings) -> bool: return self.family_base(name, spellings) is not None
    def per_object(self, name: str, attribute: str) -> bool: return any((attribute in self.instance_attributes.get(ancestor, ()) for ancestor in self.ancestors(name)))
    def member_attribute(self, attribute: str, receiver: Receiver) -> MemberSpellings | None:
        if (spellings := self.members.get(attribute)) is None: return None
        for class_object in (receiver.name, receiver.class_object):
            if class_object in self.classes: return spellings if self.in_family(class_object, spellings) else None
        return (spellings if self.in_family(receiver.instance, spellings) and (not self.per_object(receiver.instance, attribute)) else None) if receiver.instance in self.classes else None if attribute in self.all_instance_attribute_names else spellings if spellings.members else None
    def resolved_class(self, receiver: Receiver) -> str: return next((name for name in (receiver.name, receiver.class_object, receiver.instance) if name in self.classes), '')
    def reads_any_member(self, receiver: Receiver, spellings: MemberSpellings) -> bool: return not (resolved := self.resolved_class(receiver)) or resolved in spellings.family_bases
    def own_spellings(self, receiver: str, spellings: MemberSpellings) -> tuple[tuple[str, SourceLocation], ...]: return () if not self.in_family(receiver, spellings) else tuple(((value, location) for value, location in spellings.members if receiver in self.ancestors(location.symbol)))
    def own_members(self, receiver: str) -> Iterator[tuple[str, SourceLocation]]:
        for spellings in self.members.values(): yield from self.own_spellings(receiver, spellings)
    def own_member(self, receiver: str, literal: str) -> str | None:
        found = {f'{module.module_name}.{location.symbol}' for value, location in self.own_members(receiver) if value == literal and (module := self.class_names.by_path.get(location.file_path)) is not None}
        return next(iter(found)) if len(found) == 1 else None
    def enumerates(self, receiver: str, reads: frozenset[str]) -> bool: return not reads.isdisjoint({LookupSpelling.REGISTRY, *(name for ancestor in self.ancestors(receiver) for name in self.enumerators.get(ancestor, ()))})
    def _keyword_exposed_as_attribute(self, qualified: str, attribute: str) -> bool:
        owners = self.class_names
        seen: set[str] = set()
        frontier = [qualified]
        while frontier:
            if (current := frontier.pop()) in seen: continue
            seen.add(current)
            if (declared := owners.classes.get(current)) is None: continue
            if attribute in declared.stored_keywords: return True
            declared_family_name = DeclaredFamily.__name__
            if attribute == 'declared_name' and any((origin == declared_family_name or origin.endswith(f'.{declared_family_name}') for origin in declared.origins)): return True
            frontier.extend(owners.parents(current))
        if (module := owners.modules.get(qualified.rpartition('.')[0])) is not None:
            for derived in DeclaredRoot.derived_spellings_for(Path(module.file_path)):
                if derived.spelling == attribute and owners.member_affix(qualified, derived): return True
        return False
    def proves_member_attribute(self, qualified: str, attribute: str, literal: str) -> bool:
        if (declared := self.class_names.classes.get(qualified)) is None or not declared.top_level or self.class_names.is_enum(qualified): return False
        if (attribute, literal) in (declared.class_constants if any((d == 'dataclass' or d.endswith('.dataclass') for d in declared.decorators)) else declared.constants) or ((attribute, literal) in declared.keywords and self._keyword_exposed_as_attribute(qualified, attribute)):
            return True
        if (module := self.class_names.modules.get(qualified.rpartition('.')[0])) is not None:
            for derived in DeclaredRoot.derived_spellings_for(Path(module.file_path)):
                if derived.spelling == attribute and any((derived.of(declared.name, affix) == literal for affix in self.class_names.member_affix(qualified, derived))): return True
        return False
    def _resolve_single_class_owner(self, pairs: set[tuple[str, str]], literal: str, subject_attr: str) -> tuple[str, str] | None:
        if not pairs: return None
        if len(pairs) == 1: return next(iter(pairs))
        if len((classes := {qualified for _attr, qualified in pairs})) != 1: return None
        qualified, = classes
        return (subject_attr, qualified) if subject_attr and (subject_attr, qualified) in pairs else None if not (proved := [(attr, qual) for attr, qual in pairs if self.proves_member_attribute(qual, attr, literal)]) else proved[0] if len(proved) == 1 else sorted([pair for pair in proved if self.members[pair[0]].declared_by_keyword] or proved)[0]
    def _select_compared_member_owner(self, literal: str, subject_attr: str) -> tuple[str, str] | None:
        if subject_attr and (attr_spellings := self.members.get(subject_attr)) is not None and (literal in attr_spellings.member_values):
            attr_owners = {(subject_attr, f'{module.module_name}.{location.symbol}') for value, location in attr_spellings.members if value == literal and (module := self.class_names.by_path.get(location.file_path)) is not None}
            if attr_owners: return self._resolve_single_class_owner(attr_owners, literal, subject_attr)
        keyword_owners = {(spellings.attribute, f'{module.module_name}.{location.symbol}') for spellings in self.members.values() if spellings.declared_by_keyword and literal in spellings.member_values for value, location in spellings.members if value == literal and (module := self.class_names.by_path.get(location.file_path)) is not None}
        if keyword_owners: return self._resolve_single_class_owner(keyword_owners, literal, subject_attr)
        owners_with_attr = {(spellings.attribute, f'{module.module_name}.{location.symbol}') for spellings in self.members.values() if literal in spellings.member_values for value, location in spellings.members if value == literal and (module := self.class_names.by_path.get(location.file_path)) is not None}
        return self._resolve_single_class_owner(owners_with_attr, literal, subject_attr)
    def member_spelling_reference(self, detail: Sequence[str], file_path: str) -> tuple[str, NameImport] | None:
        if (tag := detail[0]) == MemberSpelling.tag:
            _tag, attribute, *receiver_detail, holding, literal = detail
            if not holding or (spellings := self.member_attribute(attribute, (receiver := Receiver.from_detail(receiver_detail)))) is None: return None
            resolved = self.resolved_class(receiver)
            owners = {f'{module.module_name}.{location.symbol}' for value, location in (self.own_spellings(resolved, spellings) if resolved else ()) or spellings.members if value == literal and (module := self.class_names.by_path.get(location.file_path)) is not None}
            if len(owners) != 1 or receiver.name == (owner_name := (qualified := next(iter(owners))).rpartition('.')[2]) or (receiver.text == 'cls' and receiver.class_object == owner_name): return None
        elif tag == ComparedWordSpelling.tag:
            _tag, holding, subject_receiver, subject_attr, _binding, _class_holding, literal = detail
            if not holding or self.class_named(literal) is not None or self.protocol_name(literal) or ((selected := self._select_compared_member_owner(literal, subject_attr)) is None): return None
            attribute, qualified = selected
            owner_name = qualified.rpartition('.')[2]
            if subject_attr == attribute and subject_receiver == owner_name: return None
        else: return None
        return None if not self.proves_member_attribute(qualified, attribute, literal) else None if (how := self.class_import(file_path, int(holding), qualified)) is None else (f'{how.name}.{attribute}', how)
    def class_import(self, file_path: str, holding: int, qualified: str) -> NameImport | None:
        if (module := (owners := self.class_names).by_path.get(file_path)) is None: return None
        name = qualified.rpartition('.')[2]
        binding, free = module.names.reference(holding, name)
        return (NameImport(name) if owners.canonical(binding) == qualified else None) if binding else None if not free or ((uniform := module.names.uniform_from_by_name.get(name)) is not None and owners.canonical(uniform) != qualified) else NameImport(name, statement=statement.index) if (statement := owners.importable(file_path, holding, name, require_keeps_name=False)) is not None and owners.canonical(f'{statement.module}.{name}') == qualified else NameImport(name, created=created) if (created := owners.new_import(file_path, holding, name, require_keeps_name=False)) is not None and owners.canonical(f'{created}.{name}') == qualified else None
    def member_looked_up(self, receiver: str, method: str, literal: str) -> ResolvedIdentity | None:
        if method not in self.all_lookup_methods or (declaring := next((ancestor for ancestor in self.ancestors(receiver) if method in self.lookups.get(ancestor, ())), None)) is None: return None
        for spellings in self.members.values():
            own = self.own_spellings(receiver, spellings)
            if any((value == literal for value, _location in own)): return spellings.spelled_among(literal, own)
        return ResolvedIdentity(f'the `{receiver}` member spelled {literal!r}', self.classes[declaring][:LISTED_DECLARATIONS])
    def resolve(self, site: RestatingSite) -> RestatingSite | None:
        position = IdentitySpelling.positions()[site.detail[0]]
        return None if (resolved := position.resolve(site, self)) is None or self.class_names.crosses_dependency_boundary(site.file_path, (location.file_path for location in resolved.declared_at), is_module_spelling=position.respects_target_import_boundary) else resolved.restated_by(site)
    def with_carriers(self, sites: Sequence[RestatingSite]) -> DeclaredIdentities:
        positions = IdentitySpelling.positions()
        first: dict[str, RestatingSite] = {}
        files: dict[str, set[str]] = defaultdict(set)
        rewritable: dict[tuple[str, str, str], set[str]] = defaultdict(set)
        for site in sites:
            if not (position := positions[site.detail[0]]).rewrite(site.detail, self, site.file_path).rewritable(DeclaredInterpreter.of(Path(site.file_path))): continue
            kind = position.rewrite_kind_for(site.detail, self, site.file_path).tag
            files[kind].add(site.file_path)
            rewritable[site.file_path, site.symbol, site.group].add(kind)
            if (current := first.get(kind)) is None or (site.file_path, site.lineno, site.group) < (current.file_path, current.lineno, current.group): first[kind] = site
        carriers: dict[tuple[str, str, str], list[str]] = defaultdict(list)
        carrying: dict[str, tuple[str, str, str]] = {}
        for kind, site in sorted(first.items()):
            carrying[kind] = (site.file_path, site.symbol, site.group)
            carriers[carrying[kind]].append(kind)
        return replace(self, carriers={key: tuple(found) for key, found in carriers.items()}, covered={key: tuple(((kind, f'{first[kind].file_path}:{first[kind].lineno}') for kind in sorted(kinds) if carrying[kind] != key)) for key, kinds in rewritable.items() if any((carrying[kind] != key for kind in kinds))}, rewritten_files={kind: tuple(sorted(found)) for kind, found in files.items()})
    def covering_rewrites(self, sites: Sequence[RestatingSite]) -> tuple[tuple[str, str], ...]: return self.covered.get((sites[0].file_path, sites[0].symbol, sites[0].group), ())
    def carried_rewrites(self, sites: Sequence[RestatingSite]) -> tuple[tuple[str, tuple[str, ...]], ...]: return tuple(((kind, self.rewritten_files[kind]) for kind in self.carriers.get((sites[0].file_path, sites[0].symbol, sites[0].group), ())))
    def declarations_of(self, sites: Sequence[RestatingSite]) -> tuple[SourceLocation, ...]: return () if (resolved := IdentitySpelling.positions()[sites[0].detail[0]].resolve(sites[0], self)) is None else resolved.declared_at

class IdentityPositions:
    CLASS_NAME_ATTRIBUTES = frozenset(("__name__", "__qualname__"))
    COLLECTIONS = frozenset(('tuple', 'list', 'set', 'frozenset', 'Sequence', 'MutableSequence', 'Iterable', 'Iterator', 'Collection', 'AbstractSet', 'MutableSet'))
    def __init__(self, parsed_module: ParsedModule) -> None:
        self.parsed_module = parsed_module
        self.index: ModuleSyntaxIndex = parsed_module.syntax_index
        self.node_indices = {id(node): node_index for node_index, node in enumerate(self.index.depth_first_nodes)}
        self.references = ModuleReferenceScope(parsed_module.module, package=self.package_of(parsed_module), syntax_index=self.index)
        self._all_scope_receiver_attrs: dict[int, dict[str, tuple[str, ...]]] | None = None
    @staticmethod
    def package_of(parsed_module: ParsedModule) -> str: return parsed_module.module_path_identity.package_name
    @staticmethod
    def site(node: ast.expr, detail: tuple[str, ...]) -> tuple[ast.expr, tuple[str, ...]]: return (node, detail)
    def sites(self) -> Iterator[RestatingSite]:
        for node, detail in self.spellings(): yield RestatingSiteFamily.site(self.parsed_module, node, self.index.lexical_symbol(self.node_indices[id(node)]), detail[-1], detail)
    @cached_property
    def statement_indices(self) -> dict[int, int]: return {id(statement): index for index, statement in enumerate(self.parsed_module.module.body)}
    @property
    def name_bindings(self) -> NameBindings: return self.parsed_module.fact(NameBindings)
    def holding(self, node_index: int) -> int | None: return next((index for ancestor in self.index.ancestor_nodes(node_index) if (index := self.statement_indices.get(id(ancestor))) is not None), None)
    def class_reference(self, node_index: int, literal: str, lineno: int=0) -> tuple[str, str]: return self.name_bindings.reference(self.holding(node_index), literal, lineno)
    @staticmethod
    def string(node: ast.AST) -> str | None:
        match node:
            case ast.Constant(value=str() as value): return value
        return None
    called = staticmethod(ModuleReferenceScope.called)
    def spellings(self) -> Iterator[tuple[ast.expr, tuple[str, ...]]]:
        yield from self.type_sites()
        for node_index, node in self.index.indexed_nodes_of_type(ast.Compare): yield from self.compare_sites(node_index, node)
        for node_index, node in self.index.indexed_nodes_of_type(ast.Match): yield from self.match_sites(node_index, node)
        for node_index, node in self.index.indexed_nodes_of_type(ast.Call): yield from self.call_sites(node_index, node)
        for node_index, returned in StatementValues.keyed(self.index.indexed_nodes_of_type(ast.Return)).supplied: yield from self.passed_sites(node_index, returned.value, 'return')
        yield from self.module_sites()
        yield from self.enum_value_sites()
    # Type positions -----------------------------------------------------------
    def type_sites(self) -> Iterator[tuple[ast.expr, tuple[str, ...]]]:
        for quoted in self.references.quoted_type_names():
            rewrite = self.references.rewrite_of(quoted)
            for name, root in quoted.names:
                if self.references.resolves_eagerly(root, quoted.node.lineno, quoted.annotation): yield self.site(quoted.node, TypeSpelling.detail(rewrite, name))
                elif quoted.annotation: yield self.site(quoted.node, LazyAnnotationSpelling.detail(rewrite, name))
    # Comparison and match positions ---------------------------------------------
    def compared(self, node_index: int, subject: ast.expr, literal_node: ast.expr) -> Iterator[tuple[ast.expr, tuple[str, ...]]]:
        if (literal := self.string(literal_node)) is None or isinstance(subject, ast.Constant): return
        if isinstance(subject, ast.Name): yield from self.typed_site(literal_node, LEXICAL_SCOPE_BINDING_AUTHORITY.parameter_annotation(subject, self.index.ancestor_nodes(self.node_indices[id(subject)])))
        subject_receiver = ''
        subject_attr = ''
        holding = self.holding(node_index)
        holding_text = '' if holding is None else str(holding)
        match subject:
            case ast.Attribute(attr=attribute) if attribute in self.CLASS_NAME_ATTRIBUTES:
                yield self.site(literal_node, ClassNameSpelling.detail(*self.class_reference(node_index, literal, literal_node.lineno), literal))
                return
            case ast.Attribute(value=receiver, attr=attribute):
                read = self.receiver(node_index, receiver)
                subject_receiver = read.class_object if read.text == 'cls' and read.class_object else read.name
                subject_attr = attribute
                yield self.site(literal_node, MemberSpelling.detail(attribute, *read.detail(), holding_text, literal))
        if CLASS_NAME_ALGEBRA.names_several_words(literal):
            yield self.site(literal_node, ComparedWordSpelling.detail(holding_text, subject_receiver, subject_attr, *self.class_reference(node_index, literal, literal_node.lineno), literal))
    def compare_sites(self, node_index: int, node: ast.Compare) -> Iterator[tuple[ast.expr, tuple[str, ...]]]:
        left = node.left
        for operator, right in zip(node.ops, node.comparators):
            match (operator, right):
                case [ast.Eq() | ast.NotEq() | ast.Is() | ast.IsNot(), _]:
                    yield from self.compared(node_index, left, right)
                    yield from self.compared(node_index, right, left)
                case [ast.In() | ast.NotIn(), ast.Set(elts=items) | ast.Tuple(elts=items) | ast.List(elts=items)]:
                    for item in items: yield from self.compared(node_index, left, item)
            left = right
    def match_sites(self, node_index: int, node: ast.Match) -> Iterator[tuple[ast.expr, tuple[str, ...]]]:
        for case in node.cases:
            for literal_node in self.pattern_literals(case.pattern): yield from self.compared(node_index, node.subject, literal_node)
    @classmethod
    def pattern_literals(cls, pattern: ast.pattern) -> Iterator[ast.expr]:
        match pattern:
            case ast.MatchValue(value=ast.Constant(value=str()) as literal): yield literal
            case ast.MatchOr(patterns=alternatives):
                for alternative in alternatives: yield from cls.pattern_literals(alternative)
    # Argument and return positions -----------------------------------------------
    TYPE_POSITION_CALLS: ClassVar[frozenset[str]] = frozenset((ModuleReferenceScope.TYPE_VARIABLE, 'ParamSpec', 'TypeVarTuple'))
    def call_sites(self, node_index: int, node: ast.Call) -> Iterator[tuple[ast.expr, tuple[str, ...]]]:
        if (callee_name := self.called(node.func)) in self.TYPE_POSITION_CALLS: return
        for argument in (*(node.args[1:] if callee_name == ModuleReferenceScope.CAST else node.args), *(keyword.value for keyword in node.keywords)): yield from self.passed_sites(node_index, argument, 'argument')
        match node:
            case ast.Call(func=ast.Attribute(value=receiver, attr=method), args=[ast.Constant(value=str() as literal) as literal_node, *_]) if isinstance(receiver, (ast.Name, ast.Attribute)) and (not self.tests_the_decoder(node_index)):
                holding = self.holding(node_index)
                yield self.site(literal_node, LookupSpelling.detail(self.called(receiver), method, '' if holding is None else str(holding), ','.join(self.receiver_reads(node_index, receiver)), literal))
    def receiver_reads(self, node_index: int, receiver: ast.expr) -> tuple[str, ...]:
        if (all_scopes := self._all_scope_receiver_attrs) is None:
            grouped: dict[int, dict[str, set[str]]] = {}
            called = self.called
            nodes = self.index.depth_first_nodes
            parents = self.index.parent_indices
            mod_id = id(self.parsed_module.module)
            for attr_idx, attr_node in self.index.indexed_nodes_of_type(ast.Attribute):
                if not (target_name := called(attr_node.value)): continue
                attr_name = attr_node.attr
                if (mod_attrs := (mod_bucket := grouped.setdefault(mod_id, {})).get(target_name)) is None: mod_bucket[target_name] = {attr_name}
                else: mod_attrs.add(attr_name)
                cur = parents[attr_idx]
                while cur >= 0:
                    if isinstance((anc := nodes[cur]), (ast.FunctionDef, ast.AsyncFunctionDef)):
                        if (fn_attrs := (fn_bucket := grouped.setdefault(id(anc), {})).get(target_name)) is None: fn_bucket[target_name] = {attr_name}
                        else: fn_attrs.add(attr_name)
                    cur = parents[cur]
            all_scopes = {scope_id: {name: tuple(sorted(attrs)) for name, attrs in bucket.items()} for scope_id, bucket in grouped.items()}
            self._all_scope_receiver_attrs = all_scopes
        return () if (by_receiver := all_scopes.get(id(next((ancestor for ancestor in FunctionDefinition.within(reversed(self.index.ancestor_nodes(node_index)))), self.parsed_module.module)))) is None else by_receiver.get(self.called(receiver), ())
    REFUSAL_CHECKS: ClassVar[frozenset[str]] = frozenset(('raises', 'assertRaises', 'assertRaisesRegex'))
    def tests_the_decoder(self, node_index: int) -> bool:
        match (ancestors := self.index.ancestor_nodes(node_index))[-1:]:
            case [ast.Compare(ops=operators)]: return any((isinstance(operator, (ast.Is, ast.IsNot)) for operator in operators))
            case [ast.Expr()]:
                return any((isinstance(ancestor, (ast.With, ast.AsyncWith)) and any((isinstance(item.context_expr, ast.Call) and self.called(item.context_expr.func) in self.REFUSAL_CHECKS for item in ancestor.items)) for ancestor in ancestors))
        return False
    def passed_sites(self, node_index: int, value: ast.expr, position: str) -> Iterator[tuple[ast.expr, tuple[str, ...]]]:
        for passed in self.passed_values(value):
            if (literal := self.string(passed)) is not None and CLASS_NAME_ALGEBRA.names_several_words(literal):
                yield self.site(passed, WordSpelling.detail(position, *self.class_reference(node_index, literal, passed.lineno), literal))
            match passed:
                case ast.Attribute(value=receiver, attr=attribute) if not self.own(node_index, receiver): yield self.site(passed, FlattenedSpelling.detail(attribute, *self.receiver(node_index, receiver).detail()))
    @staticmethod
    def _receiver_text(receiver: ast.expr) -> str:
        if isinstance(receiver, ast.Name): return receiver.id
        if isinstance(receiver, ast.Attribute):
            parts: list[str] = [receiver.attr]
            cur: ast.expr = receiver.value
            while isinstance(cur, ast.Attribute):
                parts.append(cur.attr)
                cur = cur.value
            if isinstance(cur, ast.Name):
                parts.append(cur.id)
                parts.reverse()
                return ".".join(parts)
        return ast.unparse(receiver)
    def receiver(self, node_index: int, receiver: ast.expr) -> Receiver:
        class_object = instance = ''
        if isinstance(receiver, ast.Name):
            match (declared := self.declared_type(node_index, receiver.id)):
                case ast.Subscript(value=ast.Name(id='type'), slice=element): class_object = self.called(element)
                case ast.Name() | ast.Attribute(): instance = self.called(declared)
        return Receiver(self._receiver_text(receiver), self.called(receiver), class_object, instance)
    def declared_type(self, node_index: int, name: str) -> ast.expr | None:
        for ancestor in reversed(self.index.ancestor_nodes(node_index)):
            for target, iterated in self.loops(ancestor):
                if name in self.target_names(target): return self.unpacked(target, self.elements(self.node_indices[id(ancestor)], iterated), name)
            match ancestor:
                case ast.FunctionDef(args=arguments) | ast.AsyncFunctionDef(args=arguments):
                    for argument in (*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs):
                        if argument.arg == name: return argument.annotation
        return None
    @staticmethod
    def loops(node: ast.AST) -> Iterator[tuple[ast.expr, ast.expr]]:
        match node:
            case ast.For(target=target, iter=iterated) | ast.AsyncFor(target=target, iter=iterated): yield (target, iterated)
            case ast.ListComp(generators=generators) | ast.SetComp(generators=generators) | ast.GeneratorExp(generators=generators) | ast.DictComp(generators=generators):
                for generator in generators: yield (generator.target, generator.iter)
    @staticmethod
    def target_names(target: ast.expr) -> frozenset[str]: return frozenset((node.id for node in ast.walk(target) if isinstance(node, ast.Name)))
    def elements(self, node_index: int, iterated: ast.expr) -> ast.expr | None:
        match iterated:
            case ast.Name(id=name): return self.collection_element(self.declared_type(node_index, name))
            case ast.Call(func=ast.Name(id='zip'), args=arguments): return ast.Tuple(elts=[self.elements(node_index, argument) or ast.Constant(None) for argument in arguments])
        return None
    @classmethod
    def collection_element(cls, annotation: ast.expr | None) -> ast.expr | None:
        match annotation:
            case ast.Subscript(value=collection, slice=ast.Tuple(elts=[element, ast.Constant(value=builtins_ellipsis)])) if builtins_ellipsis is Ellipsis and cls.called(collection) in cls.COLLECTIONS: return element
            case ast.Subscript(value=collection, slice=element) if cls.called(collection) in cls.COLLECTIONS and (not isinstance(element, ast.Tuple)): return element
        return None
    @classmethod
    def unpacked(cls, target: ast.expr, element: ast.expr | None, name: str) -> ast.expr | None:
        match (target, element):
            case [ast.Name(id=bound), _] if bound == name: return element
            case [ast.Tuple(elts=targets), ast.Tuple(elts=elements) | ast.Subscript(value=ast.Name(id='tuple'), slice=ast.Tuple(elts=elements))] if len(targets) == len(elements):
                for inner, inner_element in zip(targets, elements):
                    if name in cls.target_names(inner): return cls.unpacked(inner, inner_element, name)
        return None
    @classmethod
    def passed_values(cls, value: ast.expr) -> Iterator[ast.expr]:
        match value:
            case ast.Tuple(elts=items) | ast.List(elts=items) | ast.Set(elts=items) | ast.BoolOp(values=items):
                for item in items: yield from cls.passed_values(item)
            case _: yield value
    def own(self, node_index: int, receiver: ast.expr) -> bool:
        if not isinstance(receiver, ast.Name): return False
        for ancestor in reversed(self.index.ancestor_nodes(node_index)):
            match ancestor:
                case ast.ClassDef(name=name): return receiver.id == name
                case ast.FunctionDef(args=arguments) | ast.AsyncFunctionDef(args=arguments):
                    if (parameters := [*arguments.posonlyargs, *arguments.args]) and parameters[0].arg == receiver.id: return True
        return False
    # Module positions ---------------------------------------------------------
    def module_sites(self) -> Iterator[tuple[ast.expr, tuple[str, ...]]]:
        for spelled in SpelledModules(self.parsed_module.module, syntax_index=self.index): yield self.site(spelled.literal, ModuleSpelling.detail(self.references.module_rewrite(spelled), spelled.name))
    # Enum value positions -------------------------------------------------------
    def typed_site(self, value: ast.expr | None, annotation: ast.expr | None) -> Iterator[tuple[ast.expr, tuple[str, ...]]]:
        literal = None if value is None else self.string(value)
        name = self.parsed_module.fact(QualifiedNames).declared_name(annotation)
        if literal is None or value is None or (not name): return
        holding = self.holding(self.node_indices[id(value)])
        yield self.site(value, EnumValueSpelling.detail('' if holding is None else str(holding), name, literal))
    def enum_value_sites(self) -> Iterator[tuple[ast.expr, tuple[str, ...]]]:
        for _node_index, node in self.index.indexed_nodes_of_type(ast.AnnAssign): yield from self.typed_site(node.value, node.annotation)
        for _node_index, arguments in self.index.indexed_nodes_of_type(ast.arguments):
            positional = [*arguments.posonlyargs, *arguments.args]
            for argument, default in (*zip(positional[len(positional) - len(arguments.defaults):], arguments.defaults), *zip(arguments.kwonlyargs, arguments.kw_defaults)):
                yield from self.typed_site(default, argument.annotation)
        for node_index, returned in StatementValues.keyed(self.index.indexed_nodes_of_type(ast.Return)).supplied:
            if (function := next((ancestor for ancestor in FunctionDefinition.within(reversed(self.index.ancestor_nodes(node_index)))), None)) is not None: yield from self.typed_site(returned.value, function.returns)

class IdentitySpellingFamily(RestatingSiteFamily[RestatingSiteModule]):
    focused_report_local_only = False
    @classmethod
    def sites(cls, parsed_module: ParsedModule) -> Iterator[RestatingSite]: yield from IdentityPositions(parsed_module).sites()
