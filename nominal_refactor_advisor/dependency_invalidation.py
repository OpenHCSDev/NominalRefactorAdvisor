from __future__ import annotations
import ast
import hashlib
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from nominal_refactor_advisor.ast_projection import ExpressionReference
from nominal_refactor_advisor.ast_tools import CollectedFamily, CollectedFamilyCacheContext, ParsedModule, ParsedModuleSet
from nominal_refactor_advisor.cache_checkout import checkout_relative_path, checkout_relative_paths, inferred_checkout_roots
from nominal_refactor_advisor.case_root import Case
from nominal_refactor_advisor.query_index import RepositoryQueryIndex
from nominal_refactor_advisor.semantic_algebra import DirectedGraph
from nominal_refactor_advisor.descriptor_algebra import DualMethod as _DualMethod

def _terminal_name(expr: ast.expr) -> str | None: return ExpressionReference.decoded(expr).terminal_name

def _loaded_names(node: ast.AST) -> frozenset[str]: return frozenset((name for child in ast.walk(node) if (name := ExpressionReference.decoded(child).terminal_name) is not None))

def _docstring_stmt(node: ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef) -> ast.stmt | None: return node.body[0] if node.body and ast.get_docstring(node, clean=False) is not None else None

def _reduce_import_time_code(node: ast.AST) -> ast.AST:
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return type(node)(name=node.name, args=node.args, body=[doc_stmt] if (doc_stmt := _docstring_stmt(node)) is not None else [ast.Pass()], decorator_list=node.decorator_list, returns=node.returns, type_comment=node.type_comment, type_params=node.type_params)
    changed = False
    fields: dict[str, object] = {}
    for field_name, old_val in ast.iter_fields(node):
        if isinstance(old_val, list):
            new_list = [_reduce_import_time_code(v) if isinstance(v, ast.AST) else v for v in old_val]
            if any(a is not b for a, b in zip(old_val, new_list)):
                changed = True
                fields[field_name] = new_list
            else: fields[field_name] = old_val
        elif isinstance(old_val, ast.AST):
            if (new_val := _reduce_import_time_code(old_val)) is not old_val: changed = True
            fields[field_name] = new_val
        else: fields[field_name] = old_val
    return type(node)(**fields) if changed else node
@dataclass
class _ModuleDeltaAccumulator:
    classes: set[str] = field(default_factory=set)
    members: set[str] = field(default_factory=set)
    top_level: set[str] = field(default_factory=set)
    interface_names: set[str] = field(default_factory=set)
    changed_unannotated: set[str] = field(default_factory=set)
    has_side_effect: bool = False
    has_non_function_change: bool = False

class DeclarationUnit(Case):
    @_DualMethod
    def key(cls, qualified: str) -> str: return f'{cls.value}:{qualified}'
    @staticmethod
    def qualified(key: str) -> str:
        _kind, _sep, rest = key.partition(':')
        return rest
    @classmethod
    def classify_delta(cls, qualified: str, acc: _ModuleDeltaAccumulator, unannotated_pool: frozenset[str]) -> None:
        acc.has_non_function_change = True
        if qualified:
            acc.interface_names.add(qualified.split('.', 1)[0])
            acc.interface_names.add(qualified.rsplit('.', 1)[-1])

class FunctionUnit(DeclarationUnit):
    value = 'function'
    @classmethod
    def classify_delta(cls, qualified: str, acc: _ModuleDeltaAccumulator, unannotated_pool: frozenset[str]) -> None:
        if '.' in qualified: acc.members.add(qualified.rsplit('.', 1)[-1])
        else: acc.top_level.add(qualified)
        if qualified in unannotated_pool:
            acc.changed_unannotated.add(qualified)
            acc.interface_names.add(qualified.split('.', 1)[0])
            acc.interface_names.add(qualified.rsplit('.', 1)[-1])

    @classmethod
    def collect_used_key(cls, key, target): return (target.append(key), None)[1]

    @classmethod
    def is_selected_by_reads(cls, key, qualified, path, reads): return key in reads.used

class BindingUnit(DeclarationUnit):
    value = 'binding'
    @classmethod
    def classify_delta(cls, qualified: str, acc: _ModuleDeltaAccumulator, unannotated_pool: frozenset[str]) -> None:
        super().classify_delta(qualified, acc, unannotated_pool)
        acc.top_level.add(qualified.split('.', 1)[0])

class ClassHeaderUnit(DeclarationUnit):
    value = 'class_header'
    @classmethod
    def classify_delta(cls, qualified: str, acc: _ModuleDeltaAccumulator, unannotated_pool: frozenset[str]) -> None:
        super().classify_delta(qualified, acc, unannotated_pool)
        acc.classes.add(qualified)
        acc.top_level.add(qualified.split('.', 1)[0])

    @classmethod
    def collect_used_key(cls, key, target): return (target.append(key), None)[1]

    @classmethod
    def is_selected_by_reads(cls, key, qualified, path, reads): return key in reads.used

@dataclass(frozen=True, kw_only=True)
class _ClassMemberDeclarationUnit(DeclarationUnit):
    @classmethod
    def classify_delta(cls, qualified: str, acc: _ModuleDeltaAccumulator, unannotated_pool: frozenset[str]) -> None:
        super().classify_delta(qualified, acc, unannotated_pool)
        if '.' in qualified: acc.classes.add(qualified.rsplit('.', 1)[0])
        acc.members.add(qualified.rsplit('.', 1)[-1])
    value: object | None = None
    def __call__(self): return self

    @classmethod
    def collect_used_key(cls, key, target): return (target.append(key), None)[1]

    @classmethod
    def is_selected_by_reads(cls, key, qualified, path, reads): return key in reads.used
MemberUnit = _ClassMemberDeclarationUnit(value='member')
FieldUnit = _ClassMemberDeclarationUnit(value='field')
class FamilyUnit(DeclarationUnit):
    value = 'family'

    @classmethod
    def collect_used_key(cls, key, target): return (target.append(key), None)[1]

    @classmethod
    def is_selected_by_reads(cls, key, qualified, path, reads): return key in reads.used

class SideEffectUnit(DeclarationUnit):
    value = 'side_effect'
    @classmethod
    def classify_delta(cls, qualified: str, acc: _ModuleDeltaAccumulator, unannotated_pool: frozenset[str]) -> None:
        super().classify_delta(qualified, acc, unannotated_pool)
        acc.has_side_effect = True
class WholeModuleUnit(DeclarationUnit):
    value = 'whole_module'

@dataclass(frozen=True)
class ModuleDeclarationUnits:
    module_name: str
    units: Mapping[str, str]
    bases: Mapping[str, tuple[str, ...]]
    imported: tuple[str, ...]
    module_imports: Mapping[str, str]
    name_imports: Mapping[str, tuple[str, str]]
    loads: Mapping[str, tuple[str, ...]]
    unannotated_functions: frozenset[str]
    @classmethod
    def empty(cls, module_name: str) -> ModuleDeclarationUnits: return cls(module_name=module_name, units={}, bases={}, imported=(), module_imports={}, name_imports={}, loads={}, unannotated_functions=frozenset())
    @classmethod
    def from_ast(cls, module_name: str, tree: ast.Module) -> ModuleDeclarationUnits:
        texts: dict[str, list[str]] = {}
        bases: dict[str, list[str]] = {}
        imported: set[str] = set()
        module_imports: dict[str, str] = {}
        name_imports: dict[str, tuple[str, str]] = {}
        loads: dict[str, set[str]] = {}
        unannotated_functions: set[str] = set()
        def add_text(key: str, text: str) -> None: texts.setdefault(key, []).append(text)
        def bind_node(key: str, node: ast.AST) -> None:
            add_text(key, ast.dump(node, annotate_fields=False))
            loads.setdefault(key, set()).update(_loaded_names(node))
        def record_func(node: ast.FunctionDef | ast.AsyncFunctionDef, owner: str) -> None:
            qualified = f'{owner}{node.name}'
            add_text(FunctionUnit.key(qualified), ast.dump(node, annotate_fields=False))
            if not node.returns: unannotated_functions.add(qualified)
            sig = type(node)(name=node.name, args=node.args, body=[ast.Pass()], decorator_list=node.decorator_list, returns=node.returns, type_comment=node.type_comment, type_params=node.type_params)
            bind_node((MemberUnit if owner else BindingUnit).key(qualified), sig)
        def record_targets(node: ast.stmt, targets: Sequence[ast.expr], unit_kind: type[DeclarationUnit], prefix: str) -> None:
            names = [name for target in targets if (name := ExpressionReference.decoded(target).identifier) is not None]
            if len(names) != len(targets): add_text(SideEffectUnit.key(''), ast.dump(node, annotate_fields=False))
            else:
                for name in names: bind_node(unit_kind.key(f'{prefix}{name}'), node)
        def record_class(node: ast.ClassDef, owner: str) -> None:
            qualified = f'{owner}{node.name}'
            doc_stmt = _docstring_stmt(node)
            header = ast.ClassDef(name=node.name, bases=node.bases, keywords=node.keywords, decorator_list=node.decorator_list, type_params=node.type_params, body=[doc_stmt] if doc_stmt is not None else [])
            add_text(ClassHeaderUnit.key(qualified), ast.dump(header, annotate_fields=False))
            bases[qualified] = [name for base in node.bases if (name := _terminal_name(base)) is not None]
            prefix = f'{qualified}.'
            for stmt in node.body:
                match stmt:
                    case ast.FunctionDef() | ast.AsyncFunctionDef(): record_func(stmt, prefix)
                    case ast.ClassDef():
                        add_text(MemberUnit.key(f'{prefix}{stmt.name}'), stmt.name)
                        record_class(stmt, prefix)
                    case ast.Assign(): record_targets(stmt, stmt.targets, MemberUnit, prefix)
                    case ast.AnnAssign(): record_targets(stmt, (stmt.target,), MemberUnit if _terminal_name(stmt.annotation) == 'ClassVar' else FieldUnit, prefix)
                    case ast.AugAssign(): record_targets(stmt, (stmt.target,), MemberUnit, prefix)
                    case ast.Expr():
                        if stmt is not doc_stmt: add_text(SideEffectUnit.key(''), ast.dump(stmt, annotate_fields=False))
                    case _: add_text(SideEffectUnit.key(''), ast.dump(stmt, annotate_fields=False))
        mod_doc = _docstring_stmt(tree)
        for stmt in tree.body:
            match stmt:
                case ast.Import():
                    for alias in stmt.names:
                        top = alias.name.split('.', 1)[0]
                        module_imports[alias.asname or top] = alias.name if alias.asname else top
                        imported.add(alias.name)
                case ast.ImportFrom():
                    if (module := (stmt.module or '')): imported.add(module)
                    for alias in stmt.names:
                        if module: imported.add(f'{module}.{alias.name}')
                        if alias.name == '*': add_text(SideEffectUnit.key(''), ast.dump(stmt, annotate_fields=False))
                        else: name_imports[alias.asname or alias.name] = (module, alias.name)
                case ast.FunctionDef() | ast.AsyncFunctionDef(): record_func(stmt, '')
                case ast.ClassDef(): record_class(stmt, '')
                case ast.Assign(): record_targets(stmt, stmt.targets, BindingUnit, '')
                case ast.AnnAssign() | ast.AugAssign(): record_targets(stmt, (stmt.target,), BindingUnit, '')
                case ast.Expr():
                    if stmt is not mod_doc: add_text(SideEffectUnit.key(''), ast.dump(stmt, annotate_fields=False))
                case _: add_text(SideEffectUnit.key(''), ast.dump(stmt, annotate_fields=False))
        add_text(WholeModuleUnit.key(''), ast.dump(_reduce_import_time_code(tree), annotate_fields=False))
        return cls(module_name=module_name, units={key: hashlib.blake2s('\n'.join(val).encode(), digest_size=12).hexdigest() for key, val in sorted(texts.items())}, bases={qualified: tuple(b) for qualified, b in sorted(bases.items())}, imported=tuple(sorted(imported)), module_imports=dict(sorted(module_imports.items())), name_imports=dict(sorted(name_imports.items())), loads={key: tuple(sorted(names)) for key, names in sorted(loads.items()) if names}, unannotated_functions=frozenset(unannotated_functions))
    @classmethod
    def from_parsed_module(cls, module: ParsedModule) -> ModuleDeclarationUnits: return cls.from_ast(module.module_name, module.module)
    @classmethod
    def from_source(cls, module_name: str, source: str) -> ModuleDeclarationUnits: return cls.from_ast(module_name, ast.parse(source))
    def resolved_internal_imports(self, known_modules: frozenset[str]) -> frozenset[str]:
        targets: set[str] = set()
        for imported in self.imported:
            if not imported: continue
            if imported in known_modules: targets.add(imported)
            parts = imported.split('.')
            targets.update((ancestor for depth in range(1, len(parts)) if (ancestor := '.'.join(parts[:depth])) in known_modules))
        targets.discard(self.module_name)
        return frozenset(targets)

@dataclass(frozen=True)
class SourceDependencyGraph:
    module_names: frozenset[str]
    import_graph: DirectedGraph[str]
    class_hierarchy_graph: DirectedGraph[str]
    classes_by_module: Mapping[str, frozenset[str]]
    module_by_class_fqn: Mapping[str, str]
    query_index: RepositoryQueryIndex | None = field(default=None, repr=False, compare=False)
    @classmethod
    def from_query_index(cls, index: RepositoryQueryIndex, *, include_local_imports: bool=True) -> SourceDependencyGraph:
        upstream, _downstream = index.internal_graph(include_local=include_local_imports)
        module_names = frozenset(index.modules_by_name)
        import_neighbors: dict[str, tuple[str, ...]] = {}
        for mod_name in sorted(module_names):
            targets = set(upstream.get(mod_name, ()))
            for target in tuple(targets): targets.update((ancestor for depth in range(1, target.count('.') + 1) if (ancestor := target.rsplit('.', depth)[0]) in module_names and ancestor != mod_name))
            targets.discard(mod_name)
            import_neighbors[mod_name] = tuple(sorted(targets))
        classes_by_module: dict[str, set[str]] = defaultdict(set)
        module_by_class_fqn: dict[str, str] = {}
        class_neighbors: dict[str, set[str]] = defaultdict(set)
        for fqn, record in index.classes_by_fqn.items():
            classes_by_module[record.owner_module].add(fqn)
            module_by_class_fqn[fqn] = record.owner_module
            class_neighbors.setdefault(fqn, set())
            for base_ref in record.resolved_bases:
                if base_ref in index.classes_by_fqn and base_ref != fqn: class_neighbors[fqn].add(base_ref)
                elif len((matches := index.classes_by_short_name.get(base_ref.rsplit('.', 1)[-1], ()))) == 1 and matches[0].fqn != fqn: class_neighbors[fqn].add(matches[0].fqn)
        return cls(module_names=module_names, import_graph=DirectedGraph(import_neighbors), class_hierarchy_graph=DirectedGraph({fqn: tuple(sorted(bases)) for fqn, bases in class_neighbors.items()}), classes_by_module={mod: frozenset(fqns) for mod, fqns in classes_by_module.items()}, module_by_class_fqn=module_by_class_fqn, query_index=index)
    @classmethod
    def from_modules(cls, modules: ParsedModuleSet, *, query_index: RepositoryQueryIndex | None=None, include_local_imports: bool=True) -> SourceDependencyGraph:
        if query_index is not None: return cls.from_query_index(query_index, include_local_imports=include_local_imports)
        module_names = frozenset((module.module_name for module in modules))
        units_by_module = {module.module_name: ModuleDeclarationUnits.from_parsed_module(module) for module in modules}
        import_neighbors = {name: tuple(sorted(units.resolved_internal_imports(module_names))) for name, units in sorted(units_by_module.items())}
        classes_by_module: dict[str, set[str]] = defaultdict(set)
        module_by_class_fqn: dict[str, str] = {}
        fqns_by_short: dict[str, list[str]] = defaultdict(list)
        for mod_name, units in units_by_module.items():
            for qualname in units.bases:
                fqn = f'{mod_name}.{qualname}'
                classes_by_module[mod_name].add(fqn)
                module_by_class_fqn[fqn] = mod_name
                fqns_by_short[qualname.rsplit('.', 1)[-1]].append(fqn)
        class_neighbors: dict[str, tuple[str, ...]] = {}
        for mod_name, units in units_by_module.items():
            for qualname, base_names in units.bases.items():
                fqn = f'{mod_name}.{qualname}'
                resolved: list[str] = []
                for base_name in base_names:
                    if (local_fqn := f'{mod_name}.{base_name}') in module_by_class_fqn and local_fqn != fqn:
                        resolved.append(local_fqn)
                        continue
                    if (imported := units.name_imports.get(base_name)) is not None and (imp_fqn := f'{imported[0]}.{imported[1]}') in module_by_class_fqn and (imp_fqn != fqn):
                        resolved.append(imp_fqn)
                        continue
                    if len((short_matches := fqns_by_short.get(base_name, ()))) == 1 and short_matches[0] != fqn: resolved.append(short_matches[0])
                class_neighbors[fqn] = tuple(sorted(set(resolved)))
        return cls(module_names=module_names, import_graph=DirectedGraph(import_neighbors), class_hierarchy_graph=DirectedGraph(class_neighbors), classes_by_module={mod: frozenset(fqns) for mod, fqns in classes_by_module.items()}, module_by_class_fqn=module_by_class_fqn)
    @cached_property
    def reverse_import_graph(self) -> DirectedGraph[str]: return self.import_graph.reversed

def single_family_projection_digest(modules: ParsedModuleSet, family: type[CollectedFamily[object]], effective_roots: tuple[Path | str, ...], *, compute_missing_max: int=0, module_prefixes: tuple[str, ...] | None=None) -> str | None:
    if (loaded := CollectedFamilyCacheContext.load_content_signatures_batch(modules, family, compute_missing_max=compute_missing_max)) is None: return None
    signatures, missing = loaded
    for index, module in missing:
        if (computed := module.family_batch(family).content_signature) is None: return None
        signatures[index] = computed
    prefixes = module_prefixes if module_prefixes is not None else tuple((f'{checkout_relative_path(module.path, effective_roots)}\x00{module.module_name}\x00' for module in modules))
    digest = hashlib.blake2s(digest_size=16)
    digest.update(f'F:{family.__module__}.{family.__qualname__}\n'.encode())
    for prefix, sig in zip(prefixes, signatures, strict=True):
        if sig is None: return None
        digest.update(f'{prefix}{sig}\n'.encode())
    return digest.hexdigest()

class FamilyProjectionSignatureCache:
    def __init__(self, modules: ParsedModuleSet, presentation_roots: tuple[Path | str, ...]=(), *, compute_missing_max: int=32, report_modules: ParsedModuleSet | None=None, is_report_local_family: Callable[[type[CollectedFamily[object]]], bool] | None=None) -> None:
        self._modules = modules
        self._effective_roots: tuple[Path | str, ...] = presentation_roots if presentation_roots else inferred_checkout_roots(tuple((module.path for module in modules)))
        self._module_prefixes: tuple[str, ...] = tuple((f'{rel_path}\x00{module.module_name}\x00' for rel_path, module in zip(checkout_relative_paths(tuple((module.path for module in modules)), self._effective_roots), modules, strict=True)))
        self._report_modules = report_modules
        self._is_report_local_family = is_report_local_family
        self._report_module_prefixes: tuple[str, ...] = tuple((f'{rel_path}\x00{module.module_name}\x00' for rel_path, module in zip(checkout_relative_paths(tuple((module.path for module in report_modules)), self._effective_roots), report_modules, strict=True))) if report_modules is not None else ()
        self._compute_missing_max = compute_missing_max
        self._by_family: dict[type[CollectedFamily[object]], str | None] = {}
        self._by_report_family: dict[type[CollectedFamily[object]], str | None] = {}
    def clear_misses(self) -> None:
        for family in [key for key, value in self._by_family.items() if value is None]:
            del self._by_family[family]
        for family in [key for key, value in self._by_report_family.items() if value is None]:
            del self._by_report_family[family]
    def _preload_into_bucket(self, modules: ParsedModuleSet, prefixes: tuple[str, ...], bucket: dict[type[CollectedFamily[object]], str | None], families: Sequence[type[CollectedFamily[object]]], *, prefix_tag: str) -> None:
        uncached: list[type[CollectedFamily[object]]] = []
        seen: set[type[CollectedFamily[object]]] = set()
        for family in families:
            if family in bucket or family in seen: continue
            seen.add(family)
            uncached.append(family)
        if not uncached: return
        loaded_by_family = CollectedFamilyCacheContext.load_content_signatures_multi_family(modules, uncached, compute_missing_max=self._compute_missing_max)
        for family in uncached:
            if (loaded := loaded_by_family.get(family)) is None:
                bucket[family] = None
                continue
            signatures, missing = loaded
            failed = False
            for index, module in missing:
                if (computed := module.family_batch(family).content_signature) is None:
                    failed = True
                    break
                signatures[index] = computed
            if failed:
                bucket[family] = None
                continue
            digest = hashlib.blake2s(digest_size=16)
            digest.update(f'{prefix_tag}{family.__module__}.{family.__qualname__}\n'.encode())
            for prefix, sig in zip(prefixes, signatures, strict=True):
                if sig is None:
                    failed = True
                    break
                digest.update(f'{prefix}{sig}\n'.encode())
            bucket[family] = None if failed else digest.hexdigest()
    def preload_families(self, families: Sequence[type[CollectedFamily[object]]]) -> None:
        if self._report_modules is None or (is_local_fn := self._is_report_local_family) is None:
            self._preload_into_bucket(self._modules, self._module_prefixes, self._by_family, families, prefix_tag='F:')
            return
        report_local: list[type[CollectedFamily[object]]] = []
        repo_wide: list[type[CollectedFamily[object]]] = []
        for family in families:
            if is_local_fn(family): report_local.append(family)
            else: repo_wide.append(family)
        if report_local: self._preload_into_bucket(self._report_modules, self._report_module_prefixes, self._by_report_family, report_local, prefix_tag='F-local:')
        if repo_wide: self._preload_into_bucket(self._modules, self._module_prefixes, self._by_family, repo_wide, prefix_tag='F:')
    def family_digest(self, family: type[CollectedFamily[object]], *, allow_compute_all: bool=False) -> str | None:
        if family in self._by_family and ((cached := self._by_family[family]) is not None or not allow_compute_all): return cached
        digest = single_family_projection_digest(self._modules, family, self._effective_roots, compute_missing_max=len(self._modules) if allow_compute_all else self._compute_missing_max, module_prefixes=self._module_prefixes)
        self._by_family[family] = digest
        return digest
    def report_local_family_digest(self, family: type[CollectedFamily[object]], *, allow_compute_all: bool=False) -> str | None:
        if self._report_modules is None: return self.family_digest(family, allow_compute_all=allow_compute_all)
        if family in self._by_report_family and ((cached := self._by_report_family[family]) is not None or not allow_compute_all): return cached
        self._preload_into_bucket(self._report_modules, self._report_module_prefixes, self._by_report_family, (family,), prefix_tag='F-local:')
        if (cached := self._by_report_family.get(family)) is not None or not allow_compute_all: return cached
        digest = single_family_projection_digest(self._report_modules, family, self._effective_roots, compute_missing_max=len(self._report_modules), module_prefixes=self._report_module_prefixes)
        self._by_report_family[family] = digest
        return digest
    def context_signature(self, families: Sequence[type[CollectedFamily[object]]], *, allow_compute_all: bool=False) -> str | None:
        if not families: return None
        parts: list[tuple[str, str, str]] = []
        for family in families:
            if (fam_digest := self.family_digest(family, allow_compute_all=allow_compute_all)) is None: return None
            parts.append((family.__module__, family.__qualname__, fam_digest))
        return hashlib.blake2s(repr(('family-projection-context-v1', tuple(parts))).encode(), digest_size=16).hexdigest()
    def focused_context_signature(self, families: Sequence[type[CollectedFamily[object]]], *, allow_compute_all: bool=False) -> str | None:
        if not families: return None
        if self._report_modules is None or (is_local_fn := self._is_report_local_family) is None: return self.context_signature(families, allow_compute_all=allow_compute_all)
        has_report_local = False
        parts: list[tuple[str, str, str]] = []
        for family in families:
            if is_local_fn(family):
                has_report_local = True
                fam_digest = self.report_local_family_digest(family, allow_compute_all=allow_compute_all)
            else: fam_digest = self.family_digest(family, allow_compute_all=allow_compute_all)
            if fam_digest is None: return None
            parts.append((family.__module__, family.__qualname__, fam_digest))
        return self.context_signature(families, allow_compute_all=allow_compute_all) if not has_report_local else hashlib.blake2s(repr(('family-projection-focused-context-v1', tuple(parts))).encode(), digest_size=16).hexdigest()

