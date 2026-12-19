"""Disk-cache safety detectors (Patterns 106, 107, 108).

All three rules share one single-pass compact projection family
(`DiskCacheSafetyProjectionFamily`) joined with `CompactClassFamilyIndex`:

- Pattern 106 (`SECONDARY_CACHE_EVICTION`): concrete cache classes performing
  filesystem or SQL deletes (`shutil.rmtree`, non-temp `.unlink`, `os.remove`,
  `os.unlink`, `DELETE FROM`) outside the repo's eviction/cache base or an
  entry handle's `remove()` override (Paper1 Thm 4.7; IDEN-5 / IMPL-12).
- Pattern 107 (`ORPHAN_DISK_CACHE`): concrete `*Cache`/`*CachePolicy`/`*CacheStore`
  classes performing disk persistence without inheriting the repo's shared
  disk-cache ABC root (Paper1 Thm 4.6; IMPL-4 / MEMB-1).
- Pattern 108 (`CACHE_KEY_INPUT_DRIFT`): cache classes whose build/load methods
  accept non-infrastructure inputs missing from their key method, or disk-cache
  subclasses hand-maintaining multi-parameter (`>= 4`) bespoke `fingerprint` /
  `_compute_digest` signatures instead of deriving the key from one frozen
  `Inputs` record on the base (Paper4 Thm 2.6, Thm 6.5; IDEN-5).
"""

from __future__ import annotations

import ast
from collections import defaultdict
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from nominal_refactor_advisor.ast_projection import ExpressionReference
from nominal_refactor_advisor.ast_tools import (
    CollectedFamily,
    ParsedModule,
    ParsedModuleSet,
    ScanCache,
)
from nominal_refactor_advisor.class_index import (
    CompactClassFamilyIndex,
    CompactIndexedClass,
    CompactModuleClassProjectionFamily,
)
from nominal_refactor_advisor.collection_algebra import sorted_tuple
from nominal_refactor_advisor.detectors._base import (
    CompactClassIndexMultiProjectionDetector,
    CompactClassRepositoryContext,
    CompactProjectionGroups,
    DetectorConfig,
    FocusedCompactScopeContext,
    IssueDetector,
    finding_spec_template,
)
from nominal_refactor_advisor.detectors._relocation_escapes import is_test_module_path
from nominal_refactor_advisor.foreign_family import FunctionDefinition
from nominal_refactor_advisor.models import (
    FindingBuildContext,
    HierarchyCandidateMetrics,
    RefactorFinding,
)
from nominal_refactor_advisor.observation_shapes import RestatingSite
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.restated_fact_observations import (
    RestatingSiteFamily,
    RestatingSiteModule,
)
from nominal_refactor_advisor.source_location import SourceLocation
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag

_CACHE_CLASS_SUFFIXES = ("Cache", "CachePolicy", "CacheStore")
_ENTRY_CLASS_SUFFIXES = ("Entry", "CacheEntry")
_ENTRY_REMOVE_METHODS = frozenset({"remove", "delete", "delete_entry"})
_DISK_CACHE_PROTOCOL_METHODS = frozenset(
    {"_read_entry", "_write_entry", "try_load", "save", "load_or_build", "evict_under_floor"}
)
_DISK_IO_CALL_ATTRS = frozenset(
    {
        "load",
        "save",
        "connect",
        "write_bytes",
        "write_text",
        "read_bytes",
        "read_text",
        "_atomic_write",
        "write_text_atomic",
        "write_json_atomic",
        "load_file",
        "save_file",
    }
)
_DISK_IO_CALL_NAMES = frozenset({"open", "safe_open", "load_file", "save_file"})
_RECEIVER_GATED_DISK_IO_ATTRS = frozenset({"load", "save", "connect"})
_DISK_IO_RECEIVERS = frozenset({"torch", "np", "numpy", "sqlite3", "pickle", "safetensors"})
_TEMP_PATH_TOKENS = ("tmp", "temp", "lock")
_SQL_EXECUTE_ATTRS = frozenset({"execute", "executemany", "executescript"})
_KEY_METHOD_NAMES = frozenset({"fingerprint", "_compute_digest", "cache_key", "compute_key"})
_BUILD_METHOD_NAMES = frozenset({"build", "load_or_build", "get_or_build", "prepare"})
_INFRA_PARAM_NAMES = frozenset(
    {
        "self",
        "cls",
        "build",
        "builder",
        "factory",
        "fn",
        "func",
        "callback",
        "digest_resolver",
        "resolver",
        "cache_dir",
        "out_dir",
        "root",
        "clock",
        "timer",
        "logger",
        "log",
        "device",
        "verbose",
        "quiet",
        "progress",
        "workers",
        "num_workers",
        "picture_cache",
        "cache",
    }
)
_MIN_BESPOKE_FINGERPRINT_PARAMS = 4
_MIN_ORPHAN_ROOT_SUBCLASSES = 3
_MIN_EVICTION_ROOT_SUBCLASSES = 2


@dataclass(frozen=True)
class CacheDeleteOperation:
    """One filesystem or SQL delete call observed inside a class method."""

    method_name: str
    lineno: int
    op_label: str


@dataclass(frozen=True)
class CacheMethodParameters:
    """Normalized non-infrastructure parameter list of a key or build method."""

    method_name: str
    lineno: int
    params: tuple[str, ...]


@dataclass(frozen=True)
class ClassCacheFactSite(RestatingSite):
    """Per-class compact disk-cache observation site."""

    class_symbol: str
    simple_name: str
    disk_io_ops: tuple[str, ...]
    delete_ops: tuple[CacheDeleteOperation, ...]
    key_methods: tuple[CacheMethodParameters, ...]
    build_methods: tuple[CacheMethodParameters, ...]


@dataclass(frozen=True)
class DiskCacheSafetyModule(RestatingSiteModule):
    """Per-module compact container of `ClassCacheFactSite` items."""

    sites: tuple[ClassCacheFactSite, ...]


def _has_cache_class_suffix(name: str) -> bool:
    return any(name.endswith(suffix) for suffix in _CACHE_CLASS_SUFFIXES)


def _is_entry_handle_class(name: str) -> bool:
    return any(name.endswith(suffix) for suffix in _ENTRY_CLASS_SUFFIXES)


def _is_temp_or_lock_chain(chain: tuple[str, ...]) -> bool:
    return any(
        token in part.lower()
        for part in chain
        for token in _TEMP_PATH_TOKENS
    )


def _method_domain_params(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> tuple[str, ...]:
    all_args = (*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs)
    return tuple(
        arg.arg for arg in all_args if arg.arg not in _INFRA_PARAM_NAMES
    )


class _MethodCacheBodyScanner(ast.NodeVisitor):
    """Collect disk persistence calls and filesystem/SQL deletes inside one method body."""

    def __init__(self, method_name: str) -> None:
        self._method_name = method_name
        self.disk_io_ops: set[str] = set()
        self.delete_ops: list[CacheDeleteOperation] = []

    def _record_rmtree(self, node: ast.Call, chain: tuple[str, ...]) -> None:
        if chain[0] == "shutil":
            self.delete_ops.append(
                CacheDeleteOperation(self._method_name, node.lineno, "shutil.rmtree")
            )

    def _record_unlink(self, node: ast.Call, chain: tuple[str, ...]) -> None:
        if chain[0] == "os":
            self.delete_ops.append(
                CacheDeleteOperation(self._method_name, node.lineno, "os.unlink")
            )
        elif not _is_temp_or_lock_chain(chain[:-1]):
            self.delete_ops.append(
                CacheDeleteOperation(
                    self._method_name,
                    node.lineno,
                    f"{'.'.join(chain[:-1])}.unlink",
                )
            )

    def _record_remove(self, node: ast.Call, chain: tuple[str, ...]) -> None:
        if chain[0] == "os":
            self.delete_ops.append(
                CacheDeleteOperation(self._method_name, node.lineno, "os.remove")
            )

    def _record_sql_delete(self, node: ast.Call, chain: tuple[str, ...]) -> None:
        del chain
        if node.args and "delete from" in ast.unparse(node.args[0]).lower():
            self.delete_ops.append(
                CacheDeleteOperation(self._method_name, node.lineno, "SQL DELETE FROM")
            )

    def visit_Call(self, node: ast.Call) -> None:
        match node.func:
            case ast.Name(id=name):
                if name in _DISK_IO_CALL_NAMES:
                    self.disk_io_ops.add(name)
            case ast.Attribute(attr=attr) if (
                attr in _DISK_IO_CALL_ATTRS
                or attr in _DELETE_ATTR_HANDLERS
                or attr in _DISK_IO_CALL_NAMES
            ):
                ref = ExpressionReference.decoded(node.func)
                chain = ref.attribute_chain
                terminal = ref.terminal_name or ""
                if chain and len(chain) >= 2:
                    head = chain[0]
                    if attr in _DISK_IO_CALL_ATTRS:
                        if attr in _RECEIVER_GATED_DISK_IO_ATTRS:
                            if head in _DISK_IO_RECEIVERS:
                                self.disk_io_ops.add(f"{head}.{attr}")
                        else:
                            self.disk_io_ops.add(".".join(chain[-2:]))
                    delete_handler = _DELETE_ATTR_HANDLERS.get(attr)
                    if delete_handler is not None:
                        delete_handler(self, node, chain)
                elif terminal in _DISK_IO_CALL_NAMES:
                    self.disk_io_ops.add(terminal)
        self.generic_visit(node)


_DELETE_ATTR_HANDLERS = {
    "rmtree": _MethodCacheBodyScanner._record_rmtree,
    "unlink": _MethodCacheBodyScanner._record_unlink,
    "remove": _MethodCacheBodyScanner._record_remove,
    **{attr: _MethodCacheBodyScanner._record_sql_delete for attr in _SQL_EXECUTE_ATTRS},
}


def _has_cache_observations(
    class_name: str,
    disk_io: set[str],
    deletes: list[CacheDeleteOperation],
    key_methods: list[CacheMethodParameters],
    build_methods: list[CacheMethodParameters],
) -> bool:
    return any(
        (disk_io, deletes, key_methods, build_methods, _has_cache_class_suffix(class_name))
    )


class _ModuleDiskCacheCollector(ast.NodeVisitor):
    """Collect compact per-class cache I/O, delete ops, and key/build signatures."""

    def __init__(self, parsed_module: ParsedModule) -> None:
        self._module = parsed_module
        self._class_prefix: list[str] = []
        self.sites: list[ClassCacheFactSite] = []

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._class_prefix.append(node.name)
        qualname = ".".join(self._class_prefix)
        symbol = f"{self._module.module_name}.{qualname}"
        disk_io: set[str] = set()
        deletes: list[CacheDeleteOperation] = []
        key_methods: list[CacheMethodParameters] = []
        build_methods: list[CacheMethodParameters] = []

        for fn in FunctionDefinition.within(node.body):
            scanner = _MethodCacheBodyScanner(fn.name)
            for stmt in fn.body:
                scanner.visit(stmt)
            disk_io.update(scanner.disk_io_ops)
            deletes.extend(scanner.delete_ops)
            if fn.name in _KEY_METHOD_NAMES:
                key_methods.append(
                    CacheMethodParameters(fn.name, fn.lineno, _method_domain_params(fn))
                )
            elif fn.name in _BUILD_METHOD_NAMES:
                build_methods.append(
                    CacheMethodParameters(fn.name, fn.lineno, _method_domain_params(fn))
                )

        if _has_cache_observations(
            node.name, disk_io, deletes, key_methods, build_methods
        ):
            self.sites.append(
                ClassCacheFactSite(
                    file_path=self._module.file_path,
                    lineno=node.lineno,
                    symbol=qualname,
                    group=symbol,
                    detail=(),
                    class_symbol=symbol,
                    simple_name=node.name,
                    disk_io_ops=sorted_tuple(disk_io),
                    delete_ops=tuple(deletes),
                    key_methods=tuple(key_methods),
                    build_methods=tuple(build_methods),
                )
            )
        for child in node.body:
            self.visit(child)
        self._class_prefix.pop()


class DiskCacheSafetyProjectionFamily(RestatingSiteFamily[DiskCacheSafetyModule]):
    """Single-pass compact projection of disk-cache facts across a repository."""

    item_type = DiskCacheSafetyModule
    focused_report_local_only = False

    @classmethod
    def sites(cls, parsed_module: ParsedModule) -> Iterator[ClassCacheFactSite]:
        if is_test_module_path(parsed_module.file_path) or "class " not in parsed_module.source:
            return
        collector = _ModuleDiskCacheCollector(parsed_module)
        for stmt in parsed_module.module.body:
            collector.visit(stmt)
        yield from collector.sites


@dataclass(frozen=True)
class _RepoDiskCacheHierarchy:
    """Resolved disk-cache roots, concrete subclasses, and collected cache facts."""

    facts_by_symbol: dict[str, ClassCacheFactSite]
    concrete_subclasses_by_base: dict[str, tuple[str, ...]]
    disk_persistence_roots: tuple[str, ...]
    class_index: CompactClassFamilyIndex

    @classmethod
    def from_groups(
        cls,
        projections_by_family: CompactProjectionGroups,
        context: object | None,
    ) -> _RepoDiskCacheHierarchy:
        class_index = CompactClassFamilyIndex.require(context)
        classes = class_index.classes_by_symbol
        facts_by_symbol: dict[str, ClassCacheFactSite] = {}
        for mod in DiskCacheSafetyProjectionFamily.modules_in(projections_by_family):
            for site in mod.sites:
                facts_by_symbol[site.class_symbol] = site

        concrete_subs: dict[str, list[str]] = defaultdict(list)
        for symbol, indexed in classes.items():
            if indexed.is_abstract or is_test_module_path(indexed.file_path):
                continue
            for ancestor in class_index.ancestor_symbols(symbol):
                if ancestor in classes:
                    concrete_subs[ancestor].append(symbol)

        concrete_subclasses_by_base = {
            base: tuple(sorted(subs)) for base, subs in concrete_subs.items()
        }
        persistence_roots = tuple(
            sorted(
                base
                for base, subs in concrete_subclasses_by_base.items()
                if len(subs) >= _MIN_EVICTION_ROOT_SUBCLASSES
                and _is_disk_persistence_root(
                    classes[base], facts_by_symbol.get(base), subs, facts_by_symbol
                )
            )
        )
        return cls(
            facts_by_symbol=facts_by_symbol,
            concrete_subclasses_by_base=concrete_subclasses_by_base,
            disk_persistence_roots=persistence_roots,
            class_index=class_index,
        )

    def maximal_roots(self, min_subclasses: int) -> tuple[str, ...]:
        eligible = {
            root
            for root in self.disk_persistence_roots
            if len(self.concrete_subclasses_by_base.get(root, ())) >= min_subclasses
        }
        return tuple(
            sorted(
                root
                for root in eligible
                if not any(
                    anc in eligible for anc in self.class_index.ancestor_symbols(root)
                )
            )
        )

    def inherits_any_root(self, symbol: str, roots: Sequence[str]) -> bool:
        if not roots:
            return False
        root_set = frozenset(roots)
        return any(
            anc in root_set for anc in self.class_index.ancestor_symbols(symbol)
        )

    def inherits_cache_base(self, symbol: str) -> bool:
        classes = self.class_index.classes_by_symbol
        indexed = classes.get(symbol)
        if indexed is None:
            return False
        if any(
            _has_cache_class_suffix(base.rsplit(".", 1)[-1])
            for base in indexed.declared_base_names
        ):
            return True
        return any(
            _has_cache_class_suffix(classes[anc].simple_name)
            for anc in self.class_index.ancestor_symbols(symbol)
            if anc in classes
        )

    def is_concrete_leaf(self, symbol: str) -> bool:
        indexed = self.class_index.classes_by_symbol.get(symbol)
        if indexed is None or indexed.is_abstract:
            return False
        return not self.concrete_subclasses_by_base.get(symbol)


def _is_disk_persistence_root(
    indexed: CompactIndexedClass,
    fact: ClassCacheFactSite | None,
    concrete_subs: Sequence[str],
    facts_by_symbol: dict[str, ClassCacheFactSite],
) -> bool:
    if not indexed.simple_name.endswith("Cache"):
        return False
    declared_methods = frozenset(indexed.method_names) | frozenset(
        indexed.abstract_method_names
    )
    if declared_methods & _DISK_CACHE_PROTOCOL_METHODS:
        return True
    if fact and (fact.disk_io_ops or fact.delete_ops):
        return True
    io_sub_count = sum(
        1
        for sub in concrete_subs
        if (sub_fact := facts_by_symbol.get(sub)) and sub_fact.disk_io_ops
    )
    return io_sub_count >= _MIN_ORPHAN_ROOT_SUBCLASSES and bool(declared_methods)


@ScanCache.cached_for_families(DiskCacheSafetyProjectionFamily)
def _focused_disk_cache_state(
    modules: ParsedModuleSet,
) -> tuple[
    CompactClassFamilyIndex,
    dict[str, tuple[str, ...]],
    tuple[str, ...],
    dict[str, ParsedModule],
    set[str],
    dict[str, ClassCacheFactSite],
]:
    class_index = CompactClassFamilyIndex.from_modules(tuple(modules))
    classes = class_index.classes_by_symbol
    concrete_subs: dict[str, list[str]] = defaultdict(list)
    for symbol, indexed in classes.items():
        if indexed.is_abstract or is_test_module_path(indexed.file_path):
            continue
        for ancestor in class_index.ancestor_symbols(symbol):
            if ancestor in classes:
                concrete_subs[ancestor].append(symbol)
    concrete_subclasses_by_base = {
        base: tuple(sorted(subs)) for base, subs in concrete_subs.items()
    }
    modules_by_path = {module.file_path: module for module in modules}
    loaded_paths: set[str] = set()
    facts_by_symbol: dict[str, ClassCacheFactSite] = {}

    def _load_module(file_path: str) -> None:
        if file_path in loaded_paths:
            return
        loaded_paths.add(file_path)
        module = modules_by_path.get(file_path)
        if module is None:
            return
        batch = module.in_memory_family_batch(DiskCacheSafetyProjectionFamily)
        if batch is not None and batch.items:
            sites: Sequence[ClassCacheFactSite] = batch.items[0].sites
        else:
            sites = tuple(DiskCacheSafetyProjectionFamily.sites(module))
        for site in sites:
            facts_by_symbol[site.class_symbol] = site

    persistence_roots_list: list[str] = []
    for base, subs in sorted(concrete_subclasses_by_base.items()):
        if len(subs) < _MIN_EVICTION_ROOT_SUBCLASSES:
            continue
        indexed = classes[base]
        if not indexed.simple_name.endswith("Cache"):
            continue
        declared_methods = frozenset(indexed.method_names) | frozenset(
            indexed.abstract_method_names
        )
        if declared_methods & _DISK_CACHE_PROTOCOL_METHODS:
            persistence_roots_list.append(base)
            continue
        _load_module(indexed.file_path)
        base_fact = facts_by_symbol.get(base)
        if base_fact and (base_fact.disk_io_ops or base_fact.delete_ops):
            persistence_roots_list.append(base)
            continue
        if declared_methods and len(subs) >= _MIN_ORPHAN_ROOT_SUBCLASSES:
            io_sub_count = 0
            for sub in subs:
                _load_module(classes[sub].file_path)
                sub_fact = facts_by_symbol.get(sub)
                if sub_fact and sub_fact.disk_io_ops:
                    io_sub_count += 1
                    if io_sub_count >= _MIN_ORPHAN_ROOT_SUBCLASSES:
                        persistence_roots_list.append(base)
                        break
    return (
        class_index,
        concrete_subclasses_by_base,
        tuple(persistence_roots_list),
        modules_by_path,
        loaded_paths,
        facts_by_symbol,
    )


class _DiskCacheSafetyDetectorBase(
    CompactClassIndexMultiProjectionDetector,
    IssueDetector,
):
    """Shared compact-projection wiring for disk-cache safety detectors."""

    module_projection_families = (
        DiskCacheSafetyProjectionFamily,
        CompactModuleClassProjectionFamily,
    )
    supports_focused_report_scope = True

    @classmethod
    def _focused_disk_cache_modules(
        cls,
        scope_context: FocusedCompactScopeContext,
        target_sites: tuple[ClassCacheFactSite, ...],
        candidate_roots: tuple[str, ...],
        orphan_candidate_roots: tuple[str, ...],
        root_probe_mods: frozenset[str],
        concrete_subs: Mapping[str, list[str]],
    ) -> frozenset[str] | None:
        del (
            scope_context,
            target_sites,
            candidate_roots,
            orphan_candidate_roots,
            root_probe_mods,
            concrete_subs,
        )
        return None

    @classmethod
    def focused_context_modules_by_family(
        cls,
        scope_context: FocusedCompactScopeContext,
    ) -> Mapping[type[CollectedFamily], frozenset[str] | None] | None:
        target_sites = tuple(
            site
            for item in scope_context.target_items_by_family.get(
                DiskCacheSafetyProjectionFamily, ()
            )
            if isinstance(item, DiskCacheSafetyModule)
            for site in item.sites
        )
        class_index = scope_context.class_index
        classes = class_index.classes_by_symbol
        concrete_subs: dict[str, list[str]] = defaultdict(list)
        for symbol, indexed in classes.items():
            if indexed.is_abstract or is_test_module_path(indexed.file_path):
                continue
            for ancestor in class_index.ancestor_symbols(symbol):
                if ancestor in classes:
                    concrete_subs[ancestor].append(symbol)

        candidate_roots_list: list[str] = []
        orphan_candidate_roots_list: list[str] = []
        root_probe_mods: set[str] = set()
        for base, subs in sorted(concrete_subs.items()):
            if len(subs) < _MIN_EVICTION_ROOT_SUBCLASSES:
                continue
            indexed = classes[base]
            if not indexed.simple_name.endswith("Cache"):
                continue
            candidate_roots_list.append(base)
            if len(subs) >= _MIN_ORPHAN_ROOT_SUBCLASSES:
                orphan_candidate_roots_list.append(base)
            declared_methods = frozenset(indexed.method_names) | frozenset(
                indexed.abstract_method_names
            )
            if declared_methods & _DISK_CACHE_PROTOCOL_METHODS:
                continue
            root_probe_mods.add(indexed.module_name)
            if declared_methods and len(subs) >= _MIN_ORPHAN_ROOT_SUBCLASSES:
                for sub in subs:
                    root_probe_mods.add(classes[sub].module_name)

        req_mods = cls._focused_disk_cache_modules(
            scope_context,
            target_sites,
            tuple(candidate_roots_list),
            tuple(orphan_candidate_roots_list),
            frozenset(root_probe_mods),
            concrete_subs,
        )
        if req_mods is None:
            return {}
        return {DiskCacheSafetyProjectionFamily: req_mods}

    def _needs_repo_wide_orphan_leaf_facts(
        self,
        hierarchy: _RepoDiskCacheHierarchy,
        includes_path: Callable[[Path], bool],
    ) -> bool:
        del hierarchy, includes_path
        return False

    def detect_focused_report_scope(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
        includes_path: Callable[[Path], bool],
    ) -> list[RefactorFinding]:
        del config
        target_modules = tuple(m for m in modules if includes_path(m.path))
        if not target_modules or all("class " not in m.source for m in target_modules):
            return []
        (
            class_index,
            concrete_subclasses_by_base,
            persistence_roots,
            modules_by_path,
            loaded_paths,
            facts_by_symbol,
        ) = _focused_disk_cache_state(modules)
        classes = class_index.classes_by_symbol

        def _ensure_module_facts(file_path: str) -> None:
            if file_path in loaded_paths:
                return
            loaded_paths.add(file_path)
            module = modules_by_path.get(file_path)
            if module is None:
                return
            batch = module.in_memory_family_batch(DiskCacheSafetyProjectionFamily)
            if batch is not None and batch.items:
                sites: Sequence[ClassCacheFactSite] = batch.items[0].sites
            else:
                sites = tuple(DiskCacheSafetyProjectionFamily.sites(module))
            for site in sites:
                facts_by_symbol[site.class_symbol] = site

        target_paths = frozenset(module.file_path for module in target_modules)
        for path_str in target_paths:
            _ensure_module_facts(path_str)

        hierarchy = _RepoDiskCacheHierarchy(
            facts_by_symbol=facts_by_symbol,
            concrete_subclasses_by_base=concrete_subclasses_by_base,
            disk_persistence_roots=persistence_roots,
            class_index=class_index,
        )
        if self._needs_repo_wide_orphan_leaf_facts(hierarchy, includes_path):
            for symbol, indexed in classes.items():
                if (
                    not indexed.is_abstract
                    and not is_test_module_path(indexed.file_path)
                    and _has_cache_class_suffix(indexed.simple_name)
                    and hierarchy.is_concrete_leaf(symbol)
                    and not hierarchy.inherits_any_root(symbol, persistence_roots)
                ):
                    _ensure_module_facts(indexed.file_path)

        return [
            finding
            for summary, evidence, class_count in self._finding_specs_from_cache_hierarchy(
                hierarchy
            )
            if any(includes_path(Path(loc.file_path)) for loc in evidence)
            for finding in (
                self.build_finding(
                    summary,
                    evidence,
                    FindingBuildContext(
                        metrics=HierarchyCandidateMetrics(
                            duplicate_group_count=1,
                            class_count=class_count,
                        ),
                    ),
                ),
            )
        ]

    def _findings_from_compact_projection_groups_context(
        self,
        projections_by_family: CompactProjectionGroups,
        context: object | None,
        config: DetectorConfig,
    ) -> list[RefactorFinding]:
        del config
        hierarchy = _RepoDiskCacheHierarchy.from_groups(projections_by_family, context)
        return [
            self.build_finding(
                summary,
                evidence,
                FindingBuildContext(
                    metrics=HierarchyCandidateMetrics(
                        duplicate_group_count=1,
                        class_count=class_count,
                    ),
                ),
            )
            for summary, evidence, class_count in self._finding_specs_from_cache_hierarchy(
                hierarchy
            )
        ]

    def _finding_specs_from_cache_hierarchy(
        self, hierarchy: _RepoDiskCacheHierarchy
    ) -> Iterator[tuple[str, tuple[SourceLocation, ...], int]]:
        raise NotImplementedError


def _is_bespoke_multi_param_key(
    inherits_root: bool,
    emitted_key_methods: set[str],
    key_method: CacheMethodParameters,
) -> bool:
    return (
        inherits_root
        and key_method.method_name not in emitted_key_methods
        and len(key_method.params) >= _MIN_BESPOKE_FINGERPRINT_PARAMS
    )


class SecondaryCacheEvictionDetector(_DiskCacheSafetyDetectorBase):
    """Concrete cache class performs filesystem/SQL deletion outside the eviction owner."""

    @classmethod
    def _focused_disk_cache_modules(
        cls,
        scope_context: FocusedCompactScopeContext,
        target_sites: tuple[ClassCacheFactSite, ...],
        candidate_roots: tuple[str, ...],
        orphan_candidate_roots: tuple[str, ...],
        root_probe_mods: frozenset[str],
        concrete_subs: Mapping[str, list[str]],
    ) -> frozenset[str] | None:
        del orphan_candidate_roots, concrete_subs
        if not candidate_roots or not any(site.delete_ops for site in target_sites):
            return None
        return frozenset(scope_context.target_module_names | root_probe_mods)

    finding_spec = finding_spec_template(
        PatternId.SECONDARY_CACHE_EVICTION,
        "Concrete cache deletes entries outside the repository eviction owner",
        "A concrete cache class calls `shutil.rmtree`, `.unlink`, `os.remove`, or SQL `DELETE FROM` directly instead of delegating eviction to the repository's shared cache/eviction base (or an entry-handle `remove()` override). Hand-rolled wipers and entry-count LRU caps silently destroy valid cached artifacts across reruns even with hundreds of GB free (Paper1 Thm 4.7; IDEN-5 / IMPL-12 / TIME-1). Template: inherit the repo's eviction owner base (`FloorEvictedCache` / `ContentAddressedDiskCache`), implement only the entry handle's `remove()` if needed, and delete the ad-hoc wiper.",
        "single base eviction owner (`FloorEvictedCache.evict_under_floor` + `CacheEntry.remove()`) with zero ad-hoc deletes in leaf cache classes",
        "concrete cache class performs non-temp filesystem or SQL deletion when a shared disk-cache root exists in the repository",
        (CapabilityTag.SHARED_ALGORITHM_AUTHORITY, CapabilityTag.FAIL_LOUD_CONTRACTS),
        (ObservationTag.PARTIAL_VIEW, ObservationTag.METHOD_ROLE),
    )

    def _finding_specs_from_cache_hierarchy(
        self, hierarchy: _RepoDiskCacheHierarchy
    ) -> Iterator[tuple[str, tuple[SourceLocation, ...], int]]:
        roots = hierarchy.maximal_roots(_MIN_EVICTION_ROOT_SUBCLASSES)
        if not roots:
            return
        root_names = ", ".join(
            hierarchy.class_index.classes_by_symbol[r].simple_name for r in roots[:3]
        )
        for symbol, fact in sorted(hierarchy.facts_by_symbol.items()):
            if not fact.delete_ops or not hierarchy.is_concrete_leaf(symbol):
                continue
            is_cache_class = _has_cache_class_suffix(
                fact.simple_name
            ) or hierarchy.inherits_any_root(symbol, hierarchy.disk_persistence_roots)
            if not is_cache_class:
                continue
            if _is_entry_handle_class(fact.simple_name):
                disallowed = tuple(
                    op
                    for op in fact.delete_ops
                    if op.method_name not in _ENTRY_REMOVE_METHODS
                )
            else:
                disallowed = fact.delete_ops
            if not disallowed:
                continue
            methods_by_name: dict[str, list[CacheDeleteOperation]] = defaultdict(list)
            for op in disallowed:
                methods_by_name[op.method_name].append(op)
            for method_name, ops in sorted(methods_by_name.items()):
                op_labels = ", ".join(sorted({op.op_label for op in ops}))
                evidence = tuple(
                    SourceLocation(
                        fact.file_path,
                        op.lineno,
                        f"{fact.symbol}.{method_name} ({op.op_label})",
                    )
                    for op in ops[:6]
                )
                yield (
                    f"`{fact.symbol}.{method_name}` performs direct cache deletion ({op_labels}) outside the shared cache eviction owner (`{root_names}`). "
                    f"Delete this wiper and route disk-floor eviction through `{root_names}`.",
                    evidence,
                    len(roots) + 1,
                )


class OrphanDiskCacheDetector(_DiskCacheSafetyDetectorBase):
    """Concrete `*Cache`/`*CachePolicy`/`*CacheStore` doing disk I/O without inheriting the disk-cache root."""

    @classmethod
    def _focused_disk_cache_modules(
        cls,
        scope_context: FocusedCompactScopeContext,
        target_sites: tuple[ClassCacheFactSite, ...],
        candidate_roots: tuple[str, ...],
        orphan_candidate_roots: tuple[str, ...],
        root_probe_mods: frozenset[str],
        concrete_subs: Mapping[str, list[str]],
    ) -> frozenset[str] | None:
        del candidate_roots
        if not orphan_candidate_roots:
            return None
        classes = scope_context.class_index.classes_by_symbol
        target_paths = scope_context.target_file_paths
        root_in_target = any(
            classes[root].file_path in target_paths for root in orphan_candidate_roots
        )
        if root_in_target:
            req_mods = set(scope_context.target_module_names | root_probe_mods)
            for symbol, indexed in classes.items():
                if (
                    not indexed.is_abstract
                    and not is_test_module_path(indexed.file_path)
                    and _has_cache_class_suffix(indexed.simple_name)
                    and not concrete_subs.get(symbol)
                ):
                    req_mods.add(indexed.module_name)
            return frozenset(req_mods)
        if not any(
            site.disk_io_ops and _has_cache_class_suffix(site.simple_name)
            for site in target_sites
        ):
            return None
        return frozenset(scope_context.target_module_names | root_probe_mods)

    def _needs_repo_wide_orphan_leaf_facts(
        self,
        hierarchy: _RepoDiskCacheHierarchy,
        includes_path: Callable[[Path], bool],
    ) -> bool:
        roots = hierarchy.maximal_roots(_MIN_ORPHAN_ROOT_SUBCLASSES)
        if not roots:
            return False
        primary_root = hierarchy.class_index.classes_by_symbol[roots[0]]
        return includes_path(Path(primary_root.file_path))

    finding_spec = finding_spec_template(
        PatternId.ORPHAN_DISK_CACHE,
        "Orphan disk cache bypasses the repository's shared disk-cache ABC root",
        "This concrete cache class performs disk persistence directly without inheriting the repository's shared disk-cache ABC root, duplicating atomic writes, format versioning, and eviction policy outside the family (Paper1 Thm 4.6; IMPL-4 / MEMB-1). Template: `class <Name>(<DiskCacheRoot>[Payload]): ...` and delete the bespoke disk I/O.",
        "every disk-persisting cache inherits the repository's shared disk-cache ABC root",
        "concrete `*Cache`/`*CachePolicy`/`*CacheStore` class with disk persistence I/O that does not inherit the repo's shared disk-cache root",
        (CapabilityTag.SHARED_ALGORITHM_AUTHORITY, CapabilityTag.NOMINAL_IDENTITY),
        (ObservationTag.PARTIAL_VIEW, ObservationTag.METHOD_ROLE),
    )

    def _finding_specs_from_cache_hierarchy(
        self, hierarchy: _RepoDiskCacheHierarchy
    ) -> Iterator[tuple[str, tuple[SourceLocation, ...], int]]:
        roots = hierarchy.maximal_roots(_MIN_ORPHAN_ROOT_SUBCLASSES)
        if not roots:
            return
        root_names = ", ".join(
            hierarchy.class_index.classes_by_symbol[r].simple_name for r in roots[:3]
        )
        primary_root = hierarchy.class_index.classes_by_symbol[roots[0]]
        for symbol, fact in sorted(hierarchy.facts_by_symbol.items()):
            if not fact.disk_io_ops or not _has_cache_class_suffix(fact.simple_name):
                continue
            if not hierarchy.is_concrete_leaf(symbol):
                continue
            if hierarchy.inherits_any_root(symbol, hierarchy.disk_persistence_roots):
                continue
            io_preview = ", ".join(fact.disk_io_ops[:4])
            evidence = (
                SourceLocation(fact.file_path, fact.lineno, fact.symbol),
                SourceLocation(
                    primary_root.file_path,
                    primary_root.line,
                    primary_root.simple_name,
                ),
            )
            yield (
                f"`{fact.symbol}` persists to disk ({io_preview}) without inheriting the shared disk-cache root `{root_names}`. "
                f"Template: inherit `{primary_root.simple_name}` so versioning, atomic writes, and disk-floor eviction stay owned in one place.",
                evidence,
                len(hierarchy.concrete_subclasses_by_base.get(roots[0], ())) + 1,
            )


class CacheKeyInputDriftDetector(_DiskCacheSafetyDetectorBase):
    """Cache key method omits build inputs or hand-maintains a multi-kwarg bespoke fingerprint."""

    @classmethod
    def _focused_disk_cache_modules(
        cls,
        scope_context: FocusedCompactScopeContext,
        target_sites: tuple[ClassCacheFactSite, ...],
        candidate_roots: tuple[str, ...],
        orphan_candidate_roots: tuple[str, ...],
        root_probe_mods: frozenset[str],
        concrete_subs: Mapping[str, list[str]],
    ) -> frozenset[str] | None:
        del candidate_roots, orphan_candidate_roots, concrete_subs
        if not any(site.key_methods for site in target_sites):
            return None
        return frozenset(scope_context.target_module_names | root_probe_mods)

    finding_spec = finding_spec_template(
        PatternId.CACHE_KEY_INPUT_DRIFT,
        "Cache fingerprint omits build inputs or hand-maintains an uncertified parameter list",
        "Keeping a hand-written multi-parameter `fingerprint` / `_compute_digest` beside the build path splits one fact across two parameter lists: cache-key preservation is never certified, and adding a build input silently serves stale cached artifacts (Paper4 Thm 2.6, Thm 6.5; IDEN-5). Template: declare one `@dataclass(frozen=True) class <Cache>Inputs:` passed to both `build(inputs)` and the base class's `fingerprint(inputs) = digest_json(FieldCodec.encode(inputs))` so an unkeyed build input cannot be written.",
        "single frozen `Inputs` record per cache with base-derived `fingerprint(inputs)`",
        "cache build method takes non-infrastructure inputs missing from its key method, or disk-cache subclass defines a >=4-parameter bespoke key method",
        (CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.PROVENANCE),
        (ObservationTag.PARTIAL_VIEW, ObservationTag.METHOD_ROLE),
    )

    def _finding_specs_from_cache_hierarchy(
        self, hierarchy: _RepoDiskCacheHierarchy
    ) -> Iterator[tuple[str, tuple[SourceLocation, ...], int]]:
        for symbol, fact in sorted(hierarchy.facts_by_symbol.items()):
            if not fact.key_methods or not hierarchy.is_concrete_leaf(symbol):
                continue
            inherits_root = hierarchy.inherits_any_root(
                symbol, hierarchy.disk_persistence_roots
            )
            inherits_cache = inherits_root or hierarchy.inherits_cache_base(symbol)
            is_cache_class = inherits_cache or _has_cache_class_suffix(fact.simple_name)
            if not is_cache_class:
                continue

            emitted_key_methods: set[str] = set()
            for key_method in fact.key_methods:
                key_set = frozenset(key_method.params)
                for build_method in fact.build_methods:
                    build_set = frozenset(build_method.params)
                    shared = key_set & build_set
                    missing = sorted_tuple(build_set - key_set)
                    if len(shared) >= 2 and missing:
                        emitted_key_methods.add(key_method.method_name)
                        missing_preview = ", ".join(missing[:6])
                        evidence = (
                            SourceLocation(
                                fact.file_path,
                                key_method.lineno,
                                f"{fact.symbol}.{key_method.method_name}",
                            ),
                            SourceLocation(
                                fact.file_path,
                                build_method.lineno,
                                f"{fact.symbol}.{build_method.method_name}",
                            ),
                        )
                        yield (
                            f"`{fact.symbol}.{build_method.method_name}` consumes input(s) ({missing_preview}) absent from `{fact.symbol}.{key_method.method_name}` "
                            f"({len(key_method.params)} key params vs {len(build_method.params)} build params). "
                            f"Template: pass one frozen `{fact.simple_name}Inputs` dataclass into both `build(inputs)` and base `fingerprint(inputs)`.",
                            evidence,
                            1,
                        )
                        break

                if _is_bespoke_multi_param_key(
                    inherits_root, emitted_key_methods, key_method
                ):
                    param_preview = ", ".join(key_method.params[:5])
                    evidence = (
                        SourceLocation(
                            fact.file_path,
                            key_method.lineno,
                            f"{fact.symbol}.{key_method.method_name}",
                        ),
                    )
                    yield (
                        f"`{fact.symbol}.{key_method.method_name}` hand-maintains {len(key_method.params)} bespoke key parameters ({param_preview}, ...), "
                        f"leaving cache-key preservation uncertified against build inputs (Paper4 Thm 2.6; IDEN-5). "
                        f"Template: collapse into one frozen `{fact.simple_name}Inputs` dataclass and derive `fingerprint(inputs)` once on the cache base.",
                        evidence,
                        1,
                    )


__all__ = [
    "CacheDeleteOperation",
    "CacheKeyInputDriftDetector",
    "CacheMethodParameters",
    "ClassCacheFactSite",
    "DiskCacheSafetyModule",
    "DiskCacheSafetyProjectionFamily",
    "OrphanDiskCacheDetector",
    "SecondaryCacheEvictionDetector",
]
