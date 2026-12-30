from __future__ import annotations
from nominal_refactor_advisor.codemod_payload import native_payload_object, PayloadObject, PayloadValue
import ast
import difflib
import hashlib
import multiprocessing
import os
import stat
import re
import sys
import time
import tempfile
import weakref
from abc import ABC, abstractmethod
from collections import Counter, defaultdict
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import StrEnum
from functools import cached_property, lru_cache
from itertools import combinations, product
from pathlib import Path
from types import MethodType
from typing import ClassVar, Self, cast
from nominal_refactor_advisor.codemod_call_binding import ChangedCallBindingProof
from nominal_refactor_advisor.codemod_composed_imports import composed_import_report
from nominal_refactor_advisor.worker_plan import RecipeSynthesisWorkerPlan, SynthesisWorkerMemoryCost, fork_run_tasks
from nominal_refactor_advisor.codemod_progress import CodemodProgress
from nominal_refactor_advisor.heavy_run_progress import StructuralProgress
from nominal_refactor_advisor.resident_store import ExecutionCancelled
from nominal_refactor_advisor.type_checker_session import DeferredTypeChecker, SourceTexts, TypeErrors
from nominal_refactor_advisor.implementation_identity import AnswerFreeDeclaration
from nominal_refactor_advisor.module_node_index import ModuleImportFromTargets, ModuleImportStatements
from nominal_refactor_advisor.ast_tools import CollectedFamilyCacheContext, ParsedModule, ParsedModuleSourceProjection, PythonModulePathAuthority, PythonSourcePathPolicy, collect_family_items, ParsedModuleSet
from nominal_refactor_advisor.restated_fact_observations import ModuleReferenceFamily, ReferenceIndex
from nominal_refactor_advisor.scan_cache import ScanCache
from nominal_refactor_advisor.binding_proofs import RepositoryModuleBindingProof
from nominal_refactor_advisor.class_families.parsed_index import ClassFamilyIndex
from nominal_refactor_advisor.class_index import CompactClassFamilyIndex, CompactModuleClassProjection, CompactModuleClassProjectionFamily, repository_settled_projections, build_compact_class_family_index
from nominal_refactor_advisor.class_overlap import ClassOverlapVerdicts
from nominal_refactor_advisor.codemod_architecture_guards import ArchitectureGuardReport, ArchitectureGuardRule, ArchitectureGuardSuite, ArchitectureGuardSuitePayloadValueCodec
from nominal_refactor_advisor.codemod_authority_claims import AuthorityClaimContextPreflightDetail, AuthorityClaimDeclarationPreflightDetail, authority_claim_payload_field_name, AuthorityClaimResolutionPreflightDetail, authority_claim_source_index_resolver_resolve, SourceCreationConflictPreflightDetail, unresolved_resolution
from nominal_refactor_advisor.codemod_import_graph import SourceModuleImportGraph, TopLevelRuntimeImportSpecsFamily, _LazyParsedModuleAstMap, _TopLevelRuntimeImportSpec
from nominal_refactor_advisor.codemod_operations import RefactorRecipeOperation
from nominal_refactor_advisor.codemod_payload import CodemodPayloadRecord, PayloadRecordArrayValueCodec, codemod_payload_field
from nominal_refactor_advisor.codemod_preflight import CodemodOperationPreflightError, CodemodOperationPreflightReport, CodemodPlanPreflightReport
from nominal_refactor_advisor.codemod_scope_validation import CodemodLexicalScopeError, validate_rewritten_lexical_scopes_batch
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.codemod_semantics import CodemodBackend, CodemodPreflightStatus, CodemodSourceDependencyScope, FindingRecipePlanningHorizon, FindingRecipeSynthesisStatus
from nominal_refactor_advisor.codemod_source_edits import AbsentFileText, CodemodSourceRevision, FileText, NominalSourceEdit, PhysicalSourceEdit, PhysicalSourceEditConflictError, PlannedRewriteConflictError, PlannedRewriteSelectionAuthority, PlannedSourceRewrite, PresentFileText, ResolvedSourceRewrite, SimulatedSourceRewrite, SourceEditWindowABC, SourceFileCreation, SourceFileDeletion, SourceInsertion, SourceInsertionLayer, SourceLineSpan, SourceRewriteContributor, SourceTargetEditor, TextFileChange, TextFileRewrite, _joined_rationales
from nominal_refactor_advisor.collection_algebra import sorted_tuple
from nominal_refactor_advisor.descriptor_algebra import AliasProperty, CollectionAttributeProjection, ConstantProperty
from nominal_refactor_advisor.declared_receivers import DeclaredReceiverTyping
from nominal_refactor_advisor.detectors._base import IssueDetector
from nominal_refactor_advisor.exact_field_authority import ExactDataclassFieldAuthorityComponentBuilder
from nominal_refactor_advisor.exact_method_authority import ExactLeafMethodAncestorPromotionComponentBuilder, ExactMethodRoleComponentBuilder, ParallelMirroredLeafFamilyComponentBuilder
from nominal_refactor_advisor.finding_fix import OwnerPickNeedPrompt
from nominal_refactor_advisor.finding_recipe_actions import FindingRecipeActionKey
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.refactor_concepts import RefactorConcept
from nominal_refactor_advisor.semantic_algebra import ConfusabilityGraph, VertexIndexEdge
from nominal_refactor_advisor.semantic_descent import AuthorityClaim
from nominal_refactor_advisor.source_identity import canonical_source_mapping
from nominal_refactor_advisor.source_index import AstTargetDigest, AstTargetNodeIndex, SourceIndex, SourceIndexBuildArtifacts, build_lazy_source_index_artifacts
from nominal_refactor_advisor.codemod_target_selectors import CodemodSelectorResolutionReport, CodemodTargetSelector, CodemodTargetSourceReport
from nominal_refactor_advisor.product_flow_authority import SourceProductFlowRepository
import importlib.metadata as importlib_metadata
import tomllib
from collections.abc import Iterable, Iterator, Mapping
from functools import cache
from urllib.parse import unquote, urlparse
from nominal_refactor_advisor.ast_tools import ParsedModule
from nominal_refactor_advisor.cache_checkout import lexical_absolute_path
from nominal_refactor_advisor.codemod_preflight import CodemodOperationPreflightError, CodemodOperationPreflightReport
from nominal_refactor_advisor.codemod_semantics import CodemodPreflightStatus
from nominal_refactor_advisor.needed_input import NeededInput
from nominal_refactor_advisor.runtime_dependency_sources import distribution_name
from nominal_refactor_advisor.descriptor_algebra import AliasProperty
from functools import partial
from dataclasses import KW_ONLY
from nominal_refactor_advisor.codemod_payload import SinglePayloadRecordValueCodecABC, SinglePayloadRecordValueCodecABCKind
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
_REQ_NAME_RE = re.compile('^\\s*([A-Za-z0-9][A-Za-z0-9._-]*)')
_MAX_SIBLING_PARENT_ENTRIES = 64
_MAX_REPORTED_REFERENCES = 12
_GENERIC_ENTRY_POINT_GROUPS: frozenset[str] = frozenset({'console_scripts', 'gui_scripts'})
_SKIPPED_CONSUMER_DIRS: frozenset[str] = frozenset({'__pycache__', 'build', 'dist', 'docs', 'node_modules', 'test', 'tests', 'venv'})

def _requirement_name(spec: str) -> str | None:
    return None if (match := _REQ_NAME_RE.match(spec)) is None else distribution_name(match.group(1))

def _is_test_path(file_path: str | Path) -> bool:
    path = Path(file_path)
    return True if any((part in {'test', 'tests'} for part in path.parts)) else (stem := path.stem).startswith('test_') or stem.endswith('_test')

def _is_skipped_consumer_name(name: str) -> bool:
    return True if name in _SKIPPED_CONSUMER_DIRS else name.startswith('.') or name.endswith('.egg-info')

def _nonempty_str(value: object) -> str | None:
    return value.strip() or None if isinstance(value, str) else None

def _as_mapping(value: object) -> Mapping[str, object]:
    return value if isinstance(value, dict) else {}

def _toml_table(data: Mapping[str, object], *path: str) -> Mapping[str, object]:
    current: Mapping[str, object] = data
    for key in path:
        if not (current := _as_mapping(current.get(key))):
            return {}
    return current

def _str_sequence(value: object) -> tuple[str, ...]:
    return tuple((text for item in value if (text := _nonempty_str(item)) is not None)) if isinstance(value, list) else ()

def _load_pyproject(pyproject_path: Path) -> Mapping[str, object]:
    try:
        return _as_mapping(tomllib.loads(pyproject_path.read_text(encoding='utf-8')))
    except (OSError, tomllib.TOMLDecodeError):
        return {}

def _project_name_from_pyproject(data: Mapping[str, object]) -> str | None:
    return distribution_name(raw) if (raw := _nonempty_str(_toml_table(data, 'project').get('name'))) is not None else None

def _entry_points_from_pyproject(data: Mapping[str, object]) -> tuple[tuple[str, str, str], ...]:
    entries: list[tuple[str, str, str]] = []
    for section, group in (('scripts', 'console_scripts'), ('gui-scripts', 'gui_scripts')):
        for ep_name, ep_value in _toml_table(data, 'project', section).items():
            name_str = _nonempty_str(ep_name)
            val_str = _nonempty_str(ep_value)
            if name_str is not None and val_str is not None:
                entries.append((group, name_str, val_str))
    for group, raw_mapping in _toml_table(data, 'project', 'entry-points').items():
        if (group_str := _nonempty_str(group)) is not None:
            for ep_name, ep_value in _as_mapping(raw_mapping).items():
                name_str = _nonempty_str(ep_name)
                val_str = _nonempty_str(ep_value)
                if name_str is not None and val_str is not None:
                    entries.append((group_str, name_str, val_str))
    return tuple(entries)

def _enclosing_repo_root(path: Path) -> Path | None:
    if (cursor := lexical_absolute_path(path)).is_file() or cursor.suffix == '.py':
        cursor = cursor.parent
    return next((candidate for candidate in (cursor, *cursor.parents) if (candidate / 'pyproject.toml').is_file() or (candidate / '.git').exists()), None)

def _git_main_checkout_root(repo_root: Path) -> Path:
    if not (git_marker := (repo_root / '.git')).is_file():
        return repo_root
    try:
        first_line = git_marker.read_text(encoding='utf-8').splitlines()[0].strip()
    except (OSError, IndexError):
        return repo_root
    if not first_line.startswith('gitdir:'):
        return repo_root
    gitdir = Path(first_line.partition(':')[2].strip())
    return gitdir.parent.parent.parent if (gitdir := (gitdir.resolve() if gitdir.is_absolute() else (repo_root / gitdir).resolve())).parent.name == 'worktrees' and gitdir.parent.parent.name == '.git' else repo_root

def _source_roots_for_checkout(checkout_root: Path) -> tuple[Path, ...]:
    if (src_dir := (checkout_root / 'src')).is_dir():
        roots = [src_dir]
        roots.extend((candidate for extra in ('tools', 'scripts', 'stack') if (candidate := (checkout_root / extra)).is_dir()))
        return tuple(roots)
    return (checkout_root,)

def _is_scannable_python_file(entry: Path, seen: set[Path]) -> bool:
    return False if entry.suffix != '.py' or entry in seen else not _is_test_path(entry)

def _iter_consumer_python_files(roots: tuple[Path, ...]) -> Iterator[Path]:
    seen: set[Path] = set()
    for root in roots:
        if not root.exists():
            continue
        if root.is_file():
            if _is_scannable_python_file(root, seen):
                seen.add(root)
                yield root
            continue
        stack = [root]
        while stack:
            current = stack.pop()
            try:
                entries = sorted(current.iterdir(), key=lambda p: p.name)
            except OSError:
                continue
            for entry in entries:
                if not _is_skipped_consumer_name(entry.name):
                    if entry.is_dir():
                        if entry != root and (entry / '.git').exists():
                            continue
                        stack.append(entry)
                    elif entry.is_file() and _is_scannable_python_file(entry, seen):
                        seen.add(entry)
                        yield entry

@dataclass(frozen=True)
class CrossRepoConsumerReference:
    module: str
    name: str
    file_path: str
    lineno: int
    consumer_repo: str
    reason: str
    with_hint: str

    def format_reference(self):
        return f"[{self.consumer_repo}] {(f'{self.file_path}:{self.lineno}' if self.lineno > 0 else self.file_path)} ({self.reason})"

@dataclass(frozen=True)
class CrossRepoConsumers:
    references: tuple[CrossRepoConsumerReference, ...]

@dataclass(frozen=True)
class SiblingConsumerRepository(ABC):
    project_name: str
    display_name: str
    repo_root: Path
    source_roots: tuple[Path, ...]
    entry_points: tuple[tuple[str, str, str], ...]
    top_packages: frozenset[str]
    with_hint: str
    _: KW_ONLY
    _fn_preferred_over: object = None
    _fn_entry_point_location: object = None
    _fn_is_covered: object = None

    def preferred_over(self, existing):
        return self._fn_preferred_over(existing)

    @property
    def entry_point_location(self):
        return self._fn_entry_point_location(self)

    def is_covered(self, covered_project_names, covered_repos, covered_top_packages):
        return self._fn_is_covered(self, covered_project_names, covered_repos, covered_top_packages)

    def build_reference(self, *, module, name, file_path, lineno, reason):
        return CrossRepoConsumerReference(module=module, name=name, file_path=file_path, lineno=lineno, consumer_repo=self.display_name, reason=reason, with_hint=self.with_hint)

@dataclass(frozen=True)
class CheckoutConsumerRepository(SiblingConsumerRepository):
    pyproject_location: str

    @classmethod
    def from_checkout(cls, checkout_root: Path, *, data: Mapping[str, object] | None=None, own_pyproject_only: bool=False) -> CheckoutConsumerRepository:
        resolved = lexical_absolute_path(checkout_root)
        pyproject_path = resolved / 'pyproject.toml'
        parsed = data if data is not None else _load_pyproject(pyproject_path)
        project_name = _project_name_from_pyproject(parsed) or distribution_name(resolved.name)
        source_roots = () if own_pyproject_only else _source_roots_for_checkout(resolved)
        return cls(project_name=project_name, display_name=f'{project_name} pyproject.toml' if own_pyproject_only else project_name, repo_root=resolved, source_roots=source_roots, entry_points=_entry_points_from_pyproject(parsed), top_packages=frozenset() if own_pyproject_only else _top_packages_for_checkout(source_roots), with_hint='' if own_pyproject_only else str(source_roots[0] if source_roots else resolved), pyproject_location=str(pyproject_path))

    def preferred_over(self, existing: SiblingConsumerRepository) -> SiblingConsumerRepository:
        return self
    entry_point_location = AliasProperty[str]('pyproject_location')

    def is_covered(self, covered_project_names: frozenset[str], covered_repos: frozenset[Path], covered_top_packages: frozenset[str]) -> bool:
        return True if self.project_name in covered_project_names else any((self.repo_root == covered or self.repo_root.is_relative_to(covered) or covered.is_relative_to(self.repo_root) for covered in covered_repos))
InstalledConsumerRepository = partial(SiblingConsumerRepository, _fn_preferred_over=lambda existing: existing, _fn_entry_point_location=lambda self: f'{self.project_name} entry-points', _fn_is_covered=lambda self, covered_project_names, covered_repos, covered_top_packages: True if self.project_name in covered_project_names else bool(self.top_packages) and self.top_packages.issubset(covered_top_packages))

def _top_packages_for_checkout(source_roots: tuple[Path, ...]) -> frozenset[str]:
    packages: set[str] = set()
    for root in source_roots:
        if not root.is_dir():
            continue
        try:
            entries = tuple(root.iterdir())
        except OSError:
            continue
        packages.update((name for entry in entries if not (_is_skipped_consumer_name((name := entry.name)) or not name.isidentifier()) if entry.is_dir() and (entry / '__init__.py').is_file()))
    return frozenset(packages)

def _explicit_consumer_paths(repo_root: Path, data: Mapping[str, object]) -> tuple[Path, ...]:
    paths: list[Path] = []
    nra_cfg = _toml_table(data, 'tool', 'nominal-refactor-advisor')
    for key in ('consumer-repos', 'consumer_repos'):
        paths.extend((candidate for item in _str_sequence(nra_cfg.get(key)) if (candidate := lexical_absolute_path(repo_root / item)).is_dir()))
    for pattern in _str_sequence(_toml_table(data, 'tool', 'uv', 'workspace').get('members')):
        paths.extend((lexical_absolute_path(matched) for matched in sorted(repo_root.glob(pattern)) if matched.is_dir()))
    return tuple(dict.fromkeys(paths))

def _local_editable_checkout_from_dist(dist: importlib_metadata.Distribution) -> Path | None:
    if not (raw := dist.read_text('direct_url.json')):
        return None
    try:
        payload = _as_mapping(ast.literal_eval(raw))
    except ValueError:
        return None
    return None if (url := _nonempty_str(payload.get('url'))) is None or not url.startswith('file://') else None if not (candidate := Path(unquote(urlparse(url).path))).is_dir() else lexical_absolute_path(candidate)

def _installed_dist_source_roots(dist: importlib_metadata.Distribution, site_packages: Path) -> tuple[tuple[Path, ...], frozenset[str]]:
    top_names: list[str] = []
    if (top_level_txt := dist.read_text('top_level.txt')):
        top_names.extend((line.strip() for line in top_level_txt.splitlines() if line.strip() and (not line.strip().startswith('#'))))
    if not top_names and dist.files:
        for file_entry in dist.files:
            if not (parts := file_entry.parts) or (head := parts[0]).endswith(('.dist-info', '.data')) or head.startswith('_'):
                continue
            if len(parts) > 1 and head.isidentifier():
                top_names.append(head)
            elif len(parts) == 1 and head.endswith('.py'):
                top_names.append(head[:-3])
    roots: list[Path] = []
    packages: set[str] = set()
    for name in dict.fromkeys(top_names):
        if (pkg_dir := (site_packages / name)).is_dir():
            roots.append(pkg_dir)
            packages.add(name)
            continue
        if (mod_file := (site_packages / f'{name}.py')).is_file():
            roots.append(mod_file)
            packages.add(name)
    return (tuple(roots), frozenset(packages))

def _site_packages_dirs_for_repo(repo_root: Path, main_root: Path) -> tuple[Path, ...]:
    candidates: list[Path] = []
    for base in dict.fromkeys((repo_root, main_root)):
        for venv_dir in (base / '.venv', base / 'stack' / '.venv'):
            if not (lib_dir := (venv_dir / 'lib')).is_dir():
                continue
            try:
                py_dirs = sorted(lib_dir.glob('python*/site-packages'))
            except OSError:
                continue
            candidates.extend((sp for sp in py_dirs if sp.is_dir()))
    return tuple(dict.fromkeys(candidates))

def _dir_mtime_ns(path: Path) -> int:
    try:
        return path.stat().st_mtime_ns
    except OSError:
        return 0

@lru_cache(maxsize=64)
def _cached_discover_sibling_consumers(repo_root_str: str, pyproject_mtime_ns: int, parent_mtime_ns: int, main_parent_mtime_ns: int) -> tuple[SiblingConsumerRepository, ...]:
    repo_root = Path(repo_root_str)
    main_root = _git_main_checkout_root(repo_root)
    own_data = _load_pyproject(repo_root / 'pyproject.toml')
    own_name = _project_name_from_pyproject(own_data)
    own_ep_groups = frozenset((group for group, _, _ in _entry_points_from_pyproject(own_data) if group not in _GENERIC_ENTRY_POINT_GROUPS))
    by_project: dict[str, SiblingConsumerRepository] = {}

    def _register(consumer: SiblingConsumerRepository) -> None:
        if own_name is not None and consumer.project_name == own_name or consumer.repo_root in {repo_root, main_root}:
            return
        existing = by_project.get(consumer.project_name)
        by_project[consumer.project_name] = consumer if existing is None else consumer.preferred_over(existing)
    for explicit_root in _explicit_consumer_paths(repo_root, own_data):
        _register(CheckoutConsumerRepository.from_checkout(explicit_root))
    for member_root in _explicit_consumer_paths(repo_root.parent, _load_pyproject(repo_root.parent / 'pyproject.toml')):
        _register(CheckoutConsumerRepository.from_checkout(member_root))
    if own_name is not None:
        scan_parents: list[Path] = []
        for candidate_parent in dict.fromkeys((main_root.parent, repo_root.parent)):
            if candidate_parent == repo_root or not candidate_parent.is_dir():
                continue
            try:
                children = tuple(candidate_parent.iterdir())
            except OSError:
                continue
            if len(children) <= _MAX_SIBLING_PARENT_ENTRIES:
                scan_parents.append(candidate_parent)
        for parent_dir in scan_parents:
            try:
                child_entries = sorted(parent_dir.iterdir(), key=lambda p: p.name)
            except OSError:
                continue
            for child in child_entries:
                if not child.is_dir() or child.name.startswith('.') or (resolved_child := lexical_absolute_path(child)) in {repo_root, main_root} or (not (child_data := _load_pyproject(resolved_child / 'pyproject.toml'))):
                    continue
                data = child_data
                deps: set[str] = set()

                def _add_spec_list(values: object) -> None:
                    deps.update((name for item in _str_sequence(values) if (name := _requirement_name(item)) is not None))
                _add_spec_list(_toml_table(data, 'project').get('dependencies'))
                for group_deps in _toml_table(data, 'project', 'optional-dependencies').values():
                    _add_spec_list(group_deps)
                for group_deps in _toml_table(data, 'dependency-groups').values():
                    _add_spec_list(group_deps)
                for table_path in (('tool', 'uv', 'sources'), ('tool', 'poetry', 'dependencies')):
                    deps.update((distribution_name(key_str) for key in _toml_table(data, *table_path) if (key_str := _nonempty_str(key)) is not None))
                if own_name in frozenset(deps) or not own_ep_groups.isdisjoint(frozenset((group for group, _, _ in _entry_points_from_pyproject(child_data) if group not in _GENERIC_ENTRY_POINT_GROUPS))):
                    _register(CheckoutConsumerRepository.from_checkout(resolved_child, data=child_data))
        for site_packages in _site_packages_dirs_for_repo(repo_root, main_root):
            try:
                dists = tuple(importlib_metadata.distributions(path=[str(site_packages)]))
            except OSError:
                continue
            for dist in dists:
                if not (raw_name := dist.metadata.get('Name')) or (dist_name := distribution_name(raw_name)) == own_name:
                    continue
                depends_on_own = any((_requirement_name(spec) == own_name for spec in dist.requires or ()))
                dist_eps = tuple(((ep.group, ep.name, ep.value) for ep in dist.entry_points))
                if not depends_on_own and (not any((group in own_ep_groups for group, _, _ in dist_eps))):
                    continue
                if (editable_root := _local_editable_checkout_from_dist(dist)) is not None:
                    _register(CheckoutConsumerRepository.from_checkout(editable_root))
                    continue
                if dist_name in by_project:
                    continue
                dist_roots, top_packages = _installed_dist_source_roots(dist, site_packages)
                if not dist_roots and (not dist_eps):
                    continue
                _register(InstalledConsumerRepository(project_name=dist_name, display_name=f'{dist_name} (installed in {site_packages.parent.parent.parent.name})', repo_root=site_packages, source_roots=dist_roots, entry_points=dist_eps, top_packages=top_packages, with_hint=f'<path-to-{dist_name}-checkout>'))
    return tuple(sorted(by_project.values(), key=lambda c: c.project_name))

def discover_sibling_consumer_repositories(repo_root: Path) -> tuple[SiblingConsumerRepository, ...]:
    return _cached_discover_sibling_consumers(str((resolved := lexical_absolute_path(repo_root))), _dir_mtime_ns(resolved / 'pyproject.toml'), _dir_mtime_ns(resolved.parent), _dir_mtime_ns(_git_main_checkout_root(resolved).parent))

def _ast_string_literal(node: object) -> str | None:
    return _nonempty_str(node.value) if isinstance(node, ast.Constant) else None

def _direct_name_ids(nodes: Iterable[ast.expr]) -> tuple[str, ...]:
    return tuple((n.id for n in nodes if isinstance(n, ast.Name)))

def _class_base_names(node: ast.ClassDef) -> frozenset[str]:
    collected: set[str] = set()
    for base in node.bases:
        cur: ast.expr = base
        while isinstance(cur, ast.Subscript):
            cur = cur.value
        if isinstance(cur, ast.Name):
            collected.add(cur.id)
        elif isinstance(cur, ast.Attribute):
            collected.add(cur.attr)
    return frozenset(collected)

def _is_private_symbol(name: str) -> bool:
    return name.startswith('_') and (not (name.startswith('__') and name.endswith('__')))

def _repo_module_name(file_path: Path, source_roots: tuple[Path, ...]) -> str | None:
    resolved = lexical_absolute_path(file_path)
    for root in source_roots:
        if not resolved.is_relative_to((resolved_root := lexical_absolute_path(root))) or (rel := resolved.relative_to(resolved_root)).suffix != '.py':
            continue
        if (parts := list(rel.with_suffix('').parts)) and parts[-1] == '__init__':
            parts = parts[:-1]
        if parts:
            return '.'.join(parts)
    return None

def _consumer_package_name(file_path: Path, source_roots: tuple[Path, ...]) -> str | None:
    if (mod_name := _repo_module_name(file_path, source_roots)) is None:
        return None
    if file_path.name == '__init__.py':
        return mod_name
    pkg, dot, _ = mod_name.rpartition('.')
    return pkg if dot else ''

def _resolve_relative_import(consumer_package: str, level: int, module: str | None) -> str | None:
    if level <= 0 or (up := (level - 1)) > len((parts := (consumer_package.split('.') if consumer_package else []))):
        return None
    anchor = parts[:len(parts) - up]
    if module:
        anchor.extend(module.split('.'))
    return '.'.join(anchor) if anchor else None

def _dotted_expr_name(expr: ast.expr) -> str | None:
    parts: list[str] = []
    cur: ast.expr = expr
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if not isinstance(cur, ast.Name):
        return None
    parts.append(cur.id)
    parts.reverse()
    return '.'.join(parts)

def _scan_class_body_surface(stmts: Iterable[ast.stmt]) -> tuple[set[str], set[str]]:
    members: set[str] = set()
    ep_groups: set[str] = set()
    for stmt in stmts:
        match stmt:
            case ast.FunctionDef() | ast.AsyncFunctionDef() | ast.ClassDef():
                if not stmt.name.startswith('_'):
                    members.add(stmt.name)
            case ast.Assign() | ast.AnnAssign():
                names = _direct_name_ids(stmt.targets if isinstance(stmt, ast.Assign) else (stmt.target,))
                members.update((n for n in names if not n.startswith('_')))
                if 'entry_point_group' in names and (val := _ast_string_literal(stmt.value)) is not None:
                    ep_groups.add(val)
    return (ep_groups, members)

def _scan_module_top_level_surface(stmts: Iterable[ast.stmt]) -> tuple[dict[str, frozenset[str]], dict[str, frozenset[str]], dict[str, frozenset[str]], bool, set[str], set[str]]:
    symbols: set[str] = set()
    private_symbols: set[str] = set()
    class_members: dict[str, frozenset[str]] = {}
    class_bases: dict[str, frozenset[str]] = {}
    class_ep_groups: dict[str, frozenset[str]] = {}
    has_dynamic_exports = False

    def record_name(name: str) -> None:
        if not name.startswith('_'):
            symbols.add(name)
        elif _is_private_symbol(name):
            private_symbols.add(name)
    for stmt in stmts:
        match stmt:
            case ast.FunctionDef() | ast.AsyncFunctionDef():
                if stmt.name == '__getattr__':
                    has_dynamic_exports = True
                else:
                    record_name(stmt.name)
            case ast.ClassDef():
                if stmt.name.startswith('_'):
                    if _is_private_symbol(stmt.name):
                        private_symbols.add(stmt.name)
                    continue
                symbols.add(stmt.name)
                ep_groups, members = _scan_class_body_surface(stmt.body)
                for kw in stmt.keywords:
                    if kw.arg == 'entry_point_group' and (val := _ast_string_literal(kw.value)) is not None:
                        ep_groups.add(val)
                class_members[stmt.name] = frozenset(members)
                class_bases[stmt.name] = _class_base_names(stmt)
                if ep_groups:
                    class_ep_groups[stmt.name] = frozenset(ep_groups)
            case ast.Assign():
                for name in _direct_name_ids(stmt.targets):
                    record_name(name)
            case ast.AnnAssign():
                for name in _direct_name_ids((stmt.target,)):
                    record_name(name)
            case ast.TypeAlias():
                record_name(stmt.name.id)
            case ast.ImportFrom():
                for alias in stmt.names:
                    if alias.name == '*':
                        has_dynamic_exports = True
                    else:
                        record_name(alias.asname or alias.name)
            case ast.Import():
                for alias in stmt.names:
                    record_name(alias.asname or alias.name.split('.', 1)[0])
    return (class_bases, class_ep_groups, class_members, has_dynamic_exports, private_symbols, symbols)

@dataclass(frozen=True)
class _ModulePublicSurface:
    top_level_symbols: frozenset[str]
    private_top_level_symbols: frozenset[str]
    class_members: Mapping[str, frozenset[str]]
    class_base_names: Mapping[str, frozenset[str]]
    class_entry_point_groups: Mapping[str, frozenset[str]]
    has_dynamic_exports: bool

    @classmethod
    @ScanCache.cached
    def from_source(cls, source: str, file_path: str) -> _ModulePublicSurface:
        return cls.from_ast(ast.parse(source, filename=file_path))

    @staticmethod
    def member_union(surfaces: Iterable[_ModulePublicSurface]) -> dict[str, set[str]]:
        members_by_name: dict[str, set[str]] = {}
        for surface in surfaces:
            for name, members in surface.class_members.items():
                members_by_name.setdefault(name, set()).update(members)
        return members_by_name

    @classmethod
    def from_ast(cls, tree: ast.Module) -> _ModulePublicSurface:
        _visitor_class_bases, _visitor_class_ep_groups, _visitor_class_members, _visitor_has_dynamic_exports, _visitor_private_symbols, _visitor_symbols = _scan_module_top_level_surface(tree.body)
        inherited_ep_groups: dict[str, set[str]] = {name: set(groups) for name, groups in _visitor_class_ep_groups.items()}
        changed = True
        while changed:
            changed = False
            for cls_name, bases in _visitor_class_bases.items():
                for base_name in bases:
                    if not (base_groups := inherited_ep_groups.get(base_name)):
                        continue
                    target_set = inherited_ep_groups.setdefault(cls_name, set())
                    before_len = len(target_set)
                    target_set.update(base_groups)
                    if len(target_set) > before_len:
                        changed = True
        return cls(top_level_symbols=frozenset(_visitor_symbols), private_top_level_symbols=frozenset(_visitor_private_symbols), class_members=_visitor_class_members, class_base_names=_visitor_class_bases, class_entry_point_groups={name: frozenset(groups) for name, groups in inherited_ep_groups.items() if groups}, has_dynamic_exports=_visitor_has_dynamic_exports)

@dataclass(frozen=True)
class _RemovedPublicSurface:
    repo_root: Path
    deleted_modules: frozenset[str]
    removed_symbols: frozenset[tuple[str, str]]
    removed_private_symbols: frozenset[tuple[str, str]]
    removed_members: frozenset[tuple[str, str, str]]
    removed_entry_point_groups: Mapping[str, tuple[str, str]]

    @property
    def has_removals(self) -> bool:
        return bool(self.deleted_modules or self.removed_symbols or self.removed_members or self.removed_entry_point_groups)

    @property
    def has_same_repo_removals(self) -> bool:
        return self.has_removals or bool(self.removed_private_symbols)

    def with_private_symbols(self) -> _RemovedPublicSurface:
        return self if not self.removed_private_symbols else _RemovedPublicSurface(repo_root=self.repo_root, deleted_modules=self.deleted_modules, removed_symbols=self.removed_symbols | self.removed_private_symbols, removed_private_symbols=frozenset(), removed_members=self.removed_members, removed_entry_point_groups=self.removed_entry_point_groups)

    @property
    def top_packages(self) -> frozenset[str]:
        pkgs = {mod.split('.', 1)[0] for mod in self.deleted_modules}
        pkgs.update((mod.split('.', 1)[0] for mod, _ in self.removed_symbols))
        pkgs.update((mod.split('.', 1)[0] for mod, _, _ in self.removed_members))
        return frozenset(pkgs)

    @property
    def prefilter_tokens(self) -> frozenset[str]:
        tokens: set[str] = {mod.rsplit('.', 1)[-1] for mod in self.deleted_modules}
        tokens.update((sym for _, sym in self.removed_symbols))
        tokens.update((cls_name for _, cls_name, _ in self.removed_members))
        return frozenset(tokens)

@ScanCache.scope()
def _removed_public_surfaces_by_repo(before_modules: tuple[ParsedModule, ...], rewritten_sources_by_path: Mapping[str, str], deleted_file_paths: frozenset[str]) -> tuple[_RemovedPublicSurface, ...]:
    if not (touched_paths := frozenset((*rewritten_sources_by_path, *deleted_file_paths))):
        return ()
    before_by_path = {mod.file_path: mod for mod in before_modules}
    after_surfaces: dict[str, _ModulePublicSurface] = {}
    for file_path, source in rewritten_sources_by_path.items():
        if not _is_test_path(file_path):
            try:
                after_surfaces[file_path] = _ModulePublicSurface.from_source(source, file_path)
            except SyntaxError:
                continue
    members_by_class_name = _ModulePublicSurface.member_union(after_surfaces.values())

    @cache
    def unchanged_members_by_class_name() -> dict[str, set[str]]:
        return _ModulePublicSurface.member_union((_ModulePublicSurface.from_source(mod.source, mod.file_path) for mod in before_modules if mod.file_path not in touched_paths))
    deleted_by_repo: dict[Path, set[str]] = {}
    symbols_by_repo: dict[Path, set[tuple[str, str]]] = {}
    private_symbols_by_repo: dict[Path, set[tuple[str, str]]] = {}
    members_by_repo: dict[Path, set[tuple[str, str, str]]] = {}
    ep_groups_by_repo: dict[Path, dict[str, tuple[str, str]]] = {}
    source_roots_by_repo: dict[Path, tuple[Path, ...]] = {}
    for file_path in sorted(touched_paths):
        if _is_test_path(file_path) or (before_mod := before_by_path.get(file_path)) is None or (repo_root := _enclosing_repo_root(Path(file_path))) is None:
            continue
        before_surface = _ModulePublicSurface.from_source(before_mod.source, before_mod.file_path)
        if (repo_source_roots := source_roots_by_repo.get(repo_root)) is None:
            repo_source_roots = _source_roots_for_checkout(repo_root)
            source_roots_by_repo[repo_root] = repo_source_roots
        repo_mod_name = _repo_module_name(Path(file_path), repo_source_roots)
        mod_names = (before_mod.module_name, repo_mod_name) if repo_mod_name is not None and repo_mod_name != before_mod.module_name else (before_mod.module_name,)
        if file_path in deleted_file_paths:
            for mod_name in mod_names:
                deleted_by_repo.setdefault(repo_root, set()).add(mod_name)
                for sym in before_surface.top_level_symbols:
                    symbols_by_repo.setdefault(repo_root, set()).add((mod_name, sym))
                for sym in before_surface.private_top_level_symbols:
                    private_symbols_by_repo.setdefault(repo_root, set()).add((mod_name, sym))
            primary_mod = repo_mod_name or before_mod.module_name
            for cls_name, groups in before_surface.class_entry_point_groups.items():
                for group in groups:
                    ep_groups_by_repo.setdefault(repo_root, {})[group] = (primary_mod, cls_name)
            continue
        if (after_surface := after_surfaces.get(file_path)) is None or after_surface.has_dynamic_exports:
            continue
        removed_top = before_surface.top_level_symbols - after_surface.top_level_symbols
        primary_mod = repo_mod_name or before_mod.module_name
        for sym in removed_top:
            for mod_name in mod_names:
                symbols_by_repo.setdefault(repo_root, set()).add((mod_name, sym))
            for group in before_surface.class_entry_point_groups.get(sym, ()):
                ep_groups_by_repo.setdefault(repo_root, {})[group] = (primary_mod, sym)
        for sym in before_surface.private_top_level_symbols - after_surface.private_top_level_symbols:
            for mod_name in mod_names:
                private_symbols_by_repo.setdefault(repo_root, set()).add((mod_name, sym))
        for cls_name, before_cls_members in before_surface.class_members.items():
            if cls_name in removed_top or cls_name not in after_surface.class_members or (not (missing_members := (before_cls_members - after_surface.class_members[cls_name]))):
                continue
            added_bases = after_surface.class_base_names.get(cls_name, frozenset()) - before_surface.class_base_names.get(cls_name, frozenset())
            hoisted: set[str] = set()
            if added_bases:
                for base_name in added_bases:
                    hoisted.update(members_by_class_name.get(base_name, ()))
                if missing_members - hoisted:
                    unchanged_members = unchanged_members_by_class_name()
                    for base_name in added_bases:
                        hoisted.update(unchanged_members.get(base_name, ()))
            for member in missing_members - hoisted:
                for mod_name in mod_names:
                    members_by_repo.setdefault(repo_root, set()).add((mod_name, cls_name, member))
    all_repos = sorted(set(deleted_by_repo) | set(symbols_by_repo) | set(private_symbols_by_repo) | set(members_by_repo) | set(ep_groups_by_repo))
    return tuple((surface_diff for repo_root in all_repos if (surface_diff := _RemovedPublicSurface(repo_root=repo_root, deleted_modules=frozenset(deleted_by_repo.get(repo_root, ())), removed_symbols=frozenset(symbols_by_repo.get(repo_root, ())), removed_private_symbols=frozenset(private_symbols_by_repo.get(repo_root, ())), removed_members=frozenset(members_by_repo.get(repo_root, ())), removed_entry_point_groups=ep_groups_by_repo.get(repo_root, {}))).has_same_repo_removals))

def _check_entry_points(consumer: SiblingConsumerRepository, removed: _RemovedPublicSurface) -> list[CrossRepoConsumerReference]:
    hits: list[CrossRepoConsumerReference] = []
    location = consumer.entry_point_location
    for group, ep_name, ep_value in consumer.entry_points:
        if (owner := removed.removed_entry_point_groups.get(group)) is not None:
            mod_name, cls_name = owner
            hits.append(consumer.build_reference(module=mod_name, name=cls_name, file_path=location, lineno=0, reason=f'entry-point group {group!r} declares {ep_name!r} = {ep_value!r}'))
            continue
        ep_mod, sep, ep_attr = ep_value.partition(':')
        if (ep_mod := ep_mod.strip()) in removed.deleted_modules:
            hits.append(consumer.build_reference(module=ep_mod, name=ep_attr.strip() or ep_mod, file_path=location, lineno=0, reason=f'entry point {group}:{ep_name} targets deleted module {ep_mod!r}'))
            continue
        if not sep:
            continue
        if (attr_parts := tuple((part for part in ep_attr.strip().split('.') if part))) and (ep_mod, attr_parts[0]) in removed.removed_symbols:
            hits.append(consumer.build_reference(module=ep_mod, name=attr_parts[0], file_path=location, lineno=0, reason=f'entry point {group}:{ep_name} targets {ep_mod}:{ep_attr.strip()}'))
        elif len(attr_parts) >= 2 and (ep_mod, attr_parts[0], attr_parts[1]) in removed.removed_members:
            hits.append(consumer.build_reference(module=ep_mod, name=f'{attr_parts[0]}.{attr_parts[1]}', file_path=location, lineno=0, reason=f'entry point {group}:{ep_name} targets {ep_mod}:{ep_attr.strip()}'))
    return hits

@ScanCache.cached
def _uncovered_repo_consumer_files(source_roots: tuple[Path, ...], covered_files: frozenset[Path]) -> tuple[tuple[Path, str], ...]:
    items: list[tuple[Path, str]] = []
    for consumer_file in _iter_consumer_python_files(source_roots):
        if lexical_absolute_path(consumer_file) in covered_files:
            continue
        try:
            items.append((consumer_file, consumer_file.read_text(encoding='utf-8')))
        except (OSError, UnicodeDecodeError):
            continue
    return tuple(items)

@ScanCache.cached
def _consumer_files_mentioning_package(source_roots: tuple[Path, ...], top_package: str) -> tuple[tuple[Path, str], ...]:
    matches: list[tuple[Path, str]] = []
    for file_path in _iter_consumer_python_files(source_roots):
        try:
            text = file_path.read_text(encoding='utf-8')
        except (OSError, UnicodeDecodeError):
            continue
        if top_package in text:
            matches.append((file_path, text))
    return tuple(matches)

def _scan_consumer_python_text(file_path: Path, text: str, consumer: SiblingConsumerRepository, removed: _RemovedPublicSurface, removed_members_by_class: Mapping[tuple[str, str], frozenset[str]], *, consumer_package: str | None=None) -> list[CrossRepoConsumerReference]:
    if not any((token in text for token in removed.prefilter_tokens)):
        return []
    try:
        tree = ast.parse(text, filename=str(file_path))
    except SyntaxError:
        return []
    rel_display = str(file_path.relative_to(consumer.repo_root)) if file_path.is_relative_to(consumer.repo_root) else str(file_path)
    hits: list[CrossRepoConsumerReference] = []
    imported_modules: dict[str, str] = {}
    imported_classes: dict[str, tuple[str, str]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            target_mod = _resolve_relative_import(consumer_package, node.level, node.module) if node.level > 0 and consumer_package is not None else node.module if node.level == 0 else None
            if not target_mod or target_mod.split('.', 1)[0] not in removed.top_packages:
                continue
            if target_mod in removed.deleted_modules:
                hits.extend((consumer.build_reference(module=target_mod, name=alias.name, file_path=rel_display, lineno=node.lineno, reason=f'imports {alias.name!r} from deleted module {target_mod}') for alias in node.names))
                continue
            for alias in node.names:
                if alias.name == '*':
                    continue
                local = alias.asname or alias.name
                if (target_mod, alias.name) in removed.removed_symbols:
                    hits.append(consumer.build_reference(module=target_mod, name=alias.name, file_path=rel_display, lineno=node.lineno, reason=f'imports {alias.name!r} from {target_mod}'))
                elif (target_mod, alias.name) in removed_members_by_class:
                    imported_classes[local] = (target_mod, alias.name)
                else:
                    imported_modules[local] = f'{target_mod}.{alias.name}'
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split('.', 1)[0] not in removed.top_packages:
                    continue
                if alias.name in removed.deleted_modules:
                    hits.append(consumer.build_reference(module=alias.name, name=alias.name, file_path=rel_display, lineno=node.lineno, reason=f'imports deleted module {alias.name}'))
                imported_modules[alias.asname or alias.name] = alias.name
    if imported_modules or imported_classes:
        watched = frozenset((m for ck in imported_classes.values() for m in removed_members_by_class.get(ck, ())))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Attribute):
                continue
            if (chain := _dotted_expr_name(node.value)) is not None and chain in imported_modules:
                if ((resolved_mod := imported_modules[chain]), node.attr) in removed.removed_symbols:
                    hits.append(consumer.build_reference(module=resolved_mod, name=node.attr, file_path=rel_display, lineno=node.lineno, reason=f'references {resolved_mod}.{node.attr}'))
            elif chain is not None and chain in imported_classes:
                tmod, tcls = imported_classes[chain]
                if (tmod, tcls, node.attr) in removed.removed_members:
                    hits.append(consumer.build_reference(module=tmod, name=f'{tcls}.{node.attr}', file_path=rel_display, lineno=node.lineno, reason=f'references {tcls}.{node.attr} from {tmod}'))
            elif node.attr in watched:
                for tmod, tcls in imported_classes.values():
                    if (tmod, tcls, node.attr) in removed.removed_members:
                        hits.append(consumer.build_reference(module=tmod, name=f'{tcls}.{node.attr}', file_path=rel_display, lineno=node.lineno, reason=f'accesses .{node.attr} while importing {tcls} from {tmod}'))
                        break
    return hits

def path_within_writable_roots(file_path: str | Path, writable_roots: tuple[Path, ...]) -> bool:
    if not writable_roots:
        return True
    candidate = Path(file_path)
    lexical = lexical_absolute_path(candidate)
    if any((lexical.is_relative_to(root) for root in writable_roots)):
        return True
    resolved = candidate.resolve()
    return any((resolved.is_relative_to(root.resolve()) for root in writable_roots))

def _read_only_sibling_modules(before_modules: tuple[ParsedModule, ...], rewritten_sources_by_path: Mapping[str, str], deleted_file_paths: frozenset[str], writable_roots: tuple[Path, ...]) -> tuple[ParsedModule, ...]:
    if not writable_roots:
        return ()
    mutated = frozenset((*rewritten_sources_by_path, *deleted_file_paths))
    return tuple((mod for mod in before_modules if mod.file_path not in mutated and (not path_within_writable_roots(mod.file_path, writable_roots))))

def cross_repo_consumer_report(before_modules: tuple[ParsedModule, ...], rewritten_sources_by_path: Mapping[str, str], deleted_file_paths: frozenset[str], recipe_ids: tuple[str, ...], *, writable_roots: tuple[Path, ...]=()) -> CodemodOperationPreflightReport | None:
    if not (removed_surfaces := _removed_public_surfaces_by_repo(before_modules, rewritten_sources_by_path, deleted_file_paths)):
        return None
    writable_modules = tuple((mod for mod in before_modules if path_within_writable_roots(mod.file_path, writable_roots))) if writable_roots else before_modules
    read_only_modules = _read_only_sibling_modules(before_modules, rewritten_sources_by_path, deleted_file_paths, writable_roots)
    _covered_project_names: set[str] = set()
    _covered_repos: set[Path] = set()
    _covered_top_packages: set[str] = set()
    seen_dirs: set[Path] = set()
    for _mod in writable_modules:
        _covered_top_packages.add(_mod.module_name.split('.', 1)[0])
        if (parent := Path(_mod.file_path).parent) in seen_dirs:
            continue
        seen_dirs.add(parent)
        if (repo_root := _enclosing_repo_root(parent)) is None or repo_root in _covered_repos:
            continue
        _covered_repos.add(repo_root)
        if (name := _project_name_from_pyproject(_load_pyproject(repo_root / 'pyproject.toml'))) is not None:
            _covered_project_names.add(name)
    covered_project_names, covered_repos, covered_top_packages = (frozenset(_covered_project_names), frozenset(_covered_repos), frozenset(_covered_top_packages))
    covered_files: frozenset[Path] = frozenset((lexical_absolute_path(Path(mod.file_path)) for mod in writable_modules))
    references: list[CrossRepoConsumerReference] = []
    for removed in removed_surfaces:
        removed_members_by_class: dict[tuple[str, str], set[str]] = {}
        for mod_name, cls_name, member_name in removed.removed_members:
            removed_members_by_class.setdefault((mod_name, cls_name), set()).add(member_name)
        frozen_members_by_class = {key: frozenset(values) for key, values in removed_members_by_class.items()}
        if (own_data := _load_pyproject(removed.repo_root / 'pyproject.toml')) and removed.has_removals:
            references.extend(_check_entry_points(CheckoutConsumerRepository.from_checkout(removed.repo_root, data=own_data, own_pyproject_only=True), removed))
        own_repo_consumer = CheckoutConsumerRepository.from_checkout(removed.repo_root, data=own_data)
        same_repo_removed = removed.with_private_symbols()
        same_repo_packages = tuple(sorted(same_repo_removed.top_packages))
        same_repo_tokens = same_repo_removed.prefilter_tokens
        if same_repo_removed.has_same_repo_removals and same_repo_tokens:
            for consumer_file, text in _uncovered_repo_consumer_files(own_repo_consumer.source_roots, covered_files):
                if not (any((pkg in text for pkg in same_repo_packages)) or ('from .' in text and any((token in text for token in same_repo_tokens)))):
                    continue
                references.extend(_scan_consumer_python_text(consumer_file, text, own_repo_consumer, same_repo_removed, frozen_members_by_class, consumer_package=_consumer_package_name(consumer_file, own_repo_consumer.source_roots)))
        if not removed.has_removals:
            continue
        ordered_packages = tuple(sorted(removed.top_packages))
        seen_read_only_files: set[Path] = set()
        if read_only_modules:
            consumer_by_root: dict[Path, CheckoutConsumerRepository] = {}
            for ro_mod in read_only_modules:
                ro_path = lexical_absolute_path(Path(ro_mod.file_path))
                if not any((pkg in ro_mod.source for pkg in ordered_packages)):
                    continue
                if (ro_consumer := consumer_by_root.get((ro_root := (_enclosing_repo_root(ro_path.parent) or ro_path.parent)))) is None:
                    ro_consumer = CheckoutConsumerRepository.from_checkout(ro_root)
                    consumer_by_root[ro_root] = ro_consumer
                    references.extend(_check_entry_points(ro_consumer, removed))
                seen_read_only_files.add(ro_path)
                references.extend(_scan_consumer_python_text(ro_path, ro_mod.source, ro_consumer, removed, frozen_members_by_class))
        for consumer in discover_sibling_consumer_repositories(removed.repo_root):
            if consumer.is_covered(covered_project_names, covered_repos, covered_top_packages):
                continue
            references.extend(_check_entry_points(consumer, removed))
            seen_consumer_files: set[Path] = set(seen_read_only_files)
            for pkg in ordered_packages:
                for consumer_file, text in _consumer_files_mentioning_package(consumer.source_roots, pkg):
                    if (resolved_consumer_file := lexical_absolute_path(consumer_file)) in seen_consumer_files:
                        continue
                    seen_consumer_files.add(resolved_consumer_file)
                    references.extend(_scan_consumer_python_text(consumer_file, text, consumer, removed, frozen_members_by_class))
    if not references:
        return None
    deduped: list[CrossRepoConsumerReference] = []
    seen_keys: set[tuple[str, str, int, str, str]] = set()
    for ref in references:
        if (key := (ref.consumer_repo, ref.file_path, ref.lineno, ref.module, ref.name)) in seen_keys:
            continue
        seen_keys.add(key)
        deduped.append(ref)
    shown = deduped[:_MAX_REPORTED_REFERENCES]
    extra = len(deduped) - len(shown)
    with_hints = tuple(dict.fromkeys((ref.with_hint for ref in deduped if ref.with_hint)))
    guidance = f"pass {' '.join((f'--with {hint}' for hint in with_hints))} --mutate-siblings to rewrite both repositories atomically" if with_hints else 'update pyproject.toml entry points in the same change'
    summary = '; '.join((ref.format_reference() for ref in shown))
    if extra > 0:
        summary = f'{summary} (+{extra} more)'
    return CodemodOperationPreflightReport('cross_repo_consumers', CodemodPreflightStatus.FAILED, f"applying {(', '.join(recipe_ids) if recipe_ids else 'codemod')} removes exported API or entry-point contract still used outside the writable snapshot: {summary}. Needs cross-repo scope: {guidance}", CrossRepoConsumers(tuple(deduped)), (NeededInput.SOURCE_CHANGE,))

def require_no_uncovered_cross_repo_consumers(before_modules: tuple[ParsedModule, ...], rewritten_sources_by_path: Mapping[str, str], deleted_file_paths: frozenset[str], recipe_ids: tuple[str, ...], *, writable_roots: tuple[Path, ...]=()) -> None:
    if (report := cross_repo_consumer_report(before_modules, rewritten_sources_by_path, deleted_file_paths, recipe_ids, writable_roots=writable_roots)) is not None:
        raise CodemodOperationPreflightError(report)
ARCHITECTURE_GUARDS_PAYLOAD_FIELD = 'architecture_guards'

def _parsed_modules_from_source_mapping(source_by_path: Mapping[str, str], *, analysis_roots: Iterable[Path]=()) -> tuple[ParsedModule, ...]:
    module_path_authority = PythonModulePathAuthority.from_parsed_modules((), analysis_roots=analysis_roots)
    return tuple((module_path_authority.source_module(Path(file_path), source).parse() for file_path, source in sorted(source_by_path.items())))

def _invalidates_unchanged_field_settlement(parent_by_path: Mapping[str, CompactModuleClassProjection], updated_by_path: Mapping[str, CompactModuleClassProjection], parsed_modules: tuple[ParsedModule, ...]) -> bool:
    current_paths = {mod.file_path for mod in parsed_modules}
    removed = tuple((proj for path, proj in parent_by_path.items() if path not in current_paths))
    old_changed = tuple((parent_by_path[path] for path in updated_by_path if path in parent_by_path))
    new_changed = tuple(updated_by_path.values())
    if any((p.star_import_origins for p in (*new_changed, *old_changed, *removed))):
        return True
    if tuple((w for p in (*old_changed, *removed) for w in p.field_declaration_wrappers)) != tuple((w for p in new_changed for w in p.field_declaration_wrappers)):
        return True
    if not removed and len(old_changed) == len(new_changed):
        old_cls_sigs = tuple(sorted(((c.symbol, c.base_references) for p in old_changed for c in p.classes)))
        new_cls_sigs = tuple(sorted(((c.symbol, c.base_references) for p in new_changed for c in p.classes)))
        if old_cls_sigs == new_cls_sigs:
            return False
    return tuple((c for p in (*old_changed, *removed) for c in p.field_declaration_constants)) != tuple((c for p in new_changed for c in p.field_declaration_constants))

@dataclass(frozen=True)
class CodemodSourceSnapshot(CodemodSelectorContext):
    text_files: Mapping[str, FileText] = field(default_factory=dict, repr=False)
    'Files outside the Python index that earlier stages of the plan rewrote, as\n    this state has them; every other one is as it is on disk.'
    writable_roots: tuple[Path, ...] = field(default=(), repr=False, compare=False)
    'When non-empty, only files under these roots may be edited, created, or deleted.\n    Set automatically when `--with` sibling context roots are read-only.'
    read_only_paths: tuple[Path, ...] = field(default=(), repr=False, compare=False)
    'Files or directory trees that remain readable but cannot be changed by any stage.'

    def to_payload(self) -> PayloadObject:
        return PayloadObject({'file_count': len(self.sources_by_file_path)})

    def read_only_violation_paths(self, file_paths: Iterable[str]) -> tuple[str, ...]:
        return () if not self.writable_roots and (not self.read_only_paths) else tuple(sorted({file_path for file_path in file_paths if not path_within_writable_roots(file_path, self.writable_roots) or (self.read_only_paths and path_within_writable_roots(file_path, self.read_only_paths))}))

    def read_only_write_report(self, file_paths: Iterable[str], recipe_ids: tuple[str, ...]=()) -> CodemodOperationPreflightReport | None:
        if not (violations := self.read_only_violation_paths(file_paths)):
            return None
        recipe_label = ', '.join(recipe_ids) if recipe_ids else 'codemod'
        shown = ', '.join(violations[:5])
        if (extra := (len(violations) - 5)) > 0:
            shown = f'{shown} (+{extra} more)'
        message = f'applying {recipe_label} would modify read-only source path(s): {shown}. Choose an operation whose complete write set stays writable.'
        return CodemodOperationPreflightReport(operation='read_only_write_guard', status=CodemodPreflightStatus.FAILED, message=message, detail=RecipeEditConflictPreflightDetail(recipe_id=recipe_label, conflict_reason=message), needs=(NeededInput.WRITE_SCOPE,))

    def with_writable_roots(self, writable_roots: tuple[Path, ...], *, read_only_paths: Iterable[str | Path] | None=None) -> CodemodSourceSnapshot:
        protected = self.read_only_paths if read_only_paths is None else tuple(dict.fromkeys((Path(p) for p in read_only_paths)))
        if writable_roots == self.writable_roots and protected == self.read_only_paths:
            return self
        cls = type(self)
        product_flow_attr = cast(cached_property[object], cls.product_flow_repository).attrname
        existing_product_flow = (self.__dict__.get(product_flow_attr) if product_flow_attr is not None else None) or self._retained_product_flow_repository
        snapshot = cls._from_modules_with_indexes(self.parsed_modules, self._existing_class_family_index(), self._source_index_build_artifacts, retained_product_flow_repository=existing_product_flow, text_files=self.text_files, previous_compact_class_state=self._compact_class_predecessor(), parent_snapshot=self._parent_snapshot, changed_from_parent=self._changed_from_parent, writable_roots=writable_roots, read_only_paths=protected)
        for cached_prop in (cast(cached_property[object], cls.compact_class_projections), cast(cached_property[object], cls.compact_class_index), cast(cached_property[object], cls._import_from_names_by_target_module)):
            if (attr_name := cached_prop.attrname) is not None and attr_name in self.__dict__:
                snapshot.__dict__[attr_name] = self.__dict__[attr_name]
        return snapshot

    @cached_property
    def type_checker(self) -> DeferredTypeChecker:
        return DeferredTypeChecker(SourceTexts(self.parsed_modules))

    @cached_property
    def type_errors(self) -> TypeErrors:
        return TypeErrors.of(SourceTexts(self.parsed_modules))
    _projected_states: weakref.WeakValueDictionary[tuple[tuple[str, str], ...], CodemodSourceSnapshot] = field(default_factory=weakref.WeakValueDictionary, init=False, repr=False, compare=False)
    "The states this one becomes under each source overlay. A projection is a\n    function of this state and its overlay, so every phase that projects the\n    same overlay (plan evaluation, preflight, edits) reads one state and\n    everything derived from it, while any phase still holds it. The parent does\n    not keep a state alive: a goal search's base lives for the whole search,\n    and holding every branch it ever projected grew memory per explored state\n    until the host ran out (exit 137 on agent-comms)."
    _derived: dict[Hashable, object] = field(default_factory=dict, init=False, repr=False, compare=False)
    'Values a later layer derives from this state, held by the state, so they\n    live exactly as long as it does.'

    def derived[Value](self, key: Hashable, build: Callable[[], Value]) -> Value:
        if key not in self._derived:
            self._derived[key] = build()
        return cast(Value, self._derived[key])

    def text_file(self, path: Path) -> FileText:
        return carried if (carried := self.text_files.get(path.as_posix())) is not None else PresentFileText(path.read_text(encoding='utf-8')) if path.is_file() else AbsentFileText()

    def with_text_file_rewrites(self, rewrites: Iterable[TextFileRewrite]) -> CodemodSourceSnapshot:
        return self.with_text_files(TextFileRewrite.carried(self.text_files, rewrites))

    def with_findings(self, findings: Iterable[RefactorFinding]) -> CodemodSourceSnapshot:
        cls = type(self)
        product_flow_attr = cast(cached_property[object], cls.product_flow_repository).attrname
        existing_product_flow = (self.__dict__.get(product_flow_attr) if product_flow_attr is not None else None) or self._retained_product_flow_repository
        snapshot = cls._from_modules_with_indexes(self.parsed_modules, self._existing_class_family_index(), SourceIndexBuildArtifacts(source_index=self.source_index.with_findings(findings), node_index=self._source_index_build_artifacts.node_index), retained_product_flow_repository=existing_product_flow, text_files=self.text_files, previous_compact_class_state=self._compact_class_predecessor(), parent_snapshot=self._parent_snapshot, changed_from_parent=self._changed_from_parent, writable_roots=self.writable_roots, read_only_paths=self.read_only_paths)
        for cached_prop in (cast(cached_property[object], cls.compact_class_projections), cast(cached_property[object], cls.compact_class_index), cast(cached_property[object], cls._import_from_names_by_target_module)):
            if (attr_name := cached_prop.attrname) is not None and attr_name in self.__dict__:
                snapshot.__dict__[attr_name] = self.__dict__[attr_name]
        return snapshot

    def with_text_files(self, text_files: Mapping[str, FileText]) -> CodemodSourceSnapshot:
        return self if text_files == self.text_files else type(self)._from_modules_with_indexes(self.parsed_modules, self._existing_class_family_index(), self._source_index_build_artifacts, retained_product_flow_repository=self._retained_product_flow_repository, text_files=text_files, previous_compact_class_state=self._compact_class_predecessor(), writable_roots=self.writable_roots, read_only_paths=self.read_only_paths)
    _retained_product_flow_repository: SourceProductFlowRepository | None = field(default=None, repr=False, compare=False)
    _previous_compact_class_state: tuple[tuple[CompactModuleClassProjection, ...], CompactClassFamilyIndex] | None = field(default=None, repr=False, compare=False)
    _parent_snapshot: CodemodSourceSnapshot | None = field(default=None, repr=False, compare=False)
    _changed_from_parent: frozenset[str] = field(default=frozenset(), repr=False, compare=False)

    def _compact_class_predecessor(self) -> tuple[tuple[CompactModuleClassProjection, ...], CompactClassFamilyIndex] | None:
        return (self.compact_class_projections, self.compact_class_index) if 'compact_class_index' in self.__dict__ else (self.overlap_class_projections, self.overlap_class_index) if 'overlap_class_index' in self.__dict__ else self._previous_compact_class_state

    def release_predecessor_links(self) -> None:
        parent = self._parent_snapshot
        parent_had_compact = parent is not None and 'compact_class_index' in parent.__dict__
        if parent is not None:
            _ = self.module_import_graph
        if self._previous_compact_class_state is not None:
            _ = self.compact_class_index if parent_had_compact or 'compact_class_index' in self.__dict__ else self.overlap_class_index
            object.__setattr__(self, '_previous_compact_class_state', None)
        if parent is not None:
            object.__setattr__(self, '_parent_snapshot', None)
            object.__setattr__(self, '_changed_from_parent', frozenset())

    def has_heavy_product_flow(self) -> bool:
        return 'product_flow_repository' in self.__dict__ or self._retained_product_flow_repository is not None

    def release_product_flow_repository(self) -> None:
        self.__dict__.pop('product_flow_repository', None)
        object.__setattr__(self, '_retained_product_flow_repository', None)

    def operation_derivation_checkpoint(self) -> frozenset[Hashable]:
        return frozenset(self._operation_derivations.keys())

    def evict_operation_derivations_since(self, checkpoint: frozenset[Hashable]) -> None:
        for key in tuple(self._operation_derivations):
            if key not in checkpoint:
                self._operation_derivations.pop(key, None)

    def release_transient_caches(self, *, release_module_caches: bool=False, release_derived_indexes: bool=False, keep_signatures: bool=False) -> None:
        self._operation_derivations.clear()
        self._derived.clear()
        self._direct_class_declaration_indexes_by_file_path.clear()
        self._class_reference_resolvers_by_parse.clear()
        self._module_lexical_dependency_projections_by_file_path.clear()
        self._projected_states.clear()
        self.__dict__.pop('ast_target_nodes_by_id', None)
        self.__dict__.pop('product_flow_repository', None)
        object.__setattr__(self, '_retained_product_flow_repository', None)
        if release_derived_indexes:
            self._parsed_modules_by_file_path.clear()
            object.__setattr__(self, 'module_node_cache', None)
            object.__setattr__(self, 'ast_target_node_cache', None)
            object.__setattr__(self, 'class_family_index', None)
            for cached_attr in ('overlap_class_index', 'overlap_class_projections', 'compact_class_index', 'compact_class_projections', 'module_import_graph', 'reference_index', 'module_set', '_import_from_names_by_target_module', '_source_index_build_artifacts', '_derived_class_family_index', 'declared_receiver_typing', 'class_overlap_verdicts', 'module_nodes_by_file_path'):
                self.__dict__.pop(cached_attr, None)
            if not keep_signatures:
                self.__dict__.pop('source_signatures_by_file_path', None)
        if release_module_caches:
            object.__setattr__(self, 'module_node_cache', {})
            object.__setattr__(self, 'ast_target_node_cache', {})
            object.__setattr__(self, 'ast_target_node_cache_is_partial', True)
            self.__dict__.pop('module_nodes_by_file_path', None)
            self.__dict__.pop('ast_target_nodes_by_id', None)
            self.__dict__.pop('_source_index_build_artifacts', None)
            for mod in self.parsed_modules:
                mod.release_transient_ast_caches()

    @cached_property
    def module_nodes_by_file_path(self) -> Mapping[str, ast.Module]:
        return _LazyParsedModuleAstMap(self.parsed_modules)
    module_binding_proof = AliasProperty[RepositoryModuleBindingProof]('product_flow_repository')

    @cached_property
    def product_flow_repository(self) -> SourceProductFlowRepository:
        if (repository := self._retained_product_flow_repository) is None:
            return SourceProductFlowRepository.from_modules(self.parsed_modules)
        repository.require_module_owners(self.parsed_modules)
        return repository

    @cached_property
    def exact_dataclass_field_authority_component_builder(self) -> ExactDataclassFieldAuthorityComponentBuilder:
        return ExactDataclassFieldAuthorityComponentBuilder.from_modules(self.parsed_modules, class_index=self.required_class_family_index)

    def _incremental_class_projections(self, *, parent_cache_keys: tuple[str, ...], collect: Callable[[tuple[ParsedModule, ...]], Iterable[CompactModuleClassProjection]]) -> tuple[CompactModuleClassProjection, ...] | None:
        if (parent := self._parent_snapshot) is None:
            return None
        parent_projs: tuple[CompactModuleClassProjection, ...] | None = None
        for key in parent_cache_keys:
            if (cached := parent.__dict__.get(key)) is not None:
                parent_projs = cached
                break
        if parent_projs is None:
            return None
        changed = self._changed_from_parent
        parent_by_path = {proj.file_path: proj for proj in parent_projs}
        updated_by_path = {proj.file_path: proj for proj in collect(tuple((mod for mod in self.parsed_modules if mod.file_path in changed)))}
        return None if not all((mod.file_path in updated_by_path or mod.file_path in parent_by_path for mod in self.parsed_modules)) or _invalidates_unchanged_field_settlement(parent_by_path, updated_by_path, self.parsed_modules) else repository_settled_projections(tuple((updated_by_path.get(mod.file_path) or parent_by_path[mod.file_path] for mod in self.parsed_modules)))

    @cached_property
    def compact_class_projections(self) -> tuple[CompactModuleClassProjection, ...]:
        return reused if (reused := self._incremental_class_projections(parent_cache_keys=('compact_class_projections',), collect=CompactModuleClassProjectionFamily.collect_raw_modules)) is not None else tuple(CompactModuleClassProjectionFamily.collect_modules(self.parsed_modules))

    @cached_property
    def compact_class_index(self) -> CompactClassFamilyIndex:
        if (previous := self._previous_compact_class_state) is not None:
            previous_projections, previous_index = previous
            return previous_index.projected(previous_projections, self.compact_class_projections)
        return build_compact_class_family_index(self.compact_class_projections)

    @cached_property
    def _import_from_names_by_target_module(self) -> Mapping[str, tuple[tuple[str, tuple[str, ...]], ...]]:
        grouped: dict[str, list[tuple[str, tuple[str, ...]]]] = defaultdict(list)
        for other in self.parsed_modules:
            for statement, resolved in other.fact(ModuleImportFromTargets).entries:
                grouped[resolved].append((other.file_path, tuple((alias.name for alias in statement.names))))
        return {module_name: tuple(entries) for module_name, entries in grouped.items()}

    def names_imported_from_module(self, source_file_path: str, source_module_name: str) -> frozenset[str]:
        if '_import_from_names_by_target_module' in self.__dict__:
            return frozenset((name for importer_file_path, names in self._import_from_names_by_target_module.get(source_module_name, ()) if importer_file_path != source_file_path for name in names))
        if (entries := cast(tuple[tuple[str, tuple[str, ...]], ...] | None, self._derived.get((cache_key := ('names_imported_from_module', source_module_name))))) is None:
            if '_preloaded_module_reference_family' not in self._derived:
                CollectedFamilyCacheContext.preload_family_batches(self.parsed_modules, ModuleReferenceFamily)
                self._derived['_preloaded_module_reference_family'] = True
            stem = source_module_name.rsplit('.', 1)[-1]
            pkg_prefix = f'{source_module_name}.'
            found: list[tuple[str, tuple[str, ...]]] = []
            for other in self.parsed_modules:
                if other.existing_fact(ModuleImportFromTargets) is None:
                    if (ref_batch := other.cached_family_batch(ModuleReferenceFamily)) is not None and ref_batch.items:
                        if source_module_name not in ref_batch.items[0].imported:
                            continue
                    elif stem not in other.source and (not other.module_name.startswith(pkg_prefix)):
                        continue
                found.extend(((other.file_path, tuple((alias.name for alias in statement.names))) for statement, resolved in other.fact(ModuleImportFromTargets).entries if resolved == source_module_name))
            entries = tuple(found)
            self._derived[cache_key] = entries
        return frozenset((name for importer_file_path, names in entries if importer_file_path != source_file_path for name in names))

    @cached_property
    def module_import_graph(self) -> SourceModuleImportGraph:
        if self.module_import_graph_cache is not None:
            return self.module_import_graph_cache
        parent = self._parent_snapshot
        parsed = self.__dict__.get('parsed_modules')
        specs_by_path: dict[str, tuple[_TopLevelRuntimeImportSpec, ...]] | None = None
        parent_graph = parent.module_import_graph if parent is not None and 'module_import_graph' in parent.__dict__ else parent.module_import_graph if parent is not None and self._changed_from_parent else None
        if parsed is not None:
            if (parent_specs := (None if parent_graph is None else parent_graph.runtime_import_specs_by_file_path)) is not None:
                changed = self._changed_from_parent
                specs_by_path = {}
                for module in parsed:
                    if module.file_path not in changed and module.file_path in parent_specs:
                        specs_by_path[module.file_path] = parent_specs[module.file_path]
                    else:
                        specs_by_path[module.file_path] = module.family_batch(TopLevelRuntimeImportSpecsFamily).items
            else:
                CollectedFamilyCacheContext.preload_family_batches(parsed, TopLevelRuntimeImportSpecsFamily)
                specs_by_path = {module.file_path: module.family_batch(TopLevelRuntimeImportSpecsFamily).items for module in parsed}
        graph = SourceModuleImportGraph(source_index=self.source_index, module_nodes_by_file_path=_LazyParsedModuleAstMap(parsed) if parsed is not None else self.module_nodes_by_file_path, runtime_import_specs_by_file_path=specs_by_path)
        if parent_graph is not None and self._changed_from_parent and (len(parent_graph.source_index.files) == len(self.source_index.files)) and (parent_graph.known_module_names == graph.known_module_names):
            parent_edges = parent_graph.import_edges_by_module
            edges = dict(parent_edges)
            sf_by_path = graph.source_file_by_path
            edges_changed = False
            for changed_path in self._changed_from_parent:
                if (sf := sf_by_path.get(changed_path)) is not None and (updated := graph.import_edges_for_source_file(sf)) != parent_edges.get(sf.module_name):
                    edges[sf.module_name] = updated
                    edges_changed = True
            graph.__dict__['import_edges_by_module'] = edges
            if not edges_changed and '_reachable_by_module' in parent_graph.__dict__:
                graph.__dict__['_reachable_by_module'] = dict(parent_graph._reachable_by_module)
            if '_cached_runtime_edges_and_lines' in parent_graph.__dict__ and specs_by_path is not None:
                parent_rt_edges, parent_rt_lines = parent_graph._cached_runtime_edges_and_lines
                rt_edges = dict(parent_rt_edges)
                rt_lines = {edge: line for edge, line in parent_rt_lines.items() if edge[0] not in {sf_by_path[p].module_name for p in self._changed_from_parent if p in sf_by_path}}
                for changed_path in self._changed_from_parent:
                    if (sf := sf_by_path.get(changed_path)) is not None:
                        if (changed_specs := specs_by_path.get(changed_path)) is None:
                            rt_edges[sf.module_name] = frozenset()
                        else:
                            rt_edges[sf.module_name] = graph._edges_from_specs(sf, changed_specs, rt_lines)
                graph.__dict__['_cached_runtime_edges_and_lines'] = (rt_edges, rt_lines)
        return graph

    @cached_property
    def reference_index(self) -> ReferenceIndex:
        return ReferenceIndex.from_facts(tuple((fact for module in self.parsed_modules for fact in collect_family_items(module, ModuleReferenceFamily))))

    def _cached_overlap_projections(self) -> tuple[CompactModuleClassProjection, ...] | None:
        for key in ('overlap_class_projections', 'compact_class_projections'):
            if key in self.__dict__:
                return cast(tuple[CompactModuleClassProjection, ...], self.__dict__[key])
        return None

    def _cached_declared_receiver_typing(self) -> DeclaredReceiverTyping | None:
        return cast(DeclaredReceiverTyping, self.__dict__['declared_receiver_typing']) if 'declared_receiver_typing' in self.__dict__ else None

    def _cached_class_overlap_verdicts(self) -> ClassOverlapVerdicts | None:
        return cast(ClassOverlapVerdicts, self.__dict__['class_overlap_verdicts']) if 'class_overlap_verdicts' in self.__dict__ else None

    def _preserves_parent_class_signatures(self) -> bool:
        if (parent := self._parent_snapshot) is None or not (changed := self._changed_from_parent):
            return False
        if len(parent.source_index.files) != len(self.source_index.files):
            return False
        if (parent_projs := parent._cached_overlap_projections()) is None:
            return False
        parent_by_path = {p.file_path: p for p in parent_projs if p.file_path in changed}
        if len(parent_by_path) != len(changed):
            return False
        for mod in self.parsed_modules:
            if mod.file_path not in changed:
                continue
            old_p = parent_by_path[mod.file_path]
            new_p = next(iter(CompactModuleClassProjectionFamily.collect_raw_overlap_modules((mod,))))
            if tuple(((c.symbol, c.base_references, c.member_binding_names) for c in old_p.classes)) != tuple(((c.symbol, c.base_references, c.member_binding_names) for c in new_p.classes)):
                return False
        return True

    def _signature_preserving_parent(self) -> CodemodSourceSnapshot | None:
        parent = self._parent_snapshot
        return parent if parent is not None and self._preserves_parent_class_signatures() else None

    @cached_property
    def overlap_class_projections(self) -> tuple[CompactModuleClassProjection, ...]:
        if 'compact_class_projections' in self.__dict__:
            return self.compact_class_projections
        if (parent := self._signature_preserving_parent()) is not None:
            if (parent_projs := parent._cached_overlap_projections()) is not None:
                changed = self._changed_from_parent
                parent_by_path = {p.file_path: p for p in parent_projs}
                spliced: list[CompactModuleClassProjection] = []
                for mod in self.parsed_modules:
                    old_p = parent_by_path[mod.file_path]
                    if mod.file_path not in changed:
                        spliced.append(old_p)
                    else:
                        new_p = next(iter(CompactModuleClassProjectionFamily.collect_raw_overlap_modules((mod,))))
                        spliced.append(replace(new_p, classes=tuple((replace(co, line=cn.line, end_line=cn.end_line) for co, cn in zip(old_p.classes, new_p.classes, strict=True)))))
                return tuple(spliced)
        reused = self._incremental_class_projections(parent_cache_keys=('compact_class_projections', 'overlap_class_projections'), collect=CompactModuleClassProjectionFamily.collect_raw_overlap_modules)
        return reused if reused is not None else tuple(CompactModuleClassProjectionFamily.collect_overlap_modules(self.parsed_modules))

    @cached_property
    def overlap_class_index(self) -> CompactClassFamilyIndex:
        if 'compact_class_index' in self.__dict__:
            return self.compact_class_index
        if (previous := self._previous_compact_class_state) is not None:
            previous_projections, previous_index = previous
            return previous_index.projected(previous_projections, self.overlap_class_projections)
        return build_compact_class_family_index(self.overlap_class_projections)

    @cached_property
    def class_overlap_verdicts(self) -> ClassOverlapVerdicts:
        if (parent := self._signature_preserving_parent()) is not None:
            if (reused_verdicts := parent._cached_class_overlap_verdicts()) is not None:
                return reused_verdicts
        return ClassOverlapVerdicts(self.overlap_class_projections, self.overlap_class_index)

    @cached_property
    def declared_receiver_typing(self) -> DeclaredReceiverTyping:
        if (parent := self._signature_preserving_parent()) is not None:
            if (reused_typing := parent._cached_declared_receiver_typing()) is not None:
                return reused_typing
        return DeclaredReceiverTyping.from_projections(self.overlap_class_projections, self.overlap_class_index)

    @cached_property
    def exact_leaf_method_component_builder(self) -> ExactLeafMethodAncestorPromotionComponentBuilder:
        return ExactLeafMethodAncestorPromotionComponentBuilder.from_modules(self.parsed_modules)

    @cached_property
    def exact_method_role_component_builder(self) -> ExactMethodRoleComponentBuilder:
        return ExactMethodRoleComponentBuilder(self.exact_leaf_method_component_builder)

    @cached_property
    def parallel_mirrored_leaf_family_component_builder(self) -> ParallelMirroredLeafFamilyComponentBuilder:
        return ParallelMirroredLeafFamilyComponentBuilder(self.exact_leaf_method_component_builder)

    @cached_property
    def source_state_id(self) -> str:
        source_files_by_path = {source_file.file_path: source_file for source_file in self.source_index.files}
        return hashlib.blake2s('\x00'.join((*(f'{file_path}\x00{source_files_by_path[file_path].module_name}\x00{int(source_files_by_path[file_path].is_package_init)}\x00{self.sources_by_file_path[file_path]}' for file_path in sorted(self.sources_by_file_path)), *(f'text\x00{file_path}\x00{self.text_files[file_path].identity}' for file_path in sorted(self.text_files)))).encode('utf-8'), digest_size=16).hexdigest()

    @cached_property
    def _derived_class_family_index(self) -> ClassFamilyIndex:
        return self.module_set.fact(ClassFamilyIndex)

    def _existing_class_family_index(self) -> ClassFamilyIndex | None:
        return self.class_family_index if self.class_family_index is not None else self.__dict__.get('_derived_class_family_index')

    @property
    def required_class_family_index(self) -> ClassFamilyIndex:
        return self.class_family_index if self.class_family_index is not None else self._derived_class_family_index

    def execution_snapshot(self) -> CodemodSourceSnapshot:
        return self

    @classmethod
    def from_source_mapping(cls, source_by_path: Mapping[str, str], *, analysis_roots: Iterable[Path]=()) -> CodemodSourceSnapshot:
        return cls.from_modules(ParsedModuleSet(tuple(_parsed_modules_from_source_mapping(canonical_source_mapping(source_by_path), analysis_roots=analysis_roots))))

    @classmethod
    @ScanCache.scope()
    def from_modules(cls, modules: ParsedModuleSet, findings: Iterable[RefactorFinding]=(), *, writable_roots: tuple[Path, ...]=(), read_only_paths: tuple[Path, ...]=()) -> CodemodSourceSnapshot:
        return cls._from_modules_with_indexes(modules.modules, modules.existing_fact(ClassFamilyIndex), build_lazy_source_index_artifacts(modules.modules, tuple(findings)), writable_roots=writable_roots, read_only_paths=read_only_paths)

    @classmethod
    def _from_modules_with_indexes(cls, modules: tuple[ParsedModule, ...], class_family_index: ClassFamilyIndex | None, source_index_artifacts: SourceIndexBuildArtifacts, retained_product_flow_repository: SourceProductFlowRepository | None=None, text_files: Mapping[str, FileText] | None=None, previous_compact_class_state: tuple[tuple[CompactModuleClassProjection, ...], CompactClassFamilyIndex] | None=None, parent_snapshot: CodemodSourceSnapshot | None=None, changed_from_parent: frozenset[str]=frozenset(), writable_roots: tuple[Path, ...]=(), read_only_paths: tuple[Path, ...]=()) -> CodemodSourceSnapshot:
        nodes_by_id = source_index_artifacts.node_index.nodes_by_target_id
        snapshot = cls(source_index=source_index_artifacts.source_index, sources_by_file_path={module.file_path: module.source for module in modules}, class_family_index=class_family_index, module_node_cache={}, ast_target_node_cache=nodes_by_id, ast_target_node_cache_is_partial=len(nodes_by_id) < len(source_index_artifacts.source_index.ast_targets), module_import_graph_cache=None, _retained_product_flow_repository=retained_product_flow_repository, _previous_compact_class_state=previous_compact_class_state, _parent_snapshot=parent_snapshot, _changed_from_parent=changed_from_parent, text_files={} if text_files is None else text_files, writable_roots=writable_roots, read_only_paths=read_only_paths)
        snapshot._parsed_modules_by_file_path.update(((module.file_path, module) for module in modules))
        by_path = snapshot._parsed_modules_by_file_path
        index_files = source_index_artifacts.source_index.files
        if len(by_path) == len(index_files) and all((sf.file_path in by_path for sf in index_files)):
            snapshot.__dict__['parsed_modules'] = tuple((by_path[sf.file_path] for sf in index_files))
        return snapshot

    def with_virtual_sources(self, source_overlay: Mapping[str, str]) -> CodemodSourceSnapshot:
        if not source_overlay:
            return self
        if (projected := self._projected_states.get((overlay := tuple(sorted(source_overlay.items()))))) is None:
            projected = self._projected_state(source_overlay)
            self._projected_states[overlay] = projected
        return projected

    def _projected_state(self, source_overlay: Mapping[str, str]) -> CodemodSourceSnapshot:
        if not (projection := self.source_projection(source_overlay)).changed_modules:
            return self
        existing_product_flow = self.__dict__.get('product_flow_repository') or self._retained_product_flow_repository
        existing_class_index = self._existing_class_family_index()
        return type(self)._from_modules_with_indexes(projection.projected_modules, None if existing_class_index is None else existing_class_index.projected(self.parsed_modules, projection.projected_modules), self._source_index_build_artifacts.projected_with_module_overlay(projection.projected_modules, projection.changed_modules), retained_product_flow_repository=None if existing_product_flow is None else existing_product_flow.projected_with_source_projection(projection), text_files=self.text_files, previous_compact_class_state=self._compact_class_predecessor(), parent_snapshot=self, changed_from_parent=frozenset((module.file_path for module in projection.changed_modules)), writable_roots=self.writable_roots, read_only_paths=self.read_only_paths)

    @cached_property
    def _source_index_build_artifacts(self) -> SourceIndexBuildArtifacts:
        return SourceIndexBuildArtifacts(source_index=self.source_index, node_index=AstTargetNodeIndex(dict(cached) if (cached := self.ast_target_node_cache) is not None else dict(self.ast_target_nodes_by_id)))

    def with_source_file_creations(self, creations: Iterable[SourceFileCreation]) -> CodemodSourceSnapshot:
        creation_tuple = SourceFileCreation.distinct(creations)
        path_tuple = tuple((creation.file_path for creation in creation_tuple))
        duplicate_paths = SourceFileCreation.conflicting_paths(creation_tuple)
        existing_paths = tuple(sorted(set(path_tuple).intersection(self.sources_by_file_path)))
        if duplicate_paths or existing_paths:
            conflicting_path = (existing_paths or duplicate_paths)[0]
            raise CodemodOperationPreflightError(CodemodOperationPreflightReport(operation=next((creation for creation in reversed(creation_tuple) if creation.file_path == conflicting_path)).operation_key, status=CodemodPreflightStatus.FAILED, message='Source creation requires one authority per new path', detail=SourceCreationConflictPreflightDetail(duplicate_source_paths=duplicate_paths, existing_source_paths=existing_paths), needs=(NeededInput.OPERATION,)))
        return self.with_virtual_sources({creation.file_path: creation.source for creation in creation_tuple})

    def without_source_paths(self, file_paths: Iterable[str]) -> CodemodSourceSnapshot:
        if not (removed := frozenset(file_paths)):
            return self
        if (missing := removed.difference(self.sources_by_file_path)):
            raise ValueError(f'Cannot delete unindexed sources: {tuple(sorted(missing))!r}')
        remaining = tuple((module for module in self.parsed_modules if module.file_path not in removed))
        existing_class_index = self._existing_class_family_index()
        parent_snapshot = self if 'compact_class_projections' in self.__dict__ or 'overlap_class_projections' in self.__dict__ or self._parent_snapshot is None else self._parent_snapshot
        return type(self)._from_modules_with_indexes(remaining, None if existing_class_index is None else existing_class_index.projected(self.parsed_modules, remaining), self._source_index_build_artifacts.projected_with_module_overlay(remaining, ()), text_files=self.text_files, previous_compact_class_state=self._compact_class_predecessor(), parent_snapshot=parent_snapshot, changed_from_parent=frozenset() if parent_snapshot is self else self._changed_from_parent, writable_roots=self.writable_roots, read_only_paths=self.read_only_paths)

    def source_projection(self, source_overlay: Mapping[str, str]) -> ParsedModuleSourceProjection:
        return ParsedModuleSourceProjection(modules=self.parsed_modules, source_overlay_by_file_path=source_overlay)

    @cached_property
    def parsed_modules(self) -> tuple[ParsedModule, ...]:
        return tuple((self.parsed_module_for_source_path(source_file.file_path) for source_file in self.source_index.files))

    @cached_property
    def module_set(self) -> ParsedModuleSet:
        modules = ParsedModuleSet(self.parsed_modules)
        if (existing_class_index := self._existing_class_family_index()) is not None:
            modules.with_fact(existing_class_index)
        return modules

    @cached_property
    def source_signatures_by_file_path(self) -> Mapping[str, str]:
        cached = self._parsed_modules_by_file_path
        return {file_path: parsed.source_signature if (parsed := cached.get(file_path)) is not None else CodemodSourceRevision.hash_source(source) for file_path, source in self.sources_by_file_path.items()}

    def simulate_rewrites(self, rewrites: Iterable[PlannedSourceRewrite], *, backend: CodemodBackend | None=None) -> CodemodSimulationReport:
        return simulate_planned_rewrites(self.source_index, rewrites, self.sources_by_file_path, backend=backend, known_hashes=self.source_signatures_by_file_path)

    def validate_rewrites(self, rewrites: Iterable[PlannedSourceRewrite], *, backend: CodemodBackend | None=None) -> dict[str, str]:
        return validate_planned_rewrites(self.source_index, rewrites, self.sources_by_file_path, backend=backend)

    def apply_rewrites(self, rewrites: Iterable[PlannedSourceRewrite], *, backend: CodemodBackend | None=None) -> dict[str, str]:
        return SourceRewriteSimulationAuthority(source_index=self.source_index, sources_by_file_path=self.sources_by_file_path, backend=backend or CodemodBackend.AST_SPAN).apply_rewrites(rewrites)

    def evaluate_guard_suite(self, guard_suite: ArchitectureGuardSuite) -> ArchitectureGuardReport:
        return guard_suite.evaluate(self.source_index, self.sources_by_file_path, module_nodes_by_file_path=self.module_nodes_by_file_path)

    def plan_from_findings(self, findings: Iterable[RefactorFinding], *, detector_ids: Iterable[str]=(), frontier_budget: FindingRecipeFrontierBudget | None=None) -> FindingRecipePlan:
        return codemod_plan_from_findings(findings, detector_ids=detector_ids, frontier_budget=frontier_budget, selector_context=self)

    def source_index_report(self) -> SourceIndex:
        return (self.source_index)

    def resolve_selector(self, selector: CodemodTargetSelector) -> CodemodSelectorResolutionReport:
        return CodemodSelectorResolutionReport.from_selector_context(selector, self)

    def target_source_report(self, selector: CodemodTargetSelector) -> CodemodTargetSourceReport:
        return CodemodTargetSourceReport.from_selector_context(selector, self)

    def unified_diff(self, simulation: CodemodSimulationReport, *, fromfile_prefix: str='a/', tofile_prefix: str='b/') -> str:
        return format_codemod_unified_diff(simulation, self.sources_by_file_path, fromfile_prefix=fromfile_prefix, tofile_prefix=tofile_prefix)

    @staticmethod
    def _referenced_import_modules_for_parsed(parsed: ParsedModule) -> frozenset[str]:
        referenced: set[str] = set()
        identity = parsed.module_path_identity
        for statement in parsed.fact(ModuleImportStatements).imports:
            if isinstance(statement, ast.Import):
                for alias in statement.names:
                    parts = alias.name.split('.')
                    referenced.update(('.'.join(parts[:length]) for length in range(1, len(parts) + 1)))
            elif isinstance(statement, ast.ImportFrom):
                if (resolved := identity.resolve_import_from_module(imported_module=statement.module, level=statement.level)) is None:
                    continue
                referenced.add(resolved)
                referenced.update((f'{resolved}.{alias.name}' for alias in statement.names if alias.name != '*'))
        return frozenset(referenced)

    @cached_property
    def _referenced_import_modules_by_path(self) -> dict[str, frozenset[str]]:
        if (parent := self._parent_snapshot) is not None:
            parent_map = parent._referenced_import_modules_by_path
            updated = dict(parent_map)
            current_paths = self._parsed_modules_by_file_path
            for removed in parent_map.keys() - current_paths.keys():
                updated.pop(removed, None)
            for path in self._changed_from_parent:
                if (parsed := current_paths.get(path)) is None:
                    updated.pop(path, None)
                else:
                    updated[path] = self._referenced_import_modules_for_parsed(parsed)
            return updated
        return {parsed.file_path: self._referenced_import_modules_for_parsed(parsed) for parsed in self.parsed_modules}

    @cached_property
    def _all_referenced_import_modules(self) -> frozenset[str]:
        return frozenset((_item for names in self._referenced_import_modules_by_path.values() for _item in names))

    @cached_property
    def _isolated_prelude_creation_paths(self) -> frozenset[str]:
        if (parent := self._parent_snapshot) is None or not (changed := self._changed_from_parent):
            return frozenset()
        parent_sources = parent.sources_by_file_path
        parent_referenced = parent._all_referenced_import_modules
        graph = self.module_import_graph
        for file_path in changed:
            if file_path in parent_sources or (module_node := self.module_nodes_by_file_path.get(file_path)) is None:
                return frozenset()
            for index, statement in enumerate(module_node.body):
                if not (index == 0 and isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Constant) and isinstance(statement.value.value, str) or (isinstance(statement, ast.ImportFrom) and statement.level == 0 and (statement.module == '__future__'))):
                    return frozenset()
            if (module_name := graph.module_name_for_file_path(file_path)) is None or module_name in parent_referenced:
                return frozenset()
        return changed

    def recipe_derivation_context(self, recipe: RefactorRecipe) -> CodemodSourceSnapshot:
        if not (isolated := self._isolated_prelude_creation_paths) or (parent := self._parent_snapshot) is None or (not (other_paths := (isolated - frozenset((creation.file_path for creation in recipe.source_file_creations(parent)))))) or any((ref in other_paths or any((other.endswith(f'/{ref}') for other in other_paths)) for ref in tuple((target.file_path for target in recipe.referenced_source_targets() if target.file_path is not None)))):
            return self
        candidate = recipe.rewrite_context(parent).execution_snapshot()
        return candidate if all((report.status.is_passed for report in recipe.preflight_reports(candidate))) else self

    def edit_batch_for_recipes(self, recipes: Iterable[RefactorRecipe]) -> NominalEditBatch:
        edits: list[NominalSourceEdit] = []
        refused: list[CodemodOperationPreflightReport] = []
        for recipe in recipes:
            recipe_context = self.recipe_derivation_context(recipe)
            try:
                edits.extend((edit for index, operation in enumerate(recipe.operations) for edit in operation.originated_edits(recipe_context, recipe_id=recipe.recipe_id, plan_item_index=index)))
            except CodemodOperationPreflightError as error:
                refused.extend(error.reports)
        CodemodPlanPreflightReport(tuple(refused)).require_clean()
        return NominalEditBatch(self, tuple(edits))

    def _planned_rewrites_from_physical_edits(self, replacements: tuple[PhysicalSourceEdit, ...]) -> tuple[PlannedSourceRewrite, ...]:
        return tuple((self._planned_rewrite(group) for group in self._merged_replacement_groups(replacements)))

    def _materialized_contributors(self, edit: PhysicalSourceEdit) -> PhysicalSourceEdit:
        return replace(edit, contributors=SourceRewriteContributor.merge(edit.contributors, (SourceRewriteContributor(
            recipe_id=origin.recipe_id, plan_item_declaration=origin.plan_item_declaration, plan_item_index=origin.plan_item_index, file_path=edit.file_path, line=edit.start_line,
            end_line=edit.end_line,
            source_hash=CodemodSourceRevision.hash_source(SourceLineSpan(edit.start_line, edit.end_line).source_from(self.sources_by_file_path[edit.file_path])),
        ) for origin in edit.origins)), origins=())

    def _merged_replacement_groups(self, replacements: tuple[PhysicalSourceEdit, ...]) -> tuple[_RecipeReplacementGroup, ...]:
        groups = [_RecipeReplacementGroup(target=self._smallest_enclosing_target((replacement,)), replacements=(replacement,)) for replacement in replacements]
        changed = True
        while changed:
            changed = False
            merged_groups: list[_RecipeReplacementGroup] = []
            for group in sorted(groups, key=self._group_sort_key):
                if not merged_groups:
                    merged_groups.append(group)
                    continue
                if not PlannedRewriteSelectionAuthority.overlaps((previous := merged_groups[-1]).target, group.target):
                    merged_groups.append(group)
                    continue
                merged_groups[-1] = _RecipeReplacementGroup(target=self._smallest_enclosing_target((_replacements := (*previous.replacements, *group.replacements))), replacements=_replacements)
                changed = True
            groups = merged_groups
        return sorted_tuple(groups, key=self._group_sort_key)

    def _planned_rewrite(self, group: _RecipeReplacementGroup) -> PlannedSourceRewrite:
        return PlannedSourceRewrite(target_id=(target := group.target).target_id, replacement_source=SourceTargetEditor(self.sources_by_file_path, target).replacement_source(group.replacements), rationale=_joined_rationales((replacement.rationale for replacement in group.replacements)), contributors=SourceRewriteContributor.merge(*(replacement.contributors for replacement in group.replacements)))

    def _smallest_enclosing_target(self, replacements: tuple[PhysicalSourceEdit, ...]) -> AstTargetDigest:
        if len((file_paths := {replacement.file_path for replacement in replacements})) != 1:
            raise ValueError('Recipe operation groups must not cross source files')
        file_path = next(iter(file_paths))
        start_line = min((replacement.start_line for replacement in replacements))
        end_line = max((replacement.end_line for replacement in replacements))
        if (target := self.source_index.targets_by_file.smallest_enclosing_target(file_path, start_line, end_line)) is None:
            raise ValueError(f'No source-index target encloses {file_path!r} lines {start_line}:{end_line}')
        return target

    def _group_sort_key(self, group: _RecipeReplacementGroup) -> tuple[str, int, int, str]:
        return ((target := group.target).file_path, target.line, target.end_line, target.qualname)

    def context_for_recipe(self, recipe):
        return self.recipe_derivation_context(recipe)

@dataclass(frozen=True)
class _RecipeReplacementGroup:
    target: AstTargetDigest
    replacements: tuple[PhysicalSourceEdit, ...]

@dataclass(frozen=True)
class NominalEditBatch:
    compiler: CodemodSourceSnapshot
    edits: tuple[NominalSourceEdit, ...]

    @cached_property
    def windows(self) -> tuple[SourceEditWindowABC, ...]:
        return tuple((window for group in NominalSourceEdit.declaration_groups(tuple((window for group in NominalSourceEdit.declaration_groups(self.edits, lambda edit: edit) for window in group[0].resolved_peer_windows(group, self.compiler))), lambda window: window.physical_edit) for window in group[0].physical_edit.coalesced_window_peers(group, self.compiler)))

    @cached_property
    def physical_edits(self) -> tuple[PhysicalSourceEdit, ...]:
        return PhysicalSourceEdit.require_compatible(tuple((self.compiler._materialized_contributors(window.physical_edit) for window in self.windows)))

    @cached_property
    def planned_rewrites(self) -> tuple[PlannedSourceRewrite, ...]:
        return self.compiler._planned_rewrites_from_physical_edits(self.physical_edits)

    def released(self, *, anchor_snapshot: CodemodSourceSnapshot) -> NominalEditBatch:
        detached = NominalEditBatch(compiler=anchor_snapshot, edits=self.edits)
        for cached_attr in ('windows', 'physical_edits', 'planned_rewrites'):
            if cached_attr in self.__dict__:
                detached.__dict__[cached_attr] = self.__dict__[cached_attr]
        return detached


@dataclass(frozen=True)
class RefactorRecipe(CodemodPayloadRecord):
    recipe_id: str
    operations: tuple[RefactorRecipeOperation, ...] = ()
    guard_suite: ArchitectureGuardSuite = codemod_payload_field(ArchitectureGuardSuitePayloadValueCodec(), field_name=ARCHITECTURE_GUARDS_PAYLOAD_FIELD, default_factory=ArchitectureGuardSuite)
    reason: str = ''
    authority_claims: tuple[AuthorityClaim, ...] = ()

    def has_effective_rewrites(self, selector_context: CodemodSelectorContext | None) -> bool:
        return bool(self.operations) if selector_context is None else True if self.created_source_paths(selector_context) or self.source_file_deletions(selector_context) or self.text_file_changes(selector_context) else bool(self.source_rewrite_batch(selector_context.execution_snapshot()))

    def with_authority_claim(self, claim: AuthorityClaim) -> RefactorRecipe:
        return replace(self, authority_claims=(*self.authority_claims, claim))

    def active_guard_suite(self, guard_suite: ArchitectureGuardSuite | None=None) -> ArchitectureGuardSuite:
        return self.guard_suite if guard_suite is None else guard_suite.merge(self.guard_suite)

    def with_operation(self, operation: RefactorRecipeOperation) -> RefactorRecipe:
        return replace(self, operations=(*self.operations, replace(operation, rationale=operation.rationale or self.reason)))

    def with_proved_operation(self, operation: RefactorRecipeOperation, context: CodemodSelectorContext) -> RefactorRecipe:
        recipe = self.with_operation(operation)
        recipe.operations[-1].resolve_for_context(context).source_edits(context)
        return recipe

    def with_proved_operations(self, operations: Sequence[RefactorRecipeOperation], context: CodemodSelectorContext) -> RefactorRecipe:
        recipe = self
        for operation in operations:
            recipe = recipe.with_proved_operation(operation, context)
        return recipe

    def source_rewrite_batch(self, snapshot: CodemodSourceSnapshot) -> tuple[PlannedSourceRewrite, ...]:
        return CodemodPlanDocument(recipes=(self,)).source_rewrite_batch(snapshot)

    def created_source_paths(self, context: CodemodSelectorContext) -> tuple[str, ...]:
        return tuple((creation.file_path for creation in self.source_file_creations(context)))

    def source_file_creations(self, context: CodemodSelectorContext) -> tuple[SourceFileCreation, ...]:
        return tuple((creation for operation in self.operations for creation in operation.source_file_creations(context)))

    def source_file_deletions(self, context: CodemodSelectorContext) -> tuple[SourceFileDeletion, ...]:
        return tuple((deletion for operation in self.operations for deletion in operation.source_file_deletions(context)))

    def text_file_changes(self, context: CodemodSelectorContext) -> tuple[TextFileChange, ...]:
        return tuple((edit for operation in self.operations for edit in operation.text_file_changes(context)))

    def rewrite_context(self, context: CodemodSelectorContext) -> CodemodSelectorContext:
        return context if not (creations := self.source_file_creations(context)) else context.execution_snapshot().with_source_file_creations(creations)

    def preflight_reports(self, context: CodemodSelectorContext) -> tuple[CodemodOperationPreflightReport, ...]:
        return context.retained_operation_derivation((self, RefactorRecipe.preflight_reports), lambda: (*self.authority_claim_preflight_reports(context), *(report for operation in self.operations for report in operation.preflight_reports(context))))

    def authority_claim_preflight_reports(self, context: CodemodSelectorContext) -> tuple[CodemodOperationPreflightReport, ...]:
        return (report,) if (report := self.authority_claim_preflight_report(context)) is not None else ()

    def authority_claim_preflight_report(self, context: CodemodSelectorContext | None) -> CodemodOperationPreflightReport | None:
        try:
            declared_claims = self.declared_authority_claims(context) if context is not None else ()
        except CodemodOperationPreflightError as error:
            return CodemodOperationPreflightReport(operation=authority_claim_payload_field_name, status=CodemodPreflightStatus.FAILED, message=error.report.message, detail=AuthorityClaimDeclarationPreflightDetail(recipe_id=self.recipe_id, declaration_preflight=error.report), needs=error.needs)
        if not (claims := tuple(dict.fromkeys((*self.authority_claims, *declared_claims)))):
            return None
        if context is None:
            return CodemodOperationPreflightReport(operation=authority_claim_payload_field_name, status=CodemodPreflightStatus.FAILED, message='generated recipe authority claims require source-index preflight context', detail=AuthorityClaimContextPreflightDetail(self.recipe_id), needs=(NeededInput.OPERATION,))
        _resolver_source_index, _resolver_declared_claims = context.source_index, declared_claims
        resolutions = tuple((authority_claim_source_index_resolver_resolve(claim, _f_source_index=_resolver_source_index, _f_declared_claims=_resolver_declared_claims) for claim in claims))
        failed_resolutions = tuple((resolution for resolution in resolutions if not resolution.is_actionable))
        return CodemodOperationPreflightReport(operation=authority_claim_payload_field_name, status=CodemodPreflightStatus.FAILED if failed_resolutions else CodemodPreflightStatus.PASSED, message='authority claims unresolved or ambiguous' if failed_resolutions else 'authority claims resolved', detail=AuthorityClaimResolutionPreflightDetail(recipe_id=self.recipe_id, resolutions=resolutions, findings=tuple((unresolved_resolution(self.recipe_id, resolution) for resolution in failed_resolutions))), needs=(NeededInput.OPERATION,) if failed_resolutions else ())

    def declared_authority_claims(self, context: CodemodSelectorContext) -> tuple[AuthorityClaim, ...]:
        return tuple((claim for operation in self.operations for claim in operation.declared_authority_claims(context)))

    def declared_architecture_guard_rules(self, context: CodemodSelectorContext) -> tuple[ArchitectureGuardRule, ...]:
        return tuple((rule for operation in self.operations for rule in operation.declared_architecture_guard_rules(context)))

    def with_declared_architecture_guards(self, context: CodemodSelectorContext) -> RefactorRecipe:
        return replace(self, guard_suite=self.guard_suite.merge(ArchitectureGuardSuite(self.declared_architecture_guard_rules(context))))

    def effective_authority_claims(self, context: CodemodSelectorContext | None) -> tuple[AuthorityClaim, ...]:
        return tuple(dict.fromkeys((*self.authority_claims, *(self.declared_authority_claims(context) if context is not None else ()))))

    def simulate(self, snapshot: CodemodSourceSnapshot, *, backend: CodemodBackend | None=None, guard_suite: ArchitectureGuardSuite | None=None) -> RefactorRecipeSimulation:
        return RefactorRecipeSimulation(recipe=(document_simulation := CodemodPlanDocument(recipes=(self,), guard_suite=self.active_guard_suite(guard_suite)).simulate(snapshot, backend=backend)).document.recipes[0], preflight_report=document_simulation.preflight_report, simulation=document_simulation.simulation, architecture_guard_report=document_simulation.architecture_guard_report)

    def referenced_source_targets(self):
        return self.records_of_type(SourceRewriteTarget)

class CodemodPlanRoot:

    @classmethod
    def from_json_value(cls, value: PayloadValue) -> CodemodPlanRoot:
        if isinstance(value, Mapping):
            if CodemodPlanSequence.payload_bindings().has_field_in(value):
                return CodemodPlanSequence.from_json_value(value)
            if (synthesized := (None if CodemodPlanDocument.payload_bindings().has_field_in(value) or not _SynthesizedClassPlanEnvelope.payload_bindings().has_field_in(value) else _SynthesizedClassPlanEnvelope.from_json_value(cast(PayloadObject, value)).resolved_document())) is not None:
                return synthesized
        return CodemodPlanDocument.from_json_value(value)

    @abstractmethod
    def as_sequence(self) -> CodemodPlanSequence:
        raise NotImplementedError

    @abstractmethod
    def simulate(self, snapshot: CodemodSourceSnapshot, *, backend: CodemodBackend | None=None) -> CodemodPlanDocumentSimulation | CodemodPlanSequenceSimulation:
        raise NotImplementedError

@dataclass(frozen=True)
class CodemodPlanDocument(CodemodPayloadRecord, CodemodPlanRoot):
    recipes: tuple[RefactorRecipe, ...] = ()
    guard_suite: ArchitectureGuardSuite = codemod_payload_field(ArchitectureGuardSuitePayloadValueCodec(), field_name=ARCHITECTURE_GUARDS_PAYLOAD_FIELD, default_factory=ArchitectureGuardSuite)

    @classmethod
    def compose(cls, documents: Iterable[CodemodPlanDocument]) -> CodemodPlanDocument:
        document_tuple = tuple(documents)
        return cls(recipes=tuple((recipe for document in document_tuple for recipe in document.recipes)), guard_suite=ArchitectureGuardSuite().merge(*(document.guard_suite for document in document_tuple)))

    @property
    def has_recipes(self) -> bool:
        return bool(self.recipes)

    def declared_target_file_paths(self, snapshot: CodemodSourceSnapshot) -> frozenset[str]:
        known = snapshot.sources_by_file_path
        resolved: set[str] = set()
        for recipe in self.recipes:
            for operation in recipe.operations:
                if not (raw := operation.target.file_path):
                    continue
                if raw in known:
                    resolved.add(raw)
                    continue
                if (candidate := str(Path(raw).resolve())) in known:
                    resolved.add(candidate)
        return frozenset(resolved)

    @property
    def has_architecture_guards(self) -> bool:
        return not self.combined_guard_suite.is_empty

    def as_sequence(self) -> CodemodPlanSequence:
        return CodemodPlanSequence.from_document(self)

    @property
    def combined_guard_suite(self) -> ArchitectureGuardSuite:
        return self.guard_suite.merge(*(recipe.guard_suite for recipe in self.recipes))

    def with_declared_architecture_guards(self, context: CodemodSelectorContext) -> CodemodPlanDocument:
        return replace(self, recipes=tuple((recipe.with_declared_architecture_guards(context.context_for_recipe(recipe)) for recipe in self.recipes)))

    def source_rewrite_batch(self, snapshot: CodemodSourceSnapshot) -> tuple[PlannedSourceRewrite, ...]:
        preflight = self.preflight(snapshot)
        preflight.report.require_clean()
        return preflight.rewrites

    def preflight_snapshot(self, snapshot: CodemodSourceSnapshot) -> CodemodPlanPreflightReport:
        return self.as_sequence().preflight_snapshot(snapshot)

    def preflight(self, snapshot: CodemodSourceSnapshot) -> CodemodPlanDocumentPreflight:
        return CodemodPlanDocumentPreflight.from_snapshot(self, snapshot)

    def preflight_rewrite_snapshot(self, rewrite_snapshot: CodemodSourceSnapshot) -> CodemodPlanPreflightReport:
        return CodemodPlanPreflightReport(tuple((report for recipe in self.recipes for report in recipe.preflight_reports(rewrite_snapshot.recipe_derivation_context(recipe)))))

    def rewrite_snapshot(self, snapshot: CodemodSourceSnapshot) -> CodemodSourceSnapshot:
        return snapshot.with_source_file_creations(self.source_file_creations(snapshot))

    def source_file_creations(self, snapshot: CodemodSourceSnapshot) -> tuple[SourceFileCreation, ...]:
        return tuple((creation for recipe in self.recipes for creation in recipe.source_file_creations(snapshot)))

    def source_file_deletions(self, snapshot: CodemodSelectorContext) -> tuple[SourceFileDeletion, ...]:
        return tuple((deletion for recipe in self.recipes for deletion in recipe.source_file_deletions(snapshot.context_for_recipe(recipe))))

    def text_file_changes(self, snapshot: CodemodSelectorContext) -> tuple[TextFileChange, ...]:
        return tuple((edit for recipe in self.recipes for edit in recipe.text_file_changes(snapshot.context_for_recipe(recipe))))

    @ScanCache.scope()
    def simulate(self, snapshot: CodemodSourceSnapshot, *, backend: CodemodBackend | None=None) -> CodemodPlanDocumentSimulation:
        return self.preflight(snapshot).simulate(backend=backend)

    def referenced_source_targets(self):
        return self.records_of_type(SourceRewriteTarget)

@dataclass(frozen=True)
class CodemodPlanDocumentPreflight:
    document: CodemodPlanDocument
    base_snapshot: CodemodSourceSnapshot
    rewrite_snapshot: CodemodSourceSnapshot
    report: CodemodPlanPreflightReport
    edit_batch: NominalEditBatch | None
    rewrites = AliasProperty[tuple[PlannedSourceRewrite, ...]]('required_edit_batch.planned_rewrites')

    @property
    def required_edit_batch(self) -> NominalEditBatch:
        self.report.require_clean()
        if self.edit_batch is None:
            raise ValueError('Clean document preflight requires a compiled edit batch')
        return self.edit_batch

    @property
    def structural_file_paths(self) -> frozenset[str]:
        return frozenset((*(creation.file_path for creation in self.document.source_file_creations(self.base_snapshot)), *(deletion.file_path for deletion in self.document.source_file_deletions(self.rewrite_snapshot)), *(change.file_path for change in self.document.text_file_changes(self.rewrite_snapshot))))

    @property
    def touched_file_paths(self) -> frozenset[str]:
        return frozenset((*(edit.file_path for edit in self.required_edit_batch.physical_edits), *self.structural_file_paths))

    @cached_property
    def touched_class_symbols(self) -> frozenset[str]:
        index = self.base_snapshot.overlap_class_index

        def _build_spans() -> dict[str, tuple[tuple[int, int, str], ...]]:
            by_fp: dict[str, list[tuple[int, int, str]]] = defaultdict(list)
            for rec in index.classes_by_symbol.values():
                by_fp[rec.file_path].append((rec.line, rec.end_line or rec.line, rec.symbol))
            return {fp: tuple(items) for fp, items in by_fp.items()}
        spans_by_file = self.base_snapshot.retained_operation_derivation(('_overlap_class_spans_by_file',), _build_spans)
        touched_classes: set[str] = set()
        for pe in self.required_edit_batch.physical_edits:
            pe.collect_overlapping_class_symbols(spans_by_file.get(pe.file_path, ()), touched_classes)
        return frozenset(touched_classes)

    @cached_property
    def affected_mro_symbols(self) -> frozenset[str]:
        if not (touched_classes := self.touched_class_symbols):
            return frozenset()
        index = self.base_snapshot.overlap_class_index
        closure: set[str] = set(touched_classes)
        for csym in touched_classes:
            closure.update(index.ancestor_symbols(csym))
            closure.update(index.descendant_symbols(csym))
        return frozenset(closure)

    def can_compose_with(self, structural_paths: set[str], edits_by_file: Mapping[str, Sequence[PhysicalSourceEdit]], touched_classes: set[str], mro_neighbors: set[str]) -> bool:
        own_structural = self.structural_file_paths
        if own_structural and (not own_structural.isdisjoint(structural_paths) or any((p in edits_by_file for p in own_structural))):
            return False
        if structural_paths and (not self.touched_file_paths.isdisjoint(structural_paths)):
            return False
        if self.touched_class_symbols and mro_neighbors and (not self.touched_class_symbols.isdisjoint(mro_neighbors)):
            return False
        if touched_classes and (not self.affected_mro_symbols.isdisjoint(touched_classes)):
            return False
        for pe in self.required_edit_batch.physical_edits:
            prev_edits = edits_by_file.get(pe.file_path)
            if not prev_edits:
                continue
            for prev in prev_edits:
                if pe.conflicts_with(prev) or pe.conflicts_on_declared_members(prev):
                    return False
        return True

    def validate_rewrites(self, *, backend: CodemodBackend | None=None) -> None:
        edit_batch = self.required_edit_batch
        rewritten_sources = edit_batch.compiler.validate_rewrites(edit_batch.planned_rewrites, backend=backend)
        self.base_snapshot.module_import_graph.require_no_newly_introduced_cycles_for_sources(rewritten_sources)
        require_no_uncovered_cross_repo_consumers(tuple(self.rewrite_snapshot.parsed_modules), rewritten_sources, frozenset((deletion.file_path for deletion in self.document.source_file_deletions(self.rewrite_snapshot))), tuple((recipe.recipe_id for recipe in self.document.recipes)), writable_roots=self.base_snapshot.writable_roots)

    @classmethod
    def compose_disjoint(cls, preflights: Iterable[CodemodPlanDocumentPreflight]) -> CodemodPlanDocumentPreflight:
        if not (preflight_tuple := tuple(preflights)):
            raise ValueError('compose_disjoint requires at least one preflight')
        if len(preflight_tuple) == 1:
            return preflight_tuple[0]
        base_snapshot = preflight_tuple[0].base_snapshot
        if any((preflight.base_snapshot is not base_snapshot for preflight in preflight_tuple[1:])):
            raise ValueError('compose_disjoint requires preflights over the same base_snapshot')
        seen_structural: set[str] = set()
        seen_touched: set[str] = set()
        overlapping: set[str] = set()
        for preflight in preflight_tuple:
            own_structural = preflight.structural_file_paths
            touched = preflight.touched_file_paths
            overlapping.update(seen_structural.intersection(touched))
            overlapping.update(own_structural.intersection(seen_touched))
            seen_structural.update(own_structural)
            seen_touched.update(touched)
        if overlapping:
            raise ValueError('compose_disjoint requires disjoint structural file operations; overlapping path(s): ' + ', '.join(sorted(overlapping)))
        combined_document = CodemodPlanDocument.compose((preflight.document for preflight in preflight_tuple))
        combined_creations = tuple((creation for preflight in preflight_tuple for creation in preflight.document.source_file_creations(base_snapshot)))
        combined_rewrite_snapshot = base_snapshot.with_source_file_creations(combined_creations) if combined_creations else base_snapshot
        combined_batch = NominalEditBatch(combined_rewrite_snapshot, tuple((edit for preflight in preflight_tuple for edit in preflight.required_edit_batch.edits)))
        _ = combined_batch.physical_edits
        return cls(document=combined_document, base_snapshot=base_snapshot, rewrite_snapshot=combined_rewrite_snapshot, report=CodemodPlanPreflightReport(tuple((report for preflight in preflight_tuple for report in preflight.report.reports))), edit_batch=combined_batch)

    @classmethod
    @ScanCache.scope()
    def from_snapshot(cls, document: CodemodPlanDocument, snapshot: CodemodSourceSnapshot) -> CodemodPlanDocumentPreflight:
        document = replace(document, recipes=tuple((replace(recipe, operations=tuple((operation.resolve_for_context(snapshot) for operation in recipe.operations))) for recipe in document.recipes)))
        recipe_ids = tuple((recipe.recipe_id for recipe in document.recipes))
        creations = document.source_file_creations(snapshot)
        if (creation_write_report := snapshot.read_only_write_report((creation.file_path for creation in creations), recipe_ids)) is not None:
            return cls(document=document, base_snapshot=snapshot, rewrite_snapshot=snapshot, report=CodemodPlanPreflightReport((creation_write_report,)), edit_batch=None)
        rewrite_snapshot = document.rewrite_snapshot(snapshot)
        report = document.preflight_rewrite_snapshot(rewrite_snapshot)
        edit_batch = None
        if report.is_clean:
            try:
                document = document.with_declared_architecture_guards(rewrite_snapshot)
                candidate = rewrite_snapshot.edit_batch_for_recipes(document.recipes)
                candidate.planned_rewrites
                if (read_only_report := snapshot.read_only_write_report((*(edit.file_path for edit in candidate.physical_edits), *(creation.file_path for creation in creations), *(deletion.file_path for deletion in document.source_file_deletions(rewrite_snapshot)), *(change.file_path for change in document.text_file_changes(rewrite_snapshot))), recipe_ids)) is not None:
                    report = CodemodPlanPreflightReport((*report.reports, read_only_report))
                else:
                    edit_batch = candidate
            except CodemodOperationPreflightError as error:
                report = CodemodPlanPreflightReport((*report.reports, *error.reports))
        return cls(document=document, base_snapshot=snapshot, rewrite_snapshot=rewrite_snapshot, report=report, edit_batch=edit_batch)

    @ScanCache.scope()
    def simulate(self, *, backend: CodemodBackend | None=None) -> CodemodPlanDocumentSimulation:
        edit_batch = self.required_edit_batch
        simulation = edit_batch.compiler.simulate_rewrites(edit_batch.planned_rewrites, backend=backend).with_creations(self.document.source_file_creations(self.base_snapshot)).with_deletions(self.document.source_file_deletions(self.rewrite_snapshot)).with_text_file_rewrites(TextFileChange.rewrites(self.document.text_file_changes(self.rewrite_snapshot))).with_base_snapshot(self.base_snapshot)
        after_snapshot_projection = CodemodAfterSnapshotProjection(base_snapshot=self.rewrite_snapshot, source_overlay_by_file_path=simulation.rewritten_sources, deleted_file_paths=simulation.deleted_file_paths, text_file_rewrites=simulation.text_file_rewrites)
        active_guard_suite = self.document.combined_guard_suite
        candidate = CodemodPlanDocumentSimulation(document=self.document, edit_batch=edit_batch, preflight_report=self.report, simulation=simulation, architecture_guard_report=active_guard_suite.clean_report() if active_guard_suite.is_empty else after_snapshot_projection.snapshot.evaluate_guard_suite(active_guard_suite), after_snapshot_projection=after_snapshot_projection)
        reports: list[CodemodOperationPreflightReport] = []
        for recipe in self.document.recipes:
            for operation in recipe.operations:
                try:
                    reports.extend(operation.simulation_reports(candidate))
                except CodemodOperationPreflightError as error:
                    reports.append(error.report)
        before_parsed_modules = tuple(self.rewrite_snapshot.parsed_modules)
        after_parsed_modules = tuple(after_snapshot_projection.snapshot.parsed_modules)
        recipe_ids = tuple((recipe.recipe_id for recipe in self.document.recipes))
        if (composed := composed_import_report(before_parsed_modules, after_parsed_modules, frozenset((*simulation.rewritten_sources, *simulation.deleted_file_paths)), recipe_ids)) is not None:
            reports.append(composed)
        if (cross_repo := cross_repo_consumer_report(before_parsed_modules, simulation.rewritten_sources, frozenset(simulation.deleted_file_paths), recipe_ids, writable_roots=self.base_snapshot.writable_roots)) is not None:
            reports.append(cross_repo)
        if ChangedCallBindingProof.has_candidate_signature_changes(before_parsed_modules, after_parsed_modules) and (binding := ChangedCallBindingProof(self.rewrite_snapshot.product_flow_repository, after_snapshot_projection.snapshot.product_flow_repository, after_parsed_modules, before_parsed_modules).report()) is not None:
            reports.append(binding)
        return candidate if not reports else replace(candidate, preflight_report=CodemodPlanPreflightReport((*self.report.reports, *reports)))


@dataclass(frozen=True)
class _SynthesizedPlanDocumentWrapper(CodemodPayloadRecord):
    document: CodemodPlanDocument

    @classmethod
    def from_json_value(cls, value):
        return cls.from_payload_fields(cls.payload_fields(value))

@dataclass(frozen=True)
class _SynthesizedClassPlanEnvelope(CodemodPayloadRecord):
    finding_recipe_plan: _SynthesizedPlanDocumentWrapper | None = codemod_payload_field(SinglePayloadRecordValueCodecABC(kind=SinglePayloadRecordValueCodecABCKind.PAYLOAD_RECORD_VALUE_CODEC, record_type=_SynthesizedPlanDocumentWrapper), default=None)
    document: CodemodPlanDocument | None = codemod_payload_field(SinglePayloadRecordValueCodecABC(kind=SinglePayloadRecordValueCodecABCKind.PAYLOAD_RECORD_VALUE_CODEC, record_type=CodemodPlanDocument), default=None)
    classes: tuple[_SynthesizedPlanDocumentWrapper, ...] = ()

    def resolved_document(self):
        return self.finding_recipe_plan.document if self.finding_recipe_plan is not None else self.document if self.document is not None else CodemodPlanDocument.compose((entry.document for entry in self.classes)) if self.classes else None

    @classmethod
    def from_json_value(cls, value):
        return cls.from_payload_fields(cls.payload_fields(value))

@dataclass(frozen=True)
class CodemodPlanSequence(CodemodPayloadRecord, CodemodPlanRoot):
    documents: tuple[CodemodPlanDocument, ...] = codemod_payload_field(PayloadRecordArrayValueCodec(CodemodPlanDocument), field_name='stages', default=())

    @classmethod
    def from_operations(cls, operations: Iterable[RefactorRecipeOperation]) -> CodemodPlanSequence:
        return cls(documents=tuple((CodemodPlanDocument(recipes=(RefactorRecipe(recipe_id=f'stage-{index}-{operation.operation_key()}', operations=(operation,)),)) for index, operation in enumerate(operations, start=1))))

    @classmethod
    def compose(cls, sequences: Iterable[CodemodPlanRoot]) -> CodemodPlanSequence:
        return cls(documents=tuple((document for sequence in tuple(sequences) for document in sequence.as_sequence().documents)))

    @classmethod
    def from_document(cls, document: CodemodPlanDocument) -> CodemodPlanSequence:
        return cls(documents=(document,))

    def as_sequence(self) -> CodemodPlanSequence:
        return self

    @property
    def guard_suite(self) -> ArchitectureGuardSuite:
        return ArchitectureGuardSuite().merge(*(document.combined_guard_suite for document in self.documents))

    @property
    def has_recipes(self) -> bool:
        return any((document.has_recipes for document in self.documents))

    @property
    def has_architecture_guards(self) -> bool:
        return not self.guard_suite.is_empty

    @property
    def requires_source_snapshot(self) -> bool:
        return self.has_recipes or self.has_architecture_guards

    @property
    def has_multiple_stages(self) -> bool:
        return len(self.documents) > 1

    def referenced_authority_claims(self) -> tuple[AuthorityClaim, ...]:
        return tuple(dict.fromkeys((claim for document in self.documents for recipe in document.recipes for claim in recipe.authority_claims)))

    def explicit_source_paths(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys((*(target.file_path for target in self.referenced_source_targets() if target.file_path is not None), *(claim.file_path for claim in self.referenced_authority_claims() if claim.file_path))))

    @property
    def source_dependency_scope(self) -> CodemodSourceDependencyScope:
        return CodemodSourceDependencyScope.compose((operation.source_dependency_scope for document in self.documents for recipe in document.recipes for operation in recipe.operations))

    @property
    def requires_complete_source_snapshot(self) -> bool:
        return self.has_architecture_guards or not self.source_dependency_scope.permits_fast_snapshot or any((target.file_path is None for target in self.referenced_source_targets())) or any((not claim.file_path for claim in self.referenced_authority_claims()))

    def source_rewrite_batch(self, snapshot: CodemodSourceSnapshot) -> tuple[PlannedSourceRewrite, ...]:
        if self.has_multiple_stages:
            raise ValueError('multi-stage codemod plans must be simulated as a sequence')
        return () if not self.documents else self.documents[0].source_rewrite_batch(snapshot)

    def preflight_snapshot(self, snapshot: CodemodSourceSnapshot) -> CodemodPlanPreflightReport:
        active_snapshot = snapshot
        reports: list[CodemodOperationPreflightReport] = []
        for document in self.documents:
            if (preflight := document.preflight(active_snapshot)).report.preflight_failed:
                reports.extend(preflight.report.reports)
                break
            stage = preflight.simulate()
            reports.extend(stage.preflight_report.reports)
            if stage.preflight_report.preflight_failed:
                break
            active_snapshot = stage.required_after_snapshot
        return CodemodPlanPreflightReport(tuple(reports))

    @ScanCache.scope()
    def simulate(self, snapshot: CodemodSourceSnapshot, *, backend: CodemodBackend | None=None) -> CodemodPlanSequenceSimulation:
        active_snapshot = snapshot
        stage_reports: list[CodemodPlanSequenceStageReport] = []
        total_stages = len(self.documents)
        for stage_index, document in enumerate(self.documents, start=1):
            if total_stages > 1:
                CodemodProgress.phase(f"stage {stage_index}/{total_stages}: {(document.recipes[0].recipe_id if document.recipes else f'stage-{stage_index}')}")
            before_snapshot = active_snapshot
            stage = document.simulate(before_snapshot, backend=backend)
            stage.preflight_report.require_clean()
            active_snapshot = stage.required_after_snapshot
            stage_reports.append(self._stage_report(stage, before_snapshot, active_snapshot))
        return self._materialize_sequence_simulation(stage_reports=tuple(stage_reports), base_snapshot=snapshot, final_snapshot=active_snapshot, check_cycles=True, transactional_summary=None)

    @staticmethod
    def _stage_report(stage: CodemodPlanDocumentSimulation, before_snapshot: CodemodSourceSnapshot, after_snapshot: CodemodSourceSnapshot) -> CodemodPlanSequenceStageReport:
        return CodemodPlanSequenceStageReport(document_simulation=stage, before_source_index=before_snapshot.source_index, after_source_index=after_snapshot.source_index)

    def _materialize_sequence_simulation(self, *, stage_reports: tuple[CodemodPlanSequenceStageReport, ...], base_snapshot: CodemodSourceSnapshot, final_snapshot: CodemodSourceSnapshot, check_cycles: bool, transactional_summary: TransactionalApplySummary | None) -> CodemodPlanSequenceSimulation:
        materialized_sequence = replace(self, documents=tuple((stage.document_simulation.document for stage in stage_reports)))
        simulation = CodemodSimulationReport.from_sequential_reports(tuple((stage.document_simulation.simulation for stage in stage_reports)))
        if check_cycles:
            final_snapshot.module_import_graph.require_no_newly_introduced_cycles(base_snapshot.module_import_graph, changed_file_paths=simulation.rewritten_sources)
            if len(stage_reports) > 1 and (composed := composed_import_report(tuple(base_snapshot.parsed_modules), tuple(final_snapshot.parsed_modules), frozenset((*simulation.rewritten_sources, *simulation.deleted_file_paths)), tuple((recipe.recipe_id for document in materialized_sequence.documents for recipe in document.recipes)))) is not None:
                CodemodPlanPreflightReport((composed,)).require_clean()
        return CodemodPlanSequenceSimulation(sequence=materialized_sequence, preflight_report=CodemodPlanPreflightReport(tuple((report for stage in stage_reports for report in stage.document_simulation.preflight_report.reports))), stage_reports=stage_reports, final_snapshot=final_snapshot, simulation=simulation, architecture_guard_report=materialized_sequence.guard_suite.evaluate(final_snapshot.source_index, final_snapshot.sources_by_file_path), transactional_summary=transactional_summary)

    @ScanCache.scope()
    def simulate_transactional(self, snapshot: CodemodSourceSnapshot, *, backend: CodemodBackend | None=None) -> CodemodPlanSequenceSimulation:
        all_recipes = tuple(((document, recipe) for document in self.documents for recipe in document.recipes))
        total_recipes = len(all_recipes)
        total_ops = sum((len(recipe.operations) for _, recipe in all_recipes))
        try:
            if (full := self.simulate(snapshot, backend=backend)).is_clean:
                return replace(full, transactional_summary=TransactionalApplySummary.from_outcome(kept_ops=total_ops, total_ops=total_ops, kept_recipes=total_recipes, total_recipes=total_recipes, dropped=()))
        except (CodemodOperationPreflightError, ValueError, SyntaxError) as error:
            CodemodProgress.phase(f'transactional full-plan rejected ({type(error).__name__}); isolating recipes')
        active_snapshot = snapshot
        kept_stages: list[CodemodPlanSequenceStageReport] = []
        dropped: list[DroppedCodemodRecipe] = []
        kept_ops = 0
        kept_recipes = 0

        def _isolate_doc_slice(document: CodemodPlanDocument, chunk: tuple[RefactorRecipe, ...], offset: int) -> None:
            nonlocal active_snapshot, kept_ops, kept_recipes
            if not chunk:
                return
            if total_recipes > 1:
                label = chunk[0].recipe_id if len(chunk) == 1 else f'{chunk[0].recipe_id}..{chunk[-1].recipe_id} ({len(chunk)})'
                CodemodProgress.phase(f'transactional {offset + 1}..{offset + len(chunk)}/{total_recipes}: {label}')
            before_snapshot = active_snapshot
            try:
                stage = replace(document, recipes=chunk).simulate(before_snapshot, backend=backend)
                stage.preflight_report.require_clean()
                if not stage.is_clean:
                    violations = stage.architecture_guard_report.violations
                    raise ValueError(str(violations[0]) if violations else 'architecture guard failed')
                candidate_snapshot = stage.required_after_snapshot
                candidate_snapshot.module_import_graph.require_no_newly_introduced_cycles(before_snapshot.module_import_graph, changed_file_paths=stage.simulation.rewritten_sources)
                active_snapshot = candidate_snapshot
                kept_stages.append(self._stage_report(stage, before_snapshot, active_snapshot))
                kept_ops += sum((len(r.operations) for r in chunk))
                kept_recipes += len(chunk)
            except (CodemodOperationPreflightError, ValueError, SyntaxError) as error:
                if len(chunk) == 1:
                    recipe = chunk[0]
                    if len((reason := ' '.join(str(error).split()))) > 220:
                        reason = reason[:217] + '...'
                    dropped.append(DroppedCodemodRecipe(recipe_id=recipe.recipe_id, operation_count=len(recipe.operations), reason=reason or 'failed verification'))
                    return
                mid = len(chunk) // 2
                _isolate_doc_slice(document, chunk[:mid], offset)
                _isolate_doc_slice(document, chunk[mid:], offset + mid)
        doc_offset = 0
        for document in self.documents:
            if document.recipes:
                _isolate_doc_slice(document, tuple(document.recipes), doc_offset)
                doc_offset += len(document.recipes)
        return self._materialize_sequence_simulation(stage_reports=tuple(kept_stages), base_snapshot=snapshot, final_snapshot=active_snapshot, check_cycles=False, transactional_summary=TransactionalApplySummary.from_outcome(kept_ops=kept_ops, total_ops=total_ops, kept_recipes=kept_recipes, total_recipes=total_recipes, dropped=tuple(dropped)))

    def referenced_source_targets(self):
        return self.records_of_type(SourceRewriteTarget)

@dataclass(frozen=True)
class CodemodParseValidationReport:
    backend: CodemodBackend
    validated_file_paths: tuple[str, ...]
    parse_valid: bool

@dataclass(frozen=True)
class CodemodSimulationReport:
    rewrites: tuple[SimulatedSourceRewrite, ...]
    rewritten_sources: dict[str, str] = field(metadata={})
    parse_validation: CodemodParseValidationReport
    base_revisions: tuple[CodemodSourceRevision, ...]
    deleted_file_paths: tuple[str, ...] = ()
    text_file_rewrites: tuple[TextFileRewrite, ...] = field(default=())

    def __post_init__(self) -> None:
        if (rewritten_deletions := frozenset(self.deleted_file_paths).intersection(self.rewritten_sources)):
            raise PhysicalSourceEditConflictError(f'A deleted source cannot also be rewritten: {tuple(sorted(rewritten_deletions))!r}')
        if (indexed_text_paths := frozenset(self.text_file_rewrite_by_path).intersection({*self.rewritten_sources, *self.deleted_file_paths})):
            raise ValueError(f'A Python source cannot also be a text file edit: {tuple(sorted(indexed_text_paths))!r}')
        if len((revision_paths := tuple((revision.file_path for revision in self.base_revisions)))) != len(frozenset(revision_paths)):
            raise ValueError('Codemod source revisions require unique file paths')
        if not frozenset(self.changed_file_paths).issubset(revision_paths):
            raise ValueError('Codemod source revisions must cover every changed file')

    @classmethod
    def from_sequential_reports(cls, reports: Iterable[CodemodSimulationReport]) -> CodemodSimulationReport:
        if not (report_tuple := tuple(reports)):
            return cls(rewrites=(), rewritten_sources={}, parse_validation=CodemodParseValidationReport(backend=CodemodBackend.AST_SPAN, validated_file_paths=(), parse_valid=True), base_revisions=())
        if len(frozenset((report.parse_validation.backend for report in report_tuple))) != 1:
            raise ValueError('Sequential codemod reports require one backend')
        initial_revisions: dict[str, CodemodSourceRevision] = {}
        active_source_hashes: dict[str, str | None] = {}
        rewritten_sources: dict[str, str] = {}
        deleted_file_paths: set[str] = set()
        text_file_rewrites: dict[str, TextFileRewrite] = {}
        validated_file_paths: set[str] = set()
        for report in report_tuple:
            for revision in report.base_revisions:
                if active_source_hashes.setdefault(revision.file_path, revision.source_hash) != revision.source_hash:
                    raise ValueError(f'Codemod report sequence has a stale source transition for {revision.file_path!r}')
                initial_revisions.setdefault(revision.file_path, revision)
            for file_path, source in report.rewritten_sources.items():
                active_source_hashes[file_path] = CodemodSourceRevision.hash_source(source)
                rewritten_sources[file_path] = source
                deleted_file_paths.discard(file_path)
            for file_path in report.deleted_file_paths:
                active_source_hashes[file_path] = None
                rewritten_sources.pop(file_path, None)
                deleted_file_paths.add(file_path)
            for rewrite in report.text_file_rewrites:
                active_source_hashes[rewrite.file_path] = CodemodSourceRevision.from_sources(rewrite.file_path, rewrite.after.sources(rewrite.file_path)).source_hash
                text_file_rewrites[rewrite.file_path] = replace(text_file_rewrites.get(rewrite.file_path, rewrite), after=rewrite.after)
            validated_file_paths.update(report.parse_validation.validated_file_paths)
        deleted_file_paths.difference_update((file_path for file_path, revision in initial_revisions.items() if revision.source_hash is None))
        return cls(rewrites=tuple((rewrite for report in report_tuple for rewrite in report.rewrites)), rewritten_sources=rewritten_sources, parse_validation=CodemodParseValidationReport(backend=report_tuple[0].parse_validation.backend, validated_file_paths=tuple(sorted(validated_file_paths)), parse_valid=all((report.parse_validation.parse_valid for report in report_tuple))), base_revisions=tuple((initial_revisions[file_path] for file_path in sorted(initial_revisions))), deleted_file_paths=tuple(sorted(deleted_file_paths)), text_file_rewrites=tuple((text_file_rewrites[file_path] for file_path in sorted(text_file_rewrites))))

    def with_creations(self, creations: Iterable[SourceFileCreation]) -> CodemodSimulationReport:
        return self if not (unfilled := {creation.file_path: creation.source for creation in creations if creation.file_path not in self.rewritten_sources}) else replace(self, rewritten_sources={**self.rewritten_sources, **unfilled})

    def with_deletions(self, deletions: Iterable[SourceFileDeletion]) -> CodemodSimulationReport:
        return self if not (deleted := tuple(sorted({deletion.file_path for deletion in deletions}))) else replace(self, deleted_file_paths=tuple(sorted({*self.deleted_file_paths, *deleted})))

    def with_text_file_rewrites(self, rewrites: Iterable[TextFileRewrite]) -> CodemodSimulationReport:
        rewrite_tuple = tuple(rewrites)
        return self if not rewrite_tuple else replace(self, text_file_rewrites=(*self.text_file_rewrites, *rewrite_tuple), base_revisions=(*self.base_revisions, *CodemodSourceRevision.capture({file_path: text for rewrite in rewrite_tuple for file_path, text in rewrite.before.sources(rewrite.file_path).items()}, required_paths=(rewrite.file_path for rewrite in rewrite_tuple))))

    def with_base_snapshot(self, snapshot: CodemodSourceSnapshot) -> CodemodSimulationReport:
        return replace(self, base_revisions=CodemodSourceRevision.capture({**snapshot.sources_by_file_path, **self.text_file_sources_before}, required_paths=self.changed_file_paths, known_hashes=snapshot.source_signatures_by_file_path if not self.text_file_sources_before else {path: sig for path, sig in snapshot.source_signatures_by_file_path.items() if path not in self.text_file_sources_before}))

    @cached_property
    def text_file_rewrite_by_path(self) -> Mapping[str, TextFileRewrite]:
        return {rewrite.file_path: rewrite for rewrite in self.text_file_rewrites}

    @property
    def text_file_sources_before(self) -> Mapping[str, str]:
        return {file_path: text for rewrite in self.text_file_rewrites for file_path, text in rewrite.before.sources(rewrite.file_path).items()}

    @property
    def removed_file_paths(self) -> frozenset[str]:
        return frozenset(self.deleted_file_paths).union((rewrite.file_path for rewrite in self.text_file_rewrites if not rewrite.after.sources(rewrite.file_path)))

    @property
    def written_sources(self) -> Mapping[str, str]:
        return {**self.rewritten_sources, **{file_path: text for rewrite in self.text_file_rewrites for file_path, text in rewrite.after.sources(rewrite.file_path).items()}}

    @cached_property
    def base_revision_by_file_path(self) -> Mapping[str, CodemodSourceRevision]:
        return {revision.file_path: revision for revision in self.base_revisions}

    def require_current_sources(self, *, encoding: str='utf-8') -> None:
        for revision in self.base_revisions:
            revision.require_path_state(encoding=encoding)

    @property
    def applied_rewrite_count(self) -> int:
        return len(self.rewrites)

    @property
    def changed_file_paths(self) -> tuple[str, ...]:
        return tuple(sorted({*self.rewritten_sources, *self.deleted_file_paths, *self.text_file_rewrite_by_path}))

    def rewritten_source(self, file_path: str) -> str | None:
        return None if file_path in self.removed_file_paths else self.written_sources[file_path]

    @cached_property
    def rewritten_source_digest(self) -> str:
        return hashlib.blake2s('\x00'.join((f'{file_path}\x00{self.rewritten_source(file_path)}' for file_path in self.changed_file_paths)).encode('utf-8'), digest_size=16).hexdigest()

@dataclass(frozen=True)
class CodemodAfterSnapshotProjection:
    base_snapshot: CodemodSourceSnapshot
    source_overlay_by_file_path: Mapping[str, str]
    deleted_file_paths: tuple[str, ...] = ()
    text_file_rewrites: tuple[TextFileRewrite, ...] = ()

    def released(self, *, anchor_snapshot: CodemodSourceSnapshot) -> CodemodAfterSnapshotProjection:
        detached = CodemodAfterSnapshotProjection(base_snapshot=anchor_snapshot, source_overlay_by_file_path={}, deleted_file_paths=self.deleted_file_paths, text_file_rewrites=self.text_file_rewrites)
        if 'source_state_id' in self.__dict__:
            detached.__dict__['source_state_id'] = self.__dict__['source_state_id']
        return detached

    @cached_property
    def source_state_id(self) -> str:
        if not self.deleted_file_paths and (not self.text_file_rewrites) and all((path in self.base_snapshot.sources_by_file_path for path in self.source_overlay_by_file_path)):
            source_files_by_path = {source_file.file_path: source_file for source_file in self.base_snapshot.source_index.files}
            sources = self.base_snapshot.sources_by_file_path
            overlay = self.source_overlay_by_file_path
            text_files = self.base_snapshot.text_files
            return hashlib.blake2s('\x00'.join((*(f'{file_path}\x00{source_files_by_path[file_path].module_name}\x00{int(source_files_by_path[file_path].is_package_init)}\x00{overlay.get(file_path, sources[file_path])}' for file_path in sorted(sources)), *(f'text\x00{file_path}\x00{text_files[file_path].identity}' for file_path in sorted(text_files)))).encode('utf-8'), digest_size=16).hexdigest()
        return self.snapshot.source_state_id

    @cached_property
    def snapshot(self) -> CodemodSourceSnapshot:
        result = self.base_snapshot.with_virtual_sources(self.source_overlay_by_file_path).without_source_paths(self.deleted_file_paths).with_text_file_rewrites(self.text_file_rewrites)
        if 'source_state_id' in self.__dict__:
            result.__dict__['source_state_id'] = self.__dict__['source_state_id']
        return result

@dataclass(frozen=True)
class SourceRewriteSimulationResult:
    simulation: CodemodSimulationReport
    architecture_guard_report: ArchitectureGuardReport
    preflight_report: CodemodPlanPreflightReport
    guard_subject = ConstantProperty[str]('Codemod simulation')

    @property
    def is_clean(self) -> bool:
        return self.preflight_report.is_clean and self.architecture_guard_report.is_clean

    def unified_diff(self, source_by_path: Mapping[str, str], *, fromfile_prefix: str='a/', tofile_prefix: str='b/') -> str:
        return format_codemod_unified_diff(self.simulation, source_by_path, fromfile_prefix=fromfile_prefix, tofile_prefix=tofile_prefix)

    def apply(self, *, require_clean: bool=True) -> tuple[str, ...]:
        self.preflight_report.require_clean()
        if require_clean and (not self.is_clean):
            raise ValueError(f'{self.guard_subject} still violates {self.architecture_guard_report.violation_count} architecture guard(s)')
        return apply_codemod_simulation(self.simulation)

    def simulation_payload(self) -> PayloadObject:
        return asdict(self)

@dataclass(frozen=True)
class RefactorRecipeSimulation(SourceRewriteSimulationResult):
    recipe: RefactorRecipe

    @property
    def guard_subject(self):
        return f'Recipe {self.recipe.recipe_id!r}'

@dataclass(frozen=True)
class CodemodPlanDocumentSimulation(SourceRewriteSimulationResult):
    document: CodemodPlanDocument
    after_snapshot_projection: CodemodAfterSnapshotProjection = field()
    edit_batch: NominalEditBatch = field()

    def __post_init__(self) -> None:
        if self.architecture_guard_report.rules != self.document.combined_guard_suite.rules:
            raise ValueError('document simulation guard evidence has different rules')
    required_after_snapshot = AliasProperty[CodemodSourceSnapshot]('after_snapshot_projection.snapshot')

    def without_retained_snapshot(self, *, anchor_snapshot: CodemodSourceSnapshot) -> CodemodPlanDocumentSimulation:
        return replace(self, edit_batch=self.edit_batch.released(anchor_snapshot=anchor_snapshot), after_snapshot_projection=self.after_snapshot_projection.released(anchor_snapshot=anchor_snapshot))

    def with_additional_clean_guard_report(self, additional_report: ArchitectureGuardReport) -> CodemodPlanDocumentSimulation:
        if not self.is_clean or not additional_report.is_clean:
            raise ValueError('guard report composition requires clean evidence')
        return replace(self, document=(guarded_document := replace(self.document, guard_suite=self.document.guard_suite.merge(ArchitectureGuardSuite(additional_report.rules)))), architecture_guard_report=guarded_document.combined_guard_suite.clean_report())


@dataclass(frozen=True)
class CodemodPlanSequenceStageReport:
    document_simulation: CodemodPlanDocumentSimulation = field(metadata={})
    before_source_index: SourceIndex
    after_source_index: SourceIndex

    def without_retained_snapshot(self, *, anchor_snapshot):
        return replace(self, document_simulation=self.document_simulation.without_retained_snapshot(anchor_snapshot=anchor_snapshot))

@dataclass(frozen=True)
class DroppedCodemodRecipe:
    recipe_id: str
    operation_count: int
    reason: str

@dataclass(frozen=True)
class TransactionalApplySummary:
    kept_ops: int
    total_ops: int
    kept_recipes: int
    total_recipes: int
    dropped: tuple[DroppedCodemodRecipe, ...] = ()

    @classmethod
    def from_outcome(cls, *, kept_ops: int, total_ops: int, kept_recipes: int, total_recipes: int, dropped: tuple[DroppedCodemodRecipe, ...]) -> TransactionalApplySummary:
        return cls(kept_ops=kept_ops, total_ops=total_ops, kept_recipes=kept_recipes, total_recipes=total_recipes, dropped=dropped)

    def summary_line(self) -> str:
        return f'Transactional apply: Kept {self.kept_ops}/{self.total_ops} ops ({self.kept_recipes}/{self.total_recipes} recipes), dropped {self.total_ops - self.kept_ops}'

    def format_detail_lines(self, *, max_items: int=10) -> list[str]:
        lines = [self.summary_line()]
        lines.extend((f'  - dropped `{item.recipe_id}` ({item.operation_count} op(s)): {item.reason}' for item in self.dropped[:max_items]))
        if len(self.dropped) > max_items:
            lines.append(f'  - ... and {len(self.dropped) - max_items} more dropped recipe(s)')
        return lines

@dataclass(frozen=True)
class CodemodPlanSequenceSimulation(SourceRewriteSimulationResult):
    sequence: CodemodPlanSequence
    final_snapshot: CodemodSourceSnapshot = field()
    stage_reports: tuple[CodemodPlanSequenceStageReport, ...] = field(default=())
    transactional_summary: TransactionalApplySummary | None = None

    def __post_init__(self) -> None:
        if self.architecture_guard_report.rules != self.sequence.guard_suite.rules:
            raise ValueError('sequence simulation guard evidence has different rules')
    stages = CollectionAttributeProjection('stage_reports', 'document_simulation')

    @property
    def stage_count(self) -> int:
        return len(self.stage_reports)

    def execution_payload(self) -> PayloadObject:
        return {'sequence': native_payload_object(self.sequence), 'stage_count': len(self.stage_reports), 'stages': tuple((native_payload_object(stage.document_simulation) for stage in self.stage_reports)), **self.simulation_payload()}

    def transactional_detail_lines(self) -> tuple[str, ...]:
        return () if self.transactional_summary is None else tuple(self.transactional_summary.format_detail_lines())

    def is_empty_transactional_drop(self) -> bool:
        return self.transactional_summary is not None and self.transactional_summary.total_ops > 0 and (self.transactional_summary.kept_ops == 0)

    def project_finding_plan_document(self, plan: FindingRecipePlan) -> tuple[FindingRecipePlan, CodemodPlanDocumentSimulation]:
        planned_specs = tuple(((recipe.recipe_id, recipe.operations) for recipe in plan.document.recipes))
        if self.transactional_summary is None:
            if len(self.stage_reports) != 1:
                raise ValueError('finding plan execution requires exactly one sequence stage')
            if tuple(((recipe.recipe_id, recipe.operations) for recipe in self.stage_reports[0].document_simulation.document.recipes)) != planned_specs:
                raise ValueError('sequence simulation does not execute the finding plan')
            return (plan, self.stage_reports[0].document_simulation)
        planned_set = frozenset(planned_specs)
        simulated_docs = tuple((stage.document_simulation.document for stage in self.stage_reports))
        for doc in simulated_docs:
            for recipe in doc.recipes:
                if (recipe.recipe_id, recipe.operations) not in planned_set:
                    raise ValueError('sequence simulation does not execute the finding plan')
        kept_document = CodemodPlanDocument.compose(simulated_docs) if simulated_docs else CodemodPlanDocument()
        kept_plan = replace(plan, document=kept_document)
        return (kept_plan, self.stage_reports[0].document_simulation) if len(self.stage_reports) == 1 else (kept_plan, CodemodPlanDocumentSimulation(document=kept_document, edit_batch=NominalEditBatch(self.final_snapshot, ()), preflight_report=self.preflight_report, simulation=self.simulation, architecture_guard_report=self.architecture_guard_report, after_snapshot_projection=CodemodAfterSnapshotProjection(base_snapshot=self.final_snapshot, source_overlay_by_file_path={})))

@dataclass(frozen=True)
class CodemodPlanSequenceContinuationReport:
    sequence: CodemodPlanSequence
    source_index: SourceIndex = field(metadata={})
    findings: tuple[RefactorFinding, ...]
    plan: FindingRecipePlan = field()
    finding_count = property(lambda self: len(self.findings))
    continuation_stage_count = property(lambda self: 1 if self.plan.document.has_recipes else 0)
    has_continuation_stage = property(lambda self: bool(self.continuation_stage_count))
    continuation_sequence = property(lambda self: CodemodPlanSequence() if not self.has_continuation_stage else CodemodPlanSequence.from_document(self.plan.document))
    extended_sequence = property(lambda self: self.sequence if not self.has_continuation_stage else replace(self.sequence, documents=(*self.sequence.documents, self.plan.document)))

class FindingRecipeCandidatePairDisposition(StrEnum):
    COMPATIBLE = 'compatible'
    CONFLICTING = 'conflicting'
    UNPROVED = 'unproved'

    @property
    def compatible(self) -> bool:
        return self is type(self).COMPATIBLE

    @property
    def unproved(self) -> bool:
        return self is type(self).UNPROVED

@dataclass(frozen=True)
class FindingRecipeCandidatePairAssessment:
    left_index: int = field(metadata={})
    right_index: int = field(metadata={})
    disposition: FindingRecipeCandidatePairDisposition
    reason: str

    @property
    def edge(self):
        return (self.left_index, self.right_index)

class FindingRecipeSetDisposition(StrEnum):
    EMPTY_BATCH = 'empty_batch'
    CLEAN = 'clean'
    CONFLICTING = 'conflicting'
    UNPROVED = 'unproved'

    @property
    def proved(self) -> bool:
        return self in {type(self).EMPTY_BATCH, type(self).CLEAN}

    @property
    def conflicting(self) -> bool:
        return self is type(self).CONFLICTING

    @property
    def clean(self) -> bool:
        return self is type(self).CLEAN

    @property
    def unproved(self) -> bool:
        return self is type(self).UNPROVED

@dataclass(frozen=True)
class FindingRecipeSetAssessment:
    candidate_indices: tuple[int, ...]
    disposition: FindingRecipeSetDisposition
    reason: str
    rewritten_file_paths: tuple[str, ...] = ()
    rewritten_source_digest: str = ''

    @classmethod
    def from_clean_document_simulation(cls, candidate_indices: tuple[int, ...], document_simulation: CodemodPlanDocumentSimulation) -> FindingRecipeSetAssessment:
        if not document_simulation.is_clean:
            raise ValueError('clean recipe-set evidence requires a clean simulation')
        simulation = document_simulation.simulation
        return cls(candidate_indices=candidate_indices, disposition=FindingRecipeSetDisposition.CLEAN, reason='the recipe set simulates with clean architecture guards', rewritten_file_paths=simulation.changed_file_paths, rewritten_source_digest=simulation.rewritten_source_digest)

    def require_matches_document_simulation(self, document_simulation: CodemodPlanDocumentSimulation) -> None:
        if self != type(self).from_clean_document_simulation(self.candidate_indices, document_simulation):
            raise ValueError('recipe-set assessment does not describe its simulation')
    proved = AliasProperty[bool]('disposition.proved')

@dataclass(frozen=True)
class FindingRecipeSetSimulation:
    assessment: FindingRecipeSetAssessment
    document_simulation: CodemodPlanDocumentSimulation | None = field(default=None, compare=False, repr=False)

    def __post_init__(self) -> None:
        if self.document_simulation is None:
            if self.assessment.disposition.clean:
                raise ValueError('clean recipe-set evidence lost its simulation')
            return
        self.assessment.require_matches_document_simulation(self.document_simulation)

    @property
    def required_document_simulation(self) -> CodemodPlanDocumentSimulation:
        if self.document_simulation is None:
            raise RuntimeError('recipe-set result has no proved document simulation')
        return self.document_simulation

def _finding_estimated_loc(finding: RefactorFinding) -> int:
    return 0 if (delta := finding.metrics.impact_delta) is None else max(0, int(delta.upper_bound_removable_loc or delta.lower_bound_removable_loc or 0))
_REFUSAL_BACKTICK_RE = re.compile('`[^`]+`')
_REFUSAL_SINGLE_QUOTE_RE = re.compile("'[^']+'")
_REFUSAL_PATH_LINE_RE = re.compile('\\b[\\w./-]+\\.py:\\d+\\b')
_REFUSAL_LINE_REF_RE = re.compile(':\\d+\\b')

@dataclass(frozen=True)
class RefusalReasonBucket:
    reason_pattern: str
    count: int
    lost_loc: int
    detectors: tuple[str, ...]
    sample_reason: str

@dataclass(frozen=True)
class FindingRecipeFrontierBudget:
    max_candidate_batches: int = 256
    max_synthesis_seconds: float | None = 45.0
    max_simulation_seconds: float | None = 45.0

    def __post_init__(self) -> None:
        if self.max_candidate_batches < 1:
            raise ValueError('trajectory branch budget must be at least 1')
        if self.max_synthesis_seconds is not None and self.max_synthesis_seconds <= 0:
            raise ValueError('synthesis wall-clock budget must be positive')
        if self.max_simulation_seconds is not None and self.max_simulation_seconds <= 0:
            raise ValueError('simulation wall-clock budget must be positive')
FindingRecipeTrajectoryObstacleKind = StrEnum('FindingRecipeTrajectoryObstacleKind', {'CANDIDATE_SIMULATION': 'candidate_simulation', 'PAIR_COMPOSITION': 'pair_composition', 'BATCH_SIMULATION': 'batch_simulation', 'ENUMERATION_BUDGET': 'enumeration_budget'}, module=__name__)

@dataclass(frozen=True)
class FindingRecipeTrajectoryObstacle:
    kind: FindingRecipeTrajectoryObstacleKind
    finding_ids: tuple[str, ...]
    reason: str

@dataclass(frozen=True)
class FindingRecipeProofObstacle:
    executable_declaration_type: type[object] = field(metadata={})
    reason: str
    needs: tuple[NeededInput, ...] = field(default=())
    executable_declaration_name = property(lambda self: self.executable_declaration_type.__name__)

@dataclass(frozen=True)
class FindingRecipeSynthesisRecord:
    finding: RefactorFinding = field()
    evaluation: FindingRecipeEvaluation = field()
    action_keys: tuple[FindingRecipeActionKey, ...] = ()
    proposal_preflight = property(lambda self: self.evaluation.proposal_preflight)
    proposal = property(lambda self: self.evaluation.proposal)
    status = property(lambda self: self.evaluation.status)
    needs = property(lambda self: self.evaluation.needs)
    finding_id = property(lambda self: self.finding.stable_id)
    detector_id = property(lambda self: self.finding.detector_id)
    title = property(lambda self: self.finding.title)
    summary = property(lambda self: self.finding.summary)
    capability_gap = property(lambda self: self.finding.capability_gap)
    reason = property(lambda self: self.evaluation.rejection_reason or self.status.default_reason)

    @property
    def need_prompt(self):
        return None if self.status.candidate or self.status.covered else OwnerPickNeedPrompt.of(self.finding, self.needs, self.reason)
    next_step = property(lambda self: '' if (prompt := self.need_prompt) is None else prompt.next_step)
    recipe_id = property(lambda self: self.evaluation.recipe_id)
    recipe = property(lambda self: self.evaluation.recipe)
    candidate_recipes = AliasProperty[tuple[RefactorRecipe, ...]]('evaluation.candidate_recipes')
    proof_obstacles = property(lambda self: self.evaluation.proof_obstacles)
    evaluation_declaration_name = property(lambda self: self.evaluation.evaluation_declaration_name)
    conflict_evidence = property(lambda self: self.evaluation.conflict_evidence)
    planning_horizon = property(lambda self: self.evaluation.planning_horizon)
    refactor_concept = property(lambda self: '' if (concept_type := self.evaluation.refactor_concept_type) is None else concept_type.concept_key())

@dataclass(frozen=True)
class FindingRecipePlanCandidate:
    record: FindingRecipeSynthesisRecord
    finding_id = AliasProperty[str]('record.finding_id')

    @property
    def stable_identity_key(self):
        return (tuple(sorted(((action_key.file_path, action_key.subject_name) for action_key in self.record.action_keys))), self.finding_id, self.record.recipe_id)

@dataclass(frozen=True)
class FindingRecipeTrajectoryBranch:
    document_simulation: CodemodPlanDocumentSimulation = field(metadata={})
    finding_ids: tuple[str, ...]
    assessment: FindingRecipeSetAssessment

    def __post_init__(self) -> None:
        self.assessment.require_matches_document_simulation(self.document_simulation)

    @property
    def candidate_indices(self) -> tuple[int, ...]:
        return self.assessment.candidate_indices

    @property
    def document(self) -> CodemodPlanDocument:
        return self.document_simulation.document

@dataclass(frozen=True)
class FindingRecipeTrajectoryFrontier:
    budget: FindingRecipeFrontierBudget
    branches: tuple[FindingRecipeTrajectoryBranch, ...] = ()
    obstacles: tuple[FindingRecipeTrajectoryObstacle, ...] = ()
    complete = property(lambda self: not self.obstacles)
    branch_count = property(lambda self: len(self.branches))

@dataclass(frozen=True)
class FindingRecipeCandidateBatchEnumeration:
    candidate_index_batches: tuple[tuple[int, ...], ...]
    truncated: bool

    @classmethod
    def from_batches(cls, batches, *, truncated):
        return cls(candidate_index_batches=tuple(batches), truncated=truncated)

@dataclass(frozen=True)
class CurrentSnapshotRecipeConflictEvidence:
    component_candidate_indices: tuple[int, ...]
    component_finding_ids: tuple[str, ...]
    candidate_assessments: tuple[FindingRecipeSetAssessment, ...]
    pair_assessments: tuple[FindingRecipeCandidatePairAssessment, ...]

@dataclass(frozen=True)
class FindingRecipeSynthesisReport:
    payload_key: ClassVar[str] = 'synthesis_report'
    records: tuple[FindingRecipeSynthesisRecord, ...] = ()

    @property
    def candidate_count(self) -> int:
        return sum((1 for record in self.records if record.status.candidate))

    @property
    def rejected_count(self) -> int:
        return sum((1 for record in self.records if record.status.rejected))

    @property
    def unsupported_count(self) -> int:
        return sum((1 for record in self.records if record.status.unsupported))

    @property
    def refusal_histogram(self) -> tuple[RefusalReasonBucket, ...]:
        grouped_counts: Counter[str] = Counter()
        grouped_loc: Counter[str] = Counter()
        grouped_detectors: dict[str, set[str]] = {}
        grouped_sample: dict[str, tuple[int, str]] = {}
        for record in self.records:
            if record.status.candidate or record.status.covered:
                continue
            reason = record.reason
            pattern = _REFUSAL_LINE_REF_RE.sub(':<line>', _REFUSAL_PATH_LINE_RE.sub('<file>:<line>', _REFUSAL_SINGLE_QUOTE_RE.sub("'<symbol>'", _REFUSAL_BACKTICK_RE.sub('`<symbol>`', ' '.join(reason.split())))))[:160]
            loc = _finding_estimated_loc(record.finding)
            grouped_counts[pattern] += 1
            grouped_loc[pattern] += loc
            grouped_detectors.setdefault(pattern, set()).add(record.detector_id)
            if (prev := grouped_sample.get(pattern)) is None or loc > prev[0]:
                grouped_sample[pattern] = (loc, reason)
        buckets = [RefusalReasonBucket(reason_pattern=pattern, count=grouped_counts[pattern], lost_loc=grouped_loc[pattern], detectors=tuple(sorted(grouped_detectors[pattern])), sample_reason=grouped_sample[pattern][1]) for pattern in grouped_counts]
        buckets.sort(key=lambda b: (-b.lost_loc, -b.count, b.reason_pattern))
        return tuple(buckets)
    requires_trajectory_proof = AliasProperty[bool]('planning_horizon.requires_trajectory_proof')

    @property
    def application_blocked(self) -> bool:
        return self.requires_trajectory_proof

    @property
    def application_block_reason(self) -> str:
        return self.planning_horizon.application_block_reason

    @property
    def planning_horizon(self) -> FindingRecipePlanningHorizon:
        return FindingRecipePlanningHorizon.join((record.planning_horizon for record in self.records))


@dataclass(frozen=True, kw_only=True)
class FindingRecipeEvaluation(ABC):
    status: ClassVar[FindingRecipeSynthesisStatus] = FindingRecipeSynthesisStatus.NO_EVALUATOR
    rejection_reason = ConstantProperty[str]('')
    recipe_id = ConstantProperty[str]('')
    recipe = ConstantProperty[RefactorRecipe | None](None)
    proposal = ConstantProperty[RefactorRecipe | None](None)
    proposal_preflight = ConstantProperty[CodemodPlanPreflightReport | None](None)
    candidate_recipes = ConstantProperty[tuple[RefactorRecipe, ...]](())
    proof_obstacles = ConstantProperty[tuple[FindingRecipeProofObstacle, ...]](())
    refactor_concept_type = ConstantProperty[type[RefactorConcept] | None](None)
    evaluation_declaration_name = ConstantProperty[str]('')
    conflict_evidence = ConstantProperty[CurrentSnapshotRecipeConflictEvidence | None](None)
    planning_horizon = ConstantProperty[FindingRecipePlanningHorizon](FindingRecipePlanningHorizon.NONE)
    covering_finding_id = ConstantProperty[str]('')

    def reconciled_against_plan(self, records_by_id: Mapping[str, FindingRecipeSynthesisRecord]) -> FindingRecipeEvaluation:
        return self

    @cached_property
    def needs(self) -> tuple[NeededInput, ...]:
        return self.status.default_needs

    @property
    def required_recipe(self) -> RefactorRecipe:
        raise TypeError('Finding recipe evaluation has no executable recipe')

    def gated_by_action_keys(self, action_keys: tuple[FindingRecipeActionKey, ...]) -> FindingRecipeEvaluation:
        return self

    def gated_by_authority_claim(self, context: CodemodSelectorContext | None, finding: RefactorFinding) -> FindingRecipeEvaluation:
        return self

    def gated_by_effective_claims(self, context: CodemodSelectorContext | None) -> FindingRecipeEvaluation:
        return self

    def terminal_evaluation(self, context: CodemodSelectorContext | None) -> FindingRecipeEvaluation:
        return self

    @property
    def required_evaluation_declaration_type(self) -> type[object]:
        raise TypeError('Finding recipe evaluation has no declaration owner')

    @property
    def required_executable_declaration_type(self) -> type[object]:
        raise TypeError('Finding recipe evaluation has no executable declaration')
@dataclass(frozen=True, kw_only=True)
class MissingRecipeEvaluatorEvaluation(FindingRecipeEvaluation):
    rejection_reason: str = FindingRecipeSynthesisStatus.NO_EVALUATOR.default_reason


@dataclass(frozen=True, kw_only=True)
class RejectedRecipeEvaluation(FindingRecipeEvaluation):
    evaluation_declaration_type: type[object]
    evaluation_declaration_name = AliasProperty[str]('evaluation_declaration_type.__name__')
    required_evaluation_declaration_type = AliasProperty[type[object]]('evaluation_declaration_type')
    reason: str
    rejection_reason = AliasProperty[str]('reason')
    needs: tuple[NeededInput, ...] = field()
    obstacles: tuple[FindingRecipeProofObstacle, ...] = ()
    status = FindingRecipeSynthesisStatus.REJECTED_BY_SAFETY_CHECK
    proof_obstacles = AliasProperty[tuple[FindingRecipeProofObstacle, ...]]('obstacles')

    @property
    def refactor_concept_type(self):
        return None if not issubclass(self.evaluation_declaration_type, RefactorConcept) else RefactorConcept.leaf_concept_for_declaration(self.evaluation_declaration_type)

@dataclass(frozen=True, kw_only=True)
class CoveredRecipeEvaluation(FindingRecipeEvaluation):
    evaluation_declaration_type: type[object]
    evaluation_declaration_name = AliasProperty[str]('evaluation_declaration_type.__name__')
    required_evaluation_declaration_type = AliasProperty[type[object]]('evaluation_declaration_type')
    status = FindingRecipeSynthesisStatus.COVERED_BY_CANDIDATE
    rejection_reason: str
    covering_finding_id: str = ''

    def reconciled_against_plan(self, records_by_id: Mapping[str, FindingRecipeSynthesisRecord]) -> FindingRecipeEvaluation:
        if not self.covering_finding_id:
            return self
        return self if (carrier := records_by_id.get(self.covering_finding_id)) is None or carrier.status.candidate or any((need.covers_sibling_pick for need in carrier.needs)) else RejectedRecipeEvaluation(reason=f'blocked with owner pick on {self.covering_finding_id}: {carrier.reason}', evaluation_declaration_type=self.evaluation_declaration_type, needs=carrier.needs)

    @property
    def refactor_concept_type(self):
        return None if not issubclass(self.evaluation_declaration_type, RefactorConcept) else RefactorConcept.leaf_concept_for_declaration(self.evaluation_declaration_type)

@dataclass(frozen=True, kw_only=True)
class RejectedRecipeProposalEvaluation(FindingRecipeEvaluation):
    evaluation_declaration_type: type[object]
    evaluation_declaration_name = AliasProperty[str]('evaluation_declaration_type.__name__')
    required_evaluation_declaration_type = AliasProperty[type[object]]('evaluation_declaration_type')
    status = FindingRecipeSynthesisStatus.REJECTED_BY_SAFETY_CHECK
    proposed_recipe: RefactorRecipe
    preflight: CodemodPlanPreflightReport

    def __post_init__(self) -> None:
        if self.preflight.is_clean:
            raise ValueError('A rejected proposal requires failed preflight evidence')
    proposal = AliasProperty[RefactorRecipe]('proposed_recipe')
    proposal_preflight = AliasProperty[CodemodPlanPreflightReport]('preflight')

    rejection_reason = AliasProperty[str]('preflight.first_failed_message')

    @property
    def needs(self) -> tuple[NeededInput, ...]:
        return NeededInput.distinct((need for report in self.preflight.reports if report.status.is_failed for need in report.needs))

    @property
    def refactor_concept_type(self):
        return None if not issubclass(self.evaluation_declaration_type, RefactorConcept) else RefactorConcept.leaf_concept_for_declaration(self.evaluation_declaration_type)

@dataclass(frozen=True)
class RecipeEditConflictPreflightDetail:
    recipe_id: str
    conflict_reason: str

@dataclass(frozen=True, kw_only=True)
class ExecutableRecipeEvaluation(FindingRecipeEvaluation):
    evaluation_declaration_type: type[object]
    evaluation_declaration_name = AliasProperty[str]('evaluation_declaration_type.__name__')
    required_evaluation_declaration_type = AliasProperty[type[object]]('evaluation_declaration_type')
    status = FindingRecipeSynthesisStatus.EXECUTABLE_CANDIDATE
    executable_recipe: RefactorRecipe

    def rejected_by_preflight(self, preflight: CodemodPlanPreflightReport) -> RejectedRecipeProposalEvaluation:
        return RejectedRecipeProposalEvaluation(evaluation_declaration_type=self.evaluation_declaration_type, proposed_recipe=self.executable_recipe, preflight=preflight)
    required_recipe = AliasProperty[RefactorRecipe]('executable_recipe')
    required_executable_declaration_type = AliasProperty[type[object]]('evaluation_declaration_type')
    recipe_id = AliasProperty[str]('executable_recipe.recipe_id')
    recipe = AliasProperty[RefactorRecipe]('executable_recipe')
    _state: tuple[object, ...] = ()
    planning_horizon: FindingRecipePlanningHorizon = FindingRecipePlanningHorizon.NONE
    _fn_gated_by_authority_claim: object = None
    _fn_gated_by_effective_claims: object = None

    @property
    def candidate_recipes(self) -> tuple[RefactorRecipe, ...]:
        return (self.executable_recipe,)

    def gated_by_action_keys(self, action_keys: tuple[FindingRecipeActionKey, ...]) -> FindingRecipeEvaluation:
        return MissingActionKeysRecipeEvaluation(executable_recipe=self.executable_recipe, evaluation_declaration_type=self.evaluation_declaration_type) if not action_keys else self

    def gated_by_authority_claim(self, context: CodemodSelectorContext | None, finding: RefactorFinding) -> FindingRecipeEvaluation:
        if self._fn_gated_by_authority_claim is not None:
            return self._fn_gated_by_authority_claim(self, context, finding)
        return self.gated_by_recipe_preflight(context)

    def _rejected_by_edit_conflict(self, error: PhysicalSourceEditConflictError | PlannedRewriteConflictError) -> RejectedRecipeProposalEvaluation:
        return self.rejected_by_preflight(CodemodPlanPreflightReport((CodemodOperationPreflightReport(operation=self.executable_recipe.operations[0].operation_key() if self.executable_recipe.operations else self.executable_recipe.recipe_id, status=CodemodPreflightStatus.FAILED, message=f'Recipe emits conflicting source edits: {error}', detail=RecipeEditConflictPreflightDetail(recipe_id=self.executable_recipe.recipe_id, conflict_reason=str(error)), needs=(NeededInput.OPERATION,)),)))

    def gated_by_recipe_preflight(self, context: CodemodSelectorContext | None) -> FindingRecipeEvaluation:
        if context is None:
            authority_report = authority_report_for_recipe(self.executable_recipe, context)
            reports = () if authority_report is None else (authority_report,)
        else:
            try:
                rewrite_context = self.executable_recipe.rewrite_context(context)
            except CodemodOperationPreflightError as error:
                return self.rejected_by_preflight(CodemodPlanPreflightReport((error.report,)))
            except (PhysicalSourceEditConflictError, PlannedRewriteConflictError) as error:
                return self._rejected_by_edit_conflict(error)
            reports = self.executable_recipe.preflight_reports(rewrite_context)
        return self if (preflight := CodemodPlanPreflightReport(reports)).is_clean else self.rejected_by_preflight(preflight)

    def terminal_evaluation(self, context: CodemodSelectorContext | None) -> FindingRecipeEvaluation:
        try:
            if context is None:
                has_effective_rewrites = bool(self.executable_recipe.operations)
            else:
                edit_batch = self.executable_recipe.rewrite_context(context).execution_snapshot().edit_batch_for_recipes((self.executable_recipe,))
                planned_rewrites = edit_batch.planned_rewrites
                has_effective_rewrites = bool(planned_rewrites or self.executable_recipe.created_source_paths(context) or self.executable_recipe.source_file_deletions(context) or self.executable_recipe.text_file_changes(context))
                if planned_rewrites:
                    edit_batch.compiler.validate_rewrites(planned_rewrites)
        except CodemodOperationPreflightError as error:
            return self.rejected_by_preflight(CodemodPlanPreflightReport((error.report,)))
        except (PhysicalSourceEditConflictError, PlannedRewriteConflictError) as error:
            return self._rejected_by_edit_conflict(error)
        except (CodemodLexicalScopeError, SyntaxError) as error:
            return self.rejected_by_preflight(CodemodPlanPreflightReport((CodemodOperationPreflightReport(operation=self.executable_recipe.operations[0].operation_key() if self.executable_recipe.operations else self.executable_recipe.recipe_id, status=CodemodPreflightStatus.FAILED, message=f'Recipe failed post-edit lexical-scope proof: {error}', detail=RecipeEditConflictPreflightDetail(recipe_id=self.executable_recipe.recipe_id, conflict_reason=str(error)), needs=(NeededInput.OPERATION,)),)))
        return self if has_effective_rewrites else IneffectiveRecipeEvaluation(executable_recipe=self.executable_recipe, evaluation_declaration_type=self.evaluation_declaration_type)

    def gated_by_effective_claims(self, context):
        return self._fn_gated_by_effective_claims(self, context) if self._fn_gated_by_effective_claims is not None else super().gated_by_effective_claims(context)

    @property
    def refactor_concept_type(self):
        return None if not issubclass(self.evaluation_declaration_type, RefactorConcept) else RefactorConcept.leaf_concept_for_declaration(self.evaluation_declaration_type)
CurrentSnapshotBatchCandidateEvaluation = partial(ExecutableRecipeEvaluation, planning_horizon=FindingRecipePlanningHorizon.CURRENT_SNAPSHOT)

@dataclass(frozen=True, kw_only=True)
class NonPlanningExecutableRecipeEvaluation(ExecutableRecipeEvaluation):
    candidate_recipes = ConstantProperty(())

    def gated_by_action_keys(self, action_keys: tuple[FindingRecipeActionKey, ...]) -> FindingRecipeEvaluation:
        return self

    def gated_by_authority_claim(self, context: CodemodSelectorContext | None, finding: RefactorFinding) -> FindingRecipeEvaluation:
        return self

    def terminal_evaluation(self, context: CodemodSelectorContext | None) -> FindingRecipeEvaluation:
        return self

@dataclass(frozen=True, kw_only=True)
class MissingActionKeysRecipeEvaluation(NonPlanningExecutableRecipeEvaluation):
    status = FindingRecipeSynthesisStatus.NO_ACTION_KEYS

@dataclass(frozen=True, kw_only=True)
class ConflictingTrajectoryBranchEvaluation(NonPlanningExecutableRecipeEvaluation):
    evidence: CurrentSnapshotRecipeConflictEvidence
    status = FindingRecipeSynthesisStatus.CONFLICTING_TRAJECTORY_BRANCHES
    planning_horizon = ConstantProperty[FindingRecipePlanningHorizon](FindingRecipePlanningHorizon.UNPROVED)
    conflict_evidence = AliasProperty[CurrentSnapshotRecipeConflictEvidence]('evidence')

@dataclass(frozen=True, kw_only=True)
class UnprovedRecipePlanEvaluation(NonPlanningExecutableRecipeEvaluation):
    reason: str
    rejection_reason = AliasProperty[str]('reason')
    status = FindingRecipeSynthesisStatus.UNPROVED_RECIPE_PLAN
    planning_horizon = ConstantProperty[FindingRecipePlanningHorizon](FindingRecipePlanningHorizon.UNPROVED)

@dataclass(frozen=True, kw_only=True)
class IneffectiveRecipeEvaluation(NonPlanningExecutableRecipeEvaluation):
    status = FindingRecipeSynthesisStatus.NO_EFFECTIVE_REWRITES

def authority_report_for_recipe(recipe: RefactorRecipe, context: CodemodSelectorContext | None) -> CodemodOperationPreflightReport | None:
    return recipe.authority_claim_preflight_report(context)

@dataclass(frozen=True)
class FindingRecipeSynthesisAttempt:
    finding: RefactorFinding
    selector_context: CodemodSelectorContext | None

    def evaluate(self) -> FindingRecipeSynthesisRecord:
        evaluator: FindingRecipeEvaluator | None = None
        try:
            if (evaluator := FindingRecipeEvaluator.for_finding(self.finding)) is None:
                evaluation: FindingRecipeEvaluation = MissingRecipeEvaluatorEvaluation()
                action_keys: tuple[FindingRecipeActionKey, ...] = ()
            else:
                evaluation = evaluator.evaluate_recipe_for_finding(self.finding, self.selector_context)
                action_keys = evaluator.action_keys_for_evaluation(self.finding, evaluation)
            evaluation = evaluation.gated_by_action_keys(action_keys).gated_by_authority_claim(self.selector_context, self.finding).terminal_evaluation(self.selector_context)
        except Exception as error:
            first_loc = self.finding.evidence[0] if self.finding.evidence else None
            location = f'{first_loc.file_path}:{first_loc.line}' if first_loc is not None else self.finding.title
            print(f'[NRA synthesis error] {self.finding.detector_id} at {location} ({type(error).__name__}: {error})', file=sys.stderr)
            action_keys = ()
            evaluation = RejectedRecipeEvaluation(evaluation_declaration_type=type(evaluator) if evaluator is not None else type(self), reason=f'INTERNAL SYNTHESIS ERROR ({type(error).__name__} at {location}): {error}', needs=(NeededInput.OPERATION,))
        return FindingRecipeSynthesisRecord(finding=self.finding, action_keys=action_keys, evaluation=evaluation)

@dataclass(frozen=True)
class FindingRecipePlan:
    report: FindingRecipeSynthesisReport = field(kw_only=True, default_factory=FindingRecipeSynthesisReport)
    document: CodemodPlanDocument
    trajectory_frontier: FindingRecipeTrajectoryFrontier

    @property
    def expected_removed_finding_ids(self) -> tuple[str, ...]:
        planned_ids = frozenset((recipe.recipe_id for recipe in self.document.recipes))
        return tuple((record.finding_id for record in self.report.records if any((recipe.recipe_id in planned_ids for recipe in record.candidate_recipes))))

    @property
    def expected_removed_finding_count(self) -> int:
        return len(self.expected_removed_finding_ids)

    @property
    def application_blocked(self) -> bool:
        return False if self.document.has_recipes else self.report.application_blocked

    @property
    def application_block_reason(self) -> str:
        return '' if not self.application_blocked else self.report.application_block_reason

    @property
    def exportable_plan_document(self) -> CodemodPlanDocument | None:
        return self.document if not self.application_blocked else self.trajectory_frontier.branches[0].document if len(self.trajectory_frontier.branches) == 1 and self.trajectory_frontier.branches[0].document.has_recipes else self.document if self.document.has_recipes else None

    def simulate(self, snapshot: CodemodSourceSnapshot, *, backend: CodemodBackend | None=None) -> FindingRecipePlanSimulation:
        return FindingRecipePlanSimulation.from_document_simulation(plan=self, document_simulation=self.document.simulate(snapshot, backend=backend))

    def preflight_snapshot(self, snapshot: CodemodSourceSnapshot) -> FindingRecipePlanPreflight:
        return FindingRecipePlanPreflight(plan=self, preflight_report=self.document.preflight_snapshot(snapshot))

    def to_payload(self) -> PayloadObject:
        try:
            return native_payload_object(self, skip_root_to_payload=True)
        except (ValueError, TypeError):
            pass
        errors: list[CodemodPlanSerializationError] = []
        seen_errors: set[tuple[str, int | None, str]] = set()

        def _record_error(err: CodemodPlanSerializationError) -> None:
            if (key := (err.recipe_id, err.step_index, err.error)) not in seen_errors:
                seen_errors.add(key)
                errors.append(err)

        def _filter_document(doc: CodemodPlanDocument) -> CodemodPlanDocument:
            valid: list[RefactorRecipe] = []
            for recipe in doc.recipes:
                if not (recipe_errors := _diagnose_recipe_serialization_errors(recipe)):
                    valid.append(recipe)
                else:
                    for err in recipe_errors:
                        _record_error(err)
            return CodemodPlanDocument(recipes=tuple(valid), guard_suite=doc.guard_suite)
        sanitized_document = _filter_document(self.document)
        sanitized_records: list[FindingRecipeSynthesisRecord] = []
        for record in self.report.records:
            try:
                native_payload_object(record)
                sanitized_records.append(record)
            except (ValueError, TypeError) as exc:
                record_errors: list[CodemodPlanSerializationError] = []
                for recipe in record.candidate_recipes:
                    for err in _diagnose_recipe_serialization_errors(recipe):
                        _record_error(err)
                        record_errors.append(err)
                reason = '; '.join((err.format_summary() for err in record_errors)) if record_errors else str(exc)
                sanitized_records.append(FindingRecipeSynthesisRecord(finding=record.finding, action_keys=record.action_keys, evaluation=RejectedRecipeEvaluation(evaluation_declaration_type=type(record.evaluation), reason=f'SERIALIZATION ERROR: {reason}', needs=(NeededInput.OPERATION,))))
        sanitized_report = FindingRecipeSynthesisReport(records=tuple(sanitized_records))
        frontier_payload: PayloadObject | None = None
        try:
            frontier_payload = native_payload_object(self.trajectory_frontier)
        except (ValueError, TypeError):
            serialized_branches: list[PayloadValue] = []
            for branch in self.trajectory_frontier.branches:
                try:
                    serialized_branches.append(native_payload_object(branch))
                except (ValueError, TypeError):
                    branch_doc = _filter_document(branch.document)
                    serialized_branches.append(PayloadObject({'finding_ids': list(branch.finding_ids), 'assessment': native_payload_object(branch.assessment), 'candidate_indices': list(branch.candidate_indices), 'document': native_payload_object(branch_doc)}))
            frontier_payload = PayloadObject({'budget': native_payload_object(self.trajectory_frontier.budget), 'branches': serialized_branches, 'obstacles': [native_payload_object(obs) for obs in self.trajectory_frontier.obstacles], 'complete': self.trajectory_frontier.complete, 'branch_count': len(serialized_branches)})
        payload = native_payload_object(skip_root_to_payload=True, value=FindingRecipePlan(report=sanitized_report, document=sanitized_document, trajectory_frontier=FindingRecipeTrajectoryFrontier(budget=self.trajectory_frontier.budget, branches=(), obstacles=self.trajectory_frontier.obstacles)))
        payload['trajectory_frontier'] = frontier_payload
        payload['serialization_errors'] = [native_payload_object(err) for err in errors]
        return payload

@dataclass(frozen=True)
class CodemodPlanSerializationError:
    recipe_id: str
    step_index: int | None
    operation_type: str
    error: str

    def format_summary(self) -> str:
        return f'{self.operation_type}[{self.step_index}]: {self.error}' if self.step_index is not None else f'{self.operation_type}: {self.error}'

def _diagnose_recipe_serialization_errors(recipe: RefactorRecipe) -> tuple[CodemodPlanSerializationError, ...]:
    try:
        native_payload_object(recipe)
        return ()
    except (ValueError, TypeError) as recipe_exc:
        raw_failures: list[tuple[int | None, str, str]] = []
        for step_index, operation in enumerate(recipe.operations):
            try:
                native_payload_object(operation)
            except (ValueError, TypeError) as op_exc:
                raw_failures.append((step_index, type(operation).__name__, str(op_exc)))
        if not raw_failures:
            raw_failures.append((None, type(recipe).__name__, str(recipe_exc)))
        return tuple((CodemodPlanSerializationError(recipe_id=recipe.recipe_id, step_index=step_idx, operation_type=op_type, error=err_text) for step_idx, op_type, err_text in raw_failures))

@dataclass(frozen=True)
class FindingRecipePlanPreflight:
    plan: FindingRecipePlan = field()
    preflight_report: CodemodPlanPreflightReport = field()
    nested_preflight_report = property(lambda self: self.preflight_report)
    applied = property(lambda self: False)

@dataclass(frozen=True)
class FindingRecipePlanSimulation(SourceRewriteSimulationResult):
    document_simulation: CodemodPlanDocumentSimulation = field()
    plan: FindingRecipePlan = field()

    @classmethod
    def from_document_simulation(cls, plan: FindingRecipePlan, document_simulation: CodemodPlanDocumentSimulation) -> FindingRecipePlanSimulation:
        return cls(simulation=document_simulation.simulation, architecture_guard_report=document_simulation.architecture_guard_report, preflight_report=document_simulation.preflight_report, document_simulation=document_simulation, plan=plan)

    @classmethod
    def from_sequence_simulation(cls, plan: FindingRecipePlan, sequence_simulation: CodemodPlanSequenceSimulation) -> FindingRecipePlanSimulation:
        projected_plan, document_simulation = sequence_simulation.project_finding_plan_document(plan)
        return cls.from_document_simulation(plan=projected_plan, document_simulation=document_simulation)

class FindingRecipeEvaluator(AnswerFreeDeclaration, ABC):
    prefers_parallel_synthesis: ClassVar[bool] = False
    _standalone_evaluators: ClassVar[dict[str, FindingRecipeEvaluator]] = {}

    @classmethod
    def register_standalone(cls, detector_ids: Sequence[str], evaluator: FindingRecipeEvaluator) -> FindingRecipeEvaluator:
        for detector_id in detector_ids:
            cls._standalone_evaluators[detector_id] = evaluator
        return evaluator

    @classmethod
    def register_parallel_synthesis(cls, det_id: str, idx: int, *, parallel_indices: list[int], serial_indices: list[int], parallel_detectors: dict[str, type[FindingRecipeEvaluator]]) -> None:
        parallel_indices.append(idx)
        parallel_detectors[det_id] = cls

    @classmethod
    def parallel_synthesis_priority(cls, finding: RefactorFinding, snapshot: CodemodSourceSnapshot | None=None) -> int:
        return 0

    @classmethod
    def prewarm_parallel_synthesis(cls, snapshot: CodemodSourceSnapshot, findings: Sequence[RefactorFinding]) -> None:
        """Populate shared snapshot derivations before forking synthesis workers."""

    @classmethod
    def target_detector_types(cls) -> tuple[type[IssueDetector], ...]:
        return ()

    @classmethod
    def _standalone_evaluator_type(cls, detector_type: type[IssueDetector]) -> type[Self] | None:
        stack: list[type[FindingRecipeEvaluator]] = list(cls.__subclasses__())
        while stack:
            if detector_type in (sub := stack.pop()).target_detector_types():
                return cast(type[Self], sub)
            stack.extend(sub.__subclasses__())
        return None

    @classmethod
    def for_finding(cls, finding: RefactorFinding) -> Self | None:
        if (registered := cls._standalone_evaluators.get(finding.detector_id)) is not None:
            return cast(Self, registered)
        return None if (detector_type := IssueDetector.registered_detector_type_for_id(finding.detector_id)) is None else cast(Self, detector_type()) if issubclass(detector_type, cls) else standalone() if (standalone := cls._standalone_evaluator_type(detector_type)) is not None else None

    @abstractmethod
    def evaluate_recipe_for_finding(self, finding: RefactorFinding, context: CodemodSelectorContext | None=None) -> FindingRecipeEvaluation:
        raise NotImplementedError

    def evaluation_declaration_for_finding(self, finding: RefactorFinding, context: CodemodSelectorContext) -> type[object]:
        return type(self)

    def rejected_evaluation(self, reason: str, needs: tuple[NeededInput, ...]) -> RejectedRecipeEvaluation:
        return RejectedRecipeEvaluation(reason=reason, evaluation_declaration_type=type(self), needs=NeededInput.distinct(needs))

    def stopped_evaluation(self, error: BaseException) -> RejectedRecipeEvaluation:
        return self.rejected_evaluation(str(error), NeedsInput.needs_of(error))

    def covered_evaluation(self, covering: str, *, covering_finding_id: str='') -> CoveredRecipeEvaluation:
        return CoveredRecipeEvaluation(rejection_reason=f'covered by {covering}', evaluation_declaration_type=type(self), covering_finding_id=covering_finding_id)

    def action_keys_for_finding(self, finding: RefactorFinding) -> tuple[FindingRecipeActionKey, ...]:
        return ()

    def action_keys_for_evaluation(self, finding: RefactorFinding, evaluation: FindingRecipeEvaluation) -> tuple[FindingRecipeActionKey, ...]:
        return self.action_keys_for_finding(finding)

    def matches_concept(self, finding, concept_type, selector_context):
        return issubclass(self.evaluation_declaration_for_finding(finding, selector_context), concept_type)

class DelegatedRecipeDeclaration(FindingRecipeEvaluator):

    def evaluation_declaration_for_finding(self, finding: RefactorFinding, context: CodemodSelectorContext) -> type[object]:
        return self.evaluate_recipe_for_finding(finding, context).required_evaluation_declaration_type

    @classmethod
    def possible_declaration_types(cls, finding: RefactorFinding) -> tuple[type[object], ...] | None:
        return None

    def matches_concept(self, finding, concept_type, selector_context):
        if (possible := self.possible_declaration_types(finding)) is not None:
            if not any((issubclass(cand, concept_type) for cand in possible)):
                return False
            if all((issubclass(cand, concept_type) for cand in possible)):
                return True
        return super().matches_concept(finding, concept_type, selector_context)

@dataclass(frozen=True)
class FindingRecipePlanBuilder:
    findings: tuple[RefactorFinding, ...]
    detector_ids: frozenset[str] = frozenset()
    frontier_budget: FindingRecipeFrontierBudget = field(default_factory=FindingRecipeFrontierBudget)
    edit_batch_cache: dict[RefactorRecipe, NominalEditBatch] = field(default_factory=dict, init=False, repr=False, compare=False)
    physical_edit_cache: dict[RefactorRecipe, tuple[PhysicalSourceEdit, ...]] = field(default_factory=dict, init=False, repr=False, compare=False)

    def _evaluate_scoped_findings(self, scoped: tuple[RefactorFinding, ...], selector_context: CodemodSelectorContext | None) -> tuple[FindingRecipeSynthesisRecord, ...]:
        if not sys.platform.startswith('linux') or selector_context is None or len(scoped) < 4:
            return tuple((FindingRecipeSynthesisAttempt(finding=finding, selector_context=selector_context).evaluate() for finding in scoped))
        serial_indices: list[int] = []
        parallel_indices: list[int] = []
        parallel_detectors: dict[str, type[FindingRecipeEvaluator]] = {}
        for idx, finding in enumerate(scoped):
            if (evaluator_inst := FindingRecipeEvaluator.for_finding(finding)) is not None:
                ev_cls = type(evaluator_inst)
                if ev_cls.prefers_parallel_synthesis:
                    ev_cls.register_parallel_synthesis(finding.detector_id, idx, parallel_indices=parallel_indices, serial_indices=serial_indices, parallel_detectors=parallel_detectors)
                else:
                    serial_indices.append(idx)
            else:
                serial_indices.append(idx)
        if not (len(parallel_indices) >= 4 and any((evaluator.prefers_parallel_synthesis for evaluator in parallel_detectors.values()))) or (snapshot := selector_context.execution_snapshot())._parent_snapshot is not None:
            return tuple((FindingRecipeSynthesisAttempt(finding=finding, selector_context=selector_context).evaluate() for finding in scoped))
        if RecipeSynthesisWorkerPlan.for_synthesis_batch(len(parallel_indices)).effective_worker_count <= 1:
            return tuple((FindingRecipeSynthesisAttempt(finding=finding, selector_context=snapshot).evaluate() for finding in scoped))
        parallel_scoped = tuple((scoped[idx] for idx in parallel_indices))
        StructuralProgress(f'Prewarming codemod synthesis ({len(parallel_scoped)} findings)').publish()
        seen_prewarms: set[object] = set()
        for evaluator in parallel_detectors.values():
            if not isinstance((prewarm := evaluator.prewarm_parallel_synthesis), MethodType):
                raise TypeError('parallel synthesis prewarm must be a classmethod')
            if (prewarm_fn := prewarm.__func__) in seen_prewarms:
                continue
            seen_prewarms.add(prewarm_fn)
            evaluator.prewarm_parallel_synthesis(snapshot, parallel_scoped)
        if (num_workers := (synthesis_plan := RecipeSynthesisWorkerPlan.for_synthesis_batch(len(parallel_indices))).effective_worker_count) <= 1:
            return tuple((FindingRecipeSynthesisAttempt(finding=finding, selector_context=snapshot).evaluate() for finding in scoped))
        initial_keys = frozenset(snapshot._operation_derivations.keys())

        def _finding_priority_key(idx: int) -> tuple[int, int, int]:
            finding = scoped[idx]
            return (-(evaluator.parallel_synthesis_priority(finding, snapshot) if (evaluator := parallel_detectors.get(finding.detector_id)) is not None else 0), -_finding_estimated_loc(finding), idx)
        prioritized_indices = sorted(parallel_indices, key=_finding_priority_key)
        buckets = [tuple(prioritized_indices[worker_idx::num_workers]) for worker_idx in range(num_workers)]
        synth_budget = self.frontier_budget.max_synthesis_seconds
        synth_deadline = None if synth_budget is None else time.monotonic() + synth_budget

        def _evaluate_or_skip(idx: int) -> FindingRecipeSynthesisRecord:
            return FindingRecipeSynthesisRecord(finding=scoped[idx], evaluation=RejectedRecipeEvaluation(evaluation_declaration_type=FindingRecipeFrontierBudget, reason=f"synthesis wall-clock budget ({(f'{synth_budget:.1f}s' if synth_budget is not None else '0s')}) exhausted before evaluating finding", needs=())) if synth_deadline is not None and time.monotonic() >= synth_deadline else FindingRecipeSynthesisAttempt(finding=scoped[idx], selector_context=snapshot).evaluate()

        def _run_synthesis_bucket(bucket: tuple[int, ...]) -> tuple[tuple[tuple[int, FindingRecipeSynthesisRecord], ...], dict[Hashable, object]]:
            child_records = tuple(((idx, _evaluate_or_skip(idx)) for idx in bucket))
            child_derivs: dict[Hashable, object] = {key: value for key, value in snapshot._operation_derivations.items() if key not in initial_keys if isinstance(value, tuple) and all((isinstance(item, (NominalSourceEdit, TextFileChange)) for item in value)) or (isinstance(value, tuple) and len(value) == 4 and isinstance(value[0], bool) and isinstance(value[2], frozenset))}
            return (child_records, child_derivs)
        StructuralProgress(f'Synthesizing codemod recipes ({len(parallel_scoped)} findings, {num_workers} workers)').publish()
        ordered_records: list[FindingRecipeSynthesisRecord | None] = [None] * len(scoped)

        def _run_parent_bucket() -> None:
            for idx in buckets[0]:
                ordered_records[idx] = _evaluate_or_skip(idx)
        for child_records, child_derivs in fork_run_tasks([lambda bucket=bucket: _run_synthesis_bucket(bucket) for bucket in buckets[1:]], parent_task=_run_parent_bucket, memory_cost=synthesis_plan.memory_cost, flush_sqlite=False, initialize_scan_cache=False, worker_label='parallel recipe synthesis worker'):
            for idx, record in child_records:
                ordered_records[idx] = record
            for deriv_key, deriv_val in child_derivs.items():
                snapshot._operation_derivations.setdefault(deriv_key, deriv_val)
        for idx in serial_indices:
            ordered_records[idx] = _evaluate_or_skip(idx)
        return tuple((cast(FindingRecipeSynthesisRecord, rec) for rec in ordered_records))

    def plan(self, *, selector_context: CodemodSelectorContext | None=None) -> FindingRecipePlan:
        with ScanCache.scope():
            raw_records = self._evaluate_scoped_findings(self.scoped_findings(), selector_context)
            primary_by_recipe_ids: dict[tuple[str, ...], str] = {}
            deduped_records: list[FindingRecipeSynthesisRecord] = []
            for record in raw_records:
                if record.candidate_recipes:
                    recipe_ids = tuple((r.recipe_id for r in record.candidate_recipes))
                    if (covering_id := primary_by_recipe_ids.get(recipe_ids, '')):
                        deduped_records.append(replace(record, evaluation=CoveredRecipeEvaluation(evaluation_declaration_type=record.evaluation.required_evaluation_declaration_type, rejection_reason=f"covered by coalesced recipe {', '.join(recipe_ids)} on {covering_id}", covering_finding_id=covering_id)))
                        continue
                    primary_by_recipe_ids[recipe_ids] = record.finding_id
                deduped_records.append(record)
            evaluated_records = tuple(deduped_records)
            batch_result = CurrentSnapshotRecipeBatchEvaluation(candidates=tuple((FindingRecipePlanCandidate(record) for record in evaluated_records if record.candidate_recipes)), source_snapshot=selector_context.execution_snapshot() if selector_context is not None else None, batch_projection=self, frontier_budget=self.frontier_budget).solve()
            batch_records = iter(batch_result.records)
            synthesis_records = tuple((next(batch_records) if record.candidate_recipes else record for record in evaluated_records))
            if next(batch_records, None) is not None:
                raise RuntimeError('recipe batch record projection lost position')
            records_by_id = {record.finding_id: record for record in synthesis_records}
            synthesis_records = tuple((replace(record, evaluation=reconciled) if (reconciled := record.evaluation.reconciled_against_plan(records_by_id)) is not record.evaluation else record for record in synthesis_records))
            return FindingRecipePlan(document=CodemodPlanDocument(recipes=batch_result.candidate_recipes), trajectory_frontier=batch_result.trajectory_frontier, report=FindingRecipeSynthesisReport(synthesis_records))

    def edit_batch_for_recipe(self, recipe: RefactorRecipe, selector_context: CodemodSelectorContext | None) -> NominalEditBatch | None:
        if selector_context is None:
            return None
        if (cached_batch := self.edit_batch_cache.get(recipe)) is not None:
            return cached_batch
        batch = recipe.rewrite_context(selector_context).execution_snapshot().edit_batch_for_recipes((recipe,))
        self.edit_batch_cache[recipe] = batch
        return batch

    def nominal_edits_for_recipe(self, recipe: RefactorRecipe, selector_context: CodemodSelectorContext | None) -> tuple[NominalSourceEdit, ...]:
        return () if (batch := self.edit_batch_for_recipe(recipe, selector_context)) is None else batch.edits

    def physical_edits_for_recipe(self, recipe: RefactorRecipe, selector_context: CodemodSelectorContext | None) -> tuple[PhysicalSourceEdit, ...]:
        if selector_context is None:
            return ()
        if (cached_edits := self.physical_edit_cache.get(recipe)) is not None:
            return cached_edits
        batch = self.edit_batch_for_recipe(recipe, selector_context)
        physical_edits = () if batch is None else batch.physical_edits
        self.physical_edit_cache[recipe] = physical_edits
        return physical_edits

    def scoped_findings(self) -> tuple[RefactorFinding, ...]:
        return tuple((finding for finding in self.findings if self.includes_finding(finding)))

    def includes_finding(self, finding: RefactorFinding) -> bool:
        return not self.detector_ids or finding.detector_id in self.detector_ids

@dataclass(frozen=True)
class CurrentSnapshotRecipeBatchResult:
    candidates: tuple[FindingRecipePlanCandidate, ...]
    evaluations: tuple[FindingRecipeEvaluation, ...]
    trajectory_frontier: FindingRecipeTrajectoryFrontier

    def __post_init__(self) -> None:
        if len(self.candidates) != len(self.evaluations):
            raise ValueError('recipe batch requires one evaluation per candidate')

    @property
    def records(self) -> tuple[FindingRecipeSynthesisRecord, ...]:
        return tuple((replace(candidate.record, evaluation=evaluation) for candidate, evaluation in zip(self.candidates, self.evaluations, strict=True)))

    @property
    def candidate_recipes(self) -> tuple[RefactorRecipe, ...]:
        return tuple((evaluation.required_recipe for candidate, evaluation in sorted(zip(self.candidates, self.evaluations, strict=True), key=lambda row: row[0].stable_identity_key) if evaluation.candidate_recipes))

@dataclass(frozen=True)
class CurrentSnapshotRecipeBatchEvaluation:
    candidates: tuple[FindingRecipePlanCandidate, ...]
    source_snapshot: CodemodSourceSnapshot | None
    batch_projection: FindingRecipePlanBuilder = field(compare=False, repr=False)
    frontier_budget: FindingRecipeFrontierBudget = field(default_factory=FindingRecipeFrontierBudget)
    recipe_set_simulation_cache: dict[tuple[int, ...], FindingRecipeSetSimulation] = field(default_factory=dict, init=False, repr=False, compare=False)

    def _budget_exhausted_simulation(self, index: int) -> FindingRecipeSetSimulation:
        budget_s = self.frontier_budget.max_simulation_seconds
        return FindingRecipeSetSimulation(FindingRecipeSetAssessment(candidate_indices=(index,), disposition=FindingRecipeSetDisposition.UNPROVED, reason=f"simulation wall-clock budget ({(f'{budget_s:.1f}s' if budget_s is not None else '0s')}) exhausted before simulating candidate"))

    def _prioritized_candidate_indices(self) -> tuple[int, ...]:
        return tuple(sorted(range(len(self.candidates)), key=lambda idx: (-_finding_estimated_loc(self.candidates[idx].record.finding), idx)))

    def _simulate_candidates_serial(self) -> tuple[FindingRecipeSetSimulation, ...]:
        ordered: list[FindingRecipeSetSimulation | None] = [None] * len(self.candidates)
        budget_s = self.frontier_budget.max_simulation_seconds
        deadline = None if budget_s is None else time.monotonic() + budget_s
        for idx in self._prioritized_candidate_indices():
            if deadline is not None and time.monotonic() >= deadline:
                ordered[idx] = self._budget_exhausted_simulation(idx)
            else:
                ordered[idx] = self.simulate_recipe_set((idx,))
        return tuple((sim for sim in ordered if sim is not None))

    @cached_property
    def candidate_simulations(self) -> tuple[FindingRecipeSetSimulation, ...]:
        if (count := len(self.candidates)) < 4 or self.source_snapshot is None:
            return self._simulate_candidates_serial()
        if not hasattr(os, 'fork') or multiprocessing.current_process().daemon:
            return self._simulate_candidates_serial()
        return self._simulate_candidates_serial() if (worker_count := min(4, count, os.cpu_count() or 1)) <= 1 else self._simulate_candidates_parallel(worker_count)

    def _simulate_candidates_parallel(self, worker_count: int) -> tuple[FindingRecipeSetSimulation, ...]:
        count = len(self.candidates)
        if (snapshot := self.source_snapshot) is None:
            return self._simulate_candidates_serial()
        prioritized = self._prioritized_candidate_indices()
        buckets: list[list[int]] = [[] for _ in range(worker_count)]
        for rank, idx in enumerate(prioritized):
            buckets[rank % worker_count].append(idx)
        active_buckets = [bucket for bucket in buckets if bucket]
        budget_s = self.frontier_budget.max_simulation_seconds
        deadline = None if budget_s is None else time.monotonic() + budget_s
        ordered: list[FindingRecipeSetSimulation | None] = [None] * count

        def _run_simulation_bucket(bucket: Sequence[int]) -> list[tuple[int, FindingRecipeSetAssessment, tuple[CodemodPlanDocument, CodemodPlanPreflightReport, CodemodSimulationReport, ArchitectureGuardReport, tuple[NominalSourceEdit, ...], dict[str, str]] | None]]:
            payload_items: list[tuple[int, FindingRecipeSetAssessment, tuple[CodemodPlanDocument, CodemodPlanPreflightReport, CodemodSimulationReport, ArchitectureGuardReport, tuple[NominalSourceEdit, ...], dict[str, str]] | None]] = []
            for idx in bucket:
                if (doc_sim := (sim := (self._budget_exhausted_simulation(idx) if deadline is not None and time.monotonic() >= deadline else self._simulate_recipe_set((idx,)))).document_simulation) is None:
                    payload_items.append((idx, sim.assessment, None))
                else:
                    payload_items.append((idx, sim.assessment, (doc_sim.document, doc_sim.preflight_report, doc_sim.simulation, doc_sim.architecture_guard_report, doc_sim.edit_batch.edits, dict(doc_sim.after_snapshot_projection.source_overlay_by_file_path))))
            return payload_items
        for payload_val in fork_run_tasks([lambda bucket=bucket: _run_simulation_bucket(bucket) for bucket in active_buckets], memory_cost=SynthesisWorkerMemoryCost.here(), flush_sqlite=False, initialize_scan_cache=False, worker_label='candidate simulation worker'):
            for idx, assessment, doc_tuple in payload_val:
                if doc_tuple is None:
                    sim = FindingRecipeSetSimulation(assessment)
                else:
                    doc, preflight, rewrite_sim, guard_report, edits, overlay = doc_tuple
                    doc_sim = CodemodPlanDocumentSimulation(document=doc, preflight_report=preflight, simulation=rewrite_sim, architecture_guard_report=guard_report, after_snapshot_projection=CodemodAfterSnapshotProjection(base_snapshot=snapshot, source_overlay_by_file_path=overlay), edit_batch=NominalEditBatch(compiler=snapshot, edits=edits))
                    sim = FindingRecipeSetSimulation(assessment=assessment, document_simulation=doc_sim)
                ordered[idx] = sim
                self.recipe_set_simulation_cache[idx,] = sim
        return tuple((cast(FindingRecipeSetSimulation, item) for item in ordered))

    @cached_property
    def pair_assessments(self) -> tuple[FindingRecipeCandidatePairAssessment, ...]:
        return tuple((self.assess_pair(left_index, right_index) for left_index, right_index in self.interacting_candidate_pairs))

    @cached_property
    def preliminary_evaluations(self) -> tuple[FindingRecipeEvaluation, ...]:
        evaluations: list[FindingRecipeEvaluation] = []
        for index, candidate in enumerate(self.candidates):
            simulation_assessment = self.candidate_simulations[index].assessment
            evaluations.append(self.unproved_evaluation(index, simulation_assessment.reason) if not simulation_assessment.proved else candidate.record.evaluation)
        return tuple(evaluations)

    @cached_property
    def eligible_candidate_indices(self) -> tuple[int, ...]:
        return tuple((index for index, evaluation in enumerate(self.preliminary_evaluations) if evaluation.candidate_recipes))

    @cached_property
    def participating_candidate_indices(self) -> tuple[int, ...]:
        return tuple((index for index, simulation in enumerate(self.candidate_simulations) if simulation.assessment.proved))

    @cached_property
    def stable_participating_candidate_indices(self) -> tuple[int, ...]:
        return tuple(sorted(self.participating_candidate_indices, key=lambda index: self.candidates[index].stable_identity_key))

    @cached_property
    def nominal_edits_by_candidate_index(self) -> dict[int, tuple[NominalSourceEdit, ...]]:
        return {} if self.source_snapshot is None else {index: self.batch_projection.nominal_edits_for_recipe(self.candidates[index].record.evaluation.required_recipe, self.source_snapshot) for index in self.participating_candidate_indices}

    @cached_property
    def physical_edits_by_candidate_index(self) -> dict[int, tuple[PhysicalSourceEdit, ...]]:
        return {} if self.source_snapshot is None else {index: self.batch_projection.physical_edits_for_recipe(self.candidates[index].record.evaluation.required_recipe, self.source_snapshot) for index in self.participating_candidate_indices}

    @cached_property
    def interacting_candidate_pairs(self) -> tuple[tuple[int, int], ...]:
        candidate_indices_by_file_path: dict[str, set[int]] = defaultdict(set)
        for index in self.participating_candidate_indices:
            for action_key in self.candidates[index].record.action_keys:
                candidate_indices_by_file_path[action_key.file_path].add(index)
            for nominal_edit in self.nominal_edits_by_candidate_index[index]:
                for file_path in nominal_edit.affected_file_paths:
                    candidate_indices_by_file_path[file_path].add(index)
            for source_edit in self.physical_edits_by_candidate_index[index]:
                candidate_indices_by_file_path[source_edit.file_path].add(index)
        return tuple(sorted((pair for pair in {pair for candidate_indices in candidate_indices_by_file_path.values() for pair in combinations(sorted(candidate_indices), 2)} if self.candidates_have_nominal_conflict(*pair) or self.candidates_have_physical_interaction(*pair) or self.candidates_have_coalescence_conflict(*pair))))

    def candidates_have_coalescence_conflict(self, left_index: int, right_index: int) -> bool:
        return any((type(left_edit) is type(right_edit) and type(left_edit).peer_coalescence_conflicts(left_edit, right_edit) for left_edit in self.nominal_edits_by_candidate_index[left_index] for right_edit in self.nominal_edits_by_candidate_index[right_index]))

    def candidates_have_nominal_conflict(self, left_index: int, right_index: int) -> bool:
        return any((left_key.conflicts_with(right_key) for left_key in self.candidates[left_index].record.action_keys for right_key in self.candidates[right_index].record.action_keys))

    def candidates_have_physical_interaction(self, left_index: int, right_index: int) -> bool:
        return any((self.physical_edits_interact(left_edit, right_edit) for left_edit in self.physical_edits_by_candidate_index[left_index] for right_edit in self.physical_edits_by_candidate_index[right_index]))

    @staticmethod
    def physical_edits_interact(left: PhysicalSourceEdit, right: PhysicalSourceEdit) -> bool:
        return False if left.file_path != right.file_path else True if left.conflicts_with(right) or right.conflicts_with(left) else isinstance(left, SourceInsertion) and right.inserts_at_same_line(left)

    def assess_pair(self, left_index: int, right_index: int) -> FindingRecipeCandidatePairAssessment:
        if (unproved_candidates := tuple((simulation.assessment for simulation in (self.candidate_simulations[left_index], self.candidate_simulations[right_index]) if not simulation.assessment.proved))):
            return FindingRecipeCandidatePairAssessment(left_index, right_index, FindingRecipeCandidatePairDisposition.UNPROVED, 'individual recipe simulation is unproved: ' + '; '.join((assessment.reason for assessment in unproved_candidates)))
        if self.candidates_have_nominal_conflict(left_index, right_index):
            return FindingRecipeCandidatePairAssessment(left_index, right_index, FindingRecipeCandidatePairDisposition.CONFLICTING, 'nominal source action identities conflict')
        simulations = (self.simulate_recipe_set((left_index, right_index)), self.simulate_recipe_set((right_index, left_index)))
        if len(tuple((simulation.assessment for simulation in simulations if simulation.assessment.disposition.conflicting))) == len(simulations):
            return FindingRecipeCandidatePairAssessment(left_index, right_index, FindingRecipeCandidatePairDisposition.CONFLICTING, 'recipe source edits conflict in both composition orders')
        return FindingRecipeCandidatePairAssessment(left_index, right_index, FindingRecipeCandidatePairDisposition.UNPROVED, 'composed recipe simulation is unproved: ' + '; '.join((assessment.reason for assessment in unproved_compositions))) if (unproved_compositions := tuple((simulation.assessment for simulation in simulations if not simulation.assessment.proved))) else FindingRecipeCandidatePairAssessment(left_index, right_index, FindingRecipeCandidatePairDisposition.COMPATIBLE, 'the nominal codemod document composes cleanly in canonical order') if simulations[0].required_document_simulation.simulation.rewritten_sources != simulations[1].required_document_simulation.simulation.rewritten_sources else FindingRecipeCandidatePairAssessment(left_index, right_index, FindingRecipeCandidatePairDisposition.COMPATIBLE, 'the nominal codemod document composes and simulates cleanly')

    def components_for(self, candidate_indices: tuple[int, ...]) -> tuple[tuple[int, ...], ...]:
        ordered_indices = tuple(sorted(candidate_indices, key=lambda index: self.candidates[index].stable_identity_key))
        vertex_position_by_candidate_index = {candidate_index: vertex_position for vertex_position, candidate_index in enumerate(ordered_indices)}
        return ConfusabilityGraph(vertices=ordered_indices, edges=tuple((VertexIndexEdge.from_indices(vertex_position_by_candidate_index[assessment.left_index], vertex_position_by_candidate_index[assessment.right_index]) for assessment in self.pair_assessments if not assessment.disposition.compatible and assessment.left_index in vertex_position_by_candidate_index and (assessment.right_index in vertex_position_by_candidate_index)))).connected_components

    @cached_property
    def trajectory_batch_enumeration(self) -> FindingRecipeCandidateBatchEnumeration:
        ordered_indices = self.stable_participating_candidate_indices
        pair_dispositions = {assessment.edge: assessment.disposition for assessment in self.pair_assessments}
        batches: list[tuple[int, ...]] = []
        pending_batches = [((candidate_index,), ordered_indices[position + 1:]) for position, candidate_index in reversed(tuple(enumerate(ordered_indices)))]
        while pending_batches:
            candidate_batch, remaining_indices = pending_batches.pop()
            if len(batches) == self.frontier_budget.max_candidate_batches:
                return FindingRecipeCandidateBatchEnumeration.from_batches(batches, truncated=True)
            batches.append(candidate_batch)
            compatible_extensions = tuple(((position, candidate_index) for position, candidate_index in enumerate(remaining_indices) if all((pair_dispositions[tuple(sorted((selected, candidate_index)))].compatible for selected in candidate_batch if tuple(sorted((selected, candidate_index))) in pair_dispositions))))
            pending_batches.extend((((*candidate_batch, candidate_index), remaining_indices[position + 1:]) for position, candidate_index in reversed(compatible_extensions)))
        return FindingRecipeCandidateBatchEnumeration.from_batches(batches, truncated=False)

    @cached_property
    def maximal_batch_enumeration(self) -> FindingRecipeCandidateBatchEnumeration:
        choices = tuple((self.maximal_compatible_sets(component) for component in self.components_for(self.stable_participating_candidate_indices)))
        batches: list[tuple[int, ...]] = []
        for combination in product(*choices):
            if len(batches) == self.frontier_budget.max_candidate_batches:
                return FindingRecipeCandidateBatchEnumeration.from_batches(batches, truncated=True)
            batches.append(tuple(sorted((index for chosen in combination for index in chosen), key=lambda index: self.candidates[index].stable_identity_key)))
        return FindingRecipeCandidateBatchEnumeration.from_batches((batch for batch in batches if batch), truncated=False)

    def maximal_compatible_sets(self, component: tuple[int, ...]) -> tuple[tuple[int, ...], ...]:
        if not component:
            return ()
        comp_set = set(component)
        pos = {vertex: rank for rank, vertex in enumerate(component)}
        compat: dict[int, set[int]] = {vertex: comp_set - {vertex} for vertex in component}
        for assessment in self.pair_assessments:
            if assessment.disposition.compatible:
                continue
            left, right = assessment.edge
            if left in comp_set and right in comp_set:
                compat[left].discard(right)
                compat[right].discard(left)
        limit = self.frontier_budget.max_candidate_batches + 1
        maximal: list[tuple[int, ...]] = []

        def _bron_kerbosch(chosen: list[int], candidates: set[int], excluded: set[int]) -> None:
            if len(maximal) >= limit:
                return
            if not candidates and (not excluded):
                if chosen:
                    maximal.append(tuple(sorted(chosen, key=pos.__getitem__)))
                return
            for vertex in sorted(candidates - compat[max(candidates | excluded, key=lambda vertex: (len(candidates & compat[vertex]), -pos[vertex]))], key=pos.__getitem__):
                if len(maximal) >= limit:
                    return
                neighbors = compat[vertex]
                chosen.append(vertex)
                _bron_kerbosch(chosen, candidates & neighbors, excluded & neighbors)
                chosen.pop()
                candidates.remove(vertex)
                excluded.add(vertex)
        _bron_kerbosch([], set(component), set())
        return tuple(maximal)

    @cached_property
    def trajectory_frontier(self) -> FindingRecipeTrajectoryFrontier:
        obstacles = [FindingRecipeTrajectoryObstacle(kind=FindingRecipeTrajectoryObstacleKind.CANDIDATE_SIMULATION, finding_ids=(self.candidates[index].finding_id,), reason=simulation.assessment.reason) for index, simulation in enumerate(self.candidate_simulations) if not simulation.assessment.proved]
        obstacles.extend((FindingRecipeTrajectoryObstacle(kind=FindingRecipeTrajectoryObstacleKind.PAIR_COMPOSITION, finding_ids=tuple(sorted((self.candidates[index].finding_id for index in assessment.edge))), reason=assessment.reason) for assessment in self.pair_assessments if assessment.disposition.unproved))
        maximal = self.maximal_batch_enumeration
        branches: list[FindingRecipeTrajectoryBranch] = []
        branch_keys: set[tuple[str, ...]] = set()

        def record_clean_batch(candidate_indices: tuple[int, ...], simulation: FindingRecipeSetSimulation | None=None) -> FindingRecipeSetSimulation:
            if (sim := (simulation if simulation is not None else self.simulate_recipe_set(candidate_indices))).assessment.disposition.clean and (finding_ids := tuple((self.candidates[index].finding_id for index in candidate_indices))) not in branch_keys:
                branch_keys.add(finding_ids)
                branches.append(FindingRecipeTrajectoryBranch(document_simulation=sim.required_document_simulation, finding_ids=finding_ids, assessment=sim.assessment))
            return sim
        if maximal.truncated:
            enumeration = maximal
            if (admitted := self._admitted_batch_indices):
                record_clean_batch(admitted)
            if (singleton_batch := tuple(sorted((component[0] for component in self.components_for(self.stable_participating_candidate_indices) if len(component) == 1), key=lambda index: self.candidates[index].stable_identity_key))) and singleton_batch != admitted:
                record_clean_batch(singleton_batch)
        else:
            maximal_simulations = tuple(((candidate_indices, self.simulate_recipe_set(candidate_indices)) for candidate_indices in maximal.candidate_index_batches))
            if all((simulation.assessment.disposition.clean for _indices, simulation in maximal_simulations)):
                enumeration = maximal
                for candidate_indices, simulation in maximal_simulations:
                    record_clean_batch(candidate_indices, simulation)
            elif not (enumeration := self.trajectory_batch_enumeration).truncated:
                obstacles.extend((FindingRecipeTrajectoryObstacle(kind=FindingRecipeTrajectoryObstacleKind.BATCH_SIMULATION, finding_ids=tuple((self.candidates[index].finding_id for index in candidate_indices)), reason=simulation.assessment.reason) for candidate_indices in enumeration.candidate_index_batches if not (simulation := record_clean_batch(candidate_indices)).assessment.disposition.clean))
            else:
                for candidate_indices, simulation in maximal_simulations:
                    record_clean_batch(candidate_indices, simulation)
                if (admitted := self._admitted_batch_indices):
                    record_clean_batch(admitted)
        if enumeration.truncated:
            obstacles.append(FindingRecipeTrajectoryObstacle(kind=FindingRecipeTrajectoryObstacleKind.ENUMERATION_BUDGET, finding_ids=tuple((self.candidates[index].finding_id for index in self.stable_participating_candidate_indices)), reason=f'compatible candidate batches exceed the declared limit of {self.frontier_budget.max_candidate_batches}'))
        return FindingRecipeTrajectoryFrontier(budget=self.frontier_budget, branches=tuple(branches), obstacles=tuple(obstacles))

    def _ordered_component_subsets(self, component: tuple[int, ...]) -> tuple[tuple[int, ...], ...]:
        ordered = tuple(sorted(component, key=lambda index: self.candidates[index].stable_identity_key))
        rank = {index: pos for pos, index in enumerate(ordered)}
        return () if not (maximal := self.maximal_compatible_sets(ordered)) else tuple(sorted(maximal, key=lambda subset: (-len(subset), tuple((rank[index] for index in subset)))))

    def _batch_assessment(self, candidate_indices: tuple[int, ...]) -> FindingRecipeSetAssessment:
        return self.candidate_simulations[candidate_indices[0]].assessment if len(candidate_indices) == 1 else self.simulate_recipe_set(candidate_indices).assessment

    def _admit_conflict_free_prefix(self, base: tuple[int, ...], base_assessment: FindingRecipeSetAssessment | None, additions: tuple[int, ...], key_of: Callable[[int], tuple[str, ...]]) -> tuple[tuple[int, ...], FindingRecipeSetAssessment | None]:
        if not additions:
            return (base, base_assessment)
        if (assessment := self._batch_assessment((trial := tuple(sorted((*base, *additions), key=key_of))))).proved:
            return (trial, assessment)
        if len(additions) == 1:
            return (base, base_assessment)
        mid = len(additions) // 2
        left_batch, left_assessment = self._admit_conflict_free_prefix(base, base_assessment, additions[:mid], key_of)
        return self._admit_conflict_free_prefix(left_batch, left_assessment, additions[mid:], key_of)

    def _admit_components(self, singleton_indices: set[int], proved_components: tuple[tuple[int, ...], ...]) -> tuple[tuple[int, ...], FindingRecipeSetAssessment | None]:
        key_of = lambda index: self.candidates[index].stable_identity_key
        if not (combined_indices := tuple(sorted(singleton_indices.union(*tuple((subsets[0] for component in proved_components for subsets in (self._ordered_component_subsets(component),) if subsets))), key=key_of))):
            return ((), None)
        if (combined_assessment := self._batch_assessment(combined_indices)).proved:
            return (combined_indices, combined_assessment)
        accepted, accepted_assessment = self._admit_conflict_free_prefix((), None, tuple(sorted(singleton_indices, key=key_of)), key_of)
        for component in proved_components:
            subsets = self._ordered_component_subsets(component)
            best_addition: tuple[int, ...] = ()
            best_batch: tuple[int, ...] = accepted
            best_assessment: FindingRecipeSetAssessment | None = accepted_assessment
            for subset in subsets:
                if len(subset) <= len(best_addition):
                    break
                if (trial_assessment := self._batch_assessment((trial := tuple(sorted((*accepted, *subset), key=key_of))))).proved:
                    best_addition = subset
                    best_batch = trial
                    best_assessment = trial_assessment
                    break
                if len(subset) <= 1:
                    continue
                grown: list[int] = []
                grown_batch = accepted
                grown_assessment = accepted_assessment
                for index in subset:
                    if (step_assessment := self._batch_assessment((step_batch := tuple(sorted((*accepted, *grown, index), key=key_of))))).proved:
                        grown.append(index)
                        grown_batch = step_batch
                        grown_assessment = step_assessment
                if len(grown) > len(best_addition):
                    best_addition = tuple(grown)
                    best_batch = grown_batch
                    best_assessment = grown_assessment
            if best_addition:
                accepted = best_batch
                accepted_assessment = best_assessment
        return (combined_indices, combined_assessment) if not accepted else (accepted, accepted_assessment)

    @cached_property
    def _admitted_batch_indices(self) -> tuple[int, ...]:
        singleton_indices: set[int] = set()
        proved_components: list[tuple[int, ...]] = []
        for component in self.components_for(self.eligible_candidate_indices):
            if len(component) == 1:
                singleton_indices.update(component)
                continue
            proved_components.append(component)
        proved_components.sort(key=lambda component: min((self.candidates[index].stable_identity_key for index in component)))
        batched_indices, assessment = self._admit_components(singleton_indices, tuple(proved_components))
        return () if assessment is None or not assessment.proved else batched_indices

    def solve(self) -> CurrentSnapshotRecipeBatchResult:
        evaluations = list(self.preliminary_evaluations)
        singleton_indices: set[int] = set()
        proved_components: list[tuple[int, ...]] = []
        for component in self.components_for(self.eligible_candidate_indices):
            if len(component) == 1:
                singleton_indices.update(component)
                continue
            component_assessments = tuple((assessment for assessment in self.pair_assessments if assessment.left_index in component and assessment.right_index in component))
            if (unproved_assessments := tuple((assessment for assessment in component_assessments if assessment.disposition.unproved))):
                reason = self.unproved_reason(unproved_assessments)
                for index in component:
                    evaluations[index] = self.unproved_evaluation(index, reason)
                proved_components.append(component)
                continue
            evidence = self.conflict_evidence(component, component_assessments)
            for index in component:
                evaluations[index] = self.conflicting_branch_evaluation(index, evidence)
            proved_components.append(component)
        proved_components.sort(key=lambda component: min((self.candidates[index].stable_identity_key for index in component)))
        batched_indices, batch_assessment = self._admit_components(singleton_indices, tuple(proved_components))
        if not batched_indices or batch_assessment is None:
            return CurrentSnapshotRecipeBatchResult(candidates=self.candidates, evaluations=tuple(evaluations), trajectory_frontier=self.trajectory_frontier)
        if not batch_assessment.proved:
            reason = batch_assessment.reason
            for index in batched_indices:
                evaluations[index] = self.unproved_evaluation(index, reason)
            return CurrentSnapshotRecipeBatchResult(candidates=self.candidates, evaluations=tuple(evaluations), trajectory_frontier=self.trajectory_frontier)
        admitted_by_operations: dict[tuple[RefactorRecipeOperation, ...], RefactorRecipe] = {}
        for index in batched_indices:
            evaluations[index] = self.current_snapshot_batch_candidate_evaluation(index)
            admitted_recipe = evaluations[index].required_recipe
            admitted_by_operations.setdefault(admitted_recipe.operations, admitted_recipe)
        admitted_index_set = frozenset(batched_indices)
        for index, evaluation in enumerate(evaluations):
            if index in admitted_index_set or not isinstance(evaluation, ConflictingTrajectoryBranchEvaluation):
                continue
            if (covering_recipe := admitted_by_operations.get(evaluation.required_recipe.operations)) is not None:
                evaluations[index] = CoveredRecipeEvaluation(rejection_reason=f'covered by identical recipe {covering_recipe.recipe_id}', evaluation_declaration_type=evaluation.required_executable_declaration_type)
        return CurrentSnapshotRecipeBatchResult(candidates=self.candidates, evaluations=tuple(evaluations), trajectory_frontier=self.trajectory_frontier)

    def unproved_reason(self, assessments: tuple[FindingRecipeCandidatePairAssessment, ...]) -> str:
        return 'unproved pair compatibility: ' + '; '.join((assessment.reason for assessment in assessments))

    def simulate_recipe_set(self, candidate_indices: tuple[int, ...]) -> FindingRecipeSetSimulation:
        if (cached_simulation := self.recipe_set_simulation_cache.get(candidate_indices)) is not None:
            return cached_simulation
        simulation = self._simulate_recipe_set(candidate_indices)
        self.recipe_set_simulation_cache[candidate_indices] = simulation
        return simulation

    def _simulate_recipe_set(self, candidate_indices: tuple[int, ...]) -> FindingRecipeSetSimulation:

        def _fail(disposition: FindingRecipeSetDisposition, reason: str, indices: tuple[int, ...]=candidate_indices) -> FindingRecipeSetSimulation:
            return FindingRecipeSetSimulation(FindingRecipeSetAssessment(candidate_indices=indices, disposition=disposition, reason=reason))
        if not candidate_indices:
            return _fail(FindingRecipeSetDisposition.EMPTY_BATCH, 'the candidate batch is empty', ())
        if self.source_snapshot is None:
            return _fail(FindingRecipeSetDisposition.UNPROVED, 'recipe-set simulation requires a source snapshot')
        conflict_disp = FindingRecipeSetDisposition.CONFLICTING if len(candidate_indices) > 1 else FindingRecipeSetDisposition.UNPROVED
        recipes = tuple((self.candidates[index].record.evaluation.required_recipe for index in candidate_indices))
        try:
            simulation = CodemodPlanDocument(recipes=recipes).simulate(self.source_snapshot)
            simulation.preflight_report.require_clean()
        except (PhysicalSourceEditConflictError, PlannedRewriteConflictError) as error:
            return _fail(conflict_disp, f'recipe set has conflicting source edits: {error}')
        except Exception as error:
            return _fail(FindingRecipeSetDisposition.UNPROVED, f'recipe set cannot be simulated ({type(error).__name__}): {error}')
        if not simulation.is_clean:
            return _fail(FindingRecipeSetDisposition.UNPROVED, f'recipe set violates {simulation.architecture_guard_report.violation_count} architecture guard(s)')
        if (new_cycles := simulation.required_after_snapshot.module_import_graph.newly_introduced_cycles_for_files(self.source_snapshot.module_import_graph, changed_file_paths=simulation.simulation.rewritten_sources)):
            return _fail(conflict_disp, 'recipe set closes a top-level import cycle: ' + ' -> '.join(new_cycles[0].cycle))
        if len(candidate_indices) == 1:
            evidence_paths = tuple((Path(item.file_path) for item in self.candidates[candidate_indices[0]].record.finding.evidence if item.file_path))
            if evidence_paths and all((PythonSourcePathPolicy.is_test_path(path) for path in evidence_paths)) and (mutated_prod := tuple((fp for fp in simulation.simulation.changed_file_paths if not PythonSourcePathPolicy.is_test_path(Path(fp))))):
                return _fail(FindingRecipeSetDisposition.UNPROVED, f"test-module finding refuses to modify production module(s): {', '.join(mutated_prod)}")
        return FindingRecipeSetSimulation(assessment=FindingRecipeSetAssessment.from_clean_document_simulation(candidate_indices, simulation), document_simulation=simulation)

    def unproved_evaluation(self, index: int, reason: str) -> UnprovedRecipePlanEvaluation:
        return UnprovedRecipePlanEvaluation(executable_recipe=(evaluation := self.candidates[index].record.evaluation).required_recipe, evaluation_declaration_type=evaluation.required_executable_declaration_type, reason=reason)

    def conflicting_branch_evaluation(self, index: int, evidence: CurrentSnapshotRecipeConflictEvidence) -> ConflictingTrajectoryBranchEvaluation:
        return ConflictingTrajectoryBranchEvaluation(executable_recipe=(evaluation := self.candidates[index].record.evaluation).required_recipe, evaluation_declaration_type=evaluation.required_executable_declaration_type, evidence=evidence)

    def current_snapshot_batch_candidate_evaluation(self, index: int) -> ExecutableRecipeEvaluation:
        return CurrentSnapshotBatchCandidateEvaluation(executable_recipe=(evaluation := self.candidates[index].record.evaluation).required_recipe, evaluation_declaration_type=evaluation.required_executable_declaration_type)

    def conflict_evidence(self, component: tuple[int, ...], assessments: tuple[FindingRecipeCandidatePairAssessment, ...]) -> CurrentSnapshotRecipeConflictEvidence:
        return CurrentSnapshotRecipeConflictEvidence(component_candidate_indices=component, component_finding_ids=tuple((self.candidates[index].finding_id for index in component)), candidate_assessments=tuple((self.candidate_simulations[index].assessment for index in component)), pair_assessments=assessments)

@ScanCache.scope()
def codemod_plan_from_findings(findings: Iterable[RefactorFinding], *, detector_ids: Iterable[str]=(), frontier_budget: FindingRecipeFrontierBudget | None=None, selector_context: CodemodSelectorContext | None=None) -> FindingRecipePlan:
    return FindingRecipePlanBuilder(findings=tuple(findings), detector_ids=frozenset(detector_ids), frontier_budget=frontier_budget if frontier_budget is not None else FindingRecipeFrontierBudget()).plan(selector_context=selector_context)

def format_codemod_unified_diff(simulation: CodemodSimulationReport, source_by_path: Mapping[str, str], *, fromfile_prefix: str='a/', tofile_prefix: str='b/') -> str:
    diff_lines: list[str] = []
    original_by_path = {**source_by_path, **simulation.text_file_sources_before}
    for file_path in simulation.changed_file_paths:
        original_source = original_by_path.get(file_path, '')
        rewritten_source = simulation.rewritten_source(file_path)
        diff_lines.extend(difflib.unified_diff(original_source.splitlines(keepends=True), (rewritten_source or '').splitlines(keepends=True), fromfile=diff_path_prefix_authority_path((fromfile_prefix), file_path), tofile='/dev/null' if rewritten_source is None else diff_path_prefix_authority_path((tofile_prefix), file_path)))
    return ''.join(diff_lines)

def apply_codemod_simulation(simulation: CodemodSimulationReport, *, encoding: str='utf-8') -> tuple[str, ...]:
    return codemod_simulation_writer_apply(_f_simulation=simulation, _f_encoding=encoding)

@dataclass(frozen=True)
class CommittedCodemodSource:
    target_path: Path
    backup_path: Path | None

    def rollback(self) -> None:
        if self.backup_path is None:
            self.target_path.unlink(missing_ok=True)
            return
        os.replace(self.backup_path, self.target_path)

    def unlink_backup(self):
        if self.backup_path is not None:
            self.backup_path.unlink(missing_ok=True)

def codemod_simulation_writer_apply(*, _f_simulation: CodemodSimulationReport, _f_encoding: str) -> tuple[str, ...]:
    ExecutionCancelled.require_live_caller(action='codemod writeback')
    _f_simulation.require_current_sources(encoding=_f_encoding)
    staged_paths = codemod_simulation_writer_stage_sources(_f_simulation=_f_simulation, _f_encoding=_f_encoding)
    committed_sources: list[CommittedCodemodSource] = []
    try:
        ExecutionCancelled.require_live_caller(action='codemod writeback')
        _f_simulation.require_current_sources(encoding=_f_encoding)
        for file_path in _f_simulation.changed_file_paths:
            revision = _f_simulation.base_revision_by_file_path[file_path]
            committed_sources.append(codemod_simulation_writer_commit_deletion(revision, _f_simulation=_f_simulation, _f_encoding=_f_encoding) if file_path in _f_simulation.removed_file_paths else codemod_simulation_writer_commit_source(revision, staged_paths[file_path], _f_simulation=_f_simulation, _f_encoding=_f_encoding))
    except BaseException:
        for committed_source in reversed(committed_sources):
            committed_source.rollback()
        raise
    finally:
        for staged_path in staged_paths.values():
            staged_path.unlink(missing_ok=True)
    for committed_source in committed_sources:
        committed_source.unlink_backup()
    return _f_simulation.changed_file_paths

def codemod_simulation_writer_stage_sources(*, _f_simulation: CodemodSimulationReport, _f_encoding: str) -> Mapping[str, Path]:
    staged_paths: dict[str, Path] = {}
    try:
        for file_path, source in _f_simulation.written_sources.items():
            target_path = Path(file_path)
            target_path.parent.mkdir(parents=True, exist_ok=True)
            file_descriptor, staged_path_value = tempfile.mkstemp(prefix=f'.{target_path.name}.nra-stage-', dir=target_path.parent, text=True)
            staged_path = Path(staged_path_value)
            try:
                with os.fdopen(file_descriptor, 'w', encoding=_f_encoding, newline='') as staged_file:
                    staged_file.write(source)
                    staged_file.flush()
                    os.fsync(staged_file.fileno())
                staged_path.chmod(stat.S_IMODE(target_path.stat().st_mode) if target_path.exists() else 420)
            except BaseException:
                staged_path.unlink(missing_ok=True)
                raise
            staged_paths[file_path] = staged_path
    except BaseException:
        for staged_path in staged_paths.values():
            staged_path.unlink(missing_ok=True)
        raise
    return staged_paths

def codemod_simulation_writer_commit_source(revision: CodemodSourceRevision, staged_path: Path, *, _f_simulation: CodemodSimulationReport, _f_encoding: str) -> CommittedCodemodSource:
    target_path = Path(revision.file_path)
    if revision.source_hash is None:
        os.link(staged_path, target_path)
        staged_path.unlink()
        return CommittedCodemodSource(target_path, None)
    backup_path = codemod_simulation_writer_reserve_backup_path(target_path)
    os.replace(target_path, backup_path)
    try:
        revision.require_path_state(backup_path, encoding=_f_encoding)
        os.replace(staged_path, target_path)
    except BaseException:
        os.replace(backup_path, target_path)
        raise
    return CommittedCodemodSource(target_path, backup_path)

def codemod_simulation_writer_commit_deletion(revision: CodemodSourceRevision, *, _f_simulation: CodemodSimulationReport, _f_encoding: str) -> CommittedCodemodSource:
    target_path = Path(revision.file_path)
    backup_path = codemod_simulation_writer_reserve_backup_path(target_path)
    os.replace(target_path, backup_path)
    try:
        revision.require_path_state(backup_path, encoding=_f_encoding)
    except BaseException:
        os.replace(backup_path, target_path)
        raise
    return CommittedCodemodSource(target_path, backup_path)

def codemod_simulation_writer_reserve_backup_path(target_path: Path) -> Path:
    file_descriptor, backup_path_value = tempfile.mkstemp(prefix=f'.{target_path.name}.nra-backup-', dir=target_path.parent)
    os.close(file_descriptor)
    backup_path = Path(backup_path_value)
    backup_path.unlink()
    return backup_path

def diff_path_prefix_authority_path(self: str, file_path):
    return file_path if not self else f"{self}{file_path.removeprefix('/')}"

def _resolved_rewrite_span(lines: list[str], resolved_rewrite: ResolvedSourceRewrite) -> tuple[int, int]:
    target = resolved_rewrite.target
    start_index = target.line - 1
    end_index = target.end_line
    if not lines and (target.node_kind.is_module and target.line == 1 and (target.end_line == 1)):
        start_index = 0
        end_index = 0
    if start_index < 0 or end_index > len(lines):
        raise ValueError(f'Target {target.target_id!r} span is outside source')
    return (start_index, end_index)

@dataclass(frozen=True)
class SourceRewriteSimulationAuthority:
    source_index: SourceIndex
    sources_by_file_path: Mapping[str, str]
    backend: CodemodBackend
    known_hashes: Mapping[str, str] | None = None

    def _resolve_and_group_rewrites(self, rewrites: Iterable[PlannedSourceRewrite]) -> dict[str, list[ResolvedSourceRewrite]]:
        resolved = PlannedRewriteSelectionAuthority(self.source_index).resolved_rewrites(rewrites)
        grouped: dict[str, list[ResolvedSourceRewrite]] = {}
        for item in resolved:
            if (file_path := item.target.file_path) not in self.sources_by_file_path:
                raise KeyError(f'Missing source text for {file_path!r}')
            for contributor in item.rewrite.contributors:
                contributor.require_source(self.sources_by_file_path)
            grouped.setdefault(file_path, []).append(item)
        return grouped

    def _validate_rewritten_sources(self, rewritten_paths: tuple[str, ...], changed_sources: Mapping[str, str]) -> None:
        for file_path in rewritten_paths:
            self.backend.validate_source(changed_sources[file_path], file_path)
        validate_rewritten_lexical_scopes_batch(tuple(((file_path, self.sources_by_file_path[file_path], changed_sources[file_path]) for file_path in rewritten_paths)))

    def apply_rewrites(self, rewrites: Iterable[PlannedSourceRewrite]) -> dict[str, str]:
        grouped = self._resolve_and_group_rewrites(rewrites)
        rewritten_paths = tuple(sorted(grouped))
        changed_sources: dict[str, str] = {}
        for file_path in rewritten_paths:
            lines = self.sources_by_file_path[file_path].splitlines(keepends=True)
            for resolved_rewrite in sorted(grouped[file_path], key=lambda item: (item.target.line, item.target.end_line), reverse=True):
                start_index, end_index = _resolved_rewrite_span(lines, resolved_rewrite)
                lines[start_index:end_index] = resolved_rewrite.rewrite.replacement_source.splitlines(keepends=True)
            changed_sources[file_path] = ''.join(lines)
        for file_path in rewritten_paths:
            self.backend.validate_source(changed_sources[file_path], file_path)
        return changed_sources

    def validate_rewrites(self, rewrites: Iterable[PlannedSourceRewrite]) -> dict[str, str]:
        grouped = self._resolve_and_group_rewrites(rewrites)
        rewritten_paths = tuple(sorted(grouped))
        changed_sources: dict[str, str] = {}
        for file_path in rewritten_paths:
            lines = self.sources_by_file_path[file_path].splitlines(keepends=True)
            for resolved_rewrite in sorted(grouped[file_path], key=lambda item: (item.target.line, item.target.end_line), reverse=True):
                start_index, end_index = _resolved_rewrite_span(lines, resolved_rewrite)
                lines[start_index:end_index] = resolved_rewrite.rewrite.replacement_source.splitlines(keepends=True)
            changed_sources[file_path] = ''.join(lines)
        self._validate_rewritten_sources(rewritten_paths, changed_sources)
        return changed_sources

    @ScanCache.scope()
    def simulate(self, rewrites: Iterable[PlannedSourceRewrite]) -> CodemodSimulationReport:
        grouped = self._resolve_and_group_rewrites(rewrites)
        simulated: list[SimulatedSourceRewrite] = []
        rewritten_paths = tuple(sorted(grouped))
        changed_sources: dict[str, str] = {}
        for file_path in rewritten_paths:
            lines = self.sources_by_file_path[file_path].splitlines(keepends=True)
            simulated.extend((self.apply_resolved_rewrite(lines, resolved_rewrite) for resolved_rewrite in sorted(grouped[file_path], key=lambda item: (item.target.line, item.target.end_line), reverse=True)))
            changed_sources[file_path] = ''.join(lines)
        self._validate_rewritten_sources(rewritten_paths, changed_sources)
        return CodemodSimulationReport(rewrites=sorted_tuple(simulated, key=lambda item: (item.file_path, item.line, item.end_line, item.qualname)), rewritten_sources=changed_sources, parse_validation=CodemodParseValidationReport(backend=self.backend, validated_file_paths=rewritten_paths, parse_valid=True), base_revisions=CodemodSourceRevision.capture(self.sources_by_file_path, known_hashes=self.known_hashes))

    def apply_resolved_rewrite(self, lines: list[str], resolved_rewrite: ResolvedSourceRewrite) -> SimulatedSourceRewrite:
        rewrite = resolved_rewrite.rewrite
        target = resolved_rewrite.target
        start_index, end_index = _resolved_rewrite_span(lines, resolved_rewrite)
        original_source = ''.join(lines[start_index:end_index])
        replacement_lines = rewrite.replacement_source.splitlines(keepends=True)
        lines[start_index:end_index] = replacement_lines
        return SimulatedSourceRewrite(target_id=target.target_id, file_path=target.file_path, qualname=target.qualname, line=target.line, end_line=target.end_line, original_source=original_source, replacement_source=''.join(replacement_lines), rationale=rewrite.rationale, contributors=rewrite.contributors)

def simulate_planned_rewrites(source_index: SourceIndex, rewrites: Iterable[PlannedSourceRewrite], source_by_path: Mapping[str, str], *, backend: CodemodBackend | None=None, known_hashes: Mapping[str, str] | None=None) -> CodemodSimulationReport:
    return SourceRewriteSimulationAuthority(source_index=source_index, sources_by_file_path=source_by_path, backend=backend or CodemodBackend.AST_SPAN, known_hashes=known_hashes).simulate(rewrites)

def validate_planned_rewrites(source_index: SourceIndex, rewrites: Iterable[PlannedSourceRewrite], source_by_path: Mapping[str, str], *, backend: CodemodBackend | None=None) -> dict[str, str]:
    return SourceRewriteSimulationAuthority(source_index=source_index, sources_by_file_path=source_by_path, backend=backend or CodemodBackend.AST_SPAN).validate_rewrites(rewrites)
