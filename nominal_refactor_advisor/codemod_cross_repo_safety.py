"""Cross-repo and entry-point consumer safety for codemod plans.

Single-repository codemods can otherwise delete, collapse, rename, or relocate
exported symbols, class members, or entry-point bases that a sibling or
installed downstream repository still imports or plugs into (for example
`agent-comms` -> `batrachian-toad` for `Accumulates` and `WriterOwnedStore`).

Before writing or admitting a rewrite wave, check whether the batch removes any
public top-level symbol, public class member, or declared `entry_point_group`
from touched non-test modules. When nothing leaves the public surface, return
immediately with zero filesystem scanning. Otherwise discover linked sibling,
workspace, and venv-installed consumer repositories, skip any consumer already
covered in the codemod snapshot (for example via `--with <sibling>`), and
report every uncovered consumer reference or entry-point target.
"""

from __future__ import annotations

import ast
import importlib.metadata as importlib_metadata
import json
import re
import tomllib
from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from functools import cache, lru_cache, singledispatch
from pathlib import Path
from urllib.parse import unquote, urlparse

from nominal_refactor_advisor.ast_tools import ParsedModule
from nominal_refactor_advisor.cache_checkout import lexical_absolute_path
from nominal_refactor_advisor.codemod_preflight import (
    CodemodOperationPreflightError,
    CodemodOperationPreflightReport,
)
from nominal_refactor_advisor.codemod_semantics import CodemodPreflightStatus
from nominal_refactor_advisor.json_reports import DataclassJsonReport
from nominal_refactor_advisor.needed_input import NeededInput
from nominal_refactor_advisor.runtime_dependency_sources import distribution_name
from nominal_refactor_advisor.scan_cache import ScanCache
from nominal_refactor_advisor.source_identity import ModuleNameSite

_REQ_NAME_RE = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)")
_MAX_SIBLING_PARENT_ENTRIES = 64
_MAX_REPORTED_REFERENCES = 12
_GENERIC_ENTRY_POINT_GROUPS: frozenset[str] = frozenset(
    {
        "console_scripts",
        "gui_scripts",
    }
)
_SKIPPED_CONSUMER_DIRS: frozenset[str] = frozenset(
    {
        "__pycache__",
        "build",
        "dist",
        "docs",
        "node_modules",
        "test",
        "tests",
        "venv",
    }
)


def _requirement_name(spec: str) -> str | None:
    match = _REQ_NAME_RE.match(spec)
    if match is None:
        return None
    return distribution_name(match.group(1))


def _is_test_path(file_path: str | Path) -> bool:
    path = Path(file_path)
    if any(part in {"test", "tests"} for part in path.parts):
        return True
    stem = path.stem
    return stem.startswith("test_") or stem.endswith("_test")


def _is_skipped_consumer_name(name: str) -> bool:
    if name in _SKIPPED_CONSUMER_DIRS:
        return True
    return name.startswith(".") or name.endswith(".egg-info")


@singledispatch
def _nonempty_str(value: object) -> str | None:
    del value
    return None


@_nonempty_str.register
def _nonempty_str_from_str(value: str) -> str | None:
    stripped = value.strip()
    return stripped or None


@singledispatch
def _as_mapping(value: object) -> Mapping[str, object]:
    del value
    return {}


@_as_mapping.register
def _as_mapping_from_dict(value: dict) -> Mapping[str, object]:
    return value


def _toml_table(data: Mapping[str, object], *path: str) -> Mapping[str, object]:
    current: Mapping[str, object] = data
    for key in path:
        current = _as_mapping(current.get(key))
        if not current:
            return {}
    return current


@singledispatch
def _str_sequence(value: object) -> tuple[str, ...]:
    del value
    return ()


@_str_sequence.register
def _str_sequence_from_list(value: list) -> tuple[str, ...]:
    return tuple(text for item in value if (text := _nonempty_str(item)) is not None)


def _load_pyproject(pyproject_path: Path) -> Mapping[str, object]:
    try:
        return _as_mapping(tomllib.loads(pyproject_path.read_text(encoding="utf-8")))
    except (OSError, tomllib.TOMLDecodeError):
        return {}


def _project_name_from_pyproject(data: Mapping[str, object]) -> str | None:
    raw = _nonempty_str(_toml_table(data, "project").get("name"))
    return distribution_name(raw) if raw is not None else None


def _entry_points_from_pyproject(
    data: Mapping[str, object],
) -> tuple[tuple[str, str, str], ...]:
    entries: list[tuple[str, str, str]] = []
    for section, group in (("scripts", "console_scripts"), ("gui-scripts", "gui_scripts")):
        for ep_name, ep_value in _toml_table(data, "project", section).items():
            name_str = _nonempty_str(ep_name)
            val_str = _nonempty_str(ep_value)
            if name_str is not None and val_str is not None:
                entries.append((group, name_str, val_str))
    for group, raw_mapping in _toml_table(data, "project", "entry-points").items():
        group_str = _nonempty_str(group)
        if group_str is None:
            continue
        for ep_name, ep_value in _as_mapping(raw_mapping).items():
            name_str = _nonempty_str(ep_name)
            val_str = _nonempty_str(ep_value)
            if name_str is not None and val_str is not None:
                entries.append((group_str, name_str, val_str))
    return tuple(entries)


def _declared_dependencies_from_pyproject(data: Mapping[str, object]) -> frozenset[str]:
    deps: set[str] = set()

    def _add_spec_list(values: object) -> None:
        for item in _str_sequence(values):
            name = _requirement_name(item)
            if name is not None:
                deps.add(name)

    _add_spec_list(_toml_table(data, "project").get("dependencies"))
    for group_deps in _toml_table(data, "project", "optional-dependencies").values():
        _add_spec_list(group_deps)
    for group_deps in _toml_table(data, "dependency-groups").values():
        _add_spec_list(group_deps)
    for table_path in (("tool", "uv", "sources"), ("tool", "poetry", "dependencies")):
        for key in _toml_table(data, *table_path):
            key_str = _nonempty_str(key)
            if key_str is not None:
                deps.add(distribution_name(key_str))
    return frozenset(deps)


def _enclosing_repo_root(path: Path) -> Path | None:
    cursor = lexical_absolute_path(path)
    if cursor.is_file() or cursor.suffix == ".py":
        cursor = cursor.parent
    for candidate in (cursor, *cursor.parents):
        if (candidate / "pyproject.toml").is_file() or (candidate / ".git").exists():
            return candidate
    return None


def _git_main_checkout_root(repo_root: Path) -> Path:
    git_marker = repo_root / ".git"
    if not git_marker.is_file():
        return repo_root
    try:
        first_line = git_marker.read_text(encoding="utf-8").splitlines()[0].strip()
    except (OSError, IndexError):
        return repo_root
    if not first_line.startswith("gitdir:"):
        return repo_root
    raw_gitdir = first_line.partition(":")[2].strip()
    gitdir = Path(raw_gitdir)
    gitdir = gitdir.resolve() if gitdir.is_absolute() else (repo_root / gitdir).resolve()
    if gitdir.parent.name == "worktrees" and gitdir.parent.parent.name == ".git":
        return gitdir.parent.parent.parent
    return repo_root


def _source_roots_for_checkout(checkout_root: Path) -> tuple[Path, ...]:
    src_dir = checkout_root / "src"
    if src_dir.is_dir():
        roots = [src_dir]
        for extra in ("tools", "scripts", "stack"):
            candidate = checkout_root / extra
            if candidate.is_dir():
                roots.append(candidate)
        return tuple(roots)
    return (checkout_root,)


def _is_scannable_python_file(entry: Path, seen: set[Path]) -> bool:
    if entry.suffix != ".py" or entry in seen:
        return False
    return not _is_test_path(entry)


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
                if _is_skipped_consumer_name(entry.name):
                    continue
                if entry.is_dir():
                    if entry != root and (entry / ".git").exists():
                        continue
                    stack.append(entry)
                elif entry.is_file() and _is_scannable_python_file(entry, seen):
                    seen.add(entry)
                    yield entry


@dataclass(frozen=True)
class CrossRepoConsumerReference(ModuleNameSite, DataclassJsonReport):
    """One uncovered external reference or entry point broken by removing a public symbol/member."""

    consumer_repo: str
    reason: str
    with_hint: str

    def format_reference(self) -> str:
        location = f"{self.file_path}:{self.lineno}" if self.lineno > 0 else self.file_path
        return f"[{self.consumer_repo}] {location} ({self.reason})"


@dataclass(frozen=True)
class CrossRepoConsumers(DataclassJsonReport):
    """Uncovered cross-repository or entry-point references broken by a batch."""

    references: tuple[CrossRepoConsumerReference, ...]


@dataclass(frozen=True)
class SiblingConsumerRepository(ABC):
    """One external consumer repository linked by workspace, sibling checkout, or local venv."""

    project_name: str
    display_name: str
    repo_root: Path
    source_roots: tuple[Path, ...]
    entry_points: tuple[tuple[str, str, str], ...]
    top_packages: frozenset[str]
    with_hint: str

    @abstractmethod
    def preferred_over(
        self,
        existing: SiblingConsumerRepository,
    ) -> SiblingConsumerRepository: ...

    @property
    @abstractmethod
    def entry_point_location(self) -> str: ...

    @abstractmethod
    def is_covered(
        self,
        covered_project_names: frozenset[str],
        covered_repos: frozenset[Path],
        covered_top_packages: frozenset[str],
    ) -> bool: ...

    def build_reference(
        self,
        *,
        module: str,
        name: str,
        file_path: str,
        lineno: int,
        reason: str,
    ) -> CrossRepoConsumerReference:
        return CrossRepoConsumerReference(
            module=module,
            name=name,
            file_path=file_path,
            lineno=lineno,
            consumer_repo=self.display_name,
            reason=reason,
            with_hint=self.with_hint,
        )


@dataclass(frozen=True)
class CheckoutConsumerRepository(SiblingConsumerRepository):
    """A consumer repository located on disk as a local checkout or workspace member."""

    pyproject_location: str

    @classmethod
    def from_checkout(
        cls,
        checkout_root: Path,
        *,
        data: Mapping[str, object] | None = None,
        own_pyproject_only: bool = False,
    ) -> CheckoutConsumerRepository:
        resolved = lexical_absolute_path(checkout_root)
        pyproject_path = resolved / "pyproject.toml"
        parsed = data if data is not None else _load_pyproject(pyproject_path)
        project_name = _project_name_from_pyproject(parsed) or distribution_name(resolved.name)
        source_roots = () if own_pyproject_only else _source_roots_for_checkout(resolved)
        with_target = "" if own_pyproject_only else str(source_roots[0] if source_roots else resolved)
        display = f"{project_name} pyproject.toml" if own_pyproject_only else project_name
        return cls(
            project_name=project_name,
            display_name=display,
            repo_root=resolved,
            source_roots=source_roots,
            entry_points=_entry_points_from_pyproject(parsed),
            top_packages=frozenset() if own_pyproject_only else _top_packages_for_checkout(source_roots),
            with_hint=with_target,
            pyproject_location=str(pyproject_path),
        )

    def preferred_over(
        self,
        existing: SiblingConsumerRepository,
    ) -> SiblingConsumerRepository:
        del existing
        return self

    @property
    def entry_point_location(self) -> str:
        return self.pyproject_location

    def is_covered(
        self,
        covered_project_names: frozenset[str],
        covered_repos: frozenset[Path],
        covered_top_packages: frozenset[str],
    ) -> bool:
        del covered_top_packages
        if self.project_name in covered_project_names:
            return True
        return any(
            self.repo_root == covered
            or self.repo_root.is_relative_to(covered)
            or covered.is_relative_to(self.repo_root)
            for covered in covered_repos
        )


@dataclass(frozen=True)
class InstalledConsumerRepository(SiblingConsumerRepository):
    """A reverse-dependent distribution installed in a local `.venv/lib/python*/site-packages`."""

    def preferred_over(
        self,
        existing: SiblingConsumerRepository,
    ) -> SiblingConsumerRepository:
        return existing

    @property
    def entry_point_location(self) -> str:
        return f"{self.project_name} entry-points"

    def is_covered(
        self,
        covered_project_names: frozenset[str],
        covered_repos: frozenset[Path],
        covered_top_packages: frozenset[str],
    ) -> bool:
        del covered_repos
        if self.project_name in covered_project_names:
            return True
        return bool(self.top_packages) and self.top_packages.issubset(covered_top_packages)


def _top_packages_for_checkout(source_roots: tuple[Path, ...]) -> frozenset[str]:
    packages: set[str] = set()
    for root in source_roots:
        if not root.is_dir():
            continue
        try:
            entries = tuple(root.iterdir())
        except OSError:
            continue
        for entry in entries:
            name = entry.name
            if _is_skipped_consumer_name(name) or not name.isidentifier():
                continue
            if entry.is_dir() and (entry / "__init__.py").is_file():
                packages.add(name)
    return frozenset(packages)


def _explicit_consumer_paths(repo_root: Path, data: Mapping[str, object]) -> tuple[Path, ...]:
    paths: list[Path] = []
    nra_cfg = _toml_table(data, "tool", "nominal-refactor-advisor")
    for key in ("consumer-repos", "consumer_repos"):
        for item in _str_sequence(nra_cfg.get(key)):
            candidate = lexical_absolute_path(repo_root / item)
            if candidate.is_dir():
                paths.append(candidate)
    for pattern in _str_sequence(_toml_table(data, "tool", "uv", "workspace").get("members")):
        for matched in sorted(repo_root.glob(pattern)):
            if matched.is_dir():
                paths.append(lexical_absolute_path(matched))
    return tuple(dict.fromkeys(paths))


def _local_editable_checkout_from_dist(dist: importlib_metadata.Distribution) -> Path | None:
    raw = dist.read_text("direct_url.json")
    if not raw:
        return None
    try:
        payload = _as_mapping(json.loads(raw))
    except ValueError:
        return None
    url = _nonempty_str(payload.get("url"))
    if url is None or not url.startswith("file://"):
        return None
    candidate = Path(unquote(urlparse(url).path))
    if not candidate.is_dir():
        return None
    return lexical_absolute_path(candidate)


def _installed_dist_source_roots(
    dist: importlib_metadata.Distribution,
    site_packages: Path,
) -> tuple[tuple[Path, ...], frozenset[str]]:
    top_names: list[str] = []
    top_level_txt = dist.read_text("top_level.txt")
    if top_level_txt:
        top_names.extend(
            line.strip()
            for line in top_level_txt.splitlines()
            if line.strip() and not line.strip().startswith("#")
        )
    if not top_names and dist.files:
        for file_entry in dist.files:
            parts = file_entry.parts
            if not parts:
                continue
            head = parts[0]
            if head.endswith((".dist-info", ".data")) or head.startswith("_"):
                continue
            if len(parts) > 1 and head.isidentifier():
                top_names.append(head)
            elif len(parts) == 1 and head.endswith(".py"):
                top_names.append(head[:-3])
    roots: list[Path] = []
    packages: set[str] = set()
    for name in dict.fromkeys(top_names):
        pkg_dir = site_packages / name
        if pkg_dir.is_dir():
            roots.append(pkg_dir)
            packages.add(name)
            continue
        mod_file = site_packages / f"{name}.py"
        if mod_file.is_file():
            roots.append(mod_file)
            packages.add(name)
    return tuple(roots), frozenset(packages)


def _site_packages_dirs_for_repo(repo_root: Path, main_root: Path) -> tuple[Path, ...]:
    candidates: list[Path] = []
    for base in dict.fromkeys((repo_root, main_root)):
        for venv_dir in (base / ".venv", base / "stack" / ".venv"):
            lib_dir = venv_dir / "lib"
            if not lib_dir.is_dir():
                continue
            try:
                py_dirs = sorted(lib_dir.glob("python*/site-packages"))
            except OSError:
                continue
            for sp in py_dirs:
                if sp.is_dir():
                    candidates.append(sp)
    return tuple(dict.fromkeys(candidates))


def _dir_mtime_ns(path: Path) -> int:
    try:
        return path.stat().st_mtime_ns
    except OSError:
        return 0


@lru_cache(maxsize=64)
def _cached_discover_sibling_consumers(
    repo_root_str: str,
    pyproject_mtime_ns: int,
    parent_mtime_ns: int,
    main_parent_mtime_ns: int,
) -> tuple[SiblingConsumerRepository, ...]:
    del pyproject_mtime_ns, parent_mtime_ns, main_parent_mtime_ns
    repo_root = Path(repo_root_str)
    main_root = _git_main_checkout_root(repo_root)
    own_data = _load_pyproject(repo_root / "pyproject.toml")
    own_name = _project_name_from_pyproject(own_data)
    own_ep_groups = frozenset(
        group
        for group, _, _ in _entry_points_from_pyproject(own_data)
        if group not in _GENERIC_ENTRY_POINT_GROUPS
    )
    by_project: dict[str, SiblingConsumerRepository] = {}

    def _register(consumer: SiblingConsumerRepository) -> None:
        if own_name is not None and consumer.project_name == own_name:
            return
        if consumer.repo_root in {repo_root, main_root}:
            return
        existing = by_project.get(consumer.project_name)
        by_project[consumer.project_name] = (
            consumer if existing is None else consumer.preferred_over(existing)
        )

    for explicit_root in _explicit_consumer_paths(repo_root, own_data):
        _register(CheckoutConsumerRepository.from_checkout(explicit_root))
    parent_data = _load_pyproject(repo_root.parent / "pyproject.toml")
    for member_root in _explicit_consumer_paths(repo_root.parent, parent_data):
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
                if not child.is_dir() or child.name.startswith("."):
                    continue
                resolved_child = lexical_absolute_path(child)
                if resolved_child in {repo_root, main_root}:
                    continue
                child_data = _load_pyproject(resolved_child / "pyproject.toml")
                if not child_data:
                    continue
                child_deps = _declared_dependencies_from_pyproject(child_data)
                child_ep_groups = frozenset(
                    group
                    for group, _, _ in _entry_points_from_pyproject(child_data)
                    if group not in _GENERIC_ENTRY_POINT_GROUPS
                )
                if own_name in child_deps or not own_ep_groups.isdisjoint(child_ep_groups):
                    _register(
                        CheckoutConsumerRepository.from_checkout(resolved_child, data=child_data)
                    )

        for site_packages in _site_packages_dirs_for_repo(repo_root, main_root):
            try:
                dists = tuple(importlib_metadata.distributions(path=[str(site_packages)]))
            except OSError:
                continue
            for dist in dists:
                raw_name = dist.metadata.get("Name")
                if not raw_name:
                    continue
                dist_name = distribution_name(raw_name)
                if dist_name == own_name:
                    continue
                reqs = dist.requires or ()
                depends_on_own = any(_requirement_name(spec) == own_name for spec in reqs)
                dist_eps = tuple((ep.group, ep.name, ep.value) for ep in dist.entry_points)
                shares_ep_group = any(group in own_ep_groups for group, _, _ in dist_eps)
                if not depends_on_own and not shares_ep_group:
                    continue
                editable_root = _local_editable_checkout_from_dist(dist)
                if editable_root is not None:
                    _register(CheckoutConsumerRepository.from_checkout(editable_root))
                    continue
                if dist_name in by_project:
                    continue
                dist_roots, top_packages = _installed_dist_source_roots(dist, site_packages)
                if not dist_roots and not dist_eps:
                    continue
                _register(
                    InstalledConsumerRepository(
                        project_name=dist_name,
                        display_name=f"{dist_name} (installed in {site_packages.parent.parent.parent.name})",
                        repo_root=site_packages,
                        source_roots=dist_roots,
                        entry_points=dist_eps,
                        top_packages=top_packages,
                        with_hint=f"<path-to-{dist_name}-checkout>",
                    )
                )

    return tuple(sorted(by_project.values(), key=lambda c: c.project_name))


def discover_sibling_consumer_repositories(
    repo_root: Path,
) -> tuple[SiblingConsumerRepository, ...]:
    """Discover sibling checkouts, workspace members, and local-venv reverse dependents."""
    resolved = lexical_absolute_path(repo_root)
    main_root = _git_main_checkout_root(resolved)
    return _cached_discover_sibling_consumers(
        str(resolved),
        _dir_mtime_ns(resolved / "pyproject.toml"),
        _dir_mtime_ns(resolved.parent),
        _dir_mtime_ns(main_root.parent),
    )


@singledispatch
def _ast_string_literal(node: object) -> str | None:
    del node
    return None


@_ast_string_literal.register
def _ast_string_literal_from_constant(node: ast.Constant) -> str | None:
    return _nonempty_str(node.value)


class _DirectNameCollector(ast.NodeVisitor):
    """Record simple `ast.Name.id` targets without descending into compound expressions."""

    def __init__(self) -> None:
        self.names: list[str] = []

    def visit_Name(self, node: ast.Name) -> None:
        self.names.append(node.id)

    def generic_visit(self, node: ast.AST) -> None:
        return None


def _direct_name_ids(nodes: Iterable[ast.expr]) -> tuple[str, ...]:
    collector = _DirectNameCollector()
    for node in nodes:
        collector.visit(node)
    return tuple(collector.names)


class _ClassHeaderBaseCollector(ast.NodeVisitor):
    """Collect bare base class identifiers from a `ClassDef.bases` list (`Base`, `pkg.Base`, `Base[T]`)."""

    def __init__(self) -> None:
        self.collected: set[str] = set()

    def visit_Subscript(self, node: ast.Subscript) -> None:
        self.visit(node.value)

    def visit_Name(self, node: ast.Name) -> None:
        self.collected.add(node.id)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        self.collected.add(node.attr)

    def generic_visit(self, node: ast.AST) -> None:
        return None

    def collect_bases(self, bases: Iterable[ast.expr]) -> frozenset[str]:
        for base in bases:
            self.visit(base)
        return frozenset(self.collected)


def _class_base_names(node: ast.ClassDef) -> frozenset[str]:
    return _ClassHeaderBaseCollector().collect_bases(node.bases)


class _DottedNameExtractor(ast.NodeVisitor):
    """Resolve `a.b.c` attribute chains; stops cleanly on non-dotted expressions."""

    def __init__(self) -> None:
        self.parts: list[str] = []
        self.valid: bool = True

    def visit_Name(self, node: ast.Name) -> None:
        self.parts.append(node.id)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        self.visit(node.value)
        if self.valid:
            self.parts.append(node.attr)

    def generic_visit(self, node: ast.AST) -> None:
        self.valid = False


def _is_private_symbol(name: str) -> bool:
    return name.startswith("_") and not (name.startswith("__") and name.endswith("__"))


def _repo_module_name(file_path: Path, source_roots: tuple[Path, ...]) -> str | None:
    resolved = lexical_absolute_path(file_path)
    for root in source_roots:
        resolved_root = lexical_absolute_path(root)
        if not resolved.is_relative_to(resolved_root):
            continue
        rel = resolved.relative_to(resolved_root)
        if rel.suffix != ".py":
            continue
        parts = list(rel.with_suffix("").parts)
        if parts and parts[-1] == "__init__":
            parts = parts[:-1]
        if parts:
            return ".".join(parts)
    return None


def _consumer_package_name(file_path: Path, source_roots: tuple[Path, ...]) -> str | None:
    mod_name = _repo_module_name(file_path, source_roots)
    if mod_name is None:
        return None
    if file_path.name == "__init__.py":
        return mod_name
    pkg, dot, _ = mod_name.rpartition(".")
    return pkg if dot else ""


def _resolve_relative_import(
    consumer_package: str,
    level: int,
    module: str | None,
) -> str | None:
    if level <= 0:
        return None
    parts = consumer_package.split(".") if consumer_package else []
    up = level - 1
    if up > len(parts):
        return None
    anchor = parts[: len(parts) - up]
    if module:
        anchor.extend(module.split("."))
    return ".".join(anchor) if anchor else None


def _dotted_expr_name(expr: ast.expr) -> str | None:
    extractor = _DottedNameExtractor()
    extractor.visit(expr)
    if not extractor.valid or not extractor.parts:
        return None
    return ".".join(extractor.parts)


class _ClassBodySurfaceVisitor(ast.NodeVisitor):
    """Collect public direct members and `entry_point_group` literals on one `ast.ClassDef`."""

    def __init__(self) -> None:
        self.members: set[str] = set()
        self.entry_point_groups: set[str] = set()

    def _record_def(self, name: str) -> None:
        if not name.startswith("_"):
            self.members.add(name)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._record_def(node.name)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._record_def(node.name)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._record_def(node.name)

    def visit_Assign(self, node: ast.Assign) -> None:
        names = _direct_name_ids(node.targets)
        for name in names:
            if not name.startswith("_"):
                self.members.add(name)
        if "entry_point_group" in names:
            val = _ast_string_literal(node.value)
            if val is not None:
                self.entry_point_groups.add(val)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        names = _direct_name_ids((node.target,))
        for name in names:
            if not name.startswith("_"):
                self.members.add(name)
        if "entry_point_group" in names:
            val = _ast_string_literal(node.value)
            if val is not None:
                self.entry_point_groups.add(val)

    def generic_visit(self, node: ast.AST) -> None:
        return None


class _ModuleTopLevelSurfaceVisitor(ast.NodeVisitor):
    """Collect public top-level symbols, class members, bases, and entry-point groups."""

    def __init__(self) -> None:
        self.symbols: set[str] = set()
        self.private_symbols: set[str] = set()
        self.class_members: dict[str, frozenset[str]] = {}
        self.class_bases: dict[str, frozenset[str]] = {}
        self.class_ep_groups: dict[str, frozenset[str]] = {}
        self.has_dynamic_exports: bool = False

    def _record_top_level_name(self, name: str) -> None:
        if not name.startswith("_"):
            self.symbols.add(name)
        elif _is_private_symbol(name):
            self.private_symbols.add(name)

    def _visit_func(self, name: str) -> None:
        if name == "__getattr__":
            self.has_dynamic_exports = True
        else:
            self._record_top_level_name(name)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_func(node.name)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_func(node.name)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        if node.name.startswith("_"):
            if _is_private_symbol(node.name):
                self.private_symbols.add(node.name)
            return
        self.symbols.add(node.name)
        body_visitor = _ClassBodySurfaceVisitor()
        for stmt in node.body:
            body_visitor.visit(stmt)
        for kw in node.keywords:
            if kw.arg == "entry_point_group":
                val = _ast_string_literal(kw.value)
                if val is not None:
                    body_visitor.entry_point_groups.add(val)
        self.class_members[node.name] = frozenset(body_visitor.members)
        self.class_bases[node.name] = _class_base_names(node)
        if body_visitor.entry_point_groups:
            self.class_ep_groups[node.name] = frozenset(body_visitor.entry_point_groups)

    def visit_Assign(self, node: ast.Assign) -> None:
        for name in _direct_name_ids(node.targets):
            self._record_top_level_name(name)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        for name in _direct_name_ids((node.target,)):
            self._record_top_level_name(name)

    def visit_TypeAlias(self, node: ast.TypeAlias) -> None:
        self._record_top_level_name(node.name.id)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        for alias in node.names:
            if alias.name == "*":
                self.has_dynamic_exports = True
                continue
            bound = alias.asname or alias.name
            self._record_top_level_name(bound)

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            bound = alias.asname or alias.name.split(".", 1)[0]
            self._record_top_level_name(bound)

    def generic_visit(self, node: ast.AST) -> None:
        return None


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
        """Keep only compact surface facts for this exact source in the invocation."""
        return cls.from_ast(ast.parse(source, filename=file_path))

    @staticmethod
    def member_union(
        surfaces: Iterable[_ModulePublicSurface],
    ) -> dict[str, set[str]]:
        """Index class members once rather than rescan modules for each child."""
        members_by_name: dict[str, set[str]] = {}
        for surface in surfaces:
            for name, members in surface.class_members.items():
                members_by_name.setdefault(name, set()).update(members)
        return members_by_name

    @classmethod
    def from_ast(cls, tree: ast.Module) -> _ModulePublicSurface:
        visitor = _ModuleTopLevelSurfaceVisitor()
        for stmt in tree.body:
            visitor.visit(stmt)

        inherited_ep_groups: dict[str, set[str]] = {
            name: set(groups) for name, groups in visitor.class_ep_groups.items()
        }
        changed = True
        while changed:
            changed = False
            for cls_name, bases in visitor.class_bases.items():
                for base_name in bases:
                    base_groups = inherited_ep_groups.get(base_name)
                    if not base_groups:
                        continue
                    target_set = inherited_ep_groups.setdefault(cls_name, set())
                    before_len = len(target_set)
                    target_set.update(base_groups)
                    if len(target_set) > before_len:
                        changed = True
        frozen_ep_groups = {
            name: frozenset(groups)
            for name, groups in inherited_ep_groups.items()
            if groups
        }

        return cls(
            top_level_symbols=frozenset(visitor.symbols),
            private_top_level_symbols=frozenset(visitor.private_symbols),
            class_members=visitor.class_members,
            class_base_names=visitor.class_bases,
            class_entry_point_groups=frozen_ep_groups,
            has_dynamic_exports=visitor.has_dynamic_exports,
        )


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
        return bool(
            self.deleted_modules
            or self.removed_symbols
            or self.removed_members
            or self.removed_entry_point_groups
        )

    @property
    def has_same_repo_removals(self) -> bool:
        return self.has_removals or bool(self.removed_private_symbols)

    def with_private_symbols(self) -> _RemovedPublicSurface:
        if not self.removed_private_symbols:
            return self
        return _RemovedPublicSurface(
            repo_root=self.repo_root,
            deleted_modules=self.deleted_modules,
            removed_symbols=self.removed_symbols | self.removed_private_symbols,
            removed_private_symbols=frozenset(),
            removed_members=self.removed_members,
            removed_entry_point_groups=self.removed_entry_point_groups,
        )

    @property
    def top_packages(self) -> frozenset[str]:
        pkgs = {mod.split(".", 1)[0] for mod in self.deleted_modules}
        pkgs.update(mod.split(".", 1)[0] for mod, _ in self.removed_symbols)
        pkgs.update(mod.split(".", 1)[0] for mod, _, _ in self.removed_members)
        return frozenset(pkgs)

    @property
    def prefilter_tokens(self) -> frozenset[str]:
        tokens: set[str] = set()
        for mod in self.deleted_modules:
            tokens.add(mod.rsplit(".", 1)[-1])
        for _, sym in self.removed_symbols:
            tokens.add(sym)
        for _, cls_name, _ in self.removed_members:
            tokens.add(cls_name)
        return frozenset(tokens)


@ScanCache.scope()
def _removed_public_surfaces_by_repo(
    before_modules: tuple[ParsedModule, ...],
    rewritten_sources_by_path: Mapping[str, str],
    deleted_file_paths: frozenset[str],
) -> tuple[_RemovedPublicSurface, ...]:
    touched_paths = frozenset((*rewritten_sources_by_path, *deleted_file_paths))
    if not touched_paths:
        return ()

    before_by_path = {mod.file_path: mod for mod in before_modules}
    after_surfaces: dict[str, _ModulePublicSurface] = {}
    for file_path, source in rewritten_sources_by_path.items():
        if _is_test_path(file_path):
            continue
        try:
            after_surfaces[file_path] = _ModulePublicSurface.from_source(source, file_path)
        except SyntaxError:
            continue

    members_by_class_name = _ModulePublicSurface.member_union(after_surfaces.values())

    @cache
    def unchanged_members_by_class_name() -> dict[str, set[str]]:
        return _ModulePublicSurface.member_union(
            _ModulePublicSurface.from_source(mod.source, mod.file_path)
            for mod in before_modules
            if mod.file_path not in touched_paths
        )

    deleted_by_repo: dict[Path, set[str]] = {}
    symbols_by_repo: dict[Path, set[tuple[str, str]]] = {}
    private_symbols_by_repo: dict[Path, set[tuple[str, str]]] = {}
    members_by_repo: dict[Path, set[tuple[str, str, str]]] = {}
    ep_groups_by_repo: dict[Path, dict[str, tuple[str, str]]] = {}
    source_roots_by_repo: dict[Path, tuple[Path, ...]] = {}

    for file_path in sorted(touched_paths):
        if _is_test_path(file_path):
            continue
        before_mod = before_by_path.get(file_path)
        if before_mod is None:
            continue
        repo_root = _enclosing_repo_root(Path(file_path))
        if repo_root is None:
            continue
        before_surface = _ModulePublicSurface.from_source(
            before_mod.source, before_mod.file_path
        )
        repo_source_roots = source_roots_by_repo.get(repo_root)
        if repo_source_roots is None:
            repo_source_roots = _source_roots_for_checkout(repo_root)
            source_roots_by_repo[repo_root] = repo_source_roots
        repo_mod_name = _repo_module_name(Path(file_path), repo_source_roots)
        mod_names = (
            (before_mod.module_name, repo_mod_name)
            if repo_mod_name is not None and repo_mod_name != before_mod.module_name
            else (before_mod.module_name,)
        )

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

        after_surface = after_surfaces.get(file_path)
        if after_surface is None or after_surface.has_dynamic_exports:
            continue

        removed_top = before_surface.top_level_symbols - after_surface.top_level_symbols
        primary_mod = repo_mod_name or before_mod.module_name
        for sym in removed_top:
            for mod_name in mod_names:
                symbols_by_repo.setdefault(repo_root, set()).add((mod_name, sym))
            for group in before_surface.class_entry_point_groups.get(sym, ()):
                ep_groups_by_repo.setdefault(repo_root, {})[group] = (primary_mod, sym)

        removed_private = (
            before_surface.private_top_level_symbols - after_surface.private_top_level_symbols
        )
        for sym in removed_private:
            for mod_name in mod_names:
                private_symbols_by_repo.setdefault(repo_root, set()).add((mod_name, sym))

        for cls_name, before_cls_members in before_surface.class_members.items():
            if cls_name in removed_top or cls_name not in after_surface.class_members:
                continue
            missing_members = before_cls_members - after_surface.class_members[cls_name]
            if not missing_members:
                continue
            added_bases = (
                after_surface.class_base_names.get(cls_name, frozenset())
                - before_surface.class_base_names.get(cls_name, frozenset())
            )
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

    all_repos = sorted(
        set(deleted_by_repo)
        | set(symbols_by_repo)
        | set(private_symbols_by_repo)
        | set(members_by_repo)
        | set(ep_groups_by_repo)
    )
    results: list[_RemovedPublicSurface] = []
    for repo_root in all_repos:
        surface_diff = _RemovedPublicSurface(
            repo_root=repo_root,
            deleted_modules=frozenset(deleted_by_repo.get(repo_root, ())),
            removed_symbols=frozenset(symbols_by_repo.get(repo_root, ())),
            removed_private_symbols=frozenset(private_symbols_by_repo.get(repo_root, ())),
            removed_members=frozenset(members_by_repo.get(repo_root, ())),
            removed_entry_point_groups=ep_groups_by_repo.get(repo_root, {}),
        )
        if surface_diff.has_same_repo_removals:
            results.append(surface_diff)
    return tuple(results)


def _snapshot_coverage(
    before_modules: tuple[ParsedModule, ...],
) -> tuple[frozenset[str], frozenset[Path], frozenset[str]]:
    covered_project_names: set[str] = set()
    covered_repos: set[Path] = set()
    covered_top_packages: set[str] = set()
    seen_dirs: set[Path] = set()
    for mod in before_modules:
        covered_top_packages.add(mod.module_name.split(".", 1)[0])
        parent = Path(mod.file_path).parent
        if parent in seen_dirs:
            continue
        seen_dirs.add(parent)
        repo_root = _enclosing_repo_root(parent)
        if repo_root is None or repo_root in covered_repos:
            continue
        covered_repos.add(repo_root)
        name = _project_name_from_pyproject(_load_pyproject(repo_root / "pyproject.toml"))
        if name is not None:
            covered_project_names.add(name)
    return (
        frozenset(covered_project_names),
        frozenset(covered_repos),
        frozenset(covered_top_packages),
    )


def _check_entry_points(
    consumer: SiblingConsumerRepository,
    removed: _RemovedPublicSurface,
) -> list[CrossRepoConsumerReference]:
    hits: list[CrossRepoConsumerReference] = []
    location = consumer.entry_point_location
    for group, ep_name, ep_value in consumer.entry_points:
        owner = removed.removed_entry_point_groups.get(group)
        if owner is not None:
            mod_name, cls_name = owner
            hits.append(
                consumer.build_reference(
                    module=mod_name,
                    name=cls_name,
                    file_path=location,
                    lineno=0,
                    reason=f"entry-point group {group!r} declares {ep_name!r} = {ep_value!r}",
                )
            )
            continue
        ep_mod, sep, ep_attr = ep_value.partition(":")
        ep_mod = ep_mod.strip()
        if ep_mod in removed.deleted_modules:
            hits.append(
                consumer.build_reference(
                    module=ep_mod,
                    name=ep_attr.strip() or ep_mod,
                    file_path=location,
                    lineno=0,
                    reason=f"entry point {group}:{ep_name} targets deleted module {ep_mod!r}",
                )
            )
            continue
        if not sep:
            continue
        attr_parts = tuple(part for part in ep_attr.strip().split(".") if part)
        if attr_parts and (ep_mod, attr_parts[0]) in removed.removed_symbols:
            hits.append(
                consumer.build_reference(
                    module=ep_mod,
                    name=attr_parts[0],
                    file_path=location,
                    lineno=0,
                    reason=f"entry point {group}:{ep_name} targets {ep_mod}:{ep_attr.strip()}",
                )
            )
        elif len(attr_parts) >= 2 and (ep_mod, attr_parts[0], attr_parts[1]) in removed.removed_members:
            hits.append(
                consumer.build_reference(
                    module=ep_mod,
                    name=f"{attr_parts[0]}.{attr_parts[1]}",
                    file_path=location,
                    lineno=0,
                    reason=f"entry point {group}:{ep_name} targets {ep_mod}:{ep_attr.strip()}",
                )
            )
    return hits


class _ConsumerImportVisitor(ast.NodeVisitor):
    """Collect direct cross-repo import hits and bound module/class aliases in one consumer file."""

    def __init__(
        self,
        consumer: SiblingConsumerRepository,
        rel_display: str,
        removed: _RemovedPublicSurface,
        removed_members_by_class: Mapping[tuple[str, str], frozenset[str]],
        consumer_package: str | None = None,
    ) -> None:
        self.consumer = consumer
        self.rel_display = rel_display
        self.removed = removed
        self.removed_members_by_class = removed_members_by_class
        self.consumer_package = consumer_package
        self.hits: list[CrossRepoConsumerReference] = []
        self.imported_modules: dict[str, str] = {}
        self.imported_classes: dict[str, tuple[str, str]] = {}

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.level > 0:
            if self.consumer_package is None:
                return
            resolved_rel = _resolve_relative_import(
                self.consumer_package,
                node.level,
                node.module,
            )
            if not resolved_rel:
                return
            target_mod = resolved_rel
        elif node.module:
            target_mod = node.module
        else:
            return
        if target_mod.split(".", 1)[0] not in self.removed.top_packages:
            return
        if target_mod in self.removed.deleted_modules:
            for alias in node.names:
                self.hits.append(
                    self.consumer.build_reference(
                        module=target_mod,
                        name=alias.name,
                        file_path=self.rel_display,
                        lineno=node.lineno,
                        reason=f"imports {alias.name!r} from deleted module {target_mod}",
                    )
                )
            return
        for alias in node.names:
            if alias.name == "*":
                continue
            local = alias.asname or alias.name
            if (target_mod, alias.name) in self.removed.removed_symbols:
                self.hits.append(
                    self.consumer.build_reference(
                        module=target_mod,
                        name=alias.name,
                        file_path=self.rel_display,
                        lineno=node.lineno,
                        reason=f"imports {alias.name!r} from {target_mod}",
                    )
                )
            elif (target_mod, alias.name) in self.removed_members_by_class:
                self.imported_classes[local] = (target_mod, alias.name)
            else:
                self.imported_modules[local] = f"{target_mod}.{alias.name}"

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            if alias.name.split(".", 1)[0] not in self.removed.top_packages:
                continue
            if alias.name in self.removed.deleted_modules:
                self.hits.append(
                    self.consumer.build_reference(
                        module=alias.name,
                        name=alias.name,
                        file_path=self.rel_display,
                        lineno=node.lineno,
                        reason=f"imports deleted module {alias.name}",
                    )
                )
            local = alias.asname or alias.name
            self.imported_modules[local] = alias.name


class _ConsumerAttributeVisitor(ast.NodeVisitor):
    """Collect module-qualified symbol accesses and removed class-member accesses."""

    def __init__(
        self,
        import_visitor: _ConsumerImportVisitor,
        watched_member_names: frozenset[str],
    ) -> None:
        self.imports = import_visitor
        self.watched_member_names = watched_member_names

    def visit_Attribute(self, node: ast.Attribute) -> None:
        chain = _dotted_expr_name(node.value)
        if chain is not None and chain in self.imports.imported_modules:
            resolved_mod = self.imports.imported_modules[chain]
            if (resolved_mod, node.attr) in self.imports.removed.removed_symbols:
                self.imports.hits.append(
                    self.imports.consumer.build_reference(
                        module=resolved_mod,
                        name=node.attr,
                        file_path=self.imports.rel_display,
                        lineno=node.lineno,
                        reason=f"references {resolved_mod}.{node.attr}",
                    )
                )
        elif chain is not None and chain in self.imports.imported_classes:
            target_mod, target_cls = self.imports.imported_classes[chain]
            if (target_mod, target_cls, node.attr) in self.imports.removed.removed_members:
                self.imports.hits.append(
                    self.imports.consumer.build_reference(
                        module=target_mod,
                        name=f"{target_cls}.{node.attr}",
                        file_path=self.imports.rel_display,
                        lineno=node.lineno,
                        reason=f"references {target_cls}.{node.attr} from {target_mod}",
                    )
                )
        elif node.attr in self.watched_member_names:
            for target_mod, target_cls in self.imports.imported_classes.values():
                if (target_mod, target_cls, node.attr) in self.imports.removed.removed_members:
                    self.imports.hits.append(
                        self.imports.consumer.build_reference(
                            module=target_mod,
                            name=f"{target_cls}.{node.attr}",
                            file_path=self.imports.rel_display,
                            lineno=node.lineno,
                            reason=f"accesses .{node.attr} while importing {target_cls} from {target_mod}",
                        )
                    )
                    break
        self.generic_visit(node)


@ScanCache.cached
def _consumer_files_mentioning_package(
    source_roots: tuple[Path, ...],
    top_package: str,
) -> tuple[tuple[Path, str], ...]:
    """Scan sibling consumer roots once per scope and retain only files mentioning `top_package`."""
    matches: list[tuple[Path, str]] = []
    for file_path in _iter_consumer_python_files(source_roots):
        try:
            text = file_path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        if top_package in text:
            matches.append((file_path, text))
    return tuple(matches)


def _scan_consumer_python_text(
    file_path: Path,
    text: str,
    consumer: SiblingConsumerRepository,
    removed: _RemovedPublicSurface,
    removed_members_by_class: Mapping[tuple[str, str], frozenset[str]],
    *,
    consumer_package: str | None = None,
) -> list[CrossRepoConsumerReference]:
    if not any(token in text for token in removed.prefilter_tokens):
        return []
    try:
        tree = ast.parse(text, filename=str(file_path))
    except SyntaxError:
        return []

    rel_display = (
        str(file_path.relative_to(consumer.repo_root))
        if file_path.is_relative_to(consumer.repo_root)
        else str(file_path)
    )
    import_visitor = _ConsumerImportVisitor(
        consumer,
        rel_display,
        removed,
        removed_members_by_class,
        consumer_package=consumer_package,
    )
    import_visitor.visit(tree)

    if import_visitor.imported_modules or import_visitor.imported_classes:
        watched_member_names = frozenset(
            member
            for cls_key in import_visitor.imported_classes.values()
            for member in removed_members_by_class.get(cls_key, ())
        )
        _ConsumerAttributeVisitor(import_visitor, watched_member_names).visit(tree)

    return import_visitor.hits


def path_within_writable_roots(file_path: str | Path, writable_roots: tuple[Path, ...]) -> bool:
    if not writable_roots:
        return True
    candidate = Path(file_path)
    lexical = lexical_absolute_path(candidate)
    if any(lexical.is_relative_to(root) for root in writable_roots):
        return True
    resolved = candidate.resolve()
    return any(resolved.is_relative_to(root.resolve()) for root in writable_roots)


def _read_only_sibling_modules(
    before_modules: tuple[ParsedModule, ...],
    rewritten_sources_by_path: Mapping[str, str],
    deleted_file_paths: frozenset[str],
    writable_roots: tuple[Path, ...],
) -> tuple[ParsedModule, ...]:
    if not writable_roots:
        return ()
    mutated = frozenset((*rewritten_sources_by_path, *deleted_file_paths))
    return tuple(
        mod
        for mod in before_modules
        if mod.file_path not in mutated
        and not path_within_writable_roots(mod.file_path, writable_roots)
    )


def cross_repo_consumer_report(
    before_modules: tuple[ParsedModule, ...],
    rewritten_sources_by_path: Mapping[str, str],
    deleted_file_paths: frozenset[str],
    recipe_ids: tuple[str, ...],
    *,
    writable_roots: tuple[Path, ...] = (),
) -> CodemodOperationPreflightReport | None:
    """Return a failed preflight report when edits break uncovered or read-only cross-repo consumers."""
    removed_surfaces = _removed_public_surfaces_by_repo(
        before_modules,
        rewritten_sources_by_path,
        deleted_file_paths,
    )
    if not removed_surfaces:
        return None

    writable_modules = (
        tuple(
            mod
            for mod in before_modules
            if path_within_writable_roots(mod.file_path, writable_roots)
        )
        if writable_roots
        else before_modules
    )
    read_only_modules = _read_only_sibling_modules(
        before_modules,
        rewritten_sources_by_path,
        deleted_file_paths,
        writable_roots,
    )
    covered_project_names, covered_repos, covered_top_packages = _snapshot_coverage(
        writable_modules
    )
    covered_files: frozenset[Path] = frozenset(
        lexical_absolute_path(Path(mod.file_path)) for mod in writable_modules
    )
    references: list[CrossRepoConsumerReference] = []

    for removed in removed_surfaces:
        removed_members_by_class: dict[tuple[str, str], set[str]] = {}
        for mod_name, cls_name, member_name in removed.removed_members:
            removed_members_by_class.setdefault((mod_name, cls_name), set()).add(member_name)
        frozen_members_by_class = {
            key: frozenset(values) for key, values in removed_members_by_class.items()
        }

        own_data = _load_pyproject(removed.repo_root / "pyproject.toml")
        if own_data and removed.has_removals:
            own_consumer = CheckoutConsumerRepository.from_checkout(
                removed.repo_root,
                data=own_data,
                own_pyproject_only=True,
            )
            references.extend(_check_entry_points(own_consumer, removed))

        own_repo_consumer = CheckoutConsumerRepository.from_checkout(
            removed.repo_root,
            data=own_data,
        )
        same_repo_removed = removed.with_private_symbols()
        same_repo_packages = tuple(sorted(same_repo_removed.top_packages))
        same_repo_tokens = same_repo_removed.prefilter_tokens
        if same_repo_removed.has_same_repo_removals and same_repo_tokens:
            for consumer_file in _iter_consumer_python_files(own_repo_consumer.source_roots):
                resolved_consumer_file = lexical_absolute_path(consumer_file)
                if resolved_consumer_file in covered_files:
                    continue
                try:
                    text = consumer_file.read_text(encoding="utf-8")
                except (OSError, UnicodeDecodeError):
                    continue
                if not (
                    any(pkg in text for pkg in same_repo_packages)
                    or ("from ." in text and any(token in text for token in same_repo_tokens))
                ):
                    continue
                references.extend(
                    _scan_consumer_python_text(
                        consumer_file,
                        text,
                        own_repo_consumer,
                        same_repo_removed,
                        frozen_members_by_class,
                        consumer_package=_consumer_package_name(
                            consumer_file,
                            own_repo_consumer.source_roots,
                        ),
                    )
                )

        if not removed.has_removals:
            continue

        ordered_packages = tuple(sorted(removed.top_packages))
        seen_read_only_files: set[Path] = set()
        if read_only_modules:
            consumer_by_root: dict[Path, CheckoutConsumerRepository] = {}
            for ro_mod in read_only_modules:
                ro_path = lexical_absolute_path(Path(ro_mod.file_path))
                if not any(pkg in ro_mod.source for pkg in ordered_packages):
                    continue
                ro_root = _enclosing_repo_root(ro_path.parent) or ro_path.parent
                ro_consumer = consumer_by_root.get(ro_root)
                if ro_consumer is None:
                    ro_consumer = CheckoutConsumerRepository.from_checkout(ro_root)
                    consumer_by_root[ro_root] = ro_consumer
                    references.extend(_check_entry_points(ro_consumer, removed))
                seen_read_only_files.add(ro_path)
                references.extend(
                    _scan_consumer_python_text(
                        ro_path,
                        ro_mod.source,
                        ro_consumer,
                        removed,
                        frozen_members_by_class,
                    )
                )

        for consumer in discover_sibling_consumer_repositories(removed.repo_root):
            if consumer.is_covered(
                covered_project_names,
                covered_repos,
                covered_top_packages,
            ):
                continue
            references.extend(_check_entry_points(consumer, removed))
            seen_consumer_files: set[Path] = set(seen_read_only_files)
            for pkg in ordered_packages:
                for consumer_file, text in _consumer_files_mentioning_package(
                    consumer.source_roots, pkg
                ):
                    resolved_consumer_file = lexical_absolute_path(consumer_file)
                    if resolved_consumer_file in seen_consumer_files:
                        continue
                    seen_consumer_files.add(resolved_consumer_file)
                    references.extend(
                        _scan_consumer_python_text(
                            consumer_file,
                            text,
                            consumer,
                            removed,
                            frozen_members_by_class,
                        )
                    )

    if not references:
        return None

    deduped: list[CrossRepoConsumerReference] = []
    seen_keys: set[tuple[str, str, int, str, str]] = set()
    for ref in references:
        key = (ref.consumer_repo, ref.file_path, ref.lineno, ref.module, ref.name)
        if key in seen_keys:
            continue
        seen_keys.add(key)
        deduped.append(ref)

    shown = deduped[:_MAX_REPORTED_REFERENCES]
    extra = len(deduped) - len(shown)
    with_hints = tuple(dict.fromkeys(ref.with_hint for ref in deduped if ref.with_hint))
    guidance = (
        f"pass {' '.join(f'--with {hint}' for hint in with_hints)} --mutate-siblings to rewrite both repositories atomically"
        if with_hints
        else "update pyproject.toml entry points in the same change"
    )
    summary = "; ".join(ref.format_reference() for ref in shown)
    if extra > 0:
        summary = f"{summary} (+{extra} more)"
    recipe_label = ", ".join(recipe_ids) if recipe_ids else "codemod"
    message = (
        f"applying {recipe_label} removes exported API or entry-point contract still used outside "
        f"the writable snapshot: {summary}. Needs cross-repo scope: {guidance}"
    )
    return CodemodOperationPreflightReport(
        "cross_repo_consumers",
        CodemodPreflightStatus.FAILED,
        message,
        CrossRepoConsumers(tuple(deduped)),
        (NeededInput.SOURCE_CHANGE,),
    )


def require_no_uncovered_cross_repo_consumers(
    before_modules: tuple[ParsedModule, ...],
    rewritten_sources_by_path: Mapping[str, str],
    deleted_file_paths: frozenset[str],
    recipe_ids: tuple[str, ...],
    *,
    writable_roots: tuple[Path, ...] = (),
) -> None:
    """Raise `CodemodOperationPreflightError` if a rewrite wave breaks uncovered or read-only cross-repo consumers."""
    report = cross_repo_consumer_report(
        before_modules,
        rewritten_sources_by_path,
        deleted_file_paths,
        recipe_ids,
        writable_roots=writable_roots,
    )
    if report is not None:
        raise CodemodOperationPreflightError(report)
