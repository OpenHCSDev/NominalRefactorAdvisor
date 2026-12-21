from __future__ import annotations
from nominal_refactor_advisor.class_families.declarative import declare_record

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
import fnmatch
from functools import cached_property, singledispatch
import os
from pathlib import Path
import tomllib

from nominal_refactor_advisor.ast_tools import PythonModuleInputs
from nominal_refactor_advisor.cache_checkout import (
    checkout_relative_path,
    lexical_absolute_path,
)
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.source_identity import PACKAGE_INIT_FILE_NAME


@dataclass(frozen=True)
class ReportRoot(ABC):
    """A report boundary whose file/directory meaning is captured once."""

    path: Path

    @classmethod
    def for_path(cls, path: Path) -> ReportRoot:
        if PythonModuleInputs.current().analysis_root(path) != path:
            return FileReportRoot(path)
        return DirectoryReportRoot(path)

    @abstractmethod
    def includes(self, candidate: Path) -> bool: ...

    @abstractmethod
    def contains_selected_root(self, selection: ReportRootSelection) -> bool: ...

    @abstractmethod
    def register_text_matcher(
        self,
        exact_files: set[str],
        exact_dirs: set[str],
        dir_prefixes: list[str],
    ) -> None: ...


class FileReportRoot(ReportRoot):
    def includes(self, candidate: Path) -> bool:
        return candidate == self.path

    def contains_selected_root(self, selection: ReportRootSelection) -> bool:
        return self.path in selection._by_path

    def register_text_matcher(
        self,
        exact_files: set[str],
        exact_dirs: set[str],
        dir_prefixes: list[str],
    ) -> None:
        del exact_dirs, dir_prefixes
        exact_files.add(os.fspath(self.path))


class DirectoryReportRoot(ReportRoot):
    def includes(self, candidate: Path) -> bool:
        return candidate.is_relative_to(self.path)

    def contains_selected_root(self, selection: ReportRootSelection) -> bool:
        return self.path in selection._by_path or self.path in selection._ancestor_paths

    def register_text_matcher(
        self,
        exact_files: set[str],
        exact_dirs: set[str],
        dir_prefixes: list[str],
    ) -> None:
        del exact_files
        text = os.fspath(self.path)
        exact_dirs.add(text)
        dir_prefixes.append(text if text.endswith("/") else f"{text}/")


@dataclass(frozen=True)
class ReportRootSelection:
    """Index report boundaries by path; matching costs path depth, not root count."""

    roots: tuple[ReportRoot, ...]

    @cached_property
    def _by_path(self) -> dict[Path, ReportRoot]:
        return {root.path: root for root in self.roots}

    @cached_property
    def _ancestor_paths(self) -> frozenset[Path]:
        return frozenset(parent for root in self.roots for parent in root.path.parents)

    @cached_property
    def _text_matcher(self) -> tuple[frozenset[str], tuple[str, ...]]:
        exact_files: set[str] = set()
        exact_dirs: set[str] = set()
        dir_prefixes: list[str] = []
        for root in self.roots:
            root.register_text_matcher(exact_files, exact_dirs, dir_prefixes)
        return frozenset(exact_files | exact_dirs), tuple(dir_prefixes)

    def includes(self, candidate: Path) -> bool:
        exact_matches, dir_prefixes = self._text_matcher
        text = os.fspath(candidate)
        if text in exact_matches:
            return True
        return any(text.startswith(prefix) for prefix in dir_prefixes)

    def includes_parent(self, candidate: Path) -> bool:
        return any(
            self._by_path[path].includes(candidate)
            for path in candidate.parents if path in self._by_path
        )

    def intersects(self, root: ReportRoot) -> bool:
        return self.includes(root.path) or root.contains_selected_root(self)


class InvocationScope(ABC):
    """The current invocation's selected scope, live or submitted."""

    @classmethod
    def current(cls) -> InvocationScope:
        return _INVOCATION_SCOPE.get()

    @contextmanager
    def activated(self) -> Iterator[None]:
        token = _INVOCATION_SCOPE.set(self)
        try:
            yield
        finally:
            _INVOCATION_SCOPE.reset(token)

    @abstractmethod
    def resolve(self, build: Callable[[], AnalysisPathScope]) -> AnalysisPathScope: ...


class FilesystemInvocationScope(InvocationScope):
    def resolve(self, build: Callable[[], AnalysisPathScope]) -> AnalysisPathScope:
        return build()


_INVOCATION_SCOPE: ContextVar[InvocationScope] = ContextVar(
    'nra_invocation_scope', default=FilesystemInvocationScope()
)


UncoveredContextRoot = declare_record('UncoveredContextRoot', [('root', 'Path'), ('relation', 'str'), ('triggered_by', 'tuple[Path, ...]')])


@dataclass(frozen=True)
class AnalysisPathScope:
    """Resolve global analysis roots and optional focused reporting roots."""

    analysis_roots: tuple[Path, ...]
    report_roots: tuple[Path, ...] = ()
    report_selection: ReportRootSelection = field(init=False, repr=False)

    def __post_init__(self) -> None:
        # A report boundary covering every analysis root is not a focused scan.
        # Canonicalize it here so cache identities and execution use the same
        # scope, including callers constructing this declaration directly.
        inputs = PythonModuleInputs.current()
        analysis_roots, report_roots = (
            tuple(dict.fromkeys(lexical_absolute_path(root) for root in roots))
            for roots in (self.analysis_roots, self.report_roots)
        )
        object.__setattr__(self, "analysis_roots", analysis_roots)
        object.__setattr__(self, "report_roots", report_roots)
        selection = ReportRootSelection(tuple(
            ReportRoot.for_path(inputs.normalized_path(root)) for root in report_roots
        ))
        if selection.roots and self.analysis_roots and all(
            selection.includes(inputs.normalized_path(root)) for root in self.analysis_roots
        ):
            object.__setattr__(self, "report_roots", ())
            selection = ReportRootSelection(())
        object.__setattr__(self, "report_selection", selection)

    @classmethod
    def from_requested_roots(
        cls,
        requested_roots: tuple[Path, ...],
        context_roots: tuple[Path, ...] = (),
        *,
        auto_context: bool = True,
        include_tests: bool = False,
    ) -> AnalysisPathScope:
        requested_roots, context_roots = (
            tuple(lexical_absolute_path(root) for root in group)
            for group in (requested_roots, context_roots)
        )
        resolved_requested = (
            AnalysisContextRootResolver(
                requested_roots,
                include_tests=include_tests,
            ).context_roots()
            if auto_context
            else requested_roots
        )
        if context_roots:
            # A context root widens what the scan reads; it never drops the roots
            # asked for or their auto-discovered in-repo sibling packages. A sibling
            # repository (`--with ../toad`) neither contains nor sits inside a
            # requested root, so requested roots and their siblings stay analysis
            # roots too. Keep nested contexts as distinct readers: git submodules
            # and ignored source trees need not occur in the parent's roster.
            inputs = PythonModuleInputs.current()
            context_selection = ReportRootSelection(tuple(
                ReportRoot.for_path(inputs.normalized_path(root)) for root in context_roots
            ))
            uncovered = tuple(
                root for root in resolved_requested
                if not context_selection.includes(inputs.normalized_path(root))
            )
            return cls(
                analysis_roots=(*uncovered, *context_roots),
                report_roots=requested_roots,
            )
        if resolved_requested != requested_roots:
            return cls(
                analysis_roots=resolved_requested,
                report_roots=requested_roots,
            )
        return cls(analysis_roots=requested_roots)

    @classmethod
    def writable_roots_for(
        cls,
        requested_roots: tuple[Path, ...],
        context_roots: tuple[Path, ...] = (),
        *,
        auto_context: bool = True,
        mutate_siblings: bool = False,
    ) -> tuple[Path, ...]:
        """Normalized primary write roots when `--with` sibling roots are read-only."""
        if not context_roots or mutate_siblings:
            return ()
        inputs = PythonModuleInputs.current()
        primary_scope = cls.from_requested_roots(
            requested_roots,
            auto_context=auto_context,
        )
        return tuple(
            dict.fromkeys(
                inputs.normalized_path(root)
                for root in primary_scope.analysis_roots
            )
        )

    @property
    def primary_analysis_root(self) -> Path:
        return self.analysis_roots[0]

    @property
    def selected_report_roots(self) -> tuple[Path, ...]:
        """Focused `report_roots` when narrowed, otherwise `analysis_roots`."""
        return self.report_roots or self.analysis_roots

    @property
    def has_report_filter(self) -> bool:
        return bool(self.report_roots)

    def uncovered_context_root_details(self) -> tuple[UncoveredContextRoot, ...]:
        """Enclosing/sibling context roots not covered by `analysis_roots`, with provenance."""
        inputs = PythonModuleInputs.current()
        resolver = AnalysisContextRootResolver(self.analysis_roots)
        selection = ReportRootSelection(
            tuple(
                ReportRoot.for_path(inputs.normalized_path(root))
                for root in self.analysis_roots
            )
        )
        origins_by_root: dict[Path, list[Path]] = {}
        relations_by_root: dict[Path, str] = {}
        ordered_roots: list[Path] = []
        for source_root in self.analysis_roots:
            enclosing_root = resolver.context_root_for_path(source_root)
            for ctx_root in resolver.context_roots_for_path(
                source_root,
                include_tests=resolver.include_tests,
            ):
                if ctx_root not in origins_by_root:
                    origins_by_root[ctx_root] = []
                    ordered_roots.append(ctx_root)
                if source_root not in origins_by_root[ctx_root]:
                    origins_by_root[ctx_root].append(source_root)
                if ctx_root == enclosing_root:
                    relations_by_root[ctx_root] = "enclosing_package"
                else:
                    relations_by_root.setdefault(ctx_root, "sibling_package")
        deduped = resolver._dedupe(ordered_roots)
        return tuple(
            UncoveredContextRoot(
                root=ctx_root,
                relation=relations_by_root.get(ctx_root, "sibling_package"),
                triggered_by=tuple(origins_by_root.get(ctx_root, ())),
            )
            for ctx_root in deduped
            if not selection.includes(inputs.normalized_path(ctx_root))
        )

    def uncovered_context_roots(self) -> tuple[Path, ...]:
        """Enclosing package/context roots not covered by `analysis_roots`."""
        return tuple(item.root for item in self.uncovered_context_root_details())

    def filter_findings(
        self,
        findings: list[RefactorFinding],
    ) -> list[RefactorFinding]:
        if not self.has_report_filter:
            return findings
        return [
            finding
            for finding in findings
            if any(
                self.includes_report_file_path(item.file_path)
                for item in finding.evidence
            )
        ]

    @cached_property
    def resolved_report_roots(self) -> tuple[Path, ...]:
        return tuple(root.path for root in self.report_selection.roots)

    @cached_property
    def _report_path_inclusions_by_file_path(self) -> dict[str, bool]:
        return {}

    def includes_report_file_path(self, file_path: str) -> bool:
        cache = self._report_path_inclusions_by_file_path
        cached = cache.get(file_path)
        if cached is not None:
            return cached
        candidate = PythonModuleInputs.current().normalized_path(Path(file_path))
        result = self.report_selection.includes(candidate)
        cache[file_path] = result
        return result

    def includes_report_path(self, file_path: Path) -> bool:
        cache = self._report_path_inclusions_by_file_path
        key = os.fspath(file_path)
        cached = cache.get(key)
        if cached is not None:
            return cached
        candidate = PythonModuleInputs.current().normalized_path(file_path)
        result = self.report_selection.includes(candidate)
        cache[key] = result
        return result

    def focused_context_signature(self, context_signature: str) -> str:
        """Namespace contextual cache entries by their exact checkout-relative report boundary."""

        relative_roots = tuple(
            checkout_relative_path(root, self.analysis_roots)
            for root in self.report_roots
        )
        return f"{context_signature}:report_roots={relative_roots!r}"

@dataclass(frozen=True, kw_only=True)
class SubmittedAnalysisPathScope(AnalysisPathScope, InvocationScope):
    """The original root roles and report boundaries, without resolving them again."""

    report_selection: ReportRootSelection = field()

    def __post_init__(self) -> None:
        """The live scope already applied its canonicalization before submission."""

    @classmethod
    def capture(cls, scope: AnalysisPathScope) -> SubmittedAnalysisPathScope:
        return cls(
            analysis_roots=scope.analysis_roots,
            report_roots=scope.report_roots,
            report_selection=scope.report_selection,
        )

    def resolve(self, build: Callable[[], AnalysisPathScope]) -> AnalysisPathScope:
        return self


_IGNORED_SIBLING_PACKAGE_DIRS: frozenset[str] = frozenset(
    {
        "__pycache__",
        "benchmark",
        "benchmarks",
        "build",
        "dist",
        "docs",
        "evidence",
        "examples",
        "experiments",
        "node_modules",
        "paper",
        "papers",
        "plans",
        "references",
        "results",
        "scratch",
        "transcripts",
        "venv",
    }
)

_TEST_SIBLING_DIRS: frozenset[str] = frozenset({"test", "tests"})


def _string_tuple(value: object) -> tuple[str, ...]:
    if isinstance(value, str):
        return (value,)
    if isinstance(value, Sequence):
        return tuple(str(item) for item in value)
    return ()


def _is_ignored_sibling_dir(name: str, *, include_tests: bool = False) -> bool:
    lowered = name.lower()
    if name.startswith("."):
        return True
    if not include_tests and lowered in _TEST_SIBLING_DIRS:
        return True
    return lowered in _IGNORED_SIBLING_PACKAGE_DIRS or lowered.endswith(".egg-info")


def _contains_python_sources(directory: Path, *, max_depth: int = 2) -> bool:
    if max_depth < 0:
        return False
    try:
        entries = tuple(directory.iterdir())
    except OSError:
        return False
    for entry in entries:
        if _is_ignored_sibling_dir(entry.name):
            continue
        if entry.is_file() and entry.suffix == ".py":
            return True
    if max_depth == 0:
        return False
    for entry in entries:
        if _is_ignored_sibling_dir(entry.name) or not entry.is_dir():
            continue
        if (entry / ".git").exists():
            continue
        if _contains_python_sources(entry, max_depth=max_depth - 1):
            return True
    return False


@singledispatch
def _as_toml_mapping(value: object) -> Mapping[str, object]:
    del value
    return {}


@_as_toml_mapping.register
def _as_toml_mapping_dict(value: dict) -> Mapping[str, object]:
    return value


@singledispatch
def _toml_str_list(value: object) -> tuple[str, ...]:
    del value
    return ()


@_toml_str_list.register
def _toml_str_list_list(value: list) -> tuple[str, ...]:
    return tuple(str(item) for item in value)


def _toml_table(data: Mapping[str, object], *keys: str) -> Mapping[str, object]:
    current: Mapping[str, object] = data
    for key in keys:
        current = _as_toml_mapping(current.get(key))
        if not current:
            return {}
    return current


def _declared_package_names_for_container(
    data: Mapping[str, object],
    repo_root: Path,
    resolved_container: Path,
) -> tuple[str, ...]:
    names: list[str] = []
    if lexical_absolute_path(repo_root) == resolved_container:
        setuptools_pkgs = _toml_str_list(_toml_table(data, "tool", "setuptools").get("packages"))
        names.extend(item.split(".", 1)[0] for item in setuptools_pkgs)
    hatch_pkgs = _toml_str_list(
        _toml_table(data, "tool", "hatch", "build", "targets", "wheel").get("packages")
    )
    for entry in hatch_pkgs:
        candidate = lexical_absolute_path(repo_root / entry)
        if candidate.parent == resolved_container:
            names.append(candidate.name)
    return tuple(dict.fromkeys(names))


@dataclass(frozen=True)
class _SetuptoolsFindConfig:
    """Declared package discovery patterns for one container from `pyproject.toml`."""

    where: tuple[str, ...] = (".",)
    include: tuple[str, ...] = ()
    exclude: tuple[str, ...] = ()

    @classmethod
    def for_container(cls, repo_root: Path, container: Path) -> _SetuptoolsFindConfig:
        pyproject = repo_root / "pyproject.toml"
        if not pyproject.is_file():
            return cls()
        try:
            data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
        except (OSError, tomllib.TOMLDecodeError):
            return cls()
        resolved_container = lexical_absolute_path(container)
        declared_names = _declared_package_names_for_container(
            data, repo_root, resolved_container
        )
        find_map = _toml_table(data, "tool", "setuptools", "packages", "find")
        if find_map:
            parsed = cls(
                where=_string_tuple(find_map.get("where", (".",))) or (".",),
                include=(*_string_tuple(find_map.get("include", ())), *declared_names),
                exclude=_string_tuple(find_map.get("exclude", ())),
            )
            if any(
                lexical_absolute_path(repo_root / entry) == resolved_container
                for entry in parsed.where
            ):
                return parsed
        if declared_names:
            return cls(include=declared_names)
        return cls()

    def excludes(self, name: str) -> bool:
        return bool(self.exclude) and _matches_any_pattern(name, self.exclude)

    def includes(self, name: str) -> bool:
        return bool(self.include) and _matches_any_pattern(name, self.include)


def _matches_any_pattern(name: str, patterns: tuple[str, ...]) -> bool:
    return any(
        fnmatch.fnmatchcase(name, pattern) or fnmatch.fnmatchcase(f"{name}.", pattern)
        for pattern in patterns
    )


@dataclass(frozen=True)
class AnalysisContextRootResolver:
    """Infer global context roots for focused file or subpackage scans."""

    requested_roots: tuple[Path, ...]
    include_tests: bool = False

    def context_roots(self) -> tuple[Path, ...]:
        return self._dedupe(
            resolved
            for root in self.requested_roots
            for resolved in self.context_roots_for_path(
                root,
                include_tests=self.include_tests,
            )
        )

    @staticmethod
    def _enclosing_repo_root(directory: Path) -> Path | None:
        for candidate in (directory, *directory.parents):
            if (candidate / ".git").exists() or (candidate / "pyproject.toml").is_file():
                return candidate
        return None

    @staticmethod
    def _is_namespace_package_segment(name: str) -> bool:
        if _is_ignored_sibling_dir(name):
            return False
        return name.isidentifier()

    @classmethod
    def _ascend_namespace_packages(cls, context_root: Path) -> Path:
        repo_root = cls._enclosing_repo_root(context_root)
        if repo_root is None or context_root == repo_root:
            return context_root
        rel_parts = context_root.relative_to(repo_root).parts
        if not rel_parts:
            return context_root
        if rel_parts[0] == "src":
            if len(rel_parts) < 2:
                return context_root
            if all(cls._is_namespace_package_segment(part) for part in rel_parts[1:]):
                return repo_root / "src" / rel_parts[1]
            return context_root
        if all(cls._is_namespace_package_segment(part) for part in rel_parts):
            return repo_root / rel_parts[0]
        return context_root

    @classmethod
    def context_root_for_path(cls, target: Path) -> Path:
        absolute = lexical_absolute_path(target)
        is_file_target = absolute.is_file() or (
            not absolute.exists() and absolute.suffix == ".py"
        )
        cursor = absolute.parent if is_file_target else absolute
        while not cursor.exists() and cursor.parent != cursor:
            cursor = cursor.parent
        context_root = cursor
        while (cursor / PACKAGE_INIT_FILE_NAME).is_file():
            context_root = cursor
            cursor = cursor.parent
        return cls._ascend_namespace_packages(context_root)

    @classmethod
    def context_roots_for_path(
        cls,
        target: Path,
        *,
        include_tests: bool = False,
    ) -> tuple[Path, ...]:
        context_root = cls.context_root_for_path(target)
        return (
            context_root,
            *cls._sibling_package_roots(context_root, include_tests=include_tests),
        )

    @classmethod
    def _discover_container_siblings(
        cls,
        container: Path,
        *,
        skip: Path,
        repo_root: Path,
        include_tests: bool = False,
    ) -> list[Path]:
        find_cfg = _SetuptoolsFindConfig.for_container(repo_root, container)
        siblings: list[Path] = []
        try:
            entries = sorted(container.iterdir(), key=lambda p: p.name)
        except OSError:
            return siblings
        for child in entries:
            if child == skip or not child.is_dir():
                continue
            name = child.name
            allow_test_sibling = include_tests and name.lower() in _TEST_SIBLING_DIRS
            if _is_ignored_sibling_dir(name, include_tests=include_tests):
                continue
            if find_cfg.excludes(name) and not allow_test_sibling:
                continue
            if (child / ".git").exists():
                continue
            if cls._is_src_layout_container(child, container=container, repo_root=repo_root):
                siblings.extend(
                    cls._discover_container_siblings(
                        child,
                        skip=skip,
                        repo_root=repo_root,
                        include_tests=include_tests,
                    )
                )
                continue
            if (child / PACKAGE_INIT_FILE_NAME).is_file() or find_cfg.includes(name):
                siblings.append(child)
            elif name.isidentifier() and _contains_python_sources(child):
                siblings.append(child)
        return siblings

    @staticmethod
    def _is_src_layout_container(
        child: Path,
        *,
        container: Path,
        repo_root: Path,
    ) -> bool:
        """Whether `child` is a PEP-517 `src/` package container rather than a Python package."""
        if container != repo_root or child.name != "src":
            return False
        if (child / PACKAGE_INIT_FILE_NAME).is_file():
            return False
        try:
            has_direct_py = any(
                entry.is_file() and entry.suffix == ".py" for entry in child.iterdir()
            )
        except OSError:
            return False
        return not has_direct_py

    @classmethod
    def _sibling_package_roots(
        cls,
        context_root: Path,
        *,
        include_tests: bool = False,
    ) -> tuple[Path, ...]:
        container = context_root.parent
        if container == context_root or not container.is_dir():
            return ()
        if container.name == "src" and (
            (container.parent / ".git").exists()
            or (container.parent / "pyproject.toml").is_file()
        ):
            repo_root = container.parent
            return (
                *cls._discover_container_siblings(
                    container,
                    skip=context_root,
                    repo_root=repo_root,
                    include_tests=include_tests,
                ),
                *cls._discover_container_siblings(
                    repo_root,
                    skip=container,
                    repo_root=repo_root,
                    include_tests=include_tests,
                ),
            )
        if (container / ".git").exists() or (container / "pyproject.toml").is_file():
            return tuple(
                cls._discover_container_siblings(
                    container,
                    skip=context_root,
                    repo_root=container,
                    include_tests=include_tests,
                )
            )
        return ()

    @staticmethod
    def _dedupe(roots: Iterable[Path]) -> tuple[Path, ...]:
        unique: list[Path] = []
        seen: set[Path] = set()
        for root in roots:
            path = Path(root)
            if path in seen:
                continue
            seen.add(path)
            unique.append(path)
        selection = ReportRootSelection(tuple(ReportRoot.for_path(path) for path in unique))
        return tuple(path for path in unique if not selection.includes_parent(path))
