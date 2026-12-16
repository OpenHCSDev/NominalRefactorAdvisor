from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
import fnmatch
from functools import cached_property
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


class FileReportRoot(ReportRoot):
    def includes(self, candidate: Path) -> bool:
        return candidate == self.path

    def contains_selected_root(self, selection: ReportRootSelection) -> bool:
        return self.path in selection._by_path


class DirectoryReportRoot(ReportRoot):
    def includes(self, candidate: Path) -> bool:
        return candidate.is_relative_to(self.path)

    def contains_selected_root(self, selection: ReportRootSelection) -> bool:
        return self.path in selection._by_path or self.path in selection._ancestor_paths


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

    def includes(self, candidate: Path) -> bool:
        return any(
            self._by_path[path].includes(candidate)
            for path in (candidate, *candidate.parents)
            if path in self._by_path
        )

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
    ) -> AnalysisPathScope:
        requested_roots, context_roots = (
            tuple(lexical_absolute_path(root) for root in group)
            for group in (requested_roots, context_roots)
        )
        if context_roots:
            # A context root widens what the scan reads; it never drops the roots
            # asked for. A sibling repository (`--context-root ../toad`) neither
            # contains nor sits inside a requested root, so that root stays an
            # analysis root too. A nested context cannot cover its requested
            # parent. Keep nested contexts as distinct readers: git submodules
            # and ignored source trees need not occur in the parent's roster.
            context_selection = ReportRootSelection(tuple(
                ReportRoot.for_path(root) for root in context_roots
            ))
            uncovered = tuple(
                root for root in requested_roots
                if not context_selection.includes_parent(root)
            )
            return cls(
                analysis_roots=(*uncovered, *context_roots),
                report_roots=requested_roots,
            )
        if auto_context:
            analysis_roots = AnalysisContextRootResolver(
                requested_roots
            ).context_roots()
            if analysis_roots != requested_roots:
                return cls(
                    analysis_roots=analysis_roots,
                    report_roots=requested_roots,
                )
        return cls(analysis_roots=requested_roots)

    @property
    def primary_analysis_root(self) -> Path:
        return self.analysis_roots[0]

    @property
    def has_report_filter(self) -> bool:
        return bool(self.report_roots)

    def uncovered_context_roots(self) -> tuple[Path, ...]:
        """Enclosing package/context roots not covered by `analysis_roots`."""
        inputs = PythonModuleInputs.current()
        context_roots = AnalysisContextRootResolver(self.analysis_roots).context_roots()
        selection = ReportRootSelection(
            tuple(
                ReportRoot.for_path(inputs.normalized_path(root))
                for root in self.analysis_roots
            )
        )
        return tuple(
            ctx_root
            for ctx_root in context_roots
            if not selection.includes(inputs.normalized_path(ctx_root))
        )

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

    @cached_property
    def _report_path_inclusions_by_path(self) -> dict[Path, bool]:
        return {}

    def includes_report_file_path(self, file_path: str) -> bool:
        cache = self._report_path_inclusions_by_file_path
        if file_path not in cache:
            cache[file_path] = self.includes_report_path(Path(file_path))
        return cache[file_path]

    def includes_report_path(self, file_path: Path) -> bool:
        cache = self._report_path_inclusions_by_path
        cached = cache.get(file_path)
        if cached is not None:
            return cached
        candidate = PythonModuleInputs.current().normalized_path(file_path)
        result = self.report_selection.includes(candidate)
        cache[file_path] = result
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
        "build",
        "dist",
        "docs",
        "evidence",
        "examples",
        "node_modules",
        "scratch",
        "test",
        "tests",
        "venv",
    }
)


def _string_tuple(value: object) -> tuple[str, ...]:
    if isinstance(value, str):
        return (value,)
    if isinstance(value, Sequence):
        return tuple(str(item) for item in value)
    return ()


def _is_ignored_sibling_dir(name: str) -> bool:
    if name in _IGNORED_SIBLING_PACKAGE_DIRS:
        return True
    return name.startswith(".") or name.endswith(".egg-info")


@dataclass(frozen=True)
class _SetuptoolsFindConfig:
    """Declared `[tool.setuptools.packages.find]` package discovery patterns for one container."""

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
        find_cfg = data.get("tool", {}).get("setuptools", {}).get("packages", {}).get("find")
        if not isinstance(find_cfg, Mapping):
            return cls()
        parsed = cls(
            where=_string_tuple(find_cfg.get("where", (".",))) or (".",),
            include=_string_tuple(find_cfg.get("include", ())),
            exclude=_string_tuple(find_cfg.get("exclude", ())),
        )
        resolved_container = lexical_absolute_path(container)
        if any(
            lexical_absolute_path(repo_root / entry) == resolved_container
            for entry in parsed.where
        ):
            return parsed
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

    def context_roots(self) -> tuple[Path, ...]:
        return self._dedupe(
            resolved
            for root in self.requested_roots
            for resolved in self.context_roots_for_path(root)
        )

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
        return context_root

    @classmethod
    def context_roots_for_path(cls, target: Path) -> tuple[Path, ...]:
        context_root = cls.context_root_for_path(target)
        return (context_root, *cls._sibling_package_roots(context_root))

    @staticmethod
    def _sibling_package_roots(context_root: Path) -> tuple[Path, ...]:
        container = context_root.parent
        if container == context_root or not container.is_dir():
            return ()
        repo_root: Path | None = None
        if container.name == "src" and (
            (container.parent / ".git").exists()
            or (container.parent / "pyproject.toml").is_file()
        ):
            repo_root = container.parent
        elif (container / ".git").exists() or (container / "pyproject.toml").is_file():
            repo_root = container
        if repo_root is None:
            return ()
        find_cfg = _SetuptoolsFindConfig.for_container(repo_root, container)
        siblings: list[Path] = []
        try:
            entries = sorted(container.iterdir(), key=lambda p: p.name)
        except OSError:
            return ()
        for child in entries:
            if child == context_root or not child.is_dir():
                continue
            name = child.name
            if _is_ignored_sibling_dir(name) or find_cfg.excludes(name):
                continue
            is_regular_pkg = (child / PACKAGE_INIT_FILE_NAME).is_file()
            if is_regular_pkg or find_cfg.includes(name):
                siblings.append(child)
        return tuple(siblings)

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
