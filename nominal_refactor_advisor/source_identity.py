"""Canonical source-file identities shared by analysis and codemod projections."""

from __future__ import annotations
from nominal_refactor_advisor.class_families.declarative import declare_record

import hashlib
import os
import subprocess

from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from fnmatch import fnmatchcase
from functools import cached_property
from os import PathLike, fspath
from pathlib import Path, PurePath

from nominal_refactor_advisor.json_reports import SemanticRecord
from nominal_refactor_advisor.resident_store import sheddable_lru_cache

_IGNORED_PYTHON_TREE_DIRS = frozenset(
    {
        ".eggs",
        ".git",
        ".hg",
        ".mypy_cache",
        ".nox",
        ".nra-cache",
        ".pytest_cache",
        ".ruff_cache",
        ".tox",
        ".venv",
        ".svn",
        "__pycache__",
        "build",
        "dist",
        "htmlcov",
        "node_modules",
        "site-packages",
        "unsloth_compiled_cache",
        "venv",
    }
)

PACKAGE_INIT_FILE_NAME = "__init__.py"
"""The file a package directory's own module is read from."""
STUB_SUFFIX = ".pyi"
PACKAGE_STUB_FILE_NAME = f"__init__{STUB_SUFFIX}"
"""The stub that states a package's own module beside its `__init__.py`."""


def python_source_cache_signature(source: str) -> str:
    """Return the exact UTF-8 source identity shared by analysis and compilation."""
    return hashlib.blake2s(source.encode("utf-8"), digest_size=16).hexdigest()


@dataclass(frozen=True)
class SourceRoot:
    """An existing reader root, keeping its declared and physical identities separate."""

    root: Path
    resolved_root: Path
    mode: int

    @classmethod
    def admit(cls, root: Path) -> SourceRoot:
        resolved = root.resolve(strict=True)
        return cls(root, resolved, root.stat().st_mode)


ModuleNameSite = declare_record('ModuleNameSite', [('module', 'str'), ('name', 'str'), ('file_path', 'str'), ('lineno', 'int')])



class SourceFileIdentity(ABC):
    """Nominal owner of canonical source-path projections."""

    path: Path

    @property
    def is_package_init(self) -> bool:
        """Whether this file is a package's own module, its `__init__.py`."""

        return source_path_is_package_init(self.path)

    @cached_property
    def file_path(self) -> str:
        """Canonical slash-normalized source identity for cross-platform joins."""

        return source_path_text(self.path)

    @cached_property
    def resolved_file_path(self) -> str:
        """Canonical absolute source identity for filesystem comparisons."""

        return resolved_source_path_text(self.path)


def source_path_is_package_init(path: str | PathLike[str]) -> bool:
    """Whether the source at ``path`` is a package's own module: the one place
    a path's file name decides it."""

    return PurePath(source_path_text(path)).name in (PACKAGE_INIT_FILE_NAME, PACKAGE_STUB_FILE_NAME)


def source_path_text(path: str | PathLike[str]) -> str:
    """Return the platform-independent textual identity of one source path."""

    return fspath(path).replace("\\", "/")


def resolved_source_path_text(path: str | PathLike[str]) -> str:
    """Return the absolute platform-independent identity of one source path."""

    return Path(path).expanduser().resolve().as_posix()


def canonical_source_mapping(
    source_by_path: Mapping[str, str],
) -> dict[str, str]:
    """Index source text by canonical path, rejecting ambiguous identities."""

    canonical_sources: dict[str, str] = {}
    original_paths: dict[str, str] = {}
    for file_path, source in source_by_path.items():
        canonical_path = source_path_text(file_path)
        previous_path = original_paths.get(canonical_path)
        if previous_path is not None:
            raise ValueError(
                "Multiple source paths resolve to the same canonical identity: "
                f"{previous_path!r} and {file_path!r}"
            )
        original_paths[canonical_path] = file_path
        canonical_sources[canonical_path] = source
    return canonical_sources


@sheddable_lru_cache(maxsize=16384)
def _is_test_path_text(path_text: str) -> bool:
    path = Path(path_text)
    parts = path.parts
    if any(part.lower() in {"test", "tests"} for part in parts):
        return True
    if "src" in parts[:-1]:
        return False
    file_name = path.name.lower()
    return any(
        fnmatchcase(file_name, pattern) for pattern in ("test_*.py", "*_test.py")
    )


@dataclass(frozen=True)
class PythonSourcePathPolicy(SemanticRecord):
    """Decide which Python source files belong to one scan."""

    include_tests: bool = True

    def allows_directory_name(self, directory_name: str) -> bool:
        # Hidden descendants are repository metadata, caches, or source-history
        # snapshots rather than members of the active Python import surface.
        # A hidden directory can still be scanned when it is itself passed as
        # the root; this boundary only prunes it from a broader tree walk.
        if directory_name.startswith("."):
            return False
        if directory_name in _IGNORED_PYTHON_TREE_DIRS:
            return False
        if directory_name.endswith((".egg-info", ".dist-info")):
            return False
        if not self.include_tests and self.is_test_directory_name(directory_name):
            return False
        return True

    def allows_file_path(self, path: Path) -> bool:
        if path.suffix != ".py":
            return False
        if path.name.startswith("."):
            return False
        if self.include_tests:
            return True
        return not self.is_test_path(path)

    @staticmethod
    def is_test_directory_name(directory_name: str) -> bool:
        return directory_name.lower() in {"test", "tests"}

    @classmethod
    def for_roots(
        cls,
        roots: Iterable[Path],
        *,
        include_tests: bool = False,
    ) -> PythonSourcePathPolicy:
        return cls(
            include_tests=include_tests or any(cls.is_test_path(root) for root in roots)
        )

    @classmethod
    def is_test_path(cls, path: Path) -> bool:
        """Test directories are explicit; filename conventions apply outside src trees.

        Product modules such as src/package/test_environment.py describe test
        infrastructure without belonging to the test suite.
        """
        return _is_test_path_text(fspath(path))

    @classmethod
    def crosses_test_to_production_boundary(
        cls,
        source_path: str | Path,
        target_path: str | Path,
    ) -> bool:
        """Whether a test module would push declarations or methods into a production module."""

        return _is_test_path_text(fspath(source_path)) and not _is_test_path_text(
            fspath(target_path)
        )


@dataclass(frozen=True)
class DomainSourcePathPolicy(PythonSourcePathPolicy):
    """The files under a scan's roots that one change can read: the same roots
    and the same discovery, admitting fewer files. The analysis cache keys a scan
    by the files its discovery yields, so a domain scan and a full scan never
    share an entry, while each file's own entries are shared."""

    admitted: frozenset[Path] = frozenset()

    def allows_file_path(self, path: Path) -> bool:
        return super().allows_file_path(path) and path.resolve() in self.admitted


@dataclass(frozen=True)
class PythonSourcePathDiscovery:
    """Discover deterministic Python source paths for one advisor scan root."""

    root: Path
    source_policy: PythonSourcePathPolicy = field(
        default_factory=PythonSourcePathPolicy
    )

    def paths(self) -> tuple[Path, ...]:
        if self.root.is_file():
            if self.source_policy.allows_file_path(self.root):
                return (self.root,)
            return ()
        return SourceListing.of(self.root).paths(self)

    def walked_paths(self) -> tuple[Path, ...]:
        """The tree's Python files by walking it, pruning what is not source by name."""

        paths: list[Path] = []
        for directory, dirnames, filenames in os.walk(self.root):
            dirnames[:] = sorted(
                (
                    dirname
                    for dirname in dirnames
                    if self.source_policy.allows_directory_name(dirname)
                )
            )
            directory_path = Path(directory)
            for filename in sorted(filenames):
                path = directory_path / filename
                if self.source_policy.allows_file_path(path):
                    paths.append(path)
        return tuple(paths)


class SourceListing(ABC):
    """Which files under a scan root are the repository's source. A git worktree
    says so itself: every tracked file and every new one it does not ignore, in a
    hidden directory or not. A root that is no worktree, or that its worktree
    ignores (a virtualenv's site-packages), is walked."""

    @staticmethod
    def of(root: Path) -> SourceListing:
        ignored = subprocess.run(
            ["git", "-C", str(root), "check-ignore", "-q", "."],
            capture_output=True,
            check=False,
        )
        if ignored.returncode == 0:
            return WalkedSourceListing()
        tracked = subprocess.run(
            [
                "git",
                "-C",
                str(root),
                "ls-files",
                "-z",
                "--cached",
                "--",
                "*.py",
            ],
            capture_output=True,
            check=False,
        )
        if tracked.returncode != 0:
            return WalkedSourceListing()
        untracked = subprocess.run(
            [
                "git",
                "-C",
                str(root),
                "ls-files",
                "-z",
                "--others",
                "--exclude-standard",
                "--",
                "*.py",
            ],
            capture_output=True,
            check=False,
        )
        if untracked.returncode != 0:
            return WalkedSourceListing()
        deleted = subprocess.run(
            [
                "git",
                "-C",
                str(root),
                "ls-files",
                "-z",
                "--deleted",
                "--",
                "*.py",
            ],
            capture_output=True,
            check=False,
        )
        deleted_paths = (
            set(deleted.stdout.decode().split("\0"))
            if deleted.returncode == 0
            else set()
        )
        tracked_paths = (
            set(tracked.stdout.decode().split("\0")) - deleted_paths - {""}
        )
        untracked_paths = (
            set(untracked.stdout.decode().split("\0")) - deleted_paths - {""}
        )
        return GitSourceListing(
            tuple(sorted(tracked_paths)),
            untracked_relative_paths=tuple(sorted(untracked_paths)),
        )

    @abstractmethod
    def paths(self, discovery: PythonSourcePathDiscovery) -> tuple[Path, ...]: ...


@dataclass(frozen=True)
class WalkedSourceListing(SourceListing):
    def paths(self, discovery: PythonSourcePathDiscovery) -> tuple[Path, ...]:
        return discovery.walked_paths()


@dataclass(frozen=True)
class GitSourceListing(SourceListing):
    relative_paths: tuple[str, ...]
    untracked_relative_paths: tuple[str, ...] = ()

    def paths(self, discovery: PythonSourcePathDiscovery) -> tuple[Path, ...]:
        """The live git-listed Python files that the scan's policy admits.

        Tracked files stay admitted even inside hidden directories (such as
        `.github/scripts/`), while untracked files inside hidden or ignored
        directories (such as `unsloth_compiled_cache/.locks/`) are pruned by
        `allows_directory_name`.
        """

        policy = discovery.source_policy
        admitted: set[str] = set()
        for relative in self.relative_paths:
            if policy.allows_file_path(discovery.root / relative):
                admitted.add(relative)
        for relative in self.untracked_relative_paths:
            rel_path = Path(relative)
            if not all(
                policy.allows_directory_name(part) for part in rel_path.parts[:-1]
            ):
                continue
            if policy.allows_file_path(discovery.root / relative):
                admitted.add(relative)
        return tuple(discovery.root / relative for relative in sorted(admitted))
