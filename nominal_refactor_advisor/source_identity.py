from __future__ import annotations
from nominal_refactor_advisor.case_root import SemanticRecord
import hashlib
import os
import subprocess
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field
from fnmatch import fnmatchcase
from functools import cached_property
from os import PathLike, fspath
from pathlib import Path, PurePath
from nominal_refactor_advisor.resident_store import sheddable_lru_cache
from functools import partial
_IGNORED_PYTHON_TREE_DIRS = frozenset({'.eggs', '.git', '.hg', '.mypy_cache', '.nox', '.nra-cache', '.pytest_cache', '.ruff_cache', '.tox', '.venv', '.svn', '__pycache__', 'build', 'dist', 'htmlcov', 'node_modules', 'site-packages', 'unsloth_compiled_cache', 'venv'})
PACKAGE_INIT_FILE_NAME = '__init__.py'
"The file a package directory's own module is read from."
STUB_SUFFIX = '.pyi'
PACKAGE_STUB_FILE_NAME = f'__init__{STUB_SUFFIX}'
"The stub that states a package's own module beside its `__init__.py`."

def python_source_cache_signature(source: str) -> str:
    return hashlib.blake2s(source.encode('utf-8'), digest_size=16).hexdigest()

@dataclass(frozen=True)
class SourceRoot:
    root: Path
    resolved_root: Path
    mode: int

    @classmethod
    def admit(cls, root):
        return cls(root, root.resolve(strict=True), root.stat().st_mode)

@dataclass(frozen=True)
class ModuleNameSite:
    module: str
    name: str
    file_path: str
    lineno: int

class SourceFileIdentity(ABC):
    path: Path

    @property
    def is_package_init(self):
        return source_path_is_package_init(self.path)

    @cached_property
    def file_path(self):
        return source_path_text(self.path)

    @cached_property
    def resolved_file_path(self):
        return resolved_source_path_text(self.path)

def source_path_is_package_init(path: str | PathLike[str]) -> bool:
    return PurePath(source_path_text(path)).name in (PACKAGE_INIT_FILE_NAME, PACKAGE_STUB_FILE_NAME)

def source_path_text(path: str | PathLike[str]) -> str:
    return fspath(path).replace('\\', '/')

def resolved_source_path_text(path: str | PathLike[str]) -> str:
    return Path(path).expanduser().resolve().as_posix()

def canonical_source_mapping(source_by_path: Mapping[str, str]) -> dict[str, str]:
    canonical_sources: dict[str, str] = {}
    original_paths: dict[str, str] = {}
    for file_path, source in source_by_path.items():
        if (previous_path := original_paths.get((canonical_path := source_path_text(file_path)))) is not None:
            raise ValueError(f'Multiple source paths resolve to the same canonical identity: {previous_path!r} and {file_path!r}')
        original_paths[canonical_path] = file_path
        canonical_sources[canonical_path] = source
    return canonical_sources

@sheddable_lru_cache(maxsize=16384)
def _is_test_path_text(path_text: str) -> bool:
    path = Path(path_text)
    parts = path.parts
    if any((part.lower() in {'test', 'tests'} for part in parts)):
        return True
    if 'src' in parts[:-1]:
        return False
    file_name = path.name.lower()
    return any((fnmatchcase(file_name, pattern) for pattern in ('test_*.py', '*_test.py')))

@dataclass(frozen=True)
class PythonSourcePathPolicy(SemanticRecord):
    include_tests: bool = True

    def allows_directory_name(self, directory_name):
        return not (directory_name.startswith('.') or directory_name in _IGNORED_PYTHON_TREE_DIRS or directory_name.endswith(('.egg-info', '.dist-info')) or (not self.include_tests and self.is_test_directory_name(directory_name)))

    def allows_file_path(self, path):
        return False if path.suffix != '.py' or path.name.startswith('.') else True if self.include_tests else not self.is_test_path(path)

    @staticmethod
    def is_test_directory_name(directory_name):
        return directory_name.lower() in {'test', 'tests'}

    @classmethod
    def for_roots(cls, roots, *, include_tests=False):
        return cls(include_tests=include_tests or any((cls.is_test_path(root) for root in roots)))

    @classmethod
    def is_test_path(cls, path):
        return _is_test_path_text(fspath(path))

    @classmethod
    def crosses_test_to_production_boundary(cls, source_path, target_path):
        return _is_test_path_text(fspath(source_path)) and (not _is_test_path_text(fspath(target_path)))

@dataclass(frozen=True)
class DomainSourcePathPolicy(PythonSourcePathPolicy):
    admitted: frozenset[Path] = frozenset()

    def allows_file_path(self, path: Path) -> bool:
        return super().allows_file_path(path) and path.resolve() in self.admitted

@dataclass(frozen=True)
class PythonSourcePathDiscovery:
    root: Path
    source_policy: PythonSourcePathPolicy = field(default_factory=PythonSourcePathPolicy)

    def paths(self) -> tuple[Path, ...]:
        return ((self.root,) if self.source_policy.allows_file_path(self.root) else ()) if self.root.is_file() else SourceListing.of(self.root).paths(self)

    def walked_paths(self) -> tuple[Path, ...]:
        paths: list[Path] = []
        for directory, dirnames, filenames in os.walk(self.root):
            dirnames[:] = sorted((dirname for dirname in dirnames if self.source_policy.allows_directory_name(dirname)))
            directory_path = Path(directory)
            paths.extend((path for filename in sorted(filenames) if self.source_policy.allows_file_path((path := (directory_path / filename)))))
        return tuple(paths)

@dataclass(frozen=True, kw_only=True)
class SourceListing(ABC):

    @staticmethod
    def of(root: Path) -> SourceListing:
        if subprocess.run(['git', '-C', str(root), 'check-ignore', '-q', '.'], capture_output=True, check=False).returncode == 0 or (tracked := subprocess.run(['git', '-C', str(root), 'ls-files', '-z', '--cached', '--', '*.py'], capture_output=True, check=False)).returncode != 0 or (untracked := subprocess.run(['git', '-C', str(root), 'ls-files', '-z', '--others', '--exclude-standard', '--', '*.py'], capture_output=True, check=False)).returncode != 0:
            return WalkedSourceListing()
        deleted = subprocess.run(['git', '-C', str(root), 'ls-files', '-z', '--deleted', '--', '*.py'], capture_output=True, check=False)
        deleted_paths = set(deleted.stdout.decode().split('\x00')) if deleted.returncode == 0 else set()
        return GitSourceListing(tuple(sorted(set(tracked.stdout.decode().split('\x00')) - deleted_paths - {''})), untracked_relative_paths=tuple(sorted(set(untracked.stdout.decode().split('\x00')) - deleted_paths - {''})))
    _state: tuple[object, ...] = ()
    _fn_paths: object = None

    def paths(self, discovery: PythonSourcePathDiscovery) -> tuple[Path, ...]:
        return self._fn_paths(self, discovery)

def _walkedsourcelisting_paths(self: SourceListing, discovery: PythonSourcePathDiscovery) -> tuple[Path, ...]:
    return discovery.walked_paths()
WalkedSourceListing = partial(SourceListing, _fn_paths=_walkedsourcelisting_paths)

def _gitsourcelisting_paths(self, discovery: PythonSourcePathDiscovery) -> tuple[Path, ...]:
    policy = discovery.source_policy
    admitted: set[str] = {relative for relative in self._state[0] if policy.allows_file_path(discovery.root / relative)}
    admitted.update((relative for relative in self._state[1] if all((policy.allows_directory_name(part) for part in Path(relative).parts[:-1])) if policy.allows_file_path(discovery.root / relative)))
    return tuple((discovery.root / relative for relative in sorted(admitted)))

def GitSourceListing(relative_paths: tuple[str, ...], untracked_relative_paths: tuple[str, ...]=()) -> SourceListing:
    return SourceListing(_state=(relative_paths, untracked_relative_paths), _fn_paths=_gitsourcelisting_paths)
