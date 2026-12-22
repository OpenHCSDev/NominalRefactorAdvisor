from __future__ import annotations
from nominal_refactor_advisor.class_families.declarative import declare_member, declare_record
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
from nominal_refactor_advisor.json_reports import SemanticRecord
from nominal_refactor_advisor.resident_store import sheddable_lru_cache
_IGNORED_PYTHON_TREE_DIRS = frozenset({'.eggs', '.git', '.hg', '.mypy_cache', '.nox', '.nra-cache', '.pytest_cache', '.ruff_cache', '.tox', '.venv', '.svn', '__pycache__', 'build', 'dist', 'htmlcov', 'node_modules', 'site-packages', 'unsloth_compiled_cache', 'venv'})
PACKAGE_INIT_FILE_NAME = '__init__.py'
"The file a package directory's own module is read from."
STUB_SUFFIX = '.pyi'
PACKAGE_STUB_FILE_NAME = f'__init__{STUB_SUFFIX}'
"The stub that states a package's own module beside its `__init__.py`."

def python_source_cache_signature(source: str) -> str: return hashlib.blake2s(source.encode('utf-8'), digest_size=16).hexdigest()
SourceRoot = declare_record('SourceRoot', [('root', 'Path'), ('resolved_root', 'Path'), ('mode', 'int')], namespace={'admit': classmethod(lambda cls, root: cls(root, root.resolve(strict=True), root.stat().st_mode))})
ModuleNameSite = declare_record('ModuleNameSite', [('module', 'str'), ('name', 'str'), ('file_path', 'str'), ('lineno', 'int')])
SourceFileIdentity = declare_member('SourceFileIdentity', (ABC,), _annotations={'path': 'Path'}, is_package_init=property(lambda self: source_path_is_package_init(self.path)), file_path=cached_property(lambda self: source_path_text(self.path)), resolved_file_path=cached_property(lambda self: resolved_source_path_text(self.path)))

def source_path_is_package_init(path: str | PathLike[str]) -> bool: return PurePath(source_path_text(path)).name in (PACKAGE_INIT_FILE_NAME, PACKAGE_STUB_FILE_NAME)

def source_path_text(path: str | PathLike[str]) -> str: return fspath(path).replace('\\', '/')

def resolved_source_path_text(path: str | PathLike[str]) -> str: return Path(path).expanduser().resolve().as_posix()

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
    if any((part.lower() in {'test', 'tests'} for part in parts)): return True
    if 'src' in parts[:-1]: return False
    file_name = path.name.lower()
    return any((fnmatchcase(file_name, pattern) for pattern in ('test_*.py', '*_test.py')))
PythonSourcePathPolicy = declare_record('PythonSourcePathPolicy', [('include_tests', 'bool', True)], _bases=(SemanticRecord,), namespace={'allows_directory_name': lambda self, directory_name: not (directory_name.startswith('.') or directory_name in _IGNORED_PYTHON_TREE_DIRS or directory_name.endswith(('.egg-info', '.dist-info')) or (not self.include_tests and self.is_test_directory_name(directory_name))), 'allows_file_path': lambda self, path: False if path.suffix != '.py' or path.name.startswith('.') else True if self.include_tests else not self.is_test_path(path), 'is_test_directory_name': staticmethod(lambda directory_name: directory_name.lower() in {'test', 'tests'}), 'for_roots': classmethod(lambda cls, roots, *, include_tests=False: cls(include_tests=include_tests or any((cls.is_test_path(root) for root in roots)))), 'is_test_path': classmethod(lambda cls, path: _is_test_path_text(fspath(path))), 'crosses_test_to_production_boundary': classmethod(lambda cls, source_path, target_path: _is_test_path_text(fspath(source_path)) and (not _is_test_path_text(fspath(target_path))))})

@dataclass(frozen=True)
class DomainSourcePathPolicy(PythonSourcePathPolicy):
    admitted: frozenset[Path] = frozenset()
    def allows_file_path(self, path: Path) -> bool: return super().allows_file_path(path) and path.resolve() in self.admitted

@dataclass(frozen=True)
class PythonSourcePathDiscovery:
    root: Path
    source_policy: PythonSourcePathPolicy = field(default_factory=PythonSourcePathPolicy)
    def paths(self) -> tuple[Path, ...]: return ((self.root,) if self.source_policy.allows_file_path(self.root) else ()) if self.root.is_file() else SourceListing.of(self.root).paths(self)
    def walked_paths(self) -> tuple[Path, ...]:
        paths: list[Path] = []
        for directory, dirnames, filenames in os.walk(self.root):
            dirnames[:] = sorted((dirname for dirname in dirnames if self.source_policy.allows_directory_name(dirname)))
            directory_path = Path(directory)
            paths.extend((path for filename in sorted(filenames) if self.source_policy.allows_file_path((path := (directory_path / filename)))))
        return tuple(paths)

class SourceListing(ABC):
    @staticmethod
    def of(root: Path) -> SourceListing:
        if subprocess.run(['git', '-C', str(root), 'check-ignore', '-q', '.'], capture_output=True, check=False).returncode == 0 or (tracked := subprocess.run(['git', '-C', str(root), 'ls-files', '-z', '--cached', '--', '*.py'], capture_output=True, check=False)).returncode != 0 or (untracked := subprocess.run(['git', '-C', str(root), 'ls-files', '-z', '--others', '--exclude-standard', '--', '*.py'], capture_output=True, check=False)).returncode != 0:
            return WalkedSourceListing()
        deleted = subprocess.run(['git', '-C', str(root), 'ls-files', '-z', '--deleted', '--', '*.py'], capture_output=True, check=False)
        deleted_paths = set(deleted.stdout.decode().split('\x00')) if deleted.returncode == 0 else set()
        return GitSourceListing(tuple(sorted(set(tracked.stdout.decode().split('\x00')) - deleted_paths - {''})), untracked_relative_paths=tuple(sorted(set(untracked.stdout.decode().split('\x00')) - deleted_paths - {''})))
    @abstractmethod
    def paths(self, discovery: PythonSourcePathDiscovery) -> tuple[Path, ...]: ...
WalkedSourceListing = declare_record('WalkedSourceListing', _bases=(SourceListing,), namespace={'paths': lambda self, discovery: discovery.walked_paths()})

@dataclass(frozen=True)
class GitSourceListing(SourceListing):
    relative_paths: tuple[str, ...]
    untracked_relative_paths: tuple[str, ...] = ()
    def paths(self, discovery: PythonSourcePathDiscovery) -> tuple[Path, ...]:
        policy = discovery.source_policy
        admitted: set[str] = {relative for relative in self.relative_paths if policy.allows_file_path(discovery.root / relative)}
        admitted.update((relative for relative in self.untracked_relative_paths if all((policy.allows_directory_name(part) for part in Path(relative).parts[:-1])) if policy.allows_file_path(discovery.root / relative)))
        return tuple((discovery.root / relative for relative in sorted(admitted)))
