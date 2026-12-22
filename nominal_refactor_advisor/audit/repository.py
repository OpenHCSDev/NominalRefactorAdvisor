from __future__ import annotations
from nominal_refactor_advisor.class_families.declarative import declare_record
import io
import subprocess
import tokenize
import tomllib
from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass
from functools import cache, cached_property
from pathlib import Path, PurePosixPath
from typing import ClassVar, Self
from nominal_refactor_advisor.audit.family import Family
from nominal_refactor_advisor.audit.measures import Measured, MeasuredRevisions, ParseOutcome, Tally, Unparsed, scoped
Commit = declare_record('Commit', [('sha', 'str'), ('time', 'int'), ('subject', 'str'), ('format', 'ClassVar[str]', '--format=%h%x00%ct%x00%s')], namespace={'listed': classmethod(lambda cls, log: tuple((cls(sha, int(time), subject) for line in log.decode().splitlines() for sha, time, subject in (line.split('\x00', 2),))))})
GIT_SOURCE_VIRTUAL_DIR = '.nra-git-source'

@dataclass(frozen=True)
class Repository:
    path: Path
    @classmethod
    def virtual_source_root(cls, repository_path: Path, revision: str) -> Path: return repository_path / GIT_SOURCE_VIRTUAL_DIR / revision
    @classmethod
    def virtual_source_text(cls, path: Path) -> str | None:
        if GIT_SOURCE_VIRTUAL_DIR not in (parts := path.parts) or (marker_index := parts.index(GIT_SOURCE_VIRTUAL_DIR)) + 2 >= len(parts): return None
        repo_path = Path(*parts[:marker_index])
        revision = parts[marker_index + 1]
        relative = PurePosixPath(*parts[marker_index + 2:]).as_posix()
        try: return None if relative not in (repository := cls(repo_path)).python_paths(revision, '.') else repository.source(revision, relative)
        except (OSError, RuntimeError, ValueError): return None
    def _run(self, *args: str, input: bytes=b'') -> bytes:
        if (result := subprocess.run(['git', '-C', str(self.path), *args], input=input, capture_output=True, timeout=20)).returncode != 0: raise RuntimeError(f"git {' '.join(args)}: {result.stderr.decode().strip()}")
        return result.stdout
    @staticmethod
    def python(path: str) -> bool: return path.endswith(".py")
    def blob(self, ref: str, path: str) -> bytes: return self._run("show", f"{ref}:{path}")
    def identity(self, ref: str, path: str) -> str: return entry.split(b'\t', 1)[0].split()[2].decode() if (entry := self._run('--literal-pathspecs', 'ls-tree', ref, '--', path)) else ''
    def tracks(self, ref: str, path: str) -> bool: return bool(self.identity(ref, path))
    def has(self, commit: str) -> bool: return self._run('cat-file', '--batch-check=%(objecttype)', input=f'{commit}\n'.encode()).split() == [b'commit']
    def contents(self, ref: str, path: str) -> bytes: return self.blob(ref, path) if self.tracks(ref, path) else b""
    def source(self, ref: str, path: str) -> str: return self.blob(ref, path).decode()
    def tree(self, ref: str) -> str: return self._run("rev-parse", f"{ref}^{{tree}}").decode().strip()
    def revision(self, ref: str) -> str: return self._run('rev-parse', '--verify', '--end-of-options', f'{ref}^{{commit}}').decode().strip()
    def extract(self, ref: str, into: Path, *paths: str) -> None:
        archive = self._run("archive", ref, *(("--", *paths) if paths else ()))
        subprocess.run(["tar", "-x", "-C", str(into)], input=archive, check=True, timeout=60)
    # Listings are read once per process: the measures pass commit identities, whose trees
    # never change.
    @cache
    def python_paths(self, ref: str, root: str) -> frozenset[str]: return frozenset((path for path in self._run('ls-tree', '-rz', '--name-only', ref, '--', root).decode().split('\x00') if self.python(path)))
    @cache
    def production_paths(self, ref: str) -> frozenset[str]:
        tests = at(self, ref)
        return frozenset((path for path in self.python_paths(ref, '.') if not any((Path(path).is_relative_to(tree) for tree in tests))))
    def blobs(self, ref: str, selected: set[str]) -> dict[str, str]:
        if not selected: return {}
        tree = self._run("--literal-pathspecs", "ls-tree", "-rz", ref, "--", *sorted(selected))
        identities = {}
        for entry in tree.split(b"\0"):
            if entry:
                metadata, path = entry.split(b"\t", 1)
                _, kind, identity = metadata.split()
                if kind != b"blob": raise ValueError(f"Expected a source blob at {path!r}")
                identities[path.decode()] = identity.decode()
        if identities.keys() != selected: raise ValueError("Git omitted a selected path")
        return identities
    def sources(self, ref: str, selected: set[str]) -> list[tuple[str, bytes]]:
        if not selected: return []
        identities = {path: identity.encode() for path, identity in self.blobs(ref, selected).items()}
        objects = dict.fromkeys(identities.values())
        stream = io.BytesIO(self._run('cat-file', '--batch', input=b'\n'.join(objects) + b'\n'))
        blobs = {}
        for identity in objects:
            recorded, kind, size = stream.readline().split()
            if recorded != identity or kind != b'blob': raise ValueError('Git returned an unrelated object')
            if len((content := stream.read((length := int(size))))) != length or stream.read(1) != b'\n': raise ValueError('Git returned an incomplete object')
            blobs[identity] = content
        if stream.read(1): raise ValueError('Git returned unrequested objects')
        return [(path, blobs[identities[path]]) for path in sorted(selected)]
    def merge_base(self, a: str, b: str) -> str: return self._run("merge-base", a, b).decode().strip()
    def merges(self, since: str, rev: str) -> tuple[Commit, ...]: return Commit.listed(self._run('log', '--first-parent', '--merges', '--reverse', Commit.format, f'{since}..{rev}'))
    def added_at(self, rev: str, path: str) -> Commit: return Commit.listed(self._run('log', '--first-parent', '--diff-filter=A', Commit.format, rev, '--', path))[-1]
    def changes(self, base: str, head: str, root: str='.') -> tuple[Change, ...]: return tuple(Change.listed(iter(self._run('diff', '--find-renames', '--name-status', '-z', base, head, '--', root).split(b'\x00')[:-1])))
    def python_changes(self, base: str, head: str, root: str) -> tuple[Change, ...]: return tuple(change for change in self.changes(base, head, root) if self.python(change.path))
    def changed_lines(self, base: str, head: str, path: str) -> frozenset[int]:
        patch = self._run('diff', '--no-renames', '--no-ext-diff', '--no-textconv', '--no-color', '--unified=0', '--inter-hunk-context=0', base, head, '--', path)
        lines: set[int] = set()
        for header in patch.decode().splitlines():
            if header.startswith('@@ '):
                span = header.split()[2].removeprefix('+').split(',')
                start = int(span[0])
                lines.update(range(start, start + (int(span[1]) if len(span) == 2 else 1)))
        return frozenset(lines)

class Change(Family, ABC, root=True):
    path: str
    # How many paths git lists for this status: a move or a copy names its source too.
    arity: ClassVar[int] = 1
    @staticmethod
    def listed(fields: Iterator[bytes]) -> Iterator[Change]:
        for status in fields:
            member = Change.decode(status[:1].decode())
            yield member.from_paths([next(fields).decode() for _ in range(member.arity)])
    @classmethod
    @abstractmethod
    def from_paths(cls, paths: list[str]) -> Change: ...
    def before(self, census: MeasuredRevisions, base: str) -> ParseOutcome: return census.measure(base, self.path)
    def after(self, census: MeasuredRevisions, rev: str) -> ParseOutcome: return census.measure(rev, self.path)
    def touched(self) -> tuple[str, ...]: return (self.path,)
    def moved(self) -> tuple[tuple[str, str], ...]: return ()
    def added(self) -> tuple[str, ...]: return ()
    def delta(self, census: MeasuredRevisions, base: str, rev: str) -> ParseOutcome:
        before, after = self.before(census, base), self.after(census, rev)
        match before, after:
            case Measured(tally=old), Measured(tally=new): return Measured(self.path, after.code_lines, new - old)
            case Unparsed() as failed, _: return failed
            case _, failed: return failed

def _absent(path: str) -> ParseOutcome: return Measured(path, 0, Tally())

@dataclass(frozen=True)
class SinglePathChange(Change, abstract=True):
    path: str
    @classmethod
    def from_paths(cls, paths: list[str]) -> Self: return cls(paths[-1])

@dataclass(frozen=True)
class Added(SinglePathChange, name='A'):
    def before(self, census: MeasuredRevisions, base: str) -> ParseOutcome: return _absent(self.path)
    def added(self) -> tuple[str, ...]: return (self.path,)

@dataclass(frozen=True)
class Copied(Added, name='C'):
    source: str = ''
    arity = 2
    @classmethod
    def from_paths(cls, paths: list[str]) -> Copied: return cls(paths[-1], paths[0])

@dataclass(frozen=True)
class Modified(SinglePathChange, name='M'): pass

@dataclass(frozen=True)
class TypeChanged(Modified, name='T'): pass

@dataclass(frozen=True)
class Renamed(Change, name='R'):
    old: str
    path: str
    arity = 2
    @classmethod
    def from_paths(cls, paths: list[str]) -> Renamed: return cls(paths[0], paths[-1])
    def before(self, census: MeasuredRevisions, base: str) -> ParseOutcome: return census.measure(base, self.old)
    def touched(self) -> tuple[str, ...]: return (self.old, self.path)
    def moved(self) -> tuple[tuple[str, str], ...]: return ((self.old, self.path),)

@dataclass(frozen=True)
class Deleted(SinglePathChange, name='D'):
    def after(self, census: MeasuredRevisions, rev: str) -> ParseOutcome: return _absent(self.path)

file = 'pyproject.toml'
table = ('tool', 'pytest', 'ini_options')
key = 'testpaths'

def at(repo: Repository, ref: str) -> tuple[str, ...]:
    declared = tomllib.loads(repo.contents(ref, file).decode())
    for section in table: declared = declared.get(section, {})
    return tuple(declared.get(key, ()))

@dataclass(frozen=True)
class ChangedPaths:
    touched: frozenset[str]
    moved: tuple[tuple[str, str], ...]
    @cached_property
    def destinations(self) -> dict[str, str]: return dict(self.moved)
    def at_head(self, path: str) -> str: return self.destinations.get(path, path)
    @staticmethod
    @cache
    def of(repo: Repository, base: str, head: str) -> ChangedPaths:
        changes = repo.changes(base, head)
        return ChangedPaths(frozenset((path for change in changes for path in change.touched())), tuple((move for change in changes for move in change.moved())))

ChangedSource = declare_record('ChangedSource', [('path', 'str'), ('source', 'bytes'), ('lines', 'frozenset[int]'), ('base_source', 'bytes')], namespace={'head': cached_property(lambda self: scoped(self.source, self.path)), 'base': cached_property(lambda self: scoped(self.base_source, self.path)), 'tokens': cached_property(lambda self: tuple(tokenize.tokenize(io.BytesIO(self.source).readline))), 'read': classmethod(lambda cls, repo, base, head, path: cls(path, repo.blob(head, path), repo.changed_lines(base, head, path), repo.contents(base, path))), 'departed': classmethod(lambda cls, repo, base, head, path: cls(path, repo.contents(head, path), frozenset(), repo.blob(base, path)))})
