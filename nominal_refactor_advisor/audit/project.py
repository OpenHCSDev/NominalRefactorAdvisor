from __future__ import annotations
import hashlib
import importlib.metadata
import os
import pickle
import subprocess
import sys
import tempfile
import time
import types
import typing
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable
from concurrent.futures import Executor
from dataclasses import dataclass, field
from pathlib import Path
from nominal_refactor_advisor.json_reports import DataclassJsonReport
from nominal_refactor_advisor.audit.measures import MechanismOwners
from nominal_refactor_advisor.audit.repository import Repository
AUDIT_PACKAGE = Path(__file__).resolve().parent

@dataclass(frozen=True)
class StoredFormat(DataclassJsonReport):
    version: int
    fields: dict[object, object]
    """Each stored key's JSON schema, where every nested `required` list is sorted: two
    schemas are equal exactly when they require the same keys."""
    required: frozenset[str]
    """The keys every record carries: a set, because declaring a field in a parent class
    reorders a schema's list without changing what is written."""
    # The JSON Schema keywords whose value maps names to schemas, so its keys are names and
    # never the `required` keyword.
    named: typing.ClassVar[frozenset[str]] = frozenset({"properties", "patternProperties", "$defs"})
    # The JSON Schema keywords that document a schema without constraining what is written, so
    # renaming a type's description is never a format change.
    annotations: typing.ClassVar[frozenset[str]] = frozenset(
        {"description", "title", "examples", "$comment"})
    # The JSON Schema keywords whose value is record data, not a schema: kept as written, so a
    # default holding a `required` key is never read as one.
    data: typing.ClassVar[frozenset[str]] = frozenset({"default", "enum", "const"})
    # The JSON Schema keywords listing alternatives: a value valid under any one of them is
    # valid, so a format listing more alternatives still reads every earlier record.
    alternatives: typing.ClassVar[frozenset[str]] = frozenset({"oneOf", "anyOf"})
    # The name-to-schema keywords a format may extend: a property every earlier record omitted
    # is optional while the object's `required` keys stay the same, and a definition nothing
    # earlier referenced constrains no earlier record.
    extensible: typing.ClassVar[frozenset[str]] = frozenset({"properties", "$defs"})
    @classmethod
    def declared(cls, version: int, fields: dict[object, object], required: Iterable[str]) -> StoredFormat: return cls(version, cls.names(fields), frozenset(required))
    @classmethod
    def names(cls, schemas: dict[object, object]) -> dict[object, object]: return {name: cls.unordered(schema) for name, schema in schemas.items()}
    @classmethod
    def unordered(cls, schema: object) -> object:
        match schema:
            case dict():
                return {key: value if key in cls.data else sorted(value) if key == 'required' else cls.names(value) if key in cls.named else cls.unordered(value) for key, value in schema.items() if key not in cls.annotations}
            case list(): return [cls.unordered(item) for item in schema]
        return schema
    def widens(self, earlier: StoredFormat) -> bool: return not self.narrowed(earlier)
    def narrowed(self, earlier: StoredFormat) -> tuple[str, ...]: return (*(('required',) if self.required != earlier.required else ()), *(str(name) for name, schema in earlier.fields.items() if name not in self.fields or not self.accepts(self.fields[name], schema)))
    @classmethod
    def accepts(cls, later: object, earlier: object) -> bool:
        match (later, earlier):
            case [dict(), dict()] if later.keys() == earlier.keys():
                return all((cls.accepts_options(later[key], earlier[key]) if key in cls.alternatives else cls.accepts_names(later[key], earlier[key]) if key in cls.extensible else cls.accepts(later[key], earlier[key]) for key in earlier))
        return later == earlier
    @classmethod
    def accepts_options(cls, later: object, earlier: object) -> bool:
        match later, earlier:
            case list(), list(): return all(any(cls.accepts(option, old) for option in later) for old in earlier)
        return later == earlier
    @classmethod
    def accepts_names(cls, later: object, earlier: object) -> bool:
        match (later, earlier):
            case [dict(), dict()]: return all((name in later and cls.accepts(later[name], schema) for name, schema in earlier.items()))
        return later == earlier

@dataclass(frozen=True)
class Project[Guard](MechanismOwners, Repository, ABC):
    retention_days: typing.ClassVar[int] = 14
    code: bytes = field(init=False, repr=False, compare=False)
    @abstractmethod
    def pool(self, workers: int) -> Executor: """The process pool a comparison runs its parts in. Workers are forked, so they start from the measures this process already imported."""
    @abstractmethod
    def run(self, command: tuple[str, ...], *, cwd: Path, env: dict[str, str], timeout: float) -> subprocess.CompletedProcess[bytes]: """One checker or probe process, collected with its output."""
    @abstractmethod
    def lock_owners(self) -> tuple[str, ...]: """The modules that own locking; a lock call inside one is the owner's own."""
    @abstractmethod
    def lock_functions(self) -> frozenset[str]: """The project's own lock functions, by name."""
    @abstractmethod
    def absence_boundaries(self) -> tuple[Callable[..., object], ...]: """Decorators marking a boundary where absence meets the outside, a decoder reading foreign values or an encoder writing them; the marked body is the boundary."""
    @abstractmethod
    def mechanism_modules(self) -> frozenset[Path]: """The modules that own codec and schema behaviour, by repository path."""
    def owns_mechanism(self, path: str) -> bool: return Path(path) in self.mechanism_modules()
    @abstractmethod
    def selecting_calls(self) -> frozenset[str]: """The project's calls that select a family member by its spelled name."""
    @abstractmethod
    def stored_formats(self, ref: str, root: str, changed: set[str]) -> dict[str, StoredFormat]: """Each versioned record in the changed modules, read by that revision's own code."""
    @abstractmethod
    def carried(self, base: str, head: str) -> bool: """Whether the change adds a step that rewrites stored records into their new format."""
    @abstractmethod
    def guard_roots(self) -> frozenset[str]: """The source roots that declare the project's standing guards."""
    @abstractmethod
    def failing_guards(self, commit: str) -> frozenset[type[Guard]]: """Each standing guard that does not hold at a commit."""
    @abstractmethod
    def guard_sites(self, head: str, guard: type[Guard]) -> tuple[str, ...]: """Where a guard fails at the head, or its description when it names no site."""
    def __post_init__(self) -> None: object.__setattr__(self, 'code', self.measuring_code())
    @abstractmethod
    def cache_directory(self) -> Path: """Where results that are pure functions of content are kept between runs."""
    @abstractmethod
    def source_roots(self) -> tuple[Path, ...]: """The directories of the project's own measuring code; a loaded module under one is part of every cached result's key."""
    def beside(self, use: str) -> Path: return (directory := self.cache_directory()).with_name(f'{directory.name}-{use}')
    def measuring_sources(self) -> tuple[Path, ...]:
        roots = self.source_roots()
        origins = (Path(origin).resolve() for module in list(sys.modules.values()) if isinstance(module, types.ModuleType) and (origin := module.__dict__.get('__file__')))
        return tuple(sorted({path for path in origins if any((path.is_relative_to(root) for root in roots))} | {path.resolve() for path in AUDIT_PACKAGE.rglob('*.py')}))
    def measuring_code(self) -> bytes:
        digest = hashlib.sha256(f'{sys.version}\x00{__name__}'.encode())
        for installed in sorted((f"{dist.name}={dist.version}\x00{dist.read_text('direct_url.json')}" for dist in importlib.metadata.distributions())): digest.update(b'\x00' + installed.encode())
        for path in self.measuring_sources(): digest.update(b'\x00' + str(path).encode() + b'\x00' + path.read_bytes())
        return digest.digest()
    def cached(self, *parts: str) -> Path:
        identity = hashlib.sha256(b'\x00'.join((self.code, *(part.encode() for part in parts)))).hexdigest()
        return self.cache_directory() / identity[:2] / identity
    def stored(self, *parts: str) -> tuple[object, ...]:
        if not (path := self.cached(*parts)).is_file(): return ()
        os.utime(path)
        return (pickle.loads(path.read_bytes()),)
    def prune(self) -> None:
        horizon = time.time() - self.retention_days * 86400
        for path in self.cache_directory().glob('*/*'):
            if path.stat().st_mtime < horizon: path.unlink(missing_ok=True)
    def store[Value](self, value: Value, *parts: str) -> Value:
        path = self.cached(*parts)
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as staged: staged.write(pickle.dumps(value))
        os.replace(staged.name, path)
        return value
    def memo[Value](self, compute: Callable[[], Value], *parts: str) -> Value:
        for value in self.stored(*parts): return typing.cast(Value, value)
        return self.store(compute(), *parts)
