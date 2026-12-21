"""AST parsing, registration, and collection substrate.

This module provides the reusable machinery that turns Python source into parsed
modules, registered observation/spec families, and collected semantic shapes.
Most higher-level detectors depend on this substrate rather than walking raw ASTs
directly.
"""

from __future__ import annotations

import ast
import weakref
import atexit
import __future__
from array import array
import copy
from contextlib import contextmanager
from contextvars import ContextVar
import ctypes
import hashlib
import io
import gc
import os
import pickle
import re
import sqlite3
import sys
import threading
import tokenize
import zlib
from abc import ABC, abstractmethod
from collections import OrderedDict
from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, fields, is_dataclass, replace
from enum import Enum, StrEnum
from functools import cache, cached_property
from pathlib import Path, PurePath
from types import EllipsisType
from typing import (
    BinaryIO,
    Callable,
    ClassVar,
    Generic,
    Self,
    TypeAlias,
    TypeVar,
    cast,
)

from metaclass_registry import AutoRegisterMeta

from nominal_refactor_advisor.ast_field_decoders import (
    ParameterAnnotations,
    declared_annotations,
    declared_type_expressions,
)
from nominal_refactor_advisor.builtin_calls import BuiltinCall, BuiltinCallName
from nominal_refactor_advisor.foreign_family import FunctionDefinition
from nominal_refactor_advisor.interpreter import PythonVersion
from nominal_refactor_advisor.ast_projection import CallKeywords, StatementValue
from nominal_refactor_advisor.ast_projection import (
    AstNameFamily,
    ExpressionReference,
)
from nominal_refactor_advisor.cache_checkout import CheckoutRelocation
from nominal_refactor_advisor.cache_paths import (
    ParseCacheDirectory,
    default_parse_cache_dir,
)
from nominal_refactor_advisor.cache_paths import open_wal_sqlite
from nominal_refactor_advisor.resident_store import (
    ExecutionCancelToken,
    ResidentRepoStore,
    ResidentWeightedValue,
)
from nominal_refactor_advisor.case_root import Case
from nominal_refactor_advisor.collection_algebra import (
    UniqueIdentityIndexAuthority,
    sorted_tuple,
)
from nominal_refactor_advisor.deadline import scan_deadline_checkpoint
from nominal_refactor_advisor.implementation_identity import (
    ImplementationSource,
    declaration_implementation_module_names,
)
from nominal_refactor_advisor.lexical_bindings import (
    FunctionAnnotationVisitor,
    ImportBoundNameProjection as ImportBoundNameProjection,
    ImportedNameOrigin as ImportedNameOrigin,
    LEXICAL_SCOPE_BINDING_AUTHORITY as LEXICAL_SCOPE_BINDING_AUTHORITY,
    LexicalScopeBindingAuthority as LexicalScopeBindingAuthority,
)
from nominal_refactor_advisor.module_path_record import ModulePathRecord
from nominal_refactor_advisor.native_compilation import (
    NativeCreationBackend,
    NativePythonCompilation,
)
from nominal_refactor_advisor.native_declarations import NativeLanguageFeature
from nominal_refactor_advisor.native_syntax import NativePythonSyntaxIndex
from nominal_refactor_advisor.observation_graph import (
    ObservationGraph,
    StructuralExecutionLevel,
    StructuralObservation,
    StructuralObservationCarrier,
    collect_structural_observations,
)
from nominal_refactor_advisor.observation_shapes import (
    BuilderCallShape,
    DynamicMethodInjectionObservation,
    FieldObservation,
    FieldOriginKind,
    LiteralDispatchObservation,
    LiteralKind,
    SentinelTypeObservation,
)
from nominal_refactor_advisor.python_module_identity import (
    PythonModulePathIdentity as PythonModulePathIdentity,
    python_module_name_is_importable as python_module_name_is_importable,
)
from nominal_refactor_advisor.registry_identity import (
    RegistryProtocolMixin,
)
from nominal_refactor_advisor.scan_cache import ScanCache
from nominal_refactor_advisor.source_geometry import SourceLineSegmentAuthority
from nominal_refactor_advisor.source_identity import (
    DomainSourcePathPolicy as DomainSourcePathPolicy,
    GitSourceListing as GitSourceListing,
    PACKAGE_INIT_FILE_NAME,
    PythonSourcePathDiscovery as PythonSourcePathDiscovery,
    PythonSourcePathPolicy as PythonSourcePathPolicy,
    SourceListing as SourceListing,
    WalkedSourceListing as WalkedSourceListing,
    _IGNORED_PYTHON_TREE_DIRS as _IGNORED_PYTHON_TREE_DIRS,
    python_source_cache_signature as python_source_cache_signature,
    resolved_source_path_text,
)
from nominal_refactor_advisor.semantic_match import GuardedEffectStep, Maybe, as_ast, named_value_binding, single_item
from nominal_refactor_advisor.value_graph import DeclaredPickleState, StoredDataclassState
from typing import Any
from nominal_refactor_advisor.semantic_match import EffectStep
from nominal_refactor_advisor.semantic_match import single_compare_match
from nominal_refactor_advisor.value_graph import _dataclass_repr_field_names
from nominal_refactor_advisor.ast_projection import FunctionDefVisitorMixin
from nominal_refactor_advisor.descriptor_algebra import AliasProperty, ConstantProperty

FunctionDefinitionNode: TypeAlias = ast.FunctionDef | ast.AsyncFunctionDef


_DEFAULT_PARSE_WORKERS = 1


@dataclass(frozen=True)
class SemanticHashCacheSchema:
    """Nominal schema identity for persisted source semantic-hash entries."""

    version: int = 5


@dataclass(frozen=True, kw_only=True)
class FileStat:
    """A source file's path, modification time and size: one stat identity."""

    path: str
    mtime_ns: int
    size: int


semantic_hash_cache_schema = SemanticHashCacheSchema()


@dataclass(frozen=True)
class CollectedFamilyCacheSchema:
    """Schema identity for persisted collected-family item projections."""

    version: int = 38
    max_payload_bytes: int = 100_000


@dataclass(frozen=True)
class CollectedFamilyImplementationSource(ImplementationSource):
    """Content identity of one module that can determine a family projection."""


@dataclass(frozen=True)
class CollectedFamilyImplementationIdentity:
    """All implementation modules capable of changing one family projection."""

    sources: tuple[CollectedFamilyImplementationSource, ...]

    @cached_property
    def signature(self) -> str:
        """Compact digest of every implementation module's content signature."""

        digest = hashlib.blake2s(b"family-impl-v1:", digest_size=16)
        for source in self.sources:
            digest.update(source.module_name.encode("utf-8"))
            digest.update(b"\0")
            digest.update(source.source_signature.encode("utf-8"))
            digest.update(b"\n")
        return digest.hexdigest()

    @classmethod
    def from_family(
        cls,
        family: type[CollectedFamily[object]],
    ) -> CollectedFamilyImplementationIdentity:
        return _cached_family_implementation_identity(family)


@cache
def _cached_family_implementation_identity(
    family: type[CollectedFamily[object]],
) -> CollectedFamilyImplementationIdentity:
    """Process-cached alongside `_declaration_implementation_module_names`: imported
    NRA declarations and their files cannot change inside a live process."""
    return CollectedFamilyImplementationIdentity(
        tuple(
            CollectedFamilyImplementationSource.from_module_name(module_name)
            for module_name in _collected_family_implementation_module_names(family)
        )
    )


@dataclass(frozen=True, repr=False)
class CollectedFamilySchemaIdentity(StoredDataclassState):
    """Nominal identity of one collected family and its persisted item schema."""

    family_module: str
    family_qualname: str
    item_type_module: str
    item_type_qualname: str
    item_schema_signature: str
    implementation_signature: str

    @property
    def family(self) -> tuple[str, str]:
        """The family this schema is one implementation of."""
        return self.family_module, self.family_qualname

    @staticmethod
    def schema_signature_of(item_type: type[object]) -> str:
        """Persisted-item compatibility, derived from the item's own declaration."""

        declared_fields = (
            tuple(
                (
                    item.name,
                    repr(item.type),
                    item.init,
                    item.kw_only,
                )
                for item in fields(item_type)
            )
            if is_dataclass(item_type)
            else tuple(
                (
                    name,
                    repr(annotation),
                )
                for owner in reversed(item_type.__mro__)
                for name, annotation in owner.__dict__.get(
                    "__annotations__", {}
                ).items()
            )
        )
        return hashlib.blake2s(
            repr(
                (
                    "collected-family-item-schema-v1",
                    item_type.__module__,
                    item_type.__qualname__,
                    declared_fields,
                )
            ).encode("utf-8"),
            digest_size=16,
        ).hexdigest()

    _worker_schemas: ClassVar[
        ContextVar[
            Mapping[type[CollectedFamily[object]], CollectedFamilySchemaIdentity] | None
        ]
    ] = ContextVar("nra_worker_family_schemas", default=None)

    @classmethod
    @contextmanager
    def with_worker_schemas(
        cls,
        schemas: Mapping[type[CollectedFamily[object]], CollectedFamilySchemaIdentity],
    ) -> Iterator[None]:
        """Seed forked projection workers with family schemas already derived in their parent."""
        token = cls._worker_schemas.set(schemas)
        try:
            yield
        finally:
            cls._worker_schemas.reset(token)

    @classmethod
    def from_family(
        cls,
        family: type[CollectedFamily[object]],
    ) -> CollectedFamilySchemaIdentity:
        precomputed = cls._worker_schemas.get()
        if precomputed is not None:
            cached = precomputed.get(family)
            if cached is not None:
                return cached
        return _cached_family_schema_identity(family)

    @cached_property
    def _representation(self) -> str:
        members = ", ".join(
            f"{name}={getattr(self, name)!r}"
            for name in _dataclass_repr_field_names(type(self))
        )
        return f"{type(self).__qualname__}({members})"

    def __repr__(self) -> str:
        return self._representation


@cache
def _cached_family_schema_identity(
    family: type[CollectedFamily[object]],
) -> CollectedFamilySchemaIdentity:
    """Process-cached family schema identity: avoids recomputing item schema and
    re-statting imported NRA sources per module when called outside `ScanCache.scope()`."""
    item_type = family.item_type
    return CollectedFamilySchemaIdentity(
        family_module=family.__module__,
        family_qualname=family.__qualname__,
        item_type_module=item_type.__module__,
        item_type_qualname=item_type.__qualname__,
        item_schema_signature=CollectedFamilySchemaIdentity.schema_signature_of(item_type),
        implementation_signature=family.implementation_identity().signature,
    )


@dataclass(frozen=True)
class CollectedFamilyProjectionIdentity:
    """One family schema and its optional focused-demand projection."""

    family_schema: CollectedFamilySchemaIdentity
    demand_signature: str

    @classmethod
    def from_identity(
        cls,
        identity: CollectedFamilyCacheIdentity,
    ) -> CollectedFamilyProjectionIdentity:
        return cls(
            family_schema=identity.family_schema,
            demand_signature=identity.projection_signature,
        )


@dataclass(frozen=True, repr=False, slots=True)
class CollectedFamilyCacheIdentity(StoredDataclassState):
    """Invalidation identity for one collected family in one parsed module."""

    path: str
    module_name: str
    source_signature: str
    family_schema: CollectedFamilySchemaIdentity
    python_version: PythonVersion
    schema: CollectedFamilyCacheSchema
    _cache_token: str | None = field(default=None, init=False, repr=False, compare=False)

    def __setstate__(self, state: dict[str, object]) -> None:
        object.__setattr__(self, "_cache_token", None)
        super().__setstate__(state)

    def __repr__(self) -> str:
        return (
            f"CollectedFamilyCacheIdentity("
            f"path={self.path!r}, "
            f"module_name={self.module_name!r}, "
            f"source_signature={self.source_signature!r}, "
            f"family_schema={self.family_schema!r}, "
            f"python_version={self.python_version!r}, "
            f"schema={self.schema!r})"
        )

    @property
    def cache_token(self) -> str:
        cached = self._cache_token
        if cached is not None:
            return cached
        payload = repr(self).encode("utf-8")
        token = hashlib.blake2s(payload, digest_size=16).hexdigest()
        object.__setattr__(self, "_cache_token", token)
        return token

    projection_signature = ConstantProperty[str]('')


@dataclass(frozen=True, repr=False, slots=True)
class CollectedFamilyDemandCacheIdentity(CollectedFamilyCacheIdentity):
    """A non-authoritative focused view keyed by its exact report demand."""

    demand_signature: str

    def __repr__(self) -> str:
        return (
            f"CollectedFamilyDemandCacheIdentity("
            f"path={self.path!r}, "
            f"module_name={self.module_name!r}, "
            f"source_signature={self.source_signature!r}, "
            f"family_schema={self.family_schema!r}, "
            f"python_version={self.python_version!r}, "
            f"schema={self.schema!r}, "
            f"demand_signature={self.demand_signature!r})"
        )

    projection_signature = AliasProperty[str]('demand_signature')


collected_family_cache_schema = CollectedFamilyCacheSchema()
class CollectedFamilyDemand:
    """Base type for report-derived projection demands on a `CollectedFamily`."""

    uses_base_cache_entries: ClassVar[bool] = False

    def includes_context_module(self, module_name: str) -> bool:
        """Whether one context module can contribute facts under this demand."""
        del module_name
        return True

    def load_context_signature(
        self,
        source: object,
        family: type[CollectedFamily[object]],
        empty_signature: str,
        demand_signature: str,
    ) -> str | None:
        del empty_signature
        return source.load_content_signature(family, demand_signature)  # type: ignore[attr-defined]

    def with_header_core_only(self) -> Self:
        return self


@dataclass(frozen=True)
class CollectedFamilyPresenceDemand(CollectedFamilyDemand):
    """Whether context facts can share evidence with any report-target fact."""

    include_context: bool
    uses_base_cache_entries: ClassVar[bool] = True

    def includes_context_module(self, module_name: str) -> bool:
        del module_name
        return self.include_context

    def load_context_signature(
        self,
        source: object,
        family: type[CollectedFamily[object]],
        empty_signature: str,
        demand_signature: str,
    ) -> str | None:
        del demand_signature
        if not self.include_context:
            return empty_signature
        return source.load_content_signature(family)  # type: ignore[attr-defined]


@dataclass(frozen=True)
class CollectedFamilyModuleSubsetDemand(CollectedFamilyDemand):
    """Context facts restricted to a proved subset of module names.

    Included context modules reuse unmodified base cache entries directly;
    excluded context modules are skipped with zero cache lookup or build work.
    """

    included_module_names: frozenset[str]
    uses_base_cache_entries: ClassVar[bool] = True

    def includes_context_module(self, module_name: str) -> bool:
        return module_name in self.included_module_names

    def load_context_signature(
        self,
        source: object,
        family: type[CollectedFamily[object]],
        empty_signature: str,
        demand_signature: str,
    ) -> str | None:
        del demand_signature
        if source.module_name not in self.included_module_names:  # type: ignore[attr-defined]
            return empty_signature
        return source.load_content_signature(family)  # type: ignore[attr-defined]


class PythonModuleInputs(ABC):
    """One authority for parser bytes, discovery and logical module identities."""

    @classmethod
    def current(cls) -> PythonModuleInputs:
        return _PYTHON_MODULE_INPUTS.get()

    @contextmanager
    def activated(self) -> Iterator[None]:
        token = _PYTHON_MODULE_INPUTS.set(self)
        try:
            yield
        finally:
            _PYTHON_MODULE_INPUTS.reset(token)

    def compiler_sources(self) -> Iterator[tuple[Path, bytes, FileStat]]:
        """Retained compiler providers, if this input authority supplies any.

        This is a byte projection, not an import-resolution closure certificate.
        """
        return iter(())

    def context_roots(self, live: Callable[[], tuple[Path, ...]]) -> tuple[Path, ...]:
        """Context readers use live discovery or the complete submitted roster."""
        return live()

    def query_reader[ReaderT](
        self,
        root: Path,
        policy: PythonSourcePathPolicy,
        live: Callable[[], ReaderT],
        captured: Callable[[tuple[SourceModule, ...], tuple[Path, ...]], ReaderT],
    ) -> ReaderT:
        """The live provider leaves query discovery with its existing owner."""
        return live()

    @abstractmethod
    def paths(self, root: Path, policy: PythonSourcePathPolicy) -> tuple[Path, ...]: ...

    @abstractmethod
    def identity(self, path: Path, root: Path) -> PythonModulePathIdentity: ...

    @abstractmethod
    def read_bytes(self, path: Path) -> bytes: ...

    def read_text(self, path: Path) -> str:
        return self.read_bytes(path).decode()

    @abstractmethod
    def file_stat(self, path: Path) -> FileStat: ...

    @abstractmethod
    def normalized_path(self, path: Path) -> Path: ...

    @abstractmethod
    def is_file(self, path: Path) -> bool: ...

    @abstractmethod
    def exists(self, path: Path) -> bool: ...

    @abstractmethod
    def is_dir(self, path: Path) -> bool: ...

    @abstractmethod
    def analysis_root(self, root: Path) -> Path: ...

    def source_module(self, path: Path, context: PythonModuleParseContext) -> SourceModule:
        return SourceModule.from_path_identity(
            self.identity(path, context.source_root), self.read_text(path),
            family_cache_dir=context.collected_family_cache_dir,
        )


@ScanCache.cached
def _scan_cached_resolve_path(path_text: str) -> Path:
    return Path(path_text).resolve()


class FilesystemPythonModuleInputs(PythonModuleInputs):
    """Direct invocations use the existing filesystem/discovery authorities."""

    def paths(self, root: Path, policy: PythonSourcePathPolicy) -> tuple[Path, ...]:
        return PythonSourcePathDiscovery(root, policy).paths()

    def identity(self, path: Path, root: Path) -> PythonModulePathIdentity:
        return PythonModulePathIdentity.from_path(path, self.analysis_root(root))

    def read_bytes(self, path: Path) -> bytes:
        return path.read_bytes()

    def file_stat(self, path: Path) -> FileStat:
        status = path.stat()
        return FileStat(path=str(path.absolute()), mtime_ns=status.st_mtime_ns, size=status.st_size)

    def normalized_path(self, path: Path) -> Path:
        if ScanCache.active() is not None:
            return _scan_cached_resolve_path(os.fspath(path))
        return path.resolve()

    def is_file(self, path: Path) -> bool:
        return path.is_file()

    def exists(self, path: Path) -> bool:
        return path.exists()

    def is_dir(self, path: Path) -> bool:
        return path.is_dir()

    def analysis_root(self, root: Path) -> Path:
        return PythonModulePathIdentity.analysis_root_for_scan_root(root)


_PYTHON_MODULE_INPUTS: ContextVar[PythonModuleInputs] = ContextVar(
    "python_module_inputs", default=FilesystemPythonModuleInputs()
)


@dataclass(frozen=True, kw_only=True)
class PythonModuleParseContext(ParseCacheDirectory):
    """Parse-time context shared by sequential and concurrent module loading."""

    analysis_root: Path
    inputs: PythonModuleInputs = field(
        default_factory=PythonModuleInputs.current, compare=False, repr=False
    )

    source_root = AliasProperty[Path]('analysis_root')


def _collected_family_implementation_module_names(
    family: type[CollectedFamily[object]],
) -> tuple[str, ...]:
    """Project cache dependencies from the collected-family declaration itself."""

    return declaration_implementation_module_names((family,))


def semantic_python_source_hash(source: str) -> str:
    """Hash significant lexical structure and source positions, not comments."""

    digest = hashlib.blake2s(digest_size=16)
    ignored_types = {tokenize.COMMENT, tokenize.NL, tokenize.ENDMARKER}
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type in ignored_types:
            continue
        if token.type == tokenize.DEDENT:
            payload = f"{token.type}:".encode("utf-8")
        else:
            payload = (
                f"{token.type}:{token.start[0]}:{token.start[1]}:"
                f"{token.end[0]}:{token.end[1]}:{len(token.string)}:"
                f"{token.string}"
            ).encode("utf-8")
        digest.update(len(payload).to_bytes(8, byteorder="big"))
        digest.update(payload)
    return digest.hexdigest()


@dataclass(frozen=True)
class PythonSourceSemanticHash:
    """Semantic hash paired with the exact raw source identity that proved it."""

    source_signature: str
    semantic_hash: str

    def for_source_signature(self, source_signature: str) -> str | None:
        if self.source_signature != source_signature:
            return None
        return self.semantic_hash


def structural_ast_hash(
    node: ast.AST,
    *,
    include_attributes: bool = True,
) -> str:
    """Hash an AST without constructing the aggregate ``ast.dump`` string."""

    digest = hashlib.blake2s(digest_size=16)

    def update_bytes(marker: bytes, payload: bytes) -> None:
        digest.update(marker)
        digest.update(len(payload).to_bytes(8, byteorder="big"))
        digest.update(payload)

    def update_value(value: object) -> None:
        if isinstance(value, ast.AST):
            update_bytes(b"n", type(value).__qualname__.encode("utf-8"))
            for field_name in value._fields:
                update_bytes(b"f", field_name.encode("utf-8"))
                update_value(getattr(value, field_name, None))
            if include_attributes:
                for attribute_name in value._attributes:
                    update_bytes(b"a", attribute_name.encode("utf-8"))
                    update_value(getattr(value, attribute_name, None))
            digest.update(b"e")
            return
        if isinstance(value, list):
            digest.update(b"l")
            digest.update(len(value).to_bytes(8, byteorder="big"))
            for item in value:
                update_value(item)
            digest.update(b"e")
            return
        if isinstance(value, tuple):
            digest.update(b"t")
            digest.update(len(value).to_bytes(8, byteorder="big"))
            for item in value:
                update_value(item)
            digest.update(b"e")
            return
        if value is None:
            digest.update(b"0")
            return
        if value is Ellipsis:
            digest.update(b".")
            return
        if isinstance(value, bool):
            digest.update(b"b1" if value else b"b0")
            return
        if isinstance(value, int):
            update_bytes(b"i", str(value).encode("ascii"))
            return
        if isinstance(value, float):
            update_bytes(b"r", value.hex().encode("ascii"))
            return
        if isinstance(value, complex):
            update_bytes(
                b"c",
                f"{value.real.hex()}:{value.imag.hex()}".encode("ascii"),
            )
            return
        if isinstance(value, str):
            update_bytes(b"s", value.encode("utf-8", errors="surrogatepass"))
            return
        if isinstance(value, bytes):
            update_bytes(b"y", value)
            return
        raise TypeError(
            "AST structural hashing encountered unsupported value "
            f"{type(value).__qualname__}"
        )

    update_value(node)
    return digest.hexdigest()


def _parse_source_module(
    source_module: SourceModule,
    *,
    context: ParseCacheDirectory,
    source_semantic_hash: PythonSourceSemanticHash | None = None,
) -> ParsedModule:
    path = source_module.path
    source = source_module.source
    source_signature = python_source_cache_signature(source)
    semantic_hash = (
        None
        if source_semantic_hash is None
        else source_semantic_hash.for_source_signature(source_signature)
    )
    store = context.semantic_hash_store(
        schema_version=semantic_hash_cache_schema.version
    )
    if semantic_hash is None:
        semantic_hash = store.load_one(source_signature)
    if semantic_hash is not None:
        return source_module.lazy_parsed_module(semantic_hash=semantic_hash)
    module = ast.parse(source, filename=str(path))
    semantic_hash_required = context.use_parse_cache or source_semantic_hash is not None
    if semantic_hash is None and semantic_hash_required:
        semantic_hash = semantic_python_source_hash(source)
        store.store_many(((source_signature, semantic_hash),))
    if semantic_hash is not None:
        return source_module.lazy_parsed_module(semantic_hash=semantic_hash)
    return source_module.parsed_module(module, semantic_hash=semantic_hash)


@cache
def _libc_malloc_trim() -> Callable[[int], int] | None:
    if sys.platform != "linux":
        return None
    try:
        libc = ctypes.CDLL("libc.so.6")
        trim = libc.malloc_trim
        trim.argtypes = (ctypes.c_size_t,)
        trim.restype = ctypes.c_int
        return cast(Callable[[int], int], trim)
    except (OSError, AttributeError):
        return None


def release_process_heap_pages() -> None:
    """Return unused glibc heap arenas to the OS so freed AST pools drop out of RSS/PSS."""
    trim = _libc_malloc_trim()
    if trim is not None:
        trim(0)


@dataclass(frozen=True)
class CompactModuleIdentity:
    """Shared source identity for AST-free per-module projections."""

    module_name: str
    file_path: str


class ParsedModuleFact(ABC):
    """A fact derived from one parse, held by that parse and released with it.

    A layer that cannot be named by `ParsedModule` declares its per-parse facts
    as subclasses; `ParsedModule.fact(kind)` derives each kind once.
    """

    @classmethod
    @abstractmethod
    def derive(cls, parsed_module: ParsedModule) -> Self:
        raise NotImplementedError


ParsedModuleFactT = TypeVar("ParsedModuleFactT", bound=ParsedModuleFact)


_SOURCE_SEGMENT_LINE_RE = re.compile(r"(.*?(?:\r\n|\n|\r|$))")


@dataclass(frozen=True)
class ParsedModule(ModulePathRecord):
    """Parsed Python module together with its source text and path.

    Its path and module name identify it; the repr leaves out the syntax tree
    and source text, whose size grows with the module."""

    module: ast.Module = field(repr=False, compare=False)
    source: str = field(repr=False)
    semantic_hash: str | None = None
    family_cache_dir: Path | None = None

    @classmethod
    def first_family_cache_dir(cls, modules: Sequence[ParsedModule]) -> Path | None:
        for module in modules:
            found = module.family_cache_dir
            if found is not None:
                return found
        return None

    _LIVE_AST_LIMIT: ClassVar[int] = 64
    _live_ast_modules: ClassVar[OrderedDict[int, weakref.ref[ParsedModule]]] = OrderedDict()

    def _track_live_ast(self) -> None:
        live = type(self)._live_ast_modules
        key = id(self)
        live.pop(key, None)
        live[key] = weakref.ref(self)
        limit = type(self)._LIVE_AST_LIMIT
        while len(live) > limit:
            _, ref = live.popitem(last=False)
            evicted = ref()
            if evicted is not None and evicted is not self:
                evicted.release_transient_ast_caches()

    def __getattr__(self, name: str) -> object:
        if name == "module":
            tree = ast.parse(self.source, filename=str(self.path))
            self.__dict__["module"] = tree
            self._track_live_ast()
            return tree
        raise AttributeError(
            f"{type(self).__name__!r} object has no attribute {name!r}"
        )

    @cached_property
    def native_compilation(self) -> NativePythonCompilation:
        """Share lazy compiler evidence over this module's original source context."""
        return NativePythonCompilation(self.source, self.file_path)

    @cached_property
    def source_signature(self) -> str:
        """Exact UTF-8 source signature, computed once per parsed module."""

        return python_source_cache_signature(self.source)

    @cached_property
    def resolved_semantic_hash(self) -> str:
        """Exact structural AST hash, using any precomputed hash or computing once."""

        if self.semantic_hash is not None:
            return self.semantic_hash
        return structural_ast_hash(self.module, include_attributes=True)

    @cached_property
    def collected_family_cache(self) -> CollectedFamilyCacheContext:
        return CollectedFamilyCacheContext(
            path=self.path,
            module_name=self.module_name,
            source_signature=self.source_signature,
            family_cache_dir=self.family_cache_dir,
        )

    @cached_property
    def structural_observations(self) -> tuple[StructuralObservation, ...]:
        """Project registered observation families from this parsed source."""

        return sorted_tuple(
            (
                item.structural_observation
                for family in CollectedFamily.all_registered_families()
                for item in collect_family_items(self, family)
                if isinstance(item, StructuralObservationCarrier)
            ),
            key=lambda item: (item.file_path, item.line, item.owner_symbol),
        )

    @cached_property
    def _source_lines_no_ff_utf8(self) -> tuple[bytes, ...]:
        """Line-split UTF-8 source matching `ast._splitlines_no_ff`, built once per module."""
        return tuple(
            match[0].encode("utf-8")
            for match in _SOURCE_SEGMENT_LINE_RE.finditer(self.source)
        )

    def source_segment(self, node: ast.AST) -> str | None:
        """Exact `ast.get_source_segment(self.source, node)` without re-splitting source."""
        if not isinstance(node, (ast.expr, ast.stmt, ast.excepthandler, ast.arg, ast.keyword, ast.alias, ast.pattern, ast.type_param)):
            return ast.get_source_segment(self.source, node)
        end_lineno = node.end_lineno
        end_col_offset = node.end_col_offset
        if end_lineno is None or end_col_offset is None:
            return None
        lineno = node.lineno - 1
        end_idx = end_lineno - 1
        col_offset = node.col_offset
        lines = self._source_lines_no_ff_utf8
        if end_idx == lineno:
            return lines[lineno][col_offset:end_col_offset].decode("utf-8")
        first = lines[lineno][col_offset:].decode("utf-8")
        last = lines[end_idx][:end_col_offset].decode("utf-8")
        middle = [line.decode("utf-8") for line in lines[lineno + 1 : end_idx]]
        return "".join((first, *middle, last))

    @cached_property
    def syntax_index(self) -> ModuleSyntaxIndex:
        """The one syntax traversal of this module's tree, held by the parse."""

        return ModuleSyntaxIndex.build(self.module)

    @cached_property
    def has_star_import(self) -> bool:
        """Whether this module contains any `from ... import *` statement, computed once."""

        if "*" not in self.source or "import" not in self.source:
            return False
        return any(
            isinstance(statement, ast.ImportFrom) and any(alias.name == "*" for alias in statement.names)
            for statement in ast.walk(self.module)
        )

    @cached_property
    def _facts(self) -> dict[type[ParsedModuleFact], ParsedModuleFact]:
        return {}

    def fact(self, kind: type[ParsedModuleFactT]) -> ParsedModuleFactT:
        """This parse's fact of one declared kind, derived once."""

        facts = self._facts
        if kind not in facts:
            facts[kind] = kind.derive(self)
        return cast(ParsedModuleFactT, facts[kind])

    def existing_fact(self, kind: type[ParsedModuleFactT]) -> ParsedModuleFactT | None:
        """Return an already-derived fact of `kind` without triggering derivation."""

        existing = self._facts.get(kind)
        return None if existing is None else cast(ParsedModuleFactT, existing)

    _TRANSIENT_AST_CACHE_ATTRS: ClassVar[tuple[str, ...]] = (
        "module",
        "syntax_index",
        "scoped_observations",
        "source_segments",
        "_source_lines_no_ff_utf8",
        "native_compilation",
        "_facts",
    )

    def release_transient_ast_caches(self) -> None:
        """Drop lazily-recomputable AST, syntax-index, and bytecode caches held on this parse.

        Compact projection batches (`_family_batches`) and source identity stay intact;
        any later access to `module` or derived properties reparses on demand.
        """
        type(self)._live_ast_modules.pop(id(self), None)
        data = self.__dict__
        for attr in self._TRANSIENT_AST_CACHE_ATTRS:
            data.pop(attr, None)

    @contextmanager
    def transient_ast(self) -> Iterator[ast.Module]:
        """Yield `self.module` and drop the cached AST afterward if this call parsed it."""
        had_module = "module" in self.__dict__
        try:
            yield self.module
        finally:
            if not had_module:
                type(self)._live_ast_modules.pop(id(self), None)
                self.__dict__.pop("module", None)

    def release_family_batches(
        self,
        *,
        keep: Collection[type[CollectedFamily]] = (),
    ) -> int:
        """Drop retained `_family_batches` entries except those whose family is in `keep`."""
        batches = self.__dict__.get("_family_batches")
        if not batches:
            return 0
        if not keep:
            count = len(batches)
            batches.clear()
            return count
        evict_keys = [key for key in batches if key[0] not in keep]
        for key in evict_keys:
            batches.pop(key, None)
        return len(evict_keys)

    def release_family_batch(self, family: type[CollectedFamily]) -> int:
        """Drop retained `_family_batches` entries for `family` (default and demand-keyed)."""
        batches = self.__dict__.get("_family_batches")
        if not batches:
            return 0
        evict_keys = [key for key in batches if key[0] is family]
        for key in evict_keys:
            batches.pop(key, None)
        return len(evict_keys)

    @cached_property
    def _family_batches(
        self,
    ) -> dict[tuple[type[CollectedFamily], str], CollectedFamilyBatch]:
        return {}

    def has_family_batch(
        self,
        family: type[CollectedFamily],
        demand: object | None = None,
    ) -> bool:
        """Whether this parse already retains the family's collected batch in memory."""

        signature = (
            "" if demand is None else collected_family_demand_cache_signature(demand)
        )
        return (family, signature) in self._family_batches

    def install_family_batch(
        self,
        family: type[CollectedFamily[ShapeItemT]],
        items: tuple[ShapeItemT, ...],
        content_signature: str | None = None,
        *,
        payload_bytes: int = 0,
    ) -> None:
        """Retain an already-collected default family batch on this parse."""

        key = (family, "")
        if key not in self._family_batches:
            signature = (
                self.collected_family_cache.store_items(family, items, "")
                if content_signature is None
                else content_signature
            )
            self._family_batches[key] = CollectedFamilyBatch(
                items,
                signature,
                payload_bytes=payload_bytes,
            )

    def in_memory_family_batch(
        self,
        family: type[CollectedFamily[ShapeItemT]],
        demand: object | None = None,
    ) -> CollectedFamilyBatch[ShapeItemT] | None:
        """Return this parse's already-loaded in-memory batch without touching disk."""

        signature = (
            "" if demand is None else collected_family_demand_cache_signature(demand)
        )
        existing = self._family_batches.get((family, signature))
        return None if existing is None else cast(CollectedFamilyBatch[ShapeItemT], existing)

    def cached_family_batch(
        self,
        family: type[CollectedFamily[ShapeItemT]],
        demand: object | None = None,
    ) -> CollectedFamilyBatch[ShapeItemT] | None:
        """Return this parse's already-collected family batch from memory or the
        collected-family disk cache, without computing it on a miss."""

        signature = (
            "" if demand is None else collected_family_demand_cache_signature(demand)
        )
        batches = self._family_batches
        key = (family, signature)
        existing = batches.get(key)
        if existing is not None:
            return cast(CollectedFamilyBatch[ShapeItemT], existing)
        loaded = self.collected_family_cache.load_batch(family, signature)
        if loaded is None:
            return None
        batches[key] = loaded
        return loaded

    def has_same_source_identity(self, other: ParsedModule) -> bool:
        return (self.source_signature, self.module_name) == (
            other.source_signature,
            other.module_name,
        )

    def has_same_known_semantic_hash(self, other: ParsedModule) -> bool:
        """Return whether both modules carry the same precomputed semantic hash."""

        return (
            self.semantic_hash is not None
            and self.semantic_hash == other.semantic_hash
        )

    def family_batch(
        self,
        family: type[CollectedFamily[ShapeItemT]],
        demand: object | None = None,
        *,
        skip_disk_cache_read: bool = False,
    ) -> CollectedFamilyBatch[ShapeItemT]:
        """One family's items from this parse, or one demanded view of them,
        collected once and retaining the signature returned by the cache authority."""

        cached = (
            self.in_memory_family_batch(family, demand)
            if skip_disk_cache_read
            else self.cached_family_batch(family, demand)
        )
        if cached is not None:
            return cached
        signature = (
            "" if demand is None else collected_family_demand_cache_signature(demand)
        )
        items = tuple(
            item
            for item in COLLECTED_ITEM_PROJECTION.flatten(
                self._collected(family, demand)
            )
            if isinstance(item, family.item_type)
        )
        loaded = CollectedFamilyBatch(
            items, self.collected_family_cache.store_items(family, items, signature)
        )
        self._family_batches[(family, signature)] = loaded
        return cast(CollectedFamilyBatch[ShapeItemT], loaded)

    def _collected(
        self, family: type[CollectedFamily[ShapeItemT]], demand: object | None
    ) -> Sequence[object]:
        """The family's collection, or its demanded view; a demand the family
        cannot collect directly is projected from the whole family."""

        if demand is None:
            return family.collect(self)
        demanded = family.collect_demanded(self, demand)
        if demanded is not None:
            return demanded
        return family.project_cached_demand(self.family_batch(family).items, demand)

    @cached_property
    def scoped_observations(self) -> tuple[ScopedAstObservation, ...]:
        """Every located node with its innermost class and function names."""

        index = self.syntax_index
        return tuple(
            ScopedAstObservation.from_node_scope(node, index.scopes[scope_id])
            for node, scope_id in zip(index.depth_first_nodes, index.scope_ids, strict=True)
            if "lineno" in node._attributes
        )

    @cached_property
    def class_names(self) -> frozenset[str]:
        """The names of every class this module declares, at any depth."""

        return frozenset(
            node.name
            for node in self.syntax_index.breadth_first_nodes
            if isinstance(node, ast.ClassDef)
        )

    @cached_property
    def source_segments(self) -> SourceLineSegmentAuthority:
        """Return the exact source-span projector owned by this parsed module."""

        return SourceLineSegmentAuthority(self.source)

    def with_source(self, source: str, *, persist_cache: bool = True) -> ParsedModule:
        """Parse replacement source while preserving this module's identity."""

        source_module = SourceModule.from_path_identity(
            self.module_path_identity,
            source,
            family_cache_dir=self.family_cache_dir if persist_cache else None,
        )
        if persist_cache and self.family_cache_dir is not None:
            return source_module.parse_in(
                ParseCacheDirectory.from_collected_family_cache_dir(
                    self.family_cache_dir,
                )
            )
        return source_module.parse()


class ParsedModuleSetFact(ABC):
    """A fact derived from one run's module set, held by that set.

    A layer that `ast_tools` cannot name declares its set facts as subclasses;
    `ParsedModuleSet.fact(kind)` derives each kind once.
    """

    @classmethod
    @abstractmethod
    def derive(cls, modules: ParsedModuleSet) -> Self:
        raise NotImplementedError


ParsedModuleSetFactT = TypeVar("ParsedModuleSetFactT", bound=ParsedModuleSetFact)


@dataclass(frozen=True)
class ParsedModuleSet(Sequence[ParsedModule]):
    """The parses one run or scan analyzes, and the facts derived from them as
    a set. The parse functions construct it; a later stage over the same
    parses is handed this object, so the set's facts are shared by identity."""

    modules: tuple[ParsedModule, ...]

    @classmethod
    def of(cls, modules: Iterable[ParsedModule]) -> ParsedModuleSet:
        return cls(tuple(modules))

    def __len__(self) -> int:
        return len(self.modules)

    def __getitem__(self, index):
        return self.modules[index]

    def __iter__(self) -> Iterator[ParsedModule]:
        return iter(self.modules)

    @cached_property
    def _facts(self) -> dict[type[ParsedModuleSetFact], ParsedModuleSetFact]:
        return {}

    @ScanCache.scope()
    def fact(self, kind: type[ParsedModuleSetFactT]) -> ParsedModuleSetFactT:
        """This set's fact of one declared kind, derived once, in one scan scope."""

        facts = self._facts
        if kind not in facts:
            facts[kind] = kind.derive(self)
        return cast(ParsedModuleSetFactT, facts[kind])

    def existing_fact(self, kind: type[ParsedModuleSetFactT]) -> ParsedModuleSetFactT | None:
        """Return an already-derived fact of `kind` without triggering derivation."""

        existing = self._facts.get(kind)
        return None if existing is None else cast(ParsedModuleSetFactT, existing)

    def with_fact(self, fact: ParsedModuleSetFact) -> None:
        """Hold a fact already proved for exactly these parses, as its kind's
        answer; a set whose fact is already held refuses a second one."""

        if type(fact) in self._facts:
            raise ValueError(f"this set already holds its {type(fact).__name__}")
        self._facts[type(fact)] = fact

    @cached_property
    def observation_graph(self) -> ObservationGraph:
        return ObservationGraph(
            tuple(
                observation
                for module in self.modules
                for observation in collect_structural_observations(module)
            )
        )


@dataclass(frozen=True)
class AstParentIndex(Mapping[ast.AST, ast.AST]):
    """One AST's parent relation, child to parent, and its ordered ancestor
    queries. A whole module's comes from its parse (`syntax_index.parent_index`),
    from the one traversal the parse already makes; `of(root)` derives one for a
    subtree, whose root has no parent inside it."""

    root: ast.AST
    parent_by_node: dict[ast.AST, ast.AST] = field(repr=False, compare=False)

    @classmethod
    def of(cls, root: ast.AST) -> AstParentIndex:
        return cls(
            root,
            {
                child: parent
                for parent in ast.walk(root)
                for child in ast.iter_child_nodes(parent)
            },
        )

    def __getitem__(self, node: ast.AST) -> ast.AST:
        return self.parent_by_node[node]

    def __iter__(self) -> Iterator[ast.AST]:
        return iter(self.parent_by_node)

    def __len__(self) -> int:
        return len(self.parent_by_node)

    def ancestors(self, node: ast.AST) -> tuple[ast.AST, ...]:
        ancestors = []
        while node in self.parent_by_node:
            node = self.parent_by_node[node]
            ancestors.append(node)
        return tuple(ancestors)

    def enclosing_function(
        self,
        node: ast.AST,
    ) -> ast.FunctionDef | ast.AsyncFunctionDef | None:
        """Return the nearest lexical function containing a node."""

        return next(
            (
                ancestor
                for ancestor in FunctionDefinition.within(self.ancestors(node))
            ),
            None,
        )


@dataclass(frozen=True)
class SourceModule(ModulePathRecord):
    """Source-only module identity available before Python AST construction."""

    source: str
    family_cache_dir: Path | None = None

    @classmethod
    def from_path_identity(
        cls,
        identity: PythonModulePathIdentity,
        source: str,
        *,
        family_cache_dir: Path | None = None,
    ) -> SourceModule:
        """Bind source to one already-derived Python module identity."""

        return cls(
            path=identity.path,
            module_name=identity.import_name,
            source=source,
            family_cache_dir=family_cache_dir,
        ).retain_module_identity(identity)

    @classmethod
    def from_source_path(
        cls,
        path: Path,
        source: str,
        *,
        family_cache_dir: Path | None = None,
    ) -> SourceModule:
        """Bind source when no project-level module declarations are available."""

        return cls.from_path_identity(
            PythonModulePathIdentity.from_source_path(path),
            source,
            family_cache_dir=family_cache_dir,
        )

    def parsed_module(
        self, module: ast.Module, *, semantic_hash: str | None = None,
    ) -> ParsedModule:
        """Attach an exact AST projection without rebuilding source identity."""

        return ParsedModule(
            path=self.path,
            module_name=self.module_name,
            module=module,
            source=self.source,
            semantic_hash=semantic_hash,
            family_cache_dir=self.family_cache_dir,
        ).retain_module_identity(self.module_path_identity)

    def lazy_parsed_module(self, *, semantic_hash: str) -> ParsedModule:
        """Build a `ParsedModule` for cached source, deferring `ast.parse` until `.module` is read."""

        parsed = ParsedModule(
            path=self.path,
            module_name=self.module_name,
            module=cast(ast.Module, None),
            source=self.source,
            semantic_hash=semantic_hash,
            family_cache_dir=self.family_cache_dir,
        ).retain_module_identity(self.module_path_identity)
        parsed.__dict__.pop("module", None)
        return parsed

    def parse(self) -> ParsedModule:
        """Parse this exact in-memory source into its nominal module record."""

        return self.parsed_module(ast.parse(self.source, filename=str(self.path)))

    def parse_in(
        self, context: ParseCacheDirectory,
        *, source_semantic_hash: PythonSourceSemanticHash | None = None,
    ) -> ParsedModule:
        """Use the same contextual parser for filesystem and retained worker inputs."""
        return _parse_source_module(self, context=context, source_semantic_hash=source_semantic_hash)


@dataclass(frozen=True)
class PythonModulePathAuthority:
    """Resolve projected module identities from known declarations and scan roots."""

    identities: tuple[PythonModulePathIdentity, ...]
    analysis_roots: tuple[Path, ...] = ()

    @classmethod
    def from_parsed_modules(
        cls,
        modules: Iterable[ParsedModule],
        analysis_roots: Iterable[Path] = (),
    ) -> PythonModulePathAuthority:
        return cls(
            identities=tuple(module.module_path_identity for module in modules),
            analysis_roots=tuple(
                PythonModulePathIdentity.analysis_root_for_scan_root(root)
                for root in analysis_roots
            ),
        )

    @cached_property
    def import_roots(self) -> tuple[Path, ...]:
        return tuple(
            dict.fromkeys(identity.declared_import_root for identity in self.identities)
        )

    @cached_property
    def identities_by_resolved_path(self) -> dict[Path, PythonModulePathIdentity]:
        identities_by_path: dict[Path, PythonModulePathIdentity] = {}
        for identity in self.identities:
            resolved_path = identity.declared_resolved_path
            previous = identities_by_path.get(resolved_path)
            if previous is not None and previous != identity:
                raise ValueError(
                    f"Conflicting module identities describe {identity.path}"
                )
            identities_by_path[resolved_path] = identity
        return identities_by_path

    def identity_for_path(self, path: Path) -> PythonModulePathIdentity:
        known_identity = self.identities_by_resolved_path.get(path.resolve())
        if known_identity is not None:
            return known_identity
        if not path.anchor:
            return PythonModulePathIdentity.from_source_path(path)
        package = self.identities_by_resolved_path.get(
            (path.parent / PACKAGE_INIT_FILE_NAME).resolve()
        )
        if package is not None:
            # A new file belongs to the package it is created in, even when a
            # loose script elsewhere declares a deeper import root above it.
            return PythonModulePathIdentity.from_import_root(
                path, package.declared_import_root
            )
        import_root = self.closest_containing_root(self.import_roots, path)
        if import_root is not None:
            return PythonModulePathIdentity.from_import_root(path, import_root)
        analysis_root = self.closest_containing_root(self.analysis_roots, path)
        if analysis_root is not None:
            return PythonModulePathIdentity.from_path(path, analysis_root)
        return PythonModulePathIdentity.from_path(path, path.parent)

    def source_module(
        self,
        path: Path,
        source: str,
        *,
        family_cache_dir: Path | None = None,
    ) -> SourceModule:
        return SourceModule.from_path_identity(
            self.identity_for_path(path),
            source,
            family_cache_dir=family_cache_dir,
        )

    @staticmethod
    def closest_containing_root(
        roots: Iterable[Path],
        path: Path,
    ) -> Path | None:
        resolved_path = path.resolve()
        matching_roots: list[Path] = []
        for root in roots:
            try:
                resolved_path.relative_to(root.resolve())
            except ValueError:
                continue
            matching_roots.append(root)
        if not matching_roots:
            return None
        return max(matching_roots, key=lambda root: len(root.resolve().parts))


@dataclass(frozen=True)
class ParsedModuleSourceProjection:
    """Project one exact module set through an in-memory source overlay."""

    modules: tuple[ParsedModule, ...]
    source_overlay_by_file_path: Mapping[str, str]
    analysis_roots: tuple[Path, ...] = ()
    persist_cache: bool = False

    @cached_property
    def module_path_authority(self) -> PythonModulePathAuthority:
        return PythonModulePathAuthority.from_parsed_modules(
            self.modules,
            self.analysis_roots,
        )

    @cached_property
    def source_overlay_by_resolved_file_path(
        self,
    ) -> dict[str, tuple[str, str]]:
        overlay_by_resolved_path: dict[str, tuple[str, str]] = {}
        for file_path, source in self.source_overlay_by_file_path.items():
            resolved_file_path = resolved_source_path_text(file_path)
            if resolved_file_path in overlay_by_resolved_path:
                previous_path, _previous_source = overlay_by_resolved_path[
                    resolved_file_path
                ]
                raise ValueError(
                    "Multiple source overlay paths resolve to the same file: "
                    f"{previous_path!r} and {file_path!r}"
                )
            overlay_by_resolved_path[resolved_file_path] = (file_path, source)
        return overlay_by_resolved_path

    @cached_property
    def known_resolved_file_paths(self) -> frozenset[str]:
        resolved_paths = tuple(module.resolved_file_path for module in self.modules)
        if len(resolved_paths) != len(frozenset(resolved_paths)):
            raise ValueError("Parsed module source identities must be unique")
        return frozenset(resolved_paths)

    @cached_property
    def projected_modules(self) -> tuple[ParsedModule, ...]:
        """Reuse unchanged modules and parse only changed or created source."""

        return (*self.projected_existing_modules, *self.created_modules)

    @cached_property
    def projected_existing_modules(self) -> tuple[ParsedModule, ...]:
        return tuple(self.projected_existing_module(module) for module in self.modules)

    def projected_existing_module(self, module: ParsedModule) -> ParsedModule:
        resolved_file_path = module.resolved_file_path
        if resolved_file_path not in self.source_overlay_by_resolved_file_path:
            return module
        _file_path, source = self.source_overlay_by_resolved_file_path[
            resolved_file_path
        ]
        if source == module.source:
            return module
        return module.with_source(source, persist_cache=self.persist_cache)

    @cached_property
    def created_modules(self) -> tuple[ParsedModule, ...]:
        family_cache_dir: Path | None = None
        if self.persist_cache:
            for module in self.modules:
                candidate = module.family_cache_dir
                if candidate is not None:
                    family_cache_dir = candidate
                    break
        parse_cache = (
            ParseCacheDirectory.from_collected_family_cache_dir(family_cache_dir)
            if self.persist_cache and family_cache_dir is not None
            else None
        )
        return tuple(
            (
                source_module.parse_in(parse_cache)
                if parse_cache is not None
                else source_module.parse()
            )
            for resolved_file_path, (file_path, source) in sorted(
                self.source_overlay_by_resolved_file_path.items()
            )
            if resolved_file_path not in self.known_resolved_file_paths
            for source_module in (
                self.module_path_authority.source_module(
                    Path(file_path),
                    source,
                    family_cache_dir=family_cache_dir,
                ),
            )
        )

    @cached_property
    def changed_modules(self) -> tuple[ParsedModule, ...]:
        """Return exactly the parsed modules whose source state changed."""

        return (
            *(
                projected
                for original, projected in zip(
                    self.modules,
                    self.projected_existing_modules,
                    strict=True,
                )
                if projected is not original
            ),
            *self.created_modules,
        )




_DATACLASS_FIELD_NAMES: dict[type, tuple[str, ...] | None] = {}


def dataclass_field_names(value_type: type) -> tuple[str, ...] | None:
    """A dataclass type's field names, read once per type; None for any other type."""

    try:
        return _DATACLASS_FIELD_NAMES[value_type]
    except KeyError:
        names = (
            tuple(item.name for item in fields(value_type))
            if is_dataclass(value_type)
            else None
        )
        _DATACLASS_FIELD_NAMES[value_type] = names
        return names


def retains_python_ast(
    value: object,
    seen_ids: set[int] | None = None,
) -> bool:
    """Return whether a compact value transitively retains parsed syntax."""

    if isinstance(value, (ast.AST, ParsedModule)):
        return True
    if isinstance(value, (str, bytes, int, float, complex, bool, type(None))):
        return False
    seen = set() if seen_ids is None else seen_ids
    value_id = id(value)
    if value_id in seen:
        return False
    seen.add(value_id)
    names = None if isinstance(value, type) else dataclass_field_names(type(value))
    if names is not None:
        return any(retains_python_ast(getattr(value, name), seen) for name in names)
    if isinstance(value, dict):
        return any(
            retains_python_ast(item, seen) for pair in value.items() for item in pair
        )
    if isinstance(value, (tuple, list, set, frozenset)):
        return any(retains_python_ast(item, seen) for item in value)
    return False


class VariableAnnotationVisitorABC(ABC):
    """Declaration-selected eager evaluation or compiler-supplied annotation text."""

    @abstractmethod
    def visit_eager_variable_annotation(self, node: ast.AnnAssign) -> None:
        raise NotImplementedError

    @abstractmethod
    def visit_stringized_variable_annotation(self, node: ast.AnnAssign) -> None:
        raise NotImplementedError




class ModuleAnnotationEvaluationMode(Case):
    """Runtime representation policy for annotations declared by one module."""

    native_features: tuple[NativeLanguageFeature, ...]
    stores_variable_annotations_at_definition: bool
    annotations_execute_at_declaration: bool

    @classmethod
    def visit_variable_annotation(
        cls,
        visitor: VariableAnnotationVisitorABC,
        node: ast.AnnAssign,
    ) -> None:
        visitor.visit_eager_variable_annotation(node)

    @classmethod
    def dataclass_field_annotation(cls, annotation: ast.expr) -> ast.expr:
        """Project the annotation representation used for dataclass field roles."""
        return annotation

    @classmethod
    def new_module_prelude(cls) -> str:
        """Derive source that preserves this policy from its native declarations."""
        return "".join(feature.import_source for feature in cls.native_features)

    @classmethod
    def runtime_default(cls) -> type[ModuleAnnotationEvaluationMode]:
        """Return the annotation policy of the running Python language version."""
        return Lazy if sys.version_info >= (3, 14) else Eager

    @classmethod
    def from_module(cls, module: ast.Module) -> type[ModuleAnnotationEvaluationMode]:
        return next(
            (
                mode
                for mode in ModuleAnnotationEvaluationMode.__subclasses__()
                if any(feature.imported_by(module) for feature in mode.native_features)
            ),
            cls.runtime_default(),
        )

    @classmethod
    def require_complete_eager_annotations(
        cls,
        prover: Any,
    ) -> None:
        del prover
        return


class Eager(ModuleAnnotationEvaluationMode):
    value = "eager"
    native_features = ()
    stores_variable_annotations_at_definition = True
    annotations_execute_at_declaration = True

    @classmethod
    def require_complete_eager_annotations(
        cls,
        prover: Any,
    ) -> None:
        return prover.require_resolved_eager_annotation_references()


class Lazy(ModuleAnnotationEvaluationMode):
    value = "lazy"
    native_features = ()
    stores_variable_annotations_at_definition = False
    annotations_execute_at_declaration = False

    @classmethod
    def visit_variable_annotation(
        cls,
        visitor: VariableAnnotationVisitorABC,
        node: ast.AnnAssign,
    ) -> None:
        pass


class Stringized(ModuleAnnotationEvaluationMode):
    value = "stringized"
    native_features = (NativeLanguageFeature(__future__.annotations),)
    stores_variable_annotations_at_definition = True
    annotations_execute_at_declaration = False

    @classmethod
    def dataclass_field_annotation(cls, annotation: ast.expr) -> ast.expr:
        return ast.Constant(value=ast.unparse(annotation))

    @classmethod
    def visit_variable_annotation(
        cls,
        visitor: VariableAnnotationVisitorABC,
        node: ast.AnnAssign,
    ) -> None:
        visitor.visit_stringized_variable_annotation(node)


class EagerFunctionAnnotationVisitor(FunctionAnnotationVisitor):
    """Use native root ordering only after the module admits eager annotations."""

    def visit_function_annotations(self, node: FunctionDefinitionNode) -> None:
        NativeCreationBackend.current().annotation_order().visit_in(self, node)


class EagerNameLoadCollector(EagerFunctionAnnotationVisitor):
    """Collect name loads evaluated while a syntax tree is declared."""

    def __init__(
        self,
        name: str,
        annotation_mode: type[ModuleAnnotationEvaluationMode],
    ) -> None:
        self.name = name
        self.annotation_mode = annotation_mode
        self.loads: list[ast.Name] = []

    @classmethod
    def collect(
        cls,
        module: ast.Module,
        name: str,
        statements: Iterable[ast.stmt] | None = None,
    ) -> tuple[ast.Name, ...]:
        collector = cls(name, ModuleAnnotationEvaluationMode.from_module(module))
        tree = (
            module
            if statements is None
            else ast.Module(body=list(statements), type_ignores=[])
        )
        collector.visit(tree)
        return tuple(collector.loads)

    def visit_Name(self, node: ast.Name) -> None:
        if node.id == self.name and isinstance(node.ctx, ast.Load):
            self.loads.append(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self.visit_function_header(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self.visit_function_header(node)

    def visit_function_header(
        self,
        node: ast.FunctionDef | ast.AsyncFunctionDef,
    ) -> None:
        for decorator in node.decorator_list:
            self.visit(decorator)
        self.visit_argument_defaults(node.args)
        if self.annotation_mode.annotations_execute_at_declaration:
            self.visit_function_annotations(node)
        handled_children = (
            node.args,
            *node.decorator_list,
            *node.body,
            *declared_annotations(node),
        )
        for child in ast.iter_child_nodes(node):
            if not any(child is handled for handled in handled_children):
                self.visit(child)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        self.visit(node.target)
        if self.annotation_mode.annotations_execute_at_declaration:
            self.visit(node.annotation)
        StatementValue.of(node).visit_with(self)


@dataclass(frozen=True)
class AstCallObservation:
    call: ast.Call
    matched_name: str


@dataclass(frozen=True)
class _BuilderCallContext:
    call: ast.Call
    callee_name: str
    field_pairs: tuple[tuple[str, ast.AST], ...]


AstScopedNode: TypeAlias = ast.AST
CollectedFamilyTypes: TypeAlias = tuple[type["CollectedFamily"], ...]


class ScopedAstObservationRole(StrEnum):
    """Semantic scope roles owned by ScopedAstObservation's field schema."""

    SCOPE_FILTERED = "scope_filtered"
    CLASS_SCOPE = "class_scope"
    FUNCTION_SCOPE = "function_scope"
    NODE_TYPE = "node_type"
    GENERIC_SCOPE = "generic_scope"
    MODULE_ONLY_GUARD = "module_only_guard"
    CLASS_ONLY_GUARD = "class_only_guard"
    MODULE_SCOPE_GUARD = "module_scope_guard"
    FUNCTION_SCOPE_GUARD = "function_scope_guard"
    NODE_TYPE_GUARD = "node_type_guard"
    GUARDED_DELEGATE = "guarded_delegate"


_ScopedEmissionT = TypeVar("_ScopedEmissionT", covariant=True)






@dataclass(frozen=True)
class ScopedAstObservation:
    node: AstScopedNode
    class_name: str | None
    function_name: str | None

    @classmethod
    def from_node_scope(
        cls,
        node: AstScopedNode,
        scope: LexicalSyntaxScope,
    ) -> ScopedAstObservation:
        if scope.class_names:
            return ClassScopedAstObservation(
                node=node,
                class_name=scope.class_names[-1],
                function_name=(
                    scope.function_names[-1] if scope.function_names else None
                ),
            )
        if scope.function_names:
            return FunctionScopedAstObservation(
                node=node,
                class_name=None,
                function_name=scope.function_names[-1],
            )
        return ModuleScopedAstObservation(
            node=node,
            class_name=None,
            function_name=None,
        )

    def emit_module_function(
        self,
        spec: Any,
        parsed_module: ParsedModule,
        function: ast.FunctionDef | ast.AsyncFunctionDef,
    ) -> _ScopedEmissionT | None:
        del spec, parsed_module, function
        return None

    def emit_class_function(
        self,
        spec: Any,
        parsed_module: ParsedModule,
        function: ast.FunctionDef | ast.AsyncFunctionDef,
    ) -> _ScopedEmissionT | None:
        del spec, parsed_module, function
        return None

    def emit_module_assign(
        self,
        spec: Any,
        parsed_module: ParsedModule,
        node: ast.Assign,
    ) -> _ScopedEmissionT | None:
        del spec, parsed_module, node
        return None

    @classmethod
    def class_scope_field_name(cls) -> str:
        return single_item(
            tuple(
                field.name for field in fields(cls) if field.name.startswith("class_")
            )
        )

    @classmethod
    def function_scope_field_name(cls) -> str:
        return single_item(
            tuple(
                field.name
                for field in fields(cls)
                if field.name.startswith("function_")
            )
        )

    @classmethod
    def scope_role_name_from_text(cls, text: str) -> str:
        class_field_name = cls.class_scope_field_name()
        function_field_name = cls.function_scope_field_name()
        mentions_class = class_field_name in text
        mentions_function = function_field_name in text
        if mentions_class and mentions_function:
            return ScopedAstObservationRole.SCOPE_FILTERED.value
        if mentions_class:
            return ScopedAstObservationRole.CLASS_SCOPE.value
        if mentions_function:
            return ScopedAstObservationRole.FUNCTION_SCOPE.value
        if BuiltinCallName.mentions_isinstance(text):
            return ScopedAstObservationRole.NODE_TYPE.value
        return ScopedAstObservationRole.GENERIC_SCOPE.value

    @classmethod
    def guard_role_name_from_text(cls, text: str) -> str:
        class_ref = f"observation.{cls.class_scope_field_name()}"
        function_ref = f"observation.{cls.function_scope_field_name()}"
        if f"{class_ref} is not None" in text:
            return ScopedAstObservationRole.MODULE_ONLY_GUARD.value
        if f"{class_ref} is None" in text:
            return ScopedAstObservationRole.CLASS_ONLY_GUARD.value
        if f"{function_ref} is None" in text:
            return ScopedAstObservationRole.MODULE_SCOPE_GUARD.value
        if f"{function_ref} is not None" in text:
            return ScopedAstObservationRole.FUNCTION_SCOPE_GUARD.value
        if BuiltinCallName.mentions_isinstance(text):
            return ScopedAstObservationRole.NODE_TYPE_GUARD.value
        return ScopedAstObservationRole.GUARDED_DELEGATE.value


@dataclass(frozen=True)
class _NonClassScopedAstObservation(ScopedAstObservation):
    """Observation outside any class scope."""

    def emit_module_function(
        self,
        spec: Any,
        parsed_module: ParsedModule,
        function: ast.FunctionDef | ast.AsyncFunctionDef,
    ) -> _ScopedEmissionT | None:
        return spec.build_scoped_function(parsed_module, function, self)


@dataclass(frozen=True)
class ModuleScopedAstObservation(_NonClassScopedAstObservation):
    """Observation at module top level (outside any class or function)."""

    def emit_module_assign(
        self,
        spec: Any,
        parsed_module: ParsedModule,
        node: ast.Assign,
    ) -> _ScopedEmissionT | None:
        return spec.build_scoped_assign(parsed_module, node, self)


@dataclass(frozen=True)
class FunctionScopedAstObservation(_NonClassScopedAstObservation):
    """Observation inside a module-level function (outside any class)."""


@dataclass(frozen=True)
class ClassScopedAstObservation(ScopedAstObservation):
    """Observation inside a class scope."""

    def emit_class_function(
        self,
        spec: Any,
        parsed_module: ParsedModule,
        function: ast.FunctionDef | ast.AsyncFunctionDef,
    ) -> _ScopedEmissionT | None:
        return spec.build_scoped_function(parsed_module, function, self)


@dataclass(frozen=True)
class ClassAstObservation:
    node: ast.ClassDef
    is_dataclass_family: bool


class ClassFunctionStackNodeVisitor(ast.NodeVisitor, ABC):
    """Nominal AST visitor base that owns class/function scope stack lifecycle."""

    def __init__(self) -> None:
        self.class_stack: list[str] = []
        self.function_stack: list[str] = []

    @property
    def current_class_name(self) -> str | None:
        return self.class_stack[-1] if self.class_stack else None

    @property
    def current_function_name(self) -> str | None:
        return self.function_stack[-1] if self.function_stack else None

    @property
    def qualname(self) -> str:
        return ".".join((*self.class_stack, *self.function_stack)) or "<module>"

    def before_visit_class(self, node: ast.ClassDef) -> None:
        del node

    def before_visit_function(
        self, node: ast.FunctionDef | ast.AsyncFunctionDef
    ) -> None:
        del node

    def traverse_statements(self, body: list[ast.stmt]) -> None:
        for statement in body:
            self.visit(statement)

    def traverse_trimmed_statements(self, body: list[ast.stmt]) -> None:
        self.traverse_statements(statements_without_docstring(body))

    def traverse_node_body(
        self, node: ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef
    ) -> None:
        self.generic_visit(node)

    def traverse_trimmed_node_body(
        self, node: ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef
    ) -> None:
        self.traverse_trimmed_statements(node.body)

    traverse_class_body = traverse_node_body
    traverse_function_body = traverse_node_body

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self.before_visit_class(node)
        self.class_stack.append(node.name)
        try:
            self.traverse_class_body(node)
        finally:
            self.class_stack.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self.before_visit_function(node)
        self.function_stack.append(node.name)
        try:
            self.traverse_function_body(node)
        finally:
            self.function_stack.pop()

    visit_AsyncFunctionDef = visit_FunctionDef


_TRegistered = TypeVar("_TRegistered")
_TRegisteredType = TypeVar("_TRegisteredType")
ShapeItemT = TypeVar("ShapeItemT")
FlattenedItemT = TypeVar("FlattenedItemT")
SyntaxNodeT = TypeVar("SyntaxNodeT", bound=ast.AST)
ShapeEmission: TypeAlias = ShapeItemT | tuple[ShapeItemT, ...]
ContextShapeHelperArg: TypeAlias = ast.AST | str | None
LiteralDispatchScalar: TypeAlias = str | int
LiteralConstantValue: TypeAlias = str | int | float | complex | bool | bytes | None


@dataclass(frozen=True)
class _CollectedFamilyCacheMetadata(ABC):
    """Shared identity and portability header of a collected-family cache entry."""

    identity: CollectedFamilyCacheIdentity
    ast_free: bool
    checkout_root: str | None = None
    """The checkout these items still spell after relocation; None when portable."""

    @property
    def is_portable(self) -> bool:
        """Return whether this payload carries no checkout-bound path strings."""

        return self.checkout_root is None

    def accepts_relocation(self, relocation: CheckoutRelocation) -> bool:
        """Return whether this payload is portable or bound to the active checkout."""

        return self.checkout_root is None or self.checkout_root in relocation.root_texts

    def matches_cache_entry(
        self,
        expected_identity: CollectedFamilyCacheIdentity,
        context: CollectedFamilyCacheContext,
    ) -> bool:
        return (
            self.identity == expected_identity
            and self.ast_free is True
            and context.accepts_metadata(self)
        )

    @abstractmethod
    def decode_cached_items(
        self,
        *,
        content_signature: str,
        raw_bytes: bytes,
        stream: io.BytesIO,
        context: CollectedFamilyCacheContext,
    ) -> tuple[object, ...]: ...


@dataclass(frozen=True)
class CollectedFamilyCachePayload(_CollectedFamilyCacheMetadata, Generic[ShapeItemT]):
    """Persisted items collected for one module/family pair."""

    items: tuple[ShapeItemT, ...] = ()

    def serialized_payload_bytes(self, owner, prefix):
        """Serialize this collected-family cache payload with its signature prefix."""
        return owner.serialize_payload(self, prefix)

    def decode_cached_items(
        self,
        *,
        content_signature: str,
        raw_bytes: bytes,
        stream: io.BytesIO,
        context: CollectedFamilyCacheContext,
    ) -> tuple[object, ...]:
        del content_signature, raw_bytes, stream, context
        return self.items


@dataclass(frozen=True)
class _SplitCollectedFamilyCacheHeader(_CollectedFamilyCacheMetadata):
    """Header written ahead of pre-serialized items in a single-pass cache entry."""

    def decode_cached_items(
        self,
        *,
        content_signature: str,
        raw_bytes: bytes,
        stream: io.BytesIO,
        context: CollectedFamilyCacheContext,
    ) -> tuple[object, ...]:
        if content_signature == _EMPTY_TUPLE_CACHE_DIGEST.signature:
            return ()
        if self.checkout_root is not None:
            return cast(tuple[object, ...], pickle.load(stream))
        return cast(
            tuple[object, ...],
            context.decode_portable_stream(raw_bytes, stream),
        )


@dataclass(frozen=True)
class _PreSerializedFamilyCachePayload(CollectedFamilyCachePayload[ShapeItemT]):
    """A cache payload whose items were already serialized while computing their digest."""

    pickled_items: bytes = b""
    portable: bool = True

    def serialized_payload_bytes(self, owner, prefix):
        return owner.serialize_preserialized_payload(self, prefix)


def _registry_member_key(registered_type: type[_TRegistered]) -> tuple[str, int, str]:
    return (
        registered_type.__module__,
        cast(int, registered_type.__dict__.get("__firstlineno__", 0)),
        registered_type.__qualname__,
    )


def _registered_type_token(_name: str, cls: type[_TRegistered]) -> str | None:
    if cls.__dict__.get("_registry_skip", False):
        return None
    return f"{cls.__module__}:{cls.__qualname__}"


def _is_direct_registered_descendant(
    candidate: type[_TRegistered],
    root: type[_TRegisteredType],
    *,
    registry_base: type,
) -> bool:
    if not issubclass(candidate, root):
        return False
    if not root.__dict__.get("_registry_root", False):
        return True
    for ancestor in candidate.__mro__[1:]:
        if ancestor is root:
            return True
        if not issubclass(ancestor, registry_base):
            continue
        if ancestor.__dict__.get("_registry_root", False):
            return False
    return False


class RegisteredTypeLineage:
    def __init__(self) -> None:
        self._ordered_cache: dict[tuple[type, int, int], tuple[type, ...]] = {}
        self._direct_cache: dict[tuple[type, type, int, int], tuple[type, ...]] = {}

    def ordered_registered_types(
        self,
        root: type[_TRegisteredType],
    ) -> tuple[type[_TRegisteredType], ...]:
        registry = root.__registry__
        cache_key = (root, id(registry), len(registry))
        cached = self._ordered_cache.get(cache_key)
        if cached is not None:
            return cast(tuple[type[_TRegisteredType], ...], cached)
        seen: set[type[_TRegisteredType]] = set()
        ordered: list[type[_TRegisteredType]] = []
        for registered_type in sorted(
            registry.values(),
            key=_registry_member_key,
        ):
            registered_class = cast(type[_TRegisteredType], registered_type)
            if registered_class in seen or not issubclass(registered_class, root):
                continue
            seen.add(registered_class)
            ordered.append(registered_class)
        result = tuple(ordered)
        self._ordered_cache[cache_key] = result
        return result

    def direct_registered_types(
        self, root: type[_TRegisteredType], *, registry_base: type
    ) -> tuple[type[_TRegisteredType], ...]:
        registry = root.__registry__
        cache_key = (root, registry_base, id(registry), len(registry))
        cached = self._direct_cache.get(cache_key)
        if cached is not None:
            return cast(tuple[type[_TRegisteredType], ...], cached)
        result = tuple(
            (
                registered_type
                for registered_type in self.ordered_registered_types(root)
                if _is_direct_registered_descendant(
                    registered_type, root, registry_base=registry_base
                )
            )
        )
        self._direct_cache[cache_key] = result
        return result


REGISTERED_TYPE_LINEAGE = RegisteredTypeLineage()


class ModuleShapeSpec(Generic[ShapeItemT], ABC):
    """Abstract collector that emits semantic items from one parsed module."""

    @abstractmethod
    def collect(self, parsed_module: ParsedModule) -> list[ShapeEmission[ShapeItemT]]:
        raise NotImplementedError


class SharedRegistryRootBase:
    __registry_key__ = "__registry_token__"
    __key_extractor__ = _registered_type_token
    _registry_root: ClassVar[bool] = False


class AutoRegisteredModuleShapeSpec(
    SharedRegistryRootBase,
    ModuleShapeSpec[ShapeItemT],
    Generic[ShapeItemT],
    metaclass=AutoRegisterMeta,
):
    """Module shape spec family whose concrete subclasses self-register."""

    __registry__: ClassVar[dict[str, type[AutoRegisteredModuleShapeSpec]]] = {}
    __skip_if_no_key__ = True

    @classmethod
    def registered_specs(cls) -> tuple[AutoRegisteredModuleShapeSpec, ...]:
        """Return concrete specs registered directly under this root."""
        return tuple(
            (
                spec_type()
                for spec_type in REGISTERED_TYPE_LINEAGE.direct_registered_types(
                    cls, registry_base=AutoRegisteredModuleShapeSpec
                )
            )
        )

    @classmethod
    def all_registered_specs(cls) -> tuple[AutoRegisteredModuleShapeSpec, ...]:
        """Return all concrete specs reachable from descendant registry roots."""
        return tuple(
            (
                spec_type()
                for spec_type in REGISTERED_TYPE_LINEAGE.ordered_registered_types(cls)
            )
        )


class FocusedSiteModuleFamilyMixin:
    """Local-only site-module family: active only when target modules have sites."""

    focused_report_local_only: ClassVar[bool] = True

    @classmethod
    def resolved_cache_payload_max_bytes(cls, default: int) -> int:
        """Return this family's per-entry cache byte ceiling, or `default` when unspecified."""

        return default if cls.cache_payload_max_bytes is None else cls.cache_payload_max_bytes

    @classmethod
    def has_focused_report_targets(cls, items: Sequence[object]) -> bool:
        del cls
        return any(bool(item.sites) for item in items)  # type: ignore[attr-defined]


def _site_items_have_sites(items: tuple[object, ...], config: object) -> bool:
    del config
    return any(bool(item.sites) for item in items)  # type: ignore[attr-defined]


class PresenceSiteModuleFamilyMixin:
    """Cross-module site family whose context modules are needed only when target
    modules contain at least one site."""

    report_presence_predicate: ClassVar[
        Callable[[tuple[object, ...], object], bool] | None
    ] = staticmethod(_site_items_have_sites)


class CollectedFamily(
    SharedRegistryRootBase,
    Generic[ShapeItemT],
    ABC,
    metaclass=AutoRegisterMeta,
):
    """Registered family of collected items keyed by a runtime item type."""

    __registry__: ClassVar[dict[str, type[CollectedFamily]]] = {}
    __skip_if_no_key__ = True
    item_type: ClassVar[type[ShapeItemT]]
    cache_payload_max_bytes: ClassVar[int | None] = None
    source_collector: ClassVar[
        Callable[[SourceModule, NativePythonSyntaxIndex], list[object] | None] | None
    ] = None
    source_demand_collector: ClassVar[
        Callable[
            [SourceModule, NativePythonSyntaxIndex, object],
            list[object] | None,
        ]
        | None
    ] = None
    ast_demand_collector: ClassVar[
        Callable[[ParsedModule, object], list[object]] | None
    ] = None
    report_presence_predicate: ClassVar[
        Callable[[tuple[object, ...], object], bool] | None
    ] = None
    report_demand_context_predicate: ClassVar[Callable[[object], bool] | None] = None
    focused_report_local_only: ClassVar[bool] = False
    isolate_build_shard: ClassVar[bool] = False
    focused_report_always_full_context: ClassVar[bool] = False

    @classmethod
    def prewarm_full_context_in_focused_scope(
        cls,
        full_context_user_count: int,
    ) -> bool:
        """Whether a report-scoped scan should prewarm this family across all context modules."""
        return cls.focused_report_always_full_context or full_context_user_count >= 2
    @classmethod
    def stable_cache_digest_for_checkout(
        cls,
        items: tuple[ShapeItemT, ...],
        relocation: CheckoutRelocation,
    ) -> StableCacheDigest:
        return StableCacheDigest.of(items, relocation)

    @classmethod
    def stable_cache_digest_local(
        cls,
        items: tuple[ShapeItemT, ...],
    ) -> StableCacheDigest:
        return StableCacheDigest.of(items, None)

    @classmethod
    def resolved_cache_payload_max_bytes(cls, default: int) -> int:
        """Return this family's per-entry cache byte ceiling, or `default` when unspecified."""

        return default if cls.cache_payload_max_bytes is None else cls.cache_payload_max_bytes

    @classmethod
    def has_focused_report_targets(cls, items: Sequence[object]) -> bool:
        """Return whether collected local-only items contain any target site."""

        del cls
        return bool(items)

    @classmethod
    def modules_in(
        cls, groups: Mapping[type[CollectedFamily], Sequence[object]]
    ) -> Sequence[ShapeItemT]:
        """This family's items out of a scan's projections grouped by family.

        The grouping holds every family's items under one value type; the
        family's own item type is what its entry holds.
        """

        return cast(Sequence[ShapeItemT], groups[cls])

    @classmethod
    def registered_families(cls) -> CollectedFamilyTypes:
        """Return concrete families registered directly under this root."""
        return REGISTERED_TYPE_LINEAGE.direct_registered_types(
            cls, registry_base=CollectedFamily
        )

    @classmethod
    def all_registered_families(cls) -> CollectedFamilyTypes:
        """Return all concrete families reachable from descendant registry roots."""
        return REGISTERED_TYPE_LINEAGE.ordered_registered_types(cls)

    @classmethod
    def registered_implementation_module_names(cls) -> tuple[str, ...]:
        """Project every family producer dependency through registered leaves."""

        return declaration_implementation_module_names(cls.all_registered_families())

    @classmethod
    @ScanCache.cached
    def implementation_identity(cls) -> CollectedFamilyImplementationIdentity:
        """Derive projection semantics from the family's declared owners."""

        return CollectedFamilyImplementationIdentity.from_family(cls)

    @classmethod
    def collect_source(
        cls,
        source_module: SourceModule,
        syntax_index: NativePythonSyntaxIndex,
    ) -> list[ShapeItemT] | None:
        """Collect without a Python AST, or request the exact AST fallback."""

        if cls.source_collector is None:
            return None
        items = cls.source_collector(source_module, syntax_index)
        if items is None:
            return None
        return [item for item in items if isinstance(item, cls.item_type)]

    @classmethod
    def collect_demanded_source(
        cls,
        source_module: SourceModule,
        syntax_index: NativePythonSyntaxIndex,
        demand: object,
    ) -> list[ShapeItemT] | None:
        """Collect an exact demand view without persisting it as a full family."""

        if isinstance(demand, CollectedFamilyPresenceDemand):
            if not demand.include_context:
                return []
            return cls.collect_source(source_module, syntax_index)
        if isinstance(demand, CollectedFamilyModuleSubsetDemand):
            if source_module.module_name not in demand.included_module_names:
                return []
            return cls.collect_source(source_module, syntax_index)
        if cls.source_demand_collector is None:
            return None
        items = cls.source_demand_collector(source_module, syntax_index, demand)
        if items is None:
            return None
        return [item for item in items if isinstance(item, cls.item_type)]

    @classmethod
    def collect_demanded(
        cls,
        parsed_module: ParsedModule,
        demand: object,
    ) -> list[ShapeItemT] | None:
        """Collect an exact AST demand view, or request the full-family fallback."""

        if isinstance(demand, CollectedFamilyPresenceDemand):
            return None if demand.include_context else []
        if isinstance(demand, CollectedFamilyModuleSubsetDemand):
            return (
                None
                if parsed_module.module_name in demand.included_module_names
                else []
            )
        if cls.ast_demand_collector is None:
            return None
        items = cls.ast_demand_collector(parsed_module, demand)
        return [item for item in items if isinstance(item, cls.item_type)]

    @classmethod
    def report_demand(
        cls,
        target_items: tuple[object, ...],
        config: object,
    ) -> CollectedFamilyDemand | None:
        """Derive context demand from complete report-target family items."""

        if cls.focused_report_local_only:
            return CollectedFamilyPresenceDemand(include_context=False)
        if cls.report_presence_predicate is not None:
            return CollectedFamilyPresenceDemand(
                include_context=cls.report_presence_predicate(target_items, config)
            )
        return None

    @classmethod
    def report_demand_includes_context(cls, demand: object) -> bool:
        """Return whether one exact report demand can consume context facts."""

        if isinstance(demand, CollectedFamilyPresenceDemand):
            return demand.include_context
        if isinstance(demand, CollectedFamilyModuleSubsetDemand):
            return bool(demand.included_module_names)
        predicate = cls.report_demand_context_predicate
        return True if predicate is None else predicate(demand)

    @classmethod
    def can_collect_demanded_source(cls, demand: object) -> bool:
        if isinstance(demand, CollectedFamilyPresenceDemand):
            return not demand.include_context or cls.source_collector is not None
        if isinstance(demand, CollectedFamilyModuleSubsetDemand):
            return not demand.included_module_names or cls.source_collector is not None
        return cls.source_demand_collector is not None

    @classmethod
    def can_collect_source(cls, demand: object | None = None) -> bool:
        if demand is not None:
            return cls.can_collect_demanded_source(demand)
        return cls.source_collector is not None

    @classmethod
    def project_cached_demand(
        cls,
        items: tuple[object, ...],
        demand: object,
    ) -> tuple[ShapeItemT, ...]:
        """Derive the non-persistent focused view from a complete cache payload."""

        if isinstance(demand, CollectedFamilyPresenceDemand):
            return (
                tuple(item for item in items if isinstance(item, cls.item_type))
                if demand.include_context
                else ()
            )
        return tuple(item for item in items if isinstance(item, cls.item_type))

    @classmethod
    @abstractmethod
    def collect(cls, parsed_module: ParsedModule) -> list[ShapeItemT]:
        raise NotImplementedError


_KNOWN_CACHE_DIRS: set[Path] = set()


def _ensure_cache_dir(directory: Path) -> None:
    if directory not in _KNOWN_CACHE_DIRS:
        directory.mkdir(parents=True, exist_ok=True)
        _KNOWN_CACHE_DIRS.add(directory)


class _FamilySqliteStore[ValueT]:
    """Per-cache-dir WAL SQLite key-value store keyed by immutable `cache_token`.

    Replaces per-file `.pickle` opens across 256 shard directories with one chunked
    SQLite batch lookup per family, and buffers per-module writes in memory so cold
    population commits in chunked `BEGIN IMMEDIATE ... executemany ... COMMIT`
    transactions instead of per-module autocommits.
    """

    DB_FILENAME: ClassVar[str]
    TABLE_NAME: ClassVar[str]
    VALUE_COLUMN: ClassVar[str]
    _SCHEMA_SQL: ClassVar[str]
    _CHUNK_SIZE: ClassVar[int] = 900
    _FLUSH_THRESHOLD: ClassVar[int] = 4096
    _conns: ClassVar[dict[tuple[int, int, Path, str], sqlite3.Connection]] = {}
    _initialized: ClassVar[set[tuple[int, int, Path, str]]] = set()
    _pending: ClassVar[dict[tuple[int, int, Path, str], dict[str, object]]] = {}
    _stores_by_filename: ClassVar[dict[str, type[_FamilySqliteStore[object]]]] = {}

    def __init_subclass__(cls, **kwargs: object) -> None:
        super().__init_subclass__(**kwargs)
        db_filename = getattr(cls, "DB_FILENAME", None)
        if isinstance(db_filename, str):
            _FamilySqliteStore._stores_by_filename[db_filename] = cast(
                type[_FamilySqliteStore[object]], cls
            )

    @classmethod
    def _store_key(cls, cache_dir: Path) -> tuple[int, int, Path, str]:
        return (os.getpid(), threading.get_ident(), cache_dir, cls.DB_FILENAME)

    @classmethod
    def _ensure_schema(
        cls,
        conn: sqlite3.Connection,
        key: tuple[int, int, Path, str],
    ) -> None:
        mode_row = conn.execute("PRAGMA journal_mode").fetchone()
        if mode_row is None or str(mode_row[0]).lower() != "wal":
            conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA wal_autocheckpoint=4000")
        conn.execute(cls._SCHEMA_SQL)
        cls._initialized.add(key)

    @classmethod
    def _is_corruption_error(cls, exc: sqlite3.Error) -> bool:
        return is_sqlite_corruption_error(exc)

    @classmethod
    def _quarantine_corrupted_db(cls, cache_dir: Path) -> None:
        key = cls._store_key(cache_dir)
        conn = cls._conns.pop(key, None)
        cls._initialized.discard(key)
        if conn is not None:
            try:
                conn.close()
            except sqlite3.Error:
                pass
        unlink_sqlite_db_files(cache_dir / cls.DB_FILENAME)

    @classmethod
    def _evict_tokens(cls, cache_dir: Path, tokens: Sequence[str]) -> None:
        if not tokens:
            return
        pending = cls._pending.get(cls._store_key(cache_dir))
        if pending:
            for token in tokens:
                pending.pop(token, None)
        conn = cls._connect(cache_dir, create=False)
        if conn is None:
            return
        try:
            conn.execute("BEGIN IMMEDIATE")
            for start in range(0, len(tokens), cls._CHUNK_SIZE):
                chunk = tokens[start : start + cls._CHUNK_SIZE]
                placeholders = ",".join("?" * len(chunk))
                conn.execute(
                    f"DELETE FROM {cls.TABLE_NAME} "
                    f"WHERE cache_token IN ({placeholders})",
                    chunk,
                )
            conn.execute("COMMIT")
        except sqlite3.Error as exc:
            try:
                conn.execute("ROLLBACK")
            except sqlite3.Error:
                pass
            if cls._is_corruption_error(exc):
                cls._quarantine_corrupted_db(cache_dir)

    @classmethod
    def _connect(
        cls, cache_dir: Path, *, create: bool, _retry_on_corruption: bool = True
    ) -> sqlite3.Connection | None:
        key = cls._store_key(cache_dir)
        conn = cls._conns.get(key)
        if conn is not None:
            if create and key not in cls._initialized:
                try:
                    cls._ensure_schema(conn, key)
                except sqlite3.Error as exc:
                    if _retry_on_corruption and cls._is_corruption_error(exc):
                        cls._quarantine_corrupted_db(cache_dir)
                        return cls._connect(
                            cache_dir, create=create, _retry_on_corruption=False
                        )
                    return None
                except OSError:
                    return None
            return conn
        db_path = cache_dir / cls.DB_FILENAME
        existed = db_path.is_file()
        if not create and not existed:
            return None
        try:
            if create:
                _ensure_cache_dir(cache_dir)
            conn = open_wal_sqlite(
                db_path,
                timeout=15.0,
                busy_timeout_ms=15_000,
                ensure_wal=False,
            )
            conn.execute("PRAGMA mmap_size=0")
            conn.execute("PRAGMA cache_size=-16384")
            conn.execute("PRAGMA temp_store=MEMORY")
            if create:
                cls._ensure_schema(conn, key)
            cls._conns[key] = conn
            return conn
        except sqlite3.Error as exc:
            if cls._is_corruption_error(exc):
                cls._quarantine_corrupted_db(cache_dir)
                if create and _retry_on_corruption:
                    return cls._connect(
                        cache_dir, create=create, _retry_on_corruption=False
                    )
            return None
        except OSError:
            return None

    @classmethod
    def lookup_many(cls, cache_dir: Path, tokens: Sequence[str]) -> dict[str, ValueT]:
        if not tokens:
            return {}
        found: dict[str, ValueT] = {}
        pending = cls._pending.get(cls._store_key(cache_dir))
        if pending:
            remaining: list[str] = []
            for token in tokens:
                if token in pending:
                    found[token] = cast(ValueT, pending[token])
                else:
                    remaining.append(token)
            if not remaining:
                return found
            query_tokens: Sequence[str] = remaining
        else:
            query_tokens = tokens
        conn = cls._connect(cache_dir, create=False)
        if conn is None:
            return found
        try:
            for start in range(0, len(query_tokens), cls._CHUNK_SIZE):
                chunk = query_tokens[start : start + cls._CHUNK_SIZE]
                placeholders = ",".join("?" * len(chunk))
                rows = conn.execute(
                    f"SELECT cache_token, {cls.VALUE_COLUMN} FROM {cls.TABLE_NAME} "
                    f"WHERE cache_token IN ({placeholders})",
                    chunk,
                )
                for token, value in rows:
                    found[token] = value
        except sqlite3.Error as exc:
            if cls._is_corruption_error(exc):
                cls._quarantine_corrupted_db(cache_dir)
            return found
        return found

    @classmethod
    def existing_tokens(
        cls, cache_dir: Path, tokens: Sequence[str]
    ) -> set[str]:
        if not tokens:
            return set()
        found: set[str] = set()
        pending = cls._pending.get(cls._store_key(cache_dir))
        if pending:
            remaining: list[str] = []
            for token in tokens:
                if token in pending:
                    found.add(token)
                else:
                    remaining.append(token)
            if not remaining:
                return found
            query_tokens: Sequence[str] = remaining
        else:
            query_tokens = tokens
        conn = cls._connect(cache_dir, create=False)
        if conn is None:
            return found
        try:
            for start in range(0, len(query_tokens), cls._CHUNK_SIZE):
                chunk = query_tokens[start : start + cls._CHUNK_SIZE]
                placeholders = ",".join("?" * len(chunk))
                rows = conn.execute(
                    f"SELECT cache_token FROM {cls.TABLE_NAME} "
                    f"WHERE cache_token IN ({placeholders})",
                    chunk,
                )
                for (token,) in rows:
                    found.add(token)
        except sqlite3.Error as exc:
            if cls._is_corruption_error(exc):
                cls._quarantine_corrupted_db(cache_dir)
            return found
        return found

    @classmethod
    def exists(cls, cache_dir: Path, token: str) -> bool:
        pending = cls._pending.get(cls._store_key(cache_dir))
        if pending is not None and token in pending:
            return True
        conn = cls._connect(cache_dir, create=False)
        if conn is None:
            return False
        try:
            row = conn.execute(
                f"SELECT 1 FROM {cls.TABLE_NAME} WHERE cache_token = ?",
                (token,),
            ).fetchone()
            return row is not None
        except sqlite3.Error as exc:
            if cls._is_corruption_error(exc):
                cls._quarantine_corrupted_db(cache_dir)
            return False

    @classmethod
    def _write_pairs(
        cls,
        cache_dir: Path,
        pairs: Sequence[tuple[str, ValueT]],
    ) -> None:
        if not pairs:
            return
        for attempt in range(2):
            conn = cls._connect(cache_dir, create=True)
            if conn is None:
                return
            try:
                conn.execute("BEGIN IMMEDIATE")
                conn.executemany(
                    f"INSERT OR REPLACE INTO {cls.TABLE_NAME} "
                    f"(cache_token, {cls.VALUE_COLUMN}) VALUES (?, ?)",
                    pairs,
                )
                conn.execute("COMMIT")
                return
            except sqlite3.Error as exc:
                try:
                    conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                if attempt == 0 and cls._is_corruption_error(exc):
                    cls._quarantine_corrupted_db(cache_dir)
                    continue
                return

    @classmethod
    def record_one(cls, cache_dir: Path, token: str, value: ValueT) -> None:
        key = cls._store_key(cache_dir)
        buf = cls._pending.get(key)
        if buf is None:
            buf = {}
            cls._pending[key] = buf
        buf[token] = value
        if len(buf) >= cls._FLUSH_THRESHOLD:
            cls.flush_dir(cache_dir)

    @classmethod
    def flush_dir(cls, cache_dir: Path) -> None:
        key = cls._store_key(cache_dir)
        buf = cls._pending.pop(key, None)
        if not buf:
            return
        cls._write_pairs(
            cache_dir,
            cast(list[tuple[str, ValueT]], list(buf.items())),
        )

    @classmethod
    def record_many(
        cls, cache_dir: Path, pairs: Sequence[tuple[str, ValueT]]
    ) -> None:
        key = cls._store_key(cache_dir)
        pending = cls._pending.pop(key, None)
        if pending:
            merged: dict[str, ValueT] = cast(dict[str, ValueT], pending)
            for token, value in pairs:
                merged[token] = value
            cls._write_pairs(cache_dir, list(merged.items()))
            return
        cls._write_pairs(cache_dir, pairs)


_SQLITE_CORRUPTION_ERROR_MARKERS: tuple[str, ...] = (
    "malformed",
    "not a database",
    "corrupt",
)


def is_sqlite_corruption_error(exc: sqlite3.Error) -> bool:
    """True when `exc` reports structural SQLite database or WAL corruption."""

    message = str(exc).lower()
    return any(marker in message for marker in _SQLITE_CORRUPTION_ERROR_MARKERS)


def unlink_sqlite_db_files(db_path: Path) -> None:
    """Remove a disposable SQLite database and its WAL/SHM/journal sidecars."""

    for suffix in ("", "-wal", "-shm", "-journal"):
        candidate = db_path.with_name(db_path.name + suffix)
        try:
            candidate.unlink(missing_ok=True)
        except OSError:
            pass


def flush_family_sqlite_stores() -> None:
    """Commit all buffered `_FamilySqliteStore` writes for the current thread."""

    pid = os.getpid()
    tid = threading.get_ident()
    pending_keys = [
        key for key in tuple(_FamilySqliteStore._pending) if key[0] == pid and key[1] == tid
    ]
    for _pid, _tid, cache_dir, db_filename in pending_keys:
        store_cls = _FamilySqliteStore._stores_by_filename.get(db_filename)
        if store_cls is not None:
            store_cls.flush_dir(cache_dir)


def close_family_sqlite_stores_for_fork() -> None:
    """Flush pending writes and close parent SQLite connections before `os.fork()`.

    Keeping WAL/SHM file descriptors open across `fork()` lets child finalizers
    release POSIX locks or tear shared-memory indices.
    """

    flush_family_sqlite_stores()
    pid = os.getpid()
    for key in [k for k in _FamilySqliteStore._conns if k[0] == pid]:
        conn = _FamilySqliteStore._conns.pop(key, None)
        _FamilySqliteStore._initialized.discard(key)
        if conn is not None:
            try:
                conn.close()
            except sqlite3.Error:
                pass


def _discard_inherited_family_sqlite_state() -> None:
    """Drop parent-PID SQLite handles and buffers after `os.fork()`."""

    pid = os.getpid()
    for key in [k for k in _FamilySqliteStore._pending if k[0] != pid]:
        _FamilySqliteStore._pending.pop(key, None)
    for key in [k for k in _FamilySqliteStore._conns if k[0] != pid]:
        _FamilySqliteStore._conns.pop(key, None)
    for key in [k for k in _FamilySqliteStore._initialized if k[0] != pid]:
        _FamilySqliteStore._initialized.discard(key)


atexit.register(flush_family_sqlite_stores)
if hasattr(os, "register_at_fork"):
    os.register_at_fork(
        before=close_family_sqlite_stores_for_fork,
        after_in_child=_discard_inherited_family_sqlite_state,
    )


class _FamilySignatureIndex(_FamilySqliteStore[str]):
    """Per-cache-dir SQLite index mapping `identity.cache_token` -> 32-hex content signature."""

    DB_FILENAME = "signatures.sqlite3"
    TABLE_NAME = "family_signatures"
    VALUE_COLUMN = "content_signature"
    _SCHEMA_SQL = (
        "CREATE TABLE IF NOT EXISTS family_signatures ("
        "cache_token TEXT PRIMARY KEY, "
        "content_signature TEXT NOT NULL"
        ") WITHOUT ROWID"
    )


class _FamilyEntryStore(_FamilySqliteStore[bytes]):
    """Per-cache-dir SQLite blob store mapping `identity.cache_token` -> zlib-compressed entry bytes.

    Uses a standard ROWID table (never `WITHOUT ROWID`) because entry payloads are
    kilobyte-to-megabyte blobs: keeping the `cache_token` index separate from the
    blob pages avoids B-tree page-split stalls as the shared cache grows.
    """

    DB_FILENAME = "entries-v2.sqlite3"
    TABLE_NAME = "family_entries"
    VALUE_COLUMN = "payload"
    _ZLIB_MAGIC: ClassVar[bytes] = b"\x00Z1\x00"
    _SCHEMA_SQL = (
        "CREATE TABLE IF NOT EXISTS family_entries ("
        "cache_token TEXT PRIMARY KEY, "
        "payload BLOB NOT NULL"
        ")"
    )

    @classmethod
    def _encode_value(cls, value: bytes) -> bytes:
        return cls._ZLIB_MAGIC + zlib.compress(value, 1)

    @classmethod
    def _decode_value(cls, value: bytes) -> bytes | None:
        if value.startswith(cls._ZLIB_MAGIC):
            try:
                return zlib.decompress(value[len(cls._ZLIB_MAGIC) :])
            except zlib.error:
                return None
        return value

    @classmethod
    def lookup_many_encoded(cls, cache_dir: Path, tokens: Sequence[str]) -> dict[str, bytes]:
        return super().lookup_many(cache_dir, tokens)

    @classmethod
    def lookup_many(cls, cache_dir: Path, tokens: Sequence[str]) -> dict[str, bytes]:
        raw = cls.lookup_many_encoded(cache_dir, tokens)
        decoded: dict[str, bytes] = {}
        bad_tokens: list[str] = []
        for tok, val in raw.items():
            body = cls._decode_value(val)
            if body is None:
                bad_tokens.append(tok)
            else:
                decoded[tok] = body
        if bad_tokens:
            cls._evict_tokens(cache_dir, bad_tokens)
        return decoded

    @classmethod
    def _write_pairs(
        cls, cache_dir: Path, pairs: Sequence[tuple[str, bytes]]
    ) -> None:
        if not pairs:
            return
        encoded = [(tok, cls._encode_value(val)) for tok, val in pairs]
        super()._write_pairs(cache_dir, encoded)


def _collected_family_cache_path(
    cache_dir: Path,
    identity: CollectedFamilyCacheIdentity,
) -> Path:
    token = identity.cache_token
    return cache_dir / token[:2] / f"{token}.pickle"


def collected_family_items_content_signature(
    items: tuple[object, ...],
    relocation: CheckoutRelocation | None = None,
) -> str:
    """Content identity of collected items; checkout paths relocated, so every
    checkout of the same content derives the same signature."""

    return StableCacheDigest.of(items, relocation).signature


@dataclass(frozen=True)
class StableCacheDigest:
    """Content signature and syntax-retention check computed in one pass."""

    signature: str
    retains_syntax: bool

    @classmethod
    def of(
        cls, value: object, relocation: CheckoutRelocation | None = None
    ) -> StableCacheDigest:
        if value is _EMPTY_TUPLE:
            return _EMPTY_TUPLE_CACHE_DIGEST
        try:
            buffer = io.BytesIO()
            pickler = _StableDigestPickler(buffer, relocation)
            pickler.dump(value)
        except (pickle.PicklingError, TypeError, AttributeError):
            pickler = None
        if (
            pickler is not None
            and not pickler.retains_syntax
            and not pickler.has_str_subclass_root
        ):
            data = buffer.getvalue()
            portable = relocation is None or not relocation.is_mentioned_in(data)
            if not portable:
                data = pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL)
            if not pickler.has_unordered:
                signature = hashlib.blake2s(
                    b"pickle-v1:" + data, digest_size=16
                ).hexdigest()
                return PreSerializedCacheDigest(
                    signature=signature,
                    retains_syntax=False,
                    pickled_items=data,
                    portable=portable,
                )
            hasher = _StableCacheHasher(relocation if portable else None)
            hasher.feed(value)
            if hasher.bound_to_checkout:
                hasher = _StableCacheHasher(None)
                hasher.feed(value)
                if portable:
                    data = pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL)
                    portable = False
            if not hasher.retains_syntax:
                return PreSerializedCacheDigest(
                    signature=hasher.hexdigest(),
                    retains_syntax=False,
                    pickled_items=data,
                    portable=portable,
                )
            return cls(hasher.hexdigest(), True)
        hasher = _StableCacheHasher(relocation)
        hasher.feed(value)
        if hasher.bound_to_checkout:
            hasher = _StableCacheHasher(None)
            hasher.feed(value)
        return cls(hasher.hexdigest(), hasher.retains_syntax)

    def cache_payload(self, identity, items):
        """Construct the collected-family cache payload for this digest."""
        return CollectedFamilyCachePayload(identity=identity, items=items, ast_free=True)


@dataclass(frozen=True)
class PreSerializedCacheDigest(StableCacheDigest):
    """A cache digest whose deterministic, syntax-free pickle bytes are already built."""

    pickled_items: bytes
    portable: bool

    def cache_payload(self, identity, items):
        return _PreSerializedFamilyCachePayload(identity=identity, items=items, ast_free=True, pickled_items=self.pickled_items, portable=self.portable)


_EMPTY_TUPLE: tuple[object, ...] = ()
_EMPTY_TUPLE_PICKLE = pickle.dumps(_EMPTY_TUPLE, protocol=pickle.HIGHEST_PROTOCOL)
def _pre_serialized_cache_digest(data: bytes) -> PreSerializedCacheDigest:
    return PreSerializedCacheDigest(
        signature=hashlib.blake2s(b"pickle-v1:" + data, digest_size=16).hexdigest(),
        retains_syntax=False,
        pickled_items=data,
        portable=True,
    )


_EMPTY_TUPLE_CACHE_DIGEST = _pre_serialized_cache_digest(_EMPTY_TUPLE_PICKLE)


def fast_portable_cache_digest(
    items: tuple[object, ...],
    relocation: CheckoutRelocation,
    *,
    file_path_types: tuple[type, ...] = (),
) -> StableCacheDigest:
    if not items:
        return _EMPTY_TUPLE_CACHE_DIGEST
    portable_data = relocation.fast_portable_dumps(
        items,
        file_path_types=file_path_types,
    )
    if portable_data is not None:
        return _pre_serialized_cache_digest(portable_data)
    return StableCacheDigest.of(items, relocation)


def fast_local_cache_digest(items: tuple[object, ...]) -> StableCacheDigest:
    if not items:
        return _EMPTY_TUPLE_CACHE_DIGEST
    return _pre_serialized_cache_digest(
        pickle.dumps(items, protocol=pickle.HIGHEST_PROTOCOL)
    )


class AstFreeCollectedFamily(CollectedFamily[ShapeItemT]):
    """CollectedFamily whose items contain no AST nodes and pickle deterministically."""

    @classmethod
    def stable_cache_digest_local(
        cls,
        items: tuple[ShapeItemT, ...],
    ) -> StableCacheDigest:
        return fast_local_cache_digest(items)


class _StableDigestPickler(pickle.Pickler):
    """Single-pass C pickler that relocates checkout paths while proving the
    value carries no ASTs, no unordered collections, and no non-field state."""

    def __init__(
        self, handle: BinaryIO, relocation: CheckoutRelocation | None
    ) -> None:
        super().__init__(handle, protocol=pickle.HIGHEST_PROTOCOL)
        self._relocation = relocation
        if relocation is not None:
            roots = relocation.root_texts
            self._root0 = roots[0]
            self._root0_len = len(roots[0])
            self._extra_roots = roots[1:]
        else:
            self._root0 = ""
            self._root0_len = 0
            self._extra_roots = ()
        self._root0_first = self._root0[0] if self._root0 else ""
        self.retains_syntax = False
        self.has_unordered = False
        self.has_str_subclass_root = False

    _known_dataclass_field_tuples: ClassVar[set[tuple[str, ...]]] = set()
    _fast_opaque_types: ClassVar[set[type]] = {
        int,
        tuple,
        list,
        type(None),
        bool,
        float,
        bytes,
        type,
    }
    _dict_dataclass_fields: ClassVar[dict[type, tuple[str, ...]]] = {}

    def persistent_id(self, obj: object) -> tuple[object, ...] | None:
        obj_type = type(obj)
        if obj_type is str:
            root0 = self._root0
            if root0:
                text = cast(str, obj)
                if text and text[0] == self._root0_first:
                    if text.startswith(root0):
                        root0_len = self._root0_len
                        if len(text) == root0_len or text[root0_len] == "/":
                            return ("checkout", None, text[root0_len:])
                if self._extra_roots:
                    for root in self._extra_roots:
                        if text.startswith(root) and (
                            len(text) == len(root) or text[len(root)] == "/"
                        ):
                            return ("checkout", None, text[len(root) :])
            return None
        if obj_type in self._fast_opaque_types:
            return None
        if obj_type is dict:
            dict_obj = cast(dict[object, object], obj)
            if (
                len(dict_obj) <= 1
                or tuple(dict_obj) in self._known_dataclass_field_tuples
            ):
                return None
            self.has_unordered = True
            return None
        if obj_type is set or obj_type is frozenset:
            if len(cast(set[object] | frozenset[object], obj)) > 1:
                self.has_unordered = True
            return None
        cached_fields = self._dict_dataclass_fields.get(obj_type)
        if cached_fields is not None:
            obj_dict = obj.__dict__
            if len(obj_dict) != len(cached_fields) or tuple(obj_dict) != cached_fields:
                self.has_unordered = True
            return None
        if isinstance(obj, type):
            self._fast_opaque_types.add(obj_type)
            return None
        if isinstance(obj, (ast.AST, ParsedModule)):
            self.retains_syntax = True
            return None
        if isinstance(obj, PurePath):
            if self._relocation is not None:
                return self._relocation.relative_id(obj)
            return None
        if isinstance(obj, str):
            if self._relocation is not None and any(
                root in obj for root in self._relocation.root_texts
            ):
                self.has_str_subclass_root = True
            return None
        if isinstance(obj, (dict, set, frozenset)):
            self.has_unordered = True
            return None
        field_names = dataclass_field_names(obj_type)
        if not field_names:
            self._fast_opaque_types.add(obj_type)
            return None
        if isinstance(obj, DeclaredPickleState):
            self._known_dataclass_field_tuples.add(field_names)
            self._fast_opaque_types.add(obj_type)
            return None
        raw_dict = getattr(obj, "__dict__", None)
        if raw_dict is None:
            self._known_dataclass_field_tuples.add(field_names)
            self._fast_opaque_types.add(obj_type)
            return None
        self._dict_dataclass_fields[obj_type] = field_names
        if type(raw_dict) is dict:
            if (
                len(raw_dict) == len(field_names)
                and tuple(raw_dict) == field_names
            ):
                self._known_dataclass_field_tuples.add(field_names)
            else:
                self.has_unordered = True
        return None


class _StableCacheHasher:
    """Stream order-independent, checkout-relocated value encodings directly into blake2s."""

    def __init__(self, relocation: CheckoutRelocation | None) -> None:
        self.roots = () if relocation is None else relocation.root_texts
        self.bound_to_checkout = False
        self.retains_syntax = False
        self._hasher = hashlib.blake2s(digest_size=16)

    def hexdigest(self) -> str:
        return self._hasher.hexdigest()

    def _update_text(self, value: str) -> None:
        encoded = value.encode("utf-8", "surrogatepass")
        self._hasher.update(len(encoded).to_bytes(8, "little"))
        self._hasher.update(encoded)

    def _feed_relocated_text(self, value: str) -> None:
        for root in self.roots:
            if value.startswith(root) and (
                len(value) == len(root) or value[len(root)] == "/"
            ):
                self._hasher.update(b"C")
                self._update_text(value[len(root) :])
                return
            if root in value:
                self.bound_to_checkout = True
        self._hasher.update(b"S")
        self._update_text(value)

    def _sub_digest(self, value: object) -> bytes:
        if type(value) is str:
            text = cast(str, value)
            for root in self.roots:
                if text.startswith(root) and (
                    len(text) == len(root) or text[len(root)] == "/"
                ):
                    encoded = text[len(root) :].encode("utf-8", "surrogatepass")
                    return hashlib.blake2s(
                        b"C" + len(encoded).to_bytes(8, "little") + encoded,
                        digest_size=16,
                    ).digest()
                if root in text:
                    self.bound_to_checkout = True
            encoded = text.encode("utf-8", "surrogatepass")
            return hashlib.blake2s(
                b"S" + len(encoded).to_bytes(8, "little") + encoded,
                digest_size=16,
            ).digest()
        sub = _StableCacheHasher(None)
        sub.roots = self.roots
        sub.feed(value)
        if sub.bound_to_checkout:
            self.bound_to_checkout = True
        if sub.retains_syntax:
            self.retains_syntax = True
        return sub._hasher.digest()

    def feed(self, value: object) -> None:
        value_type = type(value)
        if value_type is str:
            self._feed_relocated_text(cast(str, value))
            return
        if value is None:
            self._hasher.update(b"N")
            return
        if value_type is bool:
            self._hasher.update(b"B1" if value else b"B0")
            return
        if value_type is int:
            self._hasher.update(b"I")
            self._update_text(str(value))
            return
        if value_type is float:
            self._hasher.update(b"F")
            self._update_text(repr(value))
            return
        if value_type is bytes:
            raw = cast(bytes, value)
            self._hasher.update(b"Y")
            self._hasher.update(len(raw).to_bytes(8, "little"))
            self._hasher.update(raw)
            return
        if value_type is tuple:
            items = cast(tuple[object, ...], value)
            self._hasher.update(b"T")
            self._hasher.update(len(items).to_bytes(8, "little"))
            for item in items:
                self.feed(item)
            return
        if isinstance(value, (ast.AST, ParsedModule)):
            self.retains_syntax = True
            self._hasher.update(b"R")
            self._update_text(value_type.__module__)
            self._update_text(value_type.__qualname__)
            self._update_text(repr(value))
            return
        names = None if isinstance(value, type) else dataclass_field_names(value_type)
        if names is not None:
            self._hasher.update(b"D")
            self._update_text(value_type.__module__)
            self._update_text(value_type.__qualname__)
            self._hasher.update(len(names).to_bytes(8, "little"))
            for name in names:
                self._update_text(name)
                self.feed(getattr(value, name))
            return
        if isinstance(value, dict):
            self._hasher.update(b"M")
            self._hasher.update(len(value).to_bytes(8, "little"))
            pairs = sorted(
                (self._sub_digest(key), self._sub_digest(item))
                for key, item in value.items()
            )
            for key_digest, item_digest in pairs:
                self._hasher.update(key_digest)
                self._hasher.update(item_digest)
            return
        if isinstance(value, (set, frozenset)):
            self._hasher.update(b"U" if value_type is frozenset else b"X")
            self._hasher.update(len(value).to_bytes(8, "little"))
            for item_digest in sorted(self._sub_digest(item) for item in value):
                self._hasher.update(item_digest)
            return
        if isinstance(value, tuple):
            self._hasher.update(b"T")
            self._hasher.update(len(value).to_bytes(8, "little"))
            for item in value:
                self.feed(item)
            return
        if isinstance(value, list):
            self._hasher.update(b"L")
            self._hasher.update(len(value).to_bytes(8, "little"))
            for item in value:
                self.feed(item)
            return
        if isinstance(value, Path):
            self._hasher.update(b"P")
            self._feed_relocated_text(str(value))
            return
        if isinstance(value, Enum):
            self._hasher.update(b"E")
            self._update_text(value_type.__module__)
            self._update_text(value_type.__qualname__)
            self.feed(value.value)
            return
        if isinstance(value, str):
            self._hasher.update(b"s")
            self._update_text(value_type.__module__)
            self._update_text(value_type.__qualname__)
            self._feed_relocated_text(value)
            return
        if isinstance(value, (bytes, int, float, bool)):
            self._hasher.update(b"V")
            self._update_text(repr(value))
            return
        self._hasher.update(b"R")
        self._update_text(value_type.__module__)
        self._update_text(value_type.__qualname__)
        self._update_text(repr(value))


@dataclass(frozen=True)
class StableCacheValue:
    """A value's order-independent normal form, built by one walk.

    Sets and dicts are sorted, so equal content hashes equally in every
    process. Strings and paths under the checkout are made relative as the walk
    meets them, so every checkout of the same content derives the same form;
    a string spelling the root anywhere else binds the form to this checkout.
    The same walk notes parsed syntax, which no cache entry may hold.
    """

    form: object
    retains_syntax: bool
    signature: str

    @classmethod
    def of(
        cls, value: object, relocation: CheckoutRelocation | None = None
    ) -> StableCacheValue:
        walk = _StableCacheWalk(relocation)
        form = walk.normal_form(value)
        if walk.bound_to_checkout:
            form = _StableCacheWalk(None).normal_form(value)
        digest = StableCacheDigest.of(value, relocation)
        return cls(form, walk.retains_syntax, digest.signature)


class _StableCacheWalk:
    def __init__(self, relocation: CheckoutRelocation | None) -> None:
        self.roots = () if relocation is None else relocation.root_texts
        self.bound_to_checkout = False
        self.retains_syntax = False

    def text(self, value: str) -> object:
        for root in self.roots:
            if value.startswith(root) and (
                len(value) == len(root) or value[len(root)] == "/"
            ):
                return ("checkout", value[len(root) :])
            if root in value:
                self.bound_to_checkout = True
        return value

    def normal_form(self, value: object) -> object:
        value_type = type(value)
        if value_type is str:
            return self.text(value)
        if value is None or value_type in (int, bool, float, bytes):
            return value
        if value_type is tuple:
            return "tuple", tuple(self.normal_form(item) for item in value)
        if isinstance(value, (ast.AST, ParsedModule)):
            self.retains_syntax = True
            return "repr", value_type.__module__, value_type.__qualname__, repr(value)
        names = None if isinstance(value, type) else dataclass_field_names(value_type)
        if names is not None:
            return (
                "dataclass",
                value_type.__module__,
                value_type.__qualname__,
                tuple((name, self.normal_form(getattr(value, name))) for name in names),
            )
        if isinstance(value, dict):
            pairs = tuple(
                (self.normal_form(key), self.normal_form(item))
                for key, item in value.items()
            )
            return "dict", tuple(sorted(pairs, key=repr))
        if isinstance(value, (set, frozenset)):
            items = tuple(self.normal_form(item) for item in value)
            return value_type.__name__, tuple(sorted(items, key=repr))
        if isinstance(value, tuple):
            return "tuple", tuple(self.normal_form(item) for item in value)
        if isinstance(value, list):
            return "list", tuple(self.normal_form(item) for item in value)
        if isinstance(value, Path):
            return "path", self.text(str(value))
        if isinstance(value, Enum):
            return "enum", value_type.__module__, value_type.__qualname__, value.value
        if isinstance(value, str):
            # A str subclass is relocated like a str and keeps its type, so the
            # fast path and this one agree on everything but the type tag.
            return "str", value_type.__module__, value_type.__qualname__, self.text(value)
        if isinstance(value, (bytes, int, float, bool)):
            return value
        return "repr", value_type.__module__, value_type.__qualname__, repr(value)


def _replace_atomically(path: Path, data: bytes) -> None:
    """Write to a private temporary file, then rename: a concurrent reader sees
    the old entry or the new one, never a partial write."""

    temp_path = path.with_name(f".{path.name}.{os.getpid()}.{id(data):x}.tmp")
    try:
        with temp_path.open("wb") as handle:
            handle.write(data)
        os.replace(temp_path, path)
    except BaseException:
        temp_path.unlink(missing_ok=True)
        raise


def collected_family_demand_cache_signature(demand: object) -> str:
    """Hash one immutable demand once for reuse across every source shard."""

    return hashlib.blake2s(
        repr(
            (
                "demand-projection-v2",
                type(demand).__module__,
                type(demand).__qualname__,
                StableCacheValue.of(demand).form,
            )
        ).encode("utf-8"),
        digest_size=16,
    ).hexdigest()


@dataclass(frozen=True)
class CollectedFamilyCacheContext(ModulePathRecord):
    """One source-owned authority for collected-family cache operations."""

    source_signature: str
    family_cache_dir: Path | None
    _identity_cache: dict[
        tuple[type[CollectedFamily[object]], str], CollectedFamilyCacheIdentity
    ] = field(default_factory=dict, init=False, repr=False, compare=False)

    @property
    def persistence_enabled(self) -> bool:
        """Whether collected facts have a configured persistent storage destination."""
        return self.family_cache_dir is not None

    @classmethod
    def from_source(
        cls,
        *,
        path: Path,
        module_name: str,
        source: str,
        family_cache_dir: Path | None,
    ) -> CollectedFamilyCacheContext:
        return cls(
            path=path,
            module_name=module_name,
            source_signature=python_source_cache_signature(source),
            family_cache_dir=family_cache_dir,
        )

    @cached_property
    def resolved_path_text(self) -> str:
        return str(self.path.resolve())

    @cached_property
    def relocation(self) -> CheckoutRelocation | None:
        """The checkout this module's derived state is relative to, if any.

        Relative module paths keep their relative `file_path` spellings inside
        collected items, so they cannot share a checkout-relocated cache slot
        whose loader rebases absolute checkout-root prefixes.
        """

        if not self.path.is_absolute():
            return None
        return CheckoutRelocation.containing(self.path)

    @cached_property
    def identity_path_text(self) -> str:
        """Where the module sits in its checkout: entries are shared by every
        checkout of the same content, never keyed by where it is checked out."""

        if not self.path.is_absolute():
            return f"relative:{self.path.as_posix()}"
        if self.relocation is None:
            return self.resolved_path_text
        return self.relocation.relative_text(self.path)

    @cached_property
    def resident_checkout_key(self) -> str:
        """Checkout root discriminator for in-RAM resident decoded family batches."""
        if self.relocation is not None:
            return self.relocation.root_texts[0]
        return self.resolved_path_text

    def items_content_signature(self, items: tuple[object, ...]) -> str:
        return collected_family_items_content_signature(items, self.relocation)

    SIGNATURE_BYTES: ClassVar[int] = 32
    """An entry opens with its items' content signature, so the signature is
    read without unpickling the items and needs no file of its own."""

    def payload_bytes(
        self, payload: CollectedFamilyCachePayload[ShapeItemT], signature: str
    ) -> bytes:
        """The one encoding of a family entry: its content signature, then the
        payload, relocated when portable, else bound to this checkout.
        `read_signature` and `read_payload` are its only readers."""

        prefix = signature.encode("ascii")
        if len(prefix) != self.SIGNATURE_BYTES:
            raise ValueError(f"content signature {signature!r} is not 32 characters")
        return payload.serialized_payload_bytes(self, prefix)

    def serialize_payload(
        self,
        payload: CollectedFamilyCachePayload[ShapeItemT],
        prefix: bytes,
    ) -> bytes:
        if self.relocation is None:
            return prefix + pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)
        data, portable = self.relocation.portable_dumps(payload)
        if portable:
            return prefix + data
        return prefix + pickle.dumps(
            replace(payload, checkout_root=self.relocation.root_texts[0]),
            protocol=pickle.HIGHEST_PROTOCOL,
        )

    def serialize_preserialized_payload(
        self,
        payload: _PreSerializedFamilyCachePayload[ShapeItemT],
        prefix: bytes,
    ) -> bytes:
        checkout_root = (
            None
            if payload.portable or self.relocation is None
            else self.relocation.root_texts[0]
        )
        header = _SplitCollectedFamilyCacheHeader(
            identity=payload.identity,
            ast_free=payload.ast_free,
            checkout_root=checkout_root,
        )
        if self.relocation is not None and payload.portable:
            header_bytes, header_portable = self.relocation.portable_dumps(header)
            if header_portable:
                return prefix + header_bytes + payload.pickled_items
            header = _SplitCollectedFamilyCacheHeader(
                identity=payload.identity,
                ast_free=payload.ast_free,
                checkout_root=self.relocation.root_texts[0],
            )
            return (
                prefix
                + pickle.dumps(header, protocol=pickle.HIGHEST_PROTOCOL)
                + pickle.dumps(payload.items, protocol=pickle.HIGHEST_PROTOCOL)
            )
        return (
            prefix
            + pickle.dumps(header, protocol=pickle.HIGHEST_PROTOCOL)
            + payload.pickled_items
        )

    def accepts_metadata(self, metadata: _CollectedFamilyCacheMetadata) -> bool:
        if self.relocation is None:
            return metadata.is_portable
        return metadata.accepts_relocation(self.relocation)

    def decode_portable_stream(
        self, raw_bytes: bytes, stream: io.BytesIO
    ) -> object:
        if self.relocation is None:
            return pickle.load(stream)
        if not self.relocation.stream_needs_relocation(raw_bytes, stream.tell()):
            return self.relocation.load_with_relocation_context(stream)
        return self.relocation.load(stream)

    def read_signature(self, path: Path) -> str | None:
        with path.open("rb") as handle:
            prefix = handle.read(self.SIGNATURE_BYTES)
        if len(prefix) != self.SIGNATURE_BYTES:
            return None
        try:
            return prefix.decode("ascii")
        except UnicodeDecodeError:
            return None

    def identity(
        self,
        family: type[CollectedFamily[ShapeItemT]],
        demand_signature: str = "",
        *,
        family_schema: CollectedFamilySchemaIdentity | None = None,
        python_version: PythonVersion | None = None,
    ) -> CollectedFamilyCacheIdentity:
        fam_key = cast(type[CollectedFamily[object]], family)
        key = (fam_key, demand_signature)
        cached = self._identity_cache.get(key)
        if cached is not None:
            return cached
        resolved_schema = (
            family_schema
            if family_schema is not None
            else CollectedFamilySchemaIdentity.from_family(fam_key)
        )
        resolved_python = (
            python_version if python_version is not None else PythonVersion.running()
        )
        resolved: CollectedFamilyCacheIdentity = (
            CollectedFamilyCacheIdentity(
                path=self.identity_path_text,
                module_name=self.module_name,
                source_signature=self.source_signature,
                family_schema=resolved_schema,
                python_version=resolved_python,
                schema=collected_family_cache_schema,
            )
            if not demand_signature
            else CollectedFamilyDemandCacheIdentity(
                path=self.identity_path_text,
                module_name=self.module_name,
                source_signature=self.source_signature,
                family_schema=resolved_schema,
                python_version=resolved_python,
                schema=collected_family_cache_schema,
                demand_signature=demand_signature,
            )
        )
        self._identity_cache[key] = resolved
        return resolved

    def entry_exists(
        self,
        family: type[CollectedFamily[ShapeItemT]],
        demand_signature: str = "",
    ) -> bool:
        """Check one cache path without materializing its payload."""

        return self._entry_exists_for_identity(self.identity(family, demand_signature))

    def _entry_exists_for_identity(
        self,
        identity: CollectedFamilyCacheIdentity,
    ) -> bool:
        if self.family_cache_dir is None:
            return False
        if _FamilyEntryStore.exists(self.family_cache_dir, identity.cache_token):
            return True
        cache_path = _collected_family_cache_path(
            self.family_cache_dir,
            identity,
        )
        try:
            # Opening a cache path for ``wb`` creates it before serialization or
            # storage can fail. A remnant no longer than its signature is a
            # failed write.
            return (
                cache_path.is_file()
                and cache_path.stat().st_size > self.SIGNATURE_BYTES
            )
        except OSError:
            return False

    def _decode_raw_batch(
        self,
        raw_bytes: bytes,
        family: type[CollectedFamily[ShapeItemT]],
        identity: CollectedFamilyCacheIdentity,
        *,
        suspend_gc: bool = True,
    ) -> CollectedFamilyBatch[ShapeItemT] | None:
        if suspend_gc:
            with suspend_cyclic_gc():
                return self._decode_raw_batch(
                    raw_bytes, family, identity, suspend_gc=False
                )
        try:
            if len(raw_bytes) <= self.SIGNATURE_BYTES:
                return None
            content_signature = raw_bytes[: self.SIGNATURE_BYTES].decode("ascii")
            buf = io.BytesIO(raw_bytes)
            buf.seek(self.SIGNATURE_BYTES)
            split_header = (
                raw_bytes.find(
                    b"_SplitCollectedFamilyCacheHeader",
                    self.SIGNATURE_BYTES,
                    self.SIGNATURE_BYTES + 128,
                )
                != -1
            )
            needs_header_relocation = (
                self.relocation is not None
                and not split_header
                and self.relocation.stream_needs_relocation(
                    raw_bytes, self.SIGNATURE_BYTES
                )
            )
            loaded: object = (
                self.relocation.load(buf)
                if needs_header_relocation and self.relocation is not None
                else pickle.load(buf)
            )
            if not isinstance(loaded, _CollectedFamilyCacheMetadata):
                return None
            if not loaded.matches_cache_entry(identity, self):
                return None
            items = loaded.decode_cached_items(
                content_signature=content_signature,
                raw_bytes=raw_bytes,
                stream=buf,
                context=self,
            )
        except (
            OSError,
            pickle.PickleError,
            EOFError,
            TypeError,
            ValueError,
            AttributeError,
            ImportError,
            UnicodeDecodeError,
        ):
            return None
        if not all(isinstance(item, family.item_type) for item in items):
            return None
        return CollectedFamilyBatch(
            cast(tuple[ShapeItemT, ...], items),
            content_signature,
            payload_bytes=len(raw_bytes),
        )

    def load_batch(
        self,
        family: type[CollectedFamily[ShapeItemT]],
        demand_signature: str = "",
    ) -> CollectedFamilyBatch[ShapeItemT] | None:
        if self.family_cache_dir is None:
            return None
        resident_enabled = ResidentRepoStore.is_enabled()
        token: str | None = None
        identity: CollectedFamilyCacheIdentity | None = None
        if resident_enabled:
            token = ResidentRepoStore.get_family_token(
                self.identity_path_text,
                self.module_name,
                self.source_signature,
                family,
                demand_signature,
            )
            if token is not None:
                ram_hit = ResidentRepoStore.get_family_batch(
                    token, self.resident_checkout_key
                )
                if ram_hit is not None:
                    return cast(CollectedFamilyBatch[ShapeItemT], ram_hit)
        if identity is None:
            identity = self.identity(family, demand_signature)
            token = identity.cache_token
            if resident_enabled:
                ResidentRepoStore.put_family_tokens(
                    (
                        (
                            (
                                self.identity_path_text,
                                self.module_name,
                                self.source_signature,
                                family,
                                demand_signature,
                            ),
                            token,
                        ),
                    )
                )
                ram_hit = ResidentRepoStore.get_family_batch(
                    token, self.resident_checkout_key
                )
                if ram_hit is not None:
                    return cast(CollectedFamilyBatch[ShapeItemT], ram_hit)
        assert token is not None
        indexed = _FamilyEntryStore.lookup_many(self.family_cache_dir, (token,))
        raw_bytes = indexed.get(token)
        from_legacy = False
        if raw_bytes is None:
            if token[:2] not in self._legacy_shard_dirs(self.family_cache_dir):
                return None
            cache_path = _collected_family_cache_path(self.family_cache_dir, identity)
            try:
                raw_bytes = cache_path.read_bytes()
            except OSError:
                return None
            from_legacy = True
        batch = self._decode_raw_batch(raw_bytes, family, identity)
        if batch is not None:
            if from_legacy:
                _FamilyEntryStore.record_one(self.family_cache_dir, token, raw_bytes)
            if resident_enabled:
                batch.record_in_resident_store(token, self.resident_checkout_key)
        return batch

    _legacy_shard_dirs_cache: ClassVar[dict[Path, tuple[int, frozenset[str]]]] = {}

    @classmethod
    def preload_family_batches(
        cls,
        modules: Sequence[ParsedModule],
        family: type[CollectedFamily[ShapeItemT]],
    ) -> None:
        """Batch-load cached batches for `family` across `modules` in one chunked SQLite
        query per cache dir, installing hits directly onto each `ParsedModule` and
        backfilling any legacy `.pickle` hits into SQLite in one transaction."""

        cls.preload_families_batches(modules, (family,))

    @classmethod
    def preload_families_batches(
        cls,
        modules: Sequence[ParsedModule],
        families: Sequence[type[CollectedFamily]],
    ) -> None:
        """Batch-load cached batches for all `families` across `modules` in one
        chunked SQLite query per cache dir, installing hits directly onto each
        `ParsedModule` and backfilling any legacy `.pickle` hits in one transaction."""

        if not modules or not families:
            return
        resident_enabled = ResidentRepoStore.is_enabled()
        by_dir: dict[
            Path,
            list[
                tuple[
                    ParsedModule,
                    CollectedFamilyCacheContext,
                    type[CollectedFamily],
                    CollectedFamilyCacheIdentity,
                    str,
                ]
            ],
        ] = {}
        schema_by_family: dict[type[CollectedFamily], CollectedFamilySchemaIdentity] | None = (
            None
        )
        python_version: PythonVersion | None = None

        if resident_enabled:
            lookup_specs: list[
                tuple[
                    ParsedModule,
                    CollectedFamilyCacheContext,
                    type[CollectedFamily],
                    str,
                    tuple[str, str, str, object, str],
                ]
            ] = []
            for module in modules:
                cache = module.collected_family_cache
                if cache.family_cache_dir is None:
                    continue
                id_path = cache.identity_path_text
                mod_name = cache.module_name
                src_sig = cache.source_signature
                checkout_key = cache.resident_checkout_key
                for family in families:
                    if module.has_family_batch(family):
                        continue
                    lookup_specs.append(
                        (
                            module,
                            cache,
                            family,
                            checkout_key,
                            (id_path, mod_name, src_sig, family, ""),
                        )
                    )
            if not lookup_specs:
                return
            cached_tokens = ResidentRepoStore.get_family_tokens_many(
                [token_key for _m, _c, _f, _ck, token_key in lookup_specs]
            )
            pending_ram: list[
                tuple[
                    ParsedModule,
                    CollectedFamilyCacheContext,
                    type[CollectedFamily],
                    str,
                    str,
                    CollectedFamilyCacheIdentity | None,
                ]
            ] = []
            new_tokens: list[tuple[tuple[str, str, str, object, str], str]] = []
            for module, cache, family, checkout_key, token_key in lookup_specs:
                token = cached_tokens.get(token_key)
                identity: CollectedFamilyCacheIdentity | None = None
                if token is None:
                    if schema_by_family is None:
                        schema_by_family = {
                            fam: CollectedFamilySchemaIdentity.from_family(
                                cast(type[CollectedFamily[object]], fam)
                            )
                            for fam in families
                        }
                        python_version = PythonVersion.running()
                    identity = cache.identity(
                        family,
                        family_schema=schema_by_family[family],
                        python_version=python_version,
                    )
                    token = identity.cache_token
                    new_tokens.append((token_key, token))
                pending_ram.append(
                    (module, cache, family, token, checkout_key, identity)
                )
            if new_tokens:
                ResidentRepoStore.put_family_tokens(new_tokens)
            if not pending_ram:
                return
            ram_hits = ResidentRepoStore.get_family_batches_many(
                [(token, checkout_key) for _m, _c, _f, token, checkout_key, _id in pending_ram]
            )
            mod_sigs_to_put: list[tuple[tuple[str, str, str], object, str]] = []
            for module, cache, family, token, checkout_key, identity in pending_ram:
                ram_batch = ram_hits.get((token, checkout_key))
                if ram_batch is not None:
                    typed_batch = cast(CollectedFamilyBatch[object], ram_batch)
                    module.install_family_batch(
                        family,
                        typed_batch.items,
                        content_signature=typed_batch.content_signature,
                        payload_bytes=typed_batch.payload_bytes,
                    )
                    typed_batch.append_module_sig(
                        (
                            cache.identity_path_text,
                            cache.module_name,
                            cache.source_signature,
                        ),
                        family,
                        mod_sigs_to_put,
                    )
                    continue
                if identity is None:
                    if schema_by_family is None:
                        schema_by_family = {
                            fam: CollectedFamilySchemaIdentity.from_family(
                                cast(type[CollectedFamily[object]], fam)
                            )
                            for fam in families
                        }
                        python_version = PythonVersion.running()
                    identity = cache.identity(
                        family,
                        family_schema=schema_by_family[family],
                        python_version=python_version,
                    )
                cache_dir = cache.family_cache_dir
                assert cache_dir is not None
                by_dir.setdefault(cache_dir, []).append(
                    (module, cache, family, identity, token)
                )
        else:
            schema_by_family = {
                family: CollectedFamilySchemaIdentity.from_family(
                    cast(type[CollectedFamily[object]], family)
                )
                for family in families
            }
            python_version = PythonVersion.running()
            for module in modules:
                cache = module.collected_family_cache
                cache_dir = cache.family_cache_dir
                if cache_dir is None:
                    continue
                bucket = by_dir.setdefault(cache_dir, [])
                for family in families:
                    if module.has_family_batch(family):
                        continue
                    identity = cache.identity(
                        family,
                        family_schema=schema_by_family[family],
                        python_version=python_version,
                    )
                    bucket.append((module, cache, family, identity, identity.cache_token))
        if resident_enabled and mod_sigs_to_put:
            ResidentRepoStore.put_module_family_sigs_many(mod_sigs_to_put)
        if not by_dir:
            return
        with suspend_cyclic_gc():
            for cache_dir, entries in by_dir.items():
                if not entries:
                    continue
                ExecutionCancelToken.check("preload_family_batches")
                hits = _FamilyEntryStore.lookup_many(
                    cache_dir, [token for _m, _c, _f, _id, token in entries]
                )
                legacy_shards = cls._legacy_shard_dirs(cache_dir)
                backfill: list[tuple[str, bytes]] = []
                ram_batches_to_put: list[tuple[tuple[str, str], ResidentWeightedValue]] = []
                ram_sigs_to_put: list[tuple[str, str]] = []
                disk_mod_sigs_to_put: list[tuple[tuple[str, str, str], object, str]] = []
                for entry_idx, (module, cache, family, identity, token) in enumerate(
                    entries
                ):
                    if (entry_idx & 31) == 0:
                        ExecutionCancelToken.check("preload_family_batches")
                    raw_bytes = hits.get(token)
                    from_legacy = False
                    if raw_bytes is None:
                        if token[:2] not in legacy_shards:
                            continue
                        try:
                            raw_bytes = _collected_family_cache_path(
                                cache_dir, identity
                            ).read_bytes()
                        except OSError:
                            continue
                        from_legacy = True
                    batch = cache._decode_raw_batch(
                        raw_bytes, family, identity, suspend_gc=False
                    )
                    if batch is None:
                        continue
                    module.install_family_batch(
                        family,
                        batch.items,
                        content_signature=batch.content_signature,
                        payload_bytes=batch.payload_bytes,
                    )
                    if resident_enabled:
                        batch.append_resident_entries(
                            token,
                            cache.resident_checkout_key,
                            ram_batches_to_put,
                            ram_sigs_to_put,
                        )
                        batch.append_module_sig(
                            (
                                cache.identity_path_text,
                                cache.module_name,
                                cache.source_signature,
                            ),
                            family,
                            disk_mod_sigs_to_put,
                        )
                    if from_legacy:
                        backfill.append((token, raw_bytes))
                del hits
                if backfill:
                    _FamilyEntryStore.record_many(cache_dir, backfill)
                if ram_batches_to_put:
                    ResidentRepoStore.put_family_batches_many(ram_batches_to_put)
                if ram_sigs_to_put:
                    ResidentRepoStore.put_family_signatures_many(ram_sigs_to_put)
                if disk_mod_sigs_to_put:
                    ResidentRepoStore.put_module_family_sigs_many(disk_mod_sigs_to_put)

    def collect_resident_batch_entry(
        self,
        family: type[CollectedFamily[object]],
        items: tuple[object, ...],
        content_signature: str,
        batches_out: list[tuple[tuple[str, str], ResidentWeightedValue]],
        sigs_out: list[tuple[str, str]],
        *,
        payload_bytes: int = 0,
    ) -> None:
        """Append an AST-free prewarmed family batch for bulk resident store insertion."""

        if self.family_cache_dir is None:
            return
        token = self.identity(family).cache_token
        batches_out.append(
            (
                (token, self.resident_checkout_key),
                CollectedFamilyBatch(
                    items,
                    content_signature,
                    payload_bytes=payload_bytes,
                ),
            )
        )
        sigs_out.append((token, content_signature))

    @classmethod
    def _legacy_shard_dirs(cls, cache_dir: Path) -> frozenset[str]:
        try:
            mtime_ns = cache_dir.stat().st_mtime_ns
        except OSError:
            cls._legacy_shard_dirs_cache.pop(cache_dir, None)
            return frozenset()
        cached = cls._legacy_shard_dirs_cache.get(cache_dir)
        if cached is not None and cached[0] == mtime_ns:
            return cached[1]
        try:
            shards = frozenset(
                entry.name
                for entry in os.scandir(cache_dir)
                if len(entry.name) == 2 and entry.is_dir()
            )
        except OSError:
            return frozenset()
        cls._legacy_shard_dirs_cache[cache_dir] = (mtime_ns, shards)
        return shards

    @staticmethod
    def _group_entries_by_cache_dir(
        entries: Sequence[
            tuple[CollectedFamilyCacheContext, type[CollectedFamily[object]], str]
        ],
    ) -> dict[
        Path,
        list[
            tuple[
                int,
                CollectedFamilyCacheContext,
                type[CollectedFamily[object]],
                CollectedFamilyCacheIdentity,
                str,
            ]
        ],
    ]:
        by_dir: dict[
            Path,
            list[
                tuple[
                    int,
                    CollectedFamilyCacheContext,
                    type[CollectedFamily[object]],
                    CollectedFamilyCacheIdentity,
                    str,
                ]
            ],
        ] = {}
        for idx, (cache, family, demand_signature) in enumerate(entries):
            cache_dir = cache.family_cache_dir
            if cache_dir is None:
                continue
            identity = cache.identity(family, demand_signature)
            by_dir.setdefault(cache_dir, []).append(
                (idx, cache, family, identity, identity.cache_token)
            )
        return by_dir

    @classmethod
    def existing_entries_for_contexts(
        cls,
        entries: Sequence[
            tuple[CollectedFamilyCacheContext, type[CollectedFamily[object]], str]
        ],
    ) -> set[int]:
        """Batch-check cache existence for `(context, family, demand_signature)` entries."""

        existing: set[int] = set()
        for cache_dir, dir_entries in cls._group_entries_by_cache_dir(entries).items():
            sqlite_hits = _FamilyEntryStore.existing_tokens(
                cache_dir, [token for _idx, _c, _f, _id, token in dir_entries]
            )
            shard_dirs: frozenset[str] | None = None
            for idx, _cache, _family, identity, token in dir_entries:
                if token in sqlite_hits:
                    existing.add(idx)
                    continue
                if shard_dirs is None:
                    shard_dirs = cls._legacy_shard_dirs(cache_dir)
                if not shard_dirs or token[:2] not in shard_dirs:
                    continue
                cache_path = _collected_family_cache_path(cache_dir, identity)
                try:
                    if (
                        cache_path.is_file()
                        and cache_path.stat().st_size > cls.SIGNATURE_BYTES
                    ):
                        existing.add(idx)
                except OSError:
                    continue
        return existing

    @classmethod
    def load_batches_for_contexts(
        cls,
        entries: Sequence[
            tuple[CollectedFamilyCacheContext, type[CollectedFamily[object]], str]
        ],
    ) -> dict[int, CollectedFamilyBatch[object]]:
        """Batch-load cached family batches for `(context, family, demand_signature)` entries."""

        loaded: dict[int, CollectedFamilyBatch[object]] = {}
        by_dir = cls._group_entries_by_cache_dir(entries)
        if not by_dir:
            return loaded
        with suspend_cyclic_gc():
            for cache_dir, dir_entries in by_dir.items():
                hits = _FamilyEntryStore.lookup_many(
                    cache_dir, [token for _idx, _c, _f, _id, token in dir_entries]
                )
                shard_dirs: frozenset[str] | None = None
                backfill: list[tuple[str, bytes]] = []
                for idx, cache, family, identity, token in dir_entries:
                    raw_bytes = hits.get(token)
                    from_legacy = False
                    if raw_bytes is None:
                        if shard_dirs is None:
                            shard_dirs = cls._legacy_shard_dirs(cache_dir)
                        if not shard_dirs or token[:2] not in shard_dirs:
                            continue
                        try:
                            raw_bytes = _collected_family_cache_path(
                                cache_dir, identity
                            ).read_bytes()
                        except OSError:
                            continue
                        from_legacy = True
                    batch = cache._decode_raw_batch(raw_bytes, family, identity)
                    if batch is None:
                        continue
                    loaded[idx] = batch
                    if from_legacy:
                        backfill.append((token, raw_bytes))
                del hits
                if backfill:
                    _FamilyEntryStore.record_many(cache_dir, backfill)
        return loaded

    @classmethod
    def load_encoded_batches_for_contexts(
        cls,
        entries: Sequence[
            tuple[CollectedFamilyCacheContext, type[CollectedFamily[object]], str]
        ],
    ) -> dict[int, EncodedFamilyBatchEntry]:
        """Batch-fetch raw encoded cache payloads without decompressing or unpickling."""

        loaded: dict[int, EncodedFamilyBatchEntry] = {}
        by_dir = cls._group_entries_by_cache_dir(entries)
        if not by_dir:
            return loaded
        for cache_dir, dir_entries in by_dir.items():
            hits = _FamilyEntryStore.lookup_many_encoded(
                cache_dir, [token for _idx, _c, _f, _id, token in dir_entries]
            )
            shard_dirs: frozenset[str] | None = None
            for idx, cache, family, identity, token in dir_entries:
                encoded = hits.get(token)
                if encoded is not None:
                    loaded[idx] = EncodedFamilyBatchEntry(
                        cache, family, identity, encoded, from_legacy=False
                    )
                    continue
                if shard_dirs is None:
                    shard_dirs = cls._legacy_shard_dirs(cache_dir)
                if not shard_dirs or token[:2] not in shard_dirs:
                    continue
                try:
                    raw_bytes = _collected_family_cache_path(
                        cache_dir, identity
                    ).read_bytes()
                except OSError:
                    continue
                loaded[idx] = EncodedFamilyBatchEntry(
                    cache, family, identity, raw_bytes, from_legacy=True
                )
        return loaded

    @classmethod
    def load_signatures_for_contexts(
        cls,
        entries: Sequence[
            tuple[CollectedFamilyCacheContext, type[CollectedFamily[object]], str]
        ],
    ) -> dict[int, str]:
        """Batch-load cached content signatures for `(context, family, demand_signature)` entries."""

        loaded: dict[int, str] = {}
        for cache_dir, dir_entries in cls._group_entries_by_cache_dir(entries).items():
            hits = _FamilySignatureIndex.lookup_many(
                cache_dir, [token for _idx, _c, _f, _id, token in dir_entries]
            )
            shard_dirs: frozenset[str] | None = None
            backfill: list[tuple[str, str]] = []
            for idx, cache, _family, identity, token in dir_entries:
                sig = hits.get(token)
                if sig is not None:
                    loaded[idx] = sig
                    continue
                if shard_dirs is None:
                    shard_dirs = cls._legacy_shard_dirs(cache_dir)
                if not shard_dirs or token[:2] not in shard_dirs:
                    continue
                try:
                    sig = cache.read_signature(
                        _collected_family_cache_path(cache_dir, identity)
                    )
                except OSError:
                    sig = None
                if sig is not None:
                    loaded[idx] = sig
                    backfill.append((token, sig))
            if backfill:
                _FamilySignatureIndex.record_many(cache_dir, backfill)
        return loaded

    def load_items(
        self,
        family: type[CollectedFamily[ShapeItemT]],
        demand_signature: str = "",
    ) -> tuple[ShapeItemT, ...] | None:
        batch = self.load_batch(family, demand_signature)
        return None if batch is None else batch.items

    def load_content_signature(
        self,
        family: type[CollectedFamily[ShapeItemT]],
        demand_signature: str = "",
    ) -> str | None:
        if self.family_cache_dir is None:
            return None
        identity = self.identity(family, demand_signature)
        token = identity.cache_token
        indexed = _FamilySignatureIndex.lookup_many(self.family_cache_dir, (token,))
        if token in indexed:
            return indexed[token]
        try:
            sig = self.read_signature(
                _collected_family_cache_path(self.family_cache_dir, identity)
            )
        except OSError:
            return None
        if sig is not None:
            _FamilySignatureIndex.record_one(self.family_cache_dir, token, sig)
        return sig

    def record_content_signature(
        self,
        family: type[CollectedFamily[object]],
        content_signature: str,
        demand_signature: str = "",
    ) -> None:
        if self.family_cache_dir is None:
            return
        identity = self.identity(family, demand_signature)
        _FamilySignatureIndex.record_one(
            self.family_cache_dir,
            identity.cache_token,
            content_signature,
        )

    @classmethod
    def load_content_signatures_batch(
        cls,
        modules: Sequence[ParsedModule],
        family: type[CollectedFamily[object]],
        *,
        compute_missing_max: int = 32,
    ) -> tuple[list[str | None], list[tuple[int, ParsedModule]]] | None:
        """Load cached content signatures for one family via the multi-family batch loader."""
        return cls.load_content_signatures_multi_family(
            modules,
            (family,),
            compute_missing_max=compute_missing_max,
        ).get(family)

    @classmethod
    def load_content_signatures_multi_family(
        cls,
        modules: Sequence[ParsedModule],
        families: Sequence[type[CollectedFamily[object]]],
        *,
        compute_missing_max: int = 32,
    ) -> dict[
        type[CollectedFamily[object]],
        tuple[list[str | None], list[tuple[int, ParsedModule]]] | None,
    ]:
        """Load cached content signatures for multiple families in one batched SQLite lookup per cache dir."""
        if not families:
            return {}
        results: dict[
            type[CollectedFamily[object]],
            tuple[list[str | None], list[tuple[int, ParsedModule]]] | None,
        ] = {}
        sigs_by_family: dict[type[CollectedFamily[object]], list[str | None]] = {}
        missing_by_family: dict[type[CollectedFamily[object]], list[tuple[int, ParsedModule]]] = {}
        exceeded_families: set[type[CollectedFamily[object]]] = set()
        resident_enabled = ResidentRepoStore.is_enabled()
        unique_families = tuple(dict.fromkeys(families))
        schema_by_family: dict[
            type[CollectedFamily[object]], CollectedFamilySchemaIdentity
        ] | None = None
        python_version: PythonVersion | None = None
        module_caches = [module.collected_family_cache for module in modules]
        module_cache_dirs = [cache.family_cache_dir for cache in module_caches]
        mod_keys: list[tuple[str, str, str] | None] = []
        mod_sig_buckets: list[dict[object, str] | None] = []
        if resident_enabled:
            lookup_mod_keys: list[tuple[str, str, str]] = []
            lookup_indices: list[int] = []
            for idx, cache in enumerate(module_caches):
                if module_cache_dirs[idx] is None:
                    mod_keys.append(None)
                    continue
                mkey = (cache.identity_path_text, cache.module_name, cache.source_signature)
                mod_keys.append(mkey)
                lookup_mod_keys.append(mkey)
                lookup_indices.append(idx)
            mod_sig_buckets = [None] * len(module_caches)
            if lookup_mod_keys:
                fetched_buckets = ResidentRepoStore.get_module_family_sigs_many(lookup_mod_keys)
                for idx, bucket in zip(lookup_indices, fetched_buckets, strict=True):
                    mod_sig_buckets[idx] = bucket

        new_tokens: list[tuple[tuple[str, str, str, object, str], str]] = []
        mod_sigs_to_put: list[tuple[tuple[str, str, str], object, str]] = []
        probe_items: list[
            tuple[
                type[CollectedFamily[object]],
                int,
                ParsedModule,
                CollectedFamilyCacheContext,
                Path,
            ]
        ] = []
        tail_by_family: dict[
            type[CollectedFamily[object]],
            list[
                tuple[
                    int,
                    ParsedModule,
                    CollectedFamilyCacheContext,
                    Path,
                ]
            ],
        ] = {}

        for family in unique_families:
            if family in sigs_by_family or family in exceeded_families:
                continue
            signatures: list[str | None] = [None] * len(modules)
            missing: list[tuple[int, ParsedModule]] = []
            uncached: list[
                tuple[int, ParsedModule, CollectedFamilyCacheContext, Path]
            ] = []
            exceeded = False
            for idx, module in enumerate(modules):
                if resident_enabled:
                    bucket = mod_sig_buckets[idx]
                    if bucket is not None:
                        direct_sig = bucket.get(family)
                        if direct_sig is not None:
                            signatures[idx] = direct_sig
                            continue
                if module.has_family_batch(family):
                    sig = module.family_batch(family).content_signature
                    signatures[idx] = sig
                    if sig is None:
                        missing.append((idx, module))
                        if len(missing) > compute_missing_max:
                            exceeded = True
                            break
                    elif resident_enabled:
                        mod_key = mod_keys[idx]
                        if mod_key is not None:
                            mod_sigs_to_put.append((mod_key, family, sig))
                    continue
                cache_dir = module_cache_dirs[idx]
                if cache_dir is None:
                    missing.append((idx, module))
                    if len(missing) > compute_missing_max:
                        exceeded = True
                        break
                    continue
                uncached.append((idx, module, module_caches[idx], cache_dir))
            if exceeded:
                exceeded_families.add(family)
                results[family] = None
                continue
            sigs_by_family[family] = signatures
            missing_by_family[family] = missing
            if not uncached:
                continue
            probe_limit = compute_missing_max + 1 - len(missing)
            if len(uncached) > probe_limit:
                for idx, module, cache, cache_dir in uncached[:probe_limit]:
                    probe_items.append((family, idx, module, cache, cache_dir))
                tail_by_family[family] = uncached[probe_limit:]
            else:
                for idx, module, cache, cache_dir in uncached:
                    probe_items.append((family, idx, module, cache, cache_dir))

        def _resolve_batch(
            raw_items: Sequence[
                tuple[
                    type[CollectedFamily[object]],
                    int,
                    ParsedModule,
                    CollectedFamilyCacheContext,
                    Path,
                ]
            ],
        ) -> None:
            nonlocal schema_by_family, python_version
            if not raw_items:
                return
            tokenized: list[
                tuple[
                    type[CollectedFamily[object]],
                    int,
                    ParsedModule,
                    CollectedFamilyCacheContext,
                    Path,
                    CollectedFamilyCacheIdentity | None,
                    str,
                ]
            ] = []
            for family, idx, module, cache, cache_dir in raw_items:
                if family in exceeded_families:
                    continue
                identity: CollectedFamilyCacheIdentity | None = None
                token_key = (
                    cache.identity_path_text,
                    cache.module_name,
                    cache.source_signature,
                    family,
                    "",
                )
                token: str | None = (
                    ResidentRepoStore.get_family_token(*token_key)
                    if resident_enabled
                    else None
                )
                if token is None:
                    if schema_by_family is None:
                        schema_by_family = {
                            fam: CollectedFamilySchemaIdentity.from_family(fam)
                            for fam in unique_families
                        }
                        python_version = PythonVersion.running()
                    identity = cache.identity(
                        family,
                        family_schema=schema_by_family[family],
                        python_version=python_version,
                    )
                    token = identity.cache_token
                    if resident_enabled:
                        new_tokens.append((token_key, token))
                tokenized.append((family, idx, module, cache, cache_dir, identity, token))

            by_dir: dict[
                Path,
                list[
                    tuple[
                        type[CollectedFamily[object]],
                        int,
                        ParsedModule,
                        CollectedFamilyCacheContext,
                        CollectedFamilyCacheIdentity | None,
                        str,
                    ]
                ],
            ] = {}
            if resident_enabled:
                ram_sigs = ResidentRepoStore.get_family_signatures_many(
                    [token for _f, _idx, _m, _c, _dir, _id, token in tokenized]
                )
                for family, idx, module, cache, cache_dir, identity, token in tokenized:
                    ram_sig = ram_sigs.get(token)
                    if ram_sig is not None:
                        sigs_by_family[family][idx] = ram_sig
                        mod_key = mod_keys[idx]
                        if mod_key is not None:
                            mod_sigs_to_put.append((mod_key, family, ram_sig))
                    else:
                        by_dir.setdefault(cache_dir, []).append(
                            (family, idx, module, cache, identity, token)
                        )
            else:
                for family, idx, module, cache, cache_dir, identity, token in tokenized:
                    by_dir.setdefault(cache_dir, []).append(
                        (family, idx, module, cache, identity, token)
                    )

            for cache_dir, entries in by_dir.items():
                hits = _FamilySignatureIndex.lookup_many(
                    cache_dir, [token for _f, _idx, _m, _c, _id, token in entries]
                )
                legacy_shards = cls._legacy_shard_dirs(cache_dir)
                backfill: list[tuple[str, str]] = []
                ram_sigs_to_put: list[tuple[str, str]] = []
                for family, idx, module, cache, identity, token in entries:
                    if family in exceeded_families:
                        continue
                    sig = hits.get(token)
                    if sig is not None:
                        sigs_by_family[family][idx] = sig
                        if resident_enabled:
                            ram_sigs_to_put.append((token, sig))
                            mod_key = mod_keys[idx]
                            if mod_key is not None:
                                mod_sigs_to_put.append((mod_key, family, sig))
                        continue
                    if token[:2] in legacy_shards:
                        if identity is None:
                            if schema_by_family is None:
                                schema_by_family = {
                                    fam: CollectedFamilySchemaIdentity.from_family(fam)
                                    for fam in unique_families
                                }
                                python_version = PythonVersion.running()
                            identity = cache.identity(
                                family,
                                family_schema=schema_by_family[family],
                                python_version=python_version,
                            )
                        try:
                            sig = cache.read_signature(
                                _collected_family_cache_path(cache_dir, identity)
                            )
                        except OSError:
                            sig = None
                    else:
                        sig = None
                    if sig is not None:
                        sigs_by_family[family][idx] = sig
                        backfill.append((token, sig))
                        if resident_enabled:
                            ram_sigs_to_put.append((token, sig))
                            mod_key = mod_keys[idx]
                            if mod_key is not None:
                                mod_sigs_to_put.append((mod_key, family, sig))
                    else:
                        fam_missing = missing_by_family[family]
                        fam_missing.append((idx, module))
                        if len(fam_missing) > compute_missing_max:
                            exceeded_families.add(family)
                            results[family] = None
                if backfill:
                    _FamilySignatureIndex.record_many(cache_dir, backfill)
                if ram_sigs_to_put:
                    ResidentRepoStore.put_family_signatures_many(ram_sigs_to_put)

        # Phase 1: probe only the first `compute_missing_max + 1` uncached modules per
        # large family so uncached / report-local families abort early without building
        # or querying thousands of SQLite tokens.
        _resolve_batch(probe_items)

        # Phase 2: resolve remaining modules only for families that survived the probe.
        if tail_by_family:
            tail_items: list[
                tuple[
                    type[CollectedFamily[object]],
                    int,
                    ParsedModule,
                    CollectedFamilyCacheContext,
                    Path,
                ]
            ] = [
                (family, idx, module, cache, cache_dir)
                for family, tail in tail_by_family.items()
                if family not in exceeded_families
                for idx, module, cache, cache_dir in tail
            ]
            _resolve_batch(tail_items)

        if new_tokens:
            ResidentRepoStore.put_family_tokens(new_tokens)
        if mod_sigs_to_put:
            ResidentRepoStore.put_module_family_sigs_many(mod_sigs_to_put)

        for family, signatures in sigs_by_family.items():
            if family not in exceeded_families:
                results[family] = (signatures, missing_by_family[family])
        return results

    def store_items(
        self,
        family: type[CollectedFamily[ShapeItemT]],
        items: tuple[ShapeItemT, ...],
        demand_signature: str = "",
    ) -> str | None:
        if self.family_cache_dir is None:
            return None
        relocation = self.relocation
        stable = (
            family.stable_cache_digest_for_checkout(items, relocation)
            if relocation is not None
            else family.stable_cache_digest_local(items)
        )
        if stable.retains_syntax:
            return None
        identity = self.identity(family, demand_signature)
        payload: CollectedFamilyCachePayload[ShapeItemT] = (
            stable.cache_payload(identity, items)
        )
        try:
            payload_bytes = self.payload_bytes(payload, stable.signature)
            payload_max_bytes = max(
                family.resolved_cache_payload_max_bytes(
                    identity.schema.max_payload_bytes
                ),
                3_000_000,
            )
            if len(payload_bytes) > payload_max_bytes:
                return None
            _FamilyEntryStore.record_one(
                self.family_cache_dir, identity.cache_token, payload_bytes
            )
            _FamilySignatureIndex.record_one(
                self.family_cache_dir, identity.cache_token, stable.signature
            )
            if ResidentRepoStore.is_enabled():
                ResidentRepoStore.put_family_batch(
                    identity.cache_token,
                    self.resident_checkout_key,
                    CollectedFamilyBatch(
                        items,
                        stable.signature,
                        payload_bytes=len(payload_bytes),
                    ),
                )
                ResidentRepoStore.put_family_signature(
                    identity.cache_token, stable.signature
                )
                if not demand_signature:
                    ResidentRepoStore.put_module_family_sigs_many(
                        (
                            (
                                (
                                    self.identity_path_text,
                                    self.module_name,
                                    self.source_signature,
                                ),
                                family,
                                stable.signature,
                            ),
                        )
                    )
            return stable.signature
        except (OSError, pickle.PickleError, TypeError, AttributeError, ValueError):
            return None

    def missing_families_for_bundle(
        self,
        families: tuple[type[CollectedFamily], ...],
        demand_signatures: tuple[tuple[type[CollectedFamily], str], ...] = (),
    ) -> tuple[type[CollectedFamily], ...]:
        """Return families absent from cache, writing the bundle marker when all exist."""

        if self.family_cache_dir is None:
            return families
        demand_signature_by_family = dict(demand_signatures)
        family_identities = tuple(
            self.identity(
                family,
                demand_signature_by_family.get(family, ""),
            )
            for family in families
        )
        family_entries = tuple(
            CollectedFamilyProjectionIdentity.from_identity(identity)
            for identity in family_identities
        )
        marker_path = self._bundle_marker_path(family_entries)
        if self._bundle_marker_is_complete(marker_path):
            return ()
        existing = _FamilyEntryStore.existing_tokens(
            self.family_cache_dir,
            tuple(identity.cache_token for identity in family_identities),
        )
        missing: list[type[CollectedFamily]] = []
        for family, identity in zip(families, family_identities, strict=True):
            if identity.cache_token in existing:
                continue
            cache_path = _collected_family_cache_path(self.family_cache_dir, identity)
            try:
                if (
                    cache_path.is_file()
                    and cache_path.stat().st_size > self.SIGNATURE_BYTES
                ):
                    continue
            except OSError:
                pass
            missing.append(family)
        if not missing:
            self._store_bundle_marker(marker_path)
            return ()
        return tuple(missing)

    def bundle_is_complete(
        self,
        families: tuple[type[CollectedFamily], ...],
        demand_signatures: tuple[tuple[type[CollectedFamily], str], ...] = (),
    ) -> bool:
        """Validate and mark one mixture of complete and focused families."""

        if self.family_cache_dir is None:
            return False
        return not self.missing_families_for_bundle(families, demand_signatures)

    def _bundle_marker_path(
        self,
        family_entries: tuple[CollectedFamilyProjectionIdentity, ...],
    ) -> Path:
        if self.family_cache_dir is None:
            raise ValueError(
                "A cache bundle requires a collected-family cache directory"
            )
        bundle_payload = repr(
            (
                "collected-family-bundle-v5",
                self.identity_path_text,
                self.module_name,
                self.source_signature,
                PythonVersion.running(),
                collected_family_cache_schema,
                family_entries,
            )
        ).encode("utf-8")
        marker_token = hashlib.blake2s(bundle_payload, digest_size=16).hexdigest()
        return self.family_cache_dir / marker_token[:2] / f"bundle-{marker_token}.complete"

    @staticmethod
    def _bundle_marker_is_complete(marker_path: Path) -> bool:
        try:
            return marker_path.read_bytes() == b"complete-v4\n"
        except OSError:
            return False

    @staticmethod
    def _store_bundle_marker(marker_path: Path) -> None:
        try:
            _ensure_cache_dir(marker_path.parent)
            _replace_atomically(marker_path, b"complete-v4\n")
        except OSError:
            pass


@dataclass(frozen=True, slots=True)
class CollectedFamilyBatch(ResidentWeightedValue, Generic[ShapeItemT]):
    """Collected facts and the receipt from their owning cache publication."""

    items: tuple[ShapeItemT, ...]
    content_signature: str | None
    payload_bytes: int = 0

    def resident_weight_bytes(self) -> int:
        if self.payload_bytes > 0:
            return self.payload_bytes
        return max(64, len(self.items) * 256)

    def matches_batch(self, other: CollectedFamilyBatch[ShapeItemT]) -> bool:
        """Return whether two batches carry identical facts, using signatures when available."""

        if self is other:
            return True
        self_sig = self.content_signature
        other_sig = other.content_signature
        if self_sig is None or other_sig is None:
            return self.items == other.items
        return self_sig == other_sig

    def record_in_resident_store(self, token: str, checkout_key: str) -> None:
        """Record this decoded batch (and its content signature, if present) in `ResidentRepoStore`."""

        ResidentRepoStore.put_family_batch(token, checkout_key, self)
        if self.content_signature is not None:
            ResidentRepoStore.put_family_signature(token, self.content_signature)

    def append_resident_entries(
        self,
        token: str,
        checkout_key: str,
        batches_out: list[tuple[tuple[str, str], ResidentWeightedValue]],
        sigs_out: list[tuple[str, str]],
    ) -> None:
        """Queue this decoded batch and optional content signature for bulk resident insertion."""

        batches_out.append(((token, checkout_key), self))
        if self.content_signature is not None:
            sigs_out.append((token, self.content_signature))

    def append_module_sig(
        self,
        mod_key: tuple[str, str, str],
        family: object,
        mod_sigs_out: list[tuple[tuple[str, str, str], object, str]],
    ) -> None:
        """Queue this batch's optional content signature for the per-module resident index."""

        if self.content_signature is not None:
            mod_sigs_out.append((mod_key, family, self.content_signature))


@dataclass(frozen=True, slots=True)
class EncodedFamilyBatchEntry:
    """One deferred raw family cache payload awaiting on-demand decode."""

    context: CollectedFamilyCacheContext
    family: type[CollectedFamily[object]]
    identity: CollectedFamilyCacheIdentity
    encoded_bytes: bytes
    from_legacy: bool = False

    def decode(self) -> CollectedFamilyBatch[object] | None:
        raw_bytes: bytes | None = (
            self.encoded_bytes
            if self.from_legacy
            else _FamilyEntryStore._decode_value(self.encoded_bytes)
        )
        if raw_bytes is None:
            if self.context.family_cache_dir is not None:
                _FamilyEntryStore._evict_tokens(
                    self.context.family_cache_dir,
                    (self.identity.cache_token,),
                )
            return None
        batch = self.context._decode_raw_batch(raw_bytes, self.family, self.identity)
        if (
            batch is not None
            and self.from_legacy
            and self.context.family_cache_dir is not None
        ):
            _FamilyEntryStore.record_one(
                self.context.family_cache_dir,
                self.identity.cache_token,
                raw_bytes,
            )
        return batch


def collect_family_items(
    parsed_module: ParsedModule,
    family: type[CollectedFamily[ShapeItemT]],
) -> list[ShapeItemT]:
    """Collect and flatten items from one registered family."""
    return list(parsed_module.family_batch(family).items)


class RegisteredSpecCollectedFamily(
    CollectedFamily[ShapeItemT], Generic[ShapeItemT]
):
    """Collected family driven by an auto-registered spec root."""

    _registry_skip = True
    spec_root: ClassVar[type[AutoRegisteredModuleShapeSpec]]

    @classmethod
    def collect(cls, parsed_module: ParsedModule) -> list[ShapeItemT]:
        return COLLECTED_ITEM_PROJECTION.from_spec_root(
            cls.spec_root, parsed_module, cls.item_type
        )


class SingleSpecCollectedFamily(CollectedFamily[ShapeItemT], Generic[ShapeItemT]):
    """Collected family driven by one explicit spec instance."""

    _registry_skip = True
    spec: ClassVar[ModuleShapeSpec[ShapeItemT]]

    @classmethod
    def collect(cls, parsed_module: ParsedModule) -> list[ShapeItemT]:
        return [
            item
            for item in COLLECTED_ITEM_PROJECTION.flatten(
                cls.spec.collect(parsed_module)
            )
            if isinstance(item, cls.item_type)
        ]


class ScopedShapeSpec(
    RegistryProtocolMixin,
    ModuleShapeSpec[ShapeItemT],
    Generic[ShapeItemT],
    metaclass=AutoRegisterMeta,
):
    @property
    @abstractmethod
    def node_types(self) -> tuple[type[ast.AST], ...]:
        raise NotImplementedError

    def collect(self, parsed_module: ParsedModule) -> list[ShapeEmission[ShapeItemT]]:
        shapes: list[ShapeEmission[ShapeItemT]] = []
        for observation in collect_scoped_observations(parsed_module, self.node_types):
            shape = self.build_shape(parsed_module, observation)
            if shape is not None:
                shapes.append(shape)
        return shapes

    @abstractmethod
    def build_shape(
        self, parsed_module: ParsedModule, observation: ScopedAstObservation
    ) -> ShapeEmission[ShapeItemT] | None:
        raise NotImplementedError


class ObservationShapeSpec(ScopedShapeSpec[ShapeItemT], Generic[ShapeItemT]):
    def build_shape(
        self, parsed_module: ParsedModule, observation: ScopedAstObservation
    ) -> ShapeEmission[ShapeItemT] | None:
        if not isinstance(observation.node, self.node_types):
            return None
        return self.build_from_observation(parsed_module, observation)

    @abstractmethod
    def build_from_observation(
        self, parsed_module: ParsedModule, observation: ScopedAstObservation
    ) -> ShapeEmission[ShapeItemT] | None:
        raise NotImplementedError


class ContextForwardingShapeSpec(
    ObservationShapeSpec[ShapeItemT], Generic[ShapeItemT]
):
    node_type: ClassVar[type[ast.AST]]

    @property
    def node_types(self) -> tuple[type[ast.AST], ...]:
        return (type(self).node_type,)

    def build_from_observation(
        self, parsed_module: ParsedModule, observation: ScopedAstObservation
    ) -> ShapeEmission[ShapeItemT] | None:
        node = observation.node
        assert isinstance(node, type(self).node_type)
        return self.build_from_context(parsed_module, node, observation)

    def shape_helper_args(
        self, node: ast.AST, observation: ScopedAstObservation
    ) -> tuple[ContextShapeHelperArg, ...]:
        raise NotImplementedError

    def build_from_context(
        self,
        parsed_module: ParsedModule,
        node: ast.AST,
        observation: ScopedAstObservation,
    ) -> ShapeEmission[ShapeItemT] | None:
        raise NotImplementedError


class ContextHelperShapeSpec(
    ContextForwardingShapeSpec[ShapeItemT], Generic[ShapeItemT]
):
    shape_helper: ClassVar[
        Callable[
            [ParsedModule, ast.AST, str | None, str | None],
            ShapeEmission[ShapeItemT] | None,
        ]
    ]

    def shape_helper_args(
        self, node: ast.AST, observation: ScopedAstObservation
    ) -> tuple[ast.AST, str | None, str | None]:
        return (node, observation.class_name, observation.function_name)

    def build_from_context(
        self,
        parsed_module: ParsedModule,
        node: ast.AST,
        observation: ScopedAstObservation,
    ) -> ShapeEmission[ShapeItemT] | None:
        return type(self).shape_helper(
            parsed_module,
            *self.shape_helper_args(node, observation),
        )


class FunctionObservationSpec(
    ObservationShapeSpec[ShapeItemT], Generic[ShapeItemT]
):
    @property
    def node_types(self) -> tuple[type[ast.AST], ...]:
        return (ast.FunctionDef, ast.AsyncFunctionDef)

    def build_from_observation(
        self, parsed_module: ParsedModule, observation: ScopedAstObservation
    ) -> ShapeEmission[ShapeItemT] | None:
        node = observation.node
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return None
        return self.build_from_function(parsed_module, node, observation)

    @abstractmethod
    def build_from_function(
        self,
        parsed_module: ParsedModule,
        function: ast.FunctionDef | ast.AsyncFunctionDef,
        observation: ScopedAstObservation,
    ) -> ShapeEmission[ShapeItemT] | None:
        raise NotImplementedError


class AssignObservationSpec(ObservationShapeSpec[ShapeItemT], Generic[ShapeItemT]):
    @property
    def node_types(self) -> tuple[type[ast.AST], ...]:
        return (ast.Assign,)

    def build_from_observation(
        self, parsed_module: ParsedModule, observation: ScopedAstObservation
    ) -> ShapeEmission[ShapeItemT] | None:
        node = observation.node
        if not isinstance(node, ast.Assign):
            return None
        return self.build_from_assign(parsed_module, node, observation)

    @abstractmethod
    def build_from_assign(
        self,
        parsed_module: ParsedModule,
        node: ast.Assign,
        observation: ScopedAstObservation,
    ) -> ShapeEmission[ShapeItemT] | None:
        raise NotImplementedError


class SentinelTypeObservationSpecRoot(AutoRegisteredModuleShapeSpec):
    _registry_root = True


def _parse_module_roots(
    root_parser: PythonModuleRootParser, paths: tuple[Path, ...]
) -> list[ParsedModule]:
    modules: list[ParsedModule] = []
    store = root_parser.semantic_hash_store(
        schema_version=semantic_hash_cache_schema.version
    )
    with suspend_cyclic_gc():
        source_entries: list[tuple[SourceModule, str]] = []
        for path in paths:
            scan_deadline_checkpoint("parse_python_module")
            if not root_parser.inputs.is_file(
                path
            ) or not root_parser.source_policy.allows_file_path(path):
                raise ValueError(f"Python source path is not admitted: {path}")
            source_module = root_parser.inputs.source_module(path, root_parser)
            source_entries.append(
                (source_module, python_source_cache_signature(source_module.source))
            )
        resident_enabled = ResidentRepoStore.is_enabled() and root_parser.use_parse_cache
        resident_hashes: dict[int, str] = {}
        missing_sig_indices: list[int] = []
        for idx, (source_module, source_signature) in enumerate(source_entries):
            if resident_enabled:
                cached_hash = ResidentRepoStore.get_semantic_hash(
                    source_module.module_name,
                    source_signature,
                )
                if cached_hash is not None:
                    resident_hashes[idx] = cached_hash
                    continue
            missing_sig_indices.append(idx)
        cached_hashes = (
            store.load_many(
                [source_entries[idx][1] for idx in missing_sig_indices]
            )
            if missing_sig_indices
            else {}
        )
        single_file_root = root_parser.root.is_file()
        missing_hashes: list[tuple[str, str]] = []
        skipped_foreign: list[str] = []
        first_syntax_error: SyntaxError | None = None
        for idx, (source_module, source_signature) in enumerate(source_entries):
            scan_deadline_checkpoint("parse_python_module")
            semantic_hash = resident_hashes.get(idx) or cached_hashes.get(source_signature)
            if semantic_hash is not None:
                parsed = source_module.lazy_parsed_module(semantic_hash=semantic_hash)
            else:
                try:
                    module = ast.parse(
                        source_module.source, filename=str(source_module.path)
                    )
                except SyntaxError as error:
                    if len(source_entries) == 1 or single_file_root:
                        raise
                    if first_syntax_error is None:
                        first_syntax_error = error
                    line_suffix = f":{error.lineno}" if error.lineno else ""
                    skipped_foreign.append(
                        f"{source_module.file_path}{line_suffix}: {error.msg}"
                    )
                    continue
                if root_parser.use_parse_cache:
                    semantic_hash = semantic_python_source_hash(source_module.source)
                    cached_hashes[source_signature] = semantic_hash
                    missing_hashes.append((source_signature, semantic_hash))
                    parsed = source_module.lazy_parsed_module(
                        semantic_hash=semantic_hash
                    )
                else:
                    parsed = source_module.parsed_module(
                        module, semantic_hash=semantic_hash
                    )
            parsed.__dict__["source_signature"] = source_signature
            if resident_enabled and semantic_hash is not None:
                ResidentRepoStore.put_semantic_hash(
                    source_module.module_name,
                    source_signature,
                    semantic_hash,
                )
            modules.append(parsed)
        if skipped_foreign:
            if not modules and first_syntax_error is not None:
                raise first_syntax_error
            preview = "; ".join(skipped_foreign[:3])
            extra = (
                f" (+{len(skipped_foreign) - 3} more)"
                if len(skipped_foreign) > 3
                else ""
            )
            print(
                f"nra: skipped {len(skipped_foreign)} non-Python-3 file(s) outside "
                f"explicit targets ({preview}{extra})",
                file=sys.stderr,
            )
        store.store_many(missing_hashes)
    return modules


@contextmanager
def suspend_cyclic_gc() -> Iterator[None]:
    """Avoid repeated heap traversals while building one bounded fact batch.

    Reference counting and explicit boundary collections remain active. Restore
    the caller's automatic-collection policy even when a batch raises.
    """

    if threading.current_thread() is not threading.main_thread():
        yield
        return
    was_enabled = gc.isenabled()
    if was_enabled:
        gc.disable()
    try:
        yield
    finally:
        if was_enabled:
            gc.enable()


@contextmanager
def frozen_gc_scope() -> Iterator[None]:
    """Freeze long-lived heap objects so chunked `gc.collect()` only scans transient garbage.

    Without `gc.freeze()`, periodic `gc.collect()` inside a resident server walks the
    entire multi-GB live heap on every trim boundary (multi-second pauses per chunk).
    """

    if threading.current_thread() is not threading.main_thread():
        yield
        return
    froze_here = gc.get_freeze_count() == 0
    if froze_here:
        gc.freeze()
    try:
        yield
    finally:
        if froze_here:
            gc.unfreeze()


def python_source_paths_for_roots(
    roots: tuple[Path, ...],
    *,
    source_policy: PythonSourcePathPolicy | None = None,
) -> tuple[Path, ...]:
    """Return de-duplicated Python source paths for multiple scan roots."""

    paths: list[Path] = []
    seen_paths: set[Path] = set()
    active_source_policy = source_policy or PythonSourcePathPolicy()
    for root in roots:
        for path in PythonModuleInputs.current().paths(root, active_source_policy):
            normalized_path = PythonModuleInputs.current().normalized_path(path)
            if normalized_path in seen_paths:
                continue
            seen_paths.add(normalized_path)
            paths.append(path)
    return tuple(paths)


@dataclass(frozen=True)
class PythonModuleRootParser(PythonModuleParseContext):
    root: Path

    source_root = AliasProperty[Path]('root')
    source_policy: PythonSourcePathPolicy = field(
        default_factory=PythonSourcePathPolicy
    )

    @classmethod
    def for_root(
        cls,
        root: Path,
        *,
        cache_dir: Path | None = None,
        use_parse_cache: bool = True,
        source_policy: PythonSourcePathPolicy | None = None,
    ) -> PythonModuleRootParser:
        resolved_cache_dir = (
            cache_dir
            if cache_dir is not None or not use_parse_cache
            else default_parse_cache_dir()
        )
        active_source_policy = source_policy or PythonSourcePathPolicy()
        return cls(
            root=root,
            analysis_root=PythonModuleInputs.current().analysis_root(root),
            parse_cache_dir=resolved_cache_dir,
            use_parse_cache=use_parse_cache,
            source_policy=active_source_policy,
        )

    @classmethod
    def parse(
        cls,
        root: Path,
        *,
        cache_dir: Path | None = None,
        use_parse_cache: bool = True,
        source_policy: PythonSourcePathPolicy | None = None,
    ) -> list[ParsedModule]:
        parser = cls.for_root(
            root,
            cache_dir=cache_dir,
            use_parse_cache=use_parse_cache,
            source_policy=source_policy,
        )
        return parser.parsed_modules()

    def parsed_modules(self) -> list[ParsedModule]:
        paths = self.inputs.paths(self.root, self.source_policy)
        return self.parsed_source_paths(paths)

    def parsed_source_path(
        self,
        path: Path,
        *,
        source_semantic_hash: PythonSourceSemanticHash | None = None,
    ) -> ParsedModule:
        """Parse one admitted source path with an optional derived semantic hash."""

        if not self.inputs.is_file(path) or not self.source_policy.allows_file_path(path):
            raise ValueError(f"Python source path is not admitted: {path}")
        return self.inputs.source_module(path, self).parse_in(
            self, source_semantic_hash=source_semantic_hash
        )

    def source_path_identities(self) -> tuple[PythonModulePathIdentity, ...]:
        paths = self.inputs.paths(self.root, self.source_policy)
        return self.source_path_identities_for_paths(paths)

    def _admitted_source_paths(self, paths: tuple[Path, ...]) -> tuple[Path, ...]:
        admitted: list[Path] = []
        for path in paths:
            if not self.inputs.is_file(path):
                raise FileNotFoundError(f"Python source path is not a file: {path}")
            if self.source_policy.allows_file_path(path):
                admitted.append(path)
        return tuple(admitted)

    def source_path_identities_for_paths(
        self,
        paths: tuple[Path, ...],
    ) -> tuple[PythonModulePathIdentity, ...]:
        return tuple(
            self.inputs.identity(path, self.root)
            for path in self._admitted_source_paths(paths)
        )

    def parsed_source_paths(self, paths: tuple[Path, ...]) -> list[ParsedModule]:
        return _parse_module_roots(self, self._admitted_source_paths(paths))


def parse_python_modules(
    root: Path,
    *,
    cache_dir: Path | None = None,
    use_parse_cache: bool = True,
    source_policy: PythonSourcePathPolicy | None = None,
) -> ParsedModuleSet:
    """Parse one path (file or directory) into canonical ParsedModule records."""
    return ParsedModuleSet(
        tuple(
            PythonModuleRootParser.parse(
                root,
                cache_dir=cache_dir,
                use_parse_cache=use_parse_cache,
                source_policy=source_policy,
            )
        )
    )


def parse_python_module_roots(
    roots: tuple[Path, ...],
    *,
    cache_dir: Path | None = None,
    use_parse_cache: bool = True,
    source_policy: PythonSourcePathPolicy | None = None,
) -> ParsedModuleSet:
    """Parse multiple file or directory roots into one de-duplicated module set."""
    modules: list[ParsedModule] = []
    seen_paths: set[Path] = set()
    for root in roots:
        parser = PythonModuleRootParser.for_root(
            root,
            cache_dir=cache_dir,
            use_parse_cache=use_parse_cache,
            source_policy=source_policy,
        )
        admitted_paths: list[Path] = []
        for path in parser.inputs.paths(root, parser.source_policy):
            normalized_path = parser.inputs.normalized_path(path)
            if normalized_path in seen_paths:
                continue
            seen_paths.add(normalized_path)
            admitted_paths.append(path)
        modules.extend(parser.parsed_source_paths(tuple(admitted_paths)))
    return ParsedModuleSet(tuple(modules))


def python_module_path_identities_for_roots(
    roots: tuple[Path, ...],
    *,
    source_policy: PythonSourcePathPolicy | None = None,
) -> tuple[PythonModulePathIdentity, ...]:
    """Return de-duplicated module path identities without parsing source."""

    identities: list[PythonModulePathIdentity] = []
    seen_paths: set[Path] = set()
    for root in roots:
        parser = PythonModuleRootParser.for_root(
            root,
            use_parse_cache=False,
            source_policy=source_policy,
        )
        for identity in parser.source_path_identities():
            normalized_path = parser.inputs.normalized_path(identity.path)
            if normalized_path in seen_paths:
                continue
            seen_paths.add(normalized_path)
            identities.append(identity)
    return tuple(identities)


AstConstantValue: TypeAlias = (
    str | int | float | complex | bool | bytes | None | EllipsisType
)
AstFingerprintInput: TypeAlias = (
    ast.AST
    | list["AstFingerprintInput"]
    | tuple["AstFingerprintInput", ...]
    | AstConstantValue
)
AstFingerprintAtom: TypeAlias = str | int | bool | None


def _normalized_constant(value: AstConstantValue) -> AstFingerprintAtom:
    if isinstance(value, str):
        return "STR"
    if isinstance(value, bool):
        return True
    if isinstance(value, (int, float, complex)):
        return 0
    if value is None:
        return None
    return "CONST"


def _builder_value_key(
    node: AstFingerprintInput,
    *,
    preserve_constants: bool = False,
) -> str:
    if isinstance(node, ast.Name):
        return f"Name(id='ROOT', ctx={node.ctx.__class__.__name__}())"
    if isinstance(node, ast.Constant):
        constant_value = (
            node.value if preserve_constants else _normalized_constant(node.value)
        )
        return f"Constant(value={constant_value!r})"
    if isinstance(node, ast.AST):
        fields_text = ", ".join(
            (
                f"{field_name}={_builder_value_key(value, preserve_constants=preserve_constants)}"
                for field_name, value in ast.iter_fields(node)
            )
        )
        return f"{node.__class__.__name__}({fields_text})"
    if isinstance(node, list):
        return (
            "["
            + ", ".join(
                _builder_value_key(item, preserve_constants=preserve_constants)
                for item in node
            )
            + "]"
        )
    if isinstance(node, tuple):
        return (
            "("
            + ", ".join(
                _builder_value_key(item, preserve_constants=preserve_constants)
                for item in node
            )
            + ")"
        )
    return repr(node)


_CLASSVAR_REFERENCE_FAMILY = AstNameFamily(frozenset({"ClassVar"}))
_DATACLASS_DECORATOR_FAMILY = AstNameFamily(frozenset({"dataclass"}))
REGISTRATION_CALL_FAMILY = AstNameFamily(
    frozenset({"register", "add", "register_class", "register_type"})
)
REGISTRATION_DECORATOR_FAMILY = AstNameFamily(
    REGISTRATION_CALL_FAMILY.names | frozenset({"auto_register"})
)


@dataclass(frozen=True)
class LexicalSyntaxScope:
    """Interned lexical owner state shared by every node in one scope."""

    owner_node_index: int = 0
    names: tuple[str, ...] = ()
    class_names: tuple[str, ...] = ()
    function_names: tuple[str, ...] = ()
    function_node_indices: tuple[int, ...] = ()
    executable_function_index: int = -1


_REVERSED_AST_FIELDS: dict[type[ast.AST], tuple[str, ...]] = {}
_AST_FIELDS_BY_TYPE: dict[type[ast.AST], tuple[str, ...]] = {}
_FAST_AST_DUMP_MISSING = object()


def fast_ast_nodes(root: ast.AST) -> list[ast.AST]:
    """Return every AST node in `root` in exact `ast.walk(root)` BFS order without `iter_fields`/`deque` overhead."""
    out: list[ast.AST] = [root]
    append = out.append
    fields_map = _AST_FIELDS_BY_TYPE
    ast_type = ast.AST
    list_type = list
    idx = 0
    while idx < len(out):
        node = out[idx]
        idx += 1
        node_type = type(node)
        try:
            field_names = fields_map[node_type]
        except KeyError:
            field_names = node_type._fields
            fields_map[node_type] = field_names
        node_dict = node.__dict__
        for field_name in field_names:
            value = node_dict.get(field_name)
            if isinstance(value, ast_type):
                append(value)
            elif isinstance(value, list_type):
                for item in value:
                    if isinstance(item, ast_type):
                        append(item)
    return out
_FAST_AST_DUMP_SPECS: dict[
    type[ast.AST], tuple[str, tuple[tuple[str, str, bool, bool], ...]]
] = {}


def fast_ast_dump(node: ast.AST) -> str:
    """Bit-for-bit equivalent of `ast.dump(node, include_attributes=False)` without per-node flag/getattr overhead."""

    ast_type = ast.AST
    list_type = list
    missing = _FAST_AST_DUMP_MISSING
    specs = _FAST_AST_DUMP_SPECS
    spec_get = specs.get

    def _fmt(value: object) -> str:
        if isinstance(value, list):
            if not value:
                return "[]"
            return "[" + ", ".join(_fmt(item) for item in value) + "]"
        if not isinstance(value, ast_type):
            return repr(value)
        val_type: type[ast.AST] = type(value)
        spec = spec_get(val_type)
        if spec is None:
            field_types = getattr(val_type, "_field_types", {})
            field_specs = tuple(
                (
                    field_name,
                    f"{field_name}=",
                    getattr(val_type, field_name, missing) is None,
                    getattr(field_types.get(field_name, object), "__origin__", None)
                    is list_type,
                )
                for field_name in val_type._fields
            )
            spec = (val_type.__name__, field_specs)
            specs[val_type] = spec
        cls_name, field_specs = spec
        if not field_specs:
            return f"{cls_name}()"
        node_dict = value.__dict__
        parts: list[str] = []
        parts_append = parts.append
        for field_name, eq_prefix, omit_none, omit_empty_list in field_specs:
            field_val = node_dict.get(field_name, missing)
            if field_val is missing:
                if omit_none:
                    continue
                field_val = getattr(value, field_name, missing)
                if field_val is missing:
                    continue
            if field_val is None and omit_none:
                continue
            if isinstance(field_val, list):
                if not field_val:
                    if omit_empty_list:
                        continue
                    parts_append(eq_prefix + "[]")
                else:
                    parts_append(
                        eq_prefix
                        + "["
                        + ", ".join(_fmt(item) for item in field_val)
                        + "]"
                    )
            elif isinstance(field_val, ast_type):
                parts_append(eq_prefix + _fmt(field_val))
            else:
                parts_append(eq_prefix + repr(field_val))
        return f"{cls_name}({', '.join(parts)})"

    if not isinstance(node, ast_type):
        raise TypeError(f"expected AST, got {type(node).__name__!r}")
    return _fmt(node)


@dataclass(frozen=True)
class ModuleSyntaxIndex:
    """One module traversal authority shared by syntax-derived detector views."""

    module: ast.Module
    depth_first_nodes: tuple[ast.AST, ...]
    node_depths: array
    parent_indices: array
    scope_ids: array
    node_indices_by_type: dict[type[ast.AST], array]
    scopes: tuple[LexicalSyntaxScope, ...]
    named_functions: tuple[tuple[str, ast.FunctionDef | ast.AsyncFunctionDef], ...]

    @cached_property
    def breadth_first_nodes(self) -> tuple[ast.AST, ...]:
        """Nodes ordered by ascending depth, built lazily on first access."""

        if not self.depth_first_nodes:
            return ()
        nodes_by_depth: list[list[ast.AST]] = []
        for node, depth in zip(self.depth_first_nodes, self.node_depths):
            while depth >= len(nodes_by_depth):
                nodes_by_depth.append([])
            nodes_by_depth[depth].append(node)
        return tuple(node for level_nodes in nodes_by_depth for node in level_nodes)

    @cached_property
    def parent_index(self) -> AstParentIndex:
        """`parent_by_node` with its ancestor queries."""

        return AstParentIndex(self.module, self.parent_by_node)

    @cached_property
    def children_by_node(self) -> dict[ast.AST, tuple[ast.AST, ...]]:
        """Original child order projected from the unambiguous parent authority."""
        children: dict[ast.AST, list[ast.AST]] = {}
        for child, parent in self.parent_by_node.items():
            children.setdefault(parent, []).append(child)
        return {parent: tuple(nodes) for parent, nodes in children.items()}

    @cached_property
    def parent_by_node(self) -> dict[ast.AST, ast.AST]:
        """Project unambiguous original parents without traversing the tree again."""
        nodes = self.depth_first_nodes
        parent_indices = self.parent_indices
        parents = {
            node: nodes[parent_index]
            for node, parent_index in zip(nodes, parent_indices)
            if parent_index >= 0
        }
        if len(parents) == len(nodes) - 1:
            return parents
        # Synthetic DAG ASTs where one node appears under multiple parents drop ambiguous edges.
        return {
            node: nodes[parent_index]
            for node, parent_index in UniqueIdentityIndexAuthority.unambiguous_declarations_by_handle(
                (
                    (node, parent_index)
                    for node, parent_index in zip(nodes, parent_indices, strict=True)
                    if parent_index >= 0
                ),
                lambda edge: edge[0],
            ).values()
        }

    @cached_property
    def node_membership(self) -> frozenset[ast.AST]:
        """Actual nodes of this tree, shared by source-ownership checks."""
        return frozenset(self.depth_first_nodes)

    @cached_property
    def statement_nodes(self) -> frozenset[ast.stmt]:
        """Statement membership shared by enclosing-statement queries."""

        return frozenset(self.instances_of(ast.stmt))

    def enclosing_statement(self, node: ast.AST) -> ast.stmt:
        """The nearest statement containing a node from this indexed tree."""

        statements = self.statement_nodes
        parents = self.parent_by_node
        while node not in statements:
            node = parents[node]
        return cast(ast.stmt, node)

    @cached_property
    def classes_by_line(self) -> dict[int, ast.ClassDef]:
        """Class declarations in this tree, keyed by their source header line."""

        return {
            node.lineno: node
            for _, node in self.indexed_nodes_of_type(ast.ClassDef)
        }

    @cached_property
    def named_scope_children(
        self,
    ) -> dict[ast.AST, tuple[ast.ClassDef | FunctionDefinitionNode, ...]]:
        """Immediate named declarations in original order, including declarations in blocks."""
        nodes = self.depth_first_nodes
        children: dict[ast.AST, list[ast.ClassDef | FunctionDefinitionNode]] = {
            nodes[scope.owner_node_index]: [] for scope in self.scopes
        }
        for scope in self.scopes[1:]:
            node_index = scope.owner_node_index
            parent = self.scopes[self.scope_ids[node_index]]
            children[nodes[parent.owner_node_index]].append(
                cast(ast.ClassDef | FunctionDefinitionNode, nodes[node_index])
            )
        return {owner: tuple(declarations) for owner, declarations in children.items()}

    def instances_of(self, node_type: type[SyntaxNodeT]) -> tuple[SyntaxNodeT, ...]:
        """Nodes that are instances of ``node_type``, in ``ast.walk`` order."""

        return tuple(
            cast(SyntaxNodeT, node)
            for node in self.breadth_first_nodes
            if isinstance(node, node_type)
        )

    @cached_property
    def function_walks(
        self,
    ) -> dict[ast.FunctionDef | ast.AsyncFunctionDef, tuple[ast.AST, ...]]:
        """Each named function's ``ast.walk``, held for the module's lifetime."""

        return {
            function: tuple(ast.walk(function))
            for _, function in self.named_functions
        }

    def indexed_nodes_of_type(
        self,
        node_type: type[SyntaxNodeT],
    ) -> tuple[tuple[int, SyntaxNodeT], ...]:
        """Project indexed exact-type nodes from the single syntax traversal."""

        return tuple(
            (index, cast(SyntaxNodeT, self.depth_first_nodes[index]))
            for index in self.node_indices_by_type.get(node_type, ())
        )

    def parent_node(self, node_index: int) -> ast.AST | None:
        """Return the indexed node's immediate parent, when one exists."""

        parent_index = self.parent_indices[node_index]
        if parent_index < 0:
            return None
        return self.depth_first_nodes[parent_index]

    @cached_property
    def type_expression_node_indices(self) -> frozenset[int]:
        """Type-position subtrees, propagated once in parent-before-child order."""

        indices: set[int] = set()
        for node_index, node in enumerate(self.depth_first_nodes):
            parent_index = self.parent_indices[node_index]
            if parent_index < 0:
                continue
            if parent_index in indices or node in declared_type_expressions(
                self.depth_first_nodes[parent_index]
            ):
                indices.add(node_index)
        return frozenset(indices)

    def enclosing_function_name(self, node_index: int) -> str | None:
        """Return the nearest executable function owner for one indexed node."""

        function_index = self.scopes[
            self.scope_ids[node_index]
        ].executable_function_index
        if function_index < 0:
            return None
        function = self.depth_first_nodes[function_index]
        assert isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef))
        return function.name

    def ancestor_nodes(self, node_index: int) -> tuple[ast.AST, ...]:
        """Return the root-to-parent path for one indexed syntax event."""

        ancestor_indices: list[int] = []
        current_index = self.parent_indices[node_index]
        while current_index >= 0:
            ancestor_indices.append(current_index)
            current_index = self.parent_indices[current_index]
        return tuple(
            self.depth_first_nodes[index] for index in reversed(ancestor_indices)
        )

    def lexical_symbol(self, node_index: int) -> str:
        """Dotted class and function owners of one indexed node, or `<module>`."""

        return (
            ".".join(
                ancestor.name
                for ancestor in self.ancestor_nodes(node_index)
                if isinstance(
                    ancestor, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
                )
            )
            or "<module>"
        )

    @classmethod
    def build(cls, module: ast.Module) -> ModuleSyntaxIndex:
        nodes: list[ast.AST] = []
        node_depths = array("H")
        parent_indices = array("i")
        scope_ids = array("I")
        node_indices_by_type: dict[type[ast.AST], array] = {}
        scopes = [LexicalSyntaxScope()]
        named_functions: list[tuple[str, ast.FunctionDef | ast.AsyncFunctionDef]] = []
        ast_type = ast.AST
        list_type = list
        class_def_type = ast.ClassDef
        func_def_type = ast.FunctionDef
        async_func_def_type = ast.AsyncFunctionDef
        stack: list[tuple[ast.AST, int, int, int]] = [(module, -1, 0, 0)]
        nodes_append = nodes.append
        depth_append = node_depths.append
        parent_append = parent_indices.append
        scope_append = scope_ids.append
        stack_pop = stack.pop
        stack_append = stack.append
        bucket_get = node_indices_by_type.get
        rev_fields_get = _REVERSED_AST_FIELDS.get
        while stack:
            node, parent_index, scope_id, depth = stack_pop()
            node_index = len(nodes)
            nodes_append(node)
            node_type = type(node)
            bucket = bucket_get(node_type)
            if bucket is None:
                bucket = array("I")
                node_indices_by_type[node_type] = bucket
            bucket.append(node_index)
            depth_append(depth)
            parent_append(parent_index)
            scope_append(scope_id)

            child_scope_id = scope_id
            if node_type is class_def_type:
                scope = scopes[scope_id]
                child_scope_id = len(scopes)
                scopes.append(
                    LexicalSyntaxScope(
                        owner_node_index=node_index,
                        names=(*scope.names, node.name),  # type: ignore[attr-defined]
                        class_names=(*scope.class_names, node.name),  # type: ignore[attr-defined]
                        function_names=scope.function_names,
                        function_node_indices=scope.function_node_indices,
                        executable_function_index=-1,
                    )
                )
            elif node_type is func_def_type or node_type is async_func_def_type:
                scope = scopes[scope_id]
                named_functions.append(
                    (".".join((*scope.class_names, node.name)), node)  # type: ignore[attr-defined,arg-type]
                )
                child_scope_id = len(scopes)
                scopes.append(
                    LexicalSyntaxScope(
                        owner_node_index=node_index,
                        names=(*scope.names, node.name),  # type: ignore[attr-defined]
                        class_names=scope.class_names,
                        function_names=(*scope.function_names, node.name),  # type: ignore[attr-defined]
                        function_node_indices=(
                            *scope.function_node_indices,
                            node_index,
                        ),
                        executable_function_index=node_index,
                    )
                )
            next_depth = depth + 1
            node_dict = node.__dict__
            rev_fields = rev_fields_get(node_type)
            if rev_fields is None:
                rev_fields = tuple(reversed(node_type._fields))
                _REVERSED_AST_FIELDS[node_type] = rev_fields
            for field_name in rev_fields:
                value = node_dict.get(field_name)
                if value is None:
                    continue
                val_type = type(value)
                if val_type is list_type:
                    for item in reversed(value):
                        if isinstance(item, ast_type):
                            stack_append((item, node_index, child_scope_id, next_depth))
                elif isinstance(value, ast_type):
                    stack_append((value, node_index, child_scope_id, next_depth))
        return cls(
            module=module,
            depth_first_nodes=tuple(nodes),
            node_depths=node_depths,
            parent_indices=parent_indices,
            scope_ids=scope_ids,
            node_indices_by_type=node_indices_by_type,
            scopes=tuple(scopes),
            named_functions=tuple(named_functions),
        )


def _walk_nodes(node: ast.AST) -> tuple[ast.AST, ...]:
    return tuple(ast.walk(node))


def walk_function_body_nodes(body: list[ast.stmt]) -> tuple[ast.AST, ...]:
    """Walk a function body without entering nested definition bodies."""

    nodes: list[ast.AST] = []
    append = nodes.append
    stack: list[ast.AST] = list(reversed(statements_without_docstring(body)))
    pop = stack.pop
    push = stack.append
    fields_map = _AST_FIELDS_BY_TYPE
    ast_type = ast.AST
    list_type = list
    nested_defs = (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
    while stack:
        node = pop()
        append(node)
        if isinstance(node, nested_defs):
            continue
        node_type = type(node)
        try:
            field_names = fields_map[node_type]
        except KeyError:
            field_names = node_type._fields
            fields_map[node_type] = field_names
        node_dict = node.__dict__
        for field_name in reversed(field_names):
            value = node_dict.get(field_name)
            if isinstance(value, ast_type):
                push(value)
            elif isinstance(value, list_type):
                for item in reversed(value):
                    if isinstance(item, ast_type):
                        push(item)
    return tuple(nodes)


def active_path_descends_through(
    parents: Sequence[ast.AST],
    parent_index: int,
    child_root: ast.AST,
    target: ast.AST,
) -> bool:
    """Check an ancestor field from a visitor's already-known active path."""

    next_node = parents[parent_index + 1] if parent_index + 1 < len(parents) else target
    return next_node is child_root


def _iter_attribute_family_calls(
    parsed_module: ParsedModule, family: AstNameFamily
) -> tuple[AstCallObservation, ...]:
    observations: list[AstCallObservation] = []
    for node in parsed_module.syntax_index.breadth_first_nodes:
        if not isinstance(node, ast.Call):
            continue
        matched_name = _attribute_call_family_name(node, family)
        if matched_name is None:
            continue
        observations.append(AstCallObservation(call=node, matched_name=matched_name))
    return sorted_tuple(observations, key=lambda item: item.call.lineno)


def _attribute_call_family_name(node: ast.Call, family: AstNameFamily) -> str | None:
    if not isinstance(node.func, ast.Attribute):
        return None
    return family.matching_name(node.func)


def _iter_class_decorator_family_calls(
    parsed_module: ParsedModule, family: AstNameFamily
) -> tuple[tuple[ast.ClassDef, ast.Call, str], ...]:
    observations: list[tuple[ast.ClassDef, ast.Call, str]] = []
    for node in parsed_module.syntax_index.breadth_first_nodes:
        if not isinstance(node, ast.ClassDef):
            continue
        for decorator in node.decorator_list:
            if not isinstance(decorator, ast.Call):
                continue
            matched_name = family.matching_name(decorator.func)
            if matched_name is None:
                continue
            observations.append((node, decorator, matched_name))
    return sorted_tuple(observations, key=lambda item: item[0].lineno)


def collect_scoped_observations(
    parsed_module: ParsedModule, node_types: tuple[type[ast.AST], ...]
) -> tuple[ScopedAstObservation, ...]:
    return tuple(
        (
            observation
            for observation in parsed_module.scoped_observations
            if isinstance(observation.node, node_types)
        )
    )


def collect_scoped_shapes(
    parsed_module: ParsedModule, spec: ScopedShapeSpec[ShapeItemT]
) -> list[ShapeEmission[ShapeItemT]]:
    return spec.collect(parsed_module)


class CollectedItemProjection:
    def flatten(
        self,
        items: list[FlattenedItemT | tuple[FlattenedItemT, ...]],
    ) -> tuple[FlattenedItemT, ...]:
        flattened: list[FlattenedItemT] = []
        for item in items:
            if isinstance(item, tuple):
                flattened.extend(item)
            else:
                flattened.append(item)
        return tuple(flattened)

    def from_spec_root(
        self,
        spec_root: type[AutoRegisteredModuleShapeSpec],
        parsed_module: ParsedModule,
        item_type: type[FlattenedItemT],
    ) -> list[FlattenedItemT]:
        items: list[FlattenedItemT] = []
        for spec in spec_root.registered_specs():
            items.extend(
                (
                    item
                    for item in self.flatten(spec.collect(parsed_module))
                    if isinstance(item, item_type)
                )
            )
        return items


COLLECTED_ITEM_PROJECTION = CollectedItemProjection()


class _LiteralDispatchScope(ABC):
    """Scope where a literal dispatch appears: module body or enclosing function."""

    execution_level: ClassVar[StructuralExecutionLevel]
    scope_owner: str | None = None

    @abstractmethod
    def symbol_name(self, suffix: str) -> str:
        raise NotImplementedError

    @classmethod
    def for_enclosing_name(cls, name: str | None) -> _LiteralDispatchScope:
        if name is None:
            return _MODULE_LITERAL_DISPATCH_SCOPE
        return _FunctionLiteralDispatchScope(name)


class _ModuleLiteralDispatchScope(_LiteralDispatchScope):
    execution_level = StructuralExecutionLevel.MODULE_BODY

    def symbol_name(self, suffix: str) -> str:
        return f"<module>{suffix}"


@dataclass(frozen=True)
class _FunctionLiteralDispatchScope(_LiteralDispatchScope):
    execution_level = StructuralExecutionLevel.FUNCTION_BODY
    scope_owner: str

    def symbol_name(self, suffix: str) -> str:
        return f"{self.scope_owner}{suffix}"


_MODULE_LITERAL_DISPATCH_SCOPE = _ModuleLiteralDispatchScope()


class ClassObservationProjection:
    def project(self, parsed_module: ParsedModule) -> tuple[ClassAstObservation, ...]:
        observations: list[ClassAstObservation] = []
        for observation in collect_scoped_observations(parsed_module, (ast.ClassDef,)):
            node = observation.node
            assert isinstance(node, ast.ClassDef)
            observations.append(
                ClassAstObservation(
                    node=node,
                    is_dataclass_family=any(
                        (
                            _DATACLASS_DECORATOR_FAMILY.matches(decorator)
                            for decorator in node.decorator_list
                        )
                    ),
                )
            )
        return tuple(observations)


CLASS_OBSERVATION_PROJECTION = ClassObservationProjection()


def _known_class_family(parsed_module: ParsedModule) -> AstNameFamily:
    return AstNameFamily.from_names(
        {
            node.name
            for _node_index, node in parsed_module.syntax_index.indexed_nodes_of_type(ast.ClassDef)
        }
    )


def _class_body_field_observation(
    parsed_module: ParsedModule,
    class_name: str,
    is_dataclass_family: bool,
    stmt: ast.stmt,
) -> FieldObservation | None:
    if not is_dataclass_family:
        return None
    binding = named_value_binding(stmt)
    if binding is None:
        return None
    if isinstance(stmt, ast.AnnAssign):
        if _CLASSVAR_REFERENCE_FAMILY.matches(stmt.annotation):
            return None
        assigned = binding.as_assigned()
        return FieldObservation(
            file_path=parsed_module.file_path,
            class_name=class_name,
            field_name=binding.name,
            lineno=binding.line,
            execution_level=StructuralExecutionLevel.CLASS_BODY,
            origin_kind=(
                FieldOriginKind.DATACLASS_FIELD
                if is_dataclass_family
                else FieldOriginKind.CLASS_ANNOTATION
            ),
            is_dataclass_family=is_dataclass_family,
            value_fingerprint=(
                root_agnostic_expression_fingerprint(assigned.value)
                if assigned is not None
                else None
            ),
            annotation_text=ast.unparse(stmt.annotation),
            annotation_fingerprint=_annotation_fingerprint(stmt.annotation),
        )
    if isinstance(stmt, ast.Assign):
        return FieldObservation(
            file_path=parsed_module.file_path,
            class_name=class_name,
            field_name=binding.name,
            lineno=binding.line,
            execution_level=StructuralExecutionLevel.CLASS_BODY,
            origin_kind=FieldOriginKind.CLASS_ASSIGNMENT,
            is_dataclass_family=is_dataclass_family,
            value_fingerprint=root_agnostic_expression_fingerprint(binding.value),
        )
    return None


def _annotation_fingerprint(node: ast.AST) -> str:
    return ast.dump(copy.deepcopy(node), include_attributes=False)


def _parameter_annotation_map(
    function: ast.FunctionDef,
) -> dict[str, tuple[str, str]]:
    annotations: dict[str, tuple[str, str]] = {}
    for arg in ParameterAnnotations.of(function.args.args).annotated:
        annotations[arg.arg] = (
            ast.unparse(arg.annotation),
            _annotation_fingerprint(arg.annotation),
        )
    return annotations


def _init_field_observations(
    parsed_module: ParsedModule,
    class_name: str,
    is_dataclass_family: bool,
    function: ast.FunctionDef,
) -> list[FieldObservation]:
    observations: list[FieldObservation] = []
    parameter_annotations = _parameter_annotation_map(function)
    for stmt in function.body:
        value: ast.AST | None = None
        target: ast.AST | None = None
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            target = stmt.targets[0]
            value = stmt.value
        elif isinstance(stmt, ast.AnnAssign):
            target = stmt.target
            value = stmt.value
        else:
            continue
        if not (
            isinstance(target, ast.Attribute)
            and isinstance(target.value, ast.Name)
            and (target.value.id == "self")
        ):
            continue
        observations.append(
            FieldObservation(
                file_path=parsed_module.file_path,
                class_name=class_name,
                field_name=target.attr,
                lineno=stmt.lineno,
                execution_level=StructuralExecutionLevel.INIT_BODY,
                origin_kind=FieldOriginKind.INIT_ASSIGNMENT,
                is_dataclass_family=is_dataclass_family,
                value_fingerprint=(
                    root_agnostic_expression_fingerprint(value)
                    if value is not None
                    else None
                ),
                annotation_text=(
                    parameter_annotations[value.id][0]
                    if isinstance(value, ast.Name) and value.id in parameter_annotations
                    else None
                ),
                annotation_fingerprint=(
                    parameter_annotations[value.id][1]
                    if isinstance(value, ast.Name) and value.id in parameter_annotations
                    else None
                ),
            )
        )
    return observations


class LiteralDispatchCaseMatcher:
    def match(
        self, test: ast.AST, literal_type: type[LiteralDispatchScalar]
    ) -> tuple[str, str, str] | None:
        return (
            Maybe.of(test)
            .bind(_LiteralDispatchCompareStep())
            .bind(_LiteralDispatchCaseStep(literal_type))
            .unwrap_or_none()
        )


LITERAL_DISPATCH_CASE_MATCHER = LiteralDispatchCaseMatcher()


@dataclass(frozen=True)
class _LiteralDispatchCompare:
    left: ast.AST
    right: ast.AST


class _LiteralDispatchCompareStep(EffectStep[ast.AST, _LiteralDispatchCompare]):
    node_type = ast.Compare
    step_id = "literal_dispatch_compare"
    operator_type = ast.Eq

    def project_compare(self, left: ast.AST, right: ast.AST) -> _LiteralDispatchCompare:
        return _LiteralDispatchCompare(left, right)

    def project_ast(self, value: ast.Compare) -> _LiteralDispatchCompare | None:
        match = single_compare_match(value, self.operator_type)
        if match is None:
            return None
        return self.project_compare(match.left, match.right)

    def apply(self, value: ast.AST) -> _LiteralDispatchCompare | None:
        node = as_ast(value, self.node_type)
        if node is None:
            return None
        return self.project_ast(node)


@dataclass(frozen=True)
class _LiteralDispatchCaseStep(
    GuardedEffectStep[_LiteralDispatchCompare, tuple[str, str, str]]
):
    literal_type: type[LiteralDispatchScalar]
    step_id = "literal_dispatch_case"

    def project(self, value: _LiteralDispatchCompare) -> tuple[str, str, str] | None:
        return _literal_dispatch_side(
            value.right, value.left, self.literal_type
        ) or _literal_dispatch_side(value.left, value.right, self.literal_type)


def _literal_dispatch_side(
    axis: ast.AST, literal: ast.AST, literal_type: type[LiteralDispatchScalar]
) -> tuple[str, str, str] | None:
    if not isinstance(literal, ast.Constant) or not isinstance(
        literal.value, literal_type
    ):
        return None
    return (
        ast.dump(axis, include_attributes=False),
        ast.unparse(axis),
        repr(literal.value),
    )


def _literal_dispatch_observation_from_if(
    parsed_module: ParsedModule,
    node: ast.If,
    literal_kind: LiteralKind,
    scope: _LiteralDispatchScope,
) -> LiteralDispatchObservation | None:
    literal_cases: list[str] = []
    branch_lines: list[int] = []
    axis_fingerprint: str | None = None
    dispatch_axis_expression: str | None = None
    current: ast.stmt | None = node
    while isinstance(current, ast.If):
        case = LITERAL_DISPATCH_CASE_MATCHER.match(
            current.test,
            literal_kind.literal_type,
        )
        if case is None:
            return None
        current_fingerprint, current_expression, literal_case = case
        if axis_fingerprint is None:
            axis_fingerprint = current_fingerprint
            dispatch_axis_expression = current_expression
        elif axis_fingerprint != current_fingerprint:
            return None
        literal_cases.append(literal_case)
        branch_lines.append(current.lineno)
        current = current.orelse[0] if len(current.orelse) == 1 else None
    if (
        axis_fingerprint is None
        or dispatch_axis_expression is None
        or len(literal_cases) < 2
    ):
        return None
    return LiteralDispatchObservation(
        file_path=parsed_module.file_path,
        line=node.lineno,
        symbol=scope.symbol_name(":literal-dispatch"),
        axis_fingerprint=axis_fingerprint,
        dispatch_axis_expression=dispatch_axis_expression,
        literal_cases=tuple(literal_cases),
        literal_kind=literal_kind,
        execution_level=scope.execution_level,
        branch_lines=tuple(branch_lines),
        scope_owner=scope.scope_owner,
    )


def _literal_match_case(
    pattern: ast.pattern, literal_type: type[LiteralDispatchScalar]
) -> str | None:
    if not isinstance(pattern, ast.MatchValue):
        return None
    value = pattern.value
    if not isinstance(value, ast.Constant) or not isinstance(value.value, literal_type):
        return None
    return repr(value.value)


def _literal_dispatch_observation_from_match(
    parsed_module: ParsedModule,
    node: ast.Match,
    literal_kind: LiteralKind,
    scope: _LiteralDispatchScope,
) -> LiteralDispatchObservation | None:
    literal_cases = tuple(
        (
            literal_case
            for match_case in node.cases
            if (
                literal_case := _literal_match_case(
                    match_case.pattern,
                    literal_kind.literal_type,
                )
            )
            is not None
        )
    )
    if len(literal_cases) < 2:
        return None
    dispatch_axis_expression = ast.unparse(node.subject)
    return LiteralDispatchObservation(
        file_path=parsed_module.file_path,
        line=node.lineno,
        symbol=scope.symbol_name(":literal-dispatch"),
        axis_fingerprint=ast.dump(node.subject, include_attributes=False),
        dispatch_axis_expression=dispatch_axis_expression,
        literal_cases=literal_cases,
        literal_kind=literal_kind,
        execution_level=scope.execution_level,
        branch_lines=tuple((match_case.pattern.lineno for match_case in node.cases)),
        scope_owner=scope.scope_owner,
    )


def _inline_literal_dispatch_groups(
    parsed_module: ParsedModule,
    scope: _LiteralDispatchScope,
    block: list[ast.stmt],
    literal_kind: LiteralKind,
) -> tuple[LiteralDispatchObservation, ...]:
    groups: dict[str, list[tuple[int, str, str]]] = {}
    for stmt in block:
        if not isinstance(stmt, ast.If):
            continue
        case = LITERAL_DISPATCH_CASE_MATCHER.match(
            stmt.test,
            literal_kind.literal_type,
        )
        if case is None:
            continue
        axis_fingerprint, dispatch_axis_expression, literal_case = case
        groups.setdefault(axis_fingerprint, []).append(
            (stmt.lineno, dispatch_axis_expression, literal_case)
        )
    observations: list[LiteralDispatchObservation] = []
    for axis_fingerprint, items in groups.items():
        literal_cases = sorted_tuple(
            {literal_case for _, _, literal_case in items}, key=str
        )
        if len(literal_cases) < 2:
            continue
        observations.append(
            LiteralDispatchObservation(
                file_path=parsed_module.file_path,
                line=min((line for line, _, _ in items)),
                symbol=scope.symbol_name(":inline-literal-dispatch"),
                axis_fingerprint=axis_fingerprint,
                dispatch_axis_expression=items[0][1],
                literal_cases=literal_cases,
                literal_kind=literal_kind,
                execution_level=scope.execution_level,
                branch_lines=sorted_tuple((line for line, _, _ in items)),
                scope_owner=scope.scope_owner,
            )
        )
    return sorted_tuple(observations, key=lambda item: item.line)


def _literal_dispatch_observations(
    parsed_module: ParsedModule,
    literal_kind: LiteralKind,
) -> tuple[LiteralDispatchObservation, ...]:
    syntax_index = parsed_module.syntax_index
    observations: list[LiteralDispatchObservation] = []
    for node_index, node in syntax_index.indexed_nodes_of_type(ast.If):
        parent = syntax_index.parent_node(node_index)
        if (
            isinstance(parent, ast.If)
            and len(parent.orelse) == 1
            and parent.orelse[0] is node
        ):
            continue
        observation = _literal_dispatch_observation_from_if(
            parsed_module,
            node,
            literal_kind,
            _LiteralDispatchScope.for_enclosing_name(
                syntax_index.enclosing_function_name(node_index)
            ),
        )
        if observation is not None:
            observations.append(observation)
    for node_index, node in syntax_index.indexed_nodes_of_type(ast.Match):
        observation = _literal_dispatch_observation_from_match(
            parsed_module,
            node,
            literal_kind,
            _LiteralDispatchScope.for_enclosing_name(
                syntax_index.enclosing_function_name(node_index)
            ),
        )
        if observation is not None:
            observations.append(observation)
    return sorted_tuple(observations, key=lambda item: item.line)


def _literal_dispatch_observations_for_kind(
    parsed_module: ParsedModule, literal_kind: LiteralKind
) -> tuple[LiteralDispatchObservation, ...]:
    return _literal_dispatch_observations(parsed_module, literal_kind)


def _inline_literal_dispatch_observations(
    parsed_module: ParsedModule,
    literal_kind: LiteralKind,
) -> tuple[LiteralDispatchObservation, ...]:
    syntax_index = parsed_module.syntax_index
    observations: list[LiteralDispatchObservation] = []
    statement_blocks = (
        (_MODULE_LITERAL_DISPATCH_SCOPE, parsed_module.module.body),
        *(
            (_FunctionLiteralDispatchScope(owner_name), function.body)
            for owner_name, function in syntax_index.named_functions
        ),
    )
    for scope, block in statement_blocks:
        observations.extend(
            _inline_literal_dispatch_groups(
                parsed_module,
                scope,
                block,
                literal_kind,
            )
        )
    return sorted_tuple(observations, key=lambda item: item.line)


def _inline_literal_dispatch_observations_for_kind(
    parsed_module: ParsedModule, literal_kind: LiteralKind
) -> tuple[LiteralDispatchObservation, ...]:
    return _inline_literal_dispatch_observations(parsed_module, literal_kind)


def is_docstring_statement(statement: ast.stmt) -> bool:
    """Return whether a statement is a Python documentation literal."""

    return (
        isinstance(statement, ast.Expr)
        and isinstance(statement.value, ast.Constant)
        and isinstance(statement.value.value, str)
    )


def statements_without_docstring(body: Sequence[ast.stmt]) -> list[ast.stmt]:
    """Project executable statements without a leading documentation literal."""

    statements = list(body)
    if statements and is_docstring_statement(statements[0]):
        return statements[1:]
    return statements


def _sentinel_type_observation(
    parsed_module: ParsedModule,
    node: ast.Assign,
) -> SentinelTypeObservation | None:
    target = single_item(node.targets)
    if not isinstance(target, ast.Name) or not _is_type_call_constructor(node.value):
        return None
    return SentinelTypeObservation(
        file_path=parsed_module.file_path,
        line=node.lineno,
        symbol=target.id,
        sentinel_name=target.id,
    )


def _is_type_call_constructor(node: ast.AST) -> bool:
    return bool(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Call)
        and BuiltinCall.decoded(node.func).is_type_call
    )


def _sentinel_type_usage_observations(
    parsed_module: ParsedModule,
) -> tuple[SentinelTypeObservation, ...]:
    syntax_index = parsed_module.syntax_index
    sentinel_names = {
        item.sentinel_name
        for _node_index, node in syntax_index.indexed_nodes_of_type(ast.Assign)
        if (item := _sentinel_type_observation(parsed_module, node)) is not None
    }
    if not sentinel_names:
        return ()
    observations: list[SentinelTypeObservation] = []
    seen: set[tuple[int, str]] = set()
    for node_type in (ast.Compare, ast.Subscript):
        for _node_index, node in syntax_index.indexed_nodes_of_type(node_type):
            names = {
                subnode.id
                for subnode in _walk_nodes(node)
                if isinstance(subnode, ast.Name)
            }
            for name in sorted(names & sentinel_names):
                key = (node.lineno, name)
                if key in seen:
                    continue
                seen.add(key)
                observations.append(
                    SentinelTypeObservation(
                        file_path=parsed_module.file_path,
                        line=node.lineno,
                        symbol=f"sentinel:{name}",
                        sentinel_name=name,
                    )
                )
    return sorted_tuple(observations, key=lambda item: (item.line, item.sentinel_name))


def _dynamic_method_injection_observations(
    parsed_module: ParsedModule,
    function: ast.FunctionDef | ast.AsyncFunctionDef,
) -> tuple[DynamicMethodInjectionObservation, ...]:
    observations: list[DynamicMethodInjectionObservation] = []
    for node in walk_function_body_nodes(function.body):
        if not isinstance(node, ast.Call):
            continue
        for mutator in BuiltinCall.decoded(node).type_setattr_injection_mutators():
            observations.append(
                DynamicMethodInjectionObservation(
                    file_path=parsed_module.file_path,
                    line=node.lineno,
                    symbol=function.name,
                    mutator_name=mutator,
                )
            )
    return sorted_tuple(observations, key=lambda item: item.line)


_BUILDER_METHOD_PREFIXES: tuple[str, ...] = ("for_", "from_", "with_")


def _builder_call_shape(
    parsed_module: ParsedModule,
    node: ast.AST,
    class_name: str | None,
    function_name: str | None,
    module_class_names: frozenset[str] | None = None,
) -> BuilderCallShape | None:
    module_class_names = module_class_names or parsed_module.class_names

    def owned_builder_authority_call(call: ast.Call) -> bool:
        if not isinstance(call.func, ast.Attribute):
            return False
        if not call.func.attr.startswith(_BUILDER_METHOD_PREFIXES):
            return False
        owner_name = ExpressionReference.decoded(call.func.value).terminal_name
        if owner_name is None:
            return False
        return owner_name in module_class_names

    def positional_builder_roles_allowed(callee_name: str) -> bool:
        return callee_name.startswith(_BUILDER_METHOD_PREFIXES)

    def positional_field_pairs(
        call: ast.Call,
        callee_name: str,
    ) -> tuple[tuple[str, ast.AST], ...]:
        if not positional_builder_roles_allowed(callee_name):
            return ()
        pairs: list[tuple[str, ast.AST]] = []
        for argument in call.args:
            field_name = ExpressionReference.decoded(argument).terminal_name
            if field_name is None:
                return ()
            pairs.append((field_name, argument))
        return tuple(pairs)

    call_node = as_ast(node, ast.Call)
    if call_node is not None and owned_builder_authority_call(call_node):
        return None
    if call_node is not None:
        is_constructor_candidate = isinstance(call_node.func, ast.Name) and (
            call_node.func.id in module_class_names
            or call_node.func.id.lstrip("_")[:1].isupper()
        )
        if not is_constructor_candidate:
            return None

    context = (
        Maybe.of(as_ast(node, ast.Call))
        .filter(lambda _call: function_name is not None)
        .combine(
            lambda call: ExpressionReference.decoded(call.func).terminal_name,
            lambda call, callee_name: _BuilderCallContext(
                call=call,
                callee_name=callee_name,
                field_pairs=(
                    positional_field_pairs(call, callee_name)
                    + tuple(
                        (keyword.name, keyword.value)
                        for keyword in CallKeywords.of(call.keywords).named
                    )
                ),
            ),
        )
        .filter(lambda builder_context: bool(builder_context.field_pairs))
        .unwrap_or_none()
    )
    if context is None:
        return None
    field_names = tuple(name for name, _ in context.field_pairs)
    value_fingerprint = tuple(
        (
            root_agnostic_expression_fingerprint(value, preserve_constants=True)
            for _, value in context.field_pairs
        )
    )
    source_roots = set()
    for _, value in context.field_pairs:
        source_roots.update(ROOT_NAME_PROJECTION.root_names(value))
    source_name = next(iter(source_roots)) if len(source_roots) == 1 else None
    identity_field_names = tuple(
        (
            name
            for name, value in context.field_pairs
            if ExpressionReference.decoded(value).terminal_name == name
        )
    )
    return BuilderCallShape(
        file_path=parsed_module.file_path,
        class_name=class_name,
        function_name=function_name,
        lineno=context.call.lineno,
        callee_name=context.callee_name,
        field_names=field_names,
        value_fingerprint=value_fingerprint,
        source_arity=len(source_roots),
        source_name=source_name,
        identity_field_names=identity_field_names,
    )


def root_agnostic_expression_fingerprint(
    node: ast.AST,
    *,
    preserve_constants: bool = False,
) -> str:
    """Return structural expression identity with local root names erased."""

    return _builder_value_key(node, preserve_constants=preserve_constants)


class RootNameProjection:
    def root_names(self, node: ast.AST) -> set[str]:
        roots: set[str] = set()

        class Visitor(ast.NodeVisitor):
            def visit_Call(self, node: ast.Call) -> None:
                if isinstance(node.func, ast.Attribute):
                    self.visit(node.func.value)
                for argument in node.args:
                    self.visit(argument)
                for keyword_node in node.keywords:
                    self.visit(keyword_node.value)

            def visit_Attribute(self, node: ast.Attribute) -> None:
                current: ast.AST = node
                while isinstance(current, ast.Attribute):
                    current = current.value
                if isinstance(current, ast.Name):
                    roots.add(current.id)
                self.generic_visit(node)

            def visit_Name(self, node: ast.Name) -> None:
                roots.add(node.id)

        Visitor().visit(node)
        return roots


ROOT_NAME_PROJECTION = RootNameProjection()


def _registration_key_fingerprint(node: ast.AST) -> str | None:
    if not isinstance(node, ast.Subscript):
        return None
    return root_agnostic_expression_fingerprint(node.slice)


def _class_name_from_expr(
    node: ast.AST, known_class_family: AstNameFamily
) -> str | None:
    terminal_name = ExpressionReference.decoded(node).terminal_name
    return terminal_name if terminal_name in known_class_family.names else None


class NonNestedScopeVisitor(FunctionDefVisitorMixin, ast.NodeVisitor):
    """AST visitor that stops at nested function/class definitions inside a body."""

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        return

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        return
