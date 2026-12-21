"""Stat-validated incremental repository index, C3 MRO, and cross-module receiver resolution."""

from __future__ import annotations

from nominal_refactor_advisor.query_compilation import ModuleSummaryPreparation

import ast
import contextlib
import hashlib
import os
import pickle
import subprocess
import tempfile
import time
from abc import ABC, abstractmethod
from bisect import bisect_left
from collections import Counter, OrderedDict, defaultdict, deque
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import cached_property
from pathlib import Path
from typing import ClassVar

from metaclass_registry import AutoRegisterMeta

from nominal_refactor_advisor.ast_tools import (
    ParsedModule,
    PythonModuleInputs,
    SourceModule,
    collect_family_items,
    suspend_cyclic_gc,
)
from nominal_refactor_advisor.cache_paths import default_query_index_cache_dir
from nominal_refactor_advisor.cli_progress import CliProgress
from nominal_refactor_advisor.collection_algebra import UniqueIdentityIndexAuthority
from nominal_refactor_advisor.declared_root import DeclaredRoot
from nominal_refactor_advisor.installed_source import InstalledModule
from nominal_refactor_advisor.product_flow import (
    CompactFlowContext,
    CompactProductFlowModuleProjectionFamily,
)
from nominal_refactor_advisor.python_module_identity import PythonModulePathIdentity
from nominal_refactor_advisor.query_ast import member_source_spans
from nominal_refactor_advisor.query_external import ExternalModuleClasses, ExternalModuleSource
from nominal_refactor_advisor.query_compilation import ForeignSyntaxSkip, ModuleSummary
from nominal_refactor_advisor.resident_store import ResidentRepoStore
from nominal_refactor_advisor.query_records import (
    AccessMode,
    WriteAccess,
    CallSiteTuple,
    ClassMemberTuple,
    FieldAccessTuple,
    QueryClassRecord,
    QueryModuleRecord,
    QuerySymbolRecord,
    ReferenceSiteTuple,
    ResolvedFieldAccessTuple,
    SELF_TYPE_SENTINEL,
    _CALLABLE_MEMBER_KINDS,
    iterated_type,
    mapping_value_type,
    _CLASS_FACTORY_METHOD_PREFIXES,
    _EXTERNAL_BASE_SKIP_NAMES,
    _FAMILY_ITER_METHOD_NAMES,
    _declared_words,
    _suggest_close_names,
)
from nominal_refactor_advisor.query_summary_cache import (
    CapturedSourceQuerySource,
    _CachedModuleSummaries,
    _CapturedQuerySource,
    _CapturedSourceTextBase,
    _DiskQuerySource,
    _ModuleSummaries,
    _QuerySource,
    _RecordedQuerySource,
)
from nominal_refactor_advisor.query_syntax import QuerySourceText, QuerySourceSnapshot
from nominal_refactor_advisor.source_identity import (
    PythonSourcePathDiscovery,
    PythonSourcePathPolicy,
    SourceRoot,
)

class _ContainerHop(ABC, metaclass=AutoRegisterMeta):
    """A receiver-chain step through a container whose recorded element type is `elem`."""

    __registry__: ClassVar[dict[str, type[_ContainerHop]]]
    __registry_key__ = "token"
    __skip_if_no_key__ = True
    token: ClassVar[str]

    @staticmethod
    @abstractmethod
    def through(elem: str) -> tuple[str, str]:
        """The (value type, element type) the step leaves."""


class _IndexHop(_ContainerHop):
    token = "[]"

    @staticmethod
    def through(elem: str) -> tuple[str, str]:
        return mapping_value_type(elem), ""


class _IterateHop(_ContainerHop):
    """Iterating a mapping yields its keys, which carry no recorded type."""

    token = "*"

    @staticmethod
    def through(elem: str) -> tuple[str, str]:
        return iterated_type(elem), ""


class _ValuesViewHop(_ContainerHop):
    """`.values()` / `.items()`: a sequence of the mapping's values."""

    token = "values"

    @staticmethod
    def through(elem: str) -> tuple[str, str]:
        return "", mapping_value_type(elem)


def _class_level_untyped(member: ClassMemberTuple) -> bool:
    """A classmethod or staticmethod whose signature states no return type."""
    return member[1] != "method" and " -> " not in member[3]


@dataclass(frozen=True, slots=True)
class QueryResult:
    """Rendered output of one `nra query` invocation."""

    text: str
    json_payload: Mapping[str, object]
    exit_code: int = 0

    @classmethod
    def not_found(
        cls,
        subject_kind: str,
        target: str,
        root: Path,
        *,
        suggestions: Sequence[str] = (),
    ) -> QueryResult:
        lines = [f"No {subject_kind} matching {target!r} in {root}"]
        if suggestions:
            lines.append("Did you mean:")
            lines.extend(f"  - {item}" for item in suggestions)
        payload: dict[str, object] = {
            "error": "not_found",
            "kind": subject_kind,
            "target": target,
        }
        if suggestions:
            payload["suggestions"] = list(suggestions)
        return cls(
            text="\n".join(lines),
            json_payload=payload,
            exit_code=1,
        )

    def extended(self, lines: Sequence[str], **payload: object) -> QueryResult:
        """This result with `lines` appended to its text and `payload` merged into its JSON."""

        return QueryResult(
            text="\n".join((self.text, *lines)),
            json_payload={**self.json_payload, **payload},
            exit_code=self.exit_code,
        )

    @classmethod
    def from_lines(
        cls,
        lines: Sequence[str],
        payload: Mapping[str, object],
        *,
        exit_code: int = 0,
    ) -> QueryResult:
        return cls(
            text="\n".join(lines),
            json_payload=payload,
            exit_code=exit_code,
        )

    @classmethod
    def ambiguous_classes(
        cls,
        index: RepositoryQueryIndex,
        target_name: str,
        matches: Sequence[QueryClassRecord],
        *,
        exit_code: int = 2,
    ) -> QueryResult:
        lines = [f"Multiple classes match {target_name!r}; qualify with module:"]
        for m in matches:
            loc = f"{index.relpath(index.module_source_path(m.owner_module))}:{m.start_line}"
            lines.append(f"  {m.fqn}  ({loc})")
        return cls.from_lines(
            lines,
            {
                "ambiguous": [
                    {
                        "fqn": m.fqn,
                        "file": index.relpath(index.module_source_path(m.owner_module)),
                        "line": m.start_line,
                    }
                    for m in matches
                ]
            },
            exit_code=exit_code,
        )

    @classmethod
    def ambiguous_symbols(
        cls,
        index: RepositoryQueryIndex,
        target_name: str,
        matches: Sequence[QuerySymbolRecord],
        *,
        exit_code: int = 2,
    ) -> QueryResult:
        lines = [f"Multiple symbols match {target_name!r}; qualify with module:"]
        for m in matches:
            loc = f"{index.relpath(index.module_source_path(m.owner_module))}:{m.start_line}"
            lines.append(f"  {m.fqn}  [{m.decl_kind}]  ({loc})")
        return cls.from_lines(
            lines,
            {
                "ambiguous": [
                    {
                        "fqn": m.fqn,
                        "kind": m.decl_kind,
                        "file": index.relpath(index.module_source_path(m.owner_module)),
                        "line": m.start_line,
                    }
                    for m in matches
                ]
            },
            exit_code=exit_code,
        )

    @classmethod
    def from_batch(
        cls,
        root: Path,
        targets: Sequence[str],
        results: Sequence[QueryResult],
    ) -> QueryResult:
        exit_code = max((res.exit_code for res in results), default=0)
        return cls(
            text="\n\n".join(res.text for res in results),
            json_payload={
                "root": str(root),
                "targets": list(targets),
                "results": [
                    {
                        "target": target,
                        "exit_code": res.exit_code,
                        "result": res.json_payload,
                    }
                    for target, res in zip(targets, results, strict=True)
                ],
            },
            exit_code=exit_code,
        )


class _ReceiverClassification(ABC):
    """Nominal classification of a static attribute/field receiver against a target family."""

    match_label: ClassVar[str]

    @classmethod
    @abstractmethod
    def record_member_ref(
        cls,
        item: tuple[str, int, str, str, str, str],
        *,
        typed_refs: list[tuple[str, int, str, str, str, str]],
        untyped_refs: list[tuple[str, int, str, str, str, str]],
        other_typed_refs: list[tuple[str, int, str, str, str, str]],
        other_receiver_counts: Counter[str],
    ) -> None: ...

    @classmethod
    @abstractmethod
    def record_field_site(
        cls,
        *,
        src_path: str,
        lineno: int,
        scope: str,
        mode: str,
        owner_hint: str,
        loop_depth: int,
        receiver_type: str,
        recv_short: str,
        by_mode: dict[str, list[tuple[str, int, str, str, int, str]]],
        untyped_sites: list[tuple[str, int, str, str, str, int]],
        other_receiver_counts: Counter[str],
    ) -> None: ...

    @classmethod
    def record_external_site(
        cls,
        *,
        src_path: str,
        lineno: int,
        scope: str,
        mode: str,
        owner_hint: str,
        receiver_type: str,
        m_name: str,
        ext_base_short: str,
        index: RepositoryQueryIndex,
        seen_sites: set[tuple[str, int, str]],
        call_expr_by_site: Mapping[tuple[str, int], str],
        sites_by_family: dict[str, list[tuple[str, int, str, str, str, str]]],
        excluded_counter: list[int],
    ) -> None:
        del excluded_counter
        site_key = (src_path, lineno, owner_hint)
        if site_key in seen_sites:
            return
        seen_sites.add(site_key)
        expr = call_expr_by_site.get((src_path, lineno), f"{owner_hint}.{m_name}")
        family_key = index.root_family_for_receiver(
            receiver_type, ext_base_short=ext_base_short
        )
        sites_by_family[family_key].append(
            (src_path, lineno, scope, mode, expr, receiver_type)
        )


class _TypedMatchReceiver(_ReceiverClassification):
    match_label = "typed_match"

    @classmethod
    def record_member_ref(
        cls,
        item: tuple[str, int, str, str, str, str],
        *,
        typed_refs: list[tuple[str, int, str, str, str, str]],
        untyped_refs: list[tuple[str, int, str, str, str, str]],
        other_typed_refs: list[tuple[str, int, str, str, str, str]],
        other_receiver_counts: Counter[str],
    ) -> None:
        del untyped_refs, other_typed_refs, other_receiver_counts
        typed_refs.append(item)

    @classmethod
    def record_field_site(
        cls,
        *,
        src_path: str,
        lineno: int,
        scope: str,
        mode: str,
        owner_hint: str,
        loop_depth: int,
        receiver_type: str,
        recv_short: str,
        by_mode: dict[str, list[tuple[str, int, str, str, int, str]]],
        untyped_sites: list[tuple[str, int, str, str, str, int]],
        other_receiver_counts: Counter[str],
    ) -> None:
        del recv_short, untyped_sites, other_receiver_counts
        by_mode[mode].append(
            (src_path, lineno, scope, owner_hint, loop_depth, receiver_type)
        )


class _UntypedReceiver(_ReceiverClassification):
    match_label = "untyped"

    @classmethod
    def record_member_ref(
        cls,
        item: tuple[str, int, str, str, str, str],
        *,
        typed_refs: list[tuple[str, int, str, str, str, str]],
        untyped_refs: list[tuple[str, int, str, str, str, str]],
        other_typed_refs: list[tuple[str, int, str, str, str, str]],
        other_receiver_counts: Counter[str],
    ) -> None:
        del typed_refs, other_typed_refs, other_receiver_counts
        untyped_refs.append(item)

    @classmethod
    def record_field_site(
        cls,
        *,
        src_path: str,
        lineno: int,
        scope: str,
        mode: str,
        owner_hint: str,
        loop_depth: int,
        receiver_type: str,
        recv_short: str,
        by_mode: dict[str, list[tuple[str, int, str, str, int, str]]],
        untyped_sites: list[tuple[str, int, str, str, str, int]],
        other_receiver_counts: Counter[str],
    ) -> None:
        del receiver_type, recv_short, by_mode, other_receiver_counts
        untyped_sites.append((src_path, lineno, scope, mode, owner_hint, loop_depth))


class _OtherTypedReceiver(_ReceiverClassification):
    match_label = "other_typed"

    @classmethod
    def record_member_ref(
        cls,
        item: tuple[str, int, str, str, str, str],
        *,
        typed_refs: list[tuple[str, int, str, str, str, str]],
        untyped_refs: list[tuple[str, int, str, str, str, str]],
        other_typed_refs: list[tuple[str, int, str, str, str, str]],
        other_receiver_counts: Counter[str],
    ) -> None:
        del typed_refs, untyped_refs
        other_typed_refs.append(item)
        other_receiver_counts[item[5].rsplit(".", 1)[-1]] += 1

    @classmethod
    def record_field_site(
        cls,
        *,
        src_path: str,
        lineno: int,
        scope: str,
        mode: str,
        owner_hint: str,
        loop_depth: int,
        receiver_type: str,
        recv_short: str,
        by_mode: dict[str, list[tuple[str, int, str, str, int, str]]],
        untyped_sites: list[tuple[str, int, str, str, str, int]],
        other_receiver_counts: Counter[str],
    ) -> None:
        del (
            src_path,
            lineno,
            scope,
            mode,
            owner_hint,
            loop_depth,
            receiver_type,
            by_mode,
            untyped_sites,
        )
        other_receiver_counts[recv_short] += 1

    @classmethod
    def record_external_site(
        cls,
        *,
        src_path: str,
        lineno: int,
        scope: str,
        mode: str,
        owner_hint: str,
        receiver_type: str,
        m_name: str,
        ext_base_short: str,
        index: RepositoryQueryIndex,
        seen_sites: set[tuple[str, int, str]],
        call_expr_by_site: Mapping[tuple[str, int], str],
        sites_by_family: dict[str, list[tuple[str, int, str, str, str, str]]],
        excluded_counter: list[int],
    ) -> None:
        del (
            src_path,
            lineno,
            scope,
            mode,
            owner_hint,
            receiver_type,
            m_name,
            ext_base_short,
            index,
            seen_sites,
            call_expr_by_site,
            sites_by_family,
        )
        excluded_counter[0] += 1


def _c3_merge_checked(
    sequences: list[list[str]],
) -> tuple[tuple[str, ...] | None, tuple[str, ...]]:
    """Standard C3 linearization merge; returns `(mro, ())` or `(None, stuck_heads)`."""

    result: list[str] = []
    seqs = [list(s) for s in sequences if s]
    while seqs:
        chosen: str | None = None
        for seq in seqs:
            candidate = seq[0]
            if all(candidate not in other[1:] for other in seqs):
                chosen = candidate
                break
        if not chosen:
            stuck = tuple(dict.fromkeys(seq[0] for seq in seqs))
            return None, stuck
        result.append(chosen)
        next_seqs: list[list[str]] = []
        for seq in seqs:
            if seq[0] == chosen:
                tail = seq[1:]
                if tail:
                    next_seqs.append(tail)
            else:
                next_seqs.append(seq)
        seqs = next_seqs
    return tuple(result), ()


def _tarjan_sccs(
    nodes: Sequence[str],
    edges: Mapping[str, Iterable[str]],
) -> list[tuple[str, ...]]:
    """Compute strongly connected components in reverse topological order (leaves first)."""

    index_counter = 0
    indices: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    stack: list[str] = []
    on_stack: set[str] = set()
    sccs: list[tuple[str, ...]] = []
    node_set = set(nodes)

    def _strongconnect(v: str) -> None:
        nonlocal index_counter
        indices[v] = index_counter
        lowlink[v] = index_counter
        index_counter += 1
        stack.append(v)
        on_stack.add(v)

        for w in sorted(set(edges.get(v, ())) & node_set):
            if w not in indices:
                _strongconnect(w)
                lowlink[v] = min(lowlink[v], lowlink[w])
            elif w in on_stack:
                lowlink[v] = min(lowlink[v], indices[w])

        if lowlink[v] == indices[v]:
            comp: list[str] = []
            while True:
                w = stack.pop()
                on_stack.remove(w)
                comp.append(w)
                if w == v:
                    break
            sccs.append(tuple(sorted(comp)))

    for node in sorted(nodes):
        if node not in indices:
            _strongconnect(node)
    return sccs


@dataclass(frozen=True)
class _QueryIndexScope:
    """Shared scope fields of a captured query index and its frozen reader identity."""

    root: Path
    include_tests: bool


_STDLIB_NO_INIT_BASES: frozenset[str] = frozenset(
    {"builtins.object", "object", "abc.ABC", "ABC", "typing.Generic", "Generic"}
)
_DATACLASS_FIELD_PREFIXES: tuple[str, ...] = (
    "default=",
    "default_factory=",
    "init=",
    "repr=",
    "hash=",
    "compare=",
    "metadata=",
    "kw_only=",
    "doc=",
)


def _dataclass_field_init_spec(default_summary: str) -> tuple[bool, bool, bool | None]:
    """Return `(in_init, has_default, kw_only_override)` from a recorded field default summary."""
    if not default_summary or default_summary == "field(...)":
        return (True, False, None)
    if default_summary.startswith(_DATACLASS_FIELD_PREFIXES):
        in_init = "init=False" not in default_summary
        has_default = ("default=" in default_summary) or ("default_factory=" in default_summary)
        kw_only_override: bool | None = (
            True
            if "kw_only=True" in default_summary
            else (False if "kw_only=False" in default_summary else None)
        )
        return (in_init, has_default, kw_only_override)
    return (True, True, None)


@dataclass(frozen=True)
class DataclassInitSignature:
    """Effective generated `__init__` parameter contract for an indexed dataclass."""

    owner_fqn: str
    accepted_keywords: frozenset[str]
    required_params: tuple[tuple[str, bool, int | None], ...]

    def unsatisfied_required(
        self,
        required: Sequence[tuple[str, bool, int | None]],
        keywords: frozenset[str],
        positional_count: int,
    ) -> tuple[str, ...]:
        """Required parameter names not satisfied by `keywords` or `positional_count`."""
        return tuple(
            param_name
            for param_name, _is_kw_only, pos_index in required
            if param_name not in keywords
            and not (pos_index is not None and pos_index < positional_count)
        )


@dataclass(frozen=True)
class QueryIndexIdentity(_QueryIndexScope):
    """Compact digest of every recorded module and reader shard of one query index."""

    modules_digest: str
    readers_digest: str


@dataclass(frozen=True)
class QueryRetentionPolicy:
    """Select which summary and record payloads to retain for unchanged modules."""

    full_paths: frozenset[str]
    deleted_member_names: frozenset[str] = frozenset()
    removed_keywords: frozenset[str] = frozenset()

    def retain_bound(
        self,
        record: QueryModuleRecord,
        summary: ModuleSummary,
    ) -> tuple[QueryModuleRecord, ModuleSummary]:
        if record.source_path in self.full_paths:
            return record, summary
        write_labels = _admitted_access_labels((WriteAccess,))
        deleted_names = self.deleted_member_names
        if deleted_names:
            kept_accesses = tuple(
                site
                for site in summary.field_accesses
                if site[3] in write_labels or site[0] in deleted_names
            )
        else:
            kept_accesses = tuple(
                site for site in summary.field_accesses if site[3] in write_labels
            )
        trimmed_summary = replace(
            summary,
            source_text=QuerySourceText.digest_only(summary.source_text.digest),
            references=(),
            field_accesses=kept_accesses,
            call_sites=(),
        )
        keep_shapes = bool(
            self.removed_keywords
            and not record.call_keyword_names.isdisjoint(self.removed_keywords)
        )
        if keep_shapes or not record.call_shapes:
            return record, trimmed_summary
        return replace(record, call_shapes=()), trimmed_summary


@dataclass(frozen=True)
class RepositoryQueryIndex(_QueryIndexScope):
    """Incrementally cached static repository index backing all `nra query` verbs."""

    modules: tuple[QueryModuleRecord, ...]
    cache_hit_count: int
    parsed_count: int
    load_seconds: float
    _summaries: Mapping[str, ModuleSummary]
    _summary_authority: _ModuleSummaries
    _source_bases: tuple[Path, ...] = ()
    skipped_foreign_syntax: tuple[ForeignSyntaxSkip, ...] = ()
    _precomputed_identity: QueryIndexIdentity | None = None

    def without_tests(self) -> RepositoryQueryIndex:
        """Return a production-only view of this index without reloading summaries."""
        if not self.include_tests:
            return self
        prod_modules = tuple(
            mod
            for mod in self.modules
            if not PythonSourcePathPolicy.is_test_path(Path(mod.source_path))
        )
        prod_paths = frozenset(mod.source_path for mod in prod_modules)
        prod_summaries = {
            path: summary
            for path, summary in self._summaries.items()
            if path in prod_paths
        }
        return replace(
            self,
            include_tests=False,
            modules=prod_modules,
            load_seconds=0.0,
            _summaries=prod_summaries,
        )

    def sources_digest(self) -> str:
        """Content digest over every indexed module's path and source digest."""
        hasher = hashlib.blake2s(digest_size=16)
        for mod in self.modules:
            summary = self._summaries.get(mod.source_path)
            digest_text = summary.source_text.digest if summary is not None else ""
            hasher.update(self.relpath(mod.source_path).encode("utf-8"))
            hasher.update(b"\0")
            hasher.update(digest_text.encode("utf-8"))
            hasher.update(b"\n")
        return hasher.hexdigest()

    def _module_source_digest(self, source_path: str) -> str:
        summary = self._summaries.get(source_path)
        return summary.source_text.digest if summary is not None else ""

    @staticmethod
    def _cached_shard_digest(
        tag: str,
        path_key: str,
        source_digest: str,
        payload: object,
    ) -> bytes:
        if source_digest and ResidentRepoStore.is_enabled():
            cached = ResidentRepoStore.get_query_shard_digest(tag, path_key, source_digest)
            if cached is not None:
                return cached
        digest = hashlib.blake2s(
            pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL),
            digest_size=16,
        ).digest()
        if source_digest and ResidentRepoStore.is_enabled():
            ResidentRepoStore.put_query_shard_digest(tag, path_key, source_digest, digest)
        return digest

    def captured_identity(self) -> QueryIndexIdentity:
        """Digest recorded module records and all reader shards without pinning them in memory."""
        if self._precomputed_identity is not None:
            return self._precomputed_identity
        modules_hasher = hashlib.blake2s(digest_size=16)
        for mod_record in self.modules:
            src_digest = self._module_source_digest(mod_record.source_path)
            modules_hasher.update(
                self._cached_shard_digest(
                    "mod", mod_record.source_path, src_digest, mod_record
                )
            )
        readers_hasher = hashlib.blake2s(digest_size=16)
        for tag, mapping in (
            ("refs", self.references_by_path),
            ("fields", self.field_accesses_by_path),
            ("calls", self.call_sites_by_path),
        ):
            readers_hasher.update(tag.encode("ascii"))
            for path_key, entries in mapping.items():
                readers_hasher.update(path_key.encode("utf-8"))
                readers_hasher.update(b"\0")
                src_digest = self._module_source_digest(path_key)
                readers_hasher.update(
                    self._cached_shard_digest(tag, path_key, src_digest, entries)
                )
        return QueryIndexIdentity(
            root=self.root,
            include_tests=self.include_tests,
            modules_digest=modules_hasher.hexdigest(),
            readers_digest=readers_hasher.hexdigest(),
        )

    @staticmethod
    def _semantic_module_payload(
        mod_record: QueryModuleRecord,
        rel_path: str,
    ) -> tuple[object, ...]:
        """Semantic module summary payload excluding volatile filesystem `mtime_ns`/`byte_size`."""
        return (
            mod_record.import_name,
            rel_path,
            mod_record.classes,
            mod_record.symbols,
            mod_record.type_aliases,
            mod_record.marker_classes,
            mod_record.rosters,
            mod_record.func_return_types,
            mod_record.param_signatures,
            mod_record.signatures,
            mod_record.constructions,
            mod_record.receiver_constructions,
            mod_record.super_calls,
        )

    @staticmethod
    def _dto_module_payload(
        mod_record: QueryModuleRecord,
        rel_path: str,
    ) -> tuple[object, ...]:
        return (
            mod_record.import_name,
            rel_path,
            tuple(
                (
                    cls.fqn,
                    cls.line_span[1] - cls.line_span[0],
                    cls.raw_bases,
                    cls.resolved_bases,
                    cls.dataclass_flags,
                    cls.dataclass_fields,
                    cls.member_types,
                    tuple((m[0], m[1]) for m in cls.members),
                )
                for cls in mod_record.classes
            ),
        )

    @staticmethod
    def _class_hierarchy_payload(
        mod_record: QueryModuleRecord,
        rel_path: str,
    ) -> tuple[object, ...]:
        return (
            mod_record.import_name,
            rel_path,
            tuple(
                (cls.fqn, cls.raw_bases, cls.resolved_bases)
                for cls in mod_record.classes
            ),
        )

    def dto_digest(self) -> str:
        """Content digest over DTO class shapes (bases, dataclass fields, member types, lines)."""
        hasher = hashlib.blake2s(digest_size=16)
        for mod_record in self.modules:
            src_digest = self._module_source_digest(mod_record.source_path)
            hasher.update(
                self._cached_shard_digest(
                    "hdto",
                    mod_record.source_path,
                    src_digest,
                    self._dto_module_payload(mod_record, self.relpath(mod_record.source_path)),
                )
            )
        return hasher.hexdigest()

    def class_hierarchy_digest(self) -> str:
        """Content digest over every indexed class's FQN and declared/resolved bases."""
        hasher = hashlib.blake2s(digest_size=16)
        for mod_record in self.modules:
            src_digest = self._module_source_digest(mod_record.source_path)
            hasher.update(
                self._cached_shard_digest(
                    "hhier",
                    mod_record.source_path,
                    src_digest,
                    self._class_hierarchy_payload(mod_record, self.relpath(mod_record.source_path)),
                )
            )
        return hasher.hexdigest()

    def classes_digest(self) -> str:
        """Content digest over every indexed module's semantic class/symbol record."""
        hasher = hashlib.blake2s(digest_size=16)
        for mod_record in self.modules:
            src_digest = self._module_source_digest(mod_record.source_path)
            hasher.update(
                self._cached_shard_digest(
                    "hmod",
                    mod_record.source_path,
                    src_digest,
                    self._semantic_module_payload(mod_record, self.relpath(mod_record.source_path)),
                )
            )
        return hasher.hexdigest()

    @staticmethod
    def _class_members_module_payload(
        mod_record: QueryModuleRecord,
        rel_path: str,
    ) -> tuple[object, ...]:
        """Line-shift-invariant class & member payload for shared-member clustering."""
        return (
            mod_record.import_name,
            rel_path,
            tuple(
                (
                    cls.fqn,
                    cls.short_name,
                    cls.line_span[1] - cls.line_span[0],
                    cls.raw_bases,
                    cls.resolved_bases,
                    cls.dataclass_flags,
                    cls.is_nominal_family,
                    cls.is_abstract,
                    tuple((m[0], m[1], m[3], m[4], m[5]) for m in cls.members),
                    cls.dataclass_fields,
                    cls.dataclass_init_enabled,
                    cls.dataclass_init_vars,
                    cls.dataclass_class_vars,
                    cls.family_key_spec,
                    tuple((df[0], df[2]) for df in cls.default_factories),
                    cls.enum_member_values,
                    cls.member_types,
                    cls.subclass_hook_computes,
                    cls.method_digests,
                    tuple((f[0], f[1], f[3]) for f in cls.instance_fields),
                )
                for cls in mod_record.classes
            ),
        )

    def class_members_digest(self) -> str:
        """Line-shift-invariant content digest over indexed class hierarchies and members."""
        hasher = hashlib.blake2s(digest_size=16)
        for mod_record in self.modules:
            src_digest = self._module_source_digest(mod_record.source_path)
            hasher.update(
                self._cached_shard_digest(
                    "hcmem",
                    mod_record.source_path,
                    src_digest,
                    self._class_members_module_payload(mod_record, self.relpath(mod_record.source_path)),
                )
            )
        return hasher.hexdigest()

    def structure_digest(self) -> str:
        """Content digest over semantic module records plus refs/fields/call_sites shards."""
        hasher = hashlib.blake2s(digest_size=16)
        hasher.update(self.classes_digest().encode("ascii"))
        hasher.update(b"|")
        hasher.update(self.captured_identity().readers_digest.encode("ascii"))
        return hasher.hexdigest()

    def state_shape_digest(self) -> str:
        """Content digest over class hierarchy, `self.` field accesses, and nonlocal-bearing sources."""
        hasher = hashlib.blake2s(digest_size=16)
        fields_by_path = self.field_accesses_by_path
        summaries = self._summaries
        for mod_record in self.modules:
            path_key = mod_record.source_path
            summary = summaries.get(path_key)
            src_digest = summary.source_text.digest if summary is not None else ""
            hasher.update(
                self._cached_shard_digest(
                    "hhier",
                    path_key,
                    src_digest,
                    self._class_hierarchy_payload(mod_record, self.relpath(mod_record.source_path)),
                )
            )
            field_entries = fields_by_path.get(path_key)
            if field_entries is not None:
                self_sites = tuple(
                    (site[0], site[2], site[3], site[4], site[5], site[6], site[7])
                    for site in field_entries
                    if site[4] == "self"
                )
                if self_sites:
                    hasher.update(
                        self._cached_shard_digest("sfields", path_key, src_digest, self_sites)
                    )
            if summary is not None and "nonlocal " in summary.source_text.text:
                hasher.update(b"nl:")
                hasher.update(src_digest.encode("utf-8"))
        return hasher.hexdigest()

    @staticmethod
    def vendored_import_bases(root: Path) -> tuple[Path, ...]:
        """The import roots of the source trees `root` vendors (git submodules, `uv` path
        sources): their modules are the repository's own, named from their own root
        (`external/arraypipe/src/arraypipe/x.py` is `arraypipe.x`), though the root's git
        listing never shows a submodule's files."""

        if not root.is_dir():
            return ()
        own = {root, root / "src"}
        bases = [base for base in DeclaredRoot.source_bases(root) if base not in own]
        return tuple(base for base in bases if base / "src" not in bases)

    @property
    def coverage(self) -> str:
        """The trees this index read, so a zero answer says where it looked."""

        vendored = [self.relpath(str(base)) for base in self._source_bases]
        return f"{self.root}" + (f" + vendored {', '.join(vendored)}" if vendored else "")

    @contextlib.contextmanager
    def at_revision(self, revision: str) -> Iterator[RepositoryQueryIndex]:
        """This root's index as of git `revision`, built from an exported copy of that tree.

        The copy lives until the context exits, so verbs that read source text from the
        index's paths keep working on it."""

        def git(*args: str) -> str:
            return subprocess.run(
                ("git", "-C", str(self.root), *args),
                capture_output=True, text=True, check=True, stdin=subprocess.DEVNULL,
            ).stdout.strip()

        prefix = git("rev-parse", "--show-prefix")
        with tempfile.TemporaryDirectory(prefix="nra-query-base-") as export_dir:
            archive = subprocess.run(
                ("git", "-C", str(self.root), "archive", revision, "--", prefix or "."),
                capture_output=True, check=True, stdin=subprocess.DEVNULL,
            )
            subprocess.run(
                ("tar", "-x", "-C", export_dir), input=archive.stdout, check=True
            )
            yield type(self).load(
                Path(export_dir) / prefix, include_tests=self.include_tests, use_cache=False
            )

    @classmethod
    def load(
        cls,
        root: Path,
        *,
        include_tests: bool = False,
        use_cache: bool = True,
        cache_dir: Path | None = None,
        parsed_modules: Sequence[ParsedModule] = (),
        parsed_source_type: type[_CapturedSourceTextBase] = _CapturedQuerySource,
        complete_parsed_modules: bool = False,
        retention: QueryRetentionPolicy | None = None,
    ) -> RepositoryQueryIndex:
        """Read the live root; supplied ASTs replace their disk readers before compilation."""
        t0 = time.perf_counter()
        resolved_root = SourceRoot.admit(root).resolved_root
        CliProgress.phase(f"Loading sources and cache: {resolved_root}")
        summaries = cls._summary_store(use_cache, cache_dir)
        stamps = summaries.root_stamps(resolved_root, include_tests)
        stamps_before = dict(stamps.sources)
        bases = () if complete_parsed_modules else cls.vendored_import_bases(resolved_root)
        policy = PythonSourcePathPolicy(include_tests=include_tests)
        import_roots = {
            path: base
            for base in bases
            for path in PythonSourcePathDiscovery(base, source_policy=policy).paths()
        }
        discovered_paths = (
            ()
            if complete_parsed_modules
            else (
                *PythonSourcePathDiscovery(resolved_root, source_policy=policy).paths(),
                *import_roots,
            )
        )
        import_root = resolved_root.parent if resolved_root.is_file() else resolved_root
        sources: dict[str, _QuerySource] = {}
        source: _QuerySource
        overlaid_by_path: dict[str, ParsedModule] = {}
        for module in parsed_modules:
            overlaid_by_path[module.path.as_posix()] = module
            overlaid_by_path[module.resolved_file_path] = module
        with suspend_cyclic_gc():
            resolved_import_roots: dict[tuple[Path, Path], Path] = {}
            for path in discovered_paths:
                overlaid = overlaid_by_path.get(str(path))
                if overlaid is not None:
                    source = parsed_source_type(overlaid)
                else:
                    base_root = import_roots.get(path, import_root)
                    dir_key = (path.parent, base_root)
                    resolved_root_dir = resolved_import_roots.get(dir_key)
                    if resolved_root_dir is None:
                        resolved_root_dir = PythonModulePathIdentity.import_root(path, base_root)
                        resolved_import_roots[dir_key] = resolved_root_dir
                    source = _DiskQuerySource(
                        PythonModulePathIdentity.from_import_root(path, resolved_root_dir),
                        stamps,
                    )
                sources[source.source_path] = source
            for module in parsed_modules:
                source = parsed_source_type(module)
                if source.source_path not in sources:
                    sources[source.source_path] = source
            roots = frozenset(source.identity.import_name.split(".", 1)[0] for source in sources.values())
            index = cls._from_sources(
                resolved_root, tuple(sources.values()), roots, summaries,
                include_tests=include_tests, started=t0, source_bases=bases,
                retention=retention,
            )
            stamps.sources = {path: stamp for path, stamp in stamps.sources.items() if path in sources}
            if stamps.sources != stamps_before:
                summaries.save_root_stamps(resolved_root, include_tests, stamps)
            return index

    @classmethod
    def from_inputs(
        cls,
        root: Path,
        *,
        include_tests: bool = False,
        use_cache: bool = True,
        cache_dir: Path | None = None,
        parsed_modules: Sequence[ParsedModule] = (),
        parsed_source_type: type[_CapturedSourceTextBase] = _CapturedQuerySource,
        complete_parsed_modules: bool = False,
        retention: QueryRetentionPolicy | None = None,
    ) -> RepositoryQueryIndex:
        """Use the active source authority, never live-discover over a retained corpus."""
        def captured(
            modules: tuple[SourceModule, ...], bases: tuple[Path, ...]
        ) -> RepositoryQueryIndex:
            return cls.from_reader_snapshot(
                PythonModuleInputs.current().normalized_path(root), modules,
                include_tests=include_tests, use_cache=use_cache, cache_dir=cache_dir,
                source_bases=bases, overlay_modules=parsed_modules,
                overlay_source_type=parsed_source_type,
                retention=retention,
            )

        return PythonModuleInputs.current().query_reader(
            root, PythonSourcePathPolicy(include_tests=include_tests),
            lambda: cls.load(
                root, include_tests=include_tests, use_cache=use_cache,
                cache_dir=cache_dir, parsed_modules=parsed_modules,
                parsed_source_type=parsed_source_type,
                complete_parsed_modules=complete_parsed_modules,
                retention=retention,
            ),
            captured,
        )

    @staticmethod
    def _summary_store(use_cache: bool, cache_dir: Path | None) -> _ModuleSummaries:
        if use_cache:
            return _CachedModuleSummaries(
                cache_dir if cache_dir is not None else default_query_index_cache_dir()
            )
        return _ModuleSummaries()

    @classmethod
    def from_reader_snapshot(
        cls,
        root: Path,
        modules: Sequence[SourceModule | ParsedModule],
        *,
        include_tests: bool = False,
        use_cache: bool = True,
        cache_dir: Path | None = None,
        source_bases: tuple[Path, ...] = (),
        overlay_modules: Sequence[ParsedModule] = (),
        overlay_source_type: type[_CapturedSourceTextBase] = _CapturedQuerySource,
        retention: QueryRetentionPolicy | None = None,
    ) -> RepositoryQueryIndex:
        """Compile the COMPLETE captured reader domain in one pass, without source filesystem access.

        The capture owner supplies already-absolute logical identities, the full
        filtered primary/context roster, and its known vendored source bases.
        Overlay modules replace matching paths in place and append new paths in
        overlay order before the single compilation pass. Primary module namespaces
        shadow declared vendored copies; non-vendored context modules remain readers,
        including tests whose import names match tests in another root.
        """
        started = time.perf_counter()
        if not root.is_absolute():
            raise ValueError(f"Captured root identity must be absolute: {root}")
        sources: dict[str, _QuerySource] = {}
        source: _QuerySource
        for module in modules:
            source = CapturedSourceQuerySource(module)
            sources[source.source_path] = source
        for module in overlay_modules:
            source = overlay_source_type(module)
            sources[source.source_path] = source
        admitted = tuple(sources.values())
        roots = frozenset(source.identity.import_name.split(".", 1)[0] for source in admitted)
        return cls._from_sources(
            root, admitted, roots, cls._summary_store(use_cache, cache_dir),
            include_tests=include_tests, started=started, source_bases=source_bases,
            retention=retention,
        )

    @staticmethod
    def _primary_namespace_sources(
        root: Path,
        sources: Sequence[_QuerySource],
        source_bases: tuple[Path, ...],
    ) -> tuple[_QuerySource, ...]:
        """Shadow only declared dependency copies, never independent consumer readers."""
        vendored_roots = frozenset(source_bases)
        nested_vendored_roots = frozenset(
            base for base in vendored_roots if root in base.parents
        )
        vendored_paths: set[str] = set()
        owned_names: set[str] = set()
        for source in sources:
            path = Path(source.source_path)
            ancestors = (path, *path.parents)
            if root in ancestors and nested_vendored_roots.isdisjoint(ancestors):
                owned_names.add(source.identity.import_name)
            elif not vendored_roots.isdisjoint(ancestors):
                vendored_paths.add(source.source_path)
        admitted = tuple(
            source
            for source in sources
            if source.source_path not in vendored_paths
            or source.identity.import_name not in owned_names
        )
        shadowed_count = len(sources) - len(admitted)
        if shadowed_count:
            CliProgress.phase(
                f"Primary module sources shadow {shadowed_count} vendored copies"
            )
        return admitted

    @classmethod
    def _from_sources(
        cls, root: Path, sources: Sequence[_QuerySource], roots: frozenset[str],
        summaries: _ModuleSummaries, *, include_tests: bool, started: float,
        source_bases: tuple[Path, ...],
        retention: QueryRetentionPolicy | None = None,
    ) -> RepositoryQueryIndex:
        hits_before = summaries.hit_count
        parsed_before = summaries.parsed_count
        admitted_sources = cls._primary_namespace_sources(root, sources, source_bases)
        CliProgress.phase(f"Checking summary cache: {len(admitted_sources)} modules")
        with suspend_cyclic_gc():
            bound_records: list[QueryModuleRecord] = []
            bound_summaries: dict[str, ModuleSummary] = {}
            pending_pairs: list[tuple[_QuerySource, ModuleSummaryPreparation]] = []
            pre_mod: list[bytes] = []
            pre_refs: dict[str, bytes] = {}
            pre_fields: dict[str, bytes] = {}
            pre_calls: dict[str, bytes] = {}

            def _bind_and_retain(summary: ModuleSummary, source: _QuerySource) -> None:
                item = source.bind(summary)
                record = item.record
                bound_summary = item.summary
                if retention is not None:
                    path_key = record.source_path
                    src_digest = bound_summary.source_text.digest
                    pre_mod.append(
                        cls._cached_shard_digest("mod", path_key, src_digest, record)
                    )
                    pre_refs[path_key] = cls._cached_shard_digest(
                        "refs", path_key, src_digest, bound_summary.references
                    )
                    pre_fields[path_key] = cls._cached_shard_digest(
                        "fields", path_key, src_digest, bound_summary.field_accesses
                    )
                    pre_calls[path_key] = cls._cached_shard_digest(
                        "calls", path_key, src_digest, bound_summary.call_sites
                    )
                    record, bound_summary = retention.retain_bound(record, bound_summary)
                bound_records.append(record)
                bound_summaries[record.source_path] = bound_summary

            for source, preparation in summaries.iter_prepared(admitted_sources, roots):
                if preparation.pending():
                    pending_pairs.append((source, preparation))
                    continue
                summaries.hit_count += 1

                def _deliver_hit(summary: ModuleSummary, _source: _QuerySource = source) -> None:
                    _bind_and_retain(summary, _source)

                preparation.deliver_to({}, _deliver_hit)
            summaries.report_reads()
            if pending_pairs:
                compiled_map, skipped = summaries.complete_with_skips(
                    tuple(prep for _, prep in pending_pairs)
                )
                if len(admitted_sources) == 1 and skipped:
                    raise ValueError(
                        f"Cannot parse {skipped[0].format_notice()} as Python 3 syntax; "
                        "pass --root <owned_file_or_dir> to scope to valid Python 3 sources"
                    )
                for source, preparation in pending_pairs:
                    def _deliver_pending(
                        summary: ModuleSummary, _source: _QuerySource = source
                    ) -> None:
                        _bind_and_retain(summary, _source)

                    preparation.deliver_to(compiled_map, _deliver_pending)
                del compiled_map
            else:
                skipped = ()
            del pending_pairs
            precomputed_identity: QueryIndexIdentity | None = None
            if retention is not None:
                modules_hasher = hashlib.blake2s(digest_size=16)
                for digest_bytes in pre_mod:
                    modules_hasher.update(digest_bytes)
                readers_hasher = hashlib.blake2s(digest_size=16)
                for tag, shard_map in (("refs", pre_refs), ("fields", pre_fields), ("calls", pre_calls)):
                    readers_hasher.update(tag.encode("ascii"))
                    for path_key, digest_bytes in shard_map.items():
                        readers_hasher.update(path_key.encode("utf-8"))
                        readers_hasher.update(b"\0")
                        readers_hasher.update(digest_bytes)
                precomputed_identity = QueryIndexIdentity(
                    root=root,
                    include_tests=include_tests,
                    modules_digest=modules_hasher.hexdigest(),
                    readers_digest=readers_hasher.hexdigest(),
                )
            return cls(
                root=root,
                modules=tuple(bound_records),
                cache_hit_count=summaries.hit_count - hits_before,
                parsed_count=summaries.parsed_count - parsed_before,
                load_seconds=time.perf_counter() - started,
                include_tests=include_tests,
                _summaries=bound_summaries,
                _summary_authority=summaries,
                _source_bases=source_bases,
                skipped_foreign_syntax=skipped,
                _precomputed_identity=precomputed_identity,
            )

    def with_parsed_modules(
        self,
        modules: Sequence[ParsedModule],
        *,
        deleted_paths: frozenset[str] = frozenset(),
    ) -> RepositoryQueryIndex:
        """Overlay captures; reclassify EVERY reader if the namespace changes.

        Existing readers retain positioned syntax certificates, so even a context
        change cannot send this projection back to live source files.
        """
        started = time.perf_counter()
        sources: dict[str, _QuerySource] = {
            record.source_path: _RecordedQuerySource(record, self._summaries[record.source_path])
            for record in self.modules
            if record.source_path not in deleted_paths
        }
        for module in modules:
            source = _CapturedQuerySource(module)
            if source.source_path in deleted_paths:
                continue
            sources[source.source_path] = source
        roots = frozenset(source.identity.import_name.split(".", 1)[0] for source in sources.values())
        return type(self)._from_sources(
            self.root, tuple(sources.values()), roots, self._summary_authority,
            include_tests=self.include_tests, started=started, source_bases=self._source_bases,
        )

    @cached_property
    def references_by_path(self) -> Mapping[str, tuple[ReferenceSiteTuple, ...]]:
        return {path: summary.references for path, summary in self._summaries.items()}

    @cached_property
    def field_accesses_by_path(self) -> Mapping[str, tuple[FieldAccessTuple, ...]]:
        return {path: summary.field_accesses for path, summary in self._summaries.items()}

    @cached_property
    def _func_return_type_map(self) -> dict[str, tuple[str, str]]:
        out: dict[str, tuple[str, str]] = {}
        for mod in self.modules:
            prefix = f"{mod.import_name}."
            for name, val_t, elem_t in mod.func_return_types:
                out[f"{prefix}{name}"] = (val_t, elem_t)
        return out

    @cached_property
    def _declared_class_member_types_memo(self) -> dict[str, Mapping[str, tuple[str, str]]]:
        return {}

    @cached_property
    def _class_member_types_memo(self) -> dict[str, Mapping[str, tuple[str, str]]]:
        return {}

    @cached_property
    def _has_member_bindings(self) -> bool:
        return any(mod.member_bindings for mod in self.modules)

    @cached_property
    def _own_member_types_memo(self) -> dict[str, tuple[tuple[str, str, str], ...]]:
        return {}

    @cached_property
    def _receiver_chain_memo(self) -> dict[str, str]:
        return {}

    def _own_member_types(self, cls_fqn: str) -> tuple[tuple[str, str, str], ...]:
        memo = self._own_member_types_memo
        cached = memo.get(cls_fqn)
        if cached is not None:
            return cached
        anc_cls = self.classes_by_fqn.get(cls_fqn)
        if anc_cls is None or not anc_cls.member_types:
            memo[cls_fqn] = ()
            return ()
        class_body = {member[0] for member in anc_cls.members if not member[5]}
        resolved = tuple(
            (
                member_name,
                self.descriptor_value_type(val_t) if member_name in class_body else val_t,
                elem_t,
            )
            for member_name, val_t, elem_t in anc_cls.member_types
        )
        memo[cls_fqn] = resolved
        return resolved

    def _declared_class_member_types(self, cls_fqn: str) -> Mapping[str, tuple[str, str]]:
        """MRO-resolved declared `{member_name: (value_type_fqn, elem_type_fqn)}` for `cls_fqn`."""

        memo = self._declared_class_member_types_memo
        cached = memo.get(cls_fqn)
        if cached is not None:
            return cached
        merged: dict[str, tuple[str, str]] = {}
        memo[cls_fqn] = merged
        for anc_fqn in reversed(self.c3_mro(cls_fqn)):
            for member_name, val_t, elem_t in self._own_member_types(anc_fqn):
                bound_val = cls_fqn if val_t == SELF_TYPE_SENTINEL else val_t
                bound_elem = cls_fqn if elem_t == SELF_TYPE_SENTINEL else elem_t
                prev_val, prev_elem = merged.get(member_name, ("", ""))
                merged[member_name] = (bound_val or prev_val, bound_elem or prev_elem)
        return merged

    def class_member_types(self, cls_fqn: str) -> Mapping[str, tuple[str, str]]:
        """MRO-resolved `{member_name: (value_type_fqn, elem_type_fqn)}` for `cls_fqn`,
        combining declared annotations/assignments with inferred runtime-receiver bindings."""

        memo = self._class_member_types_memo
        cached = memo.get(cls_fqn)
        if cached is not None:
            return cached
        declared = self._declared_class_member_types(cls_fqn)
        if not self._has_member_bindings:
            memo[cls_fqn] = declared
            return declared
        inferred_by_cls = self.inferred_member_types
        if not inferred_by_cls:
            memo[cls_fqn] = declared
            return declared
        merged: dict[str, tuple[str, str]] = dict(declared)
        for anc_fqn in reversed(self.c3_mro(cls_fqn)):
            anc_inferred = inferred_by_cls.get(anc_fqn)
            if not anc_inferred:
                continue
            for member_name, val_t in anc_inferred.items():
                bound_val = cls_fqn if val_t == SELF_TYPE_SENTINEL else val_t
                prev_val, prev_elem = merged.get(member_name, ("", ""))
                if not prev_val and bound_val:
                    merged[member_name] = (bound_val, prev_elem)
        memo[cls_fqn] = merged
        return merged

    def descriptor_value_type(self, cls_fqn: str) -> str:
        """What reading a class-body attribute holding a `cls_fqn` yields: the return annotation
        of the class's `__get__` when it is a descriptor (`_SubPath.__get__ -> Path` makes
        `PipelineLayout.stage2_receipt.name` a `Path` read), else `cls_fqn` itself."""

        if cls_fqn not in self.classes_by_fqn:
            return cls_fqn
        bound, _elem = self._declared_class_member_types(cls_fqn).get("__get__", ("", ""))
        return bound or cls_fqn

    @cached_property
    def _param_signatures(self) -> dict[str, tuple[tuple[str, ...], int, int, frozenset[str]]]:
        return {
            func_fqn: (positional, via_instance, via_class, frozenset(untyped))
            for mod in self.modules
            for func_fqn, positional, via_instance, via_class, untyped in mod.param_signatures
        }

    def _callable_members(self, cls_fqn: str) -> frozenset[str]:
        """Methods `cls_fqn` reaches through its MRO: reading one names a callable."""
        memo = self._callable_members_memo
        found = memo.get(cls_fqn)
        if found is None:
            found = frozenset(
                item[0]
                for ancestor in self.c3_mro(cls_fqn)
                if (anc_cls := self.classes_by_fqn.get(ancestor)) is not None
                for item in anc_cls.members
                if item[1] in _CALLABLE_MEMBER_KINDS
            )
            memo[cls_fqn] = found
        return found

    @cached_property
    def _callable_members_memo(self) -> dict[str, frozenset[str]]:
        return {}

    def method_owner(
        self, cls_fqn: str, member_name: str, *, skip_self: bool = False
    ) -> tuple[QueryClassRecord, ClassMemberTuple] | None:
        """The first class in `cls_fqn`'s MRO (after itself with `skip_self`) declaring
        `member_name`, with that member."""

        mro = self.c3_mro(cls_fqn)
        for anc_fqn in mro[1:] if skip_self else mro:
            anc = self.classes_by_fqn.get(anc_fqn)
            if anc is None:
                continue
            for member in anc.members:
                if member[0] == member_name:
                    return anc, member
        return None

    def enclosing_class(self, scope: str) -> str:
        """The innermost indexed class enclosing `scope`, or '' for module functions."""

        if scope in self.classes_by_fqn:
            return scope
        parts = scope.split(".")
        for end in range(len(parts) - 1, 0, -1):
            cand = ".".join(parts[:end])
            if cand in self.classes_by_fqn:
                return cand
        return ""

    def _declaring_method(self, cls_fqn: str, member: str) -> str:
        found = self.method_owner(cls_fqn, member)
        return f"{found[0].fqn}.{member}" if found else ""

    @cached_property
    def _dataclass_init_signature_cache(self) -> dict[str, DataclassInitSignature | None]:
        return {}

    def dataclass_init_signature(self, cls_fqn: str) -> DataclassInitSignature | None:
        """Effective generated dataclass `__init__` signature for `cls_fqn`, or `None` when
        an explicit `__init__`/`__new__`, custom metaclass, or unindexed base governs construction."""
        cache = self._dataclass_init_signature_cache
        if cls_fqn in cache:
            return cache[cls_fqn]
        result = self._compute_dataclass_init_signature(cls_fqn)
        cache[cls_fqn] = result
        return result

    def _compute_dataclass_init_signature(self, cls_fqn: str) -> DataclassInitSignature | None:
        mro = self.c3_mro(cls_fqn)
        if not mro:
            return None
        dc_owner: QueryClassRecord | None = None
        for anc_fqn in mro:
            if anc_fqn in _STDLIB_NO_INIT_BASES:
                continue
            anc = self.classes_by_fqn.get(anc_fqn)
            if anc is None:
                return None
            if any("metaclass=" in base and "ABCMeta" not in base for base in anc.raw_bases):
                return None
            if any(member[0] == "__init__" and member[5] for member in anc.members):
                return None
            if anc.dataclass_flags[0] and anc.dataclass_init_enabled:
                dc_owner = anc
                break
            if any(member[0] == "__new__" and member[5] for member in anc.members):
                return None
        if dc_owner is None:
            return None
        owner_mro = self.c3_mro(dc_owner.fqn)
        for anc_fqn in owner_mro:
            if anc_fqn in _STDLIB_NO_INIT_BASES:
                continue
            anc = self.classes_by_fqn.get(anc_fqn)
            if anc is None:
                return None
            if any("metaclass=" in base and "ABCMeta" not in base for base in anc.raw_bases):
                return None
        fields: dict[str, tuple[bool, bool, bool]] = {}
        init_vars: set[str] = set()
        for base_fqn in reversed(owner_mro):
            base = self.classes_by_fqn.get(base_fqn)
            if base is None or not base.dataclass_flags[0]:
                continue
            class_kw_only = base.dataclass_flags[2]
            seen_kw_only = False
            for field_name, ann_str, default_summary in base.dataclass_fields:
                if ann_str.rsplit(".", 1)[-1] == "KW_ONLY":
                    seen_kw_only = True
                    continue
                in_init, has_default, kw_only_override = _dataclass_field_init_spec(default_summary)
                is_kw_only = (
                    kw_only_override
                    if kw_only_override is not None
                    else (class_kw_only or seen_kw_only)
                )
                fields[field_name] = (in_init, has_default, is_kw_only)
            for class_var_name in base.dataclass_class_vars:
                fields.pop(class_var_name, None)
            init_vars.update(base.dataclass_init_vars)
        accepted = frozenset(name for name, (in_init, _, _) in fields.items() if in_init) | init_vars
        required: list[tuple[str, bool, int | None]] = []
        pos_index = 0
        for name, (in_init, has_default, is_kw_only) in fields.items():
            if not in_init:
                continue
            if is_kw_only:
                if not has_default:
                    required.append((name, True, None))
            else:
                if not has_default:
                    required.append((name, False, pos_index))
                pos_index += 1
        return DataclassInitSignature(
            owner_fqn=dc_owner.fqn,
            accepted_keywords=accepted,
            required_params=tuple(required),
        )

    @cached_property
    def signatures(self) -> dict[str, tuple[frozenset[str], bool]]:
        """Function fqn -> (names a call may pass by keyword, whether `**kwargs` takes any)."""
        return {
            func_fqn: (frozenset(names), accepts_any)
            for mod in self.modules
            for func_fqn, names, accepts_any, *_leading in mod.signatures
        }

    @cached_property
    def _signatures_by_module(self) -> dict[str, dict[str, tuple[frozenset[str], bool]]]:
        return {}

    def signature_for(self, func_fqn: str) -> tuple[frozenset[str], bool] | None:
        """Look up one function's keyword signature without materializing all repo signatures."""
        if "signatures" in self.__dict__:
            return self.signatures.get(func_fqn)
        by_name = self.modules_by_name
        cache = self._signatures_by_module
        parts = func_fqn.split(".")
        for end in range(len(parts) - 1, 0, -1):
            mod_name = ".".join(parts[:end])
            mod = by_name.get(mod_name)
            if mod is None:
                continue
            mod_sigs = cache.get(mod_name)
            if mod_sigs is None:
                mod_sigs = {
                    sig[0]: (frozenset(sig[1]), sig[2])
                    for sig in mod.signatures
                }
                cache[mod_name] = mod_sigs
            found = mod_sigs.get(func_fqn)
            if found is not None:
                return found
        if func_fqn.endswith(".__init__"):
            dc_sig = self.dataclass_init_signature(func_fqn[:-9])
            if dc_sig is not None:
                return (dc_sig.accepted_keywords, False)
        return None

    @cached_property
    def leading_params(self) -> dict[str, tuple[str, str]]:
        """Function fqn -> (its first explicitly passed parameter, that parameter's annotation)."""
        return {
            func_fqn: (leading, annotation)
            for mod in self.modules
            for func_fqn, _names, _accepts_any, leading, annotation, *_answer in mod.signatures
            if leading
        }

    @cached_property
    def answered_from(self) -> dict[str, tuple[str, str]]:
        """Method fqn -> (the sibling method its whole body answers from on its own leading
        argument, how it falls back), for methods that are such a wrapper."""
        return {
            func_fqn: (sibling, fallback)
            for mod in self.modules
            for func_fqn, *_signature, sibling, fallback in mod.signatures
            if sibling
        }

    def callee(
        self,
        owner_key: str,
        member: str,
        params: Mapping[str, str] | None = None,
        inferred_members: Mapping[str, Mapping[str, str]] | None = None,
    ) -> tuple[str, str, bool]:
        """(function fqn, receiver class, whether `self` binds implicitly) a recorded call
        reaches, with an empty function when the callee is unknown."""

        parameter_type = self._inferred_parameter_type if params is None else params.get
        if owner_key.startswith("@F:") and not member:
            target = owner_key[3:]
            cls_fqn = self._resolve_class_fqn(target) or ""
            if cls_fqn:
                dc_sig = self.dataclass_init_signature(cls_fqn)
                if dc_sig is not None:
                    return (f"{dc_sig.owner_fqn}.__init__", cls_fqn, True)
                return (self._declaring_method(cls_fqn, "__init__"), cls_fqn, True)
            return (target, "", False)
        if owner_key.startswith("@C:"):
            cls_fqn = self._resolve_class_fqn(owner_key[3:]) or ""
            return (self._declaring_method(cls_fqn, member) if cls_fqn else "", cls_fqn, False)
        if owner_key.startswith("@S:"):
            found = self.method_owner(owner_key[3:], member, skip_self=True)
            return (f"{found[0].fqn}.{member}" if found else "", "", True)
        owner_type = self._resolve_chain(owner_key, parameter_type, inferred_members)
        cls_fqn = (self._resolve_class_fqn(owner_type) if owner_type else None) or ""
        return (self._declaring_method(cls_fqn, member) if cls_fqn else "", cls_fqn, True)

    @staticmethod
    def _split_helper_param_target(target_key: str) -> tuple[str, str] | None:
        if not target_key.startswith("@P:") or "|" in target_key:
            return None
        param_ref = target_key[3:]
        if "#" not in param_ref:
            return None
        func_fqn, target_param = param_ref.rsplit("#", 1)
        return (func_fqn, target_param)

    def _partition_member_bindings(
        self, callers: tuple[QueryModuleRecord, ...],
    ) -> tuple[dict[str, list[tuple[str, str, str]]], list[tuple[str, str, str]]]:
        helper_bindings: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
        direct_bindings: list[tuple[str, str, str]] = []
        for mod in callers:
            for target_key, attr_name, value_key in mod.member_bindings:
                helper_target = self._split_helper_param_target(target_key)
                if helper_target is not None:
                    func_fqn, target_param = helper_target
                    helper_bindings[func_fqn].append((target_param, attr_name, value_key))
                else:
                    direct_bindings.append((target_key, attr_name, value_key))
        return helper_bindings, direct_bindings

    @staticmethod
    def _instantiate_helper_member_bindings(
        helper_call_sites: Mapping[tuple[str, int, int], Mapping[str, str]],
        helper_bindings: Mapping[str, list[tuple[str, str, str]]],
    ) -> list[tuple[str, str, str]]:
        instantiated: list[tuple[str, str, str]] = []
        for (callee_fqn, _mod_idx, _call_id), arg_map in helper_call_sites.items():
            prefix = f"@P:{callee_fqn}#"
            for target_param, attr_name, value_key in helper_bindings[callee_fqn]:
                inst_target = arg_map.get(target_param, "")
                if not inst_target:
                    continue
                if value_key.startswith(prefix):
                    head, sep, rest = value_key.partition("|")
                    val_param = head[len(prefix):]
                    subst = arg_map.get(val_param, "")
                    inst_value = f"{subst}{sep}{rest}" if subst else ""
                else:
                    inst_value = value_key
                if inst_value:
                    instantiated.append((inst_target, attr_name, inst_value))
        return instantiated

    @cached_property
    def _inferred_param_and_member_types(
        self,
    ) -> tuple[dict[str, str], dict[str, dict[str, str]]]:
        """Joint fixed-point inference of untyped parameter types and runtime-receiver
        attribute bindings (`self._manager = manager` and helper `bind(provider, manager)`)."""

        callers = tuple(
            mod for mod in self.modules
            if not PythonSourcePathPolicy.is_test_path(Path(mod.source_path))
        )
        param_sigs = self._param_signatures
        empty_params: dict[str, str] = {}
        empty_members: dict[str, dict[str, str]] = {}
        static_callee_cache: dict[tuple[str, str], tuple[str, str, bool]] = {}
        static_arg_cache: dict[str, str] = {}
        helper_bindings, direct_bindings = self._partition_member_bindings(callers)
        has_bindings = bool(helper_bindings or direct_bindings)

        def _slot_param_name(
            func_fqn: str, through_instance: bool, slot: str,
        ) -> tuple[str, bool]:
            signature = param_sigs.get(func_fqn)
            if signature is None:
                return "", False
            positional, via_instance, via_class, untyped = signature
            if slot.startswith("kw="):
                name = slot[3:]
            else:
                position = int(slot) + (via_instance if through_instance else via_class)
                name = positional[position] if position < len(positional) else ""
            return name, (name in untyped)

        def _param_for_callee(
            func_fqn: str, through_instance: bool, slot: str,
        ) -> str:
            name, is_untyped = _slot_param_name(func_fqn, through_instance, slot)
            return f"{func_fqn}#{name}" if is_untyped else ""

        def _resolve_static_arg(arg_key: str) -> str:
            resolved = static_arg_cache.get(arg_key)
            if resolved is None:
                resolved = self._resolve_chain(arg_key, empty_params.get, empty_members)
                static_arg_cache[arg_key] = resolved
            return resolved

        base_votes: dict[str, set[str]] = defaultdict(set)
        dynamic_arg_sites: list[tuple[str, str]] = []
        dynamic_owner_sites: list[tuple[str, str, str, str]] = []
        helper_call_sites: dict[tuple[str, int, int], dict[str, str]] = defaultdict(dict)

        for mod_idx, mod in enumerate(callers):
            for owner_key, member, slot, arg_key, call_id in mod.call_args:
                if owner_key.startswith("@P:"):
                    dynamic_owner_sites.append((owner_key, member, slot, arg_key))
                    continue
                callee_key = (owner_key, member)
                callee_info = static_callee_cache.get(callee_key)
                if callee_info is None:
                    callee_info = self.callee(owner_key, member, empty_params, empty_members)
                    static_callee_cache[callee_key] = callee_info
                callee_fqn, _ret, through_instance = callee_info
                if callee_fqn in helper_bindings:
                    p_name, _is_untyped = _slot_param_name(callee_fqn, through_instance, slot)
                    if p_name:
                        helper_call_sites[(callee_fqn, mod_idx, call_id)][p_name] = arg_key
                param = _param_for_callee(callee_fqn, through_instance, slot)
                if not param:
                    continue
                if arg_key.startswith("@P:"):
                    dynamic_arg_sites.append((param, arg_key))
                else:
                    static_resolved = _resolve_static_arg(arg_key)
                    if not static_resolved and "|." in arg_key:
                        if has_bindings:
                            dynamic_arg_sites.append((param, arg_key))
                        else:
                            base_votes[param].add(static_resolved)
                    else:
                        base_votes[param].add(static_resolved)

        all_member_bindings = [
            *direct_bindings,
            *self._instantiate_helper_member_bindings(helper_call_sites, helper_bindings),
        ]

        permanently_disqualified = frozenset(
            param
            for param, types in base_votes.items()
            if len(types) != 1 or "" in types
        )
        surviving_base = {
            param: next(iter(types))
            for param, types in base_votes.items()
            if param not in permanently_disqualified
        }
        dynamic_arg_sites = [
            item for item in dynamic_arg_sites if item[0] not in permanently_disqualified
        ]

        params: dict[str, str] = {}
        members: dict[str, dict[str, str]] = {}
        for _round in range(4):
            votes: dict[str, set[str]] = {
                param: {arg_type} for param, arg_type in surviving_base.items()
            }
            round_arg_cache: dict[str, str] = {}
            for param, arg_key in dynamic_arg_sites:
                existing = votes.get(param)
                if existing is not None and (len(existing) > 1 or "" in existing):
                    continue
                resolved = round_arg_cache.get(arg_key)
                if resolved is None:
                    resolved = self._resolve_chain(arg_key, params.get, members)
                    round_arg_cache[arg_key] = resolved
                votes.setdefault(param, set()).add(resolved)
            if params and dynamic_owner_sites:
                round_callee_cache: dict[tuple[str, str], tuple[str, str, bool]] = {}
                for owner_key, member, slot, arg_key in dynamic_owner_sites:
                    callee_key = (owner_key, member)
                    callee_info = round_callee_cache.get(callee_key)
                    if callee_info is None:
                        callee_info = self.callee(owner_key, member, params, members)
                        round_callee_cache[callee_key] = callee_info
                    param = _param_for_callee(callee_info[0], callee_info[2], slot)
                    if not param or param in permanently_disqualified:
                        continue
                    existing = votes.get(param)
                    if existing is not None and (len(existing) > 1 or "" in existing):
                        continue
                    if arg_key.startswith("@P:") or (has_bindings and "|." in arg_key):
                        resolved = round_arg_cache.get(arg_key)
                        if resolved is None:
                            resolved = self._resolve_chain(arg_key, params.get, members)
                            round_arg_cache[arg_key] = resolved
                    else:
                        resolved = _resolve_static_arg(arg_key)
                    votes.setdefault(param, set()).add(resolved)
            settled = {
                param: next(iter(types))
                for param, types in votes.items()
                if len(types) == 1 and "" not in types
            }
            settled_members: dict[str, dict[str, str]] = {}
            if all_member_bindings:
                member_votes: dict[tuple[str, str], set[str]] = defaultdict(set)
                for target_key, attr_name, value_key in all_member_bindings:
                    target_type = self._resolve_chain(target_key, settled.get, members)
                    target_cls = self._resolve_class_fqn(target_type) if target_type else ""
                    if not target_cls:
                        continue
                    val_type = self._resolve_chain(value_key, settled.get, members)
                    member_votes[(target_cls, attr_name)].add(val_type)
                for (cls_fqn, attr_name), types in member_votes.items():
                    if len(types) == 1:
                        only = next(iter(types))
                        if only:
                            settled_members.setdefault(cls_fqn, {})[attr_name] = only
            if settled == params and settled_members == members:
                break
            params = settled
            members = settled_members
        return params, members

    @property
    def inferred_param_types(self) -> dict[str, str]:
        """`func#param` -> the one class every call site passes for an unannotated parameter."""
        return self._inferred_param_and_member_types[0]

    @property
    def inferred_member_types(self) -> dict[str, dict[str, str]]:
        """Class fqn -> `{attr_name: static_class_fqn}` inferred from parameter/helper bindings."""
        return self._inferred_param_and_member_types[1]

    def resolve_receiver_chain(self, chain: str) -> str:
        """Resolve a cross-module static receiver chain (`@T:...|@F:...|@P:...|.attr|.m()|[]`)."""

        if not chain:
            return ""
        memo = self._receiver_chain_memo
        cached = memo.get(chain)
        if cached is None:
            cached = self._resolve_chain(chain, self._inferred_parameter_type)
            memo[chain] = cached
        return cached

    def _inferred_parameter_type(self, parameter: str, default: str) -> str:
        """Do not build parameter votes until the chain decoder requests a parameter."""
        return self.inferred_param_types.get(parameter, default)

    @cached_property
    def _container_hops(self) -> dict[str, type[_ContainerHop]]:
        return dict(_ContainerHop.__registry__)

    def _inferred_member_type_for_mro(
        self,
        cls_fqn: str,
        attr_name: str,
        inferred_members: Mapping[str, Mapping[str, str]],
    ) -> str:
        for anc_fqn in self.c3_mro(cls_fqn):
            anc_members = inferred_members.get(anc_fqn)
            if not anc_members:
                continue
            val_t = anc_members.get(attr_name, "")
            if val_t:
                return cls_fqn if val_t == SELF_TYPE_SENTINEL else val_t
        return ""

    def _resolve_chain(
        self,
        chain: str,
        parameter_type: Callable[[str, str], str],
        inferred_members: Mapping[str, Mapping[str, str]] | None = None,
    ) -> str:
        parts = chain.split("|")
        head = parts[0]
        cur_val = ""
        cur_elem = ""
        if head.startswith("@P:"):
            cur_val = parameter_type(head[3:], "")
        elif head.startswith("@T:"):
            cur_val = head[3:]
        elif head.startswith("@E:"):
            cur_elem = head[3:]
        elif head.startswith("@F:"):
            target = head[3:]
            found = self._func_return_type_map.get(target)
            if found is not None:
                cur_val, cur_elem = found
            else:
                resolved_cls = self._resolve_class_fqn(target)
                if resolved_cls:
                    cur_val = resolved_cls
        else:
            return ""

        container_hops = self._container_hops
        for hop in parts[1:]:
            container_hop = container_hops.get(hop)
            if container_hop is not None:
                cur_val, cur_elem = container_hop.through(cur_elem)
                continue
            if not cur_val:
                cur_val, cur_elem = "", ""
                break
            is_call = hop.endswith("()")
            attr_name = hop[1:-2] if is_call else hop[1:]
            resolved_cls = self._resolve_class_fqn(cur_val)
            next_val = ""
            next_elem = ""
            if resolved_cls:
                if not is_call and attr_name in self._callable_members(resolved_cls):
                    cur_val, cur_elem = "", ""
                    break
                next_val, next_elem = self._declared_class_member_types(resolved_cls).get(
                    attr_name, ("", "")
                )
                if not next_val and not next_elem:
                    active_inferred = (
                        inferred_members
                        if inferred_members is not None
                        else (self.inferred_member_types if self._has_member_bindings else None)
                    )
                    if active_inferred:
                        next_val = self._inferred_member_type_for_mro(
                            resolved_cls, attr_name, active_inferred
                        )
            if is_call and not (next_val or next_elem):
                next_val, next_elem = self._guessed_call_type(resolved_cls or "", cur_val, attr_name)
            cur_val, cur_elem = next_val, next_elem

        return cur_val

    def _guessed_call_type(self, cls_fqn: str, owner_type: str, member_name: str) -> tuple[str, str]:
        """A call's result when its member states no type. A name like `from_x` or `for_x`
        is taken to return its class only for a classmethod or staticmethod that states no
        return type: `self.for_resolved_inputs_execute()` is an ordinary method, and
        `from_columnar_table_by_object(...) -> dict[...] | None` says what it returns. A
        member the repository class does not declare is not guessed at."""

        if cls_fqn:
            found = self.method_owner(cls_fqn, member_name)
            if found is None or not _class_level_untyped(found[1]):
                return "", ""
        return self._fallback_call_member_type(cls_fqn or owner_type, member_name)

    @staticmethod
    def _fallback_call_member_type(owner_type: str, attr_name: str) -> tuple[str, str]:
        if attr_name in _FAMILY_ITER_METHOD_NAMES:
            return "", owner_type
        if attr_name.startswith(_CLASS_FACTORY_METHOD_PREFIXES):
            return owner_type, ""
        return "", ""

    def resolve_access_receiver(self, site: FieldAccessTuple) -> str:
        """The recorded receiver, or the answer from the existing deferred-chain resolver."""
        return site[6] or (self.resolve_receiver_chain(site[7]) if site[7] else "")

    def accesses_by_name(
        self, *kinds: type[AccessMode]
    ) -> Mapping[str, tuple[ResolvedFieldAccessTuple, ...]]:
        """Member name -> its recorded accesses of `kinds`, receivers resolved."""
        memo = self._accesses_by_name_memo
        if kinds not in memo:
            memo[kinds] = _ModeMemberAccessMap(self, kinds)
        return memo[kinds]

    def accesses_for_names(
        self,
        names: frozenset[str],
        *kinds: type[AccessMode],
    ) -> dict[str, tuple[ResolvedFieldAccessTuple, ...]]:
        """Resolved recorded accesses of `kinds` restricted to attribute `names`."""
        if not names:
            return {}
        if "_recorded_accesses_by_name" in self.__dict__:
            by_name = self.accesses_by_name(*kinds)
            return {name: sites for name in names if (sites := by_name.get(name))}
        allowed = _admitted_access_labels(kinds)
        grouped: dict[str, list[ResolvedFieldAccessTuple]] = defaultdict(list)
        fields_by_path = self.field_accesses_by_path
        for mod in self.modules:
            src_path = mod.source_path
            for site in fields_by_path.get(src_path, ()):
                attr_name = site[0]
                if attr_name not in names or site[3] not in allowed:
                    continue
                (
                    _fname, lineno, scope, mode, owner_hint, loop_depth,
                    _receiver_type, _receiver_chain,
                ) = site
                grouped[attr_name].append((
                    src_path,
                    lineno,
                    scope,
                    mode,
                    owner_hint,
                    loop_depth,
                    self.resolve_access_receiver(site),
                ))
        return {name: tuple(sites) for name, sites in grouped.items()}

    def accesses_by_path(
        self, *kinds: type[AccessMode]
    ) -> Mapping[str, tuple[FieldAccessTuple, ...]]:
        """Source path -> its recorded accesses of `kinds`, receivers as recorded."""
        memo = self._accesses_by_path_memo
        if kinds not in memo:
            memo[kinds] = _ModePathAccessMap(self, kinds)
        return memo[kinds]

    @cached_property
    def _accesses_by_name_memo(
        self,
    ) -> dict[tuple[type[AccessMode], ...], Mapping[str, tuple[ResolvedFieldAccessTuple, ...]]]:
        return {}

    @cached_property
    def _accesses_by_path_memo(
        self,
    ) -> dict[tuple[type[AccessMode], ...], Mapping[str, tuple[FieldAccessTuple, ...]]]:
        return {}

    @cached_property
    def _recorded_accesses_by_name(
        self,
    ) -> Mapping[str, tuple[_RecordedFieldAccess, ...]]:
        grouped: dict[str, list[_RecordedFieldAccess]] = defaultdict(list)
        fields_by_path = self.field_accesses_by_path
        for mod in self.modules:
            src_path = mod.source_path
            for site in fields_by_path.get(src_path, ()):
                grouped[site[0]].append((src_path, site))
        return {name: tuple(sites) for name, sites in grouped.items()}

    @cached_property
    def field_accesses_by_name(
        self,
    ) -> dict[str, tuple[ResolvedFieldAccessTuple, ...]]:
        return dict(_MemberAccessMap(self))

    @cached_property
    def field_accesses_by_receiver(
        self,
    ) -> dict[str, tuple[tuple[str, ResolvedFieldAccessTuple], ...]]:
        """Resolved field accesses grouped by receiver class FQN, each paired with its attribute name."""

        grouped: dict[str, list[tuple[str, ResolvedFieldAccessTuple]]] = defaultdict(list)
        for attr_name, sites in self.field_accesses_by_name.items():
            for site in sites:
                if site[6]:
                    grouped[site[6]].append((attr_name, site))
        return {k: tuple(v) for k, v in grouped.items()}

    @cached_property
    def imported_module_names(self) -> frozenset[str]:
        """Module identities declared by indexed imports, including external modules."""
        return frozenset(
            module_name
            for module in self.modules
            for module_name, _names, _line, _conditional in module.import_edges
        )

    def is_module_namespace(self, name: str) -> bool:
        """Whether indexed declarations/imports identify this name as a module."""
        return name in self.imported_module_names or name in self.modules_by_name

    @cached_property
    def call_sites_by_path(self) -> Mapping[str, tuple[CallSiteTuple, ...]]:
        return {path: summary.call_sites for path, summary in self._summaries.items()}

    @cached_property
    def _relpath_memo(self) -> dict[str, str]:
        return {}

    @cached_property
    def _relpath_prefixes(
        self,
    ) -> tuple[bool, str, str, str, tuple[tuple[str, str], ...]]:
        root_posix = self.root.as_posix()
        root_is_file = root_posix in self._summaries
        root_prefix = root_posix.rstrip("/") + "/"
        parent_prefix = self.root.parent.as_posix().rstrip("/") + "/"
        base_prefixes = tuple(
            (base.as_posix().rstrip("/") + "/", f"{base.name}/")
            for base in self._source_bases
        )
        return root_is_file, root_posix, root_prefix, parent_prefix, base_prefixes

    def relpath(self, source_path: str) -> str:
        memo = self._relpath_memo
        cached = memo.get(source_path)
        if cached is not None:
            return cached
        root_is_file, root_posix, root_prefix, parent_prefix, base_prefixes = (
            self._relpath_prefixes
        )
        if root_is_file:
            if source_path == root_posix:
                result = self.root.name
            elif source_path.startswith(parent_prefix):
                result = source_path[len(parent_prefix) :]
            else:
                try:
                    result = str(Path(source_path).relative_to(self.root.parent))
                except ValueError:
                    result = source_path
        elif source_path.startswith(root_prefix):
            result = source_path[len(root_prefix) :]
        else:
            result = source_path
            matched = False
            for base_prefix, label_prefix in base_prefixes:
                if source_path.startswith(base_prefix):
                    result = f"{label_prefix}{source_path[len(base_prefix):]}"
                    matched = True
                    break
            if not matched:
                path = Path(source_path)
                try:
                    result = str(path.relative_to(self.root))
                except ValueError:
                    for base in self._source_bases:
                        try:
                            result = f"{base.name}/{path.relative_to(base)}"
                            break
                        except ValueError:
                            continue
        memo[source_path] = result
        return result

    def merge_with_siblings(
        self,
        siblings: Sequence[RepositoryQueryIndex],
    ) -> RepositoryQueryIndex:
        """Return a combined index containing modules from this repo and `--with` sibling repos."""

        if not siblings:
            return self
        merged_modules = list(self.modules)
        seen_paths = {mod.source_path for mod in merged_modules}
        merged_summaries = dict(self._summaries)
        source_bases: list[Path] = list(self._source_bases)
        cache_hits = self.cache_hit_count
        parsed = self.parsed_count
        load_s = self.load_seconds
        for sib in siblings:
            if sib.root not in source_bases and sib.root != self.root:
                source_bases.append(sib.root)
            for base in sib._source_bases:
                if base not in source_bases and base != self.root:
                    source_bases.append(base)
            for mod in sib.modules:
                if mod.source_path not in seen_paths:
                    seen_paths.add(mod.source_path)
                    merged_modules.append(mod)
            for sum_key, sum_val in sib._summaries.items():
                if sum_key not in merged_summaries:
                    merged_summaries[sum_key] = sum_val
            cache_hits += sib.cache_hit_count
            parsed += sib.parsed_count
            load_s += sib.load_seconds
        return type(self)(
            root=self.root,
            include_tests=self.include_tests,
            modules=tuple(merged_modules),
            cache_hit_count=cache_hits,
            parsed_count=parsed,
            load_seconds=load_s,
            _summaries=merged_summaries,
            _summary_authority=self._summary_authority,
            _source_bases=tuple(source_bases),
        )

    def module_source_snapshot(self, module_name: str) -> QuerySourceSnapshot:
        """The exact snapshot supplying this repository module's facts."""
        return self._summaries[self.module_source_path(module_name)]

    def external_module_source_snapshot(self, module_name: str) -> QuerySourceSnapshot:
        """The separate external namespace's admitted source, not a local namesake."""
        return self._external_module_sources[module_name]

    def module_source_tree(self, source: QuerySourceSnapshot) -> ast.Module:
        """The original positioned syntax admitted with this particular snapshot."""
        return self._summary_authority.tree_for(source)

    @cached_property
    def _member_source_spans_memo(self) -> dict[str, dict[int, tuple[int, int]]]:
        return {}

    def member_source_span(
        self, source: QuerySourceSnapshot, member_line: int,
    ) -> tuple[int, int]:
        """One range index per captured syntax, including external source snapshots."""
        key = source.syntax_input.cache_key
        if key not in self._member_source_spans_memo:
            self._member_source_spans_memo[key] = member_source_spans(
                self.module_source_tree(source), source.source_text.text,
            )
        return self._member_source_spans_memo[key][member_line]

    _MAX_RETAINED_PARSED_SOURCES: ClassVar[int] = 64

    @cached_property
    def _module_parsed_sources_memo(self) -> OrderedDict[str, ParsedModule]:
        return OrderedDict()

    def module_parsed_source(self, module_name: str) -> ParsedModule:
        """One canonical parse/fact owner over this index's authenticated snapshot."""
        memo = self._module_parsed_sources_memo
        parsed = memo.get(module_name)
        if parsed is not None:
            memo.move_to_end(module_name)
            return parsed
        snapshot = self.module_source_snapshot(module_name)
        parsed = ParsedModule(
            path=Path(self.module_source_path(module_name)),
            module_name=module_name,
            module=self.module_source_tree(snapshot),
            source=snapshot.source_text.text,
        )
        memo[module_name] = parsed
        if len(memo) > self._MAX_RETAINED_PARSED_SOURCES:
            memo.popitem(last=False)
        return parsed

    def release_transient_ast_caches(self) -> None:
        """Drop transient AST/ParsedModule memos so resident query indexes stay bounded in RSS."""
        if "_module_parsed_sources_memo" in self.__dict__:
            self._module_parsed_sources_memo.clear()
        self._summary_authority.clear_transient_trees()

    @cached_property
    def _module_product_contexts_memo(self) -> dict[str, Mapping[str, CompactFlowContext]]:
        return {}

    def module_product_flow_contexts(
        self, module_name: str
    ) -> Mapping[str, CompactFlowContext]:
        """Demand original compiler contexts once per immutable module snapshot.

        Batch class queries select methods by symbol rather than repeatedly
        compiling or walking every function in a shared ancestor module.
        Duplicate source identities remain unavailable, not last-writer winners.
        """
        if module_name not in self._module_product_contexts_memo:
            parsed = self.module_parsed_source(module_name)
            contexts = (
                context
                for projection in collect_family_items(
                    parsed, CompactProductFlowModuleProjectionFamily
                )
                for context in projection.flow_contexts
            )
            self._module_product_contexts_memo[module_name] = (
                UniqueIdentityIndexAuthority.unambiguous_declarations_by_handle(
                    contexts, lambda context: context.owner_symbol
                )
            )
        return self._module_product_contexts_memo[module_name]

    def module_source_path(self, module_name: str) -> str:
        mod = self.modules_by_name.get(module_name)
        return mod.source_path if mod else ""

    @cached_property
    def modules_by_name(self) -> dict[str, QueryModuleRecord]:
        return {m.import_name: m for m in self.modules}

    @cached_property
    def runtime_class_bases(self) -> frozenset[str]:
        """Every class some module names as a base of a class it creates at run time."""

        return frozenset(base for module in self.modules for base in module.runtime_class_bases)

    def gains_members_outside_body(self, fqn: str) -> bool:
        """Whether an instance typed as `fqn` can carry members no class body declares:
        its `__init_subclass__` binds computed names, or a class created at run time
        inherits it beside bases this index cannot see."""

        record = self.classes_by_fqn.get(fqn)
        return fqn in self.runtime_class_bases or (record is not None and record.subclass_hook_computes)

    @cached_property
    def classes_by_fqn(self) -> dict[str, QueryClassRecord]:
        out: dict[str, QueryClassRecord] = {}
        for mod in self.modules:
            for cls_rec in mod.classes:
                out[cls_rec.fqn] = cls_rec
        return out

    @cached_property
    def classes_by_short_name(self) -> dict[str, tuple[QueryClassRecord, ...]]:
        grouped: dict[str, list[QueryClassRecord]] = defaultdict(list)
        for cls_rec in self.classes_by_fqn.values():
            grouped[cls_rec.short_name].append(cls_rec)
        return {k: tuple(v) for k, v in grouped.items()}

    @cached_property
    def symbols_by_fqn(self) -> dict[str, QuerySymbolRecord]:
        out: dict[str, QuerySymbolRecord] = {}
        for mod in self.modules:
            for sym in mod.symbols:
                out[sym.fqn] = sym
        return out

    @cached_property
    def symbols_by_short_name(self) -> dict[str, tuple[QuerySymbolRecord, ...]]:
        grouped: dict[str, list[QuerySymbolRecord]] = defaultdict(list)
        for sym in self.symbols_by_fqn.values():
            grouped[sym.local_qualname].append(sym)
        return {k: tuple(v) for k, v in grouped.items()}

    @cached_property
    def direct_subclasses(self) -> dict[str, tuple[QueryClassRecord, ...]]:
        grouped: dict[str, list[QueryClassRecord]] = defaultdict(list)
        for cls_rec in self.classes_by_fqn.values():
            for base in cls_rec.resolved_bases:
                target = self._resolve_class_fqn(base)
                if target:
                    grouped[target].append(cls_rec)
        return {
            k: tuple(sorted(v, key=lambda c: c.fqn))
            for k, v in grouped.items()
        }

    @cached_property
    def external_base_subclasses_by_short_name(
        self,
    ) -> dict[str, dict[str, tuple[QueryClassRecord, ...]]]:
        """Repo classes grouped under each external base they name, keyed by its short name.

        A repo class and an imported class can share a short name; this keeps the
        imported one's subclasses apart so a bare-name query can say both exist.
        """

        grouped: dict[str, dict[str, list[QueryClassRecord]]] = defaultdict(
            lambda: defaultdict(list)
        )
        for cls_rec in self.classes_by_fqn.values():
            for base_ref in cls_rec.resolved_bases:
                if "." in base_ref and self._resolve_class_fqn(base_ref) is None:
                    grouped[base_ref.rsplit(".", 1)[-1]][base_ref].append(cls_rec)
        return {
            short: {base: tuple(subs) for base, subs in by_base.items()}
            for short, by_base in grouped.items()
        }

    @cached_property
    def repo_top_level_packages(self) -> frozenset[str]:
        return frozenset(mod.import_name.split(".", 1)[0] for mod in self.modules)

    def _resolve_class_fqn(self, base_ref: str) -> str | None:
        if base_ref in self.classes_by_fqn:
            return base_ref
        module_prefix, _, tail = base_ref.rpartition(".")
        if module_prefix and (
            module_prefix.split(".", 1)[0] not in self.repo_top_level_packages
        ):
            return None
        candidates = self.classes_by_short_name.get(tail, ())
        if len(candidates) == 1:
            return candidates[0].fqn
        return None

    def find_classes(self, query: str) -> tuple[QueryClassRecord, ...]:
        if query in self.classes_by_fqn:
            return (self.classes_by_fqn[query],)
        by_short = self.classes_by_short_name.get(query)
        if by_short:
            return by_short
        suffix = f".{query}"
        matches = [c for fqn, c in self.classes_by_fqn.items() if fqn.endswith(suffix)]
        return tuple(sorted(matches, key=lambda c: c.fqn))

    def find_symbols(self, query: str) -> tuple[QuerySymbolRecord, ...]:
        if query in self.symbols_by_fqn:
            return (self.symbols_by_fqn[query],)
        by_short = self.symbols_by_short_name.get(query)
        if by_short:
            return by_short
        suffix = f".{query}"
        matches = [s for fqn, s in self.symbols_by_fqn.items() if fqn.endswith(suffix)]
        return tuple(sorted(matches, key=lambda s: s.fqn))

    @cached_property
    def modules_by_source_path(self) -> dict[Path, QueryModuleRecord]:
        """The indexed files, independent of their package's import-root spelling."""

        return {Path(module.source_path): module for module in self.modules}

    def find_module(self, query: str) -> QueryModuleRecord | None:
        if query in self.modules_by_name:
            return self.modules_by_name[query]
        # File queries are rooted at the selected index, not the caller's cwd.
        # A single-file index anchors relative queries at that file's directory.
        query_root = (
            self.root.parent if self.root in self.modules_by_source_path else self.root
        )
        file_match = self.modules_by_source_path.get((query_root / query).resolve())
        if file_match is not None:
            return file_match
        normalized = query.removesuffix(".py").replace("/", ".").strip(".")
        if normalized in self.modules_by_name:
            return self.modules_by_name[normalized]
        suffix = f".{normalized}"
        matches = [
            m for name, m in self.modules_by_name.items() if name.endswith(suffix)
        ]
        if len(matches) == 1:
            return matches[0]
        return None

    def suggest_classes(self, query: str, *, limit: int = 8) -> tuple[str, ...]:
        candidates: Iterable[str] = (
            self.classes_by_fqn.keys()
            if "." in query
            else self.classes_by_short_name.keys()
        )
        return _suggest_close_names(query, candidates, limit=limit)

    def suggest_symbols(self, query: str, *, limit: int = 8) -> tuple[str, ...]:
        if "." in query:
            cls_part, _member_part = query.rsplit(".", 1)
            cls_hits = self.find_classes(cls_part)
            if cls_hits:
                member_candidates: list[str] = []
                for cls_rec in cls_hits:
                    for anc_fqn in self.c3_mro(cls_rec.fqn):
                        anc = self.classes_by_fqn.get(anc_fqn)
                        if anc:
                            member_candidates.extend(
                                f"{cls_rec.short_name}.{m[0]}" for m in anc.members
                            )
                direct = _suggest_close_names(query, member_candidates, limit=limit)
                if direct:
                    return direct
            return _suggest_close_names(
                query,
                (*self.symbols_by_fqn.keys(), *self.classes_by_fqn.keys()),
                limit=limit,
            )
        candidates: list[str] = list(self.symbols_by_short_name.keys())
        candidates.extend(self.classes_by_short_name.keys())
        for cls_rec in self.classes_by_fqn.values():
            candidates.extend(m[0] for m in cls_rec.members)
        return _suggest_close_names(query, candidates, limit=limit)

    def suggest_modules(self, query: str, *, limit: int = 8) -> tuple[str, ...]:
        normalized = query.removesuffix(".py").replace("/", ".").strip(".")
        return _suggest_close_names(
            normalized or query, self.modules_by_name.keys(), limit=limit
        )

    @cached_property
    def _mro_memo(self) -> dict[str, tuple[str, ...]]:
        return {}

    @cached_property
    def _all_subclasses_memo(self) -> dict[str, tuple[QueryClassRecord, ...]]:
        return {}

    @cached_property
    def _mro_conflicts_memo(self) -> dict[str, str]:
        return {}

    def mro_conflict(self, fqn: str) -> str | None:
        """Exact C3 MRO conflict message if `fqn` (or an indexed ancestor) cannot linearize in CPython."""

        self.c3_mro(fqn)
        return self._mro_conflicts_memo.get(fqn)

    def c3_mro(self, fqn: str) -> tuple[str, ...]:
        """Compute static C3 MRO for one indexed class."""

        memo = self._mro_memo
        conflicts = self._mro_conflicts_memo
        cached = memo.get(fqn)
        if cached is not None:
            return cached
        visiting: set[str] = set()

        def _linearize(cur: str) -> tuple[str, ...]:
            if cur in memo:
                return memo[cur]
            if cur in visiting:
                return (cur,)
            cls_rec = self.classes_by_fqn.get(cur)
            if not cls_rec:
                if cur in ("typing.Protocol", "typing_extensions.Protocol"):
                    return (cur, "typing.Generic")
                return (cur,)
            visiting.add(cur)
            base_keys: list[str] = []
            for raw, resolved in zip(cls_rec.raw_bases, cls_rec.resolved_bases):
                resolved_target = self._resolve_class_fqn(resolved)
                base_keys.append(resolved_target if resolved_target else (resolved or raw))
            out: tuple[str, ...]
            if not base_keys:
                out = (cur,)
            else:
                parent_mros = [list(_linearize(b)) for b in base_keys]
                ancestor_conflict = next(
                    (f"{b}: {conflicts[b]}" for b in base_keys if b in conflicts),
                    None,
                )
                merged, stuck = _c3_merge_checked([*parent_mros, list(base_keys)])
                if merged is not None:
                    out = (cur, *merged)
                    if ancestor_conflict is not None:
                        conflicts[cur] = f"inherited MRO conflict from {ancestor_conflict}"
                else:
                    stuck_labels = ", ".join(item.rsplit(".", 1)[-1] for item in stuck)
                    conflicts[cur] = (
                        f"Cannot create a consistent method resolution order (MRO) for bases {stuck_labels}"
                    )
                    seen: set[str] = {cur}
                    fallback: list[str] = [cur]
                    for pm in parent_mros:
                        for item in pm:
                            if item not in seen:
                                seen.add(item)
                                fallback.append(item)
                    out = tuple(fallback)
            visiting.remove(cur)
            memo[cur] = out
            return out

        return _linearize(fqn)

    def all_subclasses(self, fqn: str) -> tuple[QueryClassRecord, ...]:
        memo = self._all_subclasses_memo
        cached = memo.get(fqn)
        if cached is not None:
            return cached
        seen: set[str] = set()
        queue: deque[str] = deque([fqn])
        result: list[QueryClassRecord] = []
        while queue:
            cur = queue.popleft()
            for sub in self.direct_subclasses.get(cur, ()):
                if sub.fqn not in seen:
                    seen.add(sub.fqn)
                    result.append(sub)
                    queue.append(sub.fqn)
        out = tuple(sorted(result, key=lambda c: c.fqn))
        memo[fqn] = out
        return out

    @staticmethod
    def _package_ancestor_names(module_name: str) -> tuple[str, ...]:
        parts = module_name.split(".")
        return tuple(".".join(parts[:idx]) for idx in range(1, len(parts)))

    def internal_graph(
        self,
        *,
        include_local: bool = False,
        include_package_inits: bool = False,
    ) -> tuple[dict[str, tuple[str, ...]], dict[str, tuple[str, ...]]]:
        """Return `(upstream_by_mod, downstream_by_mod)` across internal modules."""

        known = set(self.modules_by_name)
        upstream: dict[str, set[str]] = {m: set() for m in known}
        downstream: dict[str, set[str]] = {m: set() for m in known}

        def _add_edge(src_mod: str, dst_mod: str) -> None:
            if dst_mod in known and dst_mod != src_mod:
                upstream[src_mod].add(dst_mod)
                downstream[dst_mod].add(src_mod)
            if include_package_inits:
                for anc in self._package_ancestor_names(dst_mod):
                    if anc in known and anc != src_mod:
                        upstream[src_mod].add(anc)
                        downstream[anc].add(src_mod)

        for mod in self.modules:
            if include_package_inits:
                for anc in self._package_ancestor_names(mod.import_name):
                    if anc in known and anc != mod.import_name:
                        upstream[mod.import_name].add(anc)
                        downstream[anc].add(mod.import_name)
            targets = (
                mod.all_internal_imports if include_local else mod.internal_imports
            )
            for tgt in targets:
                if tgt in known and tgt != mod.import_name:
                    _add_edge(mod.import_name, tgt)
                else:
                    parent = tgt.rsplit(".", 1)[0] if "." in tgt else ""
                    if parent in known and parent != mod.import_name:
                        _add_edge(mod.import_name, parent)
            for target_mod, imported_names, _lineno, is_top_level in mod.import_edges:
                if not include_local and not is_top_level:
                    continue
                for imported_name in imported_names:
                    if "*" in imported_name:
                        continue
                    submod = f"{target_mod}.{imported_name}"
                    if submod in known and submod != mod.import_name:
                        _add_edge(mod.import_name, submod)
        return (
            {k: tuple(sorted(v)) for k, v in upstream.items()},
            {k: tuple(sorted(v)) for k, v in downstream.items()},
        )

    def shortest_internal_paths(
        self,
        start: str,
        *,
        include_local: bool = False,
        include_package_inits: bool = False,
    ) -> dict[str, tuple[str, ...]]:
        upstream, _ = self.internal_graph(
            include_local=include_local,
            include_package_inits=include_package_inits,
        )
        paths: dict[str, tuple[str, ...]] = {start: (start,)}
        queue: deque[str] = deque([start])
        while queue:
            cur = queue.popleft()
            cur_path = paths[cur]
            for nxt in upstream.get(cur, ()):
                if nxt not in paths:
                    paths[nxt] = (*cur_path, nxt)
                    queue.append(nxt)
        return paths

    @cached_property
    def _reexport_aliases_by_target(self) -> dict[str, tuple[str, ...]]:
        """Reverse re-export edges across top-level `from X import Y` imports."""

        reexports: dict[str, set[str]] = defaultdict(set)
        for mod in self.modules:
            mod_prefix = f"{mod.import_name}."
            for imported_mod, imported_names, _lineno, top_level in mod.import_edges:
                if not top_level or not imported_names:
                    continue
                for name in imported_names:
                    if name == "*":
                        continue
                    origin = f"{imported_mod}.{name}"
                    alias = f"{mod_prefix}{name}"
                    if alias != origin:
                        reexports[origin].add(alias)
        return {
            origin: tuple(sorted(aliases)) for origin, aliases in reexports.items()
        }

    def _reexport_fqns_for(self, symbol_fqn: str) -> tuple[str, ...]:
        """`symbol_fqn` plus every transitive module re-export alias pointing to it."""

        def _expand(seed: str) -> set[str]:
            seen: set[str] = {seed}
            queue: deque[str] = deque([seed])
            reexports = self._reexport_aliases_by_target
            while queue:
                cur = queue.popleft()
                for alias in reexports.get(cur, ()):
                    if alias not in seen:
                        seen.add(alias)
                        queue.append(alias)
            return seen

        all_fqns = _expand(symbol_fqn)
        sym = self.symbols_by_fqn.get(symbol_fqn)
        if sym is not None and "." in sym.local_qualname:
            outer_name, nested_tail = sym.local_qualname.split(".", 1)
            outer_fqn = f"{sym.owner_module}.{outer_name}"
            for outer_alias in _expand(outer_fqn):
                all_fqns.add(f"{outer_alias}.{nested_tail}")
        return tuple(sorted(all_fqns))

    @cached_property
    def _reference_occurrences_by_target(self) -> Mapping[str, tuple[_ReferenceOccurrence, ...]]:
        """Index each captured occurrence once, without expanding every dotted ancestor."""
        grouped: dict[str, list[_ReferenceOccurrence]] = defaultdict(list)
        refs_by_path = self.references_by_path
        source_order = 0
        for mod in self.modules:
            parent_pkg, _sep, _leaf = mod.import_name.rpartition(".")
            for reference in refs_by_path.get(mod.source_path, ()):
                target = reference[0]
                resolved = self._resolve_script_local_target(parent_pkg, target)
                grouped[resolved or target].append((source_order, mod.source_path, reference))
                source_order += 1
        return {target: tuple(sites) for target, sites in grouped.items()}

    def _resolve_script_local_target(
        self,
        parent_pkg: str,
        target: str,
    ) -> str | None:
        """Resolve a script-local sibling import against indexed modules under `parent_pkg`."""
        if not parent_pkg or not target:
            return None
        head, _, _ = target.partition(".")
        if head in self.repo_top_level_packages:
            return None
        modules_by_name = self.modules_by_name
        candidate = f"{parent_pkg}.{target}"
        prefix = candidate
        while prefix:
            if prefix in modules_by_name:
                return candidate
            next_prefix, sep, _ = prefix.rpartition(".")
            if not sep or len(next_prefix) <= len(parent_pkg):
                break
            prefix = next_prefix
        return None

    @cached_property
    def _reference_targets(self) -> tuple[str, ...]:
        return tuple(sorted(self._reference_occurrences_by_target))

    def _reference_occurrences_for(self, key: str) -> Iterator[_ReferenceOccurrence]:
        by_target = self._reference_occurrences_by_target
        yield from by_target.get(key, ())
        targets = self._reference_targets
        # '/' immediately follows '.' lexically: this interval contains precisely key.*.
        start = bisect_left(targets, key + ".")
        stop = bisect_left(targets, key + "/")
        for position in range(start, stop):
            yield from by_target[targets[position]]

    def references_to(
        self,
        symbol_fqn: str,
        *,
        short_name: str,
    ) -> tuple[_ResolvedReferenceSite, ...]:
        """Return `(source_path, line, scope, role, expr)` matching `symbol_fqn`
        directly or via any top-level module re-export."""

        target_fqns = self._reexport_fqns_for(symbol_fqn)
        positions: dict[_ResolvedReferenceSite, tuple[int, int]] = {}
        lookup_keys = (*target_fqns, short_name) if short_name else target_fqns
        for lookup_order, key in enumerate(lookup_keys):
            for source_order, path, (_target, line, scope, role, expr) in self._reference_occurrences_for(key):
                entry = (path, line, scope, role, expr)
                position = (lookup_order, source_order)
                if entry not in positions or position < positions[entry]:
                    positions[entry] = position
        # Preserve the old lookup-key/source traversal order when public sort keys tie.
        return tuple(sorted(positions, key=lambda item: (item[0], item[1], item[3], *positions[item])))

    @cached_property
    def _dir_mtimes(self) -> dict[str, int]:
        dirs: set[str] = {str(self.root)}
        for mod in self.modules:
            dirs.add(str(Path(mod.source_path).parent))
        out: dict[str, int] = {}
        for d in dirs:
            try:
                out[d] = os.stat(d).st_mtime_ns
            except OSError:
                out[d] = -1
        return out

    def is_stale(self) -> bool:
        """Fast stat check across indexed files and directories for warm in-memory reuse."""

        for mod in self.modules:
            try:
                st = os.stat(mod.source_path)
            except OSError:
                return True
            if not mod.matches_stat(st.st_mtime_ns, st.st_size):
                return True
        for dir_path, prev_mtime in self._dir_mtimes.items():
            try:
                if os.stat(dir_path).st_mtime_ns != prev_mtime:
                    return True
            except OSError:
                return True
        return False

    @cached_property
    def _external_repo_root(self) -> Path:
        """Dependency lookup uses the repository, even for a file or subtree query."""
        return DeclaredRoot.enclosing_repo_root(self.root) or self.root

    @cached_property
    def _external_module_sources(self) -> dict[str, ExternalModuleClasses]:
        return {}

    @cached_property
    def external_base_classes(self) -> dict[str, tuple[QueryClassRecord, str]]:
        """Installed external base classes referenced by repo classes, loaded purely via AST."""

        seed_refs: set[str] = set()
        for cls_rec in self.classes_by_fqn.values():
            for base_ref in cls_rec.resolved_bases:
                if base_ref in self.classes_by_fqn or "." not in base_ref:
                    continue
                tail = base_ref.rsplit(".", 1)[-1]
                if tail in _EXTERNAL_BASE_SKIP_NAMES:
                    continue
                if self._resolve_class_fqn(base_ref) is not None:
                    continue
                seed_refs.add(base_ref)

        parsed_cache = self._external_module_sources
        loaded: dict[str, tuple[QueryClassRecord, str]] = {}
        queue: deque[str] = deque(sorted(seed_refs))
        visited: set[str] = set()
        attempted_modules: set[str] = set(parsed_cache)

        while queue:
            wave: list[tuple[str, str, str]] = []
            pending_mod_names: list[str] = []
            while queue:
                ref = queue.popleft()
                if ref in visited or "." not in ref:
                    continue
                visited.add(ref)
                mod_name, cls_name = ref.rsplit(".", 1)
                if cls_name in _EXTERNAL_BASE_SKIP_NAMES:
                    continue
                wave.append((ref, mod_name, cls_name))
                if mod_name not in attempted_modules:
                    attempted_modules.add(mod_name)
                    pending_mod_names.append(mod_name)
            if pending_mod_names:
                pending_sources: list[ExternalModuleSource] = []
                for mod_name in pending_mod_names:
                    src_path_obj = InstalledModule.source_path(
                        mod_name, repo_root=self._external_repo_root
                    )
                    if src_path_obj is None:
                        continue
                    source = ExternalModuleSource.capture(src_path_obj, mod_name)
                    if source is None:
                        continue
                    pending_sources.append(source)
                if pending_sources:
                    fetched = self._summary_authority.external_classes_batch(pending_sources)
                    for source in pending_sources:
                        mod_name = source.inputs.identity.import_name
                        entry = fetched.get(mod_name)
                        if entry is not None:
                            parsed_cache[mod_name] = entry
            for ref, mod_name, cls_name in wave:
                parsed = parsed_cache.get(mod_name)
                if parsed is None:
                    continue
                src_path = parsed.inputs.identity.path.as_posix()
                ext_cls = parsed.classes.get(cls_name)
                if ext_cls is None:
                    reexported = parsed.top_bindings.get(cls_name, "")
                    if reexported and reexported not in visited:
                        if "." in reexported:
                            queue.append(reexported)
                    continue
                loaded[ext_cls.fqn] = (ext_cls, src_path)
                if ref != ext_cls.fqn:
                    loaded[ref] = (ext_cls, src_path)
                for parent_ref in ext_cls.resolved_bases:
                    if "." in parent_ref and parent_ref not in visited:
                        parent_tail = parent_ref.rsplit(".", 1)[-1]
                        if parent_tail not in _EXTERNAL_BASE_SKIP_NAMES:
                            queue.append(parent_ref)
        return loaded

    @cached_property
    def external_classes_by_short_name(
        self,
    ) -> dict[str, tuple[tuple[QueryClassRecord, str], ...]]:
        grouped: dict[str, list[tuple[QueryClassRecord, str]]] = defaultdict(list)
        seen_fqns: set[str] = set()
        for cls_rec, src_path in self.external_base_classes.values():
            if cls_rec.fqn in seen_fqns:
                continue
            seen_fqns.add(cls_rec.fqn)
            grouped[cls_rec.short_name].append((cls_rec, src_path))
        return {
            k: tuple(sorted(v, key=lambda item: item[0].fqn))
            for k, v in grouped.items()
        }

    def find_external_classes(
        self, query: str
    ) -> tuple[tuple[QueryClassRecord, str], ...]:
        exact = self.external_base_classes.get(query)
        if exact is not None:
            return (exact,)
        by_short = self.external_classes_by_short_name.get(query)
        if by_short:
            return by_short
        suffix = f".{query}"
        seen: set[str] = set()
        matches: list[tuple[QueryClassRecord, str]] = []
        for fqn, entry in self.external_base_classes.items():
            if fqn.endswith(suffix) and entry[0].fqn not in seen:
                seen.add(entry[0].fqn)
                matches.append(entry)
        matches.sort(key=lambda item: item[0].fqn)
        return tuple(matches)

    def external_mro(self, ext_fqn: str) -> tuple[tuple[QueryClassRecord, str], ...]:
        """Walk an installed external class and its installed external bases."""

        out: list[tuple[QueryClassRecord, str]] = []
        visited: set[str] = set()
        queue: deque[str] = deque([ext_fqn])
        while queue:
            cur = queue.popleft()
            if cur in visited:
                continue
            visited.add(cur)
            entry = self.external_base_classes.get(cur)
            if entry is None:
                continue
            cls_rec, _src = entry
            out.append(entry)
            for base_ref in cls_rec.resolved_bases:
                if base_ref in self.external_base_classes and base_ref not in visited:
                    queue.append(base_ref)
                else:
                    by_short = self.external_classes_by_short_name.get(
                        base_ref.rsplit(".", 1)[-1], ()
                    )
                    if len(by_short) == 1 and by_short[0][0].fqn not in visited:
                        queue.append(by_short[0][0].fqn)
        return tuple(out)

    def resolve_external_mro_member(
        self,
        requested_cls: QueryClassRecord,
        member_name: str,
    ) -> tuple[QueryClassRecord, ClassMemberTuple, str] | None:
        """Resolve a member inherited from an installed external base of `requested_cls`."""

        for anc_fqn in self.c3_mro(requested_cls.fqn):
            anc_cls = self.classes_by_fqn.get(anc_fqn)
            if anc_cls is None:
                continue
            for base_ref in anc_cls.resolved_bases:
                if base_ref in self.classes_by_fqn:
                    continue
                ext_entries = self.find_external_classes(base_ref)
                if not ext_entries:
                    ext_entries = self.find_external_classes(base_ref.rsplit(".", 1)[-1])
                for ext_cls, _src in ext_entries:
                    for ext_anc, ext_src in self.external_mro(ext_cls.fqn):
                        member = ext_anc.member_named(member_name)
                        if member is not None:
                            return ext_anc, member, ext_src
        return None

    def repo_subclasses_of_external_base(
        self,
        ext_cls: QueryClassRecord,
    ) -> tuple[QueryClassRecord, ...]:
        """All repo-local classes inheriting an external base class (directly or transitively)."""

        roots: list[QueryClassRecord] = []
        for cls_rec in self.classes_by_fqn.values():
            if any(
                base_ref == ext_cls.fqn
                or base_ref.rsplit(".", 1)[-1] == ext_cls.short_name
                for base_ref in (*cls_rec.resolved_bases, *cls_rec.raw_bases)
            ):
                roots.append(cls_rec)
        all_subs: dict[str, QueryClassRecord] = {}
        for root_cls in roots:
            all_subs[root_cls.fqn] = root_cls
            for sub in self.all_subclasses(root_cls.fqn):
                all_subs[sub.fqn] = sub
        return tuple(sorted(all_subs.values(), key=lambda c: c.fqn))

    def receiver_family_set(
        self,
        target_query: str,
    ) -> tuple[str, frozenset[str], frozenset[str]]:
        """Return `(label, matching_fqns, matching_short_names)` for a repo-local or external class."""

        local_hits = self.find_classes(target_query)
        if local_hits:
            fqns: set[str] = set()
            shorts: set[str] = set()
            for cls_rec in local_hits:
                fqns.add(cls_rec.fqn)
                shorts.add(cls_rec.short_name)
                for sub in self.all_subclasses(cls_rec.fqn):
                    fqns.add(sub.fqn)
                    shorts.add(sub.short_name)
            label = local_hits[0].fqn if len(local_hits) == 1 else target_query
            return label, frozenset(fqns), frozenset(shorts)
        ext_hits = self.find_external_classes(target_query)
        if ext_hits:
            fqns = set()
            shorts = set()
            for ext_cls, _src in ext_hits:
                fqns.add(ext_cls.fqn)
                shorts.add(ext_cls.short_name)
                for sub in self.repo_subclasses_of_external_base(ext_cls):
                    fqns.add(sub.fqn)
                    shorts.add(sub.short_name)
            label = ext_hits[0][0].fqn if len(ext_hits) == 1 else target_query
            return label, frozenset(fqns), frozenset(shorts)
        tail = target_query.rsplit(".", 1)[-1]
        return target_query, frozenset({target_query}), frozenset({tail})

    def classify_receiver(
        self,
        receiver_type: str,
        target_fqns: frozenset[str],
        target_shorts: frozenset[str],
    ) -> type[_ReceiverClassification]:
        """Classify a static `receiver_type` into `_ReceiverClassification`."""

        if not receiver_type:
            return _UntypedReceiver
        if receiver_type in target_fqns:
            return _TypedMatchReceiver
        resolved_cls = self.classes_by_fqn.get(receiver_type)
        if resolved_cls is None:
            by_short = self.classes_by_short_name.get(
                receiver_type.rsplit(".", 1)[-1], ()
            )
            if len(by_short) == 1:
                resolved_cls = by_short[0]
        if resolved_cls is not None:
            for anc_fqn in self.c3_mro(resolved_cls.fqn):
                if anc_fqn in target_fqns or anc_fqn.rsplit(".", 1)[-1] in target_shorts:
                    return _TypedMatchReceiver
            return _OtherTypedReceiver
        if receiver_type.rsplit(".", 1)[-1] in target_shorts:
            return _TypedMatchReceiver
        return _OtherTypedReceiver

    def root_family_for_receiver(
        self,
        receiver_type: str,
        ext_base_short: str = "",
    ) -> str:
        """Map a receiver type to its enclosing nominal family root (or class short name)."""

        if not receiver_type:
            return "<untyped>"
        cls_rec = self.classes_by_fqn.get(receiver_type)
        if cls_rec is None:
            by_short = self.classes_by_short_name.get(
                receiver_type.rsplit(".", 1)[-1], ()
            )
            if len(by_short) == 1:
                cls_rec = by_short[0]
        if cls_rec is None:
            return receiver_type.rsplit(".", 1)[-1]
        mro = self.c3_mro(cls_rec.fqn)
        repo_chain = [
            self.classes_by_fqn[anc]
            for anc in mro
            if anc in self.classes_by_fqn
        ]
        if ext_base_short:
            for cand in reversed(repo_chain):
                if any(
                    b.rsplit(".", 1)[-1] == ext_base_short
                    for b in (*cand.resolved_bases, *cand.raw_bases)
                ):
                    return cand.fqn
        return cls_rec.fqn

    @cached_property
    def family_roots_member_names(self) -> dict[str, dict[str, str]]:
        """Derived member-name maps for every top-level Enum / DeclaredFamily / Case root."""

        direct_subs = self.direct_subclasses
        candidate_names: dict[str, dict[str, str]] = {}
        for cand in self.classes_by_fqn.values():
            if not (cand.enum_member_values or cand.fqn in direct_subs):
                continue
            cand_names = self.family_member_names(cand)
            if cand_names:
                candidate_names[cand.fqn] = cand_names
        return {
            cand_fqn: cand_names
            for cand_fqn, cand_names in candidate_names.items()
            if not any(anc in candidate_names for anc in self.c3_mro(cand_fqn)[1:])
        }

    def family_member_names(
        self,
        family_cls: QueryClassRecord,
    ) -> dict[str, str]:
        """Derive `{wire_name: member_fqn}` for a `DeclaredFamily`, `Enum`, or `Case` root."""

        names: dict[str, str] = {}
        if family_cls.enum_member_values:
            for member_attr, raw_val in family_cls.enum_member_values:
                names[raw_val] = f"{family_cls.fqn}.{member_attr}"
            return names

        affix = family_cls.family_key_spec[0]
        if not affix:
            for anc_fqn in self.c3_mro(family_cls.fqn)[1:]:
                anc = self.classes_by_fqn.get(anc_fqn)
                if anc is not None and anc.family_key_spec[0]:
                    affix = anc.family_key_spec[0]
                    break

        is_declared_family = family_cls.is_nominal_family or any(
            b.rsplit(".", 1)[-1].endswith("Family")
            for b in (*family_cls.resolved_bases, *family_cls.raw_bases)
        )
        for sub in self.all_subclasses(family_cls.fqn):
            if sub.enum_member_values:
                for member_attr, raw_val in sub.enum_member_values:
                    names[raw_val] = f"{sub.fqn}.{member_attr}"
                continue
            _sub_affix, explicit_name, is_unnamed = sub.family_key_spec
            if is_unnamed or sub.is_abstract:
                continue
            if explicit_name:
                names[explicit_name] = sub.fqn
                continue
            if is_declared_family:
                sub_affix = affix
                if not sub_affix:
                    for anc_fqn in self.c3_mro(sub.fqn)[1:]:
                        anc = self.classes_by_fqn.get(anc_fqn)
                        if anc is not None and anc.family_key_spec[0]:
                            sub_affix = anc.family_key_spec[0]
                            break
                stem = (
                    sub.short_name.removesuffix(sub_affix)
                    if sub_affix and sub.short_name.endswith(sub_affix)
                    else sub.short_name
                )
                derived = _declared_words(stem)
                if derived:
                    names[derived] = sub.fqn
        return names


type _RecordedFieldAccess = tuple[str, FieldAccessTuple]
type _ReferenceOccurrence = tuple[int, str, ReferenceSiteTuple]
type _ResolvedReferenceSite = tuple[str, int, str, str, str]


class _MemberAccessMap(Mapping[str, tuple[ResolvedFieldAccessTuple, ...]]):
    """Select raw sites by name and resolve only values the caller requests."""

    def __init__(self, index: RepositoryQueryIndex) -> None:
        self.index = index
        self._selected: dict[str, tuple[_RecordedFieldAccess, ...]] = {}
        self._resolved: dict[str, tuple[ResolvedFieldAccessTuple, ...]] = {}

    def _select(
        self, sites: tuple[_RecordedFieldAccess, ...],
    ) -> tuple[_RecordedFieldAccess, ...]:
        return sites

    def _recorded(self, name: str) -> tuple[_RecordedFieldAccess, ...]:
        if name not in self._selected:
            self._selected[name] = self._select(self.index._recorded_accesses_by_name[name])
        return self._selected[name]

    @cached_property
    def _names(self) -> tuple[str, ...]:
        return tuple(name for name in self.index._recorded_accesses_by_name if self._recorded(name))

    def __getitem__(self, name: str) -> tuple[ResolvedFieldAccessTuple, ...]:
        if name not in self._resolved:
            sites = self._recorded(name)
            if not sites:
                raise KeyError(name)
            resolved: list[ResolvedFieldAccessTuple] = []
            for src_path, site in sites:
                (
                    _fname, lineno, scope, mode, owner_hint, loop_depth,
                    _receiver_type, _receiver_chain,
                ) = site
                resolved_receiver = self.index.resolve_access_receiver(site)
                resolved.append((
                    src_path, lineno, scope, mode, owner_hint, loop_depth, resolved_receiver,
                ))
            self._resolved[name] = tuple(resolved)
        return self._resolved[name]

    def __contains__(self, name: object) -> bool:
        return (
            name in self.index._recorded_accesses_by_name
            and bool(self._recorded(str(name)))
        )

    def __iter__(self) -> Iterator[str]:
        return iter(self._names)

    def __len__(self) -> int:
        return len(self._names)


def _admitted_access_labels(kinds: tuple[type[AccessMode], ...]) -> frozenset[str]:
    return frozenset(
        label for label, cls in AccessMode.__registry__.items() if issubclass(cls, kinds)
    )


class _ModeMemberAccessMap(_MemberAccessMap):
    def __init__(self, index: RepositoryQueryIndex, kinds: tuple[type[AccessMode], ...]) -> None:
        super().__init__(index)
        self.kinds = kinds
        self._allowed_labels = _admitted_access_labels(kinds)

    def _select(
        self, sites: tuple[_RecordedFieldAccess, ...],
    ) -> tuple[_RecordedFieldAccess, ...]:
        allowed = self._allowed_labels
        return tuple(site for site in sites if site[1][3] in allowed)


class _ModePathAccessMap(Mapping[str, tuple[FieldAccessTuple, ...]]):
    """Lazily filter recorded accesses per source path by `AccessMode` kinds."""

    def __init__(self, index: RepositoryQueryIndex, kinds: tuple[type[AccessMode], ...]) -> None:
        self.index = index
        self.kinds = kinds
        self._allowed_labels = _admitted_access_labels(kinds)
        self._selected: dict[str, tuple[FieldAccessTuple, ...]] = {}

    def _for_path(self, path: str) -> tuple[FieldAccessTuple, ...]:
        if path not in self._selected:
            allowed = self._allowed_labels
            self._selected[path] = tuple(
                site
                for site in self.index.field_accesses_by_path[path]
                if site[3] in allowed
            )
        return self._selected[path]

    @cached_property
    def _paths(self) -> tuple[str, ...]:
        return tuple(
            path for path in self.index.field_accesses_by_path if self._for_path(path)
        )

    def __getitem__(self, path: str) -> tuple[FieldAccessTuple, ...]:
        if path not in self.index.field_accesses_by_path:
            raise KeyError(path)
        sites = self._for_path(path)
        if not sites:
            raise KeyError(path)
        return sites

    def __iter__(self) -> Iterator[str]:
        return iter(self._paths)

    def __len__(self) -> int:
        return len(self._paths)
