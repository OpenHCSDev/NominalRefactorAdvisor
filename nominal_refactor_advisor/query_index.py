"""Stat-validated incremental repository index, C3 MRO, and cross-module receiver resolution."""

from __future__ import annotations

import ast
import contextlib
import hashlib
import os
import pickle
import sqlite3
import subprocess
import tempfile
import time
from abc import ABC, abstractmethod
from bisect import bisect_left
from collections import Counter, defaultdict, deque
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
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
from nominal_refactor_advisor.query_ast import _summarize_module, compile_summary_request
from nominal_refactor_advisor.query_external import ExternalModuleClasses, ExternalModuleSource
from nominal_refactor_advisor.query_compilation import (
    CompiledModuleSummary,
    ModuleSummary,
    ModuleSummaryInput,
    ModuleSummaryPreparation,
    ModuleSummaryRequest,
    PendingModuleSummary,
    SourceModuleSummaryRequest,
    SourceSummaryInput,
    SummaryInput,
    query_runtime_identity,
)
from nominal_refactor_advisor.query_records import (
    AccessMode,
    CallSiteTuple,
    ClassMemberTuple,
    FieldAccessTuple,
    QueryClassRecord,
    QueryModuleRecord,
    QuerySymbolRecord,
    ReferenceSiteTuple,
    ResolvedFieldAccessTuple,
    _CALLABLE_MEMBER_KINDS,
    iterated_type,
    mapping_value_type,
    _CLASS_FACTORY_METHOD_PREFIXES,
    _EXTERNAL_BASE_SKIP_NAMES,
    _FAMILY_ITER_METHOD_NAMES,
    query_cache_revision,
    _declared_words,
    _suggest_close_names,
)
from nominal_refactor_advisor.query_syntax import (
    QuerySourceSnapshot,
    QuerySourceText,
    QuerySyntaxInput,
    _RootSyntaxStamps,
    _SourceSyntaxStamp,
)
from nominal_refactor_advisor.source_identity import (
    PythonSourcePathDiscovery,
    PythonSourcePathPolicy,
    SourceRoot,
)
from nominal_refactor_advisor.worker_plan import ReceivingAnalysisWorkerPlan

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


def _c3_merge(sequences: list[list[str]]) -> tuple[str, ...] | None:
    """Standard C3 linearization merge; returns None on inconsistent hierarchy."""

    merged, _stuck = _c3_merge_checked(sequences)
    return merged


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


_ENSURED_SHARD_DIRS: set[Path] = set()


def _sharded_cache_path(directory: Path, bucket: str, cache_key: str) -> Path:
    return directory / bucket / cache_key[:2] / f"{cache_key}.pkl"


def _write_pickle_atomic(
    path: Path, payload: object, ensured_dirs: set[Path] | None = None
) -> None:
    parent = path.parent
    if ensured_dirs is None or parent not in ensured_dirs:
        parent.mkdir(parents=True, exist_ok=True)
        if ensured_dirs is not None:
            ensured_dirs.add(parent)
    raw = pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)
    temporary = tempfile.NamedTemporaryFile(
        dir=parent, prefix=path.name, suffix=".tmp", delete=False
    )
    tmp_path = Path(temporary.name)
    try:
        with temporary:
            temporary.write(raw)
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


class _QuerySummarySqliteStore:
    """Per-cache-dir WAL SQLite blob store for query summaries, syntax, and external classes.

    Replaces thousands of individual `.pkl` file opens across 256 shard directories with one
    chunked SQLite batch query per load and one atomic transaction per batch write. Connections
    are keyed by `(os.getpid(), directory)` so forked workers never inherit parent handles.
    """

    DB_FILENAME: ClassVar[str] = "summaries.sqlite3"
    _CHUNK_SIZE: ClassVar[int] = 500
    _SCHEMA_SQL: ClassVar[str] = (
        "CREATE TABLE IF NOT EXISTS records ("
        "bucket TEXT NOT NULL, "
        "cache_key TEXT NOT NULL, "
        "payload BLOB NOT NULL, "
        "PRIMARY KEY (bucket, cache_key)"
        ") WITHOUT ROWID"
    )
    _conns: ClassVar[dict[tuple[int, Path], sqlite3.Connection]] = {}
    _initialized_dbs: ClassVar[set[tuple[int, Path]]] = set()

    @classmethod
    def close_all(cls) -> None:
        """Close cached connections in this process before `fork()` so children never inherit WAL FDs."""
        pid = os.getpid()
        for key in tuple(cls._conns):
            if key[0] != pid:
                continue
            conn = cls._conns.pop(key)
            cls._initialized_dbs.discard(key)
            try:
                conn.close()
            except sqlite3.Error:
                pass

    @classmethod
    def _connect(cls, directory: Path, *, create: bool) -> sqlite3.Connection | None:
        key = (os.getpid(), directory)
        conn = cls._conns.get(key)
        if conn is not None:
            if create and key not in cls._initialized_dbs:
                try:
                    conn.execute("PRAGMA journal_mode=WAL")
                    conn.execute("PRAGMA synchronous=NORMAL")
                    conn.execute(cls._SCHEMA_SQL)
                    cls._initialized_dbs.add(key)
                except sqlite3.Error:
                    return None
            return conn
        db_path = directory / cls.DB_FILENAME
        if not create and not db_path.is_file():
            return None
        try:
            if create:
                directory.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(str(db_path), timeout=30.0, isolation_level=None)
            conn.execute("PRAGMA busy_timeout=30000")
            if create:
                conn.execute("PRAGMA journal_mode=WAL")
                conn.execute("PRAGMA synchronous=NORMAL")
                conn.execute(cls._SCHEMA_SQL)
                cls._initialized_dbs.add(key)
            cls._conns[key] = conn
            return conn
        except (sqlite3.Error, OSError):
            return None

    @classmethod
    def load_many(
        cls, directory: Path, keys: Sequence[tuple[str, str]]
    ) -> dict[tuple[str, str], bytes]:
        if not keys:
            return {}
        conn = cls._connect(directory, create=False)
        if conn is None:
            return {}
        by_bucket: dict[str, list[str]] = defaultdict(list)
        for bucket, cache_key in keys:
            by_bucket[bucket].append(cache_key)
        found: dict[tuple[str, str], bytes] = {}
        try:
            for bucket, bucket_keys in by_bucket.items():
                for start in range(0, len(bucket_keys), cls._CHUNK_SIZE):
                    chunk = bucket_keys[start : start + cls._CHUNK_SIZE]
                    placeholders = ",".join("?" * len(chunk))
                    rows = conn.execute(
                        f"SELECT cache_key, payload FROM records "
                        f"WHERE bucket = ? AND cache_key IN ({placeholders})",
                        (bucket, *chunk),
                    )
                    for cache_key, payload in rows:
                        found[(bucket, cache_key)] = bytes(payload)
        except sqlite3.Error:
            return found
        return found

    @classmethod
    def load_one(cls, directory: Path, bucket: str, cache_key: str) -> bytes | None:
        conn = cls._connect(directory, create=False)
        if conn is None:
            return None
        try:
            row = conn.execute(
                "SELECT payload FROM records WHERE bucket = ? AND cache_key = ?",
                (bucket, cache_key),
            ).fetchone()
        except sqlite3.Error:
            return None
        return None if row is None else bytes(row[0])

    @classmethod
    def store_many(
        cls, directory: Path, rows: Sequence[tuple[str, str, bytes]]
    ) -> bool:
        if not rows:
            return True
        for attempt in range(2):
            conn = cls._connect(directory, create=True)
            if conn is None:
                return False
            try:
                conn.execute("BEGIN IMMEDIATE")
                conn.executemany(
                    "INSERT OR REPLACE INTO records (bucket, cache_key, payload) VALUES (?, ?, ?)",
                    rows,
                )
                conn.execute("COMMIT")
                return True
            except sqlite3.Error as exc:
                try:
                    conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                if attempt == 0:
                    # Reopen connection cleanly on transient WAL/lock failure before retrying once.
                    key = (os.getpid(), directory)
                    stale = cls._conns.pop(key, None)
                    cls._initialized_dbs.discard(key)
                    if stale is not None:
                        try:
                            stale.close()
                        except sqlite3.Error:
                            pass
                    continue
                CliProgress.phase(
                    f"Warning: summary SQLite write failed for {len(rows)} record(s): {exc}"
                )
                return False
        return False


class _ModuleSummaries:
    """One compilation authority, also used when persistence is disabled."""

    def __init__(self) -> None:
        self.hit_count = 0
        self.compiled_count = 0
        self.parsed_count = 0
        self._syntax: dict[str, bytes] = {}
        self._trees: dict[str, ast.Module] = {}

    def get(self, inputs: SummaryInput) -> ModuleSummary | None:
        return None

    def external_classes(self, source: ExternalModuleSource) -> ExternalModuleClasses | None:
        return source.compile()

    def syntax_for(self, inputs: QuerySyntaxInput) -> bytes:
        """Recover the original positioned syntax only when context changes."""
        return self._syntax[inputs.cache_key]

    def tree_for(self, snapshot: QuerySourceSnapshot) -> ast.Module:
        """Retain only syntax explicitly requested for source rendering."""
        key = snapshot.syntax_input.cache_key
        if key not in self._trees:
            self._trees[key] = snapshot.recover_snapshot_tree(self.syntax_for)
        return self._trees[key]

    def source_inputs_for(
        self, identity: PythonModulePathIdentity, roots: frozenset[str], *, source_digest: str
    ) -> SourceSummaryInput:
        return SourceSummaryInput.from_source(
            identity, roots, source_digest=source_digest,
            producer_revision=query_cache_revision(_summarize_module.__module__),
        )

    def inputs_for(
        self, identity: PythonModulePathIdentity, syntax_digest: str, roots: frozenset[str],
        *, source_digest: str,
    ) -> ModuleSummaryInput:
        return ModuleSummaryInput.from_digest(
            identity, syntax_digest, roots, source_digest=source_digest,
            producer_revision=query_cache_revision(_summarize_module.__module__),
        )

    def prepare_tree(
        self, identity: PythonModulePathIdentity, tree: ast.Module, roots: frozenset[str],
        *, source_text: QuerySourceText,
    ) -> tuple[ModuleSummaryInput, ModuleSummaryPreparation]:
        syntax = ModuleSummaryInput.syntax_bytes(tree)
        inputs = self.inputs_for(
            identity, hashlib.sha256(syntax).hexdigest(), roots, source_digest=source_text.digest
        )
        summary = self.get(inputs)
        return inputs, summary if summary is not None else ModuleSummaryRequest(
            inputs=inputs, syntax=syntax, source_text=source_text
        )

    def prepare_all(
        self, sources: Sequence[_QuerySource], roots: frozenset[str]
    ) -> tuple[ModuleSummaryPreparation, ...]:
        return tuple(source.prepare_summary(self, roots) for source in sources)

    def worker_compiler(self) -> Callable[[PendingModuleSummary], CompiledModuleSummary]:
        return compile_summary_request

    def publish_compiled(self, summary: ModuleSummary, syntax: bytes) -> None:
        if syntax:
            self._syntax[summary.inputs.cache_key] = syntax

    def before_parallel_compile(self) -> None:
        """Hook before forking worker processes for independent module compilation."""

    def flush_published(self) -> None:
        """Persist any staged compiled records."""

    def complete(
        self, preparations: Sequence[ModuleSummaryPreparation],
    ) -> tuple[ModuleSummary, ...]:
        """Only misses enter the bounded worker plan; publish in one batched transaction."""
        requests = {
            request.inputs: request
            for preparation in preparations
            for request in preparation.pending()
        }
        CliProgress.phase(
            f"Summaries: {len(preparations)} modules; {len(requests)} need compilation"
        )
        if not requests:
            return tuple(preparation.finish({}) for preparation in preparations)
        self.before_parallel_compile()
        plan = ReceivingAnalysisWorkerPlan(
            0,
            len(requests),
            minimum_auto_work_items=32,
            max_auto_worker_count=min(6, max(1, len(requests) // 24)),
        )
        results = plan.map(self.worker_compiler(), requests.values())
        compiled: dict[SummaryInput, ModuleSummary] = {}
        for request, result in zip(requests.values(), results, strict=True):
            summary = result.summary
            request.inputs.verify_compiled(summary, result.syntax)
            self.publish_compiled(summary, result.syntax)
            self.compiled_count += 1
            self.parsed_count += request.parsed_source_count
            compiled[request.inputs] = summary
        self.flush_published()
        return tuple(preparation.finish(compiled) for preparation in preparations)

    def report_reads(self) -> None:
        """Nonpersistent queries perform no cached record reads."""

    def root_stamps(self, root: Path, include_tests: bool) -> _RootSyntaxStamps:
        return _RootSyntaxStamps({})

    def save_root_stamps(self, root: Path, include_tests: bool, stamps: _RootSyntaxStamps) -> None:
        """Nonpersistent queries publish no disk syntax stamps."""


@dataclass
class _CacheReadStats:
    lookups: int = 0
    seconds: float = 0.0
    reported_at: float = field(default_factory=time.perf_counter)
    report_interval: ClassVar[float] = 1.0

    def observe(self, path: Path, started: float) -> None:
        now = time.perf_counter()
        elapsed = now - started
        self.lookups += 1
        self.seconds += elapsed
        if elapsed >= self.report_interval:
            CliProgress.phase(f"Slow cache record: {path} ({elapsed:.3f}s)")
        if now - self.reported_at >= self.report_interval:
            self.report()

    def report(self) -> None:
        CliProgress.phase(f"Cache reads: {self.lookups} record lookups in {self.seconds:.3f}s")
        self.reported_at = time.perf_counter()


class _CachedModuleSummaries(_ModuleSummaries):
    def __init__(self, directory: Path) -> None:
        super().__init__()
        self.directory = directory
        self.read_stats = _CacheReadStats()
        self._prefetched_blobs: dict[tuple[str, str], bytes] | None = None
        self._prefetched_keys: frozenset[tuple[str, str]] | None = None
        self._backfill_rows: list[tuple[str, str, bytes]] = []
        self._pending_store_rows: list[tuple[str, str, bytes]] = []

    def before_parallel_compile(self) -> None:
        _QuerySummarySqliteStore.close_all()

    def report_reads(self) -> None:
        self.read_stats.report()

    def _syntax_path(self, inputs: QuerySyntaxInput) -> Path:
        return _sharded_cache_path(self.directory, "syntax-v2", inputs.cache_key)

    def syntax_for(self, inputs: QuerySyntaxInput) -> bytes:
        blob = _QuerySummarySqliteStore.load_one(self.directory, "syntax-v2", inputs.cache_key)
        if blob is not None:
            raw: object = pickle.loads(blob)
            if not isinstance(raw, bytes):
                raise TypeError(f"Invalid syntax certificate for {inputs.cache_key}")
            return raw
        path = self._syntax_path(inputs)
        raw_bytes = path.read_bytes()
        raw = pickle.loads(raw_bytes)
        if not isinstance(raw, bytes):
            raise TypeError(f"Invalid syntax certificate at {path}")
        _QuerySummarySqliteStore.store_many(
            self.directory, (("syntax-v2", inputs.cache_key, raw_bytes),)
        )
        return raw

    def _decode_record[Record](
        self, raw_bytes: bytes, record_type: type[Record], source_label: object
    ) -> Record:
        raw: object = pickle.loads(raw_bytes)
        if not isinstance(raw, record_type):
            raise TypeError(f"Invalid {record_type.__name__} at {source_label}")
        return raw

    def _read_record[Record](
        self, bucket: str, cache_key: str, record_type: type[Record]
    ) -> Record | None:
        started = time.perf_counter()
        key = (bucket, cache_key)
        path = _sharded_cache_path(self.directory, bucket, cache_key)
        try:
            if (
                self._prefetched_blobs is not None
                and self._prefetched_keys is not None
                and key in self._prefetched_keys
            ):
                blob = self._prefetched_blobs.get(key)
            else:
                blob = _QuerySummarySqliteStore.load_one(self.directory, bucket, cache_key)
            if blob is not None:
                return self._decode_record(blob, record_type, f"sqlite:{bucket}:{cache_key}")
            try:
                raw_bytes = path.read_bytes()
            except FileNotFoundError:
                return None
            record = self._decode_record(raw_bytes, record_type, path)
            self._backfill_rows.append((bucket, cache_key, raw_bytes))
            return record
        finally:
            self.read_stats.observe(path, started)

    def get(self, inputs: SummaryInput) -> ModuleSummary | None:
        raw = self._read_record(inputs.cache_bucket_name, inputs.cache_key, ModuleSummary)
        if raw is None:
            return None
        if raw.inputs != inputs:
            raise ValueError(f"Module summary input mismatch for {inputs.cache_key}")
        if raw.source_text.digest != inputs.source_digest:
            raise ValueError(f"Module summary source mismatch for {inputs.cache_key}")
        return raw

    def prepare_all(
        self, sources: Sequence[_QuerySource], roots: frozenset[str]
    ) -> tuple[ModuleSummaryPreparation, ...]:
        prefetch_keys: list[tuple[str, str]] = []
        seen_keys: set[tuple[str, str]] = set()
        for source in sources:
            prefetched_input = source.prefetched_inputs(self, roots)
            if prefetched_input is None:
                continue
            key = (prefetched_input.cache_bucket_name, prefetched_input.cache_key)
            if key not in seen_keys:
                seen_keys.add(key)
                prefetch_keys.append(key)
        self._prefetched_blobs = _QuerySummarySqliteStore.load_many(self.directory, prefetch_keys)
        self._prefetched_keys = frozenset(seen_keys)
        self._backfill_rows = []
        try:
            return super().prepare_all(sources, roots)
        finally:
            self._prefetched_blobs = None
            self._prefetched_keys = None
            if self._backfill_rows:
                _QuerySummarySqliteStore.store_many(self.directory, self._backfill_rows)
                self._backfill_rows = []

    def publish_compiled(self, summary: ModuleSummary, syntax: bytes) -> None:
        for bucket, cache_key, payload in summary.inputs.cache_records(summary, syntax):
            self._pending_store_rows.append(
                (bucket, cache_key, pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL))
            )

    def flush_published(self) -> None:
        if self._pending_store_rows:
            _QuerySummarySqliteStore.store_many(self.directory, self._pending_store_rows)
            self._pending_store_rows = []

    def external_classes(self, source: ExternalModuleSource) -> ExternalModuleClasses | None:
        raw = self._read_record("external-v2", source.inputs.cache_token, ExternalModuleClasses)
        if raw is not None:
            if raw.inputs != source.inputs:
                raise ValueError(f"External module input mismatch for {source.inputs.cache_token}")
            if raw.source_text.digest != source.inputs.source_digest:
                raise ValueError(f"External module source mismatch for {source.inputs.cache_token}")
            if self._backfill_rows:
                _QuerySummarySqliteStore.store_many(self.directory, self._backfill_rows)
                self._backfill_rows = []
            return raw
        compiled = super().external_classes(source)
        if compiled is not None:
            _QuerySummarySqliteStore.store_many(
                self.directory,
                (
                    (
                        "external-v2",
                        source.inputs.cache_token,
                        pickle.dumps(compiled, protocol=pickle.HIGHEST_PROTOCOL),
                    ),
                ),
            )
        return compiled

    def _root_path(self, root: Path, include_tests: bool) -> Path:
        identity = (
            str(root), include_tests,
            query_cache_revision(_SourceSyntaxStamp.__module__), query_runtime_identity(),
        )
        key = hashlib.sha256(pickle.dumps(identity, protocol=pickle.HIGHEST_PROTOCOL)).hexdigest()
        return _sharded_cache_path(self.directory, "roots-v2", key)

    def root_stamps(self, root: Path, include_tests: bool) -> _RootSyntaxStamps:
        path = self._root_path(root, include_tests)
        try:
            raw: object = pickle.loads(path.read_bytes())
        except FileNotFoundError:
            return _RootSyntaxStamps({})
        if not isinstance(raw, _RootSyntaxStamps):
            raise TypeError(f"Invalid root syntax stamps at {path}")
        return raw

    def save_root_stamps(self, root: Path, include_tests: bool, stamps: _RootSyntaxStamps) -> None:
        CliProgress.phase(f"Publishing root cache: {root}")
        _write_pickle_atomic(
            self._root_path(root, include_tests), stamps, _ENSURED_SHARD_DIRS
        )


@dataclass(frozen=True)
class _BoundQuerySummary:
    record: QueryModuleRecord
    summary: ModuleSummary


class _QuerySource(ABC):
    def __init__(self, identity: PythonModulePathIdentity, source_path: str) -> None:
        self.identity = identity
        self.source_path = source_path

    def prefetched_inputs(
        self, summaries: _ModuleSummaries, roots: frozenset[str],
    ) -> SummaryInput | None:
        """Return the likely cache key ahead of `prepare_summary` for batched SQLite lookup."""
        del summaries, roots
        return None

    @abstractmethod
    def prepare_summary(
        self, summaries: _ModuleSummaries, roots: frozenset[str],
    ) -> ModuleSummaryPreparation:
        """Authenticate this source before independent compilation starts."""

    @property
    def mtime_ns(self) -> int:
        return 0

    @property
    @abstractmethod
    def byte_size(self) -> int: ...

    def bind(self, summary: ModuleSummary) -> _BoundQuerySummary:
        return _BoundQuerySummary(
            summary.at_source(self.source_path, mtime_ns=self.mtime_ns, byte_size=self.byte_size),
            summary,
        )


class _DiskQuerySource(_QuerySource):
    def __init__(self, identity: PythonModulePathIdentity, stamps: _RootSyntaxStamps) -> None:
        super().__init__(identity, identity.resolved_file_path)
        self.stamps = stamps

    @cached_property
    def source_stat(self) -> os.stat_result:
        """One disk reader's observed stamp, shared by authentication and binding."""
        return self.identity.path.stat()

    @property
    def mtime_ns(self) -> int:
        return self.source_stat.st_mtime_ns

    @property
    def byte_size(self) -> int:
        return self.source_stat.st_size

    @cached_property
    def _disk_source_text(self) -> QuerySourceText:
        return QuerySourceText.read(self.identity.path)

    def prefetched_inputs(
        self, summaries: _ModuleSummaries, roots: frozenset[str],
    ) -> SummaryInput | None:
        stat = self.source_stat
        stamp = self.stamps.sources.get(self.source_path)
        if stamp is not None and stamp.matches(stat.st_mtime_ns, stat.st_size):
            digest = stamp.source_digest
        else:
            digest = self._disk_source_text.digest
        return summaries.source_inputs_for(
            self.identity, roots, source_digest=digest
        )

    def prepare_summary(
        self, summaries: _ModuleSummaries, roots: frozenset[str],
    ) -> ModuleSummaryPreparation:
        stat = self.source_stat
        stamp = self.stamps.sources.get(self.source_path)
        if stamp is not None and stamp.matches(stat.st_mtime_ns, stat.st_size):
            inputs = summaries.source_inputs_for(
                self.identity, roots, source_digest=stamp.source_digest
            )
            summary = summaries.get(inputs)
            if summary is not None:
                return summary
        source_text = self._disk_source_text
        inputs = summaries.source_inputs_for(
            self.identity, roots, source_digest=source_text.digest
        )
        summary = summaries.get(inputs)
        if summary is not None:
            return summary
        return SourceModuleSummaryRequest(
            inputs=inputs, source_text=source_text, source_path=self.source_path,
        )

    def bind(self, summary: ModuleSummary) -> _BoundQuerySummary:
        self.stamps.sources[self.source_path] = _SourceSyntaxStamp(
            self.mtime_ns, self.byte_size, summary.inputs.source_digest,
        )
        return super().bind(summary)


class _CapturedSourceTextBase(_QuerySource):
    """Shared identity and size handling for in-memory captured modules."""

    def __init__(self, module: SourceModule | ParsedModule) -> None:
        if not module.path.is_absolute():
            raise ValueError(f"Captured source identity must be absolute: {module.path}")
        # The capture owner already fixed this logical identity. Resolving it
        # again would read symlinks from a live checkout after admission.
        super().__init__(
            PythonModulePathIdentity(module.path, module.module_name), module.path.as_posix()
        )
        self._source_text = module.source

    @property
    def byte_size(self) -> int:
        return len(self._source_text.encode("utf-8"))


class _CapturedQuerySource(_CapturedSourceTextBase):
    def __init__(self, module: ParsedModule) -> None:
        super().__init__(module)
        self.module = module

    def prepare_summary(
        self, summaries: _ModuleSummaries, roots: frozenset[str],
    ) -> ModuleSummaryPreparation:
        _inputs, summary = summaries.prepare_tree(
            self.identity, self.module.module, roots, source_text=QuerySourceText(self._source_text)
        )
        return summary


class CapturedSourceQuerySource(_CapturedSourceTextBase):
    """A captured module whose AST is uniquely fixed by its immutable source text.

    `(source_digest, interpreter)` fixes its AST uniquely, so it shares the
    `SourceSummaryInput` (`context-v2`) cache with disk readers without parsing
    or pickling AST syntax certificates on warm lookups.
    """

    @cached_property
    def _query_source_text(self) -> QuerySourceText:
        return QuerySourceText(self._source_text)

    def prefetched_inputs(
        self, summaries: _ModuleSummaries, roots: frozenset[str],
    ) -> SummaryInput | None:
        return summaries.source_inputs_for(
            self.identity, roots, source_digest=self._query_source_text.digest
        )

    def prepare_summary(
        self, summaries: _ModuleSummaries, roots: frozenset[str],
    ) -> ModuleSummaryPreparation:
        source_text = self._query_source_text
        inputs = summaries.source_inputs_for(
            self.identity, roots, source_digest=source_text.digest
        )
        summary = summaries.get(inputs)
        if summary is not None:
            return summary
        return SourceModuleSummaryRequest(
            inputs=inputs, source_text=source_text, source_path=self.source_path,
        )


class _RecordedQuerySource(_QuerySource):
    """An existing reader retains its syntax certificate for context changes."""

    def __init__(self, record: QueryModuleRecord, summary: ModuleSummary) -> None:
        super().__init__(
            PythonModulePathIdentity(Path(record.source_path), record.import_name), record.source_path
        )
        self.record = record
        self.summary = summary

    @property
    def mtime_ns(self) -> int:
        return self.record.mtime_ns

    @property
    def byte_size(self) -> int:
        return self.record.byte_size

    def bind(self, summary: ModuleSummary) -> _BoundQuerySummary:
        if summary is self.summary:
            return _BoundQuerySummary(self.record, summary)
        return super().bind(summary)

    def prepare_summary(
        self, summaries: _ModuleSummaries, roots: frozenset[str],
    ) -> ModuleSummaryPreparation:
        if self.summary.inputs.repo_roots == roots:
            return self.summary
        inputs = self.summary.inputs.recontext_inputs(self.identity, roots)
        summary = summaries.get(inputs)
        if summary is None:
            return self.summary.inputs.recontext_request(
                inputs, self.summary, summaries.syntax_for, self.source_path
            )
        return summary


@dataclass(frozen=True)
class QueryIndexIdentity:
    """The complete recorded reader inputs of one captured query index."""

    root: Path
    include_tests: bool
    modules: tuple[QueryModuleRecord, ...]
    references: tuple[tuple[str, tuple[ReferenceSiteTuple, ...]], ...]
    fields: tuple[tuple[str, tuple[FieldAccessTuple, ...]], ...]
    calls: tuple[tuple[str, tuple[CallSiteTuple, ...]], ...]


@dataclass(frozen=True)
class RepositoryQueryIndex:
    """Incrementally cached static repository index backing all `nra query` verbs."""

    root: Path
    modules: tuple[QueryModuleRecord, ...]
    cache_hit_count: int
    parsed_count: int
    load_seconds: float
    include_tests: bool
    _summaries: Mapping[str, ModuleSummary]
    _summary_authority: _ModuleSummaries
    _source_bases: tuple[Path, ...] = ()

    def captured_identity(self) -> QueryIndexIdentity:
        """Freeze actual module records and all reader shards without rereading sources."""
        return QueryIndexIdentity(
            root=self.root,
            include_tests=self.include_tests,
            modules=self.modules,
            references=tuple(self.references_by_path.items()),
            fields=tuple(self.field_accesses_by_path.items()),
            calls=tuple(self.call_sites_by_path.items()),
        )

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
    ) -> RepositoryQueryIndex:
        """Read the live root; supplied ASTs replace their disk readers before compilation."""
        t0 = time.perf_counter()
        resolved_root = SourceRoot.admit(root).resolved_root
        CliProgress.phase(f"Loading sources and cache: {resolved_root}")
        summaries = cls._summary_store(use_cache, cache_dir)
        stamps = summaries.root_stamps(resolved_root, include_tests)
        stamps_before = dict(stamps.sources)
        bases = cls.vendored_import_bases(resolved_root)
        policy = PythonSourcePathPolicy(include_tests=include_tests)
        import_roots = {
            path: base
            for base in bases
            for path in PythonSourcePathDiscovery(base, source_policy=policy).paths()
        }
        discovered_paths = (
            *PythonSourcePathDiscovery(resolved_root, source_policy=policy).paths(),
            *import_roots,
        )
        import_root = resolved_root.parent if resolved_root.is_file() else resolved_root
        sources: dict[str, _QuerySource] = {}
        source: _QuerySource
        overlaid_by_path: dict[str, ParsedModule] = {}
        for module in parsed_modules:
            overlaid_by_path[module.path.as_posix()] = module
            overlaid_by_path[module.resolved_file_path] = module
        for path in discovered_paths:
            overlaid = overlaid_by_path.get(str(path))
            if overlaid is not None:
                source = parsed_source_type(overlaid)
            else:
                source = _DiskQuerySource(
                    PythonModulePathIdentity.from_path(path, import_roots.get(path, import_root)),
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
            )

        return PythonModuleInputs.current().query_reader(
            root, PythonSourcePathPolicy(include_tests=include_tests),
            lambda: cls.load(
                root, include_tests=include_tests, use_cache=use_cache,
                cache_dir=cache_dir, parsed_modules=parsed_modules,
                parsed_source_type=parsed_source_type,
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
    ) -> RepositoryQueryIndex:
        """Compile the COMPLETE captured reader domain in one pass, without source filesystem access.

        The capture owner supplies already-absolute logical identities, the full
        filtered primary/context roster, and its known vendored source bases.
        Overlay modules replace matching paths in place and append new paths in
        overlay order before the single compilation pass.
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
        )

    @classmethod
    def _from_sources(
        cls, root: Path, sources: Sequence[_QuerySource], roots: frozenset[str],
        summaries: _ModuleSummaries, *, include_tests: bool, started: float,
        source_bases: tuple[Path, ...],
    ) -> RepositoryQueryIndex:
        hits_before = summaries.hit_count
        parsed_before = summaries.parsed_count
        admitted_sources = tuple(sources)
        CliProgress.phase(f"Checking summary cache: {len(admitted_sources)} modules")
        with suspend_cyclic_gc():
            preparations = summaries.prepare_all(admitted_sources, roots)
            summaries.hit_count += sum(
                1 for preparation in preparations if not preparation.pending()
            )
            summaries.report_reads()
            compiled = summaries.complete(preparations)
            del preparations
            bound = tuple(
                source.bind(summary) for source, summary in zip(admitted_sources, compiled, strict=True)
            )
            return cls(
                root=root,
                modules=tuple(item.record for item in bound),
                cache_hit_count=summaries.hit_count - hits_before,
                parsed_count=summaries.parsed_count - parsed_before,
                load_seconds=time.perf_counter() - started,
                include_tests=include_tests,
                _summaries={item.record.source_path: item.summary for item in bound},
                _summary_authority=summaries,
                _source_bases=source_bases,
            )

    def with_parsed_modules(self, modules: Sequence[ParsedModule]) -> RepositoryQueryIndex:
        """Overlay captures; reclassify EVERY reader if the namespace changes.

        Existing readers retain positioned syntax certificates, so even a context
        change cannot send this projection back to live source files.
        """
        started = time.perf_counter()
        sources: dict[str, _QuerySource] = {
            record.source_path: _RecordedQuerySource(record, self._summaries[record.source_path])
            for record in self.modules
        }
        for module in modules:
            source = _CapturedQuerySource(module)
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
    def _class_member_types_memo(self) -> dict[str, dict[str, tuple[str, str]]]:
        return {}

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

    def class_member_types(self, cls_fqn: str) -> Mapping[str, tuple[str, str]]:
        """MRO-resolved `{member_name: (value_type_fqn, elem_type_fqn)}` for `cls_fqn`."""

        memo = self._class_member_types_memo
        cached = memo.get(cls_fqn)
        if cached is not None:
            return cached
        merged: dict[str, tuple[str, str]] = {}
        memo[cls_fqn] = merged
        for anc_fqn in reversed(self.c3_mro(cls_fqn)):
            for member_name, val_t, elem_t in self._own_member_types(anc_fqn):
                prev_val, prev_elem = merged.get(member_name, ("", ""))
                merged[member_name] = (val_t or prev_val, elem_t or prev_elem)
        return merged

    def descriptor_value_type(self, cls_fqn: str) -> str:
        """What reading a class-body attribute holding a `cls_fqn` yields: the return annotation
        of the class's `__get__` when it is a descriptor (`_SubPath.__get__ -> Path` makes
        `PipelineLayout.stage2_receipt.name` a `Path` read), else `cls_fqn` itself."""

        if cls_fqn not in self.classes_by_fqn:
            return cls_fqn
        bound, _elem = self.class_member_types(cls_fqn).get("__get__", ("", ""))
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
    def signatures(self) -> dict[str, tuple[frozenset[str], bool]]:
        """Function fqn -> (names a call may pass by keyword, whether `**kwargs` takes any)."""
        return {
            func_fqn: (frozenset(names), accepts_any)
            for mod in self.modules
            for func_fqn, names, accepts_any, *_leading in mod.signatures
        }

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
        self, owner_key: str, member: str, params: Mapping[str, str] | None = None
    ) -> tuple[str, str, bool]:
        """(function fqn, receiver class, whether `self` binds implicitly) a recorded call
        reaches, with an empty function when the callee is unknown."""

        parameter_type = self._inferred_parameter_type if params is None else params.get
        if owner_key.startswith("@F:") and not member:
            target = owner_key[3:]
            cls_fqn = self._resolve_class_fqn(target) or ""
            return (
                (self._declaring_method(cls_fqn, "__init__"), cls_fqn, True)
                if cls_fqn
                else (target, "", False)
            )
        if owner_key.startswith("@C:"):
            cls_fqn = self._resolve_class_fqn(owner_key[3:]) or ""
            return (self._declaring_method(cls_fqn, member) if cls_fqn else "", cls_fqn, False)
        if owner_key.startswith("@S:"):
            found = self.method_owner(owner_key[3:], member, skip_self=True)
            return (f"{found[0].fqn}.{member}" if found else "", "", True)
        owner_type = self._resolve_chain(owner_key, parameter_type)
        cls_fqn = (self._resolve_class_fqn(owner_type) if owner_type else None) or ""
        return (self._declaring_method(cls_fqn, member) if cls_fqn else "", cls_fqn, True)

    @cached_property
    def inferred_param_types(self) -> dict[str, str]:
        """`func#param` -> the one class every call site passes for an unannotated parameter.

        A parameter gets a type only when every production call that binds it passes an
        argument of a resolved type and all of them agree; one unresolved or different argument
        leaves it untyped. Test modules don't vote: they pass fixtures and doubles, and the
        production callers define what the parameter receives. Arguments typed through other
        inferred parameters settle over a few rounds."""

        callers = tuple(
            mod for mod in self.modules
            if not PythonSourcePathPolicy.is_test_path(Path(mod.source_path))
        )
        param_sigs = self._param_signatures
        empty_params: dict[str, str] = {}
        static_callee_cache: dict[tuple[str, str], tuple[str, str, bool]] = {}
        static_arg_cache: dict[str, str] = {}

        def _param_for_callee(
            func_fqn: str, through_instance: bool, slot: str,
        ) -> str:
            signature = param_sigs.get(func_fqn)
            if signature is None:
                return ""
            positional, via_instance, via_class, untyped = signature
            if slot.startswith("kw="):
                name = slot[3:]
            else:
                position = int(slot) + (via_instance if through_instance else via_class)
                name = positional[position] if position < len(positional) else ""
            return f"{func_fqn}#{name}" if name in untyped else ""

        def _resolve_static_arg(arg_key: str) -> str:
            resolved = static_arg_cache.get(arg_key)
            if resolved is None:
                resolved = self._resolve_chain(arg_key, empty_params.get)
                static_arg_cache[arg_key] = resolved
            return resolved

        base_votes: dict[str, set[str]] = defaultdict(set)
        dynamic_arg_sites: list[tuple[str, str]] = []
        dynamic_owner_sites: list[tuple[str, str, str, str]] = []

        for mod in callers:
            for owner_key, member, slot, arg_key in mod.call_args:
                if owner_key.startswith("@P:"):
                    dynamic_owner_sites.append((owner_key, member, slot, arg_key))
                    continue
                callee_key = (owner_key, member)
                callee_info = static_callee_cache.get(callee_key)
                if callee_info is None:
                    callee_info = self.callee(owner_key, member, empty_params)
                    static_callee_cache[callee_key] = callee_info
                param = _param_for_callee(callee_info[0], callee_info[2], slot)
                if not param:
                    continue
                if arg_key.startswith("@P:"):
                    dynamic_arg_sites.append((param, arg_key))
                else:
                    base_votes[param].add(_resolve_static_arg(arg_key))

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
                    resolved = self._resolve_chain(arg_key, params.get)
                    round_arg_cache[arg_key] = resolved
                votes.setdefault(param, set()).add(resolved)
            if params and dynamic_owner_sites:
                round_callee_cache: dict[tuple[str, str], tuple[str, str, bool]] = {}
                for owner_key, member, slot, arg_key in dynamic_owner_sites:
                    callee_key = (owner_key, member)
                    callee_info = round_callee_cache.get(callee_key)
                    if callee_info is None:
                        callee_info = self.callee(owner_key, member, params)
                        round_callee_cache[callee_key] = callee_info
                    param = _param_for_callee(callee_info[0], callee_info[2], slot)
                    if not param or param in permanently_disqualified:
                        continue
                    existing = votes.get(param)
                    if existing is not None and (len(existing) > 1 or "" in existing):
                        continue
                    if arg_key.startswith("@P:"):
                        resolved = round_arg_cache.get(arg_key)
                        if resolved is None:
                            resolved = self._resolve_chain(arg_key, params.get)
                            round_arg_cache[arg_key] = resolved
                    else:
                        resolved = _resolve_static_arg(arg_key)
                    votes.setdefault(param, set()).add(resolved)
            settled = {
                param: next(iter(types))
                for param, types in votes.items()
                if len(types) == 1 and "" not in types
            }
            if settled == params:
                break
            params = settled
        return params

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

    def _resolve_chain(
        self, chain: str, parameter_type: Callable[[str, str], str],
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

        for hop in parts[1:]:
            container_hop = _ContainerHop.__registry__.get(hop)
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
                next_val, next_elem = self.class_member_types(resolved_cls).get(
                    attr_name, ("", "")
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
    def call_sites_by_path(self) -> Mapping[str, tuple[CallSiteTuple, ...]]:
        return {path: summary.call_sites for path, summary in self._summaries.items()}

    def relpath(self, source_path: str) -> str:
        path = Path(source_path)
        if self.root.as_posix() in self._summaries:
            if path == self.root:
                return path.name
            try:
                return str(path.relative_to(self.root.parent))
            except ValueError:
                return source_path
        try:
            return str(path.relative_to(self.root))
        except ValueError:
            return source_path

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
    def _module_parsed_sources_memo(self) -> dict[str, ParsedModule]:
        return {}

    def module_parsed_source(self, module_name: str) -> ParsedModule:
        """One canonical parse/fact owner over this index's authenticated snapshot."""
        if module_name not in self._module_parsed_sources_memo:
            snapshot = self.module_source_snapshot(module_name)
            self._module_parsed_sources_memo[module_name] = ParsedModule(
                path=Path(self.module_source_path(module_name)),
                module_name=module_name,
                module=self.module_source_tree(snapshot),
                source=snapshot.source_text.text,
            )
        return self._module_parsed_sources_memo[module_name]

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

    def internal_graph(
        self,
        *,
        include_local: bool = False,
    ) -> tuple[dict[str, tuple[str, ...]], dict[str, tuple[str, ...]]]:
        """Return `(upstream_by_mod, downstream_by_mod)` across internal modules."""

        known = set(self.modules_by_name)
        upstream: dict[str, set[str]] = {m: set() for m in known}
        downstream: dict[str, set[str]] = {m: set() for m in known}
        for mod in self.modules:
            targets = (
                mod.all_internal_imports if include_local else mod.internal_imports
            )
            for tgt in targets:
                if tgt in known and tgt != mod.import_name:
                    upstream[mod.import_name].add(tgt)
                    downstream[tgt].add(mod.import_name)
                else:
                    parent = tgt.rsplit(".", 1)[0] if "." in tgt else ""
                    if parent in known and parent != mod.import_name:
                        upstream[mod.import_name].add(parent)
                        downstream[parent].add(mod.import_name)
        return (
            {k: tuple(sorted(v)) for k, v in upstream.items()},
            {k: tuple(sorted(v)) for k, v in downstream.items()},
        )

    def shortest_internal_paths(
        self,
        start: str,
        *,
        include_local: bool = False,
    ) -> dict[str, tuple[str, ...]]:
        upstream, _ = self.internal_graph(include_local=include_local)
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
            for reference in refs_by_path.get(mod.source_path, ()):
                grouped[reference[0]].append((source_order, mod.source_path, reference))
                source_order += 1
        return {target: tuple(sites) for target, sites in grouped.items()}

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

    def _load_external_module_classes(
        self,
        module_name: str,
        parsed_cache: dict[str, ExternalModuleClasses],
    ) -> ExternalModuleClasses | None:
        cached = parsed_cache.get(module_name)
        if cached is not None:
            return cached
        src_path = InstalledModule.source_path(module_name, repo_root=self._external_repo_root)
        if src_path is None:
            return None
        source = ExternalModuleSource.capture(src_path, module_name)
        if source is None:
            return None
        entry = self._summary_authority.external_classes(source)
        if entry is None:
            return None
        parsed_cache[module_name] = entry
        return entry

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

        while queue:
            ref = queue.popleft()
            if ref in visited or "." not in ref:
                continue
            visited.add(ref)
            mod_name, cls_name = ref.rsplit(".", 1)
            if cls_name in _EXTERNAL_BASE_SKIP_NAMES:
                continue
            parsed = self._load_external_module_classes(mod_name, parsed_cache)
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
            isinstance(name, str)
            and name in self.index._recorded_accesses_by_name
            and bool(self._recorded(name))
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

    def __contains__(self, path: object) -> bool:
        return (
            isinstance(path, str)
            and path in self.index.field_accesses_by_path
            and bool(self._for_path(path))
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
