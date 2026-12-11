"""Stat-validated incremental repository index, C3 MRO, and cross-module receiver resolution."""

from __future__ import annotations

import ast
import contextlib
import hashlib
import os
import pickle
import subprocess
import tempfile
import time
from abc import ABC, abstractmethod
from collections import Counter, defaultdict, deque
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import cached_property
from pathlib import Path
from typing import ClassVar

from metaclass_registry import AutoRegisterMeta

from nominal_refactor_advisor.ast_tools import ParsedModule
from nominal_refactor_advisor.cache_paths import default_query_index_cache_dir
from nominal_refactor_advisor.declared_root import DeclaredRoot
from nominal_refactor_advisor.installed_source import InstalledModule
from nominal_refactor_advisor.python_module_identity import PythonModulePathIdentity
from nominal_refactor_advisor.query_ast import (
    _summarize_module,
    parse_external_module_classes,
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
from nominal_refactor_advisor.source_identity import (
    PythonSourcePathDiscovery,
    PythonSourcePathPolicy,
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


def _c3_merge(sequences: list[list[str]]) -> tuple[str, ...] | None:
    """Standard C3 linearization merge; returns None on inconsistent hierarchy."""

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
            return None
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
    return tuple(result)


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


def _load_core_cache(
    cache_path: Path,
    *,
    resolved_root: Path,
    include_tests: bool,
) -> dict[str, QueryModuleRecord]:
    if not cache_path.is_file():
        return {}
    try:
        raw = pickle.loads(cache_path.read_bytes())
    except (OSError, pickle.UnpicklingError, AttributeError, EOFError, ValueError):
        return {}
    match raw:
        case (schema_ver, root_str, cached_inc_tests, cached_mods):
            if schema_ver != query_cache_revision():
                return {}
            if root_str != str(resolved_root):
                return {}
            if cached_inc_tests != include_tests:
                return {}
            return {m.source_path: m for m in cached_mods}
        case _:
            return {}


def _load_shard_cache[ShardValueT](
    shard_path: Path,
    *,
    resolved_root: Path,
    include_tests: bool,
) -> dict[str, ShardValueT]:
    if not shard_path.is_file():
        return {}
    try:
        raw = pickle.loads(shard_path.read_bytes())
    except (OSError, pickle.UnpicklingError, AttributeError, EOFError, ValueError):
        return {}
    match raw:
        case (schema_ver, root_str, cached_inc_tests, mapping):
            if schema_ver != query_cache_revision():
                return {}
            if root_str != str(resolved_root):
                return {}
            if cached_inc_tests != include_tests:
                return {}
            return dict(mapping)
        case _:
            return {}


def _write_pickle_atomic(path: Path, payload: object) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_suffix(f".{os.getpid()}.tmp")
        tmp_path.write_bytes(pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL))
        os.replace(tmp_path, path)
    except OSError:
        pass


@dataclass(frozen=True, slots=True)
class _ShardCachePaths:
    core: Path
    refs: Path
    fields: Path
    calls: Path

    @classmethod
    def for_root(
        cls,
        resolved_root: Path,
        *,
        include_tests: bool,
        cache_dir: Path,
    ) -> _ShardCachePaths:
        digest = hashlib.sha256(
            f"{resolved_root}::tests={include_tests}".encode()
        ).hexdigest()[:20]
        prefix = f"v{query_cache_revision()}-{digest}"
        return cls(
            core=cache_dir / f"{prefix}.core.pkl",
            refs=cache_dir / f"{prefix}.refs.pkl",
            fields=cache_dir / f"{prefix}.fields.pkl",
            calls=cache_dir / f"{prefix}.calls.pkl",
        )

    def all_shards_exist(self) -> bool:
        return all(path.is_file() for path in (self.refs, self.fields, self.calls))


@dataclass(slots=True)
class _ShardCacheBundle:
    use_cache: bool
    refs: dict[str, tuple[ReferenceSiteTuple, ...]]
    fields: dict[str, tuple[FieldAccessTuple, ...]]
    calls: dict[str, tuple[CallSiteTuple, ...]]

    @classmethod
    def load(
        cls,
        paths: _ShardCachePaths,
        *,
        resolved_root: Path,
        include_tests: bool,
        use_cache: bool,
    ) -> _ShardCacheBundle:
        if not use_cache:
            return cls(use_cache=False, refs={}, fields={}, calls={})
        return cls(
            use_cache=True,
            refs=_load_shard_cache(
                paths.refs,
                resolved_root=resolved_root,
                include_tests=include_tests,
            ),
            fields=_load_shard_cache(
                paths.fields,
                resolved_root=resolved_root,
                include_tests=include_tests,
            ),
            calls=_load_shard_cache(
                paths.calls,
                resolved_root=resolved_root,
                include_tests=include_tests,
            ),
        )

    def needs_backfill(self, modules: Sequence[QueryModuleRecord]) -> bool:
        if not self.use_cache or not modules:
            return False
        return not all((self.refs, self.fields, self.calls))

    def missing_shard_for(self, source_path: str) -> bool:
        return not all(
            source_path in shard for shard in (self.refs, self.fields, self.calls)
        )

    def record_module(
        self,
        source_path: str,
        refs: tuple[ReferenceSiteTuple, ...],
        fields: tuple[FieldAccessTuple, ...],
        calls: tuple[CallSiteTuple, ...],
    ) -> None:
        self.refs[source_path] = refs
        self.fields[source_path] = fields
        self.calls[source_path] = calls

    def pruned_to(
        self,
        live_paths: set[str],
    ) -> tuple[
        dict[str, tuple[ReferenceSiteTuple, ...]],
        dict[str, tuple[FieldAccessTuple, ...]],
        dict[str, tuple[CallSiteTuple, ...]],
    ]:
        return (
            {k: v for k, v in self.refs.items() if k in live_paths},
            {k: v for k, v in self.fields.items() if k in live_paths},
            {k: v for k, v in self.calls.items() if k in live_paths},
        )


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
class _CapturedSummaryMatch:
    """A cold summary matched this exact captured module before projection."""

    module: ParsedModule
    repo_roots: frozenset[str]

    def matches(self, module: ParsedModule, repo_roots: frozenset[str]) -> bool:
        return self.module is module and self.repo_roots == repo_roots


@dataclass(frozen=True)
class RepositoryQueryIndex:
    """Incrementally cached static repository index backing all `nra query` verbs."""

    root: Path
    modules: tuple[QueryModuleRecord, ...]
    cache_hit_count: int
    parsed_count: int
    load_seconds: float
    include_tests: bool
    refs_cache_path: Path
    fields_cache_path: Path
    calls_cache_path: Path
    _inline_refs: Mapping[str, tuple[ReferenceSiteTuple, ...]] | None = None
    _inline_fields: Mapping[str, tuple[FieldAccessTuple, ...]] | None = None
    _inline_calls: Mapping[str, tuple[CallSiteTuple, ...]] | None = None
    _fresh_summary_matches: tuple[_CapturedSummaryMatch, ...] = ()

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

        vendored = [self.relpath(str(base)) for base in self.vendored_import_bases(self.root)]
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
    ) -> RepositoryQueryIndex:
        """Load every root reader, then apply the supplied captured sources.

        Reuse cold summaries only for matching positioned ASTs, module identity
        and repository context. Matches are consumed by the inline projection;
        neither captured sources nor their matches enter the disk cache.
        """
        t0 = time.perf_counter()
        captured_by_path = {module.resolved_file_path: module for module in parsed_modules}
        fresh_matches: list[_CapturedSummaryMatch] = []
        resolved_root = root.resolve()
        active_cache_dir = cache_dir if cache_dir else default_query_index_cache_dir()
        shard_paths = _ShardCachePaths.for_root(
            resolved_root,
            include_tests=include_tests,
            cache_dir=active_cache_dir,
        )

        policy = PythonSourcePathPolicy(include_tests=include_tests)
        import_roots = {
            path: base
            for base in cls.vendored_import_bases(resolved_root)
            for path in PythonSourcePathDiscovery(base, source_policy=policy).paths()
        }
        discovered_paths = (
            *PythonSourcePathDiscovery(resolved_root, source_policy=policy).paths(),
            *import_roots,
        )

        cached_by_path = (
            _load_core_cache(
                shard_paths.core,
                resolved_root=resolved_root,
                include_tests=include_tests,
            )
            if use_cache
            else {}
        )

        modules: list[QueryModuleRecord] = []
        misses: list[tuple[Path, str, int, int]] = []
        seen_paths: set[str] = set()
        cache_hits = 0

        for path in discovered_paths:
            fpath = path.as_posix()
            if fpath in seen_paths:
                continue
            seen_paths.add(fpath)
            try:
                st = os.stat(fpath)
            except OSError:
                continue
            existing = cached_by_path.get(fpath)
            if existing and existing.matches_stat(st.st_mtime_ns, st.st_size):
                modules.append(existing)
                cache_hits += 1
            else:
                misses.append((path, fpath, st.st_mtime_ns, st.st_size))

        deleted_any = len(cached_by_path) != (cache_hits + len(misses))
        shards_complete = use_cache and shard_paths.all_shards_exist()
        needs_rebuild = bool(misses) or deleted_any or not shards_complete

        inline_refs: dict[str, tuple[ReferenceSiteTuple, ...]] | None = None
        inline_fields: dict[str, tuple[FieldAccessTuple, ...]] | None = None
        inline_calls: dict[str, tuple[CallSiteTuple, ...]] | None = None
        parsed_count = 0

        if needs_rebuild:
            bundle = _ShardCacheBundle.load(
                shard_paths,
                resolved_root=resolved_root,
                include_tests=include_tests,
                use_cache=use_cache,
            )

            if bundle.needs_backfill(modules):
                for rec in modules:
                    if bundle.missing_shard_for(rec.source_path):
                        misses.append(
                            (
                                Path(rec.source_path),
                                rec.source_path,
                                rec.mtime_ns,
                                rec.byte_size,
                            )
                        )
                reparsing_paths = {m[1] for m in misses}
                modules = [m for m in modules if m.source_path not in reparsing_paths]
                cache_hits = len(modules)

            if misses:
                import_root = (
                    resolved_root.parent if resolved_root.is_file() else resolved_root
                )
                miss_identities = [
                    (
                        PythonModulePathIdentity.from_path(
                            path, import_roots.get(path, import_root)
                        ),
                        mtime_ns,
                        byte_size,
                    )
                    for path, _fpath, mtime_ns, byte_size in misses
                ]
                repo_roots = frozenset(
                    [
                        *(m.import_name.split(".", 1)[0] for m in modules),
                        *(
                            ident.import_name.split(".", 1)[0]
                            for ident, _, _ in miss_identities
                        ),
                    ]
                )
                for identity, mtime_ns, byte_size in miss_identities:
                    try:
                        text = identity.path.read_text(encoding="utf-8", errors="replace")
                        tree = ast.parse(text, filename=identity.resolved_file_path)
                        captured = captured_by_path.get(identity.resolved_file_path)
                        capture_match = (
                            _CapturedSummaryMatch(captured, repo_roots)
                            if captured is not None
                            and identity
                            == PythonModulePathIdentity(captured.path, captured.module_name)
                            and ast.dump(tree, include_attributes=True)
                            == ast.dump(captured.module, include_attributes=True)
                            else None
                        )
                        rec, refs, f_accesses, c_sites = _summarize_module(
                            identity,
                            tree,
                            mtime_ns=mtime_ns,
                            byte_size=byte_size,
                            repo_roots=repo_roots,
                        )
                    except SyntaxError:
                        continue
                    if capture_match is not None:
                        fresh_matches.append(capture_match)
                    modules.append(rec)
                    bundle.record_module(rec.source_path, refs, f_accesses, c_sites)
                    parsed_count += 1

            live_paths = {m.source_path for m in modules}
            pruned_refs, pruned_fields, pruned_calls = bundle.pruned_to(live_paths)

            if use_cache:
                header = (
                    query_cache_revision(),
                    str(resolved_root),
                    include_tests,
                )
                _write_pickle_atomic(shard_paths.core, (*header, tuple(modules)))
                _write_pickle_atomic(shard_paths.refs, (*header, pruned_refs))
                _write_pickle_atomic(shard_paths.fields, (*header, pruned_fields))
                _write_pickle_atomic(shard_paths.calls, (*header, pruned_calls))
            else:
                inline_refs = pruned_refs
                inline_fields = pruned_fields
                inline_calls = pruned_calls

        index = cls(
            root=resolved_root,
            modules=tuple(modules),
            cache_hit_count=cache_hits,
            parsed_count=parsed_count,
            load_seconds=time.perf_counter() - t0,
            include_tests=include_tests,
            refs_cache_path=shard_paths.refs,
            fields_cache_path=shard_paths.fields,
            calls_cache_path=shard_paths.calls,
            _inline_refs=inline_refs,
            _inline_fields=inline_fields,
            _inline_calls=inline_calls,
            _fresh_summary_matches=tuple(fresh_matches),
        )
        return index.with_parsed_modules(parsed_modules) if parsed_modules else index

    def with_parsed_modules(self, modules: Sequence[ParsedModule]) -> RepositoryQueryIndex:
        """Overlay a parsed source snapshot without rereading its files.

        Keep the root's complete reader domain, including tests, while source
        modules and dependency context supply the authoritative class bodies.
        Inline shards belong to this projection only; disk caches stay untouched.
        """
        records = {module.source_path: module for module in self.modules}
        references = dict(self.references_by_path)
        fields = dict(self.field_accesses_by_path)
        calls = dict(self.call_sites_by_path)
        repo_roots = frozenset(
            name.split(".", 1)[0]
            for name in (
                *(module.import_name for module in self.modules),
                *(module.module_name for module in modules),
            )
        )
        fresh_matches = {
            match.module.resolved_file_path: match for match in self._fresh_summary_matches
        }
        for module in modules:
            source_path = module.resolved_file_path
            match = fresh_matches.get(source_path)
            mtime_ns = 0
            byte_size = len(module.source.encode("utf-8"))
            if match is not None and match.matches(module, repo_roots):
                record = replace(records[source_path], mtime_ns=mtime_ns, byte_size=byte_size)
            else:
                record, refs, accesses, call_sites = _summarize_module(
                    PythonModulePathIdentity(module.path, module.module_name),
                    module.module,
                    mtime_ns=mtime_ns,
                    byte_size=byte_size,
                    repo_roots=repo_roots,
                )
                references[source_path] = refs
                fields[source_path] = accesses
                calls[source_path] = call_sites
            records[record.source_path] = record
        return replace(
            self,
            modules=tuple(records.values()),
            _inline_refs=references,
            _inline_fields=fields,
            _inline_calls=calls,
            _fresh_summary_matches=(),
        )

    @cached_property
    def references_by_path(self) -> Mapping[str, tuple[ReferenceSiteTuple, ...]]:
        if self._inline_refs is not None:
            return self._inline_refs
        return _load_shard_cache(
            self.refs_cache_path,
            resolved_root=self.root,
            include_tests=self.include_tests,
        )

    @cached_property
    def field_accesses_by_path(self) -> Mapping[str, tuple[FieldAccessTuple, ...]]:
        if self._inline_fields is not None:
            return self._inline_fields
        return _load_shard_cache(
            self.fields_cache_path,
            resolved_root=self.root,
            include_tests=self.include_tests,
        )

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
    def _receiver_chain_memo(self) -> dict[str, str]:
        return {}

    def class_member_types(self, cls_fqn: str) -> Mapping[str, tuple[str, str]]:
        """MRO-resolved `{member_name: (value_type_fqn, elem_type_fqn)}` for `cls_fqn`."""

        memo = self._class_member_types_memo
        cached = memo.get(cls_fqn)
        if cached is not None:
            return cached
        merged: dict[str, tuple[str, str]] = {}
        memo[cls_fqn] = merged
        for anc_fqn in reversed(self.c3_mro(cls_fqn)):
            anc_cls = self.classes_by_fqn.get(anc_fqn)
            if anc_cls is None:
                continue
            class_body = {member[0] for member in anc_cls.members if not member[5]}
            for member_name, val_t, elem_t in anc_cls.member_types:
                if member_name in class_body:
                    val_t = self.descriptor_value_type(val_t)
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

        if params is None:
            params = self.inferred_param_types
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
        owner_type = self._resolve_chain(owner_key, params)
        cls_fqn = (self._resolve_class_fqn(owner_type) if owner_type else None) or ""
        return (self._declaring_method(cls_fqn, member) if cls_fqn else "", cls_fqn, True)

    def _called_param(
        self, owner_key: str, member: str, slot: str, params: Mapping[str, str]
    ) -> str:
        """`func#param` the argument in `slot` binds, or empty when the callee is unknown."""

        func_fqn, _receiver, through_instance = self.callee(owner_key, member, params)
        signature = self._param_signatures.get(func_fqn)
        if signature is None:
            return ""
        positional, via_instance, via_class, untyped = signature
        if slot.startswith("kw="):
            name = slot[3:]
        else:
            position = int(slot) + (via_instance if through_instance else via_class)
            name = positional[position] if position < len(positional) else ""
        return f"{func_fqn}#{name}" if name in untyped else ""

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
        params: dict[str, str] = {}
        for _round in range(4):
            votes: dict[str, set[str]] = defaultdict(set)
            for mod in callers:
                for owner_key, member, slot, arg_key in mod.call_args:
                    param = self._called_param(owner_key, member, slot, params)
                    if param:
                        votes[param].add(self._resolve_chain(arg_key, params))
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
            cached = self._resolve_chain(chain, self.inferred_param_types)
            memo[chain] = cached
        return cached

    def _resolve_chain(self, chain: str, params: Mapping[str, str]) -> str:
        parts = chain.split("|")
        head = parts[0]
        cur_val = ""
        cur_elem = ""
        if head.startswith("@P:"):
            cur_val = params.get(head[3:], "")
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

    def accesses_by_name(
        self, *kinds: type[AccessMode]
    ) -> Mapping[str, tuple[ResolvedFieldAccessTuple, ...]]:
        """Member name -> its recorded accesses of `kinds`, receivers resolved."""
        memo = self._accesses_by_name_memo
        if kinds not in memo:
            memo[kinds] = {
                name: kept
                for name, sites in self.field_accesses_by_name.items()
                if (kept := tuple(site for site in sites if AccessMode.admits(site[3], kinds)))
            }
        return memo[kinds]

    def accesses_by_path(
        self, *kinds: type[AccessMode]
    ) -> Mapping[str, tuple[FieldAccessTuple, ...]]:
        """Source path -> its recorded accesses of `kinds`, receivers as recorded."""
        memo = self._accesses_by_path_memo
        if kinds not in memo:
            memo[kinds] = {
                path: kept
                for path, sites in self.field_accesses_by_path.items()
                if (kept := tuple(site for site in sites if AccessMode.admits(site[3], kinds)))
            }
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
    def field_accesses_by_name(
        self,
    ) -> dict[str, tuple[ResolvedFieldAccessTuple, ...]]:
        grouped: dict[str, list[ResolvedFieldAccessTuple]] = defaultdict(list)
        fields_by_path = self.field_accesses_by_path
        for mod in self.modules:
            src_path = mod.source_path
            for (
                fname,
                lineno,
                scope,
                mode,
                owner_hint,
                loop_depth,
                receiver_type,
                receiver_chain,
            ) in fields_by_path.get(src_path, ()):
                resolved_receiver = receiver_type or (
                    self.resolve_receiver_chain(receiver_chain)
                    if receiver_chain
                    else ""
                )
                grouped[fname].append(
                    (
                        src_path,
                        lineno,
                        scope,
                        mode,
                        owner_hint,
                        loop_depth,
                        resolved_receiver,
                    )
                )
        return {k: tuple(v) for k, v in grouped.items()}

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
        if self._inline_calls is not None:
            return self._inline_calls
        return _load_shard_cache(
            self.calls_cache_path,
            resolved_root=self.root,
            include_tests=self.include_tests,
        )

    def relpath(self, source_path: str) -> str:
        path = Path(source_path)
        if self.root.is_file():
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

    def c3_mro(self, fqn: str) -> tuple[str, ...]:
        """Compute static C3 MRO for one indexed class."""

        memo = self._mro_memo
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
                return (cur,)
            visiting.add(cur)
            base_keys: list[str] = []
            for raw, resolved in zip(cls_rec.raw_bases, cls_rec.resolved_bases):
                resolved_target = self._resolve_class_fqn(resolved)
                base_keys.append(resolved_target if resolved_target else raw)
            out: tuple[str, ...]
            if not base_keys:
                out = (cur,)
            else:
                parent_mros = [list(_linearize(b)) for b in base_keys]
                merged = _c3_merge([*parent_mros, list(base_keys)])
                if merged:
                    out = (cur, *merged)
                else:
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
    def _references_by_key(
        self,
    ) -> dict[str, tuple[tuple[str, int, str, str, str], ...]]:
        grouped: dict[str, list[tuple[str, int, str, str, str]]] = defaultdict(list)
        refs_by_path = self.references_by_path
        for mod in self.modules:
            src_path = mod.source_path
            for target, lineno, scope, role, expr in refs_by_path.get(src_path, ()):
                entry = (src_path, lineno, scope, role, expr)
                grouped[target].append(entry)
                prefix = target
                while "." in prefix:
                    prefix = prefix.rsplit(".", 1)[0]
                    grouped[prefix].append(entry)
        return {k: tuple(v) for k, v in grouped.items()}

    def references_to(
        self,
        symbol_fqn: str,
        *,
        short_name: str,
    ) -> tuple[tuple[str, int, str, str, str], ...]:
        """Return `(source_path, line, scope, role, expr)` matching `symbol_fqn`
        directly or via any top-level module re-export."""

        target_fqns = self._reexport_fqns_for(symbol_fqn)
        by_key = self._references_by_key
        seen: set[tuple[str, int, str, str, str]] = set()
        out: list[tuple[str, int, str, str, str]] = []
        lookup_keys = (*target_fqns, short_name) if short_name else target_fqns
        for key in lookup_keys:
            for entry in by_key.get(key, ()):
                if entry not in seen:
                    seen.add(entry)
                    out.append(entry)
        out.sort(key=lambda item: (item[0], item[1], item[3]))
        return tuple(out)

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

    def _load_external_module_classes(
        self,
        module_name: str,
        parsed_cache: dict[str, tuple[str, dict[str, QueryClassRecord], dict[str, str]]],
    ) -> tuple[str, dict[str, QueryClassRecord], dict[str, str]] | None:
        cached = parsed_cache.get(module_name)
        if cached is not None:
            return cached
        src_path = InstalledModule.source_path(module_name, repo_root=self.root)
        if src_path is None:
            return None
        entry = parse_external_module_classes(src_path, module_name)
        if entry is None:
            return None
        parsed_cache[module_name] = entry
        return entry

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

        parsed_cache: dict[str, tuple[str, dict[str, QueryClassRecord], dict[str, str]]] = {}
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
            src_path, cls_map, top_bindings = parsed
            ext_cls = cls_map.get(cls_name)
            if ext_cls is None:
                reexported = top_bindings.get(cls_name, "")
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
                        for member in ext_anc.members:
                            if member[0] == member_name:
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
