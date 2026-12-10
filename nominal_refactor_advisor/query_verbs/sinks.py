"""Inter-procedural `nra query sinks` verb: disk/cuda/proc/net side-effect sinks reached from an entrypoint."""

from __future__ import annotations

import argparse
from abc import ABC, abstractmethod
from collections import defaultdict, deque
from collections.abc import Sequence
from dataclasses import dataclass
from typing import ClassVar

from metaclass_registry import AutoRegisterMeta

from nominal_refactor_advisor.query_index import QueryResult, RepositoryQueryIndex
from nominal_refactor_advisor.query_limit import ResultLimit
from nominal_refactor_advisor.query_records import (
    CallableDecl,
    CallSiteTuple,
    UseAccess,
)
from nominal_refactor_advisor.query_report_rows import QueryReportRow
from nominal_refactor_advisor.query_verbs.structure import QueryVerb

_DISK_WRITE_MODE_MARKERS: tuple[str, ...] = (
    '"w',
    "'w",
    '"a',
    "'a",
    '"x',
    "'x",
    "+'",
    '+"',
    'mode="w',
    "mode='w",
    'mode="a',
    "mode='a",
)


_DISK_RECEIVER_TOKENS: tuple[str, ...] = ("path", "file", "tmp")


_CUDA_DEVICE_MARKERS: tuple[str, ...] = ('"cuda', "'cuda", '"cpu', "'cpu", "device=")


_MAX_ABSTRACT_DISPATCH_FANOUT = 8


class _SinkCategory(ABC, metaclass=AutoRegisterMeta):
    """Nominal family of side-effect sink categories for `nra query sinks`."""

    __registry__: ClassVar[dict[str, type[_SinkCategory]]]
    __registry_key__: ClassVar[str] = "category_name"
    category_name: ClassVar[str]
    exact_dotted: ClassVar[frozenset[str]] = frozenset()
    dotted_prefixes: ClassVar[tuple[str, ...]] = ()
    leaf_names: ClassVar[frozenset[str]] = frozenset()

    @classmethod
    def decode(cls, raw_name: str) -> type[_SinkCategory]:
        normalized = raw_name.strip().lower() or _DiskSinkCategory.category_name
        chosen = cls.__registry__.get(normalized)
        if chosen is None:
            known = ", ".join(sorted(cls.__registry__))
            raise ValueError(f"Unknown --to sink category {raw_name!r}; expected one of: {known}")
        return chosen

    @classmethod
    def matched_category(
        cls,
        callee_leaf: str,
        callee_dotted: str,
        call_expr: str,
    ) -> str:
        if callee_dotted in cls.exact_dotted:
            return cls.category_name
        if callee_leaf in cls.leaf_names:
            return cls.category_name
        for prefix in cls.dotted_prefixes:
            if callee_dotted.startswith(prefix):
                return cls.category_name
        return cls._match_contextual(callee_leaf, callee_dotted, call_expr)

    @classmethod
    def _match_contextual(
        cls,
        callee_leaf: str,
        callee_dotted: str,
        call_expr: str,
    ) -> str:
        del callee_leaf, callee_dotted, call_expr
        return ""


class _DiskContextualRule(ABC, metaclass=AutoRegisterMeta):
    """Nominal contextual matcher for ambiguous disk-sink leaf names."""

    __registry__: ClassVar[dict[str, type[_DiskContextualRule]]]
    __registry_key__: ClassVar[str] = "leaf_name"
    leaf_name: ClassVar[str]

    @classmethod
    @abstractmethod
    def matches(cls, callee_dotted: str, call_expr: str) -> bool: ...


class _OpenWriteDiskRule(_DiskContextualRule):
    leaf_name = "open"

    @classmethod
    def matches(cls, callee_dotted: str, call_expr: str) -> bool:
        del callee_dotted
        return any(marker in call_expr for marker in _DISK_WRITE_MODE_MARKERS)


class _DottedMemberDiskRule(_DiskContextualRule):
    @classmethod
    def matches(cls, callee_dotted: str, call_expr: str) -> bool:
        del call_expr
        return "." in callee_dotted


class _DumpDiskRule(_DottedMemberDiskRule):
    leaf_name = "dump"


class _SaveDiskRule(_DottedMemberDiskRule):
    leaf_name = "save"


class _CommitDiskRule(_DottedMemberDiskRule):
    leaf_name = "commit"


class _PathReplaceDiskRule(_DiskContextualRule):
    leaf_name = "replace"

    @classmethod
    def matches(cls, callee_dotted: str, call_expr: str) -> bool:
        del call_expr
        if not callee_dotted.endswith(".replace"):
            return False
        head = callee_dotted.rsplit(".", 1)[0].lower()
        return head == "os" or any(tok in head for tok in _DISK_RECEIVER_TOKENS)


class _DiskSinkCategory(_SinkCategory):
    category_name = "disk"
    exact_dotted = frozenset(
        {
            "json.dump",
            "np.save",
            "np.savetxt",
            "np.savez",
            "np.savez_compressed",
            "numpy.save",
            "os.fdatasync",
            "os.fsync",
            "os.link",
            "os.makedirs",
            "os.mkdir",
            "os.remove",
            "os.rename",
            "os.replace",
            "os.rmdir",
            "os.symlink",
            "os.unlink",
            "pickle.dump",
            "safetensors.torch.save_file",
            "shutil.copy",
            "shutil.copy2",
            "shutil.copyfile",
            "shutil.copytree",
            "shutil.move",
            "shutil.rmtree",
            "sqlite3.connect",
            "torch.save",
        }
    )
    leaf_names = frozenset(
        {
            "copy2",
            "copyfile",
            "copytree",
            "fdatasync",
            "fsync",
            "makedirs",
            "mkdir",
            "rmtree",
            "save_checkpoint",
            "save_file",
            "save_pretrained",
            "savetxt",
            "savez",
            "savez_compressed",
            "to_csv",
            "to_json",
            "to_parquet",
            "to_pickle",
            "touch",
            "unlink",
            "write",
            "write_bytes",
            "write_text",
            "writelines",
        }
    )

    @classmethod
    def _match_contextual(
        cls,
        callee_leaf: str,
        callee_dotted: str,
        call_expr: str,
    ) -> str:
        rule = _DiskContextualRule.__registry__.get(callee_leaf)
        if rule is not None and rule.matches(callee_dotted, call_expr):
            return cls.category_name
        return ""


class _CudaSinkCategory(_SinkCategory):
    category_name = "cuda"
    exact_dotted = frozenset(
        {
            "torch.cuda.empty_cache",
            "torch.cuda.ipc_collect",
            "torch.cuda.max_memory_allocated",
            "torch.cuda.mem_get_info",
            "torch.cuda.memory_allocated",
            "torch.cuda.reset_peak_memory_stats",
            "torch.cuda.synchronize",
        }
    )
    leaf_names = frozenset(
        {
            "cpu",
            "empty_cache",
            "ipc_collect",
            "item",
            "max_memory_allocated",
            "mem_get_info",
            "memory_allocated",
            "numpy",
            "record_stream",
            "synchronize",
            "tolist",
            "wait_event",
            "wait_stream",
        }
    )

    @classmethod
    def _match_contextual(
        cls,
        callee_leaf: str,
        callee_dotted: str,
        call_expr: str,
    ) -> str:
        if callee_leaf == "to" and "." in callee_dotted:
            if any(marker in call_expr for marker in _CUDA_DEVICE_MARKERS):
                return cls.category_name
        return ""


class _ProcSinkCategory(_SinkCategory):
    category_name = "proc"
    dotted_prefixes = ("subprocess.",)
    exact_dotted = frozenset(
        {
            "asyncio.create_subprocess_exec",
            "asyncio.create_subprocess_shell",
            "os.execv",
            "os.execve",
            "os.execvp",
            "os.fork",
            "os.kill",
            "os.killpg",
            "os.spawnv",
            "os.system",
            "subprocess.Popen",
            "subprocess.call",
            "subprocess.check_call",
            "subprocess.check_output",
            "subprocess.run",
        }
    )
    leaf_names = frozenset(
        {
            "Popen",
            "check_call",
            "check_output",
            "create_subprocess_exec",
            "create_subprocess_shell",
            "killpg",
        }
    )


class _NetSinkCategory(_SinkCategory):
    category_name = "net"
    dotted_prefixes = ("httpx.", "requests.", "urllib.request.")
    exact_dotted = frozenset(
        {
            "socket.create_connection",
            "socket.socket",
            "urllib.request.urlopen",
            "urllib.request.urlretrieve",
        }
    )
    leaf_names = frozenset(
        {
            "create_repo",
            "hf_hub_download",
            "push_to_hub",
            "snapshot_download",
            "upload_file",
            "upload_folder",
            "urlopen",
            "urlretrieve",
        }
    )


class _AllSinkCategory(_SinkCategory):
    category_name = "all"

    @classmethod
    def matched_category(
        cls,
        callee_leaf: str,
        callee_dotted: str,
        call_expr: str,
    ) -> str:
        for cat in _SinkCategory.__registry__.values():
            if cat is cls:
                continue
            matched = cat.matched_category(callee_leaf, callee_dotted, call_expr)
            if matched:
                return matched
        return ""


@dataclass(frozen=True)
class _SinkHitRow(QueryReportRow):
    """One inter-procedural side-effect sink reached from an entrypoint."""

    category: str
    in_loop: bool
    callee: str
    scope: str
    expr: str
    depth: int
    chain: tuple[str, ...]


class _InterproceduralCallResolver:
    """Lightweight static call-graph resolver over `RepositoryQueryIndex` shards."""

    def __init__(self, index: RepositoryQueryIndex) -> None:
        self.index = index
        self.calls_by_scope: dict[str, list[tuple[str, CallSiteTuple]]] = defaultdict(list)
        self.ref_calls_by_site: dict[tuple[str, int], list[str]] = defaultdict(list)
        self._field_recv_by_path_loaded: dict[str, dict[tuple[int, str], str]] = {}

        for src_path, sites in index.call_sites_by_path.items():
            for site in sites:
                self.calls_by_scope[site[3]].append((src_path, site))
        for src_path, refs in index.references_by_path.items():
            for target_sym, lineno, _scope, role, _expr in refs:
                if role == "call":
                    self.ref_calls_by_site[(src_path, lineno)].append(target_sym)

    def _receiver_type_at(self, src_path: str, lineno: int, attr_name: str) -> str:
        cached = self._field_recv_by_path_loaded.get(src_path)
        if cached is None:
            cached = {}
            for (
                fname,
                f_line,
                _scope,
                mode,
                _owner_hint,
                _loop_depth,
                recv_type,
                recv_chain,
            ) in self.index.accesses_by_path(UseAccess).get(src_path, ()):
                resolved = recv_type or (
                    self.index.resolve_receiver_chain(recv_chain) if recv_chain else ""
                )
                if resolved:
                    cached[(f_line, fname)] = resolved
            self._field_recv_by_path_loaded[src_path] = cached
        return cached.get((lineno, attr_name), "")

    def _method_targets(
        self,
        cls_fqn: str,
        member_name: str,
        *,
        skip_self: bool = False,
    ) -> list[str]:
        found = self.index.method_owner(cls_fqn, member_name, skip_self=skip_self)
        if found is None:
            return []
        owner_cls, member = found
        targets: list[str] = []
        owner_scope = f"{owner_cls.fqn}.{member_name}"
        if owner_scope in self.calls_by_scope:
            targets.append(owner_scope)
        if member[4]:
            sub_hits: list[str] = []
            for sub in self.index.all_subclasses(owner_cls.fqn):
                for sub_member in sub.members:
                    if sub_member[0] == member_name and not sub_member[4]:
                        sub_scope = f"{sub.fqn}.{member_name}"
                        if sub_scope in self.calls_by_scope:
                            sub_hits.append(sub_scope)
                        break
                if len(sub_hits) >= _MAX_ABSTRACT_DISPATCH_FANOUT:
                    break
            targets.extend(sub_hits)
        return targets

    def resolve_callees(
        self,
        cur_scope: str,
        src_path: str,
        site: CallSiteTuple,
    ) -> tuple[str, ...]:
        callee_leaf, callee_dotted, lineno, _scope, _loop_depth, _expr = site
        resolved: list[str] = []
        seen: set[str] = set()

        def _add(target_scope: str) -> None:
            if not target_scope or target_scope == cur_scope:
                return
            if target_scope in seen or target_scope not in self.calls_by_scope:
                return
            seen.add(target_scope)
            resolved.append(target_scope)

        cur_cls = self.index.enclosing_class(cur_scope)
        if cur_cls and (
            callee_dotted.startswith("self.") or callee_dotted.startswith("cls.")
        ):
            for tgt in self._method_targets(cur_cls, callee_leaf):
                _add(tgt)
        elif cur_cls and callee_dotted.startswith("super()."):
            for tgt in self._method_targets(cur_cls, callee_leaf, skip_self=True):
                _add(tgt)

        recv_fqn = self._receiver_type_at(src_path, lineno, callee_leaf)
        if recv_fqn:
            resolved_cls = self.index._resolve_class_fqn(recv_fqn)
            if resolved_cls:
                for tgt in self._method_targets(resolved_cls, callee_leaf):
                    _add(tgt)

        for target_sym in self.ref_calls_by_site.get((src_path, lineno), ()):
            _add(target_sym)
            if target_sym in self.index.classes_by_fqn:
                if callee_leaf == target_sym.rsplit(".", 1)[-1]:
                    for tgt in self._method_targets(target_sym, "__init__"):
                        _add(tgt)
                else:
                    for tgt in self._method_targets(target_sym, callee_leaf):
                        _add(tgt)

        if "." not in callee_dotted and not resolved:
            mod_name = cur_scope.split(".", 1)[0]
            mod_rec = self.index.modules_by_name.get(
                cur_cls.rsplit(".", 1)[0] if cur_cls else cur_scope.rsplit(".", 1)[0]
            )
            if mod_rec is not None:
                _add(f"{mod_rec.import_name}.{callee_dotted}")
            elif mod_name:
                _add(f"{mod_name}.{callee_dotted}")

        return tuple(resolved)


@dataclass(frozen=True)
class SinkReach:
    """The side-effect sinks of one category a set of entry scopes reaches through the static
    call graph, each with its shortest chain and whether a loop encloses it."""

    resolver: _InterproceduralCallResolver
    category: type[_SinkCategory]
    max_depth: int

    def walk(
        self, entry_scopes: Sequence[str]
    ) -> tuple[dict[tuple[bool, str, int, str], _SinkHitRow], set[str]]:
        index = self.resolver.index
        visited: set[tuple[str, bool]] = {(scope, False) for scope in entry_scopes}
        queue: deque[tuple[str, bool, int, tuple[str, ...]]] = deque(
            (scope, False, 0, ()) for scope in entry_scopes
        )
        best_hits: dict[tuple[bool, str, int, str], _SinkHitRow] = {}
        visited_scopes: set[str] = set(entry_scopes)
        while queue:
            cur_scope, cur_in_loop, depth, chain_prefix = queue.popleft()
            short_scope = ".".join(cur_scope.split(".")[-2:])
            for src_path, site in self.resolver.calls_by_scope.get(cur_scope, ()):
                callee_leaf, callee_dotted, lineno, _s, loop_depth, call_expr = site
                next_in_loop = cur_in_loop or loop_depth > 0
                loop_tag = f" [loop={loop_depth}]" if loop_depth > 0 else ""
                hop_label = f"{short_scope} (L{lineno}){loop_tag}"
                matched_cat = self.category.matched_category(callee_leaf, callee_dotted, call_expr)
                if matched_cat:
                    rel_file = index.relpath(src_path)
                    hit_key = (next_in_loop, rel_file, lineno, callee_dotted)
                    sink_chain = (*chain_prefix, hop_label, f"{callee_dotted} (L{lineno})")
                    existing = best_hits.get(hit_key)
                    if existing is None or len(sink_chain) < len(existing.chain):
                        best_hits[hit_key] = _SinkHitRow(
                            location=f"{rel_file}:{lineno}",
                            category=matched_cat,
                            in_loop=next_in_loop,
                            callee=callee_dotted,
                            scope=cur_scope,
                            expr=call_expr,
                            depth=depth,
                            chain=sink_chain,
                        )
                if depth >= self.max_depth:
                    continue
                for callee_scope in self.resolver.resolve_callees(cur_scope, src_path, site):
                    state = (callee_scope, next_in_loop)
                    if state in visited:
                        continue
                    visited.add(state)
                    visited_scopes.add(callee_scope)
                    queue.append((callee_scope, next_in_loop, depth + 1, (*chain_prefix, hop_label)))
        return best_hits, visited_scopes

    def categories(self, entry_scope: str) -> frozenset[str]:
        """The sink categories `entry_scope` reaches."""
        hits, _visited = self.walk((entry_scope,))
        return frozenset(row.category for row in hits.values())


def _resolve_entrypoint_scopes(
    index: RepositoryQueryIndex,
    target: str,
) -> tuple[tuple[tuple[str, str, int], ...], QueryResult | None]:
    """Resolve `Class.method`, bare method, or function target into `(entries, error_result)`."""

    if "." in target:
        cls_part, member_name = target.rsplit(".", 1)
        cls_hits = index.find_classes(cls_part)
        if cls_hits:
            if len(cls_hits) > 1:
                return (), QueryResult.ambiguous_classes(index, cls_part, cls_hits)
            cls_rec = cls_hits[0]
            found = index.method_owner(cls_rec.fqn, member_name)
            if found is not None:
                owner_cls, member = found
                rel = index.relpath(index.module_source_path(owner_cls.owner_module))
                return ((f"{owner_cls.fqn}.{member[0]}", rel, member[2]),), None

    sym_hits = [
        sym
        for sym in index.find_symbols(target)
        if sym.declares(CallableDecl)
    ]
    if len(sym_hits) == 1:
        sym = sym_hits[0]
        rel = index.relpath(index.module_source_path(sym.owner_module))
        return ((sym.fqn, rel, sym.start_line),), None
    if len(sym_hits) > 1:
        return (), QueryResult.ambiguous_symbols(index, target, sym_hits)

    method_hits: list[tuple[str, str, int]] = []
    for cls_rec in index.classes_by_fqn.values():
        for member in cls_rec.members:
            if member[0] == target and member[5]:
                rel = index.relpath(index.module_source_path(cls_rec.owner_module))
                method_hits.append((f"{cls_rec.fqn}.{member[0]}", rel, member[2]))
                break
    method_hits.sort()
    if method_hits:
        return tuple(method_hits[:8]), None

    return (), QueryResult.not_found(
        "callable",
        target,
        index.root,
        suggestions=index.suggest_symbols(target),
    )


class SinksQueryVerb(QueryVerb):
    verb_name = "sinks"
    help_text = (
        "Trace inter-procedural disk/cuda/proc/net side-effect sinks from a method or function, "
        "splitting [IN-LOOP] vs [OUTSIDE-LOOP] call chains"
    )

    @classmethod
    def scoped_subtrees(cls, args: argparse.Namespace) -> Sequence[str]:
        """No `--in`. Where one value flows from its producer; the flow is followed wherever it goes, not filtered by path."""
        del args
        return ()

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "target",
            help="Entrypoint callable (`Class.method`, bare method, or function name)",
        )
        parser.add_argument(
            "root",
            nargs="?",
            default=".",
            help="Repository root to query (default: .)",
        )
        parser.add_argument(
            "--to",
            dest="sink_category",
            default="disk",
            choices=sorted(_SinkCategory.__registry__),
            help="Side-effect sink category to trace (default: disk)",
        )
        parser.add_argument(
            "--max-depth",
            type=int,
            default=6,
            help="Max inter-procedural call hops to follow (default: 6)",
        )
        ResultLimit.add_argument(parser, default=40, what="Max sinks per section")

    @classmethod
    def build_mcp_argv(cls, *, targets: Sequence[str], root: str) -> list[str]:
        if not targets:
            raise ValueError("Verb 'sinks' requires a target callable (e.g. Class.method)")
        return [cls.verb_name, targets[0], root]

    @classmethod
    def execute(
        cls,
        index: RepositoryQueryIndex,
        args: argparse.Namespace,
    ) -> QueryResult:
        category_cls = _SinkCategory.decode(str(args.sink_category or "disk"))
        max_depth = max(int(args.max_depth), 0)
        limit = args.limit

        resolved_entry, entry_err = _resolve_entrypoint_scopes(index, str(args.target))
        if entry_err is not None:
            return entry_err

        reach = SinkReach(_InterproceduralCallResolver(index), category_cls, max_depth)
        best_hits, visited_scopes = reach.walk(tuple(entry[0] for entry in resolved_entry))

        in_loop_hits = sorted(
            (row for row in best_hits.values() if row.in_loop),
            key=lambda row: (row.depth, row.location, row.callee),
        )
        outside_hits = sorted(
            (row for row in best_hits.values() if not row.in_loop),
            key=lambda row: (row.depth, row.location, row.callee),
        )

        entry_summary = ", ".join(
            f"{scope} ({rel}:{line})" for scope, rel, line in resolved_entry
        )
        lines = [
            f"SINKS {args.target} --to {category_cls.category_name} (max_depth={max_depth})",
            f"  entry: {entry_summary}",
            (
                f"  summary: in_loop={len(in_loop_hits)} | outside_loop={len(outside_hits)} | "
                f"visited_scopes={len(visited_scopes)}"
            ),
        ]

        def _append_section(title: str, rows: Sequence[_SinkHitRow]) -> None:
            lines.append("")
            lines.append(f"{title} ({len(rows)}):")
            shown = limit.take(rows)
            for row in shown:
                lines.append(
                    f"  [{row.category}] {row.location}  {row.callee}  :: {row.expr}"
                )
                lines.append(f"    chain: {' -> '.join(row.chain)}")
            lines.extend(limit.more(len(rows), "  "))

        _append_section("[IN-LOOP sinks]", in_loop_hits)
        _append_section("[OUTSIDE-LOOP sinks]", outside_hits)

        return QueryResult.from_lines(
            lines,
            {
                "target": str(args.target),
                "category": category_cls.category_name,
                "max_depth": max_depth,
                "entrypoints": [
                    {"scope": s, "file": rel, "line": line}
                    for s, rel, line in resolved_entry
                ],
                "visited_scopes": len(visited_scopes),
                "in_loop_sinks": [row.to_payload() for row in in_loop_hits],
                "outside_loop_sinks": [row.to_payload() for row in outside_hits],
            },
        )
