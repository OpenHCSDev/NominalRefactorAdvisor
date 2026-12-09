"""Inter-procedural sink tracing, generic parallel-path clustering, and first-contact leverage verbs."""

from __future__ import annotations

import argparse
import math
import statistics
import re
from abc import ABC, abstractmethod
from collections import Counter, defaultdict, deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

from metaclass_registry import AutoRegisterMeta

from nominal_refactor_advisor.query_index import QueryResult, RepositoryQueryIndex
from nominal_refactor_advisor.query_records import (
    CallSiteTuple,
    ClassMemberTuple,
    QueryClassRecord,
    QueryModuleRecord,
    _is_receiver_param_name,
    _matches_subtrees,
    _normalize_subtree_prefixes,
)
from nominal_refactor_advisor.query_report_rows import QueryReportRow
from nominal_refactor_advisor.query_verbs_audit import AdoptionMatrixQueryVerb
from nominal_refactor_advisor.query_verbs_structure import (
    MroQueryVerb,
    QueryVerb,
    _OptionalTargetQueryVerb,
    _RootOnlyQueryVerb,
)
from nominal_refactor_advisor.role_suffixes import is_non_dunder_method

# Pure Python plumbing/container calls excluded from computational motif fingerprints.
_PLUMBING_CALL_OPS: frozenset[str] = frozenset(
    {
        "AssertionError",
        "AttributeError",
        "IndexError",
        "KeyError",
        "NotImplementedError",
        "OSError",
        "RuntimeError",
        "StopIteration",
        "TypeError",
        "ValueError",
        "abs",
        "add",
        "all",
        "any",
        "append",
        "bool",
        "bytes",
        "clear",
        "copy",
        "dict",
        "endswith",
        "enumerate",
        "extend",
        "format",
        "frozenset",
        "get",
        "getattr",
        "hasattr",
        "hash",
        "id",
        "insert",
        "int",
        "isinstance",
        "issubclass",
        "items",
        "iter",
        "join",
        "keys",
        "len",
        "list",
        "lower",
        "lstrip",
        "map",
        "max",
        "min",
        "next",
        "object",
        "pop",
        "print",
        "range",
        "remove",
        "replace",
        "repr",
        "reversed",
        "round",
        "rstrip",
        "set",
        "setattr",
        "setdefault",
        "sorted",
        "split",
        "startswith",
        "str",
        "strip",
        "super",
        "tuple",
        "type",
        "update",
        "upper",
        "values",
        "zip",
    }
)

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
_PARAM_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_MAX_ABSTRACT_DISPATCH_FANOUT = 8
_MAX_CLUSTER_MEMBERS = 12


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


def _parse_signature_param_names(sig: str) -> tuple[str, ...]:
    """Extract normalized non-receiver parameter names from a compact signature string."""

    open_idx = sig.find("(")
    close_idx = sig.rfind(")")
    if open_idx < 0 or close_idx <= open_idx:
        return ()
    inner = sig[open_idx + 1 : close_idx].strip()
    if not inner:
        return ()
    parts: list[str] = []
    depth = 0
    buf: list[str] = []
    for ch in inner:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth = max(depth - 1, 0)
        if ch == "," and depth == 0:
            parts.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
    if buf:
        parts.append("".join(buf).strip())
    names: list[str] = []
    for part in parts:
        cleaned = part.strip()
        if not cleaned or cleaned in {"/", "*"}:
            continue
        cleaned = cleaned.split("=", 1)[0].split(":", 1)[0].strip()
        star_prefix = ""
        if cleaned.startswith("**"):
            star_prefix = "**"
            cleaned = cleaned[2:].strip()
        elif cleaned.startswith("*"):
            star_prefix = "*"
            cleaned = cleaned[1:].strip()
        if not cleaned or _is_receiver_param_name(cleaned):
            continue
        if _PARAM_IDENT_RE.match(cleaned):
            names.append(f"{star_prefix}{cleaned}")
    return tuple(names)


def _enclosing_class_fqn_for_scope(
    index: RepositoryQueryIndex,
    scope: str,
) -> str:
    """Return the innermost indexed class FQN enclosing `scope`, or '' for module functions."""

    if scope in index.classes_by_fqn:
        return scope
    parts = scope.split(".")
    for end in range(len(parts) - 1, 0, -1):
        cand = ".".join(parts[:end])
        if cand in index.classes_by_fqn:
            return cand
    return ""


def _resolve_method_owner_in_mro(
    index: RepositoryQueryIndex,
    cls_fqn: str,
    member_name: str,
    *,
    skip_self: bool = False,
) -> tuple[QueryClassRecord, ClassMemberTuple] | None:
    mro = index.c3_mro(cls_fqn)
    chain = mro[1:] if skip_self else mro
    for anc_fqn in chain:
        anc = index.classes_by_fqn.get(anc_fqn)
        if anc is None:
            continue
        for member in anc.members:
            if member[0] == member_name:
                return anc, member
    return None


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
            ) in self.index.field_accesses_by_path.get(src_path, ()):
                if mode == "declare":
                    continue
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
        found = _resolve_method_owner_in_mro(
            self.index,
            cls_fqn,
            member_name,
            skip_self=skip_self,
        )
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

        cur_cls = _enclosing_class_fqn_for_scope(self.index, cur_scope)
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
            found = _resolve_method_owner_in_mro(index, cls_rec.fqn, member_name)
            if found is not None:
                owner_cls, member = found
                rel = index.relpath(index.module_source_path(owner_cls.owner_module))
                return ((f"{owner_cls.fqn}.{member[0]}", rel, member[2]),), None

    sym_hits = [
        sym
        for sym in index.find_symbols(target)
        if sym.decl_kind in {"def", "async def"}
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
        parser.add_argument(
            "--limit",
            type=int,
            default=40,
            help="Max sinks per section to print (default: 40; 0=all)",
        )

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
        limit = int(args.limit)

        resolved_entry, entry_err = _resolve_entrypoint_scopes(index, str(args.target))
        if entry_err is not None:
            return entry_err

        resolver = _InterproceduralCallResolver(index)
        visited: set[tuple[str, bool]] = set()
        queue: deque[tuple[str, bool, int, tuple[str, ...]]] = deque()
        for scope_fqn, _rel, _line in resolved_entry:
            visited.add((scope_fqn, False))
            queue.append((scope_fqn, False, 0, ()))

        best_hits: dict[tuple[bool, str, int, str], _SinkHitRow] = {}
        visited_scopes: set[str] = {entry[0] for entry in resolved_entry}

        while queue:
            cur_scope, cur_in_loop, depth, chain_prefix = queue.popleft()
            short_scope = ".".join(cur_scope.split(".")[-2:])
            for src_path, site in resolver.calls_by_scope.get(cur_scope, ()):
                callee_leaf, callee_dotted, lineno, _s, loop_depth, call_expr = site
                next_in_loop = cur_in_loop or loop_depth > 0
                loop_tag = f" [loop={loop_depth}]" if loop_depth > 0 else ""
                hop_label = f"{short_scope} (L{lineno}){loop_tag}"
                matched_cat = category_cls.matched_category(
                    callee_leaf, callee_dotted, call_expr
                )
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
                if depth >= max_depth:
                    continue
                for callee_scope in resolver.resolve_callees(cur_scope, src_path, site):
                    state = (callee_scope, next_in_loop)
                    if state in visited:
                        continue
                    visited.add(state)
                    visited_scopes.add(callee_scope)
                    queue.append(
                        (
                            callee_scope,
                            next_in_loop,
                            depth + 1,
                            (*chain_prefix, hop_label),
                        )
                    )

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
            shown = rows if limit <= 0 else rows[:limit]
            for row in shown:
                lines.append(
                    f"  [{row.category}] {row.location}  {row.callee}  :: {row.expr}"
                )
                lines.append(f"    chain: {' -> '.join(row.chain)}")
            if limit > 0 and len(rows) > limit:
                lines.append(
                    f"  ... +{len(rows) - limit} more (pass --limit 0 to expand)"
                )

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


# ---------------------------------------------------------------------------
# Track A + Track B: Generic two-phase parallel-path & capability clusterer
# ---------------------------------------------------------------------------


class _ConvergenceRelation(ABC, metaclass=AutoRegisterMeta):
    """Phase-2 call-graph & hierarchy disambiguation (Paper 1 Thm 4.7 vs Thm 4.8)."""

    __registry__: ClassVar[dict[str, type[_ConvergenceRelation]]]
    __registry_key__: ClassVar[str] = "relation_name"
    relation_name: ClassVar[str]
    label: ClassVar[str]
    rank: ClassVar[int]

    @classmethod
    def included_under(cls, *, convergent_only: bool) -> bool:
        del convergent_only
        return True


class _ConvergentCallersRelation(_ConvergenceRelation):
    relation_name = "convergent_callers"
    label = "CONVERGENT CALLERS"
    rank = 0


class _SameOwnerRelation(_ConvergenceRelation):
    relation_name = "same_owner"
    label = "SAME CLASS/MODULE"
    rank = 1


class _SiblingSubpackagesRelation(_ConvergenceRelation):
    relation_name = "sibling_subpackages"
    label = "SIBLING SUBPACKAGES"
    rank = 2


class _DisjointRelation(_ConvergenceRelation):
    relation_name = "disjoint"
    label = "DISJOINT"
    rank = 3

    @classmethod
    def included_under(cls, *, convergent_only: bool) -> bool:
        return not convergent_only


@dataclass(frozen=True)
class _ParallelMethodCluster(QueryReportRow):
    """Track A: Unrooted parallel method contract repeated across disjoint MRO families."""

    method: str
    params: tuple[str, ...]
    member_count: int
    module_count: int
    members: tuple[tuple[str, str], ...]
    shared_consumers: tuple[str, ...]
    avg_body_similarity: float
    codemod_hint: str


@dataclass(frozen=True)
class _ScopeMotifProfile:
    """Phase-1 structural call-op & ordered-bigram fingerprint of one callable scope."""

    scope_fqn: str
    rel_file: str
    line: int
    enclosing_cls: str
    method_name: str
    op_set: frozenset[str]
    bigrams: frozenset[tuple[str, str]]
    loop_ops: frozenset[str]
    ordered_ops: tuple[str, ...]


@dataclass(frozen=True)
class _MotifClusterRow(QueryReportRow):
    """Track B: Phase-1 motif cluster disambiguated by Phase-2 caller/hierarchy convergence."""

    relation: str
    relation_detail: str
    is_convergent: bool
    score: float
    member_count: int
    shared_ops: tuple[str, ...]
    shared_loop_ops: tuple[str, ...]
    sole_loop_kernels: tuple[str, ...]
    members: tuple[tuple[str, str, tuple[str, ...]], ...]
    codemod_hint: str


@dataclass(frozen=True)
class _MotifEdge:
    """One Phase-1 similarity edge between two callable-scope motif profiles."""

    score: float
    shared_count: int
    idx_a: int
    idx_b: int
    crosses_modules: bool
    sole_loop_kernel: str = ""

    def seed_order(self) -> tuple[bool, float, int, int, int]:
        """Sole-in-loop-kernel edges seed first: they are categorical evidence, not a score."""
        return (
            not self.sole_loop_kernel,
            -self.score,
            -self.shared_count,
            self.idx_a,
            self.idx_b,
        )


class _MotifEdgeScope(ABC, metaclass=AutoRegisterMeta):
    """Which Phase-1 edges may seed and grow Track B clusters."""

    __registry__: ClassVar[dict[str, type[_MotifEdgeScope]]]
    __registry_key__: ClassVar[str] = "scope_name"
    scope_name: ClassVar[str]

    @classmethod
    @abstractmethod
    def admits(cls, edge: _MotifEdge) -> bool: ...


class _AnyModuleEdgeScope(_MotifEdgeScope):
    scope_name = "any_module"

    @classmethod
    def admits(cls, edge: _MotifEdge) -> bool:
        return True


class _CrossModuleEdgeScope(_MotifEdgeScope):
    scope_name = "cross_module"

    @classmethod
    def admits(cls, edge: _MotifEdge) -> bool:
        return edge.crosses_modules


_MIN_SHARED_LOOP_OPS = 3


def _sole_loop_kernel_pairs(
    index: RepositoryQueryIndex,
    profiles: Sequence[_ScopeMotifProfile],
    callers_by_op: Mapping[str, Sequence[int]],
) -> dict[tuple[int, int], str]:
    """Pairs of scopes in different modules that are a kernel's only callers and both call it in a loop.

    Two chunk loops wrapping the same private kernel are parallel copies even when the code
    around each loop differs enough to sink their whole-body motif score.
    """

    pairs: dict[tuple[int, int], str] = {}
    for op, scope_ids in sorted(callers_by_op.items()):
        if len(scope_ids) != 2:
            continue
        idx_a, idx_b = sorted(scope_ids)
        prof_a, prof_b = profiles[idx_a], profiles[idx_b]
        if (
            prof_a.rel_file != prof_b.rel_file
            and op in prof_a.loop_ops
            and op in prof_b.loop_ops
            and len(prof_a.loop_ops & prof_b.loop_ops) >= _MIN_SHARED_LOOP_OPS
            and not _are_mro_related_overrides(index, prof_a, prof_b)
        ):
            pairs.setdefault((idx_a, idx_b), op)
    return pairs


def _non_trivial_mro_ancestors(
    index: RepositoryQueryIndex,
    cls_fqn: str,
) -> frozenset[str]:
    return frozenset(
        anc for anc in index.c3_mro(cls_fqn)[1:] if anc in index.classes_by_fqn
    )


def _extract_scope_motifs(
    index: RepositoryQueryIndex,
    subtrees: Sequence[str],
    *,
    min_ops: int,
) -> list[_ScopeMotifProfile]:
    """Collect normalized call-op + ordered-bigram fingerprints for all scopes in `subtrees`."""

    calls_by_scope: dict[str, list[tuple[str, CallSiteTuple]]] = defaultdict(list)
    for mod in index.modules:
        rel_file = index.relpath(mod.source_path)
        if subtrees and not _matches_subtrees(rel_file, subtrees):
            continue
        for site in index.call_sites_by_path.get(mod.source_path, ()):
            calls_by_scope[site[3]].append((rel_file, site))

    scope_decl_line: dict[str, int] = {}
    for mod in index.modules:
        for sym in mod.symbols:
            scope_decl_line[sym.fqn] = sym.start_line
        for cls_rec in mod.classes:
            for member in cls_rec.members:
                scope_decl_line[f"{cls_rec.fqn}.{member[0]}"] = member[2]

    profiles: list[_ScopeMotifProfile] = []
    for scope_fqn, items in sorted(calls_by_scope.items()):
        if scope_fqn in index.modules_by_name or scope_fqn in index.classes_by_fqn:
            continue
        items.sort(key=lambda entry: entry[1][2])
        rel_file = items[0][0]
        ordered_ops: list[str] = []
        loop_ops: set[str] = set()
        for _rel, site in items:
            op = site[0]
            if not op or op in _PLUMBING_CALL_OPS:
                continue
            if site[4] > 0:
                loop_ops.add(op)
            if not ordered_ops or ordered_ops[-1] != op:
                ordered_ops.append(op)
        op_set = frozenset(ordered_ops)
        if len(op_set) < min_ops:
            continue
        bigrams = frozenset(
            (ordered_ops[idx], ordered_ops[idx + 1])
            for idx in range(len(ordered_ops) - 1)
        )
        enclosing_cls = _enclosing_class_fqn_for_scope(index, scope_fqn)
        method_name = scope_fqn.rsplit(".", 1)[-1]
        decl_line = scope_decl_line.get(scope_fqn, items[0][1][2])
        profiles.append(
            _ScopeMotifProfile(
                scope_fqn=scope_fqn,
                rel_file=rel_file,
                line=decl_line,
                enclosing_cls=enclosing_cls,
                method_name=method_name,
                op_set=op_set,
                bigrams=bigrams,
                loop_ops=frozenset(loop_ops),
                ordered_ops=tuple(ordered_ops),
            )
        )
    return profiles


def _find_parallel_method_contracts(
    index: RepositoryQueryIndex,
    subtrees: Sequence[str],
    *,
    target_filter: str,
    min_cluster: int,
) -> list[_ParallelMethodCluster]:
    """Track A: concrete non-dunder methods with identical signatures across disjoint MRO families."""

    effective_min = 2 if target_filter else max(min_cluster, 3)
    target_leaf = target_filter.rsplit(".", 1)[-1] if target_filter else ""

    groups: dict[tuple[str, tuple[str, ...]], list[tuple[QueryClassRecord, ClassMemberTuple, str]]] = defaultdict(list)
    for mod in index.modules:
        rel_file = index.relpath(mod.source_path)
        if subtrees and not _matches_subtrees(rel_file, subtrees):
            continue
        for cls_rec in mod.classes:
            for member in cls_rec.members:
                m_name, _m_kind, _m_line, m_sig, is_abs, is_call = member
                if is_abs or not is_call:
                    continue
                if not is_non_dunder_method(m_name):
                    continue
                if target_leaf and m_name != target_leaf:
                    continue
                params = _parse_signature_param_names(m_sig)
                if not params and not target_leaf:
                    continue
                groups[(m_name, params)].append((cls_rec, member, rel_file))

    scope_ops: dict[str, frozenset[str]] = {}
    for src_path, sites in index.call_sites_by_path.items():
        del src_path
        for site in sites:
            op = site[0]
            if op and op not in _PLUMBING_CALL_OPS:
                cur = scope_ops.get(site[3])
                scope_ops[site[3]] = (cur | {op}) if cur is not None else frozenset((op,))

    clusters: list[_ParallelMethodCluster] = []
    for (m_name, params), entries in groups.items():
        if len(entries) < effective_min:
            continue

        # Collapse overrides that already share an MRO ancestor declaring `m_name`.
        declaring_fqns = {cls_rec.fqn for cls_rec, _m, _f in entries}
        root_entries: list[tuple[QueryClassRecord, ClassMemberTuple, str]] = []
        for cls_rec, member, rel_file in sorted(entries, key=lambda item: item[0].fqn):
            mro = index.c3_mro(cls_rec.fqn)
            has_declaring_ancestor = any(anc in declaring_fqns for anc in mro[1:])
            if not has_declaring_ancestor:
                root_entries.append((cls_rec, member, rel_file))

        if len(root_entries) < effective_min:
            continue

        distinct_modules = {cls_rec.owner_module for cls_rec, _m, _f in root_entries}
        if len(distinct_modules) < 2 and not target_leaf:
            continue

        # External consumer callers invoking `.m_name(...)` across the repo.
        root_fqns = {cls_rec.fqn for cls_rec, _m, _f in root_entries}
        consumer_counts: Counter[str] = Counter()
        for (
            src_path,
            _lineno,
            caller_scope,
            mode,
            owner_hint,
            _loop_depth,
            _recv_type,
        ) in index.field_accesses_by_name.get(m_name, ()):
            if mode == "declare":
                continue
            if subtrees and not _matches_subtrees(index.relpath(src_path), subtrees):
                continue
            caller_cls = _enclosing_class_fqn_for_scope(index, caller_scope)
            if caller_cls in root_fqns and owner_hint in {"self", "cls"}:
                continue
            consumer_counts[caller_scope] += 1

        # Average pairwise body-op Jaccard across disjoint roots.
        op_sets = [
            scope_ops.get(f"{cls_rec.fqn}.{m_name}", frozenset())
            for cls_rec, _m, _f in root_entries
        ]
        non_empty = [ops for ops in op_sets if ops]
        avg_sim = 0.0
        if len(non_empty) >= 2:
            sims: list[float] = []
            sample = non_empty[:10]
            for idx_a in range(len(sample)):
                for idx_b in range(idx_a + 1, len(sample)):
                    union_len = len(sample[idx_a] | sample[idx_b])
                    if union_len:
                        sims.append(len(sample[idx_a] & sample[idx_b]) / union_len)
            avg_sim = sum(sims) / len(sims) if sims else 0.0

        # Require real evidence: either shared external consumer callers or high body similarity.
        if not target_leaf and not consumer_counts:
            if avg_sim < 0.35:
                continue

        top_consumers = tuple(
            f"{scope} ({count})"
            for scope, count in consumer_counts.most_common(4)
        )
        member_locs = tuple(
            (cls_rec.fqn, f"{rel_file}:{member[2]}")
            for cls_rec, member, rel_file in root_entries
        )
        sample_targets = " ".join(
            f"{rel_file}:{cls_rec.short_name}"
            for cls_rec, _m, rel_file in root_entries[:4]
        )
        codemod_hint = (
            f"nra codemod adopt-mixin --base <module>:<SharedMixin> "
            f"--targets {sample_targets} --drop-method {m_name} [--apply]"
        )
        clusters.append(
            _ParallelMethodCluster(
                location=member_locs[0][1],
                method=m_name,
                params=params,
                member_count=len(root_entries),
                module_count=len(distinct_modules),
                members=member_locs,
                shared_consumers=top_consumers,
                avg_body_similarity=round(avg_sim, 2),
                codemod_hint=codemod_hint,
            )
        )

    clusters.sort(
        key=lambda row: (
            -int(bool(row.shared_consumers)),
            -row.module_count,
            -row.member_count,
            -row.avg_body_similarity,
            row.method,
        )
    )
    return clusters


def _build_direct_callers_map(
    index: RepositoryQueryIndex,
    target_scopes: frozenset[str],
) -> dict[str, set[str]]:
    """Map clustered callable scope FQNs -> direct caller scopes across the index."""

    target_methods = frozenset(scope.rsplit(".", 1)[-1] for scope in target_scopes)
    callers: dict[str, set[str]] = defaultdict(set)
    for _src_path, refs in index.references_by_path.items():
        for target_sym, _line, caller_scope, role, _expr in refs:
            if role == "call" and target_sym in target_scopes:
                if caller_scope != target_sym:
                    callers[target_sym].add(caller_scope)

    fields_by_name = index.field_accesses_by_name
    for m_name in target_methods:
        for (
            _src_path,
            _line,
            caller_scope,
            mode,
            _owner_hint,
            _loop_depth,
            recv_type,
        ) in fields_by_name.get(m_name, ()):
            if mode == "declare" or not recv_type:
                continue
            resolved_cls = index._resolve_class_fqn(recv_type)
            if not resolved_cls:
                continue
            owner = _resolve_method_owner_in_mro(index, resolved_cls, m_name)
            if owner is not None:
                target_scope = f"{owner[0].fqn}.{m_name}"
                if target_scope in target_scopes and caller_scope != target_scope:
                    callers[target_scope].add(caller_scope)
    return callers


def _disambiguate_cluster_convergence(
    index: RepositoryQueryIndex,
    members: Sequence[_ScopeMotifProfile],
    callers_by_scope: Mapping[str, set[str]],
) -> tuple[type[_ConvergenceRelation], str]:
    """Phase 2: separate convergent parallel paths from Paper 1 Thm 4.8 distinct identities."""

    # 1. Shared caller scope or shared non-trivial caller-class MRO base across distinct members.
    caller_bases_per_member: list[set[str]] = []
    caller_scopes_per_member: list[set[str]] = []
    for member in members:
        m_callers = callers_by_scope.get(member.scope_fqn, set())
        caller_scopes_per_member.append(set(m_callers))
        bases: set[str] = set()
        for c_scope in m_callers:
            c_cls = _enclosing_class_fqn_for_scope(index, c_scope)
            if c_cls:
                bases.add(c_cls)
                bases.update(_non_trivial_mro_ancestors(index, c_cls))
        caller_bases_per_member.append(bases)

    shared_caller_scope_counts: Counter[str] = Counter()
    for c_set in caller_scopes_per_member:
        for c_scope in c_set:
            shared_caller_scope_counts[c_scope] += 1
    common_callers = [s for s, n in shared_caller_scope_counts.items() if n >= 2]
    if common_callers:
        sample = ", ".join(s.rsplit(".", 1)[-1] for s in sorted(common_callers)[:3])
        return _ConvergentCallersRelation, f"shared callers: {sample}"

    shared_base_counts: Counter[str] = Counter()
    for b_set in caller_bases_per_member:
        for base_fqn in b_set:
            shared_base_counts[base_fqn] += 1
    common_bases = [b for b, n in shared_base_counts.items() if n >= 2]
    if common_bases:
        sample = ", ".join(b.rsplit(".", 1)[-1] for b in sorted(common_bases)[:3])
        return _ConvergentCallersRelation, f"shared caller MRO base: {sample}"

    # 2. Same enclosing class or same module.
    distinct_files = {member.rel_file for member in members}
    if len(distinct_files) == 1:
        return _SameOwnerRelation, f"same module: {next(iter(distinct_files))}"

    # 3. Sibling subpackages under a common parent directory (e.g. stages/stage0b & stages/looped).
    parent_dirs = [Path(member.rel_file).parent for member in members]
    distinct_parents = {p.as_posix() for p in parent_dirs}
    if len(distinct_parents) == 1:
        return _SiblingSubpackagesRelation, f"package: {next(iter(distinct_parents))}"
    children_by_gp: dict[str, set[str]] = defaultdict(set)
    for p in parent_dirs:
        gp = p.parent.as_posix()
        if gp and gp != ".":
            children_by_gp[gp].add(p.name)
    sibling_gps = sorted(
        ((gp, sorted(kids)) for gp, kids in children_by_gp.items() if len(kids) >= 2),
        key=lambda item: (-len(item[1]), item[0]),
    )
    if sibling_gps:
        gp, kids = sibling_gps[0]
        return _SiblingSubpackagesRelation, f"{gp}/{{{', '.join(kids[:5])}}}"

    return _DisjointRelation, "disjoint caller graphs & packages (verify distinct identity)"


def _are_mro_related_overrides(
    index: RepositoryQueryIndex,
    prof_a: _ScopeMotifProfile,
    prof_b: _ScopeMotifProfile,
) -> bool:
    if not prof_a.enclosing_cls or not prof_b.enclosing_cls:
        return False
    if prof_a.method_name != prof_b.method_name:
        return False
    if prof_a.enclosing_cls == prof_b.enclosing_cls:
        return True
    mro_a = index.c3_mro(prof_a.enclosing_cls)
    if prof_b.enclosing_cls in mro_a:
        return True
    mro_b = index.c3_mro(prof_b.enclosing_cls)
    return prof_a.enclosing_cls in mro_b


def _score_motif_pair(
    prof_a: _ScopeMotifProfile,
    prof_b: _ScopeMotifProfile,
    *,
    idf: Mapping[str, float],
    norm_a: float,
    norm_b: float,
    min_ops: int,
    distinctive_norm_sq: float,
) -> tuple[float, int]:
    """Compute blended IDF-cosine + ordered-bigram + gated-containment motif similarity.

    Containment credits only a contained side whose IDF mass reaches `distinctive_norm_sq`
    (the corpus median): a helper built from generic tensor ops is "contained" in every large
    orchestrator, which turned orchestrators into hubs that split genuine twins apart.
    """

    shared = prof_a.op_set & prof_b.op_set
    shared_count = len(shared)
    if shared_count < min_ops:
        return 0.0, shared_count
    dot = sum(idf[op] * idf[op] for op in shared)
    denom = norm_a * norm_b
    idf_cos = dot / denom if denom > 0.0 else 0.0

    shared_bg = len(prof_a.bigrams & prof_b.bigrams)
    union_bg = len(prof_a.bigrams | prof_b.bigrams)
    bg_dice = (2.0 * shared_bg) / (len(prof_a.bigrams) + len(prof_b.bigrams)) if union_bg else 0.0
    sym_score = 0.72 * idf_cos + 0.28 * bg_dice

    contain_score = 0.0
    min_set_len = min(len(prof_a.op_set), len(prof_b.op_set))
    smaller_norm_sq = min(norm_a * norm_a, norm_b * norm_b)
    if (
        shared_count >= max(min_ops, 4)
        and shared_bg >= 2
        and smaller_norm_sq >= distinctive_norm_sq
    ):
        if min_set_len > 0:
            idf_contain = dot / smaller_norm_sq if smaller_norm_sq > 0.0 else 0.0
            min_bg_len = min(len(prof_a.bigrams), len(prof_b.bigrams))
            bg_contain = shared_bg / min_bg_len if min_bg_len > 0 else 0.0
            contain_score = 0.85 * (0.72 * idf_contain + 0.28 * bg_contain)

    return max(sym_score, contain_score), shared_count


def _find_parallel_motif_clusters(
    index: RepositoryQueryIndex,
    subtrees: Sequence[str],
    *,
    target_filter: str,
    min_ops: int,
    min_similarity: float,
    min_cluster: int,
    convergent_only: bool,
    edge_scope: type[_MotifEdgeScope],
) -> list[_MotifClusterRow]:
    """Track B: Phase-1 inverted-index IDF motif clustering + Phase-2 caller disambiguation."""

    profiles = _extract_scope_motifs(index, subtrees, min_ops=min_ops)
    n_scopes = len(profiles)
    if n_scopes < 2:
        return []

    df: Counter[str] = Counter()
    for prof in profiles:
        for op in prof.op_set:
            df[op] += 1

    idf: dict[str, float] = {
        op: math.log((n_scopes + 1.0) / (count + 1.0)) + 1.0
        for op, count in df.items()
    }
    norms = [
        math.sqrt(sum(idf[op] * idf[op] for op in prof.op_set))
        for prof in profiles
    ]
    distinctive_norm_sq = statistics.median(norm * norm for norm in norms)

    max_df = max(90, n_scopes // 8)
    postings: dict[str, list[int]] = defaultdict(list)
    for idx, prof in enumerate(profiles):
        for op in prof.op_set:
            if df[op] <= max_df or target_filter:
                postings[op].append(idx)

    callers_by_op: dict[str, list[int]] = defaultdict(list)
    for idx, prof in enumerate(profiles):
        for op in prof.op_set:
            callers_by_op[op].append(idx)
    sole_kernel_pairs = _sole_loop_kernel_pairs(index, profiles, callers_by_op)

    target_lower = target_filter.lower()
    target_indices: set[int] = set()
    if target_lower:
        for idx, prof in enumerate(profiles):
            if (
                prof.scope_fqn.lower().endswith(target_lower)
                or prof.method_name.lower() == target_lower
            ):
                target_indices.add(idx)

    # Candidate pairs sharing >= 2 non-ubiquitous ops (O(N) average, sub-quadratic).
    pair_shared_rare: Counter[tuple[int, int]] = Counter()
    for _op, scope_ids in postings.items():
        if len(scope_ids) < 2 or len(scope_ids) > max_df:
            continue
        if target_indices:
            hit_ids = [sid for sid in scope_ids if sid in target_indices]
            if not hit_ids:
                continue
            for sid_a in hit_ids:
                for sid_b in scope_ids:
                    if sid_a == sid_b:
                        continue
                    pair = (sid_a, sid_b) if sid_a < sid_b else (sid_b, sid_a)
                    pair_shared_rare[pair] += 1
        else:
            for pos_a in range(len(scope_ids)):
                sid_a = scope_ids[pos_a]
                for pos_b in range(pos_a + 1, len(scope_ids)):
                    pair_shared_rare[(sid_a, scope_ids[pos_b])] += 1

    for pair in sole_kernel_pairs:
        if not target_indices or target_indices.intersection(pair):
            pair_shared_rare.setdefault(pair, 0)

    scored_edges: list[_MotifEdge] = []
    adj: dict[int, dict[int, float]] = defaultdict(dict)
    for (idx_a, idx_b), rare_count in pair_shared_rare.items():
        sole_kernel = sole_kernel_pairs.get((idx_a, idx_b), "")
        if rare_count < 2 and not sole_kernel:
            continue
        prof_a = profiles[idx_a]
        prof_b = profiles[idx_b]
        if _are_mro_related_overrides(index, prof_a, prof_b):
            continue
        score, shared_cnt = _score_motif_pair(
            prof_a,
            prof_b,
            idf=idf,
            norm_a=norms[idx_a],
            norm_b=norms[idx_b],
            min_ops=min_ops,
            distinctive_norm_sq=distinctive_norm_sq,
        )
        edge = _MotifEdge(
            score=max(score, min_similarity) if sole_kernel else score,
            shared_count=shared_cnt,
            idx_a=idx_a,
            idx_b=idx_b,
            crosses_modules=prof_a.rel_file != prof_b.rel_file,
            sole_loop_kernel=sole_kernel,
        )
        if edge.score >= min_similarity and edge_scope.admits(edge):
            scored_edges.append(edge)
            adj[idx_a][idx_b] = edge.score
            adj[idx_b][idx_a] = edge.score

    if not scored_edges:
        return []

    scored_edges.sort(key=_MotifEdge.seed_order)
    assigned: set[int] = set()
    raw_clusters: list[tuple[float, list[int]]] = []
    for seed_edge in scored_edges:
        edge_score, seed_a, seed_b = seed_edge.score, seed_edge.idx_a, seed_edge.idx_b
        if seed_a in assigned or seed_b in assigned:
            continue
        members_idx = [seed_a, seed_b]
        assigned.add(seed_a)
        assigned.add(seed_b)
        candidates: Counter[int] = Counter()
        for m_idx in (seed_a, seed_b):
            for nbr, nbr_score in adj[m_idx].items():
                if nbr not in assigned and nbr_score >= min_similarity:
                    candidates[nbr] += 1
        for cand, _deg in sorted(
            candidates.items(),
            key=lambda kv: (
                -kv[1],
                -max(adj[kv[0]].get(seed_a, 0.0), adj[kv[0]].get(seed_b, 0.0)),
            ),
        ):
            if len(members_idx) >= _MAX_CLUSTER_MEMBERS:
                break
            if cand in assigned:
                continue
            # Join if connected to both seeds, strongly connected to either seed,
            # or the sole in-loop co-caller of a kernel with either seed.
            strong_edge = max(adj[cand].get(seed_a, 0.0), adj[cand].get(seed_b, 0.0))
            shares_sole_kernel = any(
                (min(cand, seed), max(cand, seed)) in sole_kernel_pairs
                for seed in (seed_a, seed_b)
            )
            if (
                candidates[cand] >= 2
                or strong_edge >= min_similarity + 0.08
                or shares_sole_kernel
            ):
                members_idx.append(cand)
                assigned.add(cand)
        if len(members_idx) >= min_cluster:
            raw_clusters.append((edge_score, members_idx))

    clustered_scopes = frozenset(
        profiles[idx].scope_fqn
        for _score, m_indices in raw_clusters
        for idx in m_indices
    )
    callers_by_scope = _build_direct_callers_map(index, clustered_scopes)
    rows: list[_MotifClusterRow] = []
    for seed_score, member_indices in raw_clusters:
        member_profs = [profiles[idx] for idx in member_indices]
        relation_cls, relation_detail = _disambiguate_cluster_convergence(
            index, member_profs, callers_by_scope
        )
        if not relation_cls.included_under(convergent_only=convergent_only):
            continue
        # Ops present in at least ceil(len/2) members (or intersection for pairs).
        op_counts: Counter[str] = Counter()
        loop_op_counts: Counter[str] = Counter()
        for prof in member_profs:
            for op in prof.op_set:
                op_counts[op] += 1
            for lop in prof.loop_ops:
                loop_op_counts[lop] += 1
        quorum = max(2, (len(member_profs) + 1) // 2)
        shared_ops = tuple(
            op
            for op, cnt in sorted(
                ((o, c) for o, c in op_counts.items() if c >= quorum),
                key=lambda kv: (-kv[1], -idf.get(kv[0], 0.0), kv[0]),
            )[:12]
        )
        shared_loop_ops = tuple(
            sorted(op for op, cnt in loop_op_counts.items() if cnt >= quorum)[:8]
        )
        member_set = frozenset(member_indices)
        sole_loop_kernels = tuple(
            sorted(
                {
                    kernel
                    for pair, kernel in sole_kernel_pairs.items()
                    if member_set.issuperset(pair)
                }
            )
        )
        member_rows: list[tuple[str, str, tuple[str, ...]]] = []
        for prof in sorted(member_profs, key=lambda item: (item.rel_file, item.line)):
            c_list = tuple(
                sorted(
                    ".".join(c.split(".")[-2:])
                    for c in callers_by_scope.get(prof.scope_fqn, ())
                )[:3]
            )
            member_rows.append((prof.scope_fqn, f"{prof.rel_file}:{prof.line}", c_list))
        lead = member_profs[0]
        hint_targets: list[str] = []
        for prof in member_profs[:4]:
            label = (
                f"{prof.enclosing_cls.rsplit('.', 1)[-1]}.{prof.method_name}"
                if prof.enclosing_cls
                else prof.method_name
            )
            if label not in hint_targets:
                hint_targets.append(label)
        codemod_hint = f"nra query symbol {' '.join(hint_targets[:3])} . --source"
        rows.append(
            _MotifClusterRow(
                location=f"{lead.rel_file}:{lead.line}",
                relation=relation_cls.label,
                relation_detail=relation_detail,
                is_convergent=relation_cls.included_under(convergent_only=True),
                score=round(seed_score, 2),
                member_count=len(member_profs),
                shared_ops=shared_ops,
                shared_loop_ops=shared_loop_ops,
                sole_loop_kernels=sole_loop_kernels,
                members=tuple(member_rows),
                codemod_hint=codemod_hint,
            )
        )

    rel_rank = {cls.label: cls.rank for cls in _ConvergenceRelation.__registry__.values()}
    rows.sort(
        key=lambda row: (
            rel_rank.get(row.relation, 9),
            -row.member_count,
            -row.score,
            -len(row.shared_ops),
            row.location,
        )
    )
    return rows


class ParallelPathsQueryVerb(_OptionalTargetQueryVerb):
    verb_name = "parallel-paths"
    help_text = (
        "Generic two-phase graph clusterer finding (A) unrooted parallel method contracts "
        "and (B) parallel call-op motif implementations disambiguated by caller hierarchy"
    )

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "target",
            nargs="?",
            default="",
            help="Optional callable/method filter or repository root directory",
        )
        parser.add_argument(
            "root",
            nargs="?",
            default=".",
            help="Repository root to query (default: .)",
        )
        parser.add_argument(
            "--root",
            dest="root_override",
            default="",
            help="Repository root to query (overrides positional ROOT)",
        )
        parser.add_argument(
            "--in",
            dest="in_subtrees",
            action="append",
            default=[],
            metavar="SUBTREE",
            help="Restrict scan to relative subtree prefix (repeatable)",
        )
        parser.add_argument(
            "--min-ops",
            type=int,
            default=4,
            help="Minimum shared non-plumbing call ops per motif pair (default: 4)",
        )
        parser.add_argument(
            "--min-similarity",
            type=float,
            default=0.38,
            help="Minimum IDF-cosine / containment motif score in [0, 1] (default: 0.38)",
        )
        parser.add_argument(
            "--min-cluster",
            type=int,
            default=2,
            help="Minimum members per cluster (default: 2; Track A uses max(3, min_cluster) unless targeted)",
        )
        parser.add_argument(
            "--convergent-only",
            action="store_true",
            help="Suppress DISJOINT clusters and show only convergent-caller / sibling-stage clusters",
        )
        parser.add_argument(
            "--cross-module",
            dest="edge_scope",
            action="store_const",
            const=_CrossModuleEdgeScope,
            default=_AnyModuleEdgeScope,
            help="Track B: drop same-module motif edges so clusters only join copies living in different modules",
        )
        parser.add_argument(
            "--limit",
            type=int,
            default=20,
            help="Max clusters per section to print (default: 20; 0=all)",
        )

    @classmethod
    def execute(
        cls,
        index: RepositoryQueryIndex,
        args: argparse.Namespace,
    ) -> QueryResult:
        target_filter, _root = cls._split_target_and_root(args)
        subtrees = _normalize_subtree_prefixes(args.in_subtrees)
        min_ops = max(int(args.min_ops), 2)
        min_similarity = float(args.min_similarity)
        min_cluster = max(int(args.min_cluster), 2)
        convergent_only = bool(args.convergent_only)
        edge_scope: type[_MotifEdgeScope] = args.edge_scope
        limit = int(args.limit)

        method_clusters = _find_parallel_method_contracts(
            index,
            subtrees,
            target_filter=target_filter,
            min_cluster=min_cluster,
        )
        motif_clusters = _find_parallel_motif_clusters(
            index,
            subtrees,
            target_filter=target_filter,
            min_ops=min_ops,
            min_similarity=min_similarity,
            min_cluster=min_cluster,
            convergent_only=convergent_only,
            edge_scope=edge_scope,
        )

        scope_note = f" in {', '.join(subtrees)}" if subtrees else ""
        target_note = f" filter={target_filter!r}" if target_filter else ""
        convergent_count = sum(1 for row in motif_clusters if row.is_convergent)
        lines = [
            f"PARALLEL-PATHS root={index.root}{scope_note}{target_note}",
            (
                f"  summary: unrooted_method_contracts={len(method_clusters)} | "
                f"motif_clusters={len(motif_clusters)} (convergent={convergent_count}) | "
                f"min_ops={min_ops} min_sim={min_similarity:.2f} edges={edge_scope.scope_name}"
            ),
        ]

        lines.append("")
        lines.append(
            f"[TRACK A] UNROOTED PARALLEL METHOD CONTRACTS ({len(method_clusters)}):"
        )
        shown_a = method_clusters if limit <= 0 else method_clusters[:limit]
        for row in shown_a:
            sig = f"{row.method}({', '.join(row.params)})"
            consumers_note = (
                f" | consumers: {', '.join(row.shared_consumers)}"
                if row.shared_consumers
                else ""
            )
            lines.append(
                f"  {sig}  [{row.member_count} disjoint classes across {row.module_count} modules, "
                f"body_sim={row.avg_body_similarity:.2f}]{consumers_note}"
            )
            for cls_fqn, loc in row.members[:6]:
                lines.append(f"    - {cls_fqn} ({loc})")
            if len(row.members) > 6:
                lines.append(f"    ... +{len(row.members) - 6} more classes")
            lines.append(f"    Next: {row.codemod_hint}")
        if limit > 0 and len(method_clusters) > limit:
            lines.append(
                f"  ... +{len(method_clusters) - limit} more (pass --limit 0 to expand)"
            )

        lines.append("")
        lines.append(
            f"[TRACK B] STRUCTURAL MOTIF CLUSTERS + CALL-GRAPH DISAMBIGUATION ({len(motif_clusters)}):"
        )
        shown_b = motif_clusters if limit <= 0 else motif_clusters[:limit]
        for mrow in shown_b:
            loop_tag = (
                f" [in-loop: {', '.join(mrow.shared_loop_ops[:5])}]"
                if mrow.shared_loop_ops
                else ""
            )
            lines.append(
                f"  [{mrow.relation}] ({mrow.relation_detail})  "
                f"members={mrow.member_count}  score={mrow.score:.2f}{loop_tag}"
            )
            lines.append(f"    shared ops: {', '.join(mrow.shared_ops)}")
            if mrow.sole_loop_kernels:
                lines.append(
                    f"    sole in-loop callers of: {', '.join(mrow.sole_loop_kernels[:5])}"
                )
            for scope_fqn, loc, callers in mrow.members:
                caller_str = f"  <- {', '.join(callers)}" if callers else ""
                lines.append(f"    - {scope_fqn} ({loc}){caller_str}")
            lines.append(f"    Next: {mrow.codemod_hint}")
        if limit > 0 and len(motif_clusters) > limit:
            lines.append(
                f"  ... +{len(motif_clusters) - limit} more (pass --limit 0 to expand)"
            )

        return QueryResult.from_lines(
            lines,
            {
                "root": str(index.root),
                "in_subtrees": list(subtrees),
                "target_filter": target_filter,
                "min_ops": min_ops,
                "min_similarity": min_similarity,
                "edge_scope": edge_scope.scope_name,
                "unrooted_method_contracts": [r.to_payload() for r in method_clusters],
                "motif_clusters": [r.to_payload() for r in motif_clusters],
            },
        )


# ---------------------------------------------------------------------------
# 15th verb: First-contact `nra query leverage` meta-command
# ---------------------------------------------------------------------------


def _find_impl13_mro_bypasses(
    index: RepositoryQueryIndex,
    subtrees: Sequence[str],
) -> list[tuple[str, str, str, tuple[str, ...]]]:
    """Scan repo base classes for concrete leaves bypassing rich sibling specializations."""

    ranked: list[tuple[int, int, str, str, str, tuple[str, ...]]] = []
    for cls_rec in index.classes_by_fqn.values():
        subclasses = index.all_subclasses(cls_rec.fqn)
        if len(subclasses) < 3:
            continue
        rows = MroQueryVerb._build_subclass_tree_rows(index, cls_rec.fqn, subclasses)
        direct_bypass_count = sum(1 for row in rows if row[4])
        if direct_bypass_count == 0:
            continue
        max_spec_desc = max((row[3] for row in rows if row[1] == 0), default=0)
        for sub, _depth, _parent, _desc, bypasses in rows:
            if not bypasses:
                continue
            rel = index.relpath(index.module_source_path(sub.owner_module))
            if subtrees and not _matches_subtrees(rel, subtrees):
                continue
            ranked.append(
                (
                    direct_bypass_count,
                    -max_spec_desc,
                    cls_rec.fqn,
                    sub.fqn,
                    f"{rel}:{sub.start_line}",
                    bypasses,
                )
            )
    ranked.sort()
    return [(item[2], item[3], item[4], item[5]) for item in ranked]


def _find_top_monoliths(
    index: RepositoryQueryIndex,
    subtrees: Sequence[str],
    *,
    min_lines: int,
) -> list[tuple[int, int, str, str]]:
    """Rank largest Python modules by declaration span for `nra query slice` carving."""

    ranked: list[tuple[int, int, str, str]] = []
    for mod in index.modules:
        rel_file = index.relpath(mod.source_path)
        if subtrees and not _matches_subtrees(rel_file, subtrees):
            continue
        max_line = max((sym.stop_line for sym in mod.symbols), default=0)
        if max_line < min_lines:
            continue
        top_decls = sum(1 for sym in mod.symbols if "." not in sym.local_qualname)
        ranked.append((max_line, top_decls, mod.import_name, rel_file))
    ranked.sort(key=lambda item: (-item[0], -item[1], item[3]))
    return ranked


class LeverageQueryVerb(_RootOnlyQueryVerb):
    verb_name = "leverage"
    help_text = (
        "First-contact sub-second meta-query ranking highest blast-radius levers: "
        "adoption-matrix suitcases/by-hand wiring, parallel-paths, IMPL-13 bypasses, and monoliths"
    )

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "root",
            nargs="?",
            default=".",
            help="Repository root to query (default: .)",
        )
        parser.add_argument(
            "--in",
            dest="in_subtrees",
            action="append",
            default=[],
            metavar="SUBTREE",
            help="Restrict leverage report to relative subtree prefix (repeatable)",
        )
        parser.add_argument(
            "--min-lines",
            type=int,
            default=400,
            help="Minimum line count for monolith candidates (default: 400)",
        )
        parser.add_argument(
            "--limit",
            type=int,
            default=8,
            help="Max items per lever section (default: 8; 0=all)",
        )

    @classmethod
    def execute(
        cls,
        index: RepositoryQueryIndex,
        args: argparse.Namespace,
    ) -> QueryResult:
        subtrees = _normalize_subtree_prefixes(args.in_subtrees)
        min_lines = max(int(args.min_lines), 100)
        limit = int(args.limit)

        adopt_ns = argparse.Namespace(
            root=str(index.root),
            consumer_subtrees=list(subtrees),
            capabilities="*Capability,*Policy,*Mixin,*Controller",
            consumer_bases=[],
            consumer_entries=[],
            hops=2,
            html_path="",
            limit=limit if limit > 0 else 40,
        )
        adopt_snap = AdoptionMatrixQueryVerb.analyze(index, adopt_ns)
        zero_caller_list = adopt_snap.zero_caller_rows
        hand_wired_list = adopt_snap.hand_wired_rows

        method_clusters = _find_parallel_method_contracts(
            index,
            subtrees,
            target_filter="",
            min_cluster=3,
        )
        motif_clusters = _find_parallel_motif_clusters(
            index,
            subtrees,
            target_filter="",
            min_ops=4,
            min_similarity=0.40,
            min_cluster=2,
            convergent_only=True,
            edge_scope=_AnyModuleEdgeScope,
        )
        bypasses = _find_impl13_mro_bypasses(index, subtrees)
        monoliths = _find_top_monoliths(index, subtrees, min_lines=min_lines)

        scope_note = f" in {', '.join(subtrees)}" if subtrees else ""
        in_flags = "".join(f" --in {s}" for s in subtrees)
        lines = [
            f"LEVERAGE REPORT root={index.root}{scope_note} ({len(index.modules)} modules)",
            (
                f"  summary: by_hand_capabilities={len(hand_wired_list)} | "
                f"zero_caller_suitcases={len(zero_caller_list)} | "
                f"unrooted_contracts={len(method_clusters)} | "
                f"convergent_motifs={len(motif_clusters)} | "
                f"impl13_bypasses={len(bypasses)} | "
                f"monoliths(>={min_lines}L)={len(monoliths)}"
            ),
        ]

        cap = limit if limit > 0 else 1000
        lines.append("")
        lines.append(
            f"1. CAPABILITY BY-HAND WIRING & SUITCASES "
            f"(by_hand={len(hand_wired_list)}, zero_callers={len(zero_caller_list)}):"
        )
        for cell_row in hand_wired_list[:cap]:
            lines.append(
                f"  [by-hand] {cell_row.capability} ({cell_row.location})  "
                f"inherits=[{', '.join(cell_row.inheriting_units)}]  "
                f"by_hand=[{', '.join(cell_row.hand_wired_units)}]"
            )
        for zero_row in zero_caller_list[:cap]:
            lines.append(
                f"  [suitcase] {zero_row.capability}.{zero_row.method} "
                f"({zero_row.location}, subclasses={zero_row.subclass_count})"
            )
        lines.append(
            f"  Next: nra query adoption-matrix {index.root}"
            f"{' --consumers ' + ','.join(subtrees) if subtrees else ''}"
        )

        lines.append("")
        lines.append(
            f"2. PARALLEL UNROOTED CONTRACTS & CONVERGENT MOTIFS "
            f"(contracts={len(method_clusters)}, motifs={len(motif_clusters)}):"
        )
        for row in method_clusters[:cap]:
            sig = f"{row.method}({', '.join(row.params)})"
            lines.append(
                f"  [contract] {sig}  ({row.member_count} disjoint classes, {row.module_count} modules) "
                f"-> {row.codemod_hint}"
            )
        for mrow in motif_clusters[:cap]:
            members_preview = ", ".join(m[0].rsplit(".", 1)[-1] for m in mrow.members[:4])
            lines.append(
                f"  [motif {mrow.score:.2f} {mrow.relation}] {members_preview}  "
                f"ops=[{', '.join(mrow.shared_ops[:6])}]"
            )
        lines.append(f"  Next: nra query parallel-paths {index.root}{in_flags}")

        lines.append("")
        lines.append(f"3. IMPL-13 MRO SPECIALIZATION BYPASSES ({len(bypasses)}):")
        for base_fqn, leaf_fqn, loc, skipped in bypasses[:cap]:
            lines.append(
                f"  {leaf_fqn} ({loc}) inherits {base_fqn.rsplit('.', 1)[-1]} directly — "
                f"bypasses {', '.join(skipped)}"
            )
        if bypasses:
            sample_base = bypasses[0][0].rsplit(".", 1)[-1]
            lines.append(
                f"  Next: nra query mro {sample_base} {index.root}  |  "
                f"nra codemod hoist-base {index.root} ..."
            )

        lines.append("")
        lines.append(f"4. TOP MONOLITHS >= {min_lines}L ({len(monoliths)}):")
        for max_line, decl_cnt, mod_name, rel_file in monoliths[:cap]:
            lines.append(f"  {max_line:5d}L  ({decl_cnt:3d} decls)  {rel_file}")
        if monoliths:
            lines.append(
                f"  Next: nra query slice {monoliths[0][2]} {index.root} --min-lines 40"
            )

        lines.append("")
        lines.append(
            f"5. FULL AUTOMATED ACTION FRONTIER: "
            f"nra {subtrees[0] if subtrees else index.root} --codemod-synthesize-plan --count-member-awareness"
        )

        return QueryResult.from_lines(
            lines,
            {
                "root": str(index.root),
                "in_subtrees": list(subtrees),
                "min_lines": min_lines,
                "hand_wired_capabilities": [r.to_payload() for r in hand_wired_list[:cap]],
                "zero_caller_suitcases": [r.to_payload() for r in zero_caller_list[:cap]],
                "unrooted_contracts": [r.to_payload() for r in method_clusters[:cap]],
                "convergent_motifs": [r.to_payload() for r in motif_clusters[:cap]],
                "impl13_bypasses": [
                    {
                        "base": base_fqn,
                        "leaf": leaf_fqn,
                        "location": loc,
                        "bypasses": list(skipped),
                    }
                    for base_fqn, leaf_fqn, loc, skipped in bypasses[:cap]
                ],
                "monoliths": [
                    {
                        "lines": max_line,
                        "declarations": decl_cnt,
                        "module": mod_name,
                        "file": rel_file,
                    }
                    for max_line, decl_cnt, mod_name, rel_file in monoliths[:cap]
                ],
            },
        )
