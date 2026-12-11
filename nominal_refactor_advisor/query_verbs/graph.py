"""Import-graph, external-dependency, call-site, and monolith-slicing verbs for `nra query`."""

from __future__ import annotations

import argparse
from collections import defaultdict, deque
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from nominal_refactor_advisor.import_cycle_cuts import (
    CycleCutEdge,
    TopLevelImportEdge,
    rank_scc_cut_edges,
)
from nominal_refactor_advisor.query_index import (
    QueryResult,
    RepositoryQueryIndex,
    _tarjan_sccs,
)
from nominal_refactor_advisor.query_limit import ResultLimit
from nominal_refactor_advisor.query_root import QueryRoot
from nominal_refactor_advisor.codemod_cli import ExtractCodemodVerb, MoveCodemodVerb, MovePackageCodemodVerb
from nominal_refactor_advisor.query_records import (
    ClassDecl,
    QueryModuleRecord,
    QuerySymbolRecord,
    ReadAccess,
    UseAccess,
    matches_subtrees,
    normalize_subtree_prefixes,
)
from nominal_refactor_advisor.query_verbs.structure import SubtreeScoped, UnscopedQueryVerb


@dataclass(frozen=True, slots=True)
class _SliceSccRecord:
    """Typed strongly-connected-component summary for `nra query slice`."""

    scc_id: int
    symbols: tuple[str, ...]
    lines: int
    external_refs: int
    deps: tuple[int, ...]
    is_leaf: bool

    def to_payload(self) -> dict[str, object]:
        return {
            "id": self.scc_id,
            "symbols": list(self.symbols),
            "lines": self.lines,
            "external_refs": self.external_refs,
            "deps": list(self.deps),
            "is_leaf": self.is_leaf,
        }


class DepsQueryVerb(UnscopedQueryVerb):
    verb_name = "deps"
    help_text = "Direct/transitive upstream and downstream module dependencies & cycles"
    unscoped_because = "One module's import edges: there is no list of sites for a path prefix to narrow."

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("target", help="Dotted module name or path")
        cls.add_root_argument(parser)
        parser.add_argument(
            "--include-local",
            action="store_true",
            help="Include function-local imports in addition to top-level imports",
        )
        parser.add_argument(
            "--transitive",
            action="store_true",
            help="List full transitive upstream closure",
        )

    @classmethod
    def execute(
        cls,
        index: RepositoryQueryIndex,
        args: argparse.Namespace,
    ) -> QueryResult:
        mod = index.find_module(args.target)
        if not mod:
            return QueryResult.not_found(
                "module",
                args.target,
                index.root,
                suggestions=index.suggest_modules(args.target),
            )

        upstream, downstream = index.internal_graph(include_local=args.include_local)
        direct_up = upstream.get(mod.import_name, ())
        direct_down = downstream.get(mod.import_name, ())
        paths = index.shortest_internal_paths(
            mod.import_name,
            include_local=args.include_local,
        )
        transitive_up = sorted(k for k in paths if k != mod.import_name)

        sccs = _tarjan_sccs(list(upstream.keys()), upstream)
        cycle_scc: tuple[str, ...] = ()
        for scc in sccs:
            if mod.import_name in scc and len(scc) > 1:
                cycle_scc = scc
                break

        rel_file = index.relpath(mod.source_path)
        lines = [
            f"MODULE {mod.import_name} ({rel_file})",
            f"  direct upstream ({len(direct_up)}): {', '.join(direct_up) if direct_up else '(none)'}",
            f"  direct downstream ({len(direct_down)}): {', '.join(direct_down[:20]) if direct_down else '(none)'}"
            + (f" (+{len(direct_down) - 20} more)" if len(direct_down) > 20 else ""),
            f"  transitive upstream: {len(transitive_up)} modules",
            f"  direct external roots ({len(mod.external_roots)}): {', '.join(mod.external_roots) if mod.external_roots else '(none)'}",
        ]
        cut_edges: tuple[CycleCutEdge, ...] = ()
        if cycle_scc:
            lines.append(
                f"  CYCLE SCC ({len(cycle_scc)} modules): {', '.join(cycle_scc)}"
            )
            scc_set = frozenset(cycle_scc)
            scc_adj = {m: frozenset(upstream.get(m, ())) for m in cycle_scc}
            scc_edge_imports_mut: dict[tuple[str, str], list[TopLevelImportEdge]] = defaultdict(list)
            scc_aliases: dict[str, frozenset[str]] = {}
            scc_markers: dict[str, frozenset[str]] = {}
            by_name = index.modules_by_name
            for m_name in cycle_scc:
                rec = by_name.get(m_name)
                if rec is None:
                    continue
                if rec.type_aliases:
                    scc_aliases[m_name] = frozenset(rec.type_aliases)
                if rec.marker_classes:
                    scc_markers[m_name] = frozenset(rec.marker_classes)
                for target, imported_names, lineno, is_top_level in rec.import_edges:
                    if not args.include_local and not is_top_level:
                        continue
                    if target in scc_set and target != m_name:
                        scc_edge_imports_mut[(m_name, target)].append(
                            TopLevelImportEdge(
                                target=target,
                                lineno=lineno,
                                members=imported_names,
                                is_import_from=bool(imported_names),
                            )
                        )
            cut_edges = rank_scc_cut_edges(
                scc_modules=cycle_scc,
                adj=scc_adj,
                edge_imports={
                    pair: tuple(items) for pair, items in scc_edge_imports_mut.items()
                },
                type_aliases_by_module=scc_aliases,
                marker_classes_by_module=scc_markers,
                limit=5,
            )
            if cut_edges:
                lines.append(f"  cheapest cut edges ({len(cut_edges)}):")
                for edge in cut_edges:
                    lines.append(f"    {edge.format_prescription()}")
        else:
            lines.append("  cycle scc: acyclic")

        if args.transitive and transitive_up:
            lines.append("  transitive upstream paths:")
            for target_mod in transitive_up:
                lines.append(f"    {' -> '.join(paths[target_mod])}")

        lines.append("")
        source_path = str(index.module_source_path(mod.import_name))
        if cycle_scc:
            slice_hint = SliceQueryVerb.example_command(
                target=mod.import_name, root_override=str(index.root), min_lines=40,
            )
            extract_hint = ExtractCodemodVerb.example_command(source=source_path, root=str(index.root))
            lines.append(f"Next: {slice_hint}  |  {extract_hint}")
        else:
            hints = [MoveCodemodVerb.example_command(source=source_path, root=str(index.root))]
            if Path(rel_file).parent.as_posix() != ".":
                hints.append(MovePackageCodemodVerb.example_command(
                    source_dir=str(Path(source_path).parent), root=str(index.root),
                ))
            lines.append("Next: " + "  |  ".join(hints))

        payload: dict[str, object] = {
            "module": mod.import_name,
            "file": rel_file,
            "direct_upstream": list(direct_up),
            "direct_downstream": list(direct_down),
            "transitive_upstream": transitive_up,
            "direct_external_roots": list(mod.external_roots),
            "cycle_scc": list(cycle_scc),
            "cheapest_cut_edges": [edge.to_json_dict() for edge in cut_edges],
        }
        return QueryResult.from_lines(lines, payload)


class ExternalDepsQueryVerb(UnscopedQueryVerb):
    verb_name = "external-deps"
    help_text = "Transitive third-party package roots and shortest import chains"
    unscoped_because = "Third-party roots and the chains reaching them from one module or package; `--pkg` names what to trace."

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "target",
            nargs="?",
            default="",
            help="Module to inspect (omit when using --pkg for reverse lookup)",
        )
        cls.add_root_argument(parser)
        parser.add_argument(
            "--pkg",
            default="",
            help="Filter to one third-party root (or reverse-find every importer across the repo)",
        )
        parser.add_argument(
            "--include-local",
            action="store_true",
            help="Include function-local imports as well as top-level imports",
        )

    @classmethod
    def _target_is_root_override(cls, args: argparse.Namespace) -> bool:
        if not args.pkg or not args.target:
            return False
        if args.root is not None or args.root_override is not None:
            return False
        return Path(args.target).is_dir()

    @classmethod
    def resolve_root(cls, args: argparse.Namespace) -> Path:
        if cls._target_is_root_override(args):
            return QueryRoot.resolve(args.target, None)
        return super().resolve_root(args)

    @classmethod
    def execute(
        cls,
        index: RepositoryQueryIndex,
        args: argparse.Namespace,
    ) -> QueryResult:
        if args.pkg and (not args.target or cls._target_is_root_override(args)):
            return cls._reverse_pkg_lookup(index, args)

        mod = index.find_module(args.target)
        if not mod:
            return QueryResult.not_found(
                "module",
                args.target,
                index.root,
                suggestions=index.suggest_modules(args.target),
            )

        paths = index.shortest_internal_paths(
            mod.import_name,
            include_local=args.include_local,
        )
        pkg_chains: dict[str, list[tuple[str, ...]]] = defaultdict(list)
        for reachable_mod, chain in paths.items():
            rec = index.modules_by_name.get(reachable_mod)
            if not rec:
                continue
            roots = rec.all_external_roots if args.include_local else rec.external_roots
            for ext in roots:
                if args.pkg and ext != args.pkg:
                    continue
                pkg_chains[ext].append(chain)

        sorted_pkgs = sorted(pkg_chains)
        lines = [
            f"EXTERNAL DEPS {mod.import_name} ({index.relpath(mod.source_path)})",
            f"  reachable internal modules: {len(paths)}",
            f"  transitive external roots ({len(sorted_pkgs)}): {', '.join(sorted_pkgs) if sorted_pkgs else '(none)'}",
        ]
        chains_json: dict[str, list[list[str]]] = {}
        for pkg in sorted_pkgs:
            chains = sorted(pkg_chains[pkg], key=lambda c: (len(c), c))
            shortest = chains[0]
            lines.append(
                f"  {pkg}  (via {len(chains)} module(s); shortest={len(shortest) - 1} hop(s)): {' -> '.join(shortest)}"
            )
            chains_json[pkg] = [list(c) for c in chains[:10]]

        return QueryResult.from_lines(
            lines,
            {
                "module": mod.import_name,
                "reachable_internal_count": len(paths),
                "external_roots": sorted_pkgs,
                "chains": chains_json,
            },
        )

    @classmethod
    def _reverse_pkg_lookup(
        cls,
        index: RepositoryQueryIndex,
        args: argparse.Namespace,
    ) -> QueryResult:
        pkg = args.pkg
        direct_importers: list[tuple[str, str, int, bool]] = []
        for mod in index.modules:
            for target_mod, _names, lineno, is_top_level in mod.import_edges:
                if not args.include_local and not is_top_level:
                    continue
                if target_mod.split(".", 1)[0] == pkg:
                    direct_importers.append(
                        (
                            mod.import_name,
                            index.relpath(mod.source_path),
                            lineno,
                            is_top_level,
                        )
                    )
                    break

        _, downstream = index.internal_graph(include_local=args.include_local)
        tainted: set[str] = {m[0] for m in direct_importers}
        queue: deque[str] = deque(tainted)
        while queue:
            cur = queue.popleft()
            for dep in downstream.get(cur, ()):
                if dep not in tainted:
                    tainted.add(dep)
                    queue.append(dep)

        direct_importers.sort()
        lines = [
            f"EXTERNAL PACKAGE {pkg!r} in {index.root}",
            f"  direct importers ({len(direct_importers)}), transitive dependents ({len(tainted)}):",
        ]
        for mod_name, rel_file, lineno, is_top in direct_importers:
            scope_tag = "top-level" if is_top else "local"
            lines.append(f"    {mod_name}  ({rel_file}:{lineno})  [{scope_tag}]")

        return QueryResult.from_lines(
            lines,
            {
                "package": pkg,
                "direct_importers": [
                    {
                        "module": m[0],
                        "file": m[1],
                        "line": m[2],
                        "top_level": m[3],
                    }
                    for m in direct_importers
                ],
                "transitive_dependent_count": len(tainted),
            },
        )


@dataclass(frozen=True)
class _TypedMemberTarget:
    """A dotted `Class.member` call target, matched through resolved receiver types.

    `x.member(...)` counts when `x`'s resolved type has `Class` in its MRO, so a call made
    through an annotated parameter, an `X | None`, a `type[X]` or a factory-returned local is
    found even though its source text never spells `Class`.
    """

    token: str
    head: str
    member: str
    class_fqn: str
    scope_note: str

    @classmethod
    def parse(cls, index: RepositoryQueryIndex, token: str) -> _TypedMemberTarget:
        head, _, member = token.rpartition(".")
        matches = index.find_classes(head)
        if len(matches) == 1:
            return cls(token, head, member, matches[0].fqn, "")
        if matches:
            names = ", ".join(sorted(match.fqn for match in matches)[:4])
            return cls(
                token,
                head,
                member,
                "",
                f"{head} names {len(matches)} classes here ({names}); only receivers typed "
                "exactly as one of them are matched",
            )
        return cls(
            token,
            head,
            member,
            "",
            f"scope: this repo only. {head} is declared outside {index.root}: receivers typed "
            f"{head} are matched, but subclasses and callers in other repos are not seen",
        )

    def admits_receiver(self, index: RepositoryQueryIndex, receiver_fqn: str) -> bool:
        if self.class_fqn:
            return self.class_fqn in index.c3_mro(receiver_fqn)
        return receiver_fqn == self.head or receiver_fqn.endswith(f".{self.head}")


class CallsQueryVerb(SubtreeScoped):
    verb_name = "calls"
    help_text = (
        "Cross-repo call sites (including external/tensor methods) & dotted attribute "
        "probes with loop-depth ranking"
    )

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "target",
            help=(
                "Comma-separated call/method names or dotted attribute probes "
                "(e.g. item,tolist,nonzero,cpu or config.hidden_size,config.num_hidden_layers)"
            ),
        )
        cls.add_root_argument(parser)
        cls.add_scope_argument(parser, "Restrict results to relative file/directory prefix (repeatable)")
        parser.add_argument(
            "--in-loop",
            action="store_true",
            help="Only show sites inside for/async for/while/comprehension loops",
        )
        ResultLimit.add_argument(parser, default=80, what="Max matching sites")

    @classmethod
    def build_mcp_argv(cls, *, targets: Sequence[str], root: str) -> list[str]:
        if not targets:
            raise ValueError("Verb 'calls' requires at least one call target")
        return [cls.verb_name, ",".join(targets), root]

    @classmethod
    def target_tokens(cls, args: argparse.Namespace) -> tuple[str, ...]:
        return tuple(part.strip() for part in args.target.split(",") if part.strip())

    @staticmethod
    def _matches_dotted(full_chain: str, token: str) -> bool:
        return full_chain == token or full_chain.endswith(f".{token}")

    @classmethod
    def execute(
        cls,
        index: RepositoryQueryIndex,
        args: argparse.Namespace,
    ) -> QueryResult:
        targets = tuple(
            dict.fromkeys(part.strip() for part in args.target.split(",") if part.strip())
        )
        if not targets:
            return QueryResult.not_found("call target", args.target, index.root)

        bare_targets = frozenset(tok for tok in targets if "." not in tok)
        dotted_targets = tuple(tok for tok in targets if "." in tok)
        subtrees = normalize_subtree_prefixes(args.in_subtrees)
        in_loop_only = bool(args.in_loop)

        hits: list[tuple[str, int, str, str, str, int, str]] = []
        called_dotted_keys: set[tuple[str, int, str]] = set()
        calls_by_path = index.call_sites_by_path
        fields_by_path = index.accesses_by_path(UseAccess) if dotted_targets else {}

        for mod in index.modules:
            rel_path = index.relpath(mod.source_path)
            if not matches_subtrees(rel_path, subtrees):
                continue
            for callee_leaf, callee_dotted, lineno, scope, loop_depth, expr in calls_by_path.get(
                mod.source_path, ()
            ):
                if in_loop_only and loop_depth <= 0:
                    continue
                matched_target = ""
                if callee_leaf in bare_targets:
                    matched_target = callee_leaf
                else:
                    for tok in dotted_targets:
                        if cls._matches_dotted(callee_dotted, tok):
                            matched_target = tok
                            called_dotted_keys.add((rel_path, lineno, callee_dotted))
                            break
                if matched_target:
                    hits.append(
                        (rel_path, lineno, scope, matched_target, "call", loop_depth, expr)
                    )

            if dotted_targets:
                for (
                    fname,
                    lineno,
                    scope,
                    mode,
                    owner_hint,
                    loop_depth,
                    _receiver_type,
                    _receiver_chain,
                ) in fields_by_path.get(mod.source_path, ()):
                    if in_loop_only and loop_depth <= 0:
                        continue
                    full_chain = f"{owner_hint}.{fname}"
                    if (rel_path, lineno, full_chain) in called_dotted_keys:
                        continue
                    for tok in dotted_targets:
                        if cls._matches_dotted(full_chain, tok):
                            hits.append(
                                (
                                    rel_path,
                                    lineno,
                                    scope,
                                    tok,
                                    f"attr:{mode}",
                                    loop_depth,
                                    full_chain,
                                )
                            )
                            break

        typed_targets = tuple(
            _TypedMemberTarget.parse(index, tok) for tok in dotted_targets
        )
        hit_sites = {(item[0], item[1], item[3]) for item in hits}
        unresolved_receivers: dict[str, int] = {}
        for typed in typed_targets:
            unresolved = 0
            for (
                src_path,
                lineno,
                scope,
                mode,
                owner_hint,
                loop_depth,
                receiver_fqn,
            ) in index.accesses_by_name(ReadAccess).get(typed.member, ()):
                rel_path = index.relpath(src_path)
                if not matches_subtrees(rel_path, subtrees):
                    continue
                if in_loop_only and loop_depth <= 0:
                    continue
                if not receiver_fqn:
                    unresolved += 1
                    continue
                if (rel_path, lineno, typed.token) in hit_sites:
                    continue
                if typed.admits_receiver(index, receiver_fqn):
                    hit_sites.add((rel_path, lineno, typed.token))
                    hits.append(
                        (
                            rel_path,
                            lineno,
                            scope,
                            typed.token,
                            f"typed:{receiver_fqn.rsplit('.', 1)[-1]} as {typed.token}",
                            loop_depth,
                            f"{owner_hint}.{typed.member}",
                        )
                    )
            unresolved_receivers[typed.token] = unresolved

        hits.sort(key=lambda item: (-item[5], item[0], item[1], item[3], item[6]))
        in_loop_count = sum(1 for item in hits if item[5] > 0)
        counts_by_target: dict[str, int] = {tok: 0 for tok in targets}
        for item in hits:
            counts_by_target[item[3]] = counts_by_target.get(item[3], 0) + 1

        breakdown = ", ".join(f"{tok}={counts_by_target[tok]}" for tok in targets)
        scope_note = f" --in {','.join(subtrees)}" if subtrees else ""
        loop_note = " --in-loop" if in_loop_only else ""
        lines = [
            f"CALLS {','.join(targets)!r} in {index.root}{scope_note}{loop_note} "
            f"({len(hits)} sites, {in_loop_count} in-loop; {breakdown})"
        ]
        for typed in typed_targets:
            if typed.scope_note:
                lines.append(f"  {typed.token}: {typed.scope_note}")
            if unresolved_receivers.get(typed.token):
                lines.append(
                    f"  {typed.token}: unresolved receivers: {unresolved_receivers[typed.token]} "
                    f"untyped `x.{typed.member}` reads not attributed to any class"
                )
        limit = args.limit
        shown = limit.take(hits)
        for rel_path, lineno, scope, matched_target, kind, loop_depth, expr in shown:
            loop_tag = f"[loop={loop_depth}]"
            lines.append(
                f"  {loop_tag:<8s} {rel_path}:{lineno}  in {scope}  :: {expr}  [{kind}]"
            )
        lines.extend(limit.more(len(hits), "  "))

        return QueryResult.from_lines(
            lines,
            {
                "targets": list(targets),
                "in_subtrees": list(subtrees),
                "in_loop_only": in_loop_only,
                "total": len(hits),
                "in_loop_count": in_loop_count,
                "counts_by_target": counts_by_target,
                "unresolved_receivers": unresolved_receivers,
                "scope_notes": {
                    typed.token: typed.scope_note
                    for typed in typed_targets
                    if typed.scope_note
                },
                "sites": [
                    {
                        "file": item[0],
                        "line": item[1],
                        "scope": item[2],
                        "target": item[3],
                        "kind": item[4],
                        "loop_depth": item[5],
                        "expr": item[6],
                    }
                    for item in hits
                ],
            },
        )


@dataclass(frozen=True)
class ModuleDeclarationGraph:
    """A module's slice roots, attached handlers and dependency components."""

    symbols: dict[str, QuerySymbolRecord]
    handlers: dict[str, list[QuerySymbolRecord]]
    edges: dict[str, set[str]]
    sccs: list[tuple[str, ...]]
    scc_index: dict[str, int]

    @classmethod
    def of(cls, mod: QueryModuleRecord) -> ModuleDeclarationGraph:
        sym_by_name: dict[str, QuerySymbolRecord] = {}
        attached_handlers: dict[str, list[QuerySymbolRecord]] = defaultdict(list)
        for sym in mod.symbols:
            if sym.registered_owner:
                attached_handlers[sym.registered_owner].append(sym)
            elif "." not in sym.local_qualname:
                sym_by_name[sym.local_qualname] = sym

        local_names = frozenset(sym_by_name)
        edges: dict[str, set[str]] = {name: set() for name in local_names}
        for name, sym in sym_by_name.items():
            combined_refs = set(sym.free_names)
            for handler in attached_handlers.get(name, ()):
                combined_refs.update(handler.free_names)
            for dep in combined_refs:
                if dep in local_names and dep != name:
                    edges[name].add(dep)

        sccs = _tarjan_sccs(list(local_names), edges)
        scc_index: dict[str, int] = {}
        for idx, scc in enumerate(sccs):
            for name in scc:
                scc_index[name] = idx
        return cls(sym_by_name, dict(attached_handlers), edges, sccs, scc_index)

    @property
    def class_names(self) -> tuple[str, ...]:
        return tuple(symbol.fqn for symbol in self.symbols.values() if symbol.declares(ClassDecl))


class SliceQueryVerb(UnscopedQueryVerb):
    verb_name = "slice"
    help_text = "Intra-module declaration SCCs & extractable closures for monolith carving"
    unscoped_because = "One module's own declarations: the module is the whole scope."

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("target", help="Dotted module name or file path")
        cls.add_root_argument(parser)
        parser.add_argument(
            "--min-lines",
            type=int,
            default=1,
            help="Only show SCCs with at least this many total lines (default: 1)",
        )
        parser.add_argument(
            "--full-sccs",
            action="store_true",
            help="List every symbol in each SCC instead of truncating after 6",
        )

    @classmethod
    def execute(
        cls,
        index: RepositoryQueryIndex,
        args: argparse.Namespace,
    ) -> QueryResult:
        mod = index.find_module(args.target)
        if not mod:
            return QueryResult.not_found(
                "module",
                args.target,
                index.root,
                suggestions=index.suggest_modules(args.target),
            )

        graph = ModuleDeclarationGraph.of(mod)
        sym_by_name = graph.symbols
        attached_handlers = graph.handlers
        local_names = frozenset(sym_by_name)
        edges = graph.edges
        sccs = graph.sccs
        scc_index = graph.scc_index

        ext_caller_counts: dict[str, int] = defaultdict(int)
        mod_prefix = f"{mod.import_name}."
        refs_by_path = index.references_by_path
        for other in index.modules:
            if other.import_name == mod.import_name:
                continue
            for target_sym, _line, _scope, _role, _expr in refs_by_path.get(
                other.source_path, ()
            ):
                if target_sym.startswith(mod_prefix):
                    top_sym = target_sym[len(mod_prefix) :].split(".", 1)[0]
                    if top_sym in local_names:
                        ext_caller_counts[top_sym] += 1

        rel_file = index.relpath(mod.source_path)
        total_lines = sum(
            s.stop_line - s.start_line + 1
            for s in mod.symbols
            if s.registered_owner or "." not in s.local_qualname
        )
        lines = [
            f"SLICE {mod.import_name} ({rel_file})",
            f"  declarations: {len(sym_by_name)} (+{sum(len(v) for v in attached_handlers.values())} @register handlers), {len(sccs)} SCCs (bottom-up leaf order), ~{total_lines} decl lines",
        ]
        scc_records: list[_SliceSccRecord] = []
        for idx, scc in enumerate(sccs):
            scc_lines = sum(
                sym_by_name[n].stop_line
                - sym_by_name[n].start_line
                + 1
                + sum(
                    h.stop_line - h.start_line + 1
                    for h in attached_handlers.get(n, ())
                )
                for n in scc
            )
            if scc_lines < args.min_lines:
                continue
            dep_sccs = tuple(
                sorted(
                    {
                        scc_index[d]
                        for n in scc
                        for d in edges[n]
                        if scc_index[d] != idx
                    }
                )
            )
            ext_refs = sum(ext_caller_counts.get(n, 0) for n in scc)
            if args.full_sccs or len(scc) <= 6:
                head_names = ", ".join(scc)
            else:
                head_names = f"{', '.join(scc[:6])} (+{len(scc) - 6} more)"
            deps_tag = (
                f"deps=[{','.join(f'#{d}' for d in dep_sccs)}]"
                if dep_sccs
                else "LEAF"
            )
            lines.append(
                f"  #{idx:<2d} ({len(scc):2d} sym, {scc_lines:4d}L, {ext_refs:3d} ext refs, {deps_tag}): {head_names}"
            )
            scc_records.append(
                _SliceSccRecord(
                    scc_id=idx,
                    symbols=tuple(scc),
                    lines=scc_lines,
                    external_refs=ext_refs,
                    deps=dep_sccs,
                    is_leaf=not dep_sccs,
                )
            )

        scc_payloads = [rec.to_payload() for rec in scc_records]
        extract_example: str | None = None
        if scc_records:
            leaf_sccs = [item for item in scc_records if item.is_leaf]
            sample_scc = max(
                leaf_sccs or scc_records,
                key=lambda item: item.lines,
            )
            sample_syms = sample_scc.symbols
            if sample_syms:
                roots_arg = ",".join(sample_syms[:4])
                src_path = Path(rel_file)
                dst_hint = src_path.with_name(f"{src_path.stem}_slice.py").as_posix()
                extract_example = ExtractCodemodVerb.example_command(
                    source=str(index.module_source_path(mod.import_name)),
                    destination=str(index.root / dst_hint), roots=roots_arg, root=str(index.root),
                )
                lines.append("")
                lines.append(
                    "Next (dry-run first, add --apply to write; zero TIME-3 re-export shims):"
                )
                lines.append(f"  {extract_example}")
                lines.append(
                    "Python (multi-stage, zero JSON): from nominal_refactor_advisor.codemod import "
                    "extract_symbol_closure, relocate_module, run_codemod"
                )

        return QueryResult.from_lines(
            lines,
            {
                "module": mod.import_name,
                "file": rel_file,
                "declaration_count": len(sym_by_name),
                "scc_count": len(sccs),
                "sccs": scc_payloads,
                "extract_example_command": extract_example,
            },
        )
