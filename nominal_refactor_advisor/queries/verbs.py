"""Nominal QueryVerb family over ProgramGraph."""

from __future__ import annotations

import ast as _ast
import re
import subprocess as _sp
from collections import Counter, defaultdict, deque
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

from metaclass_registry.declared_family import DeclaredFamily
from pycodify import slice_top_level_declarations
from python_introspect.program_graph import FunctionFact, ParsedModule, ProgramGraph
from python_introspect.static_class_semantics import MethodMember

from nominal_refactor_advisor.laws import (
    DeadNominalClassLaw,
    SingleConsumerHierarchyLaw,
    StaleMemberReadLaw,
)
from nominal_refactor_advisor.model import NamedCliVerbMixin


def _render_numbered_source(
    source: str, start_lineno: int, end_lineno: int, max_lines: int = 80
) -> list[str]:
    all_lines = source.splitlines()
    lo = max(start_lineno, 1)
    hi = min(max(end_lineno, lo), len(all_lines))
    shown = all_lines[lo - 1 : min(hi, lo - 1 + max_lines)]
    out = [f"    {lo + idx:4d} | {txt}" for idx, txt in enumerate(shown)]
    if hi - lo + 1 > max_lines:
        out.append(f"    ... (+{hi - lo + 1 - max_lines} more line(s))")
    return out


def _resolve_module_query(graph: ProgramGraph, raw_target: str) -> ParsedModule | None:
    if raw_target in graph.modules_by_name:
        return graph.modules_by_name[raw_target]
    candidates = [
        (graph.primary_root / raw_target).resolve(),
        (Path.cwd() / raw_target).resolve(),
        *((sib / raw_target).resolve() for sib in graph.sibling_roots),
    ]
    raw_p = Path(raw_target)
    if raw_p.is_absolute():
        candidates.insert(0, raw_p.resolve())
    for cand in candidates:
        if cand in graph.modules_by_path:
            return graph.modules_by_path[cand]
    for mod in graph.modules:
        if mod.rel_path == raw_target or mod.rel_path.endswith(f"/{raw_target}"):
            return mod
    return None


@dataclass(frozen=True, slots=True)
class QueryResult:
    """Rendered output of one structural query execution."""

    verb: str
    text: str
    payload: dict[str, object]


class QueryVerb(NamedCliVerbMixin, DeclaredFamily, affix="QueryVerb"):
    """Nominal base family for structural codebase inspection queries."""

    aliases: ClassVar[tuple[str, ...]] = ()
    _VERBS: ClassVar[list[type[QueryVerb]]] = []

    def __init_subclass__(cls) -> None:
        super().__init_subclass__()
        if cls.verb_name:
            QueryVerb._VERBS.append(cls)

    def execute(
        self,
        graph: ProgramGraph,
        targets: Sequence[str] = (),
        *,
        limit: int = 40,
    ) -> QueryResult:
        """Run this query verb against ``graph``."""
        del graph, targets, limit
        return QueryResult(verb=self.verb_name, text="", payload={})


def registered_query_verbs() -> tuple[type[QueryVerb], ...]:
    return tuple(sorted(QueryVerb._VERBS, key=lambda c: c.verb_name))


def find_query_verb(name: str) -> type[QueryVerb] | None:
    for cls in QueryVerb._VERBS:
        if cls.verb_name == name or name in cls.aliases:
            return cls
    return None


class MroQueryVerb(QueryVerb):
    """Inspect exact CPython C3 MRO, bases, subclasses, registration contracts, and conflicts."""

    verb_name = "mro"
    summary = (
        "Display C3 linearization, direct/transitive subclasses, and lookup conflicts."
    )

    def execute(
        self,
        graph: ProgramGraph,
        targets: Sequence[str] = (),
        *,
        limit: int = 40,
    ) -> QueryResult:
        symbols = [t for t in targets if t != "." and not t.startswith("--")]
        matched: list[str] = []
        if symbols:
            for sym in symbols:
                matched.extend(graph.find_classes_matching(sym))
        else:
            matched = sorted(graph.resolved_classes)[:limit]

        if not matched:
            msg = f"No classes matched {symbols!r} across {len(graph.declarations)} indexed classes."
            return QueryResult(verb=self.verb_name, text=msg, payload={"matches": []})

        sections: list[str] = []
        items_payload: list[dict[str, object]] = []
        for qual in dict.fromkeys(matched):
            rcls = graph.resolved_classes[qual]
            decl = rcls.declaration
            mod = graph.class_module[qual]
            direct_subs = sorted(graph.direct_subclasses_of.get(qual, ()))
            all_subs = sorted(graph.subclasses_of.get(qual, ()))
            lines = [
                f"## {qual} (`{mod.rel_path}:{decl.lineno}`, form={decl.form.__name__})",
                f"  bases: {', '.join(rcls.resolved_bases) or '(none)'}",
                "  C3 MRO:",
            ]
            for idx, anc in enumerate(rcls.mro, start=1):
                tag = (
                    ""
                    if (anc in graph.declarations or anc == "object")
                    else " [external]"
                )
                lines.append(f"    {idx}. {anc}{tag}")
            if rcls.has_registration_contract:
                lines.append(f"  registration: {', '.join(rcls.registration_reasons)}")
            if rcls.effective_abstract_methods:
                lines.append(
                    f"  abstract_methods: {', '.join(sorted(rcls.effective_abstract_methods))}"
                )
            if rcls.lookup_conflicts:
                for c in rcls.lookup_conflicts:
                    lines.append(
                        f"  lookup_conflict: {c.member_name} ({c.winning_provider} shadows {c.shadowed_provider})"
                    )
            lines.append(
                f"  subclasses ({len(direct_subs)} direct, {len(all_subs)} transitive): "
                + (", ".join(all_subs[:limit]) if all_subs else "(none)")
            )
            sections.append("\n".join(lines))
            items_payload.append(
                {
                    "qualname": qual,
                    "mro": list(rcls.mro),
                    "direct_subclasses": direct_subs,
                    "transitive_subclasses": all_subs,
                }
            )
        return QueryResult(
            verb=self.verb_name,
            text="\n\n".join(sections),
            payload={"matches": items_payload},
        )


class OwnersQueryVerb(QueryVerb):
    """Rank owning classes, methods, and functions matching domain keywords across ProgramGraph."""

    verb_name = "owners"
    summary = (
        "Find owning classes, methods, and functions ranked by domain keyword coverage."
    )

    def execute(
        self,
        graph: ProgramGraph,
        targets: Sequence[str] = (),
        *,
        limit: int = 40,
    ) -> QueryResult:
        raw_words = [
            w
            for tok in targets
            if not tok.startswith("--") and tok != "."
            for w in re.findall(r"[a-zA-Z0-9_]+", tok.lower())
            if len(w) >= 2
        ]
        words = list(dict.fromkeys(raw_words))
        if not words:
            return QueryResult(
                verb=self.verb_name,
                text='Pass domain keywords, e.g. `nra query owners "kv cache rope"`.',
                payload={"matches": []},
            )
        stems = {w: (w[:4] if len(w) >= 5 else w) for w in words}

        fn_hits: list[tuple[int, int, str, ParsedModule, FunctionFact, list[str]]] = []
        class_methods: dict[str, list[str]] = defaultdict(list)

        for mod in graph.modules:
            if mod.is_test:
                continue
            for fn in mod.functions:
                name_low = fn.qualname.lower()
                sig_low = fn.signature_text.lower()
                call_tokens = " ".join(c_txt.lower() for c_txt, _, _ in fn.calls)
                matched_reasons: list[str] = []
                name_score = 0
                for w in words:
                    st = stems[w]
                    if w in name_low or st in name_low:
                        matched_reasons.append(f"{w}: name")
                        name_score += 2
                    elif w in sig_low or st in sig_low:
                        matched_reasons.append(f"{w}: sig")
                        name_score += 1
                    elif w in call_tokens or st in call_tokens:
                        matched_reasons.append(f"{w}: calls")
                if not matched_reasons:
                    continue
                if len(words) >= 2 and len(matched_reasons) < 2 and name_score < 2:
                    continue
                fn_hits.append(
                    (
                        len(matched_reasons),
                        name_score,
                        fn.qualname,
                        mod,
                        fn,
                        matched_reasons,
                    )
                )

        fn_hits.sort(key=lambda item: (-item[0], -item[1], item[2]))
        top_fns = fn_hits[:limit]
        for _, _, _, _, fn, _ in top_fns:
            if fn.enclosing_class:
                class_methods[fn.enclosing_class].append(fn.name)

        cls_hits: list[tuple[int, str]] = []
        for qual, decl in sorted(graph.declarations.items()):
            mod = graph.class_module[qual]
            if mod.is_test:
                continue
            hay = (
                f"{qual.lower()} "
                + " ".join(b.lower() for b in decl.base_exprs)
                + " "
                + " ".join(m.name.lower() for m in decl.members)
            )
            hit_words = [w for w in words if w in hay or stems[w] in hay]
            min_req = 1 if len(words) == 1 else 2
            if len(hit_words) >= min_req:
                cls_hits.append((len(hit_words), qual))
        cls_hits.sort(key=lambda item: (-item[0], item[1]))

        lines = [
            f"# Keyword Owners for `{' '.join(words)}` ({len(fn_hits)} function/method hit(s), {len(cls_hits)} class hit(s))"
        ]
        for hit_cnt, _, qual, mod, fn, reasons in top_fns:
            lines.append(
                f"  {qual}  `{mod.rel_path}:{fn.lineno}`  [{hit_cnt}/{len(words)} words] "
                + "; ".join(reasons)
            )
        if class_methods or cls_hits:
            lines.append("  classes holding these:")
            shown_cls: set[str] = set()
            for c_qual, m_list in sorted(
                class_methods.items(), key=lambda kv: (-len(kv[1]), kv[0])
            )[: max(limit // 2, 10)]:
                shown_cls.add(c_qual)
                uniq_m = ", ".join(dict.fromkeys(m_list))
                c_mod = graph.class_module.get(c_qual)
                loc_tag = f" (`{c_mod.rel_path}`)" if c_mod is not None else ""
                lines.append(f"    {c_qual}{loc_tag}: {uniq_m}")
            for cnt, c_qual in cls_hits[: max(limit // 2, 10)]:
                if c_qual in shown_cls:
                    continue
                decl = graph.declarations[c_qual]
                c_mod = graph.class_module[c_qual]
                mem_preview = (
                    ", ".join(m.name for m in decl.members[:6]) or "(marker/record)"
                )
                lines.append(
                    f"    {c_qual} (`{c_mod.rel_path}:{decl.lineno}`) [{cnt}/{len(words)} words]: {mem_preview}"
                )
        return QueryResult(
            verb=self.verb_name,
            text="\n".join(lines),
            payload={
                "keywords": words,
                "function_hits": [item[2] for item in top_fns],
                "class_hits": [item[1] for item in cls_hits[:limit]],
            },
        )


class FileContextQueryVerb(QueryVerb):
    """Summarize a file's stratum, inbound/outbound imports, nominal classes, and functions."""

    verb_name = "file-context"
    summary = "Inspect module imports, inbound reachers, classes (explicit & dynamic), and signatures."

    def execute(
        self,
        graph: ProgramGraph,
        targets: Sequence[str] = (),
        *,
        limit: int = 40,
    ) -> QueryResult:
        raw_targets = [t for t in targets if not t.startswith("--") and t != "."]
        if not raw_targets:
            return QueryResult(
                verb=self.verb_name,
                text="Pass one or more file paths or dotted module names.",
                payload={},
            )
        sections: list[str] = []
        payload_files: list[dict[str, object]] = []
        internal_names = set(graph.modules_by_name)

        for raw in raw_targets:
            mod = _resolve_module_query(graph, raw)
            if mod is None:
                sections.append(f"Module `{raw}` not found in indexed ProgramGraph.")
                continue
            sp = graph.stratum_of(mod.module_name)
            stratum_label = sp.name if sp is not None else "(unassigned)"
            inbound = sorted(
                other.rel_path
                for other in graph.modules
                if other.module_name != mod.module_name
                and any(
                    imp == mod.module_name or imp.startswith(f"{mod.module_name}.")
                    for imp in other.imported_modules
                )
            )
            internal_out = sorted(
                imp
                for imp in mod.imported_modules
                if imp in internal_names and imp != mod.module_name
            )
            external_out = sorted(
                {
                    imp.split(".", 1)[0]
                    for imp in mod.imported_modules
                    if imp.split(".", 1)[0]
                    and not any(
                        m_name == imp.split(".", 1)[0]
                        or m_name.startswith(f"{imp.split('.', 1)[0]}.")
                        for m_name in internal_names
                    )
                }
            )
            lines = [
                f"# File Context: `{mod.rel_path}` (`{mod.module_name}`, {mod.line_count} LOC, stratum={stratum_label})",
                f"  inbound importers ({len(inbound)}): "
                + (", ".join(inbound[:12]) if inbound else "(none)"),
                f"  internal imports ({len(internal_out)}): "
                + (", ".join(internal_out[:12]) if internal_out else "(none)"),
                f"  external packages ({len(external_out)}): "
                + (", ".join(external_out[:15]) if external_out else "(none)"),
                f"  classes ({len(mod.declarations)}):",
            ]
            for decl in mod.declarations[:limit]:
                rcls = graph.resolved_classes.get(decl.qualname)
                bases_txt = (
                    ", ".join(rcls.resolved_bases if rcls else decl.base_exprs)
                    or "object"
                )
                mems_txt = ", ".join(f"{m.name}:{m.lineno}" for m in decl.members[:10])
                extra_m = (
                    f" (+{len(decl.members) - 10} more)"
                    if len(decl.members) > 10
                    else ""
                )
                lines.append(
                    f"    {decl.simple_name} [{decl.form.__name__}] "
                    f"({mod.rel_path}:{decl.lineno}-{decl.end_lineno}) "
                    f"bases=[{bases_txt}] members=[{mems_txt}{extra_m}]"
                )
            top_or_nested_fns = [fn for fn in mod.functions if not fn.is_method]
            lines.append(f"  functions ({len(top_or_nested_fns)}):")
            for fn in top_or_nested_fns[:limit]:
                short_q = fn.qualname.removeprefix(f"{mod.module_name}.")
                lines.append(
                    f"    {short_q} ({mod.rel_path}:{fn.lineno}-{fn.end_lineno})  :: {fn.signature_text}"
                )
            if len(top_or_nested_fns) > limit:
                lines.append(f"    ... +{len(top_or_nested_fns) - limit} more")
            sections.append("\n".join(lines))
            payload_files.append(
                {
                    "rel_path": mod.rel_path,
                    "module_name": mod.module_name,
                    "line_count": mod.line_count,
                    "classes": [d.qualname for d in mod.declarations],
                    "inbound_importers": inbound,
                }
            )
        return QueryResult(
            verb=self.verb_name,
            text="\n\n".join(sections),
            payload={"files": payload_files},
        )


class SinksQueryVerb(QueryVerb):
    """Trace inter-procedural [IN-LOOP] vs [OUTSIDE-LOOP] side-effect sinks or repo leaf sinks."""

    verb_name = "sinks"
    summary = (
        "Trace inter-procedural cuda/disk/proc/net side-effect sinks ([IN-LOOP] vs "
        "[OUTSIDE-LOOP]) or list dependency-DAG leaf modules and dead classes."
    )

    def _trace_call_sinks(
        self,
        graph: ProgramGraph,
        queries: Sequence[str],
        limit: int,
    ) -> QueryResult:
        seeds: list[tuple[ParsedModule, FunctionFact]] = []
        for q in queries:
            seeds.extend(graph.find_functions_matching(q))
            mod_match = _resolve_module_query(graph, q)
            if mod_match is not None:
                seeds.extend((mod_match, fn) for fn in mod_match.functions)

        if not seeds:
            return QueryResult(
                verb=self.verb_name,
                text=f"No functions or methods matched {list(queries)!r}.",
                payload={"in_loop": [], "outside_loop": []},
            )

        in_loop_hits: list[str] = []
        outside_hits: list[str] = []
        visited: set[tuple[str, bool]] = set()
        queue: deque[tuple[ParsedModule, FunctionFact, bool, tuple[str, ...]]] = deque()
        seen_seeds: set[str] = set()
        for mod, fn in seeds:
            if fn.qualname in seen_seeds:
                continue
            seen_seeds.add(fn.qualname)
            queue.append((mod, fn, False, (fn.qualname,)))
            visited.add((fn.qualname, False))

        while queue:
            mod, fn, path_loop, chain = queue.popleft()
            for cat, expr_txt, ln, local_loop in fn.direct_sinks:
                eff_loop = path_loop or local_loop
                entry = (
                    f"  - [{cat.upper()}] `{mod.rel_path}:{ln}` `{expr_txt}(...)` "
                    f"via {' -> '.join(chain)}"
                )
                if eff_loop:
                    if entry not in in_loop_hits:
                        in_loop_hits.append(entry)
                else:
                    if entry not in outside_hits:
                        outside_hits.append(entry)

            if len(chain) >= 6:
                continue
            for callee_txt, _, edge_loop in fn.calls:
                short_c = callee_txt.rsplit(".", 1)[-1]
                next_loop = path_loop or edge_loop
                candidates = graph.find_functions_matching(callee_txt)
                if not candidates:
                    candidates = tuple(
                        pair
                        for pair in graph.functions_by_short_name.get(short_c, ())
                        if not fn.enclosing_class
                        or pair[1].enclosing_class == fn.enclosing_class
                        or not pair[1].is_method
                    )[:4]
                for c_mod, c_fn in candidates:
                    state = (c_fn.qualname, next_loop)
                    if state not in visited:
                        visited.add(state)
                        queue.append((c_mod, c_fn, next_loop, (*chain, c_fn.qualname)))

        lines = [
            (
                f"# Inter-Procedural Side-Effect Sinks from `{', '.join(queries)}` "
                f"({len(in_loop_hits)} [IN-LOOP], {len(outside_hits)} [OUTSIDE-LOOP])"
            ),
            f"## [IN-LOOP] Side-Effect Sinks ({len(in_loop_hits)}):",
            *(in_loop_hits[:limit] or ["  (none)"]),
            f"## [OUTSIDE-LOOP] Side-Effect Sinks ({len(outside_hits)}):",
            *(outside_hits[:limit] or ["  (none)"]),
        ]
        return QueryResult(
            verb=self.verb_name,
            text="\n".join(lines),
            payload={"in_loop": in_loop_hits, "outside_loop": outside_hits},
        )

    def execute(
        self,
        graph: ProgramGraph,
        targets: Sequence[str] = (),
        *,
        limit: int = 40,
    ) -> QueryResult:
        queries = [t for t in targets if t != "." and not t.startswith("--")]
        if queries:
            return self._trace_call_sinks(graph, queries, limit)

        inbound_counts: dict[str, int] = {
            m.module_name: 0 for m in graph.modules if m.is_writable and not m.is_test
        }
        for mod in graph.modules:
            for imp in mod.imported_modules:
                if imp in inbound_counts and imp != mod.module_name:
                    inbound_counts[imp] += 1
        leaf_mods = sorted(m_name for m_name, cnt in inbound_counts.items() if cnt == 0)
        dead_findings = DeadNominalClassLaw().check(graph)
        hot_loop_sinks: list[str] = []
        for mod in graph.modules:
            if not mod.is_writable or mod.is_test:
                continue
            for fn in mod.functions:
                for cat, expr_txt, ln, in_lp in fn.direct_sinks:
                    if in_lp:
                        hot_loop_sinks.append(
                            f"  - [IN-LOOP {cat.upper()}] `{mod.rel_path}:{ln}` in `{fn.qualname}` (`{expr_txt}`)"
                        )
        lines = [
            (
                f"# Dependency & Side-Effect Sinks ({len(leaf_mods)} zero-importer prod modules, "
                f"{len(dead_findings)} dead classes, {len(hot_loop_sinks)} [IN-LOOP] side-effect sites)"
            ),
            "## Zero-Importer Production Modules:",
            *(
                f"  - {m} (`{graph.modules_by_name[m].rel_path}`)"
                for m in leaf_mods[:limit]
            ),
        ]
        if dead_findings:
            lines.append("## Certified Dead Classes:")
            for f in dead_findings[:limit]:
                lines.append(
                    f"  - {f.symbol} (`{f.location.display(graph.primary_root)}`)"
                )
        if hot_loop_sinks:
            lines.append(
                f"## Direct [IN-LOOP] Side-Effect Sites ({len(hot_loop_sinks)}):"
            )
            lines.extend(hot_loop_sinks[:limit])
        return QueryResult(
            verb=self.verb_name,
            text="\n".join(lines),
            payload={
                "leaf_modules": leaf_mods,
                "dead_classes": [f.symbol for f in dead_findings],
                "in_loop_sinks": len(hot_loop_sinks),
            },
        )


class DeadQueryVerb(QueryVerb):
    """Report certified dead nominal classes (explicit & dynamic) and unreferenced leaf modules."""

    verb_name = "dead"
    summary = "List certified dead explicit/dynamic classes and zero-importer production modules."

    def execute(
        self,
        graph: ProgramGraph,
        targets: Sequence[str] = (),
        *,
        limit: int = 40,
    ) -> QueryResult:
        del targets
        dead_findings = DeadNominalClassLaw().check(graph)
        by_form: Counter[str] = Counter()
        for f in dead_findings:
            decl = graph.declarations.get(f.symbol)
            if decl is not None:
                by_form[decl.form.__name__] += 1
        rem_loc = sum(f.removable_loc for f in dead_findings)
        form_summary = (
            ", ".join(f"{k}={v}" for k, v in sorted(by_form.items())) or "none"
        )
        lines = [
            f"# Certified Dead Nominal Classes ({len(dead_findings)} class(es), ~{rem_loc:,} removable LOC | {form_summary})"
        ]
        for f in dead_findings[:limit]:
            decl = graph.declarations.get(f.symbol)
            f_tag = decl.form.__name__ if decl is not None else "Class"
            lines.append(
                f"  - `{f.symbol}` [{f_tag}] (`{f.location.display(graph.primary_root)}`, ~{f.removable_loc} LOC)"
            )
        if dead_findings:
            lines.append(
                f"Next: nra codemod --root {graph.primary_root} quotient-merge --apply"
            )
        return QueryResult(
            verb=self.verb_name,
            text="\n".join(lines),
            payload={
                "dead_count": len(dead_findings),
                "removable_loc": rem_loc,
                "by_form": dict(by_form),
                "symbols": [f.symbol for f in dead_findings],
            },
        )


class StaleMembersQueryVerb(QueryVerb):
    """Report whole-repo reads of attributes absent from their receiver's closed nominal family."""

    verb_name = "stale-members"
    summary = "Find attribute reads on closed first-party receivers whose family declares no such member."

    def execute(
        self,
        graph: ProgramGraph,
        targets: Sequence[str] = (),
        *,
        limit: int = 40,
    ) -> QueryResult:
        del targets
        findings = StaleMemberReadLaw().check(graph)
        checked_reads = sum(
            1
            for m in graph.modules
            if m.is_writable and not m.is_test
            for s in m.typed_attributes
            if not s.is_write and s.receiver_type
        )
        lines = [
            f"# Stale Member Reads ({len(findings)} stale read(s) across {checked_reads:,} typed attribute read(s))"
        ]
        for f in findings[:limit]:
            lines.append(
                f"  - `{f.location.display(graph.primary_root)}` [{f.symbol}]: {f.message}"
            )
        if not findings:
            lines.append(
                "  Zero stale member reads detected on closed first-party families."
            )
        return QueryResult(
            verb=self.verb_name,
            text="\n".join(lines),
            payload={
                "stale_count": len(findings),
                "checked_typed_reads": checked_reads,
            },
        )


class SliceQueryVerb(QueryVerb):
    """Inspect intra-module declaration SCCs and extractable symbol closures for monolith carving."""

    verb_name = "slice"
    summary = "Compute intra-module declaration SCCs and private helper closure for move-symbol."

    def execute(
        self,
        graph: ProgramGraph,
        targets: Sequence[str] = (),
        *,
        limit: int = 40,
    ) -> QueryResult:
        pos = [t for t in targets if not t.startswith("--") and t != "."]
        if not pos:
            return QueryResult(
                verb=self.verb_name,
                text="Pass `<file_path> [SeedSymbol1,SeedSymbol2...]` to inspect declaration SCCs.",
                payload={},
            )
        mod = _resolve_module_query(graph, pos[0])
        if mod is None:
            return QueryResult(
                verb=self.verb_name,
                text=f"Module `{pos[0]}` not found in indexed ProgramGraph.",
                payload={},
            )
        seeds = [s.strip() for tok in pos[1:] for s in tok.split(",") if s.strip()]
        sliced = slice_top_level_declarations(mod.source, seeds)
        multi_sccs = [scc for scc in sliced.sccs if len(scc) >= 2]
        lines = [
            f"# Declaration Slice & SCCs for `{mod.rel_path}` ({len(sliced.sccs)} SCC(s), {len(multi_sccs)} multi-symbol cycle(s))"
        ]
        if multi_sccs:
            lines.append("## Multi-Symbol Coupled SCCs:")
            for scc in multi_sccs[:limit]:
                lines.append(f"  - [{len(scc)} symbols] {', '.join(scc)}")
        else:
            lines.append(
                "  All top-level declarations form a DAG (0 intra-module cycles)."
            )

        if seeds:
            lines.extend(
                [
                    f"## Extractable Closure for `{', '.join(seeds)}`:",
                    f"  moved symbols ({len(sliced.moved_symbols)}): {', '.join(sliced.moved_symbols) or '(not found)'}",
                    f"  remaining module needs from moved: {', '.join(sliced.remaining_needs_from_moved) or '(none)'}",
                    f"  moved closure needs from remaining: {', '.join(sliced.moved_needs_from_remaining) or '(none)'}",
                    f"  required external/module imports ({len(sliced.required_import_lines)}): "
                    + ("; ".join(sliced.required_import_lines[:8]) or "(none)"),
                    f"Next: nra codemod --root {graph.primary_root} move-symbol {mod.rel_path} {','.join(seeds)} <dst_file.py>",
                ]
            )
        return QueryResult(
            verb=self.verb_name,
            text="\n".join(lines),
            payload={
                "rel_path": mod.rel_path,
                "scc_count": len(sliced.sccs),
                "multi_sccs": [list(s) for s in multi_sccs],
                "moved_symbols": list(sliced.moved_symbols),
                "remaining_needs_from_moved": list(sliced.remaining_needs_from_moved),
                "moved_needs_from_remaining": list(sliced.moved_needs_from_remaining),
            },
        )


class SymbolQueryVerb(QueryVerb):
    """Locate declaration site, members, typed references, and optional ``--source`` of a symbol."""

    verb_name = "symbol"
    summary = "Trace declaration (including Class.method & nested defs), typed refs, and --source."

    def _describe_class_member(
        self,
        graph: ProgramGraph,
        cls_qual: str,
        member_name: str,
        *,
        show_source: bool,
        limit: int,
    ) -> list[str]:
        lines: list[str] = []
        rcls = graph.resolved_classes[cls_qual]
        family_set = set(rcls.mro) | set(graph.subclasses_of.get(cls_qual, ()))
        fn_key = f"{cls_qual}.{member_name}"
        if fn_key in graph.functions_by_qualname:
            mod, fn = graph.functions_by_qualname[fn_key]
            lines.append(
                f"{fn.qualname}  [{'method' if fn.is_method else 'function'}]  "
                f"(`{mod.rel_path}:{fn.lineno}-{fn.end_lineno}`)  :: {fn.signature_text}"
            )
            src_span = (mod, fn.lineno, fn.end_lineno)
        else:
            winner_q = rcls.winner_map().get(member_name, cls_qual)
            w_decl = graph.declarations.get(winner_q, rcls.declaration)
            w_mod = graph.class_module[winner_q]
            mem = w_decl.member_map().get(member_name)
            if mem is None:
                return []
            lines.append(
                f"{winner_q}.{member_name}  [{type(mem).__name__}]  (`{w_mod.rel_path}:{mem.lineno}`)"
            )
            mem_end = (
                mem.lineno + max(len(mem.source_text.splitlines()) - 1, 0)
                if isinstance(mem, MethodMember)
                else mem.lineno
            )
            src_span = (w_mod, mem.lineno, mem_end)

        typed_matches: list[str] = []
        other_typed: list[str] = []
        untyped_matches: list[str] = []
        for mod in graph.modules:
            for site in mod.typed_attributes:
                if site.attr_name != member_name:
                    continue
                rw = "write" if site.is_write else "read"
                if site.receiver_type:
                    resolved_r = graph.resolve_symbol(
                        mod.module_name, site.receiver_type
                    )
                    if resolved_r in family_set:
                        r_short = (
                            graph.declarations[resolved_r].simple_name
                            if resolved_r in graph.declarations
                            else site.receiver_type
                        )
                        typed_matches.append(
                            f"      `{mod.rel_path}:{site.lineno}` in `{site.enclosing_symbol}` "
                            f"(`{site.receiver_expr}.{member_name}` : {r_short}) [{rw}]"
                        )
                    else:
                        other_typed.append(
                            f"      `{mod.rel_path}:{site.lineno}` in `{site.enclosing_symbol}` "
                            f"(`{site.receiver_expr}.{member_name}` : {site.receiver_type}) [{rw}]"
                        )
                else:
                    untyped_matches.append(
                        f"      `{mod.rel_path}:{site.lineno}` in `{site.enclosing_symbol}` "
                        f"(`{site.receiver_expr}.{member_name}`) [{rw}]"
                    )
        total_refs = len(typed_matches) + len(untyped_matches) + len(other_typed)
        short_cls = rcls.declaration.simple_name
        lines.append(
            f"  attribute refs across repo ({total_refs} total: "
            f"{len(typed_matches)} typed match [{short_cls}], "
            f"{len(untyped_matches)} untyped, {len(other_typed)} other typed):"
        )
        if typed_matches:
            lines.append(f"    [typed matches: {short_cls}] ({len(typed_matches)}):")
            lines.extend(typed_matches[:limit])
        if untyped_matches:
            lines.append(f"    [untyped / name-only] ({len(untyped_matches)}):")
            lines.extend(untyped_matches[: max(limit // 2, 10)])
        if show_source:
            lines.append("  source:")
            lines.extend(
                _render_numbered_source(src_span[0].source, src_span[1], src_span[2])
            )
        return lines

    def execute(
        self,
        graph: ProgramGraph,
        targets: Sequence[str] = (),
        *,
        limit: int = 40,
    ) -> QueryResult:
        show_source = "--source" in targets
        symbols = [t for t in targets if t != "." and not t.startswith("--")]
        if not symbols:
            return QueryResult(
                verb=self.verb_name, text="Pass a symbol name to inspect.", payload={}
            )

        lines: list[str] = []
        for sym in symbols:
            handled_dotted_member = False
            if "." in sym and sym not in graph.declarations:
                owner_part, member_part = sym.rsplit(".", 1)
                owner_classes = graph.find_classes_matching(owner_part)
                for cls_q in owner_classes:
                    desc = self._describe_class_member(
                        graph, cls_q, member_part, show_source=show_source, limit=limit
                    )
                    if desc:
                        lines.extend(desc)
                        handled_dotted_member = True
            if handled_dotted_member:
                continue

            short = sym.rsplit(".", 1)[-1]
            cls_matches = graph.find_classes_matching(sym)
            for qual in cls_matches:
                decl = graph.declarations[qual]
                mod = graph.class_module[qual]
                rcls = graph.resolved_classes[qual]
                bases_s = ", ".join(rcls.resolved_bases) or "object"
                mem_names = ", ".join(m.name for m in decl.members[:20]) or "(empty)"
                lines.append(
                    f"class `{qual}` at `{mod.rel_path}:{decl.lineno}-{decl.end_lineno}` "
                    f"[{decl.form.__name__}] bases=({bases_s}) members: {mem_names}"
                )
                if show_source:
                    lines.append("  source:")
                    lines.extend(
                        _render_numbered_source(
                            mod.source, decl.lineno, decl.end_lineno
                        )
                    )

            fn_matches = graph.find_functions_matching(sym)
            for mod, fn in fn_matches[:limit]:
                if cls_matches and fn.is_method and fn.name != short:
                    continue
                lines.append(
                    f"def `{fn.qualname}` at `{mod.rel_path}:{fn.lineno}-{fn.end_lineno}` :: {fn.signature_text}"
                )
                if show_source:
                    lines.append("  source:")
                    lines.extend(
                        _render_numbered_source(mod.source, fn.lineno, fn.end_lineno)
                    )

            ref_sites: list[str] = []
            for mod in graph.modules:
                occ = mod.name_uses.get(short, ())
                if occ:
                    sample = ", ".join(str(ln) for ln in occ[:5])
                    ref_sites.append(
                        f"  - `{mod.rel_path}`: lines {sample} ({len(occ)} use(s))"
                    )
            lines.append(f"References to `{short}` ({len(ref_sites)} module(s)):")
            lines.extend(ref_sites[:limit])
        return QueryResult(verb=self.verb_name, text="\n".join(lines), payload={})


class ReachersQueryVerb(QueryVerb):
    """Find reverse importers, callers, and subclasses reaching a module or symbol."""

    verb_name = "reachers"
    summary = "List modules, callers, and subclasses that import or reference a target."

    def execute(
        self,
        graph: ProgramGraph,
        targets: Sequence[str] = (),
        *,
        limit: int = 40,
    ) -> QueryResult:
        symbols = [t for t in targets if t != "." and not t.startswith("--")]
        if not symbols:
            return QueryResult(
                verb=self.verb_name, text="Pass a module or symbol target.", payload={}
            )
        target = symbols[0]
        short = target.rsplit(".", 1)[-1]
        importers: list[str] = []
        referencers: list[str] = []
        for mod in graph.modules:
            if any(
                imp == target or imp.endswith(f".{target}")
                for imp in mod.imported_modules
            ):
                importers.append(f"  - `{mod.module_name}` (`{mod.rel_path}`)")
            if short in mod.name_uses:
                cnt = len(mod.name_uses[short])
                referencers.append(f"  - `{mod.rel_path}` ({cnt} occurrence(s))")
        lines = [
            f"# Reachers of `{target}`",
            f"## Importing Modules ({len(importers)}):",
            *(importers[:limit] or ["  (none)"]),
            f"## Symbol Referencers of `{short}` ({len(referencers)}):",
            *(referencers[:limit] or ["  (none)"]),
        ]
        return QueryResult(verb=self.verb_name, text="\n".join(lines), payload={})


class FieldQueryVerb(QueryVerb):
    """Trace declaring classes, typed readers, and writers of an attribute or field name."""

    verb_name = "field"
    summary = "Inspect class declarations, typed receiver distribution, reads, and writes for a field."

    def execute(
        self,
        graph: ProgramGraph,
        targets: Sequence[str] = (),
        *,
        limit: int = 40,
    ) -> QueryResult:
        fields = [t for t in targets if t != "." and not t.startswith("--")]
        if not fields:
            return QueryResult(
                verb=self.verb_name, text="Pass a field/attribute name.", payload={}
            )
        fname = fields[0]
        owners: list[str] = []
        for qual, decl in sorted(graph.declarations.items()):
            if fname in decl.member_map():
                mod = graph.class_module[qual]
                owners.append(
                    f"  - `{qual}` (`{mod.rel_path}:{decl.member_map()[fname].lineno}`)"
                )

        recv_counts: Counter[str] = Counter()
        read_sites: list[str] = []
        write_sites: list[str] = []
        for mod in graph.modules:
            for site in mod.typed_attributes:
                if site.attr_name != fname:
                    continue
                r_label = site.receiver_type or "<untyped>"
                recv_counts[r_label] += 1
                loop_tag = " [IN-LOOP]" if site.in_loop else ""
                type_tag = f" : {site.receiver_type}" if site.receiver_type else ""
                entry = (
                    f"  - `{mod.rel_path}:{site.lineno}` in `{site.enclosing_symbol}` "
                    f"(`{site.receiver_expr}.{fname}`{type_tag}){loop_tag}"
                )
                if site.is_write:
                    write_sites.append(entry)
                else:
                    read_sites.append(entry)

        recv_summary = (
            ", ".join(f"{k} ({v})" for k, v in recv_counts.most_common(8)) or "(none)"
        )
        lines = [
            f"# Field / Attribute `{fname}` ({len(owners)} declarer(s), {len(read_sites)} read(s), {len(write_sites)} write(s))",
            f"  receivers: {recv_summary}",
            f"## Declaring Classes ({len(owners)}):",
            *(owners[:limit] or ["  (none)"]),
            f"## Readers ({len(read_sites)}):",
            *(read_sites[:limit] or ["  (none)"]),
            f"## Writers ({len(write_sites)}):",
            *(write_sites[:limit] or ["  (none)"]),
        ]
        return QueryResult(verb=self.verb_name, text="\n".join(lines), payload={})


class SharedMembersQueryVerb(QueryVerb):
    """Report TOSEM Paper 1 closed shared-capability bicliques, ``d_down``, and ``e_H``."""

    verb_name = "shared-members"
    summary = "Compute closed shared-member bicliques and exact single-inheritance gap d_down + e_H."

    def execute(
        self,
        graph: ProgramGraph,
        targets: Sequence[str] = (),
        *,
        limit: int = 40,
    ) -> QueryResult:
        del targets
        bundles = graph.compute_removable_class_ledger().biclique_bundles
        total_d_down = sum(b.d_down for b in bundles)
        total_excess = sum(b.e_excess for b in bundles)
        lines = [
            f"# Shared Capability Bicliques ({len(bundles)} bundle(s) | d_down={total_d_down} | e_H={total_excess})"
        ]
        for idx, b in enumerate(bundles[:limit], start=1):
            kind = (
                "CROSSING (d_down>0)" if b.is_crossing_product else "AVOIDABLE (e_H>0)"
            )
            caps = ", ".join(c.name for c in b.capabilities)
            cls_list = ", ".join(
                graph.declarations[q].simple_name for q in b.class_qualnames[:6]
            )
            lines.append(
                f"  {idx}. [{kind}] ~{b.removable_loc} LOC | {len(b.class_qualnames)} classes ({cls_list}) "
                f"share [{caps}]"
            )
        return QueryResult(
            verb=self.verb_name,
            text="\n".join(lines),
            payload={
                "bundle_count": len(bundles),
                "d_down": total_d_down,
                "e_excess": total_excess,
            },
        )


class BoundaryQueryVerb(QueryVerb):
    """Inspect stratum boundaries and cross-stratum import edges."""

    verb_name = "boundary"
    summary = "Show architectural strata module counts and cross-stratum import edges."

    def execute(
        self,
        graph: ProgramGraph,
        targets: Sequence[str] = (),
        *,
        limit: int = 40,
    ) -> QueryResult:
        del targets, limit
        by_stratum: dict[str, list[str]] = defaultdict(list)
        edges: set[tuple[str, str]] = set()
        for mod in graph.modules:
            if not mod.is_writable or mod.is_test:
                continue
            sp = graph.stratum_of(mod.module_name)
            s_name = sp.name if sp is not None else "(unassigned)"
            by_stratum[s_name].append(mod.module_name)
            for imp in mod.imported_modules:
                dsp = graph.stratum_of(imp)
                if dsp is not None and sp is not None and dsp.name != sp.name:
                    edges.add((sp.name, dsp.name))
        lines = ["# Architectural Strata Boundary Summary"]
        for s_name, mods in sorted(by_stratum.items()):
            lines.append(f"  - `{s_name}`: {len(mods)} module(s)")
        lines.append("## Cross-Stratum Import Edges:")
        for src_s, dst_s in sorted(edges):
            lines.append(f"  - `{src_s}` -> `{dst_s}`")
        return QueryResult(verb=self.verb_name, text="\n".join(lines), payload={})


class ExternalDepsQueryVerb(QueryVerb):
    """List external third-party / stdlib package imports across production modules."""

    verb_name = "external-deps"
    summary = (
        "Summarize external root packages imported by writable production modules."
    )

    def execute(
        self,
        graph: ProgramGraph,
        targets: Sequence[str] = (),
        *,
        limit: int = 40,
    ) -> QueryResult:
        del targets
        internal_roots = {m.module_name.split(".", 1)[0] for m in graph.modules}
        ext_counts: dict[str, int] = defaultdict(int)
        for mod in graph.modules:
            if not mod.is_writable or mod.is_test:
                continue
            for imp in mod.imported_modules:
                root_pkg = imp.split(".", 1)[0]
                if root_pkg and root_pkg not in internal_roots:
                    ext_counts[root_pkg] += 1
        ordered = sorted(ext_counts.items(), key=lambda kv: (-kv[1], kv[0]))
        lines = [
            f"# External Dependencies ({len(ordered)} package root(s))",
            *(
                f"  - `{pkg}`: imported in {cnt} module edge(s)"
                for pkg, cnt in ordered[:limit]
            ),
        ]
        return QueryResult(
            verb=self.verb_name, text="\n".join(lines), payload=dict(ordered)
        )


class ParallelPathsQueryVerb(QueryVerb):
    """List Figure 3 ``RoutedA`` outside-inheritance forwarding methods and callable slots."""

    verb_name = "parallel-paths"
    summary = "Identify Figure 3 RoutedA field-forwarding routes (dom phi) and callable-slot erasures."

    def execute(
        self,
        graph: ProgramGraph,
        targets: Sequence[str] = (),
        *,
        limit: int = 40,
    ) -> QueryResult:
        del targets
        lines = ["# Outside-Inheritance Forwarding Routes (dom phi) & Callable Slots"]
        count = 0
        for mod in graph.modules:
            if not mod.is_writable or mod.is_test:
                continue
            for site in mod.sites_of_kind("forwarding_method"):
                count += 1
                if count <= limit:
                    fwd = (
                        site.related_symbols[0]
                        if site.related_symbols
                        else site.primary_name
                    )
                    lines.append(
                        f"  - [RoutedA] `{site.owner_symbol}.{site.primary_name}` -> "
                        f"`self.{site.secondary_name}.{fwd}(...)` (`{mod.rel_path}:{site.lineno}`)"
                    )
            for csite in mod.sites_of_kind("callable_slot"):
                count += 1
                if count <= limit:
                    lines.append(
                        f"  - [{csite.secondary_name}] `{csite.owner_symbol}.{csite.primary_name}` (`{mod.rel_path}:{csite.lineno}`)"
                    )
        if count == 0:
            lines.append(
                "  Zero outside-inheritance forwarding routes or callable slots detected."
            )
        return QueryResult(
            verb=self.verb_name, text="\n".join(lines), payload={"count": count}
        )


class LeverageQueryVerb(QueryVerb):
    """Rank highest-leverage Rung-5 compression slices across classes and modules."""

    verb_name = "leverage"
    summary = (
        "Compute the disjoint 7-tier Rung-5 removable-class ledger (dead trees, Thm. 4.8 merges, "
        "single-consumer collapses, Cartesian products, Thm. 3.2 data leaves, Thm. 4.6 slice/wrappers, mirrors)."
    )

    def execute(
        self,
        graph: ProgramGraph,
        targets: Sequence[str] = (),
        *,
        limit: int = 40,
    ) -> QueryResult:
        del targets
        prod_mods = [m for m in graph.modules if m.is_writable and not m.is_test]
        total_loc = sum(m.line_count for m in prod_mods)
        prod_classes = [
            q for q in graph.declarations if graph.is_writable_prod_class(q)
        ]
        dyn_classes = [q for q in prod_classes if graph.declarations[q].form.is_dynamic]

        ledger = graph.compute_removable_class_ledger()
        dead = DeadNominalClassLaw().check(graph)
        single_hier = SingleConsumerHierarchyLaw().check(graph)
        merges = ledger.duplicate_clusters
        cartesian = ledger.cartesian_clusters
        data_families = ledger.data_leaf_clusters
        single_owners = ledger.single_owner_clusters
        mirrors = ledger.mirror_clusters
        bundles = ledger.biclique_bundles

        dead_cls_gain = len(ledger.dead_qualnames)
        dead_loc_gain = sum(f.removable_loc for f in dead)
        merge_cls_gain = len(ledger.duplicate_qualnames)
        merge_loc_gain = sum(g.removable_loc for g in merges)
        hier_cls_gain = len(ledger.single_consumer_qualnames)
        hier_loc_gain = sum(f.removable_loc for f in single_hier)
        cart_cls_gain = len(ledger.cartesian_qualnames)
        cart_loc_gain = sum(c.removable_loc for c in cartesian)
        leaf_cls_gain = len(ledger.data_leaf_qualnames)
        leaf_loc_gain = sum(fam.removable_loc for fam in data_families)
        slice_cls_gain = len(ledger.single_owner_qualnames)
        slice_loc_gain = sum(s.removable_loc for s in single_owners)
        mirror_cls_gain = len(ledger.mirror_removable_qualnames)
        mirror_loc_gain = sum(m.removable_loc for m in mirrors)
        bundle_loc_gain = sum(b.removable_loc for b in bundles)

        total_rem_cls = len(ledger.removable_qualnames)
        total_rem_loc = (
            dead_loc_gain
            + merge_loc_gain
            + hier_loc_gain
            + cart_loc_gain
            + leaf_loc_gain
            + slice_loc_gain
            + mirror_loc_gain
            + bundle_loc_gain
        )
        total_cls_cnt = len(prod_classes)
        pct_cls = (100.0 * total_rem_cls / total_cls_cnt) if total_cls_cnt else 0.0
        target_cls = total_cls_cnt - total_rem_cls

        lines = [
            (
                f"# Rung-5 Compression Leverage Summary ({len(prod_mods)} prod modules | "
                f"{total_loc:,} LOC | {total_cls_cnt:,} classes, {len(dyn_classes):,} dynamic)"
            ),
            (
                f"  - Total Certified Removable Classes (disjoint union): "
                f"{total_rem_cls:,} / {total_cls_cnt:,} ({pct_cls:.1f}% -> {target_cls:,} classes, ~{total_rem_loc:,} removable LOC)"
            ),
            f"  - 1. Certified Dead Classes & Unused Registries: {dead_cls_gain:,} class(es) (~{dead_loc_gain:,} LOC)",
            f"  - 2. Theorem 4.8 Quotient Merges (m_A = m_B): {merge_cls_gain:,} duplicate class(es) across {len(merges)} group(s) (~{merge_loc_gain:,} LOC)",
            f"  - 3. Single-Consumer Hierarchy Collapses (Thm. 4.7): {hier_cls_gain:,} class(es) (~{hier_loc_gain:,} LOC)",
            f"  - 4. Combinatoric Product & Wrapper Explosions (M x N -> M + N): {cart_cls_gain:,} class(es) across {len(cartesian)} cluster(s) (~{cart_loc_gain:,} LOC)",
            f"  - 5. Zero-Computation Data-Leaf Proliferation (Thm. 3.2 chi=1, i_L=i_P): {leaf_cls_gain:,} class(es) across {len(data_families)} family(ies) (~{leaf_loc_gain:,} LOC)",
            f"  - 6. Theorem 4.6 Single-Owner Slice / Stateless / Wrapper Classes: {slice_cls_gain:,} class(es) (~{slice_loc_gain:,} LOC)",
            f"  - 7. Parallel Schema / DTO Mirror Carriers (Prop. 3.3): {mirror_cls_gain:,} removable class(es) across {len(mirrors)} mirror(s) (~{mirror_loc_gain:,} LOC)",
            f"  - C3 Capability Bicliques (Prop. 4.2 / Thm. 4.5): {len(bundles)} bundle(s) (~{bundle_loc_gain:,} LOC)",
            "## Top Ranked Compression Slices:",
        ]
        ranked: list[tuple[int, str]] = []
        for fam in data_families:
            keys_s = (
                ", ".join(fam.auxiliary_names[:4]) if fam.auxiliary_names else "markers"
            )
            ranked.append(
                (
                    fam.removable_loc + 5 * len(fam.removable_qualnames),
                    f"[data-leaf-family] -{len(fam.removable_qualnames)} cls / -{fam.removable_loc} LOC under `{fam.anchor_qualname}` (keys: [{keys_s}])",
                )
            )
        for c in cartesian:
            axes_s = ", ".join(
                a.rsplit(".", 1)[-1]
                for a in c.auxiliary_names
                if not a.startswith("delta:")
            )[:60]
            ranked.append(
                (
                    c.removable_loc + 5 * len(c.removable_qualnames),
                    f"[cartesian-{c.subkind}] -{len(c.removable_qualnames)} cls / -{c.removable_loc} LOC across [{axes_s}]",
                )
            )
        for g in merges:
            ranked.append(
                (
                    g.removable_loc + 5 * len(g.removable_qualnames),
                    f"[quotient-merge] -{len(g.removable_qualnames)} cls / -{g.removable_loc} LOC -> `{g.anchor_qualname}`",
                )
            )
        for f in single_hier:
            ranked.append(
                (
                    f.removable_loc + 5,
                    f"[collapse-hierarchy] -1 cls / -{f.removable_loc} LOC `{f.symbol}`",
                )
            )
        for s in single_owners:
            ranked.append(
                (
                    s.removable_loc + 5 * len(s.removable_qualnames),
                    f"[thm4.6-{s.subkind}] -{len(s.removable_qualnames)} cls / -{s.removable_loc} LOC `{s.removable_qualnames[0]}` -> `{s.anchor_qualname}`",
                )
            )
        for m in mirrors:
            rem_cnt = len(m.removable_qualnames)
            if rem_cnt > 0:
                ranked.append(
                    (
                        m.removable_loc + 5 * rem_cnt,
                        f"[mirror-carrier] -{rem_cnt} cls / -{m.removable_loc} LOC `{m.member_qualnames[0]}` -> `{m.anchor_qualname}`",
                    )
                )
        for b in bundles:
            tag = "crossing-c3" if b.is_crossing_product else "shared-c3"
            caps = ", ".join(c.name for c in b.capabilities[:4])
            ranked.append(
                (
                    b.removable_loc,
                    f"[{tag}] -{b.removable_loc} LOC across {len(b.class_qualnames)} classes on [{caps}] (lead `{b.class_qualnames[0]}`)",
                )
            )
        ranked.sort(key=lambda item: -item[0])
        for _, desc in ranked[:limit]:
            lines.append(f"  - {desc}")
        if not ranked and not dead:
            lines.append(
                "  Repository is at Rung-5 zero-excess fixpoint (0 removable classes, 0 unfactored bicliques)."
            )
        return QueryResult(
            verb=self.verb_name,
            text="\n".join(lines),
            payload={
                "prod_modules": len(prod_mods),
                "prod_loc": total_loc,
                "prod_classes": total_cls_cnt,
                "dynamic_classes": len(dyn_classes),
                "total_removable_classes": total_rem_cls,
                "target_classes_after_compression": target_cls,
                "dead_classes": dead_cls_gain,
                "mergeable_duplicates": merge_cls_gain,
                "single_consumer_hierarchies": hier_cls_gain,
                "cartesian_product_classes": cart_cls_gain,
                "data_leaf_classitis": leaf_cls_gain,
                "single_owner_slice_classes": slice_cls_gain,
                "mirror_removable_classes": mirror_cls_gain,
                "c3_bundles": len(bundles),
                "chain": [
                    *(
                        {
                            "verb": "dissolve-data-leaves",
                            "targets": [fam.anchor_qualname],
                        }
                        for fam in data_families
                    ),
                    *(
                        {"verb": "quotient-merge", "targets": [dup_q]}
                        for g in merges
                        for dup_q in g.removable_qualnames
                    ),
                    *(
                        {"verb": "quotient-merge", "targets": [dead_q]}
                        for dead_q in ledger.dead_qualnames
                    ),
                    *(
                        {"verb": "collapse-hierarchy", "targets": [f.symbol]}
                        for f in single_hier
                    ),
                    *(
                        {
                            "verb": "dissolve-single-owner",
                            "targets": [s.removable_qualnames[0]],
                        }
                        for s in single_owners
                        if s.subkind
                        in ("stateless_namespace", "single_receiver_wrapper")
                    ),
                ],
            },
        )


class CallsQueryVerb(QueryVerb):
    """Inspect outgoing function and method call sites across modules (--in-loop)."""

    verb_name = "calls"
    summary = "List outgoing call sites matching target function/method name(s), optionally restricted to loops (--in-loop)."

    def execute(
        self,
        graph: ProgramGraph,
        targets: Sequence[str] = (),
        *,
        limit: int = 40,
    ) -> QueryResult:
        in_loop_only = "--in-loop" in targets
        raw_names = [
            part.strip()
            for tok in targets
            if not tok.startswith("--") and tok != "."
            for part in tok.split(",")
            if part.strip()
        ]
        wanted = frozenset(raw_names)
        hits: list[tuple[str, int, str, str, bool]] = []

        for mod in graph.modules:
            if not mod.is_writable:
                continue
            tree = _ast.parse(mod.source)
            mod_name = mod.module_name
            mod_rel = mod.rel_path

            def _walk(
                node: _ast.AST,
                enclosing: str,
                loop_depth: int,
                _mn: str = mod_name,
                _mr: str = mod_rel,
            ) -> None:
                next_enclosing = enclosing
                next_loop = loop_depth + (
                    1
                    if isinstance(
                        node,
                        (
                            _ast.For,
                            _ast.AsyncFor,
                            _ast.While,
                            _ast.ListComp,
                            _ast.SetComp,
                            _ast.DictComp,
                            _ast.GeneratorExp,
                        ),
                    )
                    else 0
                )
                if isinstance(
                    node, (_ast.ClassDef, _ast.FunctionDef, _ast.AsyncFunctionDef)
                ):
                    next_enclosing = (
                        f"{enclosing}.{node.name}"
                        if enclosing
                        else f"{_mn}.{node.name}"
                    )
                if isinstance(node, _ast.Call):
                    if isinstance(node.func, _ast.Name):
                        callee = node.func.id
                    elif isinstance(node.func, _ast.Attribute):
                        callee = node.func.attr
                    else:
                        callee = ""
                    full_callee = _ast.unparse(node.func)
                    if (
                        callee
                        and (
                            not wanted
                            or callee in wanted
                            or full_callee in wanted
                            or next_enclosing in wanted
                            or next_enclosing.rsplit(".", 1)[-1] in wanted
                            or _mr in wanted
                        )
                        and (not in_loop_only or next_loop > 0)
                    ):
                        hits.append(
                            (
                                _mr,
                                node.lineno,
                                next_enclosing or _mn,
                                _ast.unparse(node)[:120],
                                next_loop > 0,
                            )
                        )
                for child in _ast.iter_child_nodes(node):
                    _walk(child, next_enclosing, next_loop)

            _walk(tree, "", 0)

        lines = [
            (
                f"# Outgoing Calls ({len(hits)} site(s){', loop-only' if in_loop_only else ''}"
                f"{': ' + ', '.join(sorted(wanted)) if wanted else ''})"
            )
        ]
        for rel_p, lineno, owner, expr_s, is_loop in hits[: max(limit, 1)]:
            tag = " [in-loop]" if is_loop else ""
            lines.append(f"  - `{rel_p}:{lineno}` in `{owner}`{tag}: `{expr_s}`")
        if not hits:
            lines.append("  (no matching call sites)")
        return QueryResult(
            verb=self.verb_name,
            text="\n".join(lines),
            payload={"match_count": len(hits), "in_loop_only": in_loop_only},
        )


class DepsQueryVerb(QueryVerb):
    """Inspect internal first-party module dependencies and inbound importers (--transitive, --include-local)."""

    verb_name = "deps"
    summary = "Show internal module imports and inbound importers (--transitive, --include-local)."

    def execute(
        self,
        graph: ProgramGraph,
        targets: Sequence[str] = (),
        *,
        limit: int = 40,
    ) -> QueryResult:
        transitive = "--transitive" in targets
        include_local = "--include-local" in targets
        pos = [t for t in targets if not t.startswith("--")]
        if not pos:
            return QueryResult(
                verb=self.verb_name,
                text="Usage: nra query deps <module_or_file> [--transitive] [--include-local]",
                payload={},
            )

        lines: list[str] = []
        payload_mods: dict[str, object] = {}
        for raw in pos:
            mod = _resolve_module_query(graph, raw)
            if mod is None:
                lines.append(f"## `{raw}`: module not found in graph")
                continue
            direct_top = sorted(
                m
                for m in mod.top_level_imported_modules
                if m in graph.modules_by_name and m != mod.module_name
            )
            direct_local = sorted(
                m
                for m in (mod.imported_modules - mod.top_level_imported_modules)
                if m in graph.modules_by_name and m != mod.module_name
            )
            inbound = sorted(
                other.module_name
                for other in graph.modules
                if other.module_name != mod.module_name
                and (
                    mod.module_name in other.top_level_imported_modules
                    or (include_local and mod.module_name in other.imported_modules)
                )
            )
            lines.append(f"## `{mod.module_name}` (`{mod.rel_path}`)")
            lines.append(
                f"  top-level internal imports ({len(direct_top)}): {', '.join(direct_top[:limit]) or '(none)'}"
            )
            if include_local or direct_local:
                lines.append(
                    f"  function-local imports ({len(direct_local)}): {', '.join(direct_local[:limit]) or '(none)'}"
                )
            lines.append(
                f"  inbound importers ({len(inbound)}): {', '.join(inbound[:limit]) or '(none)'}"
            )

            trans_closure: list[str] = []
            if transitive:
                visited: set[str] = {mod.module_name}
                q: deque[tuple[str, tuple[str, ...]]] = deque(
                    [(mod.module_name, (mod.module_name,))]
                )
                chains: list[str] = []
                while q:
                    cur, path_seq = q.popleft()
                    cur_m = graph.modules_by_name.get(cur)
                    if cur_m is None:
                        continue
                    edges = (
                        cur_m.imported_modules
                        if include_local
                        else cur_m.top_level_imported_modules
                    )
                    for nxt in sorted(edges):
                        if nxt in graph.modules_by_name and nxt not in visited:
                            visited.add(nxt)
                            nxt_path = (*path_seq, nxt)
                            trans_closure.append(nxt)
                            chains.append(" -> ".join(nxt_path))
                            q.append((nxt, nxt_path))
                lines.append(f"  transitive upstream closure ({len(trans_closure)}):")
                for ch in chains[:limit]:
                    lines.append(f"    - {ch}")
            payload_mods[mod.module_name] = {
                "top_level_imports": direct_top,
                "local_imports": direct_local,
                "inbound_importers": inbound,
                "transitive_upstream": trans_closure,
            }
        return QueryResult(
            verb=self.verb_name, text="\n".join(lines), payload=payload_mods
        )


class ProducersQueryVerb(QueryVerb):
    """Find constructor call sites, @classmethod factories, and typed return producers of a nominal class family."""

    verb_name = "producers"
    summary = "Locate constructor calls, @classmethod factories, and functions returning <ClassName> or its subtypes."

    def execute(
        self,
        graph: ProgramGraph,
        targets: Sequence[str] = (),
        *,
        limit: int = 40,
    ) -> QueryResult:
        pos = [t for t in targets if not t.startswith("--") and t != "."]
        if not pos:
            return QueryResult(
                verb=self.verb_name,
                text="Usage: nra query producers <ClassName>",
                payload={},
            )

        matched_roots: list[str] = []
        for raw in pos:
            matched_roots.extend(graph.find_classes_matching(raw))
        if not matched_roots:
            return QueryResult(
                verb=self.verb_name,
                text=f"No nominal class matched {pos!r}.",
                payload={},
            )

        family_quals: set[str] = set()
        for rq in matched_roots:
            family_quals.add(rq)
            family_quals.update(graph.subclasses_of.get(rq, ()))
        family_shorts = {
            graph.declarations[fq].simple_name
            for fq in family_quals
            if fq in graph.declarations
        }

        ctor_sites: list[str] = []
        return_producers: list[str] = []
        for mod in graph.modules:
            for fn in mod.functions:
                ret = fn.return_annotation
                if ret:
                    ret_tokens = set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", ret))
                    if ret_tokens & family_shorts or (
                        fn.enclosing_class in family_quals and "Self" in ret_tokens
                    ):
                        return_producers.append(
                            f"`{mod.rel_path}:{fn.lineno}` `{fn.qualname}` -> `{ret}`"
                        )
            if not any(s in mod.name_uses for s in family_shorts):
                continue
            tree = _ast.parse(mod.source)
            for node in _ast.walk(tree):
                if not isinstance(node, _ast.Call):
                    continue
                callee_txt = _ast.unparse(node.func)
                short_c = callee_txt.rsplit(".", 1)[-1]
                if short_c in family_shorts:
                    resolved = graph.resolve_symbol(mod.module_name, callee_txt)
                    if resolved in family_quals:
                        ctor_sites.append(
                            f"`{mod.rel_path}:{node.lineno}` `{_ast.unparse(node)[:100]}`"
                        )

        lines = [
            f"# Producers for {', '.join(matched_roots)} ({len(family_quals)} family class(es))",
            f"## Constructor / Direct Instantiation Sites ({len(ctor_sites)})",
        ]
        for s in ctor_sites[:limit]:
            lines.append(f"  - {s}")
        if not ctor_sites:
            lines.append("  (none)")
        lines.append(
            f"## Return-Typed Factory Functions & Methods ({len(return_producers)})"
        )
        for rp in return_producers[:limit]:
            lines.append(f"  - {rp}")
        if not return_producers:
            lines.append("  (none)")
        return QueryResult(
            verb=self.verb_name,
            text="\n".join(lines),
            payload={
                "constructors": len(ctor_sites),
                "return_producers": len(return_producers),
            },
        )


class FamilyKeysQueryVerb(QueryVerb):
    """Inspect DeclaredFamily and AutoRegisterMeta hierarchies and their registered key-to-member matrices."""

    verb_name = "family-keys"
    summary = "Display DeclaredFamily / AutoRegisterMeta hierarchies, registration hooks, and registered member keys."

    def execute(
        self,
        graph: ProgramGraph,
        targets: Sequence[str] = (),
        *,
        limit: int = 40,
    ) -> QueryResult:
        pos = [t for t in targets if not t.startswith("--") and t != "."]
        filter_quals: set[str] = set()
        for raw in pos:
            for q in graph.find_classes_matching(raw):
                filter_quals.add(q)
                filter_quals.update(graph.subclasses_of.get(q, ()))

        roots: list[str] = []
        for qual, rcls in sorted(graph.resolved_classes.items()):
            if not graph.is_writable_prod_class(qual):
                continue
            if filter_quals and qual not in filter_quals:
                continue
            if not graph.has_genuine_registration_contract(qual):
                continue
            parent_reg = [
                anc
                for anc in rcls.mro[1:]
                if anc in graph.declarations
                and graph.has_genuine_registration_contract(anc)
            ]
            if not parent_reg or (filter_quals and qual in pos):
                roots.append(qual)

        lines = [f"# Registered Nominal Families ({len(roots)} root(s))"]
        families_payload: dict[str, list[tuple[str, str]]] = {}
        for root_q in roots[:limit]:
            root_decl = graph.declarations[root_q]
            root_mod = graph.class_module[root_q]
            kw_map = dict(root_decl.class_keywords)
            affix = kw_map.get("affix", "").strip("'\"")
            reg_key_attr = ""
            for m in root_decl.members:
                if m.name == "__registry_key__" and hasattr(m, "value_expr"):
                    reg_key_attr = str(getattr(m, "value_expr", "")).strip("'\"")
            members = [
                sub_q
                for sub_q in sorted(graph.subclasses_of.get(root_q, ()))
                if not (
                    graph.resolved_classes[sub_q].uses_abc_meta
                    and graph.resolved_classes[sub_q].effective_abstract_methods
                )
            ]
            rows: list[tuple[str, str]] = []
            for sub_q in members:
                s_decl = graph.declarations[sub_q]
                s_kw = dict(s_decl.class_keywords)
                if (
                    s_kw.get("register") == "False"
                    or s_kw.get("declared_name") == "None"
                ):
                    continue
                key_val = ""
                if "declared_name" in s_kw:
                    key_val = s_kw["declared_name"].strip("'\"")
                elif reg_key_attr and reg_key_attr in s_decl.member_map():
                    mem = s_decl.member_map()[reg_key_attr]
                    key_val = str(getattr(mem, "value_expr", s_decl.simple_name)).strip(
                        "'\""
                    )
                elif (
                    affix
                    and s_decl.simple_name.endswith(affix)
                    and len(s_decl.simple_name) > len(affix)
                ):
                    stem = s_decl.simple_name[: -len(affix)]
                    key_val = re.sub(r"(?<!^)(?=[A-Z])", "_", stem).lower()
                else:
                    key_val = re.sub(
                        r"(?<!^)(?=[A-Z])", "_", s_decl.simple_name
                    ).lower()
                rows.append((key_val, sub_q))

            hook_desc = (
                f"affix={affix!r}"
                if affix
                else (f"key_attr={reg_key_attr!r}" if reg_key_attr else "subclass-hook")
            )
            lines.append(
                f"## `{root_q}` (`{root_mod.rel_path}:{root_decl.lineno}`, {hook_desc}, {len(rows)} member(s))"
            )
            for k_val, sub_q in rows[: max(limit, 10)]:
                lines.append(f"  - `{k_val}` -> `{sub_q}`")
            families_payload[root_q] = rows
        if not roots:
            lines.append("  (no matching registered families)")
        return QueryResult(
            verb=self.verb_name, text="\n".join(lines), payload={"families": len(roots)}
        )


class AffectedQueryVerb(QueryVerb):
    """Compute reverse-dependency blast radius (impacted prod & test modules) from --diff-base or target symbols."""

    verb_name = "affected"
    aliases = ("impact",)
    summary = "List production and test modules transitively impacted by --diff-base REF or target modules/symbols."

    def execute(
        self,
        graph: ProgramGraph,
        targets: Sequence[str] = (),
        *,
        limit: int = 40,
    ) -> QueryResult:
        diff_base = ""
        pos: list[str] = []
        t_list = list(targets)
        idx = 0
        while idx < len(t_list):
            tok = t_list[idx]
            if tok == "--diff-base" and idx + 1 < len(t_list):
                diff_base = t_list[idx + 1]
                idx += 2
            elif tok.startswith("--diff-base="):
                diff_base = tok.split("=", 1)[1]
                idx += 1
            elif tok.startswith("--"):
                idx += 1
            elif tok != ".":
                pos.append(tok)
                idx += 1
            else:
                idx += 1

        seed_modules: set[str] = set()
        if diff_base:
            proc = _sp.run(
                [
                    "git",
                    "-C",
                    str(graph.primary_root),
                    "diff",
                    "--name-only",
                    diff_base,
                    "--",
                    "*.py",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            for rel_ln in proc.stdout.splitlines():
                rel_s = rel_ln.strip()
                if not rel_s:
                    continue
                cand_p = (graph.primary_root / rel_s).resolve()
                m = graph.modules_by_path.get(cand_p)
                if m is not None:
                    seed_modules.add(m.module_name)

        for raw in pos:
            m = _resolve_module_query(graph, raw)
            if m is not None:
                seed_modules.add(m.module_name)
                continue
            for cq in graph.find_classes_matching(raw):
                seed_modules.add(graph.class_module[cq].module_name)
            for f_mod, _ in graph.find_functions_matching(raw):
                seed_modules.add(f_mod.module_name)

        rev_imports: dict[str, set[str]] = defaultdict(set)
        for mod in graph.modules:
            for imp in mod.imported_modules:
                if imp in graph.modules_by_name:
                    rev_imports[imp].add(mod.module_name)
        for qual in graph.declarations:
            c_mod = graph.class_module[qual].module_name
            for sub_q in graph.subclasses_of.get(qual, ()):
                rev_imports[c_mod].add(graph.class_module[sub_q].module_name)

        visited = set(seed_modules)
        queue: deque[str] = deque(sorted(seed_modules))
        while queue:
            cur = queue.popleft()
            for nxt in sorted(rev_imports.get(cur, ())):
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append(nxt)

        affected_prod = sorted(
            graph.modules_by_name[m_name].rel_path
            for m_name in visited
            if m_name in graph.modules_by_name
            and not graph.modules_by_name[m_name].is_test
        )
        affected_tests = sorted(
            graph.modules_by_name[m_name].rel_path
            for m_name in visited
            if m_name in graph.modules_by_name and graph.modules_by_name[m_name].is_test
        )

        lines = [
            (
                f"# Affected Blast Radius ({len(seed_modules)} seed module(s)"
                f"{f' vs `{diff_base}`' if diff_base else ''} -> "
                f"{len(affected_prod)} prod, {len(affected_tests)} test)"
            )
        ]
        lines.append(f"## Affected Production Modules ({len(affected_prod)})")
        for p in affected_prod[:limit]:
            lines.append(f"  - `{p}`")
        if not affected_prod:
            lines.append("  (none)")
        lines.append(f"## Affected Test Modules ({len(affected_tests)})")
        for p in affected_tests[:limit]:
            lines.append(f"  - `{p}`")
        if not affected_tests:
            lines.append("  (none)")
        return QueryResult(
            verb=self.verb_name,
            text="\n".join(lines),
            payload={
                "seed_modules": sorted(seed_modules),
                "affected_prod": affected_prod,
                "affected_tests": affected_tests,
            },
        )
