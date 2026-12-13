from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

from nominal_refactor_advisor.query_index import QueryResult, RepositoryQueryIndex
from nominal_refactor_advisor.query_limit import ResultLimit
from nominal_refactor_advisor.query_records import (
    QueryModuleRecord,
    matches_subtrees,
    normalize_subtree_prefixes,
)
from nominal_refactor_advisor.query_report_rows import QueryPayload
from nominal_refactor_advisor.query_verbs.analysis import (
    ParallelPathsQueryVerb,
    _AnyModuleEdgeScope,
    _find_parallel_method_contracts,
    _find_parallel_motif_clusters,
)
from nominal_refactor_advisor.query_verbs.audit import AdoptionMatrixQueryVerb
from nominal_refactor_advisor.query_verbs.base import SubtreeScoped, _RootOnlyQueryVerb
from nominal_refactor_advisor.query_verbs.mro import MroQueryVerb
from nominal_refactor_advisor.query_verbs.slice import (
    ModuleDeclarationGraph,
    SliceQueryVerb,
)


@dataclass(frozen=True)
class BypassLeaf(QueryPayload):
    leaf: str
    location: str
    bypasses: tuple[str, ...]


@dataclass(frozen=True)
class BypassRoot(QueryPayload):
    base: str
    leaves: tuple[BypassLeaf, ...]

    def to_payload(self) -> dict[str, object]:
        return super().to_payload() | {"leaf_pairs": len(self.leaves)}


def _find_impl13_mro_bypasses(
    index: RepositoryQueryIndex,
    subtrees: Sequence[str],
) -> list[BypassRoot]:
    """Rank distinct roots while retaining every measured root/leaf bypass pair."""
    roots: list[BypassRoot] = []
    for cls_rec in index.classes_by_fqn.values():
        subclasses = index.all_subclasses(cls_rec.fqn)
        if len(subclasses) < 3:
            continue
        rows = MroQueryVerb._build_subclass_tree_rows(index, cls_rec.fqn, subclasses)
        leaves = []
        for sub, _depth, _parent, _desc, bypasses in rows:
            if not bypasses:
                continue
            rel = index.relpath(index.module_source_path(sub.owner_module))
            if subtrees and not matches_subtrees(rel, subtrees):
                continue
            leaves.append(BypassLeaf(sub.fqn, f"{rel}:{sub.start_line}", bypasses))
        if leaves:
            roots.append(BypassRoot(cls_rec.fqn, tuple(leaves)))
    roots.sort(key=lambda root: (-len(root.leaves), root.base))
    return roots


@dataclass(frozen=True)
class LargeModuleRow(QueryPayload):
    """One measured large module; its subtype owns the useful next action."""

    lines: int
    declarations: int
    module: str
    file: str
    scc_count: int
    class_names: tuple[str, ...]
    heading: ClassVar[str]

    def next_command(self, root: Path) -> str:
        return SliceQueryVerb.example_command(targets=(self.module,), root_override=str(root), min_lines=40)

    def to_payload(self) -> dict[str, object]:
        return super().to_payload() | {
            "class_count": len(self.class_names), "shape": type(self).__name__,
        }

    @staticmethod
    def measured(mod: QueryModuleRecord, rel_file: str, lines: int) -> LargeModuleRow:
        graph = ModuleDeclarationGraph.of(mod)
        values = (lines, sum(1 for sym in mod.symbols if "." not in sym.local_qualname),
                  mod.import_name, rel_file, len(graph.sccs), graph.class_names)
        if len(graph.sccs) > 1:
            return MultiSccModule(*values)
        if not graph.sccs:
            return NoSliceRootsModule(*values)
        if graph.class_names:
            return SingleSccClassModule(*values)
        return SingleSccModule(*values)


class MultiSccModule(LargeModuleRow):
    heading = "MULTI-SCC MODULES: slice candidates"


class SingleSccClassModule(LargeModuleRow):
    heading = "SINGLE-SCC CLASS MODULES: inspect the class family"

    def next_command(self, root: Path) -> str:
        return MroQueryVerb.example_command(targets=(self.class_names[0],), root_override=str(root))


class SingleSccModule(LargeModuleRow):
    heading = "SINGLE-SCC MODULES: no separate local declaration component"


class NoSliceRootsModule(LargeModuleRow):
    heading = "MODULES WITHOUT LOCAL SLICE ROOTS"


def _find_top_monoliths(
    index: RepositoryQueryIndex,
    subtrees: Sequence[str],
    *,
    min_lines: int,
) -> list[LargeModuleRow]:
    """Rank large modules and reuse slice's local graph to classify the next action."""
    ranked = []
    for mod in index.modules:
        rel_file = index.relpath(mod.source_path)
        if subtrees and not matches_subtrees(rel_file, subtrees):
            continue
        max_line = max((sym.stop_line for sym in mod.symbols), default=0)
        if max_line >= min_lines:
            ranked.append(LargeModuleRow.measured(mod, rel_file, max_line))
    ranked.sort(key=lambda row: (-row.lines, -row.declarations, row.file))
    return ranked


class LeverageQueryVerb(SubtreeScoped, _RootOnlyQueryVerb):
    verb_name = "leverage"
    help_text = (
        "First-contact sub-second meta-query ranking highest blast-radius levers: "
        "adoption-matrix suitcases/by-hand wiring, parallel-paths, IMPL-13 bypasses, and monoliths"
    )

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        cls.add_root_argument(parser)
        cls.add_scope_argument(parser, "Restrict leverage report to relative subtree prefix (repeatable)")
        parser.add_argument(
            "--min-lines",
            type=int,
            default=400,
            help="Minimum line count for monolith candidates (default: 400)",
        )
        ResultLimit.add_argument(parser, default=8, what="Max items per lever section")

    @classmethod
    def execute_for_siblings(
        cls,
        index: RepositoryQueryIndex,
        args: argparse.Namespace,
        siblings: Sequence[RepositoryQueryIndex],
    ) -> QueryResult:
        return cls._execute(index, args, siblings=siblings)

    @classmethod
    def execute(
        cls,
        index: RepositoryQueryIndex,
        args: argparse.Namespace,
    ) -> QueryResult:
        return cls._execute(index, args)

    @classmethod
    def _execute(
        cls,
        index: RepositoryQueryIndex,
        args: argparse.Namespace,
        siblings: Sequence[RepositoryQueryIndex] = (),
    ) -> QueryResult:
        subtrees = normalize_subtree_prefixes(args.in_subtrees)
        min_lines = max(int(args.min_lines), 100)
        limit = args.limit

        adopt_ns = argparse.Namespace(
            root=str(index.root),
            consumer_subtrees=list(subtrees),
            capabilities="*Capability,*Policy,*Mixin,*Controller",
            consumer_bases=[],
            consumer_entries=[],
            hops=2,
            html_path="",
            limit=limit.or_first(40),
        )
        adopt_snap = AdoptionMatrixQueryVerb.analyze(index, adopt_ns, siblings=siblings)
        zero_caller_list = (
            tuple(
                row
                for row in adopt_snap.zero_caller_rows
                if matches_subtrees(row.location.rsplit(":", 1)[0], subtrees)
            )
            if subtrees
            else adopt_snap.zero_caller_rows
        )
        hand_wired_list = adopt_snap.hand_wired_rows

        method_clusters = _find_parallel_method_contracts(
            index,
            subtrees,
            target_filter="",
            min_cluster=3,
            siblings=siblings,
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
        siblings_note = f" | with_siblings={len(siblings)}" if siblings else ""
        ext_abc_note = (
            f" | external_abc_overrides_excluded={adopt_snap.external_abc_excluded_count}"
            if adopt_snap.external_abc_excluded_count
            else ""
        )
        lines = [
            f"LEVERAGE REPORT root={index.root}{scope_note} ({len(index.modules)} modules){siblings_note}",
            (
                f"  summary: by_hand_capabilities={len(hand_wired_list)} | "
                f"zero_caller_suitcases={len(zero_caller_list)} | "
                f"unrooted_contracts={len(method_clusters)} | "
                f"convergent_motifs={len(motif_clusters)} | "
                f"impl13_roots={len(bypasses)} | impl13_leaf_pairs={sum(len(root.leaves) for root in bypasses)} | "
                f"monoliths(>={min_lines}L)={len(monoliths)}{ext_abc_note}"
            ),
        ]

        shown = limit.or_first(1000)
        lines.append("")
        lines.append(
            f"1. CAPABILITY BY-HAND WIRING & SUITCASES "
            f"(by_hand={len(hand_wired_list)}, zero_callers={len(zero_caller_list)}):"
        )
        for cell_row in shown.take(hand_wired_list):
            lines.append(
                f"  [by-hand] {cell_row.capability} ({cell_row.location})  "
                f"inherits=[{', '.join(cell_row.inheriting_units)}]  "
                f"by_hand=[{', '.join(cell_row.hand_wired_units)}]"
            )
            lines.extend(f"      {site.text}" for site in cell_row.hand_sites)
        for zero_row in shown.take(zero_caller_list):
            ext_note = (
                f"  [unresolved external base: {', '.join(zero_row.unresolved_external_bases)} — pass --with to check ABC contract]"
                if zero_row.unresolved_external_bases
                else ""
            )
            lines.append(
                f"  [suitcase] {zero_row.capability}.{zero_row.method} "
                f"({zero_row.location}, subclasses={zero_row.subclass_count}){ext_note}"
            )
        lines.append("  Next: " + AdoptionMatrixQueryVerb.example_command(
            root_override=str(index.root), consumer_subtrees=','.join(subtrees) if subtrees else (),
        ))

        lines.append("")
        lines.append(
            f"2. PARALLEL UNROOTED CONTRACTS & CONVERGENT MOTIFS "
            f"(contracts={len(method_clusters)}, motifs={len(motif_clusters)}):"
        )
        for row in shown.take(method_clusters):
            sig = f"{row.method}({', '.join(row.params)})"
            lines.append(
                f"  [contract] {sig}  ({row.member_count} disjoint classes, {row.module_count} modules) "
                f"-> {row.codemod_hint}"
            )
        for mrow in shown.take(motif_clusters):
            members_preview = ", ".join(m[0].rsplit(".", 1)[-1] for m in mrow.members[:4])
            lines.append(
                f"  [motif {mrow.score:.2f} {mrow.relation}] {members_preview}  "
                f"ops=[{', '.join(mrow.shared_ops[:6])}]"
            )
        lines.append("  Next: " + ParallelPathsQueryVerb.example_command(
            root_override=str(index.root), in_subtrees=tuple(args.in_subtrees),
        ))

        lines.append("")
        leaf_pairs = sum(len(root.leaves) for root in bypasses)
        lines.append(f"3. IMPL-13 MRO SPECIALIZATION BYPASSES ({len(bypasses)} roots, {leaf_pairs} leaf pairs):")
        for root in shown.take(bypasses):
            examples = ", ".join(leaf.leaf for leaf in root.leaves[:3])
            lines.append(f"  {root.base}: {len(root.leaves)} leaf pairs; examples=[{examples}]")
        if bypasses:
            lines.append("  Next: " + MroQueryVerb.example_command(
                targets=(bypasses[0].base,), root_override=str(index.root),
            ))

        module_groups: dict[type[LargeModuleRow], list[LargeModuleRow]] = {}
        for monolith in monoliths:
            module_groups.setdefault(type(monolith), []).append(monolith)
        lines.append("")
        lines.append(f"4. LARGE MODULES >= {min_lines}L ({len(monoliths)}):")
        for shape, members in module_groups.items():
            lines.append(f"  {shape.heading} ({len(members)}):")
            for monolith in shown.take(members):
                lines.append(f"    {monolith.lines:5d}L ({monolith.declarations:3d} decls, {monolith.scc_count} SCCs, {len(monolith.class_names)} classes) {monolith.file}")
            lines.append(f"    Next: {members[0].next_command(index.root)}")
        lines.append("")
        lines.append(
            "5. FULL AUTOMATED ACTION FRONTIER: use the synthesis-plan mode in the main CLI help."
        )

        return QueryResult.from_lines(
            lines,
            {
                "root": str(index.root),
                "in_subtrees": list(subtrees),
                "with_siblings": [str(sibling.root) for sibling in siblings],
                "external_abc_overrides_excluded": adopt_snap.external_abc_excluded_count,
                "min_lines": min_lines,
                "hand_wired_capabilities": [r.to_payload() for r in shown.take(hand_wired_list)],
                "zero_caller_suitcases": [r.to_payload() for r in shown.take(zero_caller_list)],
                "unrooted_contracts": [r.to_payload() for r in shown.take(method_clusters)],
                "convergent_motifs": [r.to_payload() for r in shown.take(motif_clusters)],
                "impl13_bypasses": {
                    "root_count": len(bypasses),
                    "leaf_pairs": leaf_pairs,
                    "roots": [root.to_payload() for root in shown.take(bypasses)],
                },
                "monoliths": [row.to_payload() for row in shown.take(monoliths)],
                "monolith_shapes": {shape.__name__: len(members) for shape, members in module_groups.items()},
            },
        )
