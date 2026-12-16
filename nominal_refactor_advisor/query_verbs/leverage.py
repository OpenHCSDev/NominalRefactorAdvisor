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
    _CrossModuleEdgeScope,
    _find_parallel_method_contracts,
    _find_parallel_motif_clusters,
)
from nominal_refactor_advisor.query_verbs.audit import AdoptionMatrixQueryVerb
from nominal_refactor_advisor.query_verbs.base import SubtreeScoped, _RootOnlyQueryVerb
from nominal_refactor_advisor.query_verbs.mro import MroQueryVerb
from nominal_refactor_advisor.query_verbs.shared_members import MemberKind, SharedDeclarations
from nominal_refactor_advisor.query_verbs.slice import (
    ModuleDeclarationGraph,
    SliceQueryVerb,
)
from nominal_refactor_advisor.query_verbs.state_shapes import (
    find_converter_chains,
    find_dto_overlap_clusters,
)


_OPEN_COLLAPSE_EXCLUSION_MARKERS: tuple[str, ...] = (
    "Protocol",
    "Interface",
    "Plugin",
    "Hook",
    "Extension",
    "Contract",
    "API",
)
_WRAPPER_COLLAPSE_MARKERS: tuple[str, ...] = (
    "Mixin",
    "Wrapper",
    "Helper",
    "Bridge",
    "Adapter",
    "Shim",
    "Facade",
)
_NON_COLLAPSIBLE_BASE_NAMES: frozenset[str] = frozenset(
    {"Protocol", "Enum", "IntEnum", "StrEnum", "Flag", "IntFlag", "ReprEnum", "TypedDict", "NamedTuple"}
)


@dataclass(frozen=True)
class CollapseImpactRow(QueryPayload):
    """Shared location and net LOC / class-count delta for net-negative collapse candidates."""

    location: str
    estimated_net_loc: int
    net_classes: int


@dataclass(frozen=True)
class SingleConsumerCollapseRow(CollapseImpactRow):
    """Uninstantiated base/mixin/wrapper with one concrete owner (`-1` class when collapsed)."""

    cls_fqn: str
    sole_child_fqn: str
    class_loc: int
    command: str


@dataclass(frozen=True)
class NetNegativeCollapseItem(CollapseImpactRow):
    """One ranked net-negative collapse target (`classes < 0` or `LOC << 0`)."""

    kind: str
    title: str
    detail: str
    next_command: str

    def rank_key(self) -> tuple[int, int, int, str]:
        impact = max(-self.estimated_net_loc, 0) + 25 * max(-self.net_classes, 0)
        return (-impact, self.estimated_net_loc, self.net_classes, self.title)


def _find_single_consumer_collapses(
    index: RepositoryQueryIndex,
    subtrees: Sequence[str],
    siblings: Sequence[RepositoryQueryIndex],
) -> list[SingleConsumerCollapseRow]:
    """Find single-consumer mixin/wrapper bases whose collapse deletes a class (`-1` class)."""
    all_indexes = (index, *siblings)
    constructed_fqns: set[str] = set()
    sibling_subclasses: dict[str, int] = {}
    external_ref_scopes: dict[str, set[str]] = {}
    for idx in all_indexes:
        for mod in idx.modules:
            for constructed_fqn, *_rest in mod.constructions:
                constructed_fqns.add(constructed_fqn)
            for _scope, _line, enclosing_fqn in mod.receiver_constructions:
                constructed_fqns.add(enclosing_fqn)
            constructed_fqns.update(mod.runtime_class_bases)
        for _path, refs in idx.references_by_path.items():
            for sym_name, _line, scope, _kind, _ctx in refs:
                external_ref_scopes.setdefault(sym_name, set()).add(scope)
        if idx is not index:
            for sib_cls in idx.classes_by_fqn.values():
                for base in sib_cls.resolved_bases:
                    sibling_subclasses[base] = sibling_subclasses.get(base, 0) + 1

    rows: list[SingleConsumerCollapseRow] = []
    for cls_rec in index.classes_by_fqn.values():
        if cls_rec.is_nominal_family or cls_rec.fqn in constructed_fqns:
            continue
        if any(marker in cls_rec.short_name for marker in _OPEN_COLLAPSE_EXCLUSION_MARKERS):
            continue
        if any(
            base.rsplit(".", 1)[-1] in _NON_COLLAPSIBLE_BASE_NAMES
            for base in (*cls_rec.resolved_bases, *cls_rec.raw_bases)
        ):
            continue
        if sibling_subclasses.get(cls_rec.fqn, 0) > 0:
            continue
        rel = index.relpath(index.module_source_path(cls_rec.owner_module))
        if subtrees and not matches_subtrees(rel, subtrees):
            continue
        concrete_descendants = [
            sub
            for sub in index.all_subclasses(cls_rec.fqn)
            if not sub.is_abstract
        ]
        if len(concrete_descendants) != 1:
            continue
        sole_child = concrete_descendants[0]
        if cls_rec.is_abstract and cls_rec.fqn not in sole_child.resolved_bases:
            continue
        own_prefixes = (cls_rec.fqn, sole_child.fqn, cls_rec.owner_module)
        external_refs = sum(
            1
            for scope in external_ref_scopes.get(cls_rec.short_name, ())
            if not any(scope == prefix or scope.startswith(f"{prefix}.") for prefix in own_prefixes)
        )
        if external_refs >= 3:
            continue
        is_collapsible_shape = (
            len(sole_child.raw_bases) >= 2
            or any(base in index.classes_by_fqn for base in cls_rec.resolved_bases)
            or any(marker in cls_rec.short_name for marker in _WRAPPER_COLLAPSE_MARKERS)
        )
        if not is_collapsible_shape:
            continue
        class_loc = max(cls_rec.stop_line - cls_rec.start_line + 1, 1)
        est_deleted_loc = min(class_loc, max(4, class_loc // 5))
        rows.append(
            SingleConsumerCollapseRow(
                location=f"{rel}:{cls_rec.start_line}",
                estimated_net_loc=-est_deleted_loc,
                net_classes=-1,
                cls_fqn=cls_rec.fqn,
                sole_child_fqn=sole_child.fqn,
                class_loc=class_loc,
                command=f"nra codemod collapse-mixin --root {index.root} {rel} {cls_rec.short_name}",
            )
        )
    rows.sort(key=lambda row: (row.estimated_net_loc, -row.class_loc, row.cls_fqn))
    return rows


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


def _suggest_zoom_out_root(root: Path, subtrees: Sequence[str]) -> Path | None:
    """When scoped to a subpackage or `--in` subtree, return the enclosing source root to zoom out to."""
    resolved = root.resolve()
    if subtrees:
        return resolved
    # Walk up while the parent still looks like a Python source tree inside the same repository.
    candidate: Path | None = None
    cur = resolved
    for _ in range(4):
        parent = cur.parent
        if parent == cur:
            break
        has_repo_marker = (parent / ".git").exists() or (parent / "pyproject.toml").exists()
        is_src_dir = parent.name == "src"
        is_pkg_dir = (parent / "__init__.py").is_file()
        if is_pkg_dir or is_src_dir:
            candidate = parent
        if has_repo_marker:
            src_dir = parent / "src"
            if candidate is None and src_dir.is_dir():
                if src_dir != resolved:
                    candidate = src_dir
            break
        if not (is_pkg_dir or is_src_dir):
            break
        cur = parent
    return candidate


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
        "First-contact sub-second meta-query ranking net-negative code/class deletion levers "
        "first (single-consumer collapses, duplicated bodies, shared members, DTO/converter "
        "collapses, suitcases) and separating pure file-carves (~0 net LOC)"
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
        parser.add_argument(
            "--min-motif-loc",
            type=int,
            default=30,
            help="Minimum estimated removable prod LOC for cross-module motif clusters (default: 30)",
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
        min_motif_loc = max(int(args.min_motif_loc), 0)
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
        all_motif_clusters = _find_parallel_motif_clusters(
            index,
            subtrees,
            target_filter="",
            min_ops=4,
            min_similarity=0.40,
            min_cluster=2,
            convergent_only=True,
            edge_scope=_CrossModuleEdgeScope,
        )
        motif_clusters = sorted(
            (
                mrow
                for mrow in all_motif_clusters
                if mrow.estimated_removable_loc >= min_motif_loc
            ),
            key=lambda mrow: (-mrow.estimated_removable_loc, -mrow.score, mrow.location),
        )
        suppressed_motif_count = len(all_motif_clusters) - len(motif_clusters)
        single_consumer_collapses = _find_single_consumer_collapses(index, subtrees, siblings)
        scoped_classes = [
            record
            for record in index.classes_by_fqn.values()
            if not subtrees
            or matches_subtrees(
                index.relpath(index.module_source_path(record.owner_module)), subtrees
            )
        ]
        shared_member_hoists = [
            block
            for block in SharedDeclarations(index, MemberKind, scoped_classes).blocks(2)
            if block.estimated_net_loc <= -10
        ]
        dto_overlaps = find_dto_overlap_clusters(index, subtrees, target_filter="")
        converter_chains = find_converter_chains(index, subtrees, target_filter="")
        bypasses = _find_impl13_mro_bypasses(index, subtrees)
        monoliths = _find_top_monoliths(index, subtrees, min_lines=min_lines)

        parallel_paths_cmd = ParallelPathsQueryVerb.example_command(
            root_override=str(index.root), in_subtrees=tuple(args.in_subtrees),
        )
        adoption_cmd = AdoptionMatrixQueryVerb.example_command(
            root_override=str(index.root),
            consumer_subtrees=",".join(subtrees) if subtrees else (),
        )
        collapse_items: list[NetNegativeCollapseItem] = []

        def _add_collapse(
            kind: str,
            title: str,
            location: str,
            estimated_net_loc: int,
            net_classes: int,
            detail: str,
            next_command: str,
        ) -> None:
            collapse_items.append(
                NetNegativeCollapseItem(
                    location, estimated_net_loc, net_classes, kind, title, detail, next_command
                )
            )

        for mrow in motif_clusters:
            members_preview = ", ".join(m[0].rsplit(".", 1)[-1] for m in mrow.members[:4])
            tag = "HIGH-LOC " if mrow.estimated_removable_loc >= 100 else ""
            _add_collapse(
                "motif",
                members_preview,
                mrow.location,
                -mrow.estimated_removable_loc,
                0,
                f"{tag}score={mrow.score:.2f} {mrow.relation}, {mrow.file_count} files, ops=[{', '.join(mrow.shared_ops[:5])}]",
                parallel_paths_cmd,
            )
        for block in shared_member_hoists:
            names_preview = ", ".join(decl.name for decl in block.declarations[:4])
            _add_collapse(
                "shared_members",
                f"{len(block.classes)} classes x ({names_preview})",
                block.location,
                block.estimated_net_loc,
                1,
                f"{block.copies} duplicated declarations ({block.method_count} methods)",
                block.command,
            )
        for dto in dto_overlaps:
            if dto.estimated_removable_loc <= 0:
                continue
            short_types = ", ".join(c.rsplit(".", 1)[-1] for c in dto.classes[:4])
            _add_collapse(
                "dto_overlap",
                short_types,
                dto.location,
                -dto.estimated_removable_loc,
                -(len(dto.classes) - 1),
                f"jaccard={dto.jaccard:.2f}, {len(dto.shared_fields)} shared fields",
                parallel_paths_cmd,
            )
        for conv in converter_chains:
            if conv.estimated_removable_loc <= 0:
                continue
            _add_collapse(
                "converter_chain",
                conv.converter.rsplit(".", 1)[-1],
                conv.location,
                -conv.estimated_removable_loc,
                0,
                f"{conv.source_type} -> {conv.target_type.rsplit('.', 1)[-1]} ({len(conv.copied_fields)} copied fields)",
                parallel_paths_cmd,
            )
        for sc in single_consumer_collapses:
            _add_collapse(
                "collapse_mixin",
                f"{sc.cls_fqn.rsplit('.', 1)[-1]} -> {sc.sole_child_fqn.rsplit('.', 1)[-1]}",
                sc.location,
                sc.estimated_net_loc,
                sc.net_classes,
                f"single-consumer base/wrapper ({sc.class_loc}L folded into sole owner)",
                sc.command,
            )
        for zero_row in zero_caller_list:
            _add_collapse(
                "suitcase",
                f"{zero_row.capability}.{zero_row.method}",
                zero_row.location,
                -8,
                0,
                f"zero-caller suitcase (subclasses={zero_row.subclass_count})",
                adoption_cmd,
            )
        collapse_items.sort(key=NetNegativeCollapseItem.rank_key)

        zoom_out_root = _suggest_zoom_out_root(index.root, subtrees)
        max_motif_loc = max((mrow.estimated_removable_loc for mrow in motif_clusters), default=0)
        no_capability_debt = not hand_wired_list and not zero_caller_list
        low_track_ab_debt = (
            len(method_clusters) <= 2
            and max_motif_loc < 50
            and not single_consumer_collapses
            and not shared_member_hoists
            and not dto_overlaps
            and not converter_chains
        )
        subtree_depleted = zoom_out_root is not None and no_capability_debt and low_track_ab_debt

        scope_note = f" in {', '.join(subtrees)}" if subtrees else ""
        siblings_note = f" | with_siblings={len(siblings)}" if siblings else ""
        ext_abc_note = (
            f" | external_abc_overrides_excluded={adopt_snap.external_abc_excluded_count}"
            if adopt_snap.external_abc_excluded_count
            else ""
        )
        suppressed_note = (
            f" | suppressed_low_value_motifs(<{min_motif_loc}L)={suppressed_motif_count}"
            if suppressed_motif_count
            else ""
        )
        lines = [
            f"LEVERAGE REPORT root={index.root}{scope_note} ({len(index.modules)} modules){siblings_note}",
            (
                f"  summary: net_negative_targets={len(collapse_items)} | "
                f"single_consumer_collapses={len(single_consumer_collapses)} | "
                f"shared_member_hoists={len(shared_member_hoists)} | "
                f"dto_converter_clusters={len(dto_overlaps) + len(converter_chains)} | "
                f"by_hand_capabilities={len(hand_wired_list)} | "
                f"zero_caller_suitcases={len(zero_caller_list)} | "
                f"unrooted_contracts={len(method_clusters)} | "
                f"convergent_motifs={len(motif_clusters)} | "
                f"impl13_roots={len(bypasses)} | impl13_leaf_pairs={sum(len(root.leaves) for root in bypasses)} | "
                f"pure_carve_monoliths(>={min_lines}L,~0_LOC)={len(monoliths)}{suppressed_note}{ext_abc_note}"
            ),
        ]
        if subtree_depleted and zoom_out_root is not None:
            lines.extend(
                [
                    (
                        "  SUBTREE DEPLETED: few net-negative deletion targets remain in this "
                        "scope — zoom out instead of nibbling tiny local helpers or adding wrapper classes:"
                    ),
                    f"    nra query leverage {zoom_out_root}",
                    (
                        f"    nra query shared-members {zoom_out_root} --kind member --emit-chain "
                        f"| nra codemod chain --root {zoom_out_root} --skip-unproved --plan -"
                    ),
                    f"    nra query parallel-paths {zoom_out_root}",
                    f"    nra fix --frontier {zoom_out_root}",
                ]
            )

        shown = limit.or_first(1000)
        lines.append("")
        lines.append(
            f"1. NET-NEGATIVE COLLAPSE TARGETS — DO THESE FIRST "
            f"(classes < 0 / LOC << 0; {len(collapse_items)} total):"
        )
        for item in shown.take(collapse_items):
            cls_tag = f"{item.net_classes:+d} cls, " if item.net_classes < 0 else ""
            lines.append(
                f"  [{item.kind}] {cls_tag}~{item.estimated_net_loc:+d} net LOC  "
                f"{item.title} ({item.location}) — {item.detail}"
            )
            lines.append(f"      Next: {item.next_command}")
        lines.append("")
        lines.append(
            f"2. CAPABILITY BY-HAND WIRING & SUITCASES "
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
            f"3. PARALLEL UNROOTED CONTRACTS & CONVERGENT MOTIFS "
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
                f"  [motif {mrow.score:.2f} {mrow.relation}] ~-{mrow.estimated_removable_loc} LOC "
                f"({mrow.file_count} files) {members_preview}  "
                f"ops=[{', '.join(mrow.shared_ops[:6])}]"
            )
        lines.append("  Next: " + ParallelPathsQueryVerb.example_command(
            root_override=str(index.root), in_subtrees=tuple(args.in_subtrees),
        ))

        lines.append("")
        leaf_pairs = sum(len(root.leaves) for root in bypasses)
        lines.append(f"4. IMPL-13 MRO SPECIALIZATION BYPASSES ({len(bypasses)} roots, {leaf_pairs} leaf pairs):")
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
        lines.append(
            f"5. LARGE MODULES >= {min_lines}L — PURE FILE CARVES (~0 net LOC; "
            f"organization only, deletes 0 code) ({len(monoliths)}):"
        )
        for shape, members in module_groups.items():
            lines.append(f"  {shape.heading} ({len(members)}):")
            for monolith in shown.take(members):
                lines.append(f"    {monolith.lines:5d}L ({monolith.declarations:3d} decls, {monolith.scc_count} SCCs, {len(monolith.class_names)} classes) {monolith.file}")
            lines.append(f"    Next: {members[0].next_command(index.root)}")
        lines.append("")
        lines.append(
            "6. FULL AUTOMATED ACTION FRONTIER: use the synthesis-plan mode in the main CLI help."
        )

        return QueryResult.from_lines(
            lines,
            {
                "root": str(index.root),
                "in_subtrees": list(subtrees),
                "with_siblings": [str(sibling.root) for sibling in siblings],
                "external_abc_overrides_excluded": adopt_snap.external_abc_excluded_count,
                "min_lines": min_lines,
                "min_motif_loc": min_motif_loc,
                "suppressed_low_value_motifs": suppressed_motif_count,
                "subtree_depleted": subtree_depleted,
                "suggested_parent_root": str(zoom_out_root) if zoom_out_root is not None else "",
                "collapse_targets": [item.to_payload() for item in shown.take(collapse_items)],
                "single_consumer_collapses": [
                    row.to_payload() for row in shown.take(single_consumer_collapses)
                ],
                "shared_member_hoists": [
                    block.to_payload() for block in shown.take(shared_member_hoists)
                ],
                "dto_overlaps": [dto.to_payload() for dto in shown.take(dto_overlaps)],
                "converter_chains": [conv.to_payload() for conv in shown.take(converter_chains)],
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
