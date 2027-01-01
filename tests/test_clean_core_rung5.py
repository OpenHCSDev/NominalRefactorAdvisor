"""End-to-end verification of NominalRefactorAdvisor TOSEM Paper 1 Rung-5 Clean Core."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pytest

import json
import subprocess

from nominal_refactor_advisor import (
    AddParamOperation,
    ChainFixpointOperation,
    CollapseHierarchyOperation,
    DeleteMemberOperation,
    DissolveDataLeafFamilyOperation,
    DissolveSingleOwnerOperation,
    DynamicNormalizeOperation,
    EliminateMetaAffixOperation,
    HoistRestatedPayloadOperation,
    MoveModuleOperation,
    MovePackageOperation,
    MoveSymbolOperation,
    PolymorphicDescentOperation,
    ProgramGraph,
    PromoteLocalImportsOperation,
    QuotientMergeOperation,
    RebaseClassOperation,
    RenameMemberOperation,
    RenameParamOperation,
    RenameSymbolOperation,
    ReplacePatternOperation,
    StripCargoCultRegistryOperation,
    analyze_path,
    apply_morphism_plan_to_disk,
    evaluate_all_laws,
    verify_morphism_plan,
)
from nominal_refactor_advisor.agent_hook import answer_hook_payload
from nominal_refactor_advisor.agent_hook import main as hook_main
from nominal_refactor_advisor.cli import main as cli_main
from nominal_refactor_advisor.laws import MetaSyntacticClassNameLaw
from nominal_refactor_advisor.mcp_server import _handle_rpc_method
from nominal_refactor_advisor.query import execute_query
from nominal_refactor_advisor.verify import run_verify_argv

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_self_host_zero_structural_findings() -> None:
    """Clean Core satisfies all 35 TOSEM Paper 1 Rung-5 structural laws with zero arbitrary LOC/class caps."""
    pkg_dir = REPO_ROOT / "nominal_refactor_advisor"
    py_files = sorted(pkg_dir.rglob("*.py"))
    assert len(py_files) > 0
    for fp in py_files:
        ast.parse(fp.read_text(encoding="utf-8"))

    findings = analyze_path(pkg_dir)
    assert findings == [], (
        f"Self-scan found blocking defects: {[f.format_line(REPO_ROOT) for f in findings]}"
    )


def test_exception_grouping_blanket_preserved_prop_3_3(tmp_path: Path) -> None:
    """Proposition 3.3 / #155181: empty Exception grouping base with subclasses is never collapsed."""
    mod = tmp_path / "errors.py"
    mod.write_text(
        "class ModeError(Exception):\n"
        "    pass\n\n"
        "class InvalidModeError(ModeError):\n"
        "    pass\n\n"
        "class ActiveModeError(ModeError):\n"
        "    pass\n\n"
        "def raise_one(flag: bool) -> None:\n"
        "    raise InvalidModeError() if flag else ActiveModeError()\n",
        encoding="utf-8",
    )
    graph = ProgramGraph.build(tmp_path)
    assert graph.has_nominal_identity_obligation("errors.ModeError") is True
    plan = QuotientMergeOperation().plan(graph)
    assert "errors.ModeError" not in plan.removed_classes
    assert evaluate_all_laws(graph) == []


def test_quotient_merge_live_vs_dead_declared_family_and_cross_module_same_name(
    tmp_path: Path,
) -> None:
    """Theorem 4.8: dead DeclaredFamily trees & cross-module same-name clones prune; live plugins stay."""
    (tmp_path / "m_a.py").write_text(
        "from metaclass_registry.declared_family import DeclaredFamily\n\n"
        "class MetricFamily(DeclaredFamily, affix='Metric'):\n"
        "    def score(self, x: float) -> float:\n"
        "        return x\n\n"
        "class ValMseMetric(MetricFamily):\n"
        "    def score(self, x: float) -> float:\n"
        "        return x * x\n",
        encoding="utf-8",
    )
    (tmp_path / "m_b.py").write_text(
        "from m_a import MetricFamily\n\n"
        "class ValMseMetric(MetricFamily):\n"
        "    def score(self, x: float) -> float:\n"
        "        return x * x\n\n"
        "def run_b() -> float:\n"
        "    return ValMseMetric().score(3.0)\n",
        encoding="utf-8",
    )
    (tmp_path / "models.py").write_text(
        "from dataclasses import dataclass\n"
        "from metaclass_registry.declared_family import DeclaredFamily\n"
        "from m_a import MetricFamily, ValMseMetric\n\n"
        "@dataclass(frozen=True)\n"
        "class CanonicalPoint:\n"
        "    x: int\n"
        "    y: int\n\n"
        "@dataclass(frozen=True)\n"
        "class DuplicatePoint:\n"
        "    x: int\n"
        "    y: int\n\n"
        "class UnusedOrphan:\n"
        "    value = 99\n\n"
        "class AbandonedFamily(DeclaredFamily, affix='Ghost'):\n"
        "    pass\n\n"
        "class DeadGhost(AbandonedFamily):\n"
        "    def haunt(self) -> int:\n"
        "        return 0\n\n"
        "DeadDyn = declare_record('DeadDyn', __name__, (('z', int, 0),))\n"
        "LiveDyn, BatchDeadDyn = declare_members(\n"
        "    object,\n"
        "    __name__,\n"
        "    {\n"
        "        'LiveDyn': {'tag': 'live'},\n"
        "        'BatchDeadDyn': {'tag': 'unused'},\n"
        "    },\n"
        ")\n\n"
        "class RegisteredRoot(DeclaredFamily, affix='Plugin'):\n"
        "    def run_plugin(self) -> str:\n"
        "        return 'root'\n\n"
        "class IntermediateSingleBase(RegisteredRoot):\n"
        "    prefix = 'p'\n\n"
        "class ConcretePlugin(IntermediateSingleBase):\n"
        "    def run_plugin(self) -> str:\n"
        "        return self.prefix + ':ok'\n\n"
        "def build_pair() -> tuple[CanonicalPoint, DuplicatePoint, LiveDyn, float, int]:\n"
        "    reg_count = len(RegisteredRoot._LAWS) if hasattr(RegisteredRoot, '_LAWS') else 1\n"
        "    return (CanonicalPoint(1, 2), DuplicatePoint(3, 4), LiveDyn(), ValMseMetric().score(2.0), reg_count)\n",
        encoding="utf-8",
    )
    graph = ProgramGraph.build(tmp_path)
    fix_plan = ChainFixpointOperation().plan_fixpoint(graph, max_rounds=4)
    assert "models.DuplicatePoint" in fix_plan.removed_classes
    assert "models.UnusedOrphan" in fix_plan.removed_classes
    assert "models.AbandonedFamily" in fix_plan.removed_classes
    assert "models.DeadGhost" in fix_plan.removed_classes
    assert "models.DeadDyn" in fix_plan.removed_classes
    assert "models.BatchDeadDyn" in fix_plan.removed_classes
    assert "m_b.ValMseMetric" in fix_plan.removed_classes
    assert "models.IntermediateSingleBase" in fix_plan.removed_classes
    assert "models.ConcretePlugin" not in fix_plan.removed_classes
    assert "models.LiveDyn" not in fix_plan.removed_classes

    apply_morphism_plan_to_disk(fix_plan)
    after_models = (tmp_path / "models.py").read_text(encoding="utf-8")
    after_mb = (tmp_path / "m_b.py").read_text(encoding="utf-8")
    assert "class AbandonedFamily" not in after_models
    assert "class DeadGhost" not in after_models
    assert "class IntermediateSingleBase" not in after_models
    assert "class ConcretePlugin(RegisteredRoot):" in after_models
    assert "class ValMseMetric" not in after_mb
    assert "from m_a import" in after_mb and "ValMseMetric" in after_mb


def test_data_leaf_classitis_and_nominal_dissolution_thm_3_2_and_4_8(
    tmp_path: Path,
) -> None:
    """Thm. 3.2 & 4.8: zero-method sibling leaves (including >=2 pairs) flag & dissolve into parent instances."""
    (tmp_path / "knobs.py").write_text(
        "from dataclasses import dataclass\n\n"
        "@dataclass(frozen=True)\n"
        "class IntKnob:\n"
        "    least: int = 1\n"
        "    most: int = 10\n\n"
        "    def span(self) -> int:\n"
        "        return self.most - self.least\n\n"
        "class LoopPassesKnob(IntKnob):\n"
        "    least = 1\n"
        "    most = 8\n\n"
        "class DistillBatchKnob(IntKnob):\n"
        "    least = 16\n"
        "    most = 256\n\n"
        "class BehavioralAdaptiveKnob(IntKnob):\n"
        "    def span(self) -> int:\n"
        "        return (self.most - self.least) * 2\n\n"
        "def total_knob_span() -> int:\n"
        "    return LoopPassesKnob().span() + DistillBatchKnob().span() + BehavioralAdaptiveKnob().span()\n",
        encoding="utf-8",
    )
    g = ProgramGraph.build(tmp_path)
    findings = evaluate_all_laws(g)
    leaf_symbols = {f.symbol for f in findings if f.pattern_id == "data_leaf_classitis"}
    assert leaf_symbols == {
        "knobs.LoopPassesKnob",
        "knobs.DistillBatchKnob",
    }
    assert "knobs.BehavioralAdaptiveKnob" not in leaf_symbols

    plan = DissolveDataLeafFamilyOperation().plan(g)
    assert set(plan.removed_classes) == {
        "knobs.LoopPassesKnob",
        "knobs.DistillBatchKnob",
    }
    apply_morphism_plan_to_disk(plan)

    after_src = (tmp_path / "knobs.py").read_text(encoding="utf-8")
    assert "LoopPassesKnob = IntKnob(least=1, most=8)" in after_src
    assert "class BehavioralAdaptiveKnob(IntKnob):" in after_src
    ns: dict[str, object] = {}
    exec(compile(after_src, str(tmp_path / "knobs.py"), "exec"), ns)  # noqa: S102
    assert ns["total_knob_span"]() == (8 - 1) + (256 - 16) + (10 - 1) * 2  # type: ignore[operator]
    assert isinstance(ns["LoopPassesKnob"], ns["IntKnob"])  # type: ignore[arg-type]

    g_after = ProgramGraph.build(tmp_path)
    assert evaluate_all_laws(g_after) == []


def test_theorem_4_6_single_owner_slice_stateless_and_wrapper_classes(
    tmp_path: Path,
) -> None:
    """Paper 1 Thm. 4.6: stateless namespaces, S in C/T slice classes, and W(r: T) wrappers flag; escaping records stay."""
    (tmp_path / "pipeline.py").write_text(
        "import ast\n"
        "from dataclasses import dataclass\n\n"
        "@dataclass(frozen=True)\n"
        "class RunReceipt:\n"
        "    steps_executed: int\n"
        "    status_code: str\n\n"
        "@dataclass(frozen=True)\n"
        "class SharedToken:\n"
        "    key: str\n\n"
        "@dataclass(frozen=True)\n"
        "class _PrivateSliceStep:\n"
        "    label: str\n"
        "    cost: int\n\n"
        "class StatelessStringNamespace:\n"
        "    def normalize_label(self, raw: str) -> str:\n"
        "        return raw.strip().lower()\n\n"
        "class _AstIdentVisitor(ast.NodeVisitor):\n"
        "    def __init__(self) -> None:\n"
        "        self.names: list[str] = []\n\n"
        "    def visit_Name(self, node: ast.Name) -> None:\n"
        "        self.names.append(node.id)\n\n"
        "@dataclass(frozen=True)\n"
        "class PipelineRunner:\n"
        "    name: str\n\n"
        "    def execute(self, tok: SharedToken) -> RunReceipt:\n"
        "        step = _PrivateSliceStep(label=tok.key, cost=1)\n"
        "        vis = _AstIdentVisitor()\n"
        "        vis.visit(ast.parse(step.label))\n"
        "        norm = StatelessStringNamespace().normalize_label(step.label)\n"
        "        return RunReceipt(steps_executed=step.cost + len(vis.names), status_code=norm)\n\n"
        "@dataclass(frozen=True)\n"
        "class PipelinePublisher:\n"
        "    runner: PipelineRunner\n\n"
        "    def publish(self, tok: SharedToken) -> RunReceipt:\n"
        "        return self.runner.execute(tok)\n\n"
        "@dataclass(frozen=True)\n"
        "class AuditMonitor:\n"
        "    prefix: str\n\n"
        "    def check_token(self, tok: SharedToken) -> bool:\n"
        "        return tok.key.startswith(self.prefix)\n\n"
        "def run_entry(r: PipelineRunner, m: AuditMonitor) -> RunReceipt:\n"
        "    tok = SharedToken('alpha')\n"
        "    assert m.check_token(tok)\n"
        "    return PipelinePublisher(r).publish(tok)\n",
        encoding="utf-8",
    )
    g = ProgramGraph.build(tmp_path)
    findings = evaluate_all_laws(g)
    thm46_syms = {
        f.symbol for f in findings if f.pattern_id == "single_owner_slice_class"
    }
    assert thm46_syms == {
        "pipeline.StatelessStringNamespace",
        "pipeline._PrivateSliceStep",
        "pipeline.PipelinePublisher",
    }
    assert "pipeline.RunReceipt" not in thm46_syms
    assert "pipeline.SharedToken" not in thm46_syms
    assert "pipeline._AstIdentVisitor" not in thm46_syms


def test_cartesian_product_explosion_and_1_field_mirror_carriers(
    tmp_path: Path,
) -> None:
    """Detect HeldOut* constant-delta crossing wrappers (including 2-class pairs), M x N grids, and 1-field mirrors."""
    (tmp_path / "crossing.py").write_text(
        "from dataclasses import dataclass\n"
        "from metaclass_registry.declared_family import DeclaredFamily\n\n"
        "class DomainA:\n"
        "    def score_a(self, x: int) -> int:\n"
        "        return x + 1\n\n"
        "class DomainB:\n"
        "    def score_b(self, x: int) -> int:\n"
        "        return x + 2\n\n"
        "class HeldOutA(DomainA):\n"
        "    split = 'held_out'\n\n"
        "class HeldOutB(DomainB):\n"
        "    split = 'held_out'\n\n"
        "class AxisX1:\n"
        "    def fx(self) -> int:\n"
        "        return 1\n\n"
        "class AxisX2:\n"
        "    def fx(self) -> int:\n"
        "        return 2\n\n"
        "class AxisY1:\n"
        "    def fy(self) -> int:\n"
        "        return 10\n\n"
        "class AxisY2:\n"
        "    def fy(self) -> int:\n"
        "        return 20\n\n"
        "class Grid11(AxisX1, AxisY1): pass\n"
        "class Grid12(AxisX1, AxisY2): pass\n"
        "class Grid21(AxisX2, AxisY1): pass\n"
        "class Grid22(AxisX2, AxisY2): pass\n\n"
        "@dataclass(frozen=True)\n"
        "class ProbeStepGradeFields(DeclaredFamily):\n"
        "    step: int\n\n"
        "@dataclass(frozen=True)\n"
        "class StepValuePointFields:\n"
        "    step: int\n\n"
        "@dataclass(frozen=True, kw_only=True)\n"
        "class KwOnlyStepField:\n"
        "    step: int\n\n"
        "LIVE = (HeldOutA, HeldOutB, Grid11, Grid12, Grid21, Grid22, ProbeStepGradeFields, StepValuePointFields, KwOnlyStepField)\n",
        encoding="utf-8",
    )
    g = ProgramGraph.build(tmp_path)
    findings = evaluate_all_laws(g)
    cart_syms = {
        f.symbol for f in findings if f.pattern_id == "cartesian_class_product"
    }
    assert {
        "crossing.HeldOutA",
        "crossing.HeldOutB",
        "crossing.Grid11",
        "crossing.Grid12",
        "crossing.Grid21",
        "crossing.Grid22",
    } == cart_syms
    mirror_syms = {
        f.symbol for f in findings if f.pattern_id == "semantic_mirror_without_descent"
    }
    assert len(mirror_syms) == 2


def test_thousand_class_personal_model_scale_archetype_census(tmp_path: Path) -> None:
    """Scale regression: >1,500 redundant classes across 7 archetypes (including >60 mirror holders) all flag cleanly."""
    lines = [
        "from dataclasses import dataclass",
        "from metaclass_registry.declared_family import DeclaredFamily",
        "",
        "class CurriculumItem(DeclaredFamily):",
        "    def evaluate(self, ans: str) -> bool:",
        "        return bool(ans)",
        "",
        "class StageMarker(DeclaredFamily):",
        "    pass",
        "",
        "class BehavioralFamily(DeclaredFamily):",
        "    def compute(self, val: int) -> int:",
        "        return val",
        "",
    ]
    # 40 genuine behavioral subclasses (MUST NOT be flagged)
    beh_names: list[str] = []
    for idx in range(40):
        bname = f"LegitSolver{idx}"
        beh_names.append(bname)
        lines.append(f"class {bname}(BehavioralFamily):")
        lines.append(
            f"    def compute(self, val: int) -> int:\n        return val * {idx + 2} + {idx}\n"
        )

    # 800 dynamic declare_members zero-method data leaves
    batch_entries = ",\n".join(
        f"        'DynTask{idx}': {{'grade': {idx % 12}, 'prompt': 'q{idx}'}}"
        for idx in range(800)
    )
    dyn_lhs = ", ".join(f"DynTask{idx}" for idx in range(800))
    lines.append(
        f"{dyn_lhs} = declare_members(\n    CurriculumItem,\n    __name__,\n    {{\n{batch_entries}\n    }},\n)\n"
    )

    # 400 dynamic declare_empty_members zero-method marker leaves
    marker_lhs = ", ".join(f"DynMarker{idx}" for idx in range(400))
    marker_names = ", ".join(f"'DynMarker{idx}'" for idx in range(400))
    lines.append(
        f"{marker_lhs} = declare_empty_members(StageMarker, __name__, ({marker_names},))\n"
    )

    # 200 dead classes in an abandoned DeclaredFamily tree
    lines.append("class AbandonedProbeRoot(DeclaredFamily):\n    pass\n")
    for idx in range(199):
        lines.append(
            f"class AbandonedProbe{idx}(AbandonedProbeRoot):\n    weight = {idx}\n"
        )

    # 40 HeldOut* constant-delta crossing wrappers across the 40 LegitSolvers
    for idx in range(40):
        lines.append(
            f"class HeldOutSolver{idx}(LegitSolver{idx}):\n    split = 'held_out'\n"
        )

    # 75 mirrored multi-field DTO carriers (> 60 holders! Proves zero holder-count blind spot)
    mirror_names: list[str] = []
    for idx in range(75):
        mname = f"ClonedBatchDto{idx}"
        mirror_names.append(mname)
        lines.append(
            f"@dataclass(frozen=True)\nclass {mname}:\n"
            f"    sample_id: str\n    step_index: int\n    loss_value: float\n"
            f"    def tag_{idx}(self) -> int:\n        return self.step_index + {idx}\n"
        )

    live_refs = ", ".join(
        [
            "CurriculumItem",
            "StageMarker",
            "BehavioralFamily",
            *beh_names,
            *(f"DynTask{idx}" for idx in range(800)),
            *(f"DynMarker{idx}" for idx in range(400)),
            *(f"HeldOutSolver{idx}" for idx in range(40)),
            *mirror_names,
        ]
    )
    lines.append(f"LIVE_REGISTRY = ({live_refs})\n")
    (tmp_path / "pm_scale.py").write_text("\n".join(lines), encoding="utf-8")

    g = ProgramGraph.build(tmp_path)
    ledger = g.compute_removable_class_ledger()
    assert len(ledger.dead_qualnames) == 200
    assert len(ledger.cartesian_qualnames) == 40
    assert len(ledger.data_leaf_qualnames) == 1200
    assert len(ledger.mirror_clusters) == 74  # 74 mirrors of canonical ClonedBatchDto0!
    assert len(ledger.removable_qualnames) == 1440
    for idx in range(40):
        assert f"pm_scale.LegitSolver{idx}" not in ledger.removable_qualnames

    lev = execute_query("leverage", root=tmp_path)
    assert lev.payload["total_removable_classes"] == 1440


def test_collapse_hierarchy_c3_diamond_left_shadowing_1837(tmp_path: Path) -> None:
    """#1837: Diamond C3 deferral keeps middle mixin's concrete override when folding into sole child."""
    (tmp_path / "diamond.py").write_text(
        "class ThreadStatus:\n"
        "    def require_publication(self) -> str:\n"
        "        return 'base'\n\n"
        "class LeftBranch(ThreadStatus):\n"
        "    def left_tag(self) -> str:\n"
        "        return 'L'\n\n"
        "class PublishingPresence:\n"
        "    def require_publication(self) -> str:\n"
        "        return 'published'\n\n"
        "class RightBranch(ThreadStatus):\n"
        "    def right_tag(self) -> str:\n"
        "        return 'R'\n\n"
        "class ServiceThreadStatus(LeftBranch, PublishingPresence, RightBranch):\n"
        "    pass\n\n"
        "LIVE = (LeftBranch, RightBranch, ServiceThreadStatus)\n",
        encoding="utf-8",
    )
    graph = ProgramGraph.build(tmp_path)
    plan = CollapseHierarchyOperation().plan(graph)
    assert "diamond.PublishingPresence" in plan.removed_classes
    assert verify_morphism_plan(graph, plan) == ()

    apply_morphism_plan_to_disk(plan)
    after_txt = (tmp_path / "diamond.py").read_text(encoding="utf-8")
    assert "class PublishingPresence" not in after_txt
    ns: dict[str, object] = {}
    exec(compile(after_txt, "diamond.py", "exec"), ns)  # noqa: S102
    svc_cls = ns["ServiceThreadStatus"]
    assert isinstance(svc_cls, type)
    assert svc_cls().require_publication() == "published"  # type: ignore[attr-defined]


def test_semantic_mirror_and_stale_member_laws(tmp_path: Path) -> None:
    """Verify SemanticMirrorCarrierLaw (including shared DeclaredFamily roots) and StaleMemberReadLaw."""
    (tmp_path / "carriers.py").write_text(
        "from dataclasses import dataclass\n"
        "from metaclass_registry.declared_family import DeclaredFamily\n\n"
        "@dataclass(frozen=True)\n"
        "class DomainOrder(DeclaredFamily):\n"
        "    order_id: str\n"
        "    customer_id: str\n"
        "    total_cents: int\n"
        "    currency: str\n"
        "    priority: int = 1\n\n"
        "@dataclass(frozen=True)\n"
        "class WireOrderDto(DeclaredFamily):\n"
        "    order_id: str\n"
        "    customer_id: str\n"
        "    total_cents: int\n"
        "    currency: str\n"
        "    wire_version: int = 2\n\n"
        "def read_broken(order: DomainOrder, wire: WireOrderDto) -> str:\n"
        "    return str(wire.wire_version) + order.non_existent_legacy_field\n",
        encoding="utf-8",
    )
    graph = ProgramGraph.build(tmp_path)
    findings = evaluate_all_laws(graph)
    pids = {f.pattern_id for f in findings}
    assert "semantic_mirror_without_descent" in pids
    assert "stale_member_read" in pids

    stale_q = execute_query("stale-members", root=tmp_path)
    assert "non_existent_legacy_field" in stale_q.text


def test_navigation_queries_owners_file_context_symbol_source_and_loop_sinks(
    tmp_path: Path,
) -> None:
    """Verify owners, file-context, symbol Class.method --source, dead, slice, and [IN-LOOP] sinks."""
    (tmp_path / "engine.py").write_text(
        "from pathlib import Path\n\n"
        "def _private_persist(path: Path, payload: str) -> None:\n"
        "    path.write_text(payload)\n\n"
        "class RotaryCacheEngine:\n"
        "    def evict_and_refresh_rope(self, out_path: Path, steps: int) -> int:\n"
        "        for idx in range(steps):\n"
        "            _private_persist(out_path, str(idx))\n"
        "        return steps\n\n"
        "    def warm_header(self, out_path: Path) -> str:\n"
        "        return out_path.read_text()\n",
        encoding="utf-8",
    )
    owners_res = execute_query("owners", ["rotary rope evict"], root=tmp_path)
    assert "RotaryCacheEngine.evict_and_refresh_rope" in owners_res.text

    fc_res = execute_query("file-context", ["engine.py"], root=tmp_path)
    assert "RotaryCacheEngine" in fc_res.text
    assert "_private_persist" in fc_res.text

    sym_res = execute_query(
        "symbol",
        ["RotaryCacheEngine.evict_and_refresh_rope"],
        root=tmp_path,
        include_source=True,
    )
    assert "def evict_and_refresh_rope" in sym_res.text
    assert "_private_persist(out_path" in sym_res.text

    sinks_loop = execute_query(
        "sinks",
        ["RotaryCacheEngine.evict_and_refresh_rope"],
        root=tmp_path,
    )
    assert len(sinks_loop.payload["in_loop"]) == 1  # type: ignore[arg-type]
    assert "write_text" in sinks_loop.text

    sinks_outside = execute_query(
        "sinks", ["RotaryCacheEngine.warm_header"], root=tmp_path
    )
    assert len(sinks_outside.payload["in_loop"]) == 0  # type: ignore[arg-type]
    assert len(sinks_outside.payload["outside_loop"]) == 1  # type: ignore[arg-type]

    slice_res = execute_query(
        "slice", ["engine.py", "RotaryCacheEngine"], root=tmp_path
    )
    assert "_private_persist" in slice_res.text


def test_cross_repo_move_package_move_symbol_rename_and_disk_cache(
    tmp_path: Path,
) -> None:
    """Verify --mutate-siblings move-package, move-symbol, rename-symbol/member, and persistent cache."""
    lib_repo = tmp_path / "lib_repo"
    app_repo = tmp_path / "app_repo"
    cache_dir = tmp_path / "disk_cache"
    (lib_repo / "pkg" / "sub").mkdir(parents=True)
    (app_repo / "app").mkdir(parents=True)
    (lib_repo / "pyproject.toml").write_text(
        "[project]\nname='lib'\nversion='0.1.0'\n", encoding="utf-8"
    )
    (app_repo / "pyproject.toml").write_text(
        "[project]\nname='app'\nversion='0.1.0'\n", encoding="utf-8"
    )
    (lib_repo / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (lib_repo / "pkg" / "sub" / "__init__.py").write_text("", encoding="utf-8")
    (lib_repo / "pkg" / "sub" / "core.py").write_text(
        "def _secret_tag() -> str:\n"
        "    return 'v1'\n\n"
        "class Widget:\n"
        "    def __init__(self, old_val: int) -> None:\n"
        "        self.old_val = old_val\n\n"
        "    def compute(self) -> str:\n"
        "        return f'{_secret_tag()}:{self.old_val}'\n\n"
        "def keep_local() -> int:\n"
        "    return 42\n",
        encoding="utf-8",
    )
    (app_repo / "app" / "main.py").write_text(
        "from pkg.sub.core import Widget\n\n"
        "def run_app(Widget_shadow: int = 0) -> str:\n"
        "    w = Widget(old_val=9)\n"
        "    return w.compute() + str(w.old_val + Widget_shadow)\n",
        encoding="utf-8",
    )

    g_cold = ProgramGraph.build(lib_repo, cache_dir=cache_dir)
    assert g_cold.cache_misses >= 1
    from python_introspect import program_graph as pg_mod

    pg_mod._PARSED_MODULE_CACHE.clear()
    g_warm = ProgramGraph.build(lib_repo, cache_dir=cache_dir)
    assert g_warm.cache_hits >= 1
    assert g_warm.cache_misses == 0

    g_sym = ProgramGraph.build(lib_repo, sibling_roots=[app_repo], mutate_siblings=True)
    ms_plan = MoveSymbolOperation().plan(
        g_sym, ["pkg/sub/core.py", "Widget", "pkg/sub/widget_mod.py"]
    )
    apply_morphism_plan_to_disk(ms_plan)
    assert (lib_repo / "pkg" / "sub" / "widget_mod.py").is_file()
    assert "def _secret_tag" in (lib_repo / "pkg" / "sub" / "widget_mod.py").read_text(
        encoding="utf-8"
    )
    assert "from pkg.sub.widget_mod import Widget" in (
        app_repo / "app" / "main.py"
    ).read_text(encoding="utf-8")

    g_mem = ProgramGraph.build(lib_repo, sibling_roots=[app_repo], mutate_siblings=True)
    rm_plan = RenameMemberOperation().plan(g_mem, ["Widget", "old_val", "score"])
    apply_morphism_plan_to_disk(rm_plan)
    assert "w = Widget(score=9)" in (app_repo / "app" / "main.py").read_text(
        encoding="utf-8"
    )
    assert "w.score" in (app_repo / "app" / "main.py").read_text(encoding="utf-8")

    g_ren = ProgramGraph.build(lib_repo, sibling_roots=[app_repo], mutate_siblings=True)
    rs_plan = RenameSymbolOperation().plan(g_ren, ["Widget", "RenamedWidget"])
    apply_morphism_plan_to_disk(rs_plan)
    assert "from pkg.sub.widget_mod import RenamedWidget" in (
        app_repo / "app" / "main.py"
    ).read_text(encoding="utf-8")

    g_pkg = ProgramGraph.build(lib_repo, sibling_roots=[app_repo], mutate_siblings=True)
    mp_plan = MovePackageOperation().plan(
        g_pkg, [str(lib_repo / "pkg" / "sub"), str(app_repo / "app" / "repatriated")]
    )
    apply_morphism_plan_to_disk(mp_plan)
    assert (app_repo / "app" / "repatriated" / "widget_mod.py").is_file()
    assert "from app.repatriated.widget_mod import RenamedWidget" in (
        app_repo / "app" / "main.py"
    ).read_text(encoding="utf-8")


def test_c3_crossing_product_factorization_without_field_forwarding(
    tmp_path: Path,
) -> None:
    """Prop 4.2 & Thm 4.5: M x N crossing product factors into C3 mixins with zero RoutedA forwarding."""
    (tmp_path / "streams.py").write_text(
        "class BufferedJsonStream:\n"
        "    def flush_buffer(self) -> list[str]:\n"
        "        items = list(self._buf)\n"
        "        self._buf.clear()\n"
        "        return items\n\n"
        "    def encode_payload(self, obj: dict[str, int]) -> str:\n"
        "        return ','.join(f'{k}={v}' for k, v in sorted(obj.items()))\n\n"
        "class BufferedCsvStream:\n"
        "    def flush_buffer(self) -> list[str]:\n"
        "        items = list(self._buf)\n"
        "        self._buf.clear()\n"
        "        return items\n\n"
        "    def render_row(self, cols: tuple[str, ...]) -> str:\n"
        "        return '|'.join(cols)\n\n"
        "class DirectJsonStream:\n"
        "    def encode_payload(self, obj: dict[str, int]) -> str:\n"
        "        return ','.join(f'{k}={v}' for k, v in sorted(obj.items()))\n\n"
        "    def close_direct(self) -> bool:\n"
        "        return True\n\n"
        "LIVE = (BufferedJsonStream, BufferedCsvStream, DirectJsonStream)\n",
        encoding="utf-8",
    )
    graph = ProgramGraph.build(tmp_path)
    bundles = graph.compute_removable_class_ledger().biclique_bundles
    assert len(bundles) == 2
    assert any(b.is_crossing_product and b.d_down >= 1 for b in bundles)

    plan = ChainFixpointOperation().plan_fixpoint(graph, max_rounds=4)
    assert len(plan.added_classes) == 2
    apply_morphism_plan_to_disk(plan)

    after_graph = ProgramGraph.build(tmp_path)
    assert after_graph.compute_removable_class_ledger().biclique_bundles == ()
    assert all(not m.sites_of_kind("forwarding_method") for m in after_graph.modules)
    bjs = after_graph.resolved_classes["streams.BufferedJsonStream"]
    assert len(bjs.resolved_bases) == 2


def test_dynamic_factory_normalization_and_polymorphic_descent(tmp_path: Path) -> None:
    """Dynamic declare_record materializes into class syntax and external isinstance descends."""
    (tmp_path / "dyn.py").write_text(
        "Alpha = declare_record('Alpha', __name__, (('score', int, 10),))\n"
        "Beta = declare_record('Beta', __name__, (('bonus', int, 20),))\n\n"
        "def compute_total(item: object) -> int:\n"
        "    if isinstance(item, Alpha):\n"
        "        return item.score + 1\n"
        "    elif isinstance(item, Beta):\n"
        "        return item.bonus + 2\n"
        "    return 0\n",
        encoding="utf-8",
    )
    g1 = ProgramGraph.build(tmp_path)
    norm_plan = DynamicNormalizeOperation().plan(g1)
    assert len(norm_plan.edits) == 1
    apply_morphism_plan_to_disk(norm_plan)
    txt1 = (tmp_path / "dyn.py").read_text(encoding="utf-8")
    assert "class Alpha:" in txt1
    assert "class Beta:" in txt1

    (tmp_path / "closed_switch.py").write_text(
        "from dyn import Alpha, Beta\n\n"
        "def total_points(item: Alpha | Beta) -> int:\n"
        "    if isinstance(item, Alpha):\n"
        "        return item.score + 1\n"
        "    elif isinstance(item, Beta):\n"
        "        return item.bonus + 2\n",
        encoding="utf-8",
    )
    g2 = ProgramGraph.build(tmp_path)
    desc_plan = PolymorphicDescentOperation().plan(g2)
    assert len(desc_plan.edits) == 2
    apply_morphism_plan_to_disk(desc_plan)
    assert "return item.total_points()" in (tmp_path / "closed_switch.py").read_text(
        encoding="utf-8"
    )
    assert "def total_points(self) -> int:" in (tmp_path / "dyn.py").read_text(
        encoding="utf-8"
    )


def test_move_module_and_mcp_mro_query_contract(tmp_path: Path) -> None:
    """Verify move-module import rewriting and CI's MCP QueryVerb->SinksQueryVerb contract."""
    (tmp_path / "old_leaf.py").write_text("VALUE = 7\n", encoding="utf-8")
    (tmp_path / "caller.py").write_text(
        "from old_leaf import VALUE\n\nUSE = VALUE\n", encoding="utf-8"
    )
    g = ProgramGraph.build(tmp_path)
    move_plan = MoveModuleOperation().plan(g, ["old_leaf.py", "sub/new_leaf.py"])
    apply_morphism_plan_to_disk(move_plan)
    assert not (tmp_path / "old_leaf.py").exists()
    assert (tmp_path / "sub/new_leaf.py").is_file()
    assert "from sub.new_leaf import VALUE" in (tmp_path / "caller.py").read_text(
        encoding="utf-8"
    )

    tools_reply = _handle_rpc_method("tools/list", {})
    raw_tools = tools_reply["tools"]
    assert isinstance(raw_tools, list)
    names = {t["name"] for t in raw_tools if isinstance(t, dict)}
    assert {"nra_query", "nra_fix", "nra_check", "nra_codemod"} <= names

    call_reply = _handle_rpc_method(
        "tools/call",
        {
            "name": "nra_query",
            "arguments": {
                "verb": "mro",
                "targets": ["QueryVerb"],
                "root": str(REPO_ROOT),
            },
        },
    )
    assert not call_reply.get("isError")
    content_list = call_reply["content"]
    assert isinstance(content_list, list) and isinstance(content_list[0], dict)
    assert "SinksQueryVerb" in str(content_list[0]["text"])

    q_res = execute_query("mro", ["RefactorRecipeOperation"], root=REPO_ROOT)
    assert "QuotientMergeOperation" in q_res.text


def test_class_keywords_registration_preserved_155776(tmp_path: Path) -> None:
    """#nra 155776: Class carrying __init_subclass__ keywords (shows=...) is never deleted as dead."""
    (tmp_path / "views.py").write_text(
        "from external_ui import PreviewTab, TextualSessionEntry\n\n"
        "class TextualPreviewSessionEntry(TextualSessionEntry, shows=(PreviewTab,)):\n"
        "    def render(self) -> str:\n"
        "        return 'preview'\n",
        encoding="utf-8",
    )
    graph = ProgramGraph.build(tmp_path)
    assert (
        graph.has_nominal_identity_obligation("views.TextualPreviewSessionEntry")
        is True
    )
    plan = QuotientMergeOperation().plan(graph)
    assert "views.TextualPreviewSessionEntry" not in plan.removed_classes


def test_codemod_target_resolution_from_parent_cwd_155801(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#nra 155801: Relative target paths resolve cleanly against both --root and cwd."""
    repo = tmp_path / "subrepo"
    (repo / "pkg").mkdir(parents=True)
    (repo / "pyproject.toml").write_text(
        "[project]\nname = 'subrepo'\nversion = '0.1.0'\n", encoding="utf-8"
    )
    (repo / "pkg" / "leaf.py").write_text(
        "class Orphan:\n    x = 1\n", encoding="utf-8"
    )
    monkeypatch.chdir(tmp_path)
    graph = ProgramGraph.build(repo)
    plan_root_rel = QuotientMergeOperation().plan(graph, ["pkg/leaf.py"])
    plan_cwd_rel = QuotientMergeOperation().plan(graph, ["subrepo/pkg/leaf.py"])
    assert "pkg.leaf.Orphan" in plan_root_rel.removed_classes
    assert "pkg.leaf.Orphan" in plan_cwd_rel.removed_classes


def test_single_line_classes_collapse_factor_and_descend(tmp_path: Path) -> None:
    """Single-line class suites (cls_node.body[0].lineno == cls_node.lineno) rewrite cleanly."""
    mod = tmp_path / "compact.py"
    mod.write_text(
        "class Base: pass\n"
        "class SoleMid(Base): tag = 'mid'\n"
        "class OtherRoot: pass\n"
        "class LeafA(SoleMid): split = 'held_out'; mode = 'eval'; rank = 1\n"
        "class LeafB(OtherRoot): split = 'held_out'; mode = 'eval'; rank = 2\n"
        "def label_of(item: object) -> int:\n"
        "    if isinstance(item, LeafA):\n"
        "        return item.rank + 10\n"
        "    elif isinstance(item, LeafB):\n"
        "        return item.rank + 20\n"
        "    return 0\n"
        "def total_points(item: LeafA | LeafB) -> int:\n"
        "    if isinstance(item, LeafA):\n"
        "        return item.rank + 1\n"
        "    elif isinstance(item, LeafB):\n"
        "        return item.rank + 2\n"
        "LEAVES = (LeafA, LeafB)\n",
        encoding="utf-8",
    )
    graph = ProgramGraph.build(tmp_path)
    plan = ChainFixpointOperation().plan_fixpoint(graph)
    assert plan.edits
    assert verify_morphism_plan(graph, plan) == ()
    apply_morphism_plan_to_disk(plan)
    after_src = mod.read_text(encoding="utf-8")
    assert "class SoleMid" not in after_src
    assert "ModeSplitProviderMixin" in after_src
    assert "return item.total_points()" in after_src


def test_dynamic_data_leaf_dissolution_and_partial_batch_surgery(
    tmp_path: Path,
) -> None:
    """v6: Dynamic declare_dataclass_member & partial batch declare_dataclass_members dissolve into parent instances."""
    (tmp_path / "dyn_knobs.py").write_text(
        "from dataclasses import dataclass\n\n"
        "@dataclass(frozen=True)\n"
        "class ScaleKnob:\n"
        "    low: int = 1\n"
        "    high: int = 10\n\n"
        "    def width(self) -> int:\n"
        "        return self.high - self.low\n\n"
        "WarmKnob = declare_dataclass_member(ScaleKnob, 'WarmKnob', __name__, low=2, high=12)\n"
        "CoolKnob, RegisteredTypeRefKnob = declare_dataclass_members(\n"
        "    ScaleKnob,\n"
        "    __name__,\n"
        "    {\n"
        "        'CoolKnob': {'low': 5, 'high': 25},\n"
        "        'RegisteredTypeRefKnob': {'low': 3, 'high': 9},\n"
        "    },\n"
        ")\n\n"
        "KEPT_CLASS_TUPLE = (RegisteredTypeRefKnob,)\n\n"
        "def total_width() -> int:\n"
        "    return WarmKnob().width() + CoolKnob().width() + KEPT_CLASS_TUPLE[0]().width()\n",
        encoding="utf-8",
    )
    g = ProgramGraph.build(tmp_path)
    plan = DissolveDataLeafFamilyOperation().plan(g)
    assert set(plan.removed_classes) == {"dyn_knobs.WarmKnob", "dyn_knobs.CoolKnob"}
    assert "dyn_knobs.RegisteredTypeRefKnob" not in plan.removed_classes
    apply_morphism_plan_to_disk(plan)

    after_src = (tmp_path / "dyn_knobs.py").read_text(encoding="utf-8")
    assert "WarmKnob = ScaleKnob(low=2, high=12)" in after_src
    assert "CoolKnob = ScaleKnob(low=5, high=25)" in after_src
    assert "RegisteredTypeRefKnob," in after_src

    g_after = ProgramGraph.build(tmp_path)
    assert "dyn_knobs.RegisteredTypeRefKnob" in g_after.declarations
    assert "dyn_knobs.WarmKnob" not in g_after.declarations
    assert "dyn_knobs.CoolKnob" not in g_after.declarations


def test_theorem_4_6_dissolve_single_owner_namespace_and_wrapper(
    tmp_path: Path,
) -> None:
    """v6 Thm. 4.6 morphism: stateless namespace hoists to functions and W(r: T) pushes onto T."""
    mod = tmp_path / "thm46_fix.py"
    mod.write_text(
        "from dataclasses import dataclass\n\n"
        "@dataclass(frozen=True)\n"
        "class RunReceipt:\n"
        "    steps: int\n"
        "    label: str\n\n"
        "class StatelessNormalizer:\n"
        "    def clean(self, text: str) -> str:\n"
        "        return text.strip().lower()\n\n"
        "@dataclass(frozen=True)\n"
        "class EngineRunner:\n"
        "    scale: int\n\n"
        "    def execute(self, raw: str) -> RunReceipt:\n"
        "        norm = StatelessNormalizer().clean(raw)\n"
        "        return RunReceipt(steps=self.scale * len(norm), label=norm)\n\n"
        "@dataclass(frozen=True)\n"
        "class EnginePublisher:\n"
        "    runner: EngineRunner\n\n"
        "    def publish(self, raw: str) -> RunReceipt:\n"
        "        return self.runner.execute(raw)\n\n"
        "def run_pipeline(r: EngineRunner) -> RunReceipt:\n"
        "    return EnginePublisher(r).publish('  HELLO  ')\n",
        encoding="utf-8",
    )
    ns_before: dict[str, object] = {}
    exec(compile(mod.read_text(encoding="utf-8"), str(mod), "exec"), ns_before)  # noqa: S102
    runner_before = ns_before["EngineRunner"](3)  # type: ignore[operator]
    res_before = ns_before["run_pipeline"](runner_before)  # type: ignore[operator]

    g = ProgramGraph.build(tmp_path)
    plan = DissolveSingleOwnerOperation().plan(g)
    assert set(plan.removed_classes) == {
        "thm46_fix.StatelessNormalizer",
        "thm46_fix.EnginePublisher",
    }
    apply_morphism_plan_to_disk(plan)

    after_src = mod.read_text(encoding="utf-8")
    assert "class StatelessNormalizer" not in after_src
    assert "class EnginePublisher" not in after_src
    assert "def clean(text: str) -> str:" in after_src
    assert "return r.publish('  HELLO  ')" in after_src

    ns_after: dict[str, object] = {}
    exec(compile(after_src, str(mod), "exec"), ns_after)  # noqa: S102
    runner_after = ns_after["EngineRunner"](3)  # type: ignore[operator]
    res_after = ns_after["run_pipeline"](runner_after)  # type: ignore[operator]
    assert (res_after.steps, res_after.label) == (res_before.steps, res_before.label)  # type: ignore[attr-defined]
    assert evaluate_all_laws(ProgramGraph.build(tmp_path)) == []


def test_rebase_class_delete_member_and_mro_classvar_normalization(
    tmp_path: Path,
) -> None:
    """v6: Verify rebase-class C3/winner oracle, delete-member whole-repo read proof, and MRO ClassVar lowering."""
    (tmp_path / "ops.py").write_text(
        "from typing import ClassVar\n\n"
        "class CliBase:\n"
        "    cli_flag: ClassVar[str] = '--base'\n"
        "    def run_cmd(self) -> int:\n"
        "        return 1\n\n"
        "class ExtendedCliBase(CliBase):\n"
        "    def extra_flag(self) -> str:\n"
        "        return self.cli_flag\n\n"
        "class IncompatibleBase:\n"
        "    def run_cmd(self) -> int:\n"
        "        return 999\n\n"
        "class ConcreteCommand(CliBase):\n"
        "    unused_cache_limit: int = 64\n"
        "    live_timeout: int = 30\n\n"
        "    def __init__(self) -> None:\n"
        "        self.dead_scratch = 0\n\n"
        "DynCli = declare_member(CliBase, 'DynCli', __name__, cli_flag='--dyn')\n\n"
        "def invoke(cmd: ConcreteCommand) -> int:\n"
        "    return cmd.run_cmd() + cmd.live_timeout\n",
        encoding="utf-8",
    )
    g1 = ProgramGraph.build(tmp_path)

    # 1. Unsound rebase onto IncompatibleBase must be refused
    bad_rebase = RebaseClassOperation().plan(
        g1, ["ConcreteCommand", "CliBase", "IncompatibleBase"]
    )
    assert bad_rebase.edits == ()
    assert any("winner changed" in n for n in bad_rebase.proof_notes)

    # 2. Sound rebase onto ExtendedCliBase must succeed
    good_rebase = RebaseClassOperation().plan(
        g1, ["ConcreteCommand", "CliBase", "ExtendedCliBase"]
    )
    assert len(good_rebase.edits) == 1
    apply_morphism_plan_to_disk(good_rebase)

    # 3. delete-member refuses live_timeout (has read), deletes unused_cache_limit and dead_scratch
    g2 = ProgramGraph.build(tmp_path)
    refused_del = DeleteMemberOperation().plan(g2, ["ConcreteCommand", "live_timeout"])
    assert refused_del.edits == ()
    assert any("live_timeout" in n for n in refused_del.proof_notes)

    ok_del1 = DeleteMemberOperation().plan(
        g2, ["ConcreteCommand", "unused_cache_limit"]
    )
    assert len(ok_del1.edits) == 1
    apply_morphism_plan_to_disk(ok_del1)

    g3 = ProgramGraph.build(tmp_path)
    ok_del2 = DeleteMemberOperation().plan(g3, ["ConcreteCommand", "dead_scratch"])
    assert len(ok_del2.edits) == 1
    apply_morphism_plan_to_disk(ok_del2)

    # 4. normalize-declarations preserves ancestor ClassVar[str] annotation on DynCli.cli_flag (#156862)
    g4 = ProgramGraph.build(tmp_path)
    norm_plan = DynamicNormalizeOperation().plan(g4, ["DynCli"])
    assert len(norm_plan.edits) == 1
    apply_morphism_plan_to_disk(norm_plan)

    final_txt = (tmp_path / "ops.py").read_text(encoding="utf-8")
    assert "class ConcreteCommand(ExtendedCliBase):" in final_txt
    assert "unused_cache_limit" not in final_txt
    assert "dead_scratch" not in final_txt
    assert "cli_flag: ClassVar[str] = '--dyn'" in final_txt


def test_six_c3_and_bug_hygiene_laws_parity(tmp_path: Path) -> None:
    """v6: Verify severed_cooperative_super, field_shadows_parent_method, non_exception_except_handler, hidden_import, silent_fallback, and deferred_callback_collision."""
    (tmp_path / "leaf_dep.py").write_text(
        "def leaf_val() -> int:\n    return 5\n", encoding="utf-8"
    )
    (tmp_path / "cycle_peer.py").write_text(
        "from bugs import NotAnException\n\ndef use_cls() -> object:\n    return NotAnException\n",
        encoding="utf-8",
    )
    (tmp_path / "bugs.py").write_text(
        "from dataclasses import dataclass\n\n"
        "class NotAnException:\n"
        "    code: int = 404\n\n"
        "class LeftCoop:\n"
        "    def prepare(self) -> list[str]:\n"
        "        return ['left', *super().prepare()]  # type: ignore[misc]\n\n"
        "class RightCoop:\n"
        "    def prepare(self) -> list[str]:\n"
        "        return ['right']\n\n"
        "class SeveredChild(LeftCoop, RightCoop):\n"
        "    def prepare(self) -> list[str]:\n"
        "        return ['severed']\n\n"
        "class BaseService:\n"
        "    def status(self) -> str:\n"
        "        return 'ok'\n\n"
        "@dataclass(frozen=True)\n"
        "class ShadowingService(BaseService):\n"
        "    status: str = 'shadowed'\n\n"
        "class CallbackBus:\n"
        "    def __init__(self) -> None:\n"
        "        self._hooks: dict[str, object] = {}\n\n"
        "    def setup_hooks(self) -> None:\n"
        "        self._hooks['on_tick'] = lambda: 1\n"
        "        self._hooks['on_tick'] = lambda: 2\n\n"
        "    def drain(self) -> None:\n"
        "        for cb in self._hooks.values():\n"
        "            cb()  # type: ignore[operator]\n\n"
        "def exercise(item: NotAnException) -> int:\n"
        "    from leaf_dep import leaf_val\n"
        "    from cycle_peer import use_cls\n"
        "    _ = use_cls()\n"
        "    val = getattr(item, 'code', 0)\n"
        "    try:\n"
        "        return val + leaf_val()\n"
        "    except NotAnException:\n"
        "        return 0\n\n"
        "LIVE = (SeveredChild, ShadowingService, CallbackBus)\n",
        encoding="utf-8",
    )
    g = ProgramGraph.build(tmp_path)
    findings = evaluate_all_laws(g)
    by_pid = {
        f.pattern_id: [x.symbol for x in findings if x.pattern_id == f.pattern_id]
        for f in findings
    }

    assert "severed_cooperative_super" in by_pid
    assert "bugs.SeveredChild.prepare" in by_pid["severed_cooperative_super"]
    assert "field_shadows_parent_method" in by_pid
    assert "bugs.ShadowingService.status" in by_pid["field_shadows_parent_method"]
    assert "non_exception_except_handler" in by_pid
    assert "bugs.NotAnException" in by_pid["non_exception_except_handler"]
    assert "silent_fallback" in by_pid
    assert "bugs.NotAnException.code" in by_pid["silent_fallback"]
    assert "deferred_callback_collision" in by_pid
    assert "hidden_import" in by_pid
    # leaf_dep has no cycle -> flagged; cycle_peer imports bugs at top-level -> NOT flagged!
    assert by_pid["hidden_import"] == ["bugs.exercise->leaf_dep"]


def test_ancestor_class_attr_hook_liveness_and_emit_chain_json(
    tmp_path: Path, capsys: object
) -> None:
    """#157470: Subclasses bound to ancestor class-attribute hooks stay live, and --emit-chain outputs strict JSON."""
    import json

    from nominal_refactor_advisor.codemod_cli import run_codemod_argv
    from nominal_refactor_advisor.query import run_query_argv

    fw = tmp_path / "framework"
    fw.mkdir()
    (fw / "base_ui.py").write_text(
        "class DatasetManagerWidget:\n"
        "    dataset_viewer_window_class: type | None = None\n"
        "    def open_viewer(self) -> object:\n"
        "        assert self.dataset_viewer_window_class is not None\n"
        "        return self.dataset_viewer_window_class()\n",
        encoding="utf-8",
    )
    app = tmp_path / "app"
    app.mkdir()
    (app / "pyproject.toml").write_text(
        "[project]\nname = 'app'\nversion = '0.1.0'\n", encoding="utf-8"
    )
    (app / "widgets.py").write_text(
        "from base_ui import DatasetManagerWidget\n\n"
        "class PlateViewerWindow:\n"
        "    def render(self) -> str:\n"
        "        return 'plate'\n\n"
        "class PlateManagerWidget(DatasetManagerWidget):\n"
        "    dataset_viewer_window_class = PlateViewerWindow\n\n"
        "class TrulyUnusedWindow:\n"
        "    def stale(self) -> int:\n"
        "        return 0\n\n"
        "ENTRY = PlateManagerWidget\n",
        encoding="utf-8",
    )
    rc = run_query_argv(
        ["leverage", "--root", str(app), "--with", str(fw), "--emit-chain"]
    )
    assert rc == 0
    captured = capsys.readouterr()  # type: ignore[attr-defined]
    chain = json.loads(captured.out)
    assert isinstance(chain, list)
    flat_targets = [t for step in chain for t in step["targets"]]
    assert "widgets.TrulyUnusedWindow" in flat_targets
    assert "widgets.PlateViewerWindow" not in flat_targets

    rc_apply = run_codemod_argv(
        [
            "chain",
            "--root",
            str(app),
            "--with",
            str(fw),
            "--plan",
            captured.out,
            "--apply",
        ]
    )
    assert rc_apply == 0
    after_src = (app / "widgets.py").read_text(encoding="utf-8")
    assert "class PlateViewerWindow" in after_src
    assert "TrulyUnusedWindow" not in after_src


def test_declaration_antipattern_law_and_multi_module_elimination(
    tmp_path: Path,
) -> None:
    """Folds unary companions, detached @classmethod twins, and 1-field identity boxes; fails closed on uncollapsed splits."""
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text(
        "from pkg.core import DatasetInputFileDeclaration, GlobalConfig, GlobalConfigDeclaration\n"
        '__all__ = ["DatasetInputFileDeclaration", "GlobalConfig", "GlobalConfigDeclaration"]\n',
        encoding="utf-8",
    )
    (pkg / "core.py").write_text(
        "from abc import ABC, abstractmethod\n"
        "from dataclasses import dataclass\n\n"
        "class ConfigRegistryBase:\n"
        "    aliases: tuple[str, ...] = ()\n\n"
        "@dataclass(frozen=True)\n"
        "class GlobalConfig:\n"
        "    workers: int = 4\n\n"
        "class GlobalConfigDeclaration(ConfigRegistryBase):\n"
        "    config_type = GlobalConfig\n"
        '    aliases = ("global",)\n\n'
        "@dataclass(frozen=True)\n"
        "class LocalConfig:\n"
        "    threads: int = 2\n\n"
        "class LocalConfigDeclaration(ConfigRegistryBase):\n"
        "    config_type = LocalConfig\n"
        '    aliases = ("local",)\n\n'
        "@dataclass(frozen=True)\n"
        "class SpectrumDescriptor:\n"
        "    index: int\n\n"
        "class SpectrumDescriptorDeclaration:\n"
        '    feature_category = "Granularity"\n'
        "    @classmethod\n"
        "    def parse(cls, raw: str) -> SpectrumDescriptor:\n"
        "        return SpectrumDescriptor(int(raw))\n\n"
        "class DomainRule(ABC):\n"
        "    @abstractmethod\n"
        '    def resolve(self) -> "LabelDomain": ...\n\n'
        "@dataclass(frozen=True)\n"
        "class LabelDomain:\n"
        "    count: int\n\n"
        "@dataclass(frozen=True)\n"
        "class ExplicitLabelDomainDeclaration(DomainRule):\n"
        "    domain: LabelDomain\n"
        "    def resolve(self) -> LabelDomain:\n"
        "        return self.domain\n\n"
        "@dataclass(frozen=True)\n"
        "class DatasetInputFileDeclaration:\n"
        "    path: str\n\n"
        "@dataclass(frozen=True)\n"
        "class SplitContext:\n"
        "    body: str\n\n"
        "@dataclass(frozen=True)\n"
        "class SplitContextDeclaration:\n"
        "    version: int\n",
        encoding="utf-8",
    )
    (pkg / "consumer.py").write_text(
        "from pkg import DatasetInputFileDeclaration, GlobalConfigDeclaration\n"
        "from pkg.core import ExplicitLabelDomainDeclaration, LabelDomain, SpectrumDescriptorDeclaration\n\n"
        "def build_input(p: str) -> DatasetInputFileDeclaration:\n"
        "    d = ExplicitLabelDomainDeclaration(LabelDomain(3))\n"
        "    _ = SpectrumDescriptorDeclaration.parse('2'), GlobalConfigDeclaration, d\n"
        "    return DatasetInputFileDeclaration(path=p)\n",
        encoding="utf-8",
    )

    graph = ProgramGraph.build(tmp_path)
    before_cls_count = len(graph.declarations)
    findings = MetaSyntacticClassNameLaw().check(graph)
    symbols = {f.symbol for f in findings}
    assert {
        "GlobalConfigDeclaration",
        "LocalConfigDeclaration",
        "DatasetInputFileDeclaration",
        "SplitContextDeclaration",
    } <= symbols

    plan = EliminateMetaAffixOperation().plan(graph)
    assert plan.edits
    apply_morphism_plan_to_disk(plan)

    after_graph = ProgramGraph.build(tmp_path)
    # 4 classes genuinely deleted: GlobalConfigDeclaration, LocalConfigDeclaration, SpectrumDescriptorDeclaration, ExplicitLabelDomainDeclaration
    assert len(after_graph.declarations) == before_cls_count - 4
    core_after = (pkg / "core.py").read_text(encoding="utf-8")
    consumer_after = (pkg / "consumer.py").read_text(encoding="utf-8")
    init_after = (pkg / "__init__.py").read_text(encoding="utf-8")
    assert "class GlobalConfig(ConfigRegistryBase):" in core_after
    assert 'aliases = ("global",)' in core_after
    assert "GlobalConfigDeclaration" not in core_after
    assert "GlobalConfigDeclaration" not in init_after
    assert "SpectrumDescriptorDeclaration" not in core_after
    assert "def parse(cls, raw: str) -> SpectrumDescriptor:" in core_after
    assert "ExplicitLabelDomainDeclaration" not in core_after
    assert "class LabelDomain(DomainRule):" in core_after
    assert "d = LabelDomain(3)" in consumer_after
    assert "class DatasetInputFile:" in core_after
    # Anti-Goodhart proof: stateful uncollapsed b=2 split MUST fail closed, never renamed to SplitContextContract/Family/Binding!
    assert "class SplitContextDeclaration:" in core_after
    after_findings = MetaSyntacticClassNameLaw().check(after_graph)
    assert [f.symbol for f in after_findings] == ["SplitContextDeclaration"]


def test_rename_symbol_rewrites_function_local_import_uses(tmp_path: Path) -> None:
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "modes.py").write_text(
        "class TransportDeclaration:\n    __registry__ = {'tcp': 'ok'}\n",
        encoding="utf-8",
    )
    (pkg / "cfg.py").write_text(
        "class Mode:\n"
        "    def resolve(self) -> str:\n"
        "        from pkg.modes import TransportDeclaration\n"
        "        return TransportDeclaration.__registry__['tcp']\n",
        encoding="utf-8",
    )
    g = ProgramGraph.build(tmp_path)
    plan = EliminateMetaAffixOperation().plan(g)
    for edit in plan.edits:
        edit.path.write_text(edit.after_source, encoding="utf-8")
    cfg_after = (pkg / "cfg.py").read_text(encoding="utf-8")
    assert "TransportDeclaration" not in cfg_after
    assert "from pkg.modes import Transport" in cfg_after
    assert "return Transport.__registry__['tcp']" in cfg_after


def test_theorem_4_18_coherent_c3_mixin_precedence_vs_contradictory_inversion(
    tmp_path: Path,
) -> None:
    """Paper 1 Thm. 4.18 & §6.5: coherent C3 mixin precedence is clean; contradictory join inversions flag."""
    (tmp_path / "coherent.py").write_text(
        "class AntigravityRecord:\n"
        "    def begins_conversation(self) -> bool:\n"
        "        return False\n\n"
        "class BeginsHistory:\n"
        "    def begins_conversation(self) -> bool:\n"
        "        return True\n\n"
        "class CheckpointRecord(BeginsHistory, AntigravityRecord):\n"
        "    pass\n\n"
        "class BootRecord(BeginsHistory, AntigravityRecord):\n"
        "    pass\n\n"
        "LIVE = (CheckpointRecord, BootRecord)\n",
        encoding="utf-8",
    )
    g_coherent = ProgramGraph.build(tmp_path)
    coherent_confs = [
        f
        for f in evaluate_all_laws(g_coherent)
        if f.pattern_id == "horizontal_c3_conflict"
    ]
    assert coherent_confs == []

    (tmp_path / "inverted.py").write_text(
        "class PolicyAlpha:\n"
        "    def render_mode(self) -> str:\n"
        "        return 'alpha'\n\n"
        "class PolicyBeta:\n"
        "    def render_mode(self) -> str:\n"
        "        return 'beta'\n\n"
        "class JoinAlphaFirst(PolicyAlpha, PolicyBeta):\n"
        "    pass\n\n"
        "class JoinBetaFirst(PolicyBeta, PolicyAlpha):\n"
        "    pass\n\n"
        "LIVE_INV = (JoinAlphaFirst, JoinBetaFirst)\n",
        encoding="utf-8",
    )
    g_inv = ProgramGraph.build(tmp_path)
    inv_syms = {
        f.symbol
        for f in evaluate_all_laws(g_inv)
        if f.pattern_id == "horizontal_c3_conflict"
    }
    assert inv_syms == {
        "inverted.JoinAlphaFirst.render_mode",
        "inverted.JoinBetaFirst.render_mode",
    }


def test_prop_4_23_uninstantiated_single_consumer_interface_collapse(
    tmp_path: Path,
) -> None:
    """Paper 1 Prop. 4.23(2) & Thm. 4.8: uninstantiated 1-child base collapses & rewrites annotations/isinstance."""
    (tmp_path / "transport.py").write_text(
        "from abc import ABC, abstractmethod\n\n"
        "class AbstractTransport(ABC):\n"
        "    @abstractmethod\n"
        "    def send_packet(self, payload: str) -> str:\n"
        "        ...\n\n"
        "    def protocol_tag(self) -> str:\n"
        "        return 'zmq-v1'\n\n"
        "class ZmqTransport(AbstractTransport):\n"
        "    def send_packet(self, payload: str) -> str:\n"
        "        return f'{self.protocol_tag()}:{payload}'\n",
        encoding="utf-8",
    )
    (tmp_path / "client.py").write_text(
        "from transport import AbstractTransport, ZmqTransport\n\n"
        "def dispatch_frame(conn: AbstractTransport, msg: str) -> str:\n"
        "    assert isinstance(conn, AbstractTransport)\n"
        "    return conn.send_packet(msg)\n\n"
        "def run_smoke() -> str:\n"
        "    return dispatch_frame(ZmqTransport(), 'ping')\n",
        encoding="utf-8",
    )
    g = ProgramGraph.build(tmp_path)
    plan = CollapseHierarchyOperation().plan(g)
    assert "transport.AbstractTransport" in plan.removed_classes
    assert verify_morphism_plan(g, plan) == ()
    apply_morphism_plan_to_disk(plan)

    after_transport = (tmp_path / "transport.py").read_text(encoding="utf-8")
    after_client = (tmp_path / "client.py").read_text(encoding="utf-8")
    assert "class AbstractTransport" not in after_transport
    assert "def protocol_tag" in after_transport
    assert "def dispatch_frame(conn: ZmqTransport, msg: str) -> str:" in after_client
    assert "isinstance(conn, ZmqTransport)" in after_client


def test_tosem_paper1_cargo_cult_triad_param_bag_hoist_and_getter_laws(
    tmp_path: Path,
) -> None:
    """Paper 1 §6.2, Fig. 4(b), Prop. 4.22, Thm. 4.14 & §6.7 laws + StripCargoCult & HoistRestated morphisms."""
    (tmp_path / "slop_zoo.py").write_text(
        "from abc import ABC, abstractmethod\n"
        "from dataclasses import dataclass\n"
        "from metaclass_registry.declared_family import DeclaredFamily\n\n"
        "class ZeroChildAffixFamily(DeclaredFamily, affix='EmptyPlugin'):\n"
        "    label: str = 'lone'\n\n"
        "class UnusedSingleFamily(DeclaredFamily):\n"
        "    def adapt_label(self, s: str) -> str:\n"
        "        return s.upper()\n\n"
        "class SoleConcreteAdapter(UnusedSingleFamily):\n"
        "    def format_item(self, s: str) -> str:\n"
        "        return self.adapt_label(s) + '!'\n\n"
        "class CliParserText(ABC):\n"
        "    @abstractmethod\n"
        "    def is_present(self) -> bool:\n"
        "        ...\n\n"
        "@dataclass(frozen=True)\n"
        "class GivenCliParserText(CliParserText):\n"
        "    text: str\n"
        "    def is_present(self) -> bool:\n"
        "        return True\n\n"
        "@dataclass(frozen=True)\n"
        "class NoCliParserText(CliParserText):\n"
        "    def is_present(self) -> bool:\n"
        "        return False\n\n"
        "class BehavioralPass(ABC):\n"
        "    @abstractmethod\n"
        "    def transform(self, nums: list[int]) -> list[int]:\n"
        "        ...\n\n"
        "class PositiveFilterPass(BehavioralPass):\n"
        "    def transform(self, nums: list[int]) -> list[int]:\n"
        "        kept = [x for x in nums if x > 0]\n"
        "        return sorted(kept)\n\n"
        "class DoublingPass(BehavioralPass):\n"
        "    def transform(self, nums: list[int]) -> list[int]:\n"
        "        scaled = [x * 2 for x in nums]\n"
        "        return list(reversed(scaled))\n\n"
        "@dataclass(frozen=True)\n"
        "class _LocalRenderBag:\n"
        "    host: str\n"
        "    port: int\n"
        "    retries: int\n"
        "    timeout_s: float\n\n"
        "@dataclass(frozen=True)\n"
        "class WireEvent:\n"
        "    pass\n\n"
        "@dataclass(frozen=True)\n"
        "class StartedEvent(WireEvent):\n"
        "    trace_id: str\n"
        "    epoch_ms: int\n"
        "    worker_name: str\n\n"
        "@dataclass(frozen=True)\n"
        "class FinishedEvent(WireEvent):\n"
        "    trace_id: str\n"
        "    epoch_ms: int\n"
        "    exit_code: int\n\n"
        "class JavaCounterBox:\n"
        "    def __init__(self, limit: int) -> None:\n"
        "        self._limit = limit\n\n"
        "    def get_limit(self) -> int:\n"
        "        return self._limit\n\n"
        "    def set_limit(self, val: int) -> None:\n"
        "        self._limit = val\n\n"
        "    def __enter__(self) -> 'JavaCounterBox':\n"
        "        return self\n\n"
        "def _consume_bag(b: _LocalRenderBag) -> str:\n"
        "    return f'{b.host}:{b.port}:{b.retries}:{b.timeout_s}'\n\n"
        "def run_zoo() -> str:\n"
        "    bag = _LocalRenderBag('127.0.0.1', 8080, 3, 1.5)\n"
        "    ad = SoleConcreteAdapter().format_item('hi')\n"
        "    tri = (GivenCliParserText('x').is_present(), NoCliParserText().is_present())\n"
        "    beh = (PositiveFilterPass().transform([-1, 3]), DoublingPass().transform([2, 4]))\n"
        "    ev = (StartedEvent('t1', 10, 'w'), FinishedEvent('t2', 20, 0))\n"
        "    box = JavaCounterBox(5)\n"
        "    zc = ZeroChildAffixFamily.label\n"
        "    return f'{_consume_bag(bag)}:{ad}:{zc}:{tri}:{beh}:{ev}:{box.get_limit()}'\n",
        encoding="utf-8",
    )
    g = ProgramGraph.build(tmp_path)
    findings = evaluate_all_laws(g)
    by_pid: dict[str, set[str]] = {}
    for f in findings:
        by_pid.setdefault(f.pattern_id, set()).add(f.symbol)

    assert "slop_zoo.ZeroChildAffixFamily" in by_pid.get(
        "cargo_cult_declared_family", set()
    )
    assert "slop_zoo.UnusedSingleFamily" in by_pid.get(
        "single_consumer_hierarchy", set()
    )
    assert "slop_zoo.CliParserText" in by_pid.get("binary_nominalization_triad", set())
    assert "slop_zoo.BehavioralPass" not in by_pid.get(
        "binary_nominalization_triad", set()
    )
    assert "slop_zoo._LocalRenderBag" in by_pid.get("intra_module_parameter_bag", set())
    assert "slop_zoo.WireEvent" in by_pid.get("restated_variant_payload", set())
    assert {
        "slop_zoo.JavaCounterBox.get_limit",
        "slop_zoo.JavaCounterBox.set_limit",
    } <= by_pid.get("java_getter_setter_slop", set())
    assert "slop_zoo.JavaCounterBox.__enter__" in by_pid.get(
        "half_override_paired_contract", set()
    )

    strip_plan = StripCargoCultRegistryOperation().plan(g)
    assert len(strip_plan.edits) == 1
    hoist_plan = HoistRestatedPayloadOperation().plan(g)
    assert len(hoist_plan.edits) == 1

    fix_plan = ChainFixpointOperation().plan_fixpoint(g, max_rounds=3)
    assert "slop_zoo.UnusedSingleFamily" in fix_plan.removed_classes
    apply_morphism_plan_to_disk(fix_plan)

    after_txt = (tmp_path / "slop_zoo.py").read_text(encoding="utf-8")
    assert "class UnusedSingleFamily" not in after_txt
    assert "class WireEvent:\n    trace_id: str\n    epoch_ms: int" in after_txt


def test_generic_hierarchy_collapse_preserves_and_substitutes_typevars_158670(
    tmp_path: Path,
) -> None:
    """#158670: collapsing Generic[T] parent into Concrete(Parent[int]) substitutes int; open Generic[U] keeps Generic[U]."""
    (tmp_path / "generics.py").write_text(
        "from typing import Generic, TypeVar\n\n"
        "T = TypeVar('T')\n"
        "U = TypeVar('U')\n\n"
        "class BoxParent(Generic[T]):\n"
        "    def wrap_item(self, val: T) -> list[T]:\n"
        "        return [val]\n\n"
        "class IntBox(BoxParent[int]):\n"
        "    def double_first(self, val: int) -> int:\n"
        "        return self.wrap_item(val)[0] * 2\n\n"
        "class OpenParent(Generic[U]):\n"
        "    def identity_item(self, x: U) -> U:\n"
        "        return x\n\n"
        "class OpenChild(OpenParent[U]):\n"
        "    def pair_item(self, x: U) -> tuple[U, U]:\n"
        "        return (self.identity_item(x), x)\n\n"
        "LIVE = (IntBox, OpenChild)\n",
        encoding="utf-8",
    )
    g = ProgramGraph.build(tmp_path)
    plan = CollapseHierarchyOperation().plan(g)
    assert set(plan.removed_classes) == {"generics.BoxParent", "generics.OpenParent"}
    apply_morphism_plan_to_disk(plan)
    after = (tmp_path / "generics.py").read_text(encoding="utf-8")
    assert "def wrap_item(self, val: int) -> list[int]:" in after
    assert "class OpenChild(Generic[U]):" in after
    ns: dict[str, object] = {}
    exec(compile(after, "generics.py", "exec"), ns)  # noqa: S102
    assert ns["IntBox"]().double_first(7) == 14  # type: ignore[operator]
    assert ns["OpenChild"]().pair_item("ok") == ("ok", "ok")  # type: ignore[operator]


def test_restored_interactive_codemods_and_query_verbs_155649(tmp_path: Path) -> None:
    """Verify replace-pattern, #155649-safe promote-local-imports, rename-param, add-param, chain --plan, and 5 query verbs."""
    (tmp_path / "dep_mod.py").write_text(
        "class Payload:\n    def __init__(self, x: int) -> None:\n        self.x = x\n\n"
        "def make_payload(seed: int) -> Payload:\n    return Payload(seed)\n",
        encoding="utf-8",
    )
    (tmp_path / "app_mod.py").write_text(
        "from typing import TYPE_CHECKING\n\n"
        "if TYPE_CHECKING:\n"
        "    from dep_mod import Payload\n\n"
        "def compute(old_arg: int) -> 'Payload':\n"
        "    from dep_mod import make_payload\n"
        "    val = getattr(make_payload(old_arg), 'x')\n"
        "    return make_payload(val)\n\n"
        "def caller() -> int:\n"
        "    return compute(old_arg=5).x\n",
        encoding="utf-8",
    )
    g1 = ProgramGraph.build(tmp_path)

    # 1. Verify all 5 restored query verbs
    calls_out = execute_query("calls", ("compute",), root=tmp_path).text
    assert "make_payload" in calls_out
    deps_out = execute_query("deps", ("app_mod",), root=tmp_path).text
    assert "dep_mod" in deps_out
    prod_out = execute_query("producers", ("Payload",), root=tmp_path).text
    assert "make_payload" in prod_out
    aff_out = execute_query("affected", ("make_payload",), root=tmp_path).text
    assert "app_mod.py" in aff_out
    fk_out = execute_query("family-keys", (), root=tmp_path).text
    assert "Registered Nominal Families" in fk_out
    fk_nra = execute_query(
        "family-keys", ("QueryVerb",), root=REPO_ROOT / "nominal_refactor_advisor"
    ).text
    assert "CallsQueryVerb" in fk_nra

    # 2. #155649-safe promote-local-imports prunes emptied `if TYPE_CHECKING:` without IndentationError
    p_prom = PromoteLocalImportsOperation().plan(g1)
    assert len(p_prom.edits) == 1
    apply_morphism_plan_to_disk(p_prom)
    after_prom = (tmp_path / "app_mod.py").read_text(encoding="utf-8")
    assert "if TYPE_CHECKING:" not in after_prom
    top_imports = after_prom.split("def compute", 1)[0]
    assert "from dep_mod import" in top_imports
    assert "Payload" in top_imports and "make_payload" in top_imports
    ast.parse(after_prom)

    # 3. replace-pattern AST unification
    g2 = ProgramGraph.build(tmp_path)
    p_rep = ReplacePatternOperation().plan(g2, ["getattr($X, 'x')", "$X.x"])
    assert len(p_rep.edits) == 1
    apply_morphism_plan_to_disk(p_rep)
    assert "make_payload(old_arg).x" in (tmp_path / "app_mod.py").read_text(
        encoding="utf-8"
    )

    # 4. rename-param & add-param
    g3 = ProgramGraph.build(tmp_path)
    p_ren = RenameParamOperation().plan(g3, ["compute", "old_arg", "new_arg"])
    apply_morphism_plan_to_disk(p_ren)
    g4 = ProgramGraph.build(tmp_path)
    p_add = AddParamOperation().plan(g4, ["compute", "scale: int", "1"])
    apply_morphism_plan_to_disk(p_add)
    final_app = (tmp_path / "app_mod.py").read_text(encoding="utf-8")
    assert (
        "def compute(new_arg: int, scale: int=1)" in final_app
        or "def compute(new_arg: int, scale: int = 1)" in final_app
    )
    assert "compute(new_arg=5)" in final_app

    # 5. chain --plan executes structured JSON step recipe
    plan_file = tmp_path / "plan.json"
    plan_file.write_text(
        json.dumps([{"verb": "rename-param", "args": ["compute", "scale", "factor"]}]),
        encoding="utf-8",
    )
    g5 = ProgramGraph.build(tmp_path)
    p_chain = ChainFixpointOperation().plan(g5, ["--plan", str(plan_file)])
    assert len(p_chain.edits) == 1


def test_agent_hook_pretooluse_protocol_and_install(tmp_path: Path) -> None:
    """Verify Claude Code PreToolUse JSON protocol on Read/Edit/Grep/Bash and settings.json install."""
    py_file = tmp_path / "bad_mod.py"
    py_file.write_text("class DeadOrphan:\n    pass\n", encoding="utf-8")
    mem = tmp_path / "session_mem.txt"
    mem.write_text("", encoding="utf-8")

    raw_read = answer_hook_payload(
        {
            "tool_name": "Read",
            "tool_input": {"file_path": str(py_file)},
            "cwd": str(tmp_path),
        },
        mem,
    )
    assert raw_read != ""
    assert (
        "file-context"
        in json.loads(raw_read)["hookSpecificOutput"]["additionalContext"]
    )
    assert (
        answer_hook_payload(
            {
                "tool_name": "Read",
                "tool_input": {"file_path": str(py_file)},
                "cwd": str(tmp_path),
            },
            mem,
        )
        == ""
    )

    raw_edit = answer_hook_payload(
        {
            "tool_name": "Edit",
            "tool_input": {"file_path": str(py_file)},
            "cwd": str(tmp_path),
        },
        mem,
    )
    assert "codemod" in json.loads(raw_edit)["hookSpecificOutput"]["additionalContext"]

    raw_grep = answer_hook_payload(
        {
            "tool_name": "Grep",
            "tool_input": {"pattern": "class DeadOrphan"},
            "cwd": str(tmp_path),
        },
        mem,
    )
    assert (
        "nra query mro"
        in json.loads(raw_grep)["hookSpecificOutput"]["additionalContext"]
    )

    raw_bash = answer_hook_payload(
        {
            "tool_name": "Bash",
            "tool_input": {"command": "rg live_fn"},
            "cwd": str(tmp_path),
        },
        mem,
    )
    assert (
        "nra query symbol"
        in json.loads(raw_bash)["hookSpecificOutput"]["additionalContext"]
    )

    settings_file = tmp_path / "settings.json"
    rc = hook_main(["install", "--settings", str(settings_file)])
    assert rc == 0
    installed = json.loads(settings_file.read_text(encoding="utf-8"))
    assert "PreToolUse" in installed["hooks"]


def test_mcp_server_legacy_and_batch_wire_compatibility(tmp_path: Path) -> None:
    """Verify legacy nra-main MCP wire arguments: target, batch queries, source, args, diff, pattern_classes."""
    (tmp_path / "mod.py").write_text(
        "class SampleNode:\n    def ping(self) -> str:\n        return 'pong'\n",
        encoding="utf-8",
    )
    single_q = _handle_rpc_method(
        "tools/call",
        {
            "name": "nra_query",
            "arguments": {
                "root": str(tmp_path),
                "verb": "symbol",
                "target": "SampleNode",
                "source": True,
            },
        },
    )
    assert single_q["isError"] is False  # type: ignore[index]
    assert "def ping" in single_q["content"][0]["text"]  # type: ignore[index]

    batch_q = _handle_rpc_method(
        "tools/call",
        {
            "name": "nra_query",
            "arguments": {
                "root": str(tmp_path),
                "queries": [
                    {"verb": "mro", "target": "SampleNode"},
                    {"verb": "owners", "targets": ["ping"]},
                ],
            },
        },
    )
    assert batch_q["isError"] is False  # type: ignore[index]
    assert "SampleNode" in batch_q["content"][0]["text"]  # type: ignore[index]

    scan_q = _handle_rpc_method(
        "tools/call",
        {
            "name": "nra_check",
            "arguments": {
                "roots": [str(tmp_path)],
                "pattern_classes": ["dead_class"],
                "frontier": True,
            },
        },
    )
    assert scan_q["isError"] is False  # type: ignore[index]
    assert "dead_class" in scan_q["content"][0]["text"]  # type: ignore[index]


def test_cli_class_filters_expect_zero_compression_gate_and_verify_worktree(
    tmp_path: Path,
) -> None:
    """Verify --class, --expect-zero, --class-complete, --require-compression, and nra verify detached worktree."""
    repo = tmp_path / "mini_repo"
    pkg = repo / "pkg"
    tests_d = repo / "tests"
    pkg.mkdir(parents=True)
    tests_d.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "core.py").write_text(
        "class UnusedHelper:\n    pass\n\ndef add_one(x: int) -> int:\n    return x + 1\n",
        encoding="utf-8",
    )
    (tests_d / "test_core.py").write_text(
        "from pkg.core import add_one\n\ndef test_add_one() -> None:\n    assert add_one(2) == 3\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(
        ["git", "config", "user.email", "ci@example.com"], cwd=repo, check=True
    )
    subprocess.run(["git", "config", "user.name", "CI"], cwd=repo, check=True)
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "base"], cwd=repo, check=True)

    # 1. --expect-zero fails when dead_class exists
    assert (
        cli_main([str(pkg), "--class", "dead_class", "--expect-zero", "--quiet"]) == 1
    )

    # 2. --diff-base HEAD --require-compression fails when 0 delta
    assert (
        cli_main([str(repo), "--diff-base", "HEAD", "--require-compression", "--quiet"])
        == 1
    )
    assert (
        cli_main(
            [str(repo), "--diff-base", "HEAD", "--allow-zero-compression", "--quiet"]
        )
        == 0
    )

    # 3. Delete UnusedHelper on working tree -> compression passes & nra verify proves equivalence against HEAD!
    (pkg / "core.py").write_text(
        "def add_one(x: int) -> int:\n    return x + 1\n",
        encoding="utf-8",
    )
    assert (
        cli_main(
            [
                str(repo),
                "--diff-base",
                "HEAD",
                "--class-complete",
                "dead_class",
                "--require-compression",
                "--quiet",
            ]
        )
        == 0
    )
    ver_rc = run_verify_argv(
        ["--root", str(repo), "--diff-base", "HEAD", "tests/test_core.py::test_add_one"]
    )
    assert ver_rc == 0


def test_eliminate_meta_affix_hoists_forward_same_module_base_or_fails_closed(
    tmp_path: Path,
) -> None:
    """Verify #159812: splicing a later same-module parent base hoists it above target or fails closed on eager cycle."""
    import importlib.util
    import sys

    from nominal_refactor_advisor.morphisms import (
        EliminateMetaAffixOperation,
        apply_morphism_plan_to_disk,
    )

    # Case 1: Acyclic same-module base declared below target (arraypipe ExplicitObjectLabelDomainDeclaration repro)
    case1 = tmp_path / "case1"
    case1.mkdir()
    mod1 = case1 / "domains.py"
    mod1.write_text(
        "from __future__ import annotations\n"
        "from dataclasses import dataclass\n"
        "from typing import ClassVar\n\n"
        "@dataclass(frozen=True)\n"
        "class ObjectLabelDomain:\n"
        "    key: str\n\n"
        "class ObjectLabelDomainDeclaration:\n"
        "    registry_kind: ClassVar[str] = 'domain'\n\n"
        "@dataclass(frozen=True)\n"
        "class ExplicitObjectLabelDomainDeclaration(ObjectLabelDomainDeclaration):\n"
        "    domain: ObjectLabelDomain\n\n"
        "    def resolve_domain(self) -> ObjectLabelDomain:\n"
        "        return self.domain\n",
        encoding="utf-8",
    )
    g1 = ProgramGraph.build(case1)
    plan1 = EliminateMetaAffixOperation().plan(g1, [])
    assert len(plan1.edits) == 1
    apply_morphism_plan_to_disk(plan1)
    after1 = mod1.read_text(encoding="utf-8")
    assert "ExplicitObjectLabelDomainDeclaration" not in after1
    assert after1.index("class ObjectLabelDomainDeclaration") < after1.index(
        "class ObjectLabelDomain("
    )
    spec1 = importlib.util.spec_from_file_location("case1_domains", mod1)
    assert spec1 is not None and spec1.loader is not None
    loaded1 = importlib.util.module_from_spec(spec1)
    sys.modules["case1_domains"] = loaded1
    try:
        spec1.loader.exec_module(loaded1)
        dom_cls = loaded1.ObjectLabelDomain
        inst = dom_cls("cell")
        assert inst.resolve_domain() == inst
    finally:
        sys.modules.pop("case1_domains", None)

    # Case 2: Eager runtime dependency from later parent onto earlier target -> fail-closed (no NameError!)
    case2 = tmp_path / "case2"
    case2.mkdir()
    mod2 = case2 / "cyclic_domains.py"
    mod2.write_text(
        "from __future__ import annotations\n"
        "from dataclasses import dataclass\n\n"
        "@dataclass(frozen=True)\n"
        "class TargetDomain:\n"
        "    key: str\n\n"
        "class TargetDomainDeclaration:\n"
        "    FALLBACK = TargetDomain('default')\n\n"
        "class ExplicitTargetDomainDeclaration(TargetDomainDeclaration):\n"
        "    target_cls = TargetDomain\n",
        encoding="utf-8",
    )
    g2 = ProgramGraph.build(case2)
    plan2 = EliminateMetaAffixOperation().plan(g2, [])
    if plan2.edits:
        apply_morphism_plan_to_disk(plan2)
    spec2 = importlib.util.spec_from_file_location("case2_cyclic_domains", mod2)
    assert spec2 is not None and spec2.loader is not None
    loaded2 = importlib.util.module_from_spec(spec2)
    sys.modules["case2_cyclic_domains"] = loaded2
    try:
        spec2.loader.exec_module(loaded2)
    finally:
        sys.modules.pop("case2_cyclic_domains", None)


def test_horizontal_c3_conflict_attributes_join_origins_and_minority_inverters(
    tmp_path: Path,
) -> None:
    """Verify HorizontalC3ConflictLaw flags minority inverted join origins without spamming majority descendants."""
    from nominal_refactor_advisor.laws import HorizontalC3ConflictLaw

    (tmp_path / "c3_joins.py").write_text(
        "class GuardMixin:\n"
        "    def guards(self) -> tuple[str, ...]:\n"
        "        return ('no_update',)\n\n"
        "class BaseTable:\n"
        "    def guards(self) -> tuple[str, ...]:\n"
        "        return ()\n\n"
        "class SafeTableA(GuardMixin, BaseTable):\n"
        "    pass\n\n"
        "class SafeTableB(GuardMixin, BaseTable):\n"
        "    pass\n\n"
        "class SafeLeaf1(SafeTableA):\n"
        "    pass\n\n"
        "class SafeLeaf2(SafeTableB):\n"
        "    pass\n\n"
        "class BrokenTable(BaseTable, GuardMixin):\n"
        "    pass\n\n"
        "class BrokenLeaf(BrokenTable):\n"
        "    pass\n",
        encoding="utf-8",
    )
    g = ProgramGraph.build(tmp_path)
    findings = HorizontalC3ConflictLaw().check(g)
    assert [f.symbol for f in findings] == ["c3_joins.BrokenTable.guards"]
