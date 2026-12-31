"""End-to-end verification of NominalRefactorAdvisor TOSEM Paper 1 Rung-5 Clean Core."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from nominal_refactor_advisor import (
    ChainFixpointOperation,
    CollapseHierarchyOperation,
    DeclarationNormalizeOperation,
    MoveModuleOperation,
    MovePackageOperation,
    MoveSymbolOperation,
    PolymorphicDescentOperation,
    ProgramGraph,
    QuotientMergeOperation,
    RenameMemberOperation,
    RenameSymbolOperation,
    analyze_path,
    apply_morphism_plan_to_disk,
    evaluate_all_laws,
    verify_morphism_plan,
)
from nominal_refactor_advisor.mcp_server import _handle_rpc_method
from nominal_refactor_advisor.query import execute_query

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_self_host_class_budget_and_zero_findings() -> None:
    """Clean Core stays well under 150 classes (from 4,721) with 0 self-scan findings."""
    pkg_dir = REPO_ROOT / "nominal_refactor_advisor"
    py_files = sorted(pkg_dir.rglob("*.py"))
    class_count = 0
    total_loc = 0
    for fp in py_files:
        src = fp.read_text(encoding="utf-8")
        total_loc += len(src.splitlines())
        tree = ast.parse(src)
        class_count += sum(isinstance(n, ast.ClassDef) for n in ast.walk(tree))

    assert class_count < 150, (
        f"Expected < 150 classes in Clean Core, found {class_count}"
    )
    assert total_loc < 10000, f"Expected < 10,000 LOC in Clean Core, found {total_loc}"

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
        "    pass\n",
        encoding="utf-8",
    )
    graph = ProgramGraph.build(tmp_path)
    assert graph.has_nominal_identity_obligation("errors.ModeError") is True
    plan = QuotientMergeOperation().plan(graph)
    assert "errors.ModeError" not in plan.removed_classes


def test_quotient_merge_and_dynamic_dead_class_pruning_thm_4_8(tmp_path: Path) -> None:
    """Theorem 4.8: explicit AND dynamic declare_* duplicates/dead classes collapse while registered stay."""
    (tmp_path / "models.py").write_text(
        "from dataclasses import dataclass\n"
        "from metaclass_registry.declared_family import DeclaredFamily\n\n"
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
        "    pass\n\n"
        "class ConcretePlugin(RegisteredRoot):\n"
        "    pass\n\n"
        "def build_pair() -> tuple[CanonicalPoint, DuplicatePoint, LiveDyn]:\n"
        "    return (CanonicalPoint(1, 2), DuplicatePoint(3, 4), LiveDyn())\n",
        encoding="utf-8",
    )
    graph = ProgramGraph.build(tmp_path)
    plan = QuotientMergeOperation().plan(graph)
    assert verify_morphism_plan(graph, plan) == ()
    assert "models.DuplicatePoint" in plan.removed_classes
    assert "models.UnusedOrphan" in plan.removed_classes
    assert "models.DeadDyn" in plan.removed_classes
    assert "models.BatchDeadDyn" in plan.removed_classes
    assert "models.ConcretePlugin" not in plan.removed_classes
    assert "models.LiveDyn" not in plan.removed_classes

    apply_morphism_plan_to_disk(plan)
    after_txt = (tmp_path / "models.py").read_text(encoding="utf-8")
    assert "class DuplicatePoint" not in after_txt
    assert "class UnusedOrphan" not in after_txt
    assert "DeadDyn" not in after_txt
    assert "BatchDeadDyn" not in after_txt
    assert (
        "LiveDyn, = declare_members(" in after_txt
        or "(LiveDyn,) = declare_members(" in after_txt
    )
    assert "class ConcretePlugin(RegisteredRoot):" in after_txt
    assert "CanonicalPoint(3, 4)" in after_txt


def test_collapse_hierarchy_c3_diamond_left_shadowing_1837(tmp_path: Path) -> None:
    """#1837: Diamond C3 deferral keeps middle mixin's concrete override when folding into sole child."""
    (tmp_path / "diamond.py").write_text(
        "class ThreadStatus:\n"
        "    def require_publication(self) -> str:\n"
        "        return 'base'\n\n"
        "class LeftBranch(ThreadStatus):\n"
        "    pass\n\n"
        "class PublishingPresence:\n"
        "    def require_publication(self) -> str:\n"
        "        return 'published'\n\n"
        "class RightBranch(ThreadStatus):\n"
        "    pass\n\n"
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
    # ServiceThreadStatus MUST retain PublishingPresence.require_publication rather than dropping it!
    ns: dict[str, object] = {}
    exec(compile(after_txt, "diamond.py", "exec"), ns)  # noqa: S102
    svc_cls = ns["ServiceThreadStatus"]
    assert isinstance(svc_cls, type)
    assert svc_cls().require_publication() == "published"  # type: ignore[attr-defined]


def test_semantic_mirror_and_stale_member_laws(tmp_path: Path) -> None:
    """Verify SemanticMirrorCarrierLaw (>=4 mirrored fields) and StaleMemberReadLaw."""
    (tmp_path / "carriers.py").write_text(
        "from dataclasses import dataclass\n\n"
        "@dataclass(frozen=True)\n"
        "class DomainOrder:\n"
        "    order_id: str\n"
        "    customer_id: str\n"
        "    total_cents: int\n"
        "    currency: str\n"
        "    priority: int = 1\n\n"
        "@dataclass(frozen=True)\n"
        "class WireOrderDto:\n"
        "    order_id: str\n"
        "    customer_id: str\n"
        "    total_cents: int\n"
        "    currency: str\n"
        "    wire_version: int = 2\n\n"
        "def read_broken(order: DomainOrder) -> str:\n"
        "    return order.non_existent_legacy_field\n",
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

    # 1. Stat-keyed persistent disk cache test
    g_cold = ProgramGraph.build(lib_repo, cache_dir=cache_dir)
    assert g_cold.cache_misses >= 1
    from nominal_refactor_advisor.graph import program_graph as pg_mod

    pg_mod._PARSED_MODULE_CACHE.clear()
    g_warm = ProgramGraph.build(lib_repo, cache_dir=cache_dir)
    assert g_warm.cache_hits >= 1
    assert g_warm.cache_misses == 0

    # 2. MoveSymbolOperation across modules with private helper closure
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

    # 3. RenameMemberOperation across repos
    g_mem = ProgramGraph.build(lib_repo, sibling_roots=[app_repo], mutate_siblings=True)
    rm_plan = RenameMemberOperation().plan(g_mem, ["Widget", "old_val", "score"])
    apply_morphism_plan_to_disk(rm_plan)
    assert "w = Widget(score=9)" in (app_repo / "app" / "main.py").read_text(
        encoding="utf-8"
    )
    assert "w.score" in (app_repo / "app" / "main.py").read_text(encoding="utf-8")

    # 4. RenameSymbolOperation across repos
    g_ren = ProgramGraph.build(lib_repo, sibling_roots=[app_repo], mutate_siblings=True)
    rs_plan = RenameSymbolOperation().plan(g_ren, ["Widget", "RenamedWidget"])
    apply_morphism_plan_to_disk(rs_plan)
    assert "from pkg.sub.widget_mod import RenamedWidget" in (
        app_repo / "app" / "main.py"
    ).read_text(encoding="utf-8")

    # 5. MovePackageOperation across repos (--mutate-siblings)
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
    bundles = graph.compute_biclique_bundles()
    assert len(bundles) == 2
    assert any(b.is_crossing_product and b.d_down >= 1 for b in bundles)

    plan = ChainFixpointOperation().plan_fixpoint(graph, max_rounds=4)
    assert len(plan.added_classes) == 2
    apply_morphism_plan_to_disk(plan)

    after_graph = ProgramGraph.build(tmp_path)
    assert after_graph.compute_biclique_bundles() == ()
    assert all(not m.forwarding_methods for m in after_graph.modules)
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
    norm_plan = DeclarationNormalizeOperation().plan(g1)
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
