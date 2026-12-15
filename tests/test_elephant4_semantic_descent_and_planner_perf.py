from __future__ import annotations

from pathlib import Path

from nominal_refactor_advisor.ast_tools import parse_python_module_roots
from nominal_refactor_advisor.models import PatternId, RefactorFinding, SourceLocation
from nominal_refactor_advisor.planner import SubsystemNameProjection, build_refactor_plans
from nominal_refactor_advisor.semantic_descent import (
    SemanticDescentGraphCache,
    SemanticDescentGraphCacheIdentity,
    build_semantic_descent_graph,
)


def test_semantic_descent_cache_excludes_ast_class_index_and_overlays_identically(
    tmp_path: Path,
) -> None:
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    mod_a = pkg / "a.py"
    mod_b = pkg / "b.py"
    mod_a.write_text(
        "class Base:\n"
        "    kind = 'base'\n\n"
        "class Alpha(Base):\n"
        "    kind = 'alpha'\n",
        encoding="utf-8",
    )
    mod_b.write_text(
        "from pkg.a import Base\n\n"
        "class Beta(Base):\n"
        "    kind = 'beta'\n\n"
        "LABELS = {'alpha': 'Alpha', 'beta': 'Beta'}\n",
        encoding="utf-8",
    )

    cache_dir = tmp_path / "sd_cache"
    cache = SemanticDescentGraphCache(cache_dir)
    roots = (tmp_path,)

    modules_v1 = parse_python_module_roots(roots)
    graph_v1 = build_semantic_descent_graph(modules_v1, use_cache=False)
    assert graph_v1.supports_incremental_overlay is True

    identity_v1 = SemanticDescentGraphCacheIdentity.from_modules(modules_v1, roots=roots)
    cache.store(identity_v1, graph_v1)

    pickle_files = [p for p in cache_dir.glob("*.pickle") if not p.name.startswith("latest-")]
    assert len(pickle_files) == 1
    raw_bytes = pickle_files[0].read_bytes()
    assert b"ClassFamilyIndex" not in raw_bytes
    assert b"ClassDef" not in raw_bytes

    loaded_v1 = cache.load(identity_v1).graph
    assert loaded_v1 is not None
    assert loaded_v1.supports_incremental_overlay is True

    mod_b.write_text(
        "from pkg.a import Base\n\n"
        "class Beta(Base):\n"
        "    kind = 'beta'\n\n"
        "class Gamma(Base):\n"
        "    kind = 'gamma'\n\n"
        "LABELS = {'alpha': 'Alpha', 'beta': 'Beta', 'gamma': 'Gamma'}\n",
        encoding="utf-8",
    )
    modules_v2 = parse_python_module_roots(roots)
    changed = tuple(m for m in modules_v2 if Path(m.file_path).resolve() == mod_b.resolve())
    overlaid = loaded_v1.overlay_if_supported(tuple(modules_v2), changed)
    fresh_v2 = build_semantic_descent_graph(modules_v2, use_cache=False)

    assert overlaid is not None
    assert overlaid.authorities == fresh_v2.authorities
    assert overlaid.facts == fresh_v2.facts
    assert overlaid.projections == fresh_v2.projections
    assert overlaid.relations == fresh_v2.relations


def test_planner_subsystem_projection_deduplicates_paths(tmp_path: Path) -> None:
    sub = tmp_path / "pkg" / "sub"
    sub.mkdir(parents=True)
    f1 = sub / "one.py"
    f2 = sub / "two.py"
    f1.write_text("x = 1\n", encoding="utf-8")
    f2.write_text("y = 2\n", encoding="utf-8")

    finding = RefactorFinding(
        detector_id="dummy_detector",
        summary="summary",
        evidence=(
            SourceLocation(file_path=str(f1), line=1, symbol="one"),
            SourceLocation(file_path=str(f1), line=1, symbol="one"),
            SourceLocation(file_path=str(f2), line=1, symbol="two"),
        ),
        pattern_id=PatternId.MISSING_MIXIN,
        title="Dummy finding",
        why="why",
        capability_gap="gap",
        relation_context="ctx",
    )
    proj = SubsystemNameProjection((finding,), tmp_path)
    assert proj.name() == str(Path("pkg") / "sub")
    plans = build_refactor_plans([finding], tmp_path)
    assert len(plans) == 1
    assert plans[0].subsystem == str(Path("pkg") / "sub")
