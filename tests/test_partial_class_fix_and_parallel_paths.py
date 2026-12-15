from __future__ import annotations

from pathlib import Path

from nominal_refactor_advisor.ast_tools import parse_python_modules
from nominal_refactor_advisor.class_index import CompactClassFamilyIndex
from nominal_refactor_advisor.codemod_import_graph import SourceModuleImportGraph
from nominal_refactor_advisor.models import (
    ConfidenceLevel,
    FindingMetrics,
    PatternId,
    RefactorFinding,
    SourceLocation,
)
from nominal_refactor_advisor.query_index import RepositoryQueryIndex
from nominal_refactor_advisor.query_verbs.analysis import _find_parallel_method_contracts
from nominal_refactor_advisor.subgraph_leverage import partition_partial_class_survivors


def _mk_finding(
    detector_id: str,
    file_path: str,
    symbol: str,
    *,
    line: int = 10,
    relation_context: str = "",
) -> RefactorFinding:
    return RefactorFinding(
        detector_id=detector_id,
        pattern_id=next(iter(PatternId)),
        title=f"{detector_id} on {symbol}",
        summary="summary",
        why="why",
        relation_context=relation_context,
        capability_gap="gap",
        confidence=ConfidenceLevel.HIGH,
        evidence=(SourceLocation(file_path, line, symbol),),
        metrics=FindingMetrics(),
    )


def test_partial_class_survivors_skips_advisory_leads_and_disjoint_classes_with_boilerplate_context(
    tmp_path: Path,
) -> None:
    files = {
        "pkg/store.py": "class RowDocumentStore:\n    pass\n",
        "pkg/virtual_scroll.py": (
            "class VirtualRowCanvas:\n    pass\n"
            "class LiveTurnHistoryHost:\n    pass\n"
            "def long_check(a, b, c):\n    return a and b and c\n"
        ),
    }
    for rel, src in files.items():
        full = tmp_path / rel
        full.parent.mkdir(parents=True, exist_ok=True)
        full.write_text(src, encoding="utf-8")
    mods = parse_python_modules(tmp_path)

    boilerplate_mixin_ctx = "a single-consumer mixin class with only one concrete subclass"
    boilerplate_lead_ctx = "a long compound boolean condition that can be factored into helper predicates"

    gone = (
        _mk_finding(
            "single_consumer_mixin",
            "pkg/store.py",
            "RowDocumentStore",
            relation_context=boilerplate_mixin_ctx,
        ),
        _mk_finding(
            "long_condition_factoring_lead",
            "pkg/store.py",
            "RowDocumentStore.check",
            relation_context=boilerplate_lead_ctx,
        ),
    )
    unchanged = (
        _mk_finding(
            "single_consumer_mixin",
            "pkg/virtual_scroll.py",
            "VirtualRowCanvas",
            line=1,
            relation_context=boilerplate_mixin_ctx,
        ),
        _mk_finding(
            "single_consumer_mixin",
            "pkg/virtual_scroll.py",
            "LiveTurnHistoryHost",
            line=3,
            relation_context=boilerplate_mixin_ctx,
        ),
        _mk_finding(
            "long_condition_factoring_lead",
            "pkg/virtual_scroll.py",
            "long_check",
            line=5,
            relation_context=boilerplate_lead_ctx,
        ),
    )

    scoped, unrelated = partition_partial_class_survivors(
        unchanged_findings=unchanged,
        gone_findings=gone,
        changed_file_set=frozenset({"pkg/store.py", "pkg/virtual_scroll.py"}),
        import_only_changed_files=frozenset(),
        head_import_graph=SourceModuleImportGraph.of_modules(mods),
        head_class_index=CompactClassFamilyIndex.from_modules(mods),
        repo_root=tmp_path,
    )
    assert scoped == ()
    assert unrelated == 2


def test_parallel_paths_ranks_collapsible_high_similarity_clusters_above_framework_overrides(
    tmp_path: Path,
) -> None:
    files = {
        "pkg/w1.py": (
            "class W1:\n"
            "    def paintEvent(self, ev):\n"
            "        self.draw_header(ev)\n"
            "        self.draw_border()\n"
            "class S1:\n"
            "    def sync_state(self, item):\n"
            "        self.validate(item)\n"
            "        self.normalize(item)\n"
            "        return self.commit(item)\n"
        ),
        "pkg/w2.py": (
            "class W2:\n"
            "    def paintEvent(self, ev):\n"
            "        self.render_chart(ev)\n"
            "        self.flush_grid()\n"
            "class S2:\n"
            "    def sync_state(self, item):\n"
            "        self.validate(item)\n"
            "        self.normalize(item)\n"
            "        return self.commit(item)\n"
        ),
        "pkg/w3.py": (
            "class W3:\n"
            "    def paintEvent(self, ev):\n"
            "        self.blit_canvas(ev)\n"
            "        self.update_cursor()\n"
            "class S3:\n"
            "    def sync_state(self, item):\n"
            "        self.validate(item)\n"
            "        self.normalize(item)\n"
            "        return self.commit(item)\n"
        ),
        "pkg/caller.py": (
            "def drive(w, s, ev, item):\n"
            "    w.paintEvent(ev)\n"
            "    return s.sync_state(item)\n"
        ),
    }
    for rel, src in files.items():
        full = tmp_path / rel
        full.parent.mkdir(parents=True, exist_ok=True)
        full.write_text(src, encoding="utf-8")

    index = RepositoryQueryIndex.load(tmp_path)
    clusters = _find_parallel_method_contracts(index, (), target_filter=None, min_cluster=2)
    methods = [c.method for c in clusters]
    assert "sync_state" in methods
    if "paintEvent" in methods:
        assert methods.index("sync_state") < methods.index("paintEvent")
