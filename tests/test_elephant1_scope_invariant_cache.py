from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
import textwrap

import pytest

from nominal_refactor_advisor.analysis import (
    DetectorConfig,
    SortedFindingsAuthority,
    analyze_modules_with_cache,
)
from nominal_refactor_advisor.analysis_cache import PythonVersion
from nominal_refactor_advisor.analysis_scope import AnalysisPathScope
from nominal_refactor_advisor.ast_tools import ParsedModuleSet, parse_python_module_roots
from nominal_refactor_advisor.detectors._anti_cheat_seals import _AntiCheatSealDetector
from nominal_refactor_advisor.detectors._base import IssueDetector
from nominal_refactor_advisor.detectors._literal_sentinel import LiteralSentinelCoercionDetector
from nominal_refactor_advisor.diff_base_reuse import (
    DiffBaselineStore,
    DiffCommitBaselineKey,
)
from nominal_refactor_advisor.models import PatternId, RefactorFinding, SourceLocation
from nominal_refactor_advisor.result_reuse import (
    ForgottenResults,
    KeptResults,
    ResultReuse,
    ReuseKey,
)
from nominal_refactor_advisor.source_identity import PythonSourcePathPolicy


@dataclass(frozen=True)
class _IntKey(ReuseKey[int]):
    name: str

    def reused(self, value: int) -> int:
        return value + 1000


def _sample_finding(
    detector_id: str,
    file_paths: tuple[str, ...],
    *,
    line: int = 10,
    symbol: str = "fn",
    title: str = "Title",
    summary: str = "Summary",
) -> RefactorFinding:
    return RefactorFinding(
        detector_id=detector_id,
        pattern_id=PatternId.NOMINAL_BOUNDARY,
        title=title,
        summary=summary,
        why="why",
        capability_gap="gap",
        relation_context="ctx",
        evidence=tuple(
            SourceLocation(file_path=path, line=line, symbol=symbol) for path in file_paths
        ),
    )


def test_supports_focused_report_scope_auto_derived_on_subclasses() -> None:
    assert LiteralSentinelCoercionDetector.supports_focused_report_scope is True
    assert _AntiCheatSealDetector.supports_focused_report_scope is True

    class _AutoFocusedDetector(IssueDetector):
        detector_id = "auto_focused_test"
        pattern_id = PatternId.NOMINAL_BOUNDARY

        def detect(self, modules: ParsedModuleSet, config: DetectorConfig) -> list[RefactorFinding]:
            return []

        def detect_focused_report_scope(
            self,
            modules: ParsedModuleSet,
            config: DetectorConfig,
            includes_path: Callable[[Path], bool],
        ) -> list[RefactorFinding]:
            return []

    class _ExplicitFalseDetector(IssueDetector):
        detector_id = "explicit_false_test"
        pattern_id = PatternId.NOMINAL_BOUNDARY
        supports_focused_report_scope = False

        def detect(self, modules: ParsedModuleSet, config: DetectorConfig) -> list[RefactorFinding]:
            return []

        def detect_focused_report_scope(
            self,
            modules: ParsedModuleSet,
            config: DetectorConfig,
            includes_path: Callable[[Path], bool],
        ) -> list[RefactorFinding]:
            return []

    class _PlainDetector(IssueDetector):
        detector_id = "plain_test"
        pattern_id = PatternId.NOMINAL_BOUNDARY

        def detect(self, modules: ParsedModuleSet, config: DetectorConfig) -> list[RefactorFinding]:
            return []

    assert _AutoFocusedDetector.supports_focused_report_scope is True
    assert _ExplicitFalseDetector.supports_focused_report_scope is False
    assert _PlainDetector.supports_focused_report_scope is False


def test_kept_and_forgotten_results_recall_many() -> None:
    forgotten = ForgottenResults()
    calls: list[tuple[ReuseKey[int], ...]] = []

    def compute(missing: tuple[ReuseKey[int], ...]) -> dict[ReuseKey[int], int]:
        calls.append(missing)
        return {k: idx + 1 for idx, k in enumerate(missing)}

    k1, k2, k3 = _IntKey("a"), _IntKey("b"), _IntKey("c")
    assert forgotten.recall_many((k1, k2, k1), compute) == {k1: 1, k2: 2}
    assert calls == [(k1, k2)]

    kept = KeptResults(capacity=8)
    calls.clear()
    first = kept.recall_many((k1, k2), compute)
    assert first == {k1: 1, k2: 2}
    assert calls == [(k1, k2)]

    second = kept.recall_many((k2, k3), compute)
    assert second == {k2: 1002, k3: 1}
    assert calls == [(k1, k2), (k3,)]

    k4 = _IntKey("fail")

    def failing(missing: tuple[ReuseKey[int], ...]) -> dict[ReuseKey[int], int]:
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        kept.recall_many((k4,), failing)

    third = kept.recall_many((k4,), compute)
    assert third == {k4: 1}


def test_diff_baseline_store_recall_roots_reuses_and_deduplicates(tmp_path: Path) -> None:
    commit_key = DiffCommitBaselineKey(
        fork_point="abc123",
        analysis_roots=(".",),
        base_sources="src-digest",
        declarations="decl-digest",
        config=DetectorConfig(),
        source_policy=PythonSourcePathPolicy(),
        python_version=PythonVersion.running(),
        code="deadbeef",
    )
    f_a = _sample_finding("det_a", ("a.py",), line=5, title="Only A")
    f_b = _sample_finding("det_b", ("b.py",), line=7, title="Only B")
    f_shared = _sample_finding("det_shared", ("a.py", "b.py"), line=9, title="Shared AB")
    f_c = _sample_finding("det_c", ("c.py",), line=12, title="Only C")

    per_root_truth: dict[str, tuple[RefactorFinding, ...]] = {
        "a.py": tuple(SortedFindingsAuthority.sort((f_a, f_shared))),
        "b.py": tuple(SortedFindingsAuthority.sort((f_b, f_shared))),
        "c.py": (f_c,),
    }

    computed_batches: list[tuple[str | None, ...]] = []

    def compute_missing(missing: tuple[str | None, ...]) -> dict[str | None, tuple[RefactorFinding, ...]]:
        computed_batches.append(missing)
        return {root: per_root_truth[root] for root in missing if root is not None}

    store = DiffBaselineStore(tmp_path / "cache")
    prev_baselines = ResultReuse.baselines
    try:
        ResultReuse.baselines = KeptResults(capacity=32)

        res_a = store.recall_roots(commit_key, ("a.py",), compute_missing)
        assert computed_batches == [("a.py",)]
        assert res_a == per_root_truth["a.py"]

        res_ab = store.recall_roots(commit_key, ("a.py", "b.py"), compute_missing)
        assert computed_batches == [("a.py",), ("b.py",)]
        assert res_ab == tuple(SortedFindingsAuthority.sort((f_a, f_b, f_shared)))

        ResultReuse.baselines = ForgottenResults()
        res_abc = store.recall_roots(commit_key, ("a.py", "b.py", "c.py"), compute_missing)
        assert computed_batches == [("a.py",), ("b.py",), ("c.py",)]
        assert res_abc == tuple(SortedFindingsAuthority.sort((f_a, f_b, f_shared, f_c)))

        res_bc = store.recall_roots(commit_key, ("b.py", "c.py"), compute_missing)
        assert computed_batches == [("a.py",), ("b.py",), ("c.py",)]
        assert res_bc == tuple(SortedFindingsAuthority.sort((f_b, f_shared, f_c)))
    finally:
        ResultReuse.baselines = prev_baselines


def test_unfocused_shard_serves_focused_report_scope_with_exact_parity(tmp_path: Path) -> None:
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    mod_a = pkg / "mod_a.py"
    mod_b = pkg / "mod_b.py"
    mod_a.write_text(
        textwrap.dedent(
            """\
            def handle_a(status: str) -> int:
                if status == "ready":
                    return 1
                if status == "failed":
                    return 2
                if status == "pending":
                    return 3
                return 0
            """
        ),
        encoding="utf-8",
    )
    mod_b.write_text(
        textwrap.dedent(
            """\
            def handle_b(mode: str) -> int:
                if mode == "fast":
                    return 10
                if mode == "slow":
                    return 20
                if mode == "idle":
                    return 30
                return 0
            """
        ),
        encoding="utf-8",
    )

    modules = parse_python_module_roots((pkg,))
    config = DetectorConfig()
    cache_dir = tmp_path / "analysis_cache"

    unfocused = analyze_modules_with_cache(
        (pkg,),
        modules,
        config,
        analysis_cache_dir=cache_dir,
        analysis_workers=1,
        report_scope=None,
    )

    scope_a = AnalysisPathScope(analysis_roots=(pkg,), report_roots=(mod_a,))
    focused_warm = analyze_modules_with_cache(
        (pkg,),
        modules,
        config,
        analysis_cache_dir=cache_dir,
        analysis_workers=1,
        report_scope=scope_a,
    )

    focused_cold = analyze_modules_with_cache(
        (pkg,),
        modules,
        config,
        analysis_cache_dir=None,
        analysis_workers=1,
        report_scope=scope_a,
    )

    assert focused_warm.findings == focused_cold.findings
    assert focused_warm.findings == scope_a.filter_findings(unfocused.findings)
