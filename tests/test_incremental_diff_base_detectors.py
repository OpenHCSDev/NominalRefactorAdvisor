from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from unittest.mock import patch

from nominal_refactor_advisor.analysis import (
    AnalysisCacheIdentity,
    AnalysisFindingCache,
    AnalysisPathScope,
    DetectorCacheGranularity,
    DetectorConfig,
    IncrementalAnalysisCacheResolver,
    ParsedModule,
    ParsedModuleSet,
    SemanticDescentGraphAnalysisSource,
    parse_python_module_roots,
)
from nominal_refactor_advisor.ast_tools import PythonSourcePathPolicy
from nominal_refactor_advisor.class_index import CompactModuleClassProjectionFamily
from nominal_refactor_advisor.detectors._base import (
    CollectedFamily,
    IssueDetector,
)
from nominal_refactor_advisor.diff_base import (
    diff_baseline_store_peek_cached_roots,
    diff_baseline_store_recall_roots,
    diff_baseline_store_store,
)
from nominal_refactor_advisor.diff_base_reuse import (
    DiffCommitBaselineKey,
    DiffDetectorBaselineKey,
    DiffRootBaselineKey,
    PythonVersion,
    filter_normalized_findings_for_report_root,
)
from nominal_refactor_advisor.models import PatternId, RefactorFinding, SourceLocation


class _NonPromotableGlobalDetector(IssueDetector):
    cache_granularity = DetectorCacheGranularity.GLOBAL
    calls: int = 0

    @classmethod
    def effective_detector_id(cls) -> str:
        return "track_c_non_promotable_global"

    @classmethod
    def compact_projection_families(cls) -> tuple[type[CollectedFamily], ...]:
        return (CompactModuleClassProjectionFamily,)

    @classmethod
    def report_scope_can_promote(
        cls,
        local_modules: Sequence[ParsedModule],
        config: DetectorConfig,
    ) -> bool:
        return False

    def _collect_findings(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
    ) -> list[RefactorFinding]:
        type(self).calls += 1
        return []


class _PromotableGlobalDetector(IssueDetector):
    cache_granularity = DetectorCacheGranularity.GLOBAL
    calls: int = 0

    @classmethod
    def effective_detector_id(cls) -> str:
        return "track_c_promotable_global"

    @classmethod
    def compact_projection_families(cls) -> tuple[type[CollectedFamily], ...]:
        return (CompactModuleClassProjectionFamily,)

    @classmethod
    def report_scope_can_promote(
        cls,
        local_modules: Sequence[ParsedModule],
        config: DetectorConfig,
    ) -> bool:
        return True

    def _collect_findings(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
    ) -> list[RefactorFinding]:
        type(self).calls += 1
        first = modules.modules[0]
        return [
            RefactorFinding(
                detector_id=self.effective_detector_id(),
                pattern_id=PatternId.NOMINAL_BOUNDARY,
                title="Promotable finding",
                summary="Promotable global detector emitted finding",
                why="test",
                capability_gap="test",
                relation_context="test",
                evidence=(
                    SourceLocation(
                        file_path=str(first.path),
                        line=1,
                        symbol="alpha",
                    ),
                ),
            )
        ]


def _make_finding(rel_path: str, symbol: str) -> RefactorFinding:
    return RefactorFinding(
        detector_id="det_1",
        pattern_id=PatternId.NOMINAL_BOUNDARY,
        title=f"Finding {symbol}",
        summary=f"Summary {symbol}",
        why="test",
        capability_gap="test",
        relation_context="test",
        evidence=(SourceLocation(file_path=rel_path, line=1, symbol=symbol),),
    )


def _make_resolver(
    modules: ParsedModuleSet,
    scope: AnalysisPathScope,
    cache_dir: Path,
    detector_types: tuple[type[IssueDetector], ...],
) -> IncrementalAnalysisCacheResolver:
    config = DetectorConfig()
    with patch(
        "nominal_refactor_advisor.analysis.default_detector_types_for_analysis",
        return_value=detector_types,
    ):
        return IncrementalAnalysisCacheResolver(
            cache_identity=AnalysisCacheIdentity.from_modules(
                scope.analysis_roots,
                modules.modules,
                config,
                report_roots=scope.report_roots,
                detector_types=detector_types,
            ),
            modules=modules,
            config=config,
            analysis_cache=AnalysisFindingCache(cache_dir),
            analysis_workers=1,
            semantic_descent_source=SemanticDescentGraphAnalysisSource(),
            report_scope=scope,
        )


def test_global_findings_short_circuits_non_promotable_before_preload(
    tmp_path: Path,
) -> None:
    pkg = tmp_path / "demo_pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    file_a = pkg / "alpha.py"
    file_b = pkg / "beta.py"
    file_a.write_text("def alpha() -> int:\n    return 1\n", encoding="utf-8")
    file_b.write_text("def beta() -> int:\n    return 2\n", encoding="utf-8")

    modules = parse_python_module_roots((pkg,))
    scope = AnalysisPathScope(analysis_roots=(pkg,), report_roots=(file_a,))
    _NonPromotableGlobalDetector.calls = 0

    resolver = _make_resolver(
        modules, scope, tmp_path / "cache", (_NonPromotableGlobalDetector,)
    )
    with patch.object(
        resolver._family_projection_signatures,
        "preload_families",
        wraps=resolver._family_projection_signatures.preload_families,
    ) as preload_spy:
        result = resolver._global_findings()

    assert result.findings == []
    assert _NonPromotableGlobalDetector.calls == 0
    assert preload_spy.call_count == 0


def test_global_findings_skips_preload_on_exact_cache_hit(tmp_path: Path) -> None:
    pkg = tmp_path / "demo_pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    file_a = pkg / "alpha.py"
    file_a.write_text("def alpha() -> int:\n    return 1\n", encoding="utf-8")

    modules = parse_python_module_roots((pkg,))
    scope = AnalysisPathScope(analysis_roots=(pkg,), report_roots=(file_a,))
    cache_dir = tmp_path / "cache"
    _PromotableGlobalDetector.calls = 0

    cold_resolver = _make_resolver(
        modules, scope, cache_dir, (_PromotableGlobalDetector,)
    )
    cold_result = cold_resolver._global_findings()
    assert len(cold_result.findings) == 1
    assert _PromotableGlobalDetector.calls == 1

    warm_resolver = _make_resolver(
        modules, scope, cache_dir, (_PromotableGlobalDetector,)
    )
    with patch.object(
        warm_resolver._family_projection_signatures,
        "preload_families",
        wraps=warm_resolver._family_projection_signatures.preload_families,
    ) as preload_spy:
        warm_result = warm_resolver._global_findings()

    assert len(warm_result.findings) == 1
    assert _PromotableGlobalDetector.calls == 1
    assert preload_spy.call_count == 0


def test_diff_baseline_store_whole_commit_fallback_serves_any_report_root(
    tmp_path: Path,
) -> None:
    commit_key = DiffCommitBaselineKey(
        fork_point="abc123def456",
        analysis_roots=("pkg",),
        base_sources="src_digest_1",
        declarations="decl_digest_1",
        config=DetectorConfig(),
        source_policy=PythonSourcePathPolicy(),
        python_version=PythonVersion.running(),
        code="suite_v1",
    )
    finding_a = _make_finding("pkg/alpha.py", "alpha")
    finding_b = _make_finding("pkg/sub/beta.py", "beta")
    whole_findings = (finding_a, finding_b)

    diff_baseline_store_store(
        tmp_path,
        DiffRootBaselineKey(commit=commit_key, report_root=None),
        whole_findings,
    )

    peeked_a = diff_baseline_store_peek_cached_roots(
        (tmp_path,),
        commit_key,
        ("pkg/alpha.py",),
    )
    assert peeked_a == (finding_a,)

    compute_calls = 0

    def _fail_if_called(
        missing: tuple[str | None, ...],
    ) -> dict[str | None, tuple[RefactorFinding, ...]]:
        nonlocal compute_calls
        compute_calls += 1
        return {root: () for root in missing}

    recalled_sub = diff_baseline_store_recall_roots(
        tmp_path,
        commit_key,
        ("pkg/sub",),
        _fail_if_called,
    )
    assert recalled_sub == (finding_b,)
    assert compute_calls == 0

    assert filter_normalized_findings_for_report_root(whole_findings, "pkg/alpha.py") == (
        finding_a,
    )
    key_a = DiffDetectorBaselineKey(
        commit=commit_key, detector_id="det_1", report_root="pkg/alpha.py"
    )
    key_b = DiffDetectorBaselineKey(
        commit=commit_key, detector_id="det_1", report_root="pkg/sub/beta.py"
    )
    assert key_a.cache_token != key_b.cache_token
