from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from nominal_refactor_advisor.analysis import (
    AnalysisPathScope,
    DetectorConfig,
    IncrementalAnalysisCacheResolver,
    ParsedModuleSet,
    _MissingContextualGlobalDetector,
    default_detector_types_for_analysis,
    parse_python_module_roots,
)
from nominal_refactor_advisor.detectors._base import (
    CollectedFamily,
    CompactModuleProjectionDetectorMixin,
    IssueDetector,
)
from nominal_refactor_advisor.diff_base_reuse import (
    carry_forward_pure_compact_detector_findings,
)
from nominal_refactor_advisor.models import PatternId, RefactorFinding, SourceLocation


class _ContextualExtraFamily(CollectedFamily):
    pass


class _ContextualDetector(IssueDetector):
    @classmethod
    def compact_projection_families(cls) -> tuple[type[CollectedFamily], ...]:
        return (_ContextualExtraFamily,)


def test_subset_carry_forward_admits_focused_compact_detectors(tmp_path: Path) -> None:
    pkg = tmp_path / "demo_pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    file_a = pkg / "alpha.py"
    file_b = pkg / "beta.py"
    file_a.write_text("def a() -> int:\n    return 1\n", encoding="utf-8")
    file_b.write_text("def b() -> int:\n    return 2\n", encoding="utf-8")

    source_modules = parse_python_module_roots((tmp_path,), use_parse_cache=False)
    target_modules = parse_python_module_roots((tmp_path,), use_parse_cache=False)
    source_scope = AnalysisPathScope(
        analysis_roots=(tmp_path,),
        report_roots=(file_a, file_b),
    )
    target_scope = AnalysisPathScope(
        analysis_roots=(tmp_path,),
        report_roots=(file_b,),
    )
    cfg = DetectorConfig()

    focused_compact = [
        det
        for det in cfg.selected_detector_types(default_detector_types_for_analysis())
        if issubclass(det, CompactModuleProjectionDetectorMixin)
        and det.cache_granularity.is_repository_global
        and det.supports_focused_report_scope
        and det.effective_detector_id() is not None
    ]
    assert focused_compact, "expected focused pure compact detectors"
    sample_det = focused_compact[0]
    sample_id = sample_det.effective_detector_id()
    assert sample_id is not None
    assert sample_det.carry_forward_projection_families(same_report_roots=False) == (
        sample_det.compact_projection_families()
    )

    finding_a = RefactorFinding(
        detector_id=sample_id,
        pattern_id=next(iter(PatternId)),
        title="in alpha",
        why="alpha",
        capability_gap="gap",
        relation_context="ctx",
        summary="alpha finding",
        evidence=(SourceLocation(file_path=str(file_a.resolve()), line=1, symbol="a"),),
    )
    finding_b = RefactorFinding(
        detector_id=sample_id,
        pattern_id=next(iter(PatternId)),
        title="in beta",
        why="beta",
        capability_gap="gap",
        relation_context="ctx",
        summary="beta finding",
        evidence=(SourceLocation(file_path=str(file_b.resolve()), line=1, symbol="b"),),
    )

    carried = carry_forward_pure_compact_detector_findings(
        source_modules=source_modules,
        target_modules=target_modules,
        source_findings_raw=(finding_a, finding_b),
        source_scope=source_scope,
        target_scope=target_scope,
        config=cfg,
    )
    assert sample_id in carried
    assert carried[sample_id] == (finding_b,)


def test_serial_large_repo_skips_contextual_bulk_prewarm() -> None:
    resolver = IncrementalAnalysisCacheResolver.__new__(
        IncrementalAnalysisCacheResolver
    )
    resolver._analysis_workers = 0
    resolver._report_scope = None
    resolver._modules = ParsedModuleSet(tuple(object() for _ in range(128)))  # type: ignore[arg-type]

    entry = _MissingContextualGlobalDetector(
        detector_type=_ContextualDetector,
        identity=object(),  # type: ignore[arg-type]
        semantic_detector=False,
        focused_semantic_detector=False,
        focused_scope_detector=False,
    )
    with patch("nominal_refactor_advisor.analysis._prewarm_compact_families") as mock_prewarm:
        resolver._prewarm_missing_contextual_global_detectors((entry,))
    mock_prewarm.assert_not_called()


def test_prewarm_compact_families_skips_multi_family_serial_bulk_on_large_repo() -> None:
    """_prewarm_compact_families itself guards all callers against bulk multi-family serial prewarm on >=128 modules."""
    from unittest.mock import patch

    from nominal_refactor_advisor.analysis import _prewarm_compact_families
    from nominal_refactor_advisor.detectors._base import CompactModuleClassProjectionFamily
    from nominal_refactor_advisor.analysis import ModuleReceiverTypingSummaryFamily

    fake_modules = [object()] * 128
    with patch(
        "nominal_refactor_advisor.analysis.CollectedFamilyCacheContext.preload_families_batches"
    ) as mock_preload:
        _prewarm_compact_families(
            fake_modules,  # type: ignore[arg-type]
            (CompactModuleClassProjectionFamily, ModuleReceiverTypingSummaryFamily),
            analysis_workers=1,
        )
        mock_preload.assert_not_called()
