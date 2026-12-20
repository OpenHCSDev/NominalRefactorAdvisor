from __future__ import annotations


from nominal_refactor_advisor.analysis import (
    IncrementalAnalysisCacheResolver,
    _MissingContextualGlobalDetector,
    _group_contextual_entries_by_shared_families,
    default_detector_types_for_analysis,
)
from nominal_refactor_advisor.analysis_cache import GlobalDetectorAnalysisCacheIdentity
from nominal_refactor_advisor.detectors._carrier_collapse import (
    ClosedParameterConveyorDetector,
    DeclaredCarrierExpansionDetector,
)


def _dummy_entry(
    detector_type: type,
    *,
    focused: bool = True,
) -> _MissingContextualGlobalDetector:
    dummy_id = object.__new__(GlobalDetectorAnalysisCacheIdentity)
    return _MissingContextualGlobalDetector(
        detector_type=detector_type,  # type: ignore[arg-type]
        identity=dummy_id,
        semantic_detector=False,
        focused_semantic_detector=False,
        focused_scope_detector=focused,
        includes_report_path=lambda _path: True,
    )


def test_skip_bulk_serial_prewarm_applies_to_multi_worker_large_repos() -> None:
    resolver = object.__new__(IncrementalAnalysisCacheResolver)
    resolver._analysis_workers = 4  # type: ignore[attr-defined]
    assert resolver._skip_bulk_serial_prewarm([None] * 128) is True  # type: ignore[arg-type]
    assert resolver._skip_bulk_serial_prewarm([None] * 127) is False  # type: ignore[arg-type]

    resolver._analysis_workers = 1  # type: ignore[attr-defined]
    assert resolver._skip_bulk_serial_prewarm([None] * 128) is True  # type: ignore[arg-type]
    assert resolver._skip_bulk_serial_prewarm([None] * 127) is False  # type: ignore[arg-type]


def test_group_contextual_entries_co_locates_product_flow_siblings() -> None:
    entries = [
        _dummy_entry(dt)
        for dt in default_detector_types_for_analysis()
        if dt in (ClosedParameterConveyorDetector, DeclaredCarrierExpansionDetector)
    ]
    assert len(entries) == 2

    grouped = _group_contextual_entries_by_shared_families(entries)
    assert len(grouped) == 1
    assert {e.detector_type for e in grouped[0]} == {
        ClosedParameterConveyorDetector,
        DeclaredCarrierExpansionDetector,
    }


def test_group_contextual_entries_preserves_all_entries_without_duplication() -> None:
    contextual_types = [
        dt
        for dt in default_detector_types_for_analysis()
        if dt.detector_id
        in (
            "closed_parameter_conveyor",
            "declared_carrier_expansion",
            "unmodeled_record_shape",
            "missing_mixin",
        )
    ]
    entries = [_dummy_entry(dt) for dt in contextual_types]
    grouped = _group_contextual_entries_by_shared_families(entries)
    flattened = [entry for group in grouped for entry in group]
    assert len(flattened) == len(entries)
    assert {e.detector_type for e in flattened} == set(contextual_types)
    assert len(grouped) < len(entries)
