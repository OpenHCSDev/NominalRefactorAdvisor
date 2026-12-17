import gc
from pathlib import Path

from nominal_refactor_advisor.analysis import (
    DetectorCacheGranularity,
    _order_detectors_by_family_locality,
    _trim_worker_transient_ast_caches,
    default_detectors,
)
from nominal_refactor_advisor.analysis import CompactModuleClassProjectionFamily
from nominal_refactor_advisor.ast_tools import (
    frozen_gc_scope,
    parse_python_modules,
)


def test_frozen_gc_scope_freezes_and_restores_on_exit_and_error() -> None:
    baseline = gc.get_freeze_count()
    with frozen_gc_scope():
        assert gc.get_freeze_count() > baseline
    assert gc.get_freeze_count() == baseline

    try:
        with frozen_gc_scope():
            assert gc.get_freeze_count() > baseline
            raise RuntimeError("boom")
    except RuntimeError:
        pass
    assert gc.get_freeze_count() == baseline


def test_detector_locality_ordering_minimizes_family_retirement_span() -> None:
    """80077: ordering global detectors by shared non-universal families shrinks live-family span."""
    global_dts = [
        type(d)
        for d in default_detectors()
        if type(d).cache_granularity == DetectorCacheGranularity.GLOBAL
    ]

    def _total_non_universal_span(dts: list[type]) -> int:
        first: dict[type, int] = {}
        last: dict[type, int] = {}
        for idx, dt in enumerate(dts):
            for fam in dt.compact_projection_families():
                if fam is CompactModuleClassProjectionFamily:
                    continue
                first.setdefault(fam, idx)
                last[fam] = idx
        return sum(last[f] - first[f] for f in first)

    before_span = _total_non_universal_span(global_dts)
    ordered = _order_detectors_by_family_locality(global_dts, lambda dt: dt)
    after_span = _total_non_universal_span(ordered)

    assert len(ordered) == len(global_dts)
    assert set(ordered) == set(global_dts)
    assert after_span < before_span, f"Expected locality ordering to shrink span ({after_span} < {before_span})"


def test_worker_transient_ast_trimmer_retains_below_budget_and_trims_at_budget(
    tmp_path: Path,
) -> None:
    for i in range(4):
        (tmp_path / f"m{i}.py").write_text(f"X_{i} = {i}\n")
    modules = parse_python_modules(tmp_path)
    _ = modules[0].module
    _ = modules[1].module
    assert not _trim_worker_transient_ast_caches(modules, min_parsed_modules=3)
    assert "module" in modules[0].__dict__
    assert "module" in modules[1].__dict__

    _ = modules[2].module
    assert _trim_worker_transient_ast_caches(modules, min_parsed_modules=3)
    assert all("module" not in m.__dict__ for m in modules)
