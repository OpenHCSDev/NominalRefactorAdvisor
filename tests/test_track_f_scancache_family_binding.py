from __future__ import annotations

from nominal_refactor_advisor.class_index import (
    CompactModuleClassHeader,
    CompactModuleClassProjectionFamily,
    _base_field_decl_settlement_slot,
    _compact_class_family_index_by_projection_ids,
    _compact_class_family_index_from_modules,
    _interned_settled_projections,
    _settled_projections_by_raw_ids,
)
from nominal_refactor_advisor.declared_receivers import (
    _declared_receiver_typing_from_modules,
    _from_projections_typing_cache,
)
from nominal_refactor_advisor.detectors._base import (
    _compact_class_repository_contexts_by_ids,
)
from nominal_refactor_advisor.detectors._class_overlap import (
    ModuleClassOverlapProjectionFamily,
    _focused_header_overlap_state,
    _focused_reportable_candidates,
    _warm_full_overlap_verdicts,
)
from nominal_refactor_advisor.detectors._disk_cache_safety import (
    DiskCacheSafetyProjectionFamily,
    _focused_disk_cache_state,
)
from nominal_refactor_advisor.scan_cache import ScanCache


def test_bind_to_families_evicts_pre_decorated_scan_cache_function() -> None:
    calls = 0

    class _DummyFamily:
        pass

    @ScanCache.cached
    def compute(key: int) -> int:
        nonlocal calls
        calls += 1
        return key + 1

    ScanCache.bind_to_families(compute, _DummyFamily)
    ScanCache.bind_to_families(compute, _DummyFamily)

    with ScanCache.isolated_scope():
        assert compute(1) == 2
        assert compute(1) == 2
        assert calls == 1

        evicted = ScanCache.evict_for_families((_DummyFamily,))
        assert evicted == 1
        assert compute(1) == 2
        assert calls == 2


def test_heavy_projection_caches_are_bound_to_their_projection_families() -> None:
    class_bound = set(
        ScanCache._family_bound_functions.get(CompactModuleClassProjectionFamily, ())
    )
    for fn in (
        CompactModuleClassHeader.from_modules,
        _settled_projections_by_raw_ids,
        _interned_settled_projections,
        _base_field_decl_settlement_slot,
        _compact_class_family_index_from_modules,
        _compact_class_family_index_by_projection_ids,
        _from_projections_typing_cache,
        _declared_receiver_typing_from_modules,
        _compact_class_repository_contexts_by_ids,
    ):
        target = getattr(fn, "__wrapped__", fn)
        assert target in class_bound, f"{fn!r} not bound to CompactModuleClassProjectionFamily"

    overlap_bound = set(
        ScanCache._family_bound_functions.get(ModuleClassOverlapProjectionFamily, ())
    )
    for overlap_fn in (
        _focused_header_overlap_state,
        _warm_full_overlap_verdicts,
        _focused_reportable_candidates,
    ):
        target = getattr(overlap_fn, "__wrapped__", overlap_fn)
        assert target in overlap_bound

    disk_bound = set(
        ScanCache._family_bound_functions.get(DiskCacheSafetyProjectionFamily, ())
    )
    assert getattr(_focused_disk_cache_state, "__wrapped__", _focused_disk_cache_state) in disk_bound
