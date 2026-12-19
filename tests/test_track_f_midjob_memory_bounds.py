from __future__ import annotations

from pathlib import Path

from nominal_refactor_advisor.ast_tools import ParsedModule, SourceModule
from nominal_refactor_advisor.detectors import _carrier_collapse
from nominal_refactor_advisor.product_flow import CompactProductFlowModuleProjectionFamily
from nominal_refactor_advisor.scan_cache import ScanCache


def test_parsed_module_bounds_simultaneous_live_asts(tmp_path: Path) -> None:
    limit = ParsedModule._LIVE_AST_LIMIT
    total = limit + 16
    modules = [
        SourceModule(
            path=tmp_path / f"mod_{i}.py",
            module_name=f"mod_{i}",
            source=f"VALUE_{i} = {i}\n",
        ).lazy_parsed_module(semantic_hash=f"hash_{i}")
        for i in range(total)
    ]
    for mod in modules:
        _ = mod.module

    live_count = sum(1 for mod in modules if "module" in mod.__dict__)
    assert live_count <= limit, f"Expected at most {limit} live ASTs, got {live_count}"
    assert "module" not in modules[0].__dict__, "Oldest module AST should have been evicted"
    assert "module" in modules[-1].__dict__, "Newest module AST should remain cached"

    # Evicted module reparses transparently on demand without losing source identity.
    reparsed = modules[0].module
    assert reparsed.body and "module" in modules[0].__dict__
    for mod in modules:
        mod.release_transient_ast_caches()


def test_scan_cache_evicts_only_retired_family_bound_caches() -> None:
    class _FamilyA:
        pass

    class _FamilyB:
        pass

    calls = {"a": 0, "b": 0, "plain": 0}

    @ScanCache.cached_for_families(_FamilyA)
    def _compute_a(key: int) -> int:
        calls["a"] += 1
        return key * 10

    @ScanCache.cached_for_families(_FamilyB)
    def _compute_b(key: int) -> int:
        calls["b"] += 1
        return key * 20

    @ScanCache.cached
    def _compute_plain(key: int) -> int:
        calls["plain"] += 1
        return key * 30

    with ScanCache.isolated_scope():
        assert _compute_a(1) == 10
        assert _compute_a(1) == 10
        assert _compute_b(1) == 20
        assert _compute_plain(1) == 30
        assert calls == {"a": 1, "b": 1, "plain": 1}

        evicted = ScanCache.evict_for_families((_FamilyA,))
        assert evicted == 1

        # _FamilyA recomputes; _FamilyB and plain remain cached.
        assert _compute_a(1) == 10
        assert _compute_b(1) == 20
        assert _compute_plain(1) == 30
        assert calls == {"a": 2, "b": 1, "plain": 1}


def test_carrier_collapse_product_flow_caches_are_family_bound() -> None:
    bound = ScanCache._family_bound_functions.get(
        CompactProductFlowModuleProjectionFamily, []
    )
    bound_names = {getattr(fn, "__name__", "") for fn in bound}
    assert "_focused_product_flow_repository" in bound_names
    assert "_cached_focused_product_flow_modules" in bound_names
    assert callable(_carrier_collapse._focused_product_flow_repository)
