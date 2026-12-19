from __future__ import annotations

from nominal_refactor_advisor.ast_tools import ParsedModuleSet
from nominal_refactor_advisor.diff_base import _HeadClassFamilyIndexHolder
from nominal_refactor_advisor.scan_cache import ScanCache


def test_scan_cache_clear_active_drops_all_cached_tables() -> None:
    calls = 0

    @ScanCache.cached
    def compute(key: int) -> int:
        nonlocal calls
        calls += 1
        return key * 2

    with ScanCache.isolated_scope():
        assert compute(5) == 10
        assert compute(5) == 10
        assert calls == 1

        cleared = ScanCache.clear_active()
        assert cleared == 1
        assert ScanCache.clear_active() == 0

        assert compute(5) == 10
        assert calls == 2


def test_head_class_family_index_holder_release_clears_built_tuple() -> None:
    holder = _HeadClassFamilyIndexHolder(ParsedModuleSet(()))
    holder._built = (object(),)  # type: ignore[assignment]
    holder.release()
    assert holder._built == ()
