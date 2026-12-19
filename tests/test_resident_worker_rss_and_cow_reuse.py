"""Unit tests for Track D Part 2: resident worker RSS trimming & COW reuse inheritance."""

from __future__ import annotations

from dataclasses import dataclass
from unittest.mock import patch

from nominal_refactor_advisor.class_symbols import _unique_known_symbol_by_suffix
from nominal_refactor_advisor.heavy_run_server import HeavyRunServer
from nominal_refactor_advisor.resident_analyzer import ResidentAnalyzer
from nominal_refactor_advisor.resident_store import ResidentRepoStore
from nominal_refactor_advisor.result_reuse import (
    ForgottenResults,
    KeptResults,
    ResultReuse,
    ReuseKey,
)


@dataclass(frozen=True)
class _SampleReuseKey(ReuseKey[str]):
    label: str

    def reused(self, value: str) -> str:
        return value


def test_result_reuse_expand_preserves_inherited_entries() -> None:
    prev_reports = ResultReuse.reports
    prev_baselines = ResultReuse.baselines
    try:
        ResultReuse.keep(reports=4, baselines=8)
        rep_key = _SampleReuseKey("rep-1")
        base_key = _SampleReuseKey("base-1")
        assert ResultReuse.reports.recall(rep_key, lambda: "rep-val") == "rep-val"
        assert ResultReuse.baselines.recall(base_key, lambda: "base-val") == "base-val"

        HeavyRunServer._warm_forked_resident()

        assert isinstance(ResultReuse.reports, KeptResults)
        assert isinstance(ResultReuse.baselines, KeptResults)
        assert ResultReuse.reports.capacity >= HeavyRunServer.resident_kept_reports
        assert ResultReuse.baselines.capacity >= HeavyRunServer.resident_kept_baselines
        assert ResultReuse.reports.peek_many((rep_key,)) == {rep_key: "rep-val"}
        assert ResultReuse.baselines.peek_many((base_key,)) == {base_key: "base-val"}
    finally:
        ResultReuse.reports = prev_reports
        ResultReuse.baselines = prev_baselines


def test_result_reuse_expand_upgrades_forgotten_memo() -> None:
    prev_reports = ResultReuse.reports
    prev_baselines = ResultReuse.baselines
    try:
        ResultReuse.reports = ForgottenResults()
        ResultReuse.baselines = ForgottenResults()

        ResultReuse.expand(reports=16, baselines=32)

        assert isinstance(ResultReuse.reports, KeptResults)
        assert isinstance(ResultReuse.baselines, KeptResults)
        assert ResultReuse.reports.capacity == 16
        assert ResultReuse.baselines.capacity == 32
    finally:
        ResultReuse.reports = prev_reports
        ResultReuse.baselines = prev_baselines


def test_resident_store_trim_post_job_drops_heavy_keeps_compact() -> None:
    was_enabled = ResidentRepoStore.is_enabled()
    try:
        ResidentRepoStore.enable()
        ResidentRepoStore.put_semantic_hash("pkg.mod", "sig-1", "h1")
        ResidentRepoStore.put_external_members("pkg.mod", 1, 10, frozenset({"A"}))
        ResidentRepoStore.put_query_shard_digest("tag", "f.py", "sig", b"abc")
        ResidentRepoStore.put_type_comparison("fp", "hd", "bd", "bi", ((), ()))
        ResidentRepoStore.put_unification("/r", "pd", "c", 10, ("u",))

        ResidentRepoStore.put_query_record("b", "k", (), "sig", {"heavy": 1})
        ResidentRepoStore.put_class_family_index((1, 2), ((), frozenset({1, 2}), object()))
        ResidentRepoStore.put_module_class_headers("headers", "d", ("hdr",))
        ResidentRepoStore.put_unification_stage("/r", "pd", "c", (), "st", {"stage": 1})
        _unique_known_symbol_by_suffix(frozenset({"pkg.Alpha", "pkg.Beta"}))
        assert _unique_known_symbol_by_suffix.cache_info().currsize > 0

        evicted = ResidentRepoStore.trim_post_job()
        assert evicted >= 5

        # Heavy caches & clearable suffix index are cleared
        assert ResidentRepoStore.get_query_record("b", "k", (), "sig") is None
        assert ResidentRepoStore.get_class_family_index((1, 2)) is None
        assert ResidentRepoStore.get_module_class_headers("headers", "d") is None
        assert ResidentRepoStore.get_unification_stage("/r", "pd", "c", (), "st") is None
        assert _unique_known_symbol_by_suffix.cache_info().currsize == 0

        # Compact cross-job caches survive post-job trim
        assert ResidentRepoStore.get_semantic_hash("pkg.mod", "sig-1") == "h1"
        assert ResidentRepoStore.get_external_members("pkg.mod", 1, 10) == frozenset({"A"})
        assert ResidentRepoStore.get_query_shard_digest("tag", "f.py", "sig") == b"abc"
        assert ResidentRepoStore.get_type_comparison("fp", "hd", "bd", "bi") == ((), ())
        assert ResidentRepoStore.get_unification("/r", "pd", "c", 10) == ("u",)

        # Full shed clears compact caches too
        assert ResidentRepoStore.shed() >= 5
        assert ResidentRepoStore.get_semantic_hash("pkg.mod", "sig-1") is None
    finally:
        ResidentRepoStore.shed()
        if not was_enabled:
            ResidentRepoStore.disable()


def test_resident_analyzer_tiered_rss_ceiling() -> None:
    dummy_conn = object()
    analyzer: ResidentAnalyzer[str, str] = ResidentAnalyzer(
        dummy_conn,  # type: ignore[arg-type]
        lambda req: req,
        lambda err: err,
    )

    # Case 1: Between _POST_JOB_TRIM_RSS_KIB and _SHED_RSS_KIB -> trims heavy caches only
    with (
        patch(
            "nominal_refactor_advisor.resident_analyzer.NraHostProcesses.current_rss_kib",
            side_effect=[600 * 1024, 480 * 1024],
        ),
        patch.object(ResidentRepoStore, "trim_post_job", return_value=10) as mock_trim,
        patch.object(ResidentRepoStore, "shed", return_value=0) as mock_shed,
        patch("nominal_refactor_advisor.resident_analyzer.release_process_heap_pages"),
    ):
        analyzer._enforce_rss_ceiling()
        assert mock_trim.call_count == 1
        assert mock_shed.call_count == 0
        assert not analyzer._recycle_requested

    # Case 2: Still above _SHED_RSS_KIB after trim, drops below _RECYCLE_RSS_KIB after shed
    with (
        patch(
            "nominal_refactor_advisor.resident_analyzer.NraHostProcesses.current_rss_kib",
            side_effect=[1_050 * 1024, 950 * 1024, 700 * 1024],
        ),
        patch.object(ResidentRepoStore, "trim_post_job", return_value=10) as mock_trim,
        patch.object(ResidentRepoStore, "shed", return_value=5) as mock_shed,
        patch.object(ResultReuse, "clear", return_value=2) as mock_clear,
        patch("nominal_refactor_advisor.resident_analyzer.release_process_heap_pages"),
    ):
        analyzer._enforce_rss_ceiling()
        assert mock_trim.call_count == 1
        assert mock_shed.call_count == 1
        assert mock_clear.call_count == 1
        assert not analyzer._recycle_requested

    # Case 3: Still above _RECYCLE_RSS_KIB even after shed -> requests recycle
    with (
        patch(
            "nominal_refactor_advisor.resident_analyzer.NraHostProcesses.current_rss_kib",
            side_effect=[1_300 * 1024, 1_250 * 1024, 1_200 * 1024],
        ),
        patch.object(ResidentRepoStore, "trim_post_job", return_value=10),
        patch.object(ResidentRepoStore, "shed", return_value=5),
        patch.object(ResultReuse, "clear", return_value=2),
        patch("nominal_refactor_advisor.resident_analyzer.release_process_heap_pages"),
    ):
        analyzer._enforce_rss_ceiling()
        assert analyzer._recycle_requested
