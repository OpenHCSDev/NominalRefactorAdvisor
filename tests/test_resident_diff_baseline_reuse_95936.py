from __future__ import annotations

from pathlib import Path
from typing import cast

from nominal_refactor_advisor.diff_base import (
    diff_baseline_store_peek_cached_roots,
    diff_baseline_store_recall_roots,
    diff_baseline_store_store,
)
from nominal_refactor_advisor.analysis import DetectorConfig
from nominal_refactor_advisor.ast_tools import PythonSourcePathPolicy
from nominal_refactor_advisor.diff_base_reuse import (
    DiffCommitBaselineKey,
    DiffRootBaselineKey,
    PythonVersion,
    filter_normalized_findings_for_report_root,
)
from nominal_refactor_advisor.models import PatternId, RefactorFinding, SourceLocation
from nominal_refactor_advisor.resident_store import ResidentRepoStore, ResidentWeightedValue
from nominal_refactor_advisor.result_reuse import ResultReuse, ReuseKey


def _commit_key(
    fork_point: str = "deadbeef" * 5,
    *,
    config: DetectorConfig | None = None,
    source_policy: PythonSourcePathPolicy | None = None,
    python_version: PythonVersion | None = None,
) -> DiffCommitBaselineKey:
    resolved_config = config if config is not None else DetectorConfig()
    resolved_policy = source_policy if source_policy is not None else PythonSourcePathPolicy()
    resolved_version = python_version if python_version is not None else PythonVersion.running()
    return DiffCommitBaselineKey(
        fork_point,
        "suite_v1",
        analysis_roots=("pkg",),
        config=resolved_config,
        base_sources="src_digest_1",
        declarations="decl_digest_1",
        source_policy=resolved_policy,
        python_version=resolved_version,
    )


def _finding(rel_path: str, symbol: str) -> RefactorFinding:
    return RefactorFinding(
        "test_detector",
        f"Summary {symbol}",
        (SourceLocation(file_path=rel_path, line=1, symbol=symbol),),
        pattern_id=PatternId.NOMINAL_BOUNDARY,
        title=f"Finding {symbol}",
        why=f"why {symbol}",
        capability_gap=f"gap {symbol}",
        relation_context=f"ctx {symbol}",
    )


def test_diff_root_baseline_key_ancestor_report_roots_and_covering_keys() -> None:
    commit = _commit_key()

    nested = DiffRootBaselineKey(commit=commit, report_root="pkg/sub/mod.py")
    assert nested.ancestor_report_roots() == ("pkg/sub", "pkg", None)
    assert nested.covering_keys() == (
        DiffRootBaselineKey(commit=commit, report_root="pkg/sub"),
        DiffRootBaselineKey(commit=commit, report_root="pkg"),
        DiffRootBaselineKey(commit=commit, report_root=None),
    )

    top_pkg = DiffRootBaselineKey(commit=commit, report_root="pkg")
    assert top_pkg.ancestor_report_roots() == (None,)

    whole = DiffRootBaselineKey(commit=commit, report_root=None)
    assert whole.ancestor_report_roots() == ()
    assert whole.covering_keys() == ()

    windows_style = DiffRootBaselineKey(commit=commit, report_root="pkg\\sub\\mod.py")
    assert windows_style.ancestor_report_roots() == ("pkg/sub", "pkg", None)


def test_ancestor_root_slicing_serves_narrower_scoped_diffs_and_promotes_to_zygote(
    tmp_path: Path,
) -> None:
    commit = _commit_key()
    f_alpha = _finding("pkg/alpha.py", "alpha")
    f_beta = _finding("pkg/sub/beta.py", "beta")
    f_gamma = _finding("pkg/sub/gamma.py", "gamma")
    pkg_findings = (f_alpha, f_beta, f_gamma)

    pkg_key = DiffRootBaselineKey(commit=commit, report_root="pkg")
    diff_baseline_store_store(tmp_path, pkg_key, pkg_findings)

    try:
        ResultReuse.keep(reports=8, baselines=64)

        # Forked worker peeks a narrower file under the disk-cached directory root.
        peeked = diff_baseline_store_peek_cached_roots(
            (tmp_path,),
            commit,
            ("pkg/sub/beta.py",),
        )
        assert peeked == (f_beta,)

        # Both the loaded covering directory baseline and the sliced file baseline
        # must be emitted in ResultReuse.produced() so the resident zygote absorbs them.
        produced = ResultReuse.produced()
        produced_keys = {key for key, _ in produced.baselines}
        assert pkg_key in produced_keys
        assert DiffRootBaselineKey(commit=commit, report_root="pkg/sub/beta.py") in produced_keys

        # Simulate a fresh forked worker inheriting the zygote's absorbed baselines:
        # zero disk directories needed to answer another sibling file under "pkg".
        ResultReuse.keep(reports=8, baselines=64)
        produced.absorb()
        assert ResultReuse.produced().baselines == ()

        peeked_gamma = diff_baseline_store_peek_cached_roots(
            (),
            commit,
            ("pkg/sub/gamma.py",),
        )
        assert peeked_gamma == (f_gamma,)
        assert peeked_gamma == filter_normalized_findings_for_report_root(
            pkg_findings, "pkg/sub/gamma.py"
        )

        # Calling recall_roots on another file under "pkg" must not invoke compute_missing.
        compute_calls = 0

        def _fail_compute(
            missing: tuple[str | None, ...],
        ) -> dict[str | None, tuple[RefactorFinding, ...]]:
            nonlocal compute_calls
            compute_calls += 1
            return {root: () for root in missing}

        recalled_alpha = diff_baseline_store_recall_roots(
            None,
            commit,
            ("pkg/alpha.py",),
            _fail_compute,
        )
        assert recalled_alpha == (f_alpha,)
        assert compute_calls == 0

        # A different commit key must miss cleanly (no cross-commit leakage).
        other_commit = _commit_key(fork_point="999999999999")
        assert (
            diff_baseline_store_peek_cached_roots(
                (tmp_path,),
                other_commit,
                ("pkg/sub/beta.py",),
            )
            is None
        )
    finally:
        ResultReuse.clear()


def test_remember_does_not_reemit_already_inherited_keys() -> None:
    commit = _commit_key()
    key_existing = DiffRootBaselineKey(commit=commit, report_root="pkg/a.py")
    key_new = DiffRootBaselineKey(commit=commit, report_root="pkg/b.py")
    try:
        ResultReuse.keep(reports=4, baselines=16)
        # Simulate zygote inheritance via absorb (not produced by this child).
        ResultReuse.baselines.absorb(((cast(ReuseKey[object], key_existing), ()),))
        assert ResultReuse.produced().baselines == ()

        # Remembering both existing and new should only emit the genuinely new key.
        ResultReuse.baselines.remember(((cast(ReuseKey[object], key_existing), ()), (cast(ReuseKey[object], key_new), ())))
        produced_keys = [key for key, _ in ResultReuse.produced().baselines]
        assert produced_keys == [key_new]
    finally:
        ResultReuse.clear()


def test_resident_repo_store_trim_between_sides_preserves_compact_family_caches() -> None:
    ResidentRepoStore.shed()
    was_enabled = ResidentRepoStore._enabled
    was_writable = ResidentRepoStore._writable
    ResidentRepoStore._enabled = True
    ResidentRepoStore._writable = True
    try:
        mod_sig_key = ("cache_dir", "mod.py", "src_hash")
        family_token_key = ("cache_dir", "mod.py", "src_hash", object(), "ver1")
        ResidentRepoStore.put_module_class_headers("pkg/mod.py", "digest1", ("HeaderA",))
        ResidentRepoStore.put_unification_stage(
            "stage1", "/repo", "code1", ("sub",), "in_digest", "val"
        )
        class _StubBatch(ResidentWeightedValue):
            def resident_weight_bytes(self) -> int:
                return 64

        batch = _StubBatch()
        ResidentRepoStore.put_family_batch("batch_key", "checkout1", batch)
        ResidentRepoStore.put_family_signature("sig_token", "sig_hash")
        ResidentRepoStore.put_family_tokens(((family_token_key, "tok_val"),))
        ResidentRepoStore.put_module_family_sigs_many(((mod_sig_key, "fam", "sig_h"),))

        evicted = ResidentRepoStore.trim_between_sides()
        assert evicted >= 2
        # Side-specific caches were released.
        assert ResidentRepoStore.get_module_class_headers("pkg/mod.py", "digest1") is None
        assert (
            ResidentRepoStore.get_unification_stage(
                "stage1", "/repo", "code1", ("sub",), "in_digest"
            )
            is None
        )
        # Content-addressed compact family caches survived head -> base handoff.
        assert ResidentRepoStore.get_family_batch("batch_key", "checkout1") is batch
        assert ResidentRepoStore.get_family_signature("sig_token") == "sig_hash"
        assert ResidentRepoStore.get_family_tokens_many((family_token_key,)) == {
            family_token_key: "tok_val"
        }
        assert ResidentRepoStore.get_module_family_sigs_many((mod_sig_key,)) == [
            {"fam": "sig_h"}
        ]

        # Full post-job trim still clears everything.
        ResidentRepoStore.trim_post_job()
        assert ResidentRepoStore.get_family_batch("batch_key", "checkout1") is None
        assert ResidentRepoStore.get_family_signature("sig_token") is None
        assert ResidentRepoStore.get_family_tokens_many((family_token_key,)) == {}
        assert ResidentRepoStore.get_module_family_sigs_many((mod_sig_key,)) == [None]
    finally:
        ResidentRepoStore.shed()
        ResidentRepoStore._enabled = was_enabled
        ResidentRepoStore._writable = was_writable
