from __future__ import annotations

import ast
import subprocess
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import pytest

import nominal_refactor_advisor.diff_base as diff_base_mod
import nominal_refactor_advisor.diff_base_reuse as reuse_mod
from nominal_refactor_advisor import ast_tools
from nominal_refactor_advisor.analysis import (
    AnalysisPathScope,
    CompactModuleClassProjectionFamily,
    default_detector_types_for_analysis,
)
from nominal_refactor_advisor.ast_tools import (
    CollectedFamily,
    CollectedFamilyCacheContext,
    ParsedModule,
    ParsedModuleSet,
    ParsedModuleSourceProjection,
    parse_python_modules,
    semantic_python_source_hash,
)
from nominal_refactor_advisor.cache_paths import ParseCacheDirectory
from nominal_refactor_advisor.dependency_invalidation import (
    FamilyProjectionSignatureCache,
)
from nominal_refactor_advisor.detectors._ambient_global_rng import (
    AmbientGlobalRngMutationDetector,
)
from nominal_refactor_advisor.detectors._anti_cheat_seals import (
    _AntiCheatSealDetector,
)
from nominal_refactor_advisor.detectors._base import DetectorConfig
from nominal_refactor_advisor.diff_base import (
    _DIFF_BASE_FULL_GC_RSS_FLOOR_KIB,
    _project_prior_commit_modules,
    _reclaim_diff_base_memory,
    diff_baseline_store_load_latest_prior,
    diff_baseline_store_load_shared_prior,
    diff_baseline_store_store,
)
from nominal_refactor_advisor.diff_base_reuse import (
    DiffCommitBaselineKey,
    DiffRootBaselineKey,
    _eligible_carry_forward_detectors,
    carry_forward_formatting_hash,
    carry_forward_pure_compact_detector_findings,
    relative_module_sources_digest,
)
from nominal_refactor_advisor.models import PatternId, RefactorFinding, SourceLocation
from nominal_refactor_advisor.source_identity import PythonSourcePathPolicy


def _parsed_module(
    path: Path,
    module_name: str,
    source: str,
    *,
    family_cache_dir: Path | None = None,
) -> ParsedModule:
    return ParsedModule(
        path=path,
        module_name=module_name,
        module=ast.parse(source),
        source=source,
        family_cache_dir=family_cache_dir,
    )


def test_focused_context_signature_isolates_report_local_families_from_other_files(
    tmp_path: Path,
) -> None:
    local_fam = AmbientGlobalRngMutationDetector.carry_forward_projection_families(
        same_report_roots=True
    )[0]
    target_path = tmp_path / "pkg" / "target.py"
    other_path = tmp_path / "pkg" / "other.py"
    target_path.parent.mkdir(parents=True, exist_ok=True)
    target_src = "def keep(x: int) -> int:\n    return x + 1\n"
    other_src_v1 = "def helper_a() -> int:\n    return 1\n"
    other_src_v2 = (
        "class CompletelyDifferent:\n    def helper_b(self) -> str:\n        return 'changed'\n"
    )
    target_path.write_text(target_src)
    other_path.write_text(other_src_v1)

    cache_dir = tmp_path / ".family_cache"
    m_target = _parsed_module(target_path, "pkg.target", target_src, family_cache_dir=cache_dir)
    m_other_v1 = _parsed_module(other_path, "pkg.other", other_src_v1, family_cache_dir=cache_dir)
    m_other_v2 = _parsed_module(other_path, "pkg.other", other_src_v2, family_cache_dir=cache_dir)

    def _focused_sig(target_mod: ParsedModule, other_mod: ParsedModule) -> str | None:
        cache = FamilyProjectionSignatureCache(
            ParsedModuleSet((target_mod, other_mod)),
            (tmp_path,),
            report_modules=ParsedModuleSet((target_mod,)),
            is_report_local_family=lambda fam: fam is local_fam,
        )
        cache.preload_families((local_fam,))
        return cache.focused_context_signature((local_fam,))

    sig_v1 = _focused_sig(m_target, m_other_v1)
    sig_v2 = _focused_sig(m_target, m_other_v2)
    assert sig_v1 is not None
    assert sig_v1 == sig_v2

    target_src_v2 = (
        "def keep(x: int) -> int:\n    if x:\n        return x + 2\n    return 0\n"
    )
    m_target_v2 = _parsed_module(
        target_path, "pkg.target", target_src_v2, family_cache_dir=cache_dir
    )
    assert _focused_sig(m_target_v2, m_other_v1) is not None


def test_family_projection_signature_cache_handles_more_than_four_uncached_modules(
    tmp_path: Path,
) -> None:
    global_fam = _AntiCheatSealDetector.carry_forward_projection_families(
        same_report_roots=True
    )[0]
    pkg = tmp_path / "pkg"
    pkg.mkdir(parents=True, exist_ok=True)
    modules = []
    for idx in range(8):
        p = pkg / f"m{idx}.py"
        src = f"def fn_{idx}(x: int) -> int:\n    return x + {idx}\n"
        p.write_text(src)
        modules.append(
            _parsed_module(p, f"pkg.m{idx}", src, family_cache_dir=tmp_path / ".family_cache")
        )
    cache = FamilyProjectionSignatureCache(ParsedModuleSet(tuple(modules)), (tmp_path,))
    cache.preload_families((global_fam,))
    assert cache.context_signature((global_fam,)) is not None


def test_carry_forward_top_comment_line_shift_preserves_zero_finding_detectors_and_rechecks_hitting_ones(
    tmp_path: Path,
) -> None:
    pkg = tmp_path / "pkg"
    pkg.mkdir(parents=True, exist_ok=True)
    target_path = pkg / "sample.py"
    base_src = "import random\n\ndef seed_global() -> None:\n    random.seed(1)\n"
    head_src = "# top-of-file comment shifting all line numbers by 1\n" + base_src
    target_path.write_text(head_src)

    base_mod = _parsed_module(target_path, "pkg.sample", base_src)
    head_mod = _parsed_module(target_path, "pkg.sample", head_src)
    assert base_mod.semantic_hash == head_mod.semantic_hash
    assert not base_mod.has_same_source_identity(head_mod)

    scope = AnalysisPathScope(analysis_roots=(tmp_path,), report_roots=(target_path,))
    config = DetectorConfig()
    eligible_ids = {
        detector_id
        for det in config.selected_detector_types(default_detector_types_for_analysis())
        if det.carry_forward_projection_families(same_report_roots=True)
        and (detector_id := det.effective_detector_id()) is not None
    }

    carried_empty = carry_forward_pure_compact_detector_findings(
        source_modules=ParsedModuleSet((head_mod,)),
        target_modules=ParsedModuleSet((base_mod,)),
        source_findings_raw=(),
        source_scope=scope,
        target_scope=scope,
        config=config,
    )
    assert set(carried_empty) == eligible_ids

    real_findings = tuple(
        AmbientGlobalRngMutationDetector().detect(
            ParsedModuleSet((head_mod,)),
            config,
        )
    )
    assert real_findings
    hitting_id = AmbientGlobalRngMutationDetector.effective_detector_id()
    assert hitting_id is not None and hitting_id in eligible_ids

    carried_with_hit = carry_forward_pure_compact_detector_findings(
        source_modules=ParsedModuleSet((head_mod,)),
        target_modules=ParsedModuleSet((base_mod,)),
        source_findings_raw=real_findings,
        source_scope=scope,
        target_scope=scope,
        config=config,
    )
    assert hitting_id not in carried_with_hit
    assert set(carried_with_hit) == eligible_ids - {hitting_id}



def _parsed_module_with_real_semantic_hash(
    path: Path,
    module_name: str,
    source: str,
) -> ParsedModule:
    return replace(
        _parsed_module(path, module_name, source),
        semantic_hash=semantic_python_source_hash(source),
    )


def test_carry_forward_formatting_hash_tolerates_top_level_shifts_but_detects_body_and_code_edits(
    tmp_path: Path,
) -> None:
    pkg = tmp_path / "pkg"
    pkg.mkdir(parents=True, exist_ok=True)
    target_path = pkg / "sample.py"
    base_src = (
        "import random\n"
        "\n"
        "def seed_global() -> None:\n"
        "    x = 1\n"
        "    random.seed(x)\n"
    )
    top_comment_src = "# top-of-file comment shifting all line numbers\n" + base_src
    top_blank_src = "\n\n" + base_src
    between_defs_src = base_src.replace("\ndef ", "\n# between defs\n\ndef ", 1)
    inside_body_blank_src = base_src.replace("    random.seed(x)", "\n    random.seed(x)", 1)
    code_change_src = base_src.replace("x = 1", "x = 2", 1)

    base_cf = carry_forward_formatting_hash(base_src)
    assert semantic_python_source_hash(base_src) != semantic_python_source_hash(top_comment_src)
    assert carry_forward_formatting_hash(top_comment_src) == base_cf
    assert carry_forward_formatting_hash(top_blank_src) == base_cf
    assert carry_forward_formatting_hash(between_defs_src) == base_cf
    assert carry_forward_formatting_hash(inside_body_blank_src) != base_cf
    assert carry_forward_formatting_hash(code_change_src) != base_cf

    target_path.write_text(top_comment_src)
    base_mod = _parsed_module_with_real_semantic_hash(target_path, "pkg.sample", base_src)
    head_mod = _parsed_module_with_real_semantic_hash(target_path, "pkg.sample", top_comment_src)
    assert base_mod.semantic_hash != head_mod.semantic_hash

    scope = AnalysisPathScope(analysis_roots=(tmp_path,), report_roots=(target_path,))
    config = DetectorConfig()
    eligible_ids = {
        detector_id
        for det in config.selected_detector_types(default_detector_types_for_analysis())
        if det.carry_forward_projection_families(same_report_roots=True)
        and (detector_id := det.effective_detector_id()) is not None
    }

    carried_empty = carry_forward_pure_compact_detector_findings(
        source_modules=ParsedModuleSet((head_mod,)),
        target_modules=ParsedModuleSet((base_mod,)),
        source_findings_raw=(),
        source_scope=scope,
        target_scope=scope,
        config=config,
    )
    assert set(carried_empty) == eligible_ids

    real_findings = tuple(
        AmbientGlobalRngMutationDetector().detect(
            ParsedModuleSet((head_mod,)),
            config,
        )
    )
    assert real_findings
    hitting_id = AmbientGlobalRngMutationDetector.effective_detector_id()
    assert hitting_id is not None and hitting_id in eligible_ids

    carried_with_hit = carry_forward_pure_compact_detector_findings(
        source_modules=ParsedModuleSet((head_mod,)),
        target_modules=ParsedModuleSet((base_mod,)),
        source_findings_raw=real_findings,
        source_scope=scope,
        target_scope=scope,
        config=config,
    )
    assert hitting_id not in carried_with_hit
    assert set(carried_with_hit) == eligible_ids - {hitting_id}


def test_carry_forward_skips_report_local_preload_when_only_non_target_files_differ(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pkg = tmp_path / "pkg"
    pkg.mkdir(parents=True, exist_ok=True)
    target_path = pkg / "target.py"
    other_path = pkg / "other.py"

    target_src = "def keep() -> int:\n    return 1\n"
    other_base_src = "def helper() -> int:\n    return 1\n"
    other_head_src = "def helper() -> int:\n    return 2\n"
    target_path.write_text(target_src)
    other_path.write_text(other_head_src)

    target_mod = _parsed_module_with_real_semantic_hash(target_path, "pkg.target", target_src)
    other_base = _parsed_module_with_real_semantic_hash(other_path, "pkg.other", other_base_src)
    other_head = _parsed_module_with_real_semantic_hash(other_path, "pkg.other", other_head_src)

    preloaded_families: list[tuple[type[CollectedFamily[object]], ...]] = []
    orig_preload = CollectedFamilyCacheContext.preload_families_batches

    def _recording_preload(
        modules: Sequence[ParsedModule],
        families: Sequence[type[CollectedFamily[object]]],
    ) -> None:
        fam_tuple = tuple(families)
        preloaded_families.append(fam_tuple)
        orig_preload(modules, families)

    monkeypatch.setattr(
        CollectedFamilyCacheContext,
        "preload_families_batches",
        staticmethod(_recording_preload),
    )

    scope = AnalysisPathScope(analysis_roots=(tmp_path,), report_roots=(target_path,))
    carry_forward_pure_compact_detector_findings(
        source_modules=ParsedModuleSet((target_mod, other_head)),
        target_modules=ParsedModuleSet((target_mod, other_base)),
        source_findings_raw=(),
        source_scope=scope,
        target_scope=scope,
        config=DetectorConfig(),
    )

    report_local_sample = set(AmbientGlobalRngMutationDetector.compact_projection_families())
    assert report_local_sample
    assert preloaded_families
    for fam_batch in preloaded_families:
        assert report_local_sample.isdisjoint(fam_batch)


def test_diff_baseline_store_latest_prior_round_trip_and_isolation(tmp_path: Path) -> None:
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "target.py").write_text("x = 1\n", encoding="utf-8")
    policy = PythonSourcePathPolicy()
    base_commit = DiffCommitBaselineKey.from_base_snapshot(
        fork_point="1111111111111111111111111111111111111111",
        repo_root=tmp_path,
        base_scope=AnalysisPathScope(analysis_roots=(pkg,), report_roots=(pkg / "target.py",)),
        base_modules=parse_python_modules(pkg, source_policy=policy),
        declaration_names=("pyproject.toml",),
        config=DetectorConfig(),
        source_policy=policy,
        code="code_v1",
    )

    def _make_key(
        fork_point: str,
        *,
        base_sources: str = "src_a",
        declarations: str = "decl_a",
        report_root: str | None = "pkg/target.py",
    ) -> DiffRootBaselineKey:
        return DiffRootBaselineKey(
            commit=replace(
                base_commit,
                fork_point=fork_point,
                base_sources=base_sources,
                declarations=declarations,
            ),
            report_root=report_root,
        )

    cache_dir = tmp_path / "cache"
    key_c1 = _make_key("1111111111111111111111111111111111111111", base_sources="src_c1")
    key_c2 = _make_key("2222222222222222222222222222222222222222", base_sources="src_c2")
    diff_baseline_store_store(cache_dir, key_c1, ())

    loaded = diff_baseline_store_load_latest_prior(cache_dir, key_c2)
    assert loaded is not None
    saved_key, saved_findings = loaded
    assert saved_key == key_c1
    assert saved_findings == ()

    # Same fork_point must not return itself as a prior commit.
    assert diff_baseline_store_load_latest_prior(cache_dir, key_c1) is None
    # Different declarations or report_root must isolate to separate latest slots.
    assert (
        diff_baseline_store_load_latest_prior(
            cache_dir,
            _make_key("2222222222222222222222222222222222222222", declarations="decl_b"),
        )
        is None
    )
    assert (
        diff_baseline_store_load_latest_prior(
            cache_dir,
            _make_key("2222222222222222222222222222222222222222", report_root="pkg/other.py"),
        )
        is None
    )


def test_cross_commit_baseline_carry_forward_reuses_prior_commit_when_unrelated_file_changes(
    tmp_path: Path,
) -> None:
    def _git(*args: str) -> str:
        res = subprocess.run(
            ("git", "-C", str(tmp_path), *args),
            capture_output=True,
            text=True,
            check=True,
        )
        return res.stdout.strip()

    _git("init")
    _git("config", "user.email", "test@example.com")
    _git("config", "user.name", "Test User")

    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    target = pkg / "target.py"
    other = pkg / "other.py"
    target.write_text("def alpha(x: int) -> int:\n    return x + 1\n", encoding="utf-8")
    other.write_text("def beta(y: int) -> int:\n    return y + 2\n", encoding="utf-8")
    _git("add", ".")
    _git("commit", "-m", "c1")
    c1 = _git("rev-parse", "HEAD")

    policy = PythonSourcePathPolicy()
    c1_modules = parse_python_modules(pkg, source_policy=policy)
    c1_digest = relative_module_sources_digest(c1_modules, (pkg,))

    # Move origin/main to c2 by editing only unrelated `other.py`.
    other.write_text(
        "def beta(y: int) -> int:\n    return y + 99\n\ndef gamma(z: int) -> int:\n    return z * 2\n",
        encoding="utf-8",
    )
    _git("add", ".")
    _git("commit", "-m", "c2")
    c2 = _git("rev-parse", "HEAD")

    c2_modules = parse_python_modules(pkg, source_policy=policy)
    projected_c1 = _project_prior_commit_modules(
        tmp_path,
        c2_modules,
        (pkg,),
        policy,
        prior_commit=c1,
        target_commit=c2,
        expected_base_sources=c1_digest,
    )
    assert projected_c1 is not None
    assert relative_module_sources_digest(projected_c1, (pkg,)) == c1_digest

    # Mismatched expected digest must fail closed.
    assert (
        _project_prior_commit_modules(
            tmp_path,
            c2_modules,
            (pkg,),
            policy,
            prior_commit=c1,
            target_commit=c2,
            expected_base_sources="wrong_digest",
        )
        is None
    )

    scope = AnalysisPathScope(analysis_roots=(pkg,), report_roots=(target,))
    carried = carry_forward_pure_compact_detector_findings(
        source_modules=projected_c1,
        target_modules=c2_modules,
        source_findings_raw=(),
        source_scope=scope,
        target_scope=scope,
        config=DetectorConfig(),
        source_findings_repo_root=tmp_path,
    )
    assert AmbientGlobalRngMutationDetector.effective_detector_id() in carried




def _single_file_scope(root: Path, target: Path) -> AnalysisPathScope:
    return AnalysisPathScope(analysis_roots=(root,), report_roots=(target,))

def test_carry_forward_gate_short_circuit_skips_gated_out_families_and_respects_excludes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When the highest-fan-out repo-wide family mismatches, carry-forward must
    not preload families exclusive to gated-out detectors, and exclude_detector_ids
    must omit already-carried detectors."""
    repo = tmp_path / "repo"
    repo.mkdir()
    target_code = "def keep() -> int:\n    return 1\n"
    (repo / "target.py").write_text(target_code, encoding="utf-8")
    (repo / "other.py").write_text("class Alpha:\n    x: int = 1\n", encoding="utf-8")
    src_modules = parse_python_modules(repo)

    (repo / "other.py").write_text("class Beta:\n    y: str = 'b'\n", encoding="utf-8")
    dst_modules = parse_python_modules(repo)

    src_scope = _single_file_scope(repo, repo / "target.py")
    dst_scope = src_scope

    eligible = _eligible_carry_forward_detectors(DetectorConfig(), same_report_roots=True)
    cmp_exclusive_families = {
        family
        for _, fams in eligible
        if CompactModuleClassProjectionFamily in fams
        for family in fams
        if family is not CompactModuleClassProjectionFamily
    } - {
        family
        for _, fams in eligible
        if CompactModuleClassProjectionFamily not in fams
        for family in fams
    }
    assert cmp_exclusive_families

    preloaded_batches: list[tuple[type[CollectedFamily], ...]] = []
    orig_preload = CollectedFamilyCacheContext.preload_families_batches

    def _recording_preload(
        modules: Sequence[ParsedModule] | ParsedModuleSet,
        families: Sequence[type[CollectedFamily]],
    ) -> None:
        preloaded_batches.append(tuple(families))
        orig_preload(modules, families)

    monkeypatch.setattr(
        CollectedFamilyCacheContext,
        "preload_families_batches",
        staticmethod(_recording_preload),
    )

    carried = carry_forward_pure_compact_detector_findings(
        source_modules=src_modules,
        target_modules=dst_modules,
        source_findings_raw=(),
        source_scope=src_scope,
        target_scope=dst_scope,
        config=DetectorConfig(),
    )
    assert carried
    assert preloaded_batches[0] == (CompactModuleClassProjectionFamily,)
    all_preloaded = {fam for batch in preloaded_batches for fam in batch}
    assert all_preloaded.isdisjoint(cmp_exclusive_families)

    excluded = frozenset(list(carried)[:3])
    carried_with_exclude = carry_forward_pure_compact_detector_findings(
        source_modules=src_modules,
        target_modules=dst_modules,
        source_findings_raw=(),
        source_scope=src_scope,
        target_scope=dst_scope,
        config=DetectorConfig(),
        exclude_detector_ids=excluded,
    )
    assert set(carried_with_exclude).isdisjoint(excluded)
    assert set(carried_with_exclude) == set(carried) - excluded


def test_with_source_and_projection_reuse_semantic_hash_store_lazily(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Git-projected modules reuse semantic_hash_store lazily without ast.parse or structural_ast_hash."""
    parse_cache = ParseCacheDirectory(
        parse_cache_dir=tmp_path / "parse-cache",
        use_parse_cache=True,
    )
    family_cache_dir = parse_cache.collected_family_cache_dir
    assert family_cache_dir is not None
    assert (
        ParseCacheDirectory.from_collected_family_cache_dir(family_cache_dir).parse_cache_dir
        == parse_cache.parse_cache_dir
    )

    mod_path = tmp_path / "pkg" / "mod.py"
    new_path = tmp_path / "pkg" / "added.py"
    original_src = "class Alpha:\n    def run(self) -> int:\n        return 1\n"
    replacement_src = "class Alpha:\n    def run(self) -> int:\n        return 2\n"

    head_module = _parsed_module(
        mod_path,
        "pkg.mod",
        original_src,
        family_cache_dir=family_cache_dir,
    )
    first = head_module.with_source(replacement_src, persist_cache=True)
    expected_hash = semantic_python_source_hash(replacement_src)
    assert first.semantic_hash == expected_hash
    assert first.resolved_semantic_hash == expected_hash

    def _forbid_parse(*args: object, **kwargs: object) -> ast.Module:
        raise AssertionError("ast.parse must not run on warm semantic_hash_store hit")

    def _forbid_structural_hash(*args: object, **kwargs: object) -> str:
        raise AssertionError("structural_ast_hash must not run when semantic_hash is populated")

    monkeypatch.setattr(ast, "parse", _forbid_parse)
    monkeypatch.setattr(ast_tools, "structural_ast_hash", _forbid_structural_hash)

    second = head_module.with_source(replacement_src, persist_cache=True)
    assert second.semantic_hash == expected_hash
    assert second.resolved_semantic_hash == expected_hash

    projection = ParsedModuleSourceProjection(
        modules=(head_module,),
        source_overlay_by_file_path={str(new_path): replacement_src},
        analysis_roots=(tmp_path,),
        persist_cache=True,
    )
    created = projection.created_modules
    assert len(created) == 1
    assert created[0].semantic_hash == expected_hash
    assert created[0].resolved_semantic_hash == expected_hash


def test_carry_forward_fails_closed_when_both_semantic_hashes_are_none(
    tmp_path: Path,
) -> None:
    """None == None on semantic_hash must never classify semantic edits as formatting-only."""
    mod_path = tmp_path / "pkg" / "mod.py"
    src_v1 = "class Alpha:\n    def old_method(self) -> int:\n        return 1\n"
    src_v2 = "class Alpha:\n    def new_method(self) -> int:\n        return 2\n"
    m_v1 = _parsed_module(mod_path, "pkg.mod", src_v1, family_cache_dir=None)
    m_v2 = _parsed_module(mod_path, "pkg.mod", src_v2, family_cache_dir=None)
    assert m_v1.semantic_hash is None
    assert m_v2.semantic_hash is None

    src_modules = ParsedModuleSet.of((m_v1,))
    dst_modules = ParsedModuleSet.of((m_v2,))
    scope = _single_file_scope(mod_path, tmp_path)

    carried = carry_forward_pure_compact_detector_findings(
        source_modules=src_modules,
        target_modules=dst_modules,
        source_findings_raw=(),
        source_scope=scope,
        target_scope=scope,
        config=DetectorConfig(),
    )
    eligible = _eligible_carry_forward_detectors(DetectorConfig(), same_report_roots=True)
    class_projection_detectors = {
        detector_id
        for detector_id, families in eligible
        if CompactModuleClassProjectionFamily in families
    }
    assert class_projection_detectors
    assert set(carried).isdisjoint(class_projection_detectors)



_MULTI_FILE_ROOTS: tuple[str, ...] = ("pkg/a.py", "pkg/b.py")


def _commit_key(tmp_path: Path, fork_point: str) -> DiffCommitBaselineKey:
    pkg = tmp_path / "repo" / "pkg"
    pkg.mkdir(parents=True, exist_ok=True)
    target = pkg / "a.py"
    if not target.exists():
        target.write_text("x = 1\n", encoding="utf-8")
    policy = PythonSourcePathPolicy()
    base = DiffCommitBaselineKey.from_base_snapshot(
        fork_point=fork_point,
        repo_root=tmp_path / "repo",
        base_scope=AnalysisPathScope(analysis_roots=(pkg,), report_roots=(target,)),
        base_modules=parse_python_modules(pkg, source_policy=policy),
        declaration_names=("pyproject.toml",),
        config=DetectorConfig(),
        source_policy=policy,
        code="code_v1",
    )
    return replace(base, fork_point=fork_point, base_sources=f"src-{fork_point}")


def _sample_finding(file_path: str, symbol: str) -> RefactorFinding:
    return RefactorFinding(
        pattern_id=next(iter(PatternId)),
        title=f"finding {symbol}",
        why="test reason",
        capability_gap="test gap",
        relation_context="test relation",
        detector_id="test_det",
        summary=f"finding {symbol} in {file_path}",
        evidence=(SourceLocation(file_path=file_path, line=1, symbol=symbol),),
    )


def test_diff_baseline_store_load_latest_prior_falls_back_to_covering_ancestor(
    tmp_path: Path,
) -> None:
    """A leaf file never audited on a prior commit slices from a cached covering ancestor."""
    cache_dir = tmp_path / "cache"
    commit_v1 = _commit_key(tmp_path, "commit-v1")
    commit_v2 = _commit_key(tmp_path, "commit-v2")
    f_a = _sample_finding("pkg/a.py", "Alpha")
    f_b = _sample_finding("pkg/b.py", "Beta")
    diff_baseline_store_store(
        cache_dir,
        DiffRootBaselineKey(commit=commit_v1, report_root="pkg"),
        (f_a, f_b),
    )

    loaded = diff_baseline_store_load_latest_prior(
        cache_dir,
        DiffRootBaselineKey(commit=commit_v2, report_root="pkg/b.py"),
    )
    assert loaded is not None
    prior_key, prior_findings = loaded
    assert prior_key == DiffRootBaselineKey(commit=commit_v1, report_root="pkg/b.py")
    assert prior_findings == (f_b,)


def test_diff_baseline_store_load_latest_prior_ancestor_fallback_skips_same_commit(
    tmp_path: Path,
) -> None:
    """Same-commit covering ancestor must never be returned as a prior-commit baseline."""
    cache_dir = tmp_path / "cache"
    commit_v2 = _commit_key(tmp_path, "commit-v2")
    diff_baseline_store_store(
        cache_dir,
        DiffRootBaselineKey(commit=commit_v2, report_root=None),
        (_sample_finding("pkg/b.py", "Beta"),),
    )

    assert (
        diff_baseline_store_load_latest_prior(
            cache_dir,
            DiffRootBaselineKey(commit=commit_v2, report_root="pkg/b.py"),
        )
        is None
    )


def test_diff_baseline_store_load_shared_prior_resolves_mixed_recency_multi_file(
    tmp_path: Path,
) -> None:
    """Multi-file prior lookup finds a single prior commit covering all requested roots."""
    cache_dir = tmp_path / "cache"
    commit_v1 = _commit_key(tmp_path, "commit-v1")
    commit_v2 = _commit_key(tmp_path, "commit-v2")
    commit_v3 = _commit_key(tmp_path, "commit-v3")
    f_a_v1 = _sample_finding("pkg/a.py", "AlphaV1")
    f_b_v1 = _sample_finding("pkg/b.py", "BetaV1")
    f_c_v1 = _sample_finding("pkg/c.py", "GammaV1")
    f_a_v2 = _sample_finding("pkg/a.py", "AlphaV2")

    # commit_v1 cached whole pkg (covering pkg/a.py, pkg/b.py, pkg/c.py).
    diff_baseline_store_store(
        cache_dir,
        DiffRootBaselineKey(commit=commit_v1, report_root="pkg"),
        (f_a_v1, f_b_v1, f_c_v1),
    )
    # commit_v2 cached only pkg/a.py (more recent for pkg/a.py, but missing pkg/b.py).
    diff_baseline_store_store(
        cache_dir,
        DiffRootBaselineKey(commit=commit_v2, report_root="pkg/a.py"),
        (f_a_v2,),
    )

    loaded = diff_baseline_store_load_shared_prior(
        cache_dir,
        commit_v3,
        _MULTI_FILE_ROOTS,
    )
    assert loaded is not None
    prior_commit, prior_findings = loaded
    assert prior_commit == commit_v1
    assert set(prior_findings) == {f_a_v1, f_b_v1}


def test_diff_baseline_store_load_shared_prior_fails_closed_on_uncovered_root(
    tmp_path: Path,
) -> None:
    """Multi-file prior lookup fails closed when no single prior commit covers all roots."""
    cache_dir = tmp_path / "cache"
    commit_v1 = _commit_key(tmp_path, "commit-v1")
    commit_v2 = _commit_key(tmp_path, "commit-v2")
    commit_v3 = _commit_key(tmp_path, "commit-v3")

    diff_baseline_store_store(
        cache_dir,
        DiffRootBaselineKey(commit=commit_v1, report_root="pkg/a.py"),
        (_sample_finding("pkg/a.py", "Alpha"),),
    )
    diff_baseline_store_store(
        cache_dir,
        DiffRootBaselineKey(commit=commit_v2, report_root="pkg/b.py"),
        (_sample_finding("pkg/b.py", "Beta"),),
    )

    assert (
        diff_baseline_store_load_shared_prior(
            cache_dir, commit_v3, _MULTI_FILE_ROOTS
        )
        is None
    )
    assert (
        diff_baseline_store_load_shared_prior(
            cache_dir, commit_v3, ("pkg/a.py", "pkg/never.py")
        )
        is None
    )



def test_reclaim_diff_base_memory_uses_gen1_below_rss_floor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Below the RSS floor, diff-base reclamation runs a fast gen-1 sweep instead of full gen-2."""
    gc_calls: list[tuple[int, ...]] = []
    heap_releases: list[int] = []

    def _record_gc(*args: int) -> int:
        gc_calls.append(args)
        return 0

    def _record_release() -> None:
        heap_releases.append(1)

    monkeypatch.setattr(
        diff_base_mod.NraHostProcesses,
        "current_rss_kib",
        classmethod(lambda cls: _DIFF_BASE_FULL_GC_RSS_FLOOR_KIB - 1024),
    )
    monkeypatch.setattr(diff_base_mod.gc, "collect", _record_gc)
    monkeypatch.setattr(diff_base_mod, "release_process_heap_pages", _record_release)

    _reclaim_diff_base_memory()
    assert gc_calls == [(1,)]
    assert heap_releases == [1]


def test_reclaim_diff_base_memory_fails_closed_to_full_gc_at_floor_or_unknown_rss(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """At/above the RSS floor or when RSS is unavailable (0), full gen-2 GC must run."""
    gc_calls: list[tuple[int, ...]] = []
    heap_releases: list[int] = []

    def _record_gc(*args: int) -> int:
        gc_calls.append(args)
        return 0

    def _record_release() -> None:
        heap_releases.append(1)

    monkeypatch.setattr(diff_base_mod.gc, "collect", _record_gc)
    monkeypatch.setattr(diff_base_mod, "release_process_heap_pages", _record_release)

    for rss_value in (_DIFF_BASE_FULL_GC_RSS_FLOOR_KIB, 0):
        gc_calls.clear()
        heap_releases.clear()
        monkeypatch.setattr(
            diff_base_mod.NraHostProcesses,
            "current_rss_kib",
            classmethod(lambda cls, v=rss_value: v),
        )

        _reclaim_diff_base_memory()
        assert gc_calls == [()]
        assert heap_releases == [1]



def test_formatting_fast_reject_skips_tokenizer_on_semantic_edit_and_caches_hits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Lane C Slice 7: semantic edits fast-reject without tokenizing; hits cache by signature."""

    reuse_mod._FORMATTING_HASH_BY_SIGNATURE.clear()
    calls = 0
    orig_hash = reuse_mod.carry_forward_formatting_hash

    def _counting_hash(source: str) -> str:
        nonlocal calls
        calls += 1
        return orig_hash(source)

    monkeypatch.setattr(reuse_mod, "carry_forward_formatting_hash", _counting_hash)

    base_src = "def f(x: int) -> int:\n    return x + 1\n"
    semantic_src = "def f(x: int) -> int:\n    return x + 2\n"
    comment_src = "# top comment\n\ndef f(x: int) -> int:\n    return x + 1\n"

    m_base = _parsed_module(tmp_path / "base.py", "base", base_src)
    m_sem = _parsed_module(tmp_path / "sem.py", "sem", semantic_src)
    m_com = _parsed_module(tmp_path / "com.py", "com", comment_src)

    assert reuse_mod._have_same_carry_forward_formatting(m_base, m_sem) is False
    assert calls == 0

    assert reuse_mod._have_same_carry_forward_formatting(m_base, m_com) is True
    assert calls == 2

    # Second call with same source_signatures hits the signature cache (0 new tokenizations).
    assert reuse_mod._have_same_carry_forward_formatting(m_base, m_com) is True
    assert calls == 2


def test_formatting_fast_reject_fails_closed_on_hash_in_string_backslash_and_body_blank(
    tmp_path: Path,
) -> None:
    """Lane C Slice 7 fail-closed: `#` in strings, body blank lines, and `\\` continuations defer to exact tokenizer."""

    reuse_mod._FORMATTING_HASH_BY_SIGNATURE.clear()

    def _pair(src_a: str, src_b: str, prefix: str) -> tuple[ParsedModule, ParsedModule]:
        return (
            _parsed_module(tmp_path / f"{prefix}_a.py", f"{prefix}_a", src_a),
            _parsed_module(tmp_path / f"{prefix}_b.py", f"{prefix}_b", src_b),
        )

    # 1. Difference after `#` inside a string literal must NOT be treated as formatting-only.
    ma, mb = _pair('X = "hello # world"\n', 'X = "hello # mars"\n', "str_hash")
    assert reuse_mod._have_same_carry_forward_formatting(ma, mb) is False

    # 2. Blank line inside an indented function body changes line_delta -> must return False.
    ma, mb = _pair(
        "def f() -> int:\n    x = 1\n    return x\n",
        "def f() -> int:\n    x = 1\n\n    return x\n",
        "body_blank",
    )
    assert reuse_mod._have_same_carry_forward_formatting(ma, mb) is False

    # 3. Backslash line continuation defers to exact tokenizer (no unsound fast-reject).
    ma, mb = _pair("X = 1\n", "X = \\\n    1\n", "backslash")
    assert reuse_mod._have_same_carry_forward_formatting(ma, mb) == (
        reuse_mod.carry_forward_formatting_hash(ma.source)
        == reuse_mod.carry_forward_formatting_hash(mb.source)
    )


def test_family_items_match_prioritizes_in_memory_and_smallest_pairs_before_large_uncached(
    tmp_path: Path,
) -> None:
    """Lane C Slice 7: mismatching small or in-memory pairs short-circuit before collecting large uncached files."""

    large_body = "\n".join(f"class Big{i}:\n    x: int = {i}" for i in range(40)) + "\n"
    m_large_a = _parsed_module(tmp_path / "a_large.py", "a_large", large_body)
    m_large_b = _parsed_module(tmp_path / "a_large_b.py", "a_large", large_body)
    m_small_a = _parsed_module(
        tmp_path / "z_small.py", "z_small", "class Small:\n    a: int = 1\n"
    )
    m_small_b = _parsed_module(
        tmp_path / "z_small_b.py",
        "z_small",
        "class Small:\n    a: int = 1\n    b: int = 2\n",
    )

    matched = reuse_mod._family_items_match_across_diff(
        CompactModuleClassProjectionFamily,
        [(m_large_a, m_large_b), (m_small_a, m_small_b)],
        skip_disk_cache_read=True,
    )
    assert matched is False
    # Small pair mismatched first -> huge pair was NEVER collected.
    assert m_large_a.in_memory_family_batch(CompactModuleClassProjectionFamily) is None
    assert m_large_b.in_memory_family_batch(CompactModuleClassProjectionFamily) is None
    assert m_small_a.in_memory_family_batch(CompactModuleClassProjectionFamily) is not None

    # Preload a mismatching large pair into memory and verify it runs BEFORE an uncached small pair.
    m_large_b2 = _parsed_module(
        tmp_path / "a_large_b2.py",
        "a_large",
        large_body + "class Extra:\n    pass\n",
    )
    m_large_a.family_batch(CompactModuleClassProjectionFamily, skip_disk_cache_read=True)
    m_large_b2.family_batch(CompactModuleClassProjectionFamily, skip_disk_cache_read=True)

    m_small_a2 = _parsed_module(
        tmp_path / "z_small2.py", "z_small", "class Small:\n    a: int = 1\n"
    )
    m_small_b2 = _parsed_module(
        tmp_path / "z_small_b2.py",
        "z_small",
        "class Small:\n    a: int = 1\n    b: int = 2\n",
    )
    matched2 = reuse_mod._family_items_match_across_diff(
        CompactModuleClassProjectionFamily,
        [(m_small_a2, m_small_b2), (m_large_a, m_large_b2)],
        skip_disk_cache_read=True,
    )
    assert matched2 is False
    assert m_small_a2.in_memory_family_batch(CompactModuleClassProjectionFamily) is None
