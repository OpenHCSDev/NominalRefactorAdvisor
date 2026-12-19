from __future__ import annotations

import ast
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import pytest

from nominal_refactor_advisor.analysis import (
    AnalysisPathScope,
    default_detector_types_for_analysis,
)
from nominal_refactor_advisor.ast_tools import (
    CollectedFamily,
    CollectedFamilyCacheContext,
    ParsedModule,
    ParsedModuleSet,
    semantic_python_source_hash,
)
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
from nominal_refactor_advisor.diff_base_reuse import (
    carry_forward_formatting_hash,
    carry_forward_pure_compact_detector_findings,
)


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
