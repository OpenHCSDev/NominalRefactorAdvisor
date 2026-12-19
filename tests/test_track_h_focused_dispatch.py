"""Tests for Track H exact focused-scope narrowing in IncrementalAnalysisCacheResolver."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import ClassVar

import pytest

from nominal_refactor_advisor.analysis import (
    AnalysisPathScope,
    DetectorConfig,
    FocusedCompactScopeContext,
    IncrementalAnalysisCacheResolver,
    IssueDetector,
    SemanticDescentGraphAnalysisSource,
    analyze_modules_with_cache,
)
from nominal_refactor_advisor.analysis_cache import (
    AnalysisCacheIdentity,
    AnalysisFindingCache,
)
from nominal_refactor_advisor.ast_tools import (
    CollectedFamily,
    ParsedModuleSet,
    parse_python_module_roots,
)
from nominal_refactor_advisor.class_identity_observations import DeclaredIdentityFamily
from nominal_refactor_advisor.models import RefactorFinding


class _TrackHEmptyNarrowingDetector(IssueDetector):
    """Narrowing detector that proves zero findings via {} and must never execute."""

    detector_id: ClassVar[str] = "track_h_empty_narrowing"
    requires_full_context: ClassVar[bool] = True
    narrows_focused_context: ClassVar[bool] = True
    executed: ClassVar[bool] = False

    @classmethod
    def compact_projection_families(cls) -> tuple[type[CollectedFamily], ...]:
        return (DeclaredIdentityFamily,)

    @classmethod
    def focused_context_modules_by_family(
        cls,
        scope: FocusedCompactScopeContext,
    ) -> Mapping[type[CollectedFamily], frozenset[str] | None] | None:
        return {}

    def detect_focused_report_scope(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
        includes_report_path: Callable[[Path], bool],
    ) -> list[RefactorFinding]:
        type(self).executed = True
        return []

    def detect(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
    ) -> list[RefactorFinding]:
        type(self).executed = True
        return []


class _TrackHSubsetNarrowingDetector(IssueDetector):
    """Narrowing detector that requests only one specific dependency module."""

    detector_id: ClassVar[str] = "track_h_subset_narrowing"
    requires_full_context: ClassVar[bool] = True
    narrows_focused_context: ClassVar[bool] = True
    requested_dependency: ClassVar[str] = "dep_needed"

    @classmethod
    def compact_projection_families(cls) -> tuple[type[CollectedFamily], ...]:
        return (DeclaredIdentityFamily,)

    @classmethod
    def focused_context_modules_by_family(
        cls,
        scope: FocusedCompactScopeContext,
    ) -> Mapping[type[CollectedFamily], frozenset[str] | None] | None:
        return {DeclaredIdentityFamily: frozenset({cls.requested_dependency})}

    def detect_focused_report_scope(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
        includes_report_path: Callable[[Path], bool],
    ) -> list[RefactorFinding]:
        return []

    def detect(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
    ) -> list[RefactorFinding]:
        return []


def _make_sample_repo(tmp_path: Path) -> tuple[Path, Path, ParsedModuleSet]:
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    target = pkg / "target.py"
    target.write_text("def greet(name: str) -> str:\n    return name\n", encoding="utf-8")
    (pkg / "dep_needed.py").write_text("VALUE = 1\n", encoding="utf-8")
    (pkg / "unrelated_a.py").write_text("A = 1\n", encoding="utf-8")
    (pkg / "unrelated_b.py").write_text("B = 2\n", encoding="utf-8")
    modules = parse_python_module_roots((pkg,))
    return pkg, target, modules


def _build_resolver(
    pkg: Path,
    modules: ParsedModuleSet,
    scope: AnalysisPathScope,
    cache_dir: Path,
    detector_types: tuple[type[IssueDetector], ...],
) -> IncrementalAnalysisCacheResolver:
    config = DetectorConfig()
    cache_identity = AnalysisCacheIdentity.from_modules(
        roots=(pkg,),
        modules=modules.modules,
        config=config,
    )
    resolver = IncrementalAnalysisCacheResolver(
        cache_identity=cache_identity,
        modules=modules,
        config=config,
        analysis_cache=AnalysisFindingCache(cache_dir),
        analysis_workers=2,
        semantic_descent_source=SemanticDescentGraphAnalysisSource(),
        report_scope=scope,
    )
    resolver._detector_types = detector_types
    return resolver


def test_empty_narrowing_detector_skipped_before_dispatch(tmp_path: Path) -> None:
    pkg, target, modules = _make_sample_repo(tmp_path)
    scope = AnalysisPathScope(analysis_roots=(pkg,), report_roots=(target,))
    _TrackHEmptyNarrowingDetector.executed = False

    resolver = _build_resolver(
        pkg,
        modules,
        scope,
        tmp_path / "cache",
        (_TrackHEmptyNarrowingDetector,),
    )
    narrowings = resolver._focused_narrowings_for_detectors(
        (_TrackHEmptyNarrowingDetector,)
    )
    assert narrowings == {_TrackHEmptyNarrowingDetector: {}}
    # Only target module was collected to compute scope_context; unrelated modules were not prewarmed.
    materialized = {
        m.path.name
        for m in modules.modules
        if m.has_family_batch(DeclaredIdentityFamily)
    }
    assert materialized <= {"target.py"}
    assert _TrackHEmptyNarrowingDetector.executed is False


def test_subset_narrowing_prewarms_only_requested_and_target_modules(tmp_path: Path) -> None:
    pkg, target, modules = _make_sample_repo(tmp_path)
    scope = AnalysisPathScope(analysis_roots=(pkg,), report_roots=(target,))
    dep_mod_name = next(
        m.module_name for m in modules.modules if m.path.name == "dep_needed.py"
    )
    _TrackHSubsetNarrowingDetector.requested_dependency = dep_mod_name

    resolver = _build_resolver(
        pkg,
        modules,
        scope,
        tmp_path / "cache",
        (_TrackHSubsetNarrowingDetector,),
    )
    resolver._prewarm_focused_detector_families((_TrackHSubsetNarrowingDetector,))

    materialized = {
        m.path.name
        for m in modules.modules
        if m.has_family_batch(DeclaredIdentityFamily)
    }
    assert "dep_needed.py" in materialized
    assert "target.py" in materialized
    assert "unrelated_a.py" not in materialized
    assert "unrelated_b.py" not in materialized


def test_focused_narrowing_preserves_exact_findings_parity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pkg = tmp_path / "parity_pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    target = pkg / "mod.py"
    target.write_text(
        "class Base:\n"
        "    def run(self) -> int:\n"
        "        return 1\n\n"
        "class Sub(Base):\n"
        "    pass\n\n"
        "def helper(x: object) -> bool:\n"
        "    if isinstance(x, Base):\n"
        "        return True\n"
        "    return False\n",
        encoding="utf-8",
    )
    (pkg / "other.py").write_text("X = 42\n", encoding="utf-8")
    scope = AnalysisPathScope(analysis_roots=(pkg,), report_roots=(target,))

    modules_narrowed = parse_python_module_roots((pkg,))
    res_narrowed = analyze_modules_with_cache(
        (pkg,),
        modules_narrowed,
        analysis_cache_dir=tmp_path / "cache_narrowed",
        report_scope=scope,
        analysis_workers=1,
    )

    monkeypatch.setattr(
        IncrementalAnalysisCacheResolver,
        "_focused_narrowings_for_detectors",
        lambda self, detector_types: {},
    )
    modules_full = parse_python_module_roots((pkg,))
    res_full = analyze_modules_with_cache(
        (pkg,),
        modules_full,
        analysis_cache_dir=tmp_path / "cache_full",
        report_scope=scope,
        analysis_workers=1,
    )

    def _keys(
        findings: tuple[RefactorFinding, ...] | list[RefactorFinding],
    ) -> list[tuple[str, str, tuple[tuple[str, int], ...]]]:
        return sorted(
            (
                f.detector_id,
                f.summary,
                tuple((str(e.file_path), int(e.line)) for e in f.evidence),
            )
            for f in findings
        )

    assert _keys(res_narrowed.findings) == _keys(res_full.findings)
