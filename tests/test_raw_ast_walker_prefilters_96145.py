"""Regression tests for raw-AST-walker source prefilters and transient_ast()."""

from __future__ import annotations

import ast
from pathlib import Path

from nominal_refactor_advisor.ast_tools import ParsedModule, ParsedModuleSet
from nominal_refactor_advisor.detectors._base import DetectorConfig
from nominal_refactor_advisor.detectors._literal_sentinel import (
    LiteralSentinelCoercionDetector,
)
from nominal_refactor_advisor.detectors._runtime import (
    MirroredImportFallbackDetector,
)
from nominal_refactor_advisor.detectors._mode_bag_and_sibling_predicate import (
    ModeBagParametersDetector,
    RepeatedSiblingPredicateDetector,
)
from nominal_refactor_advisor.detectors._repeated_sequence_index import (
    RepeatedSequenceIndexInLoopDetector,
)
from nominal_refactor_advisor.detectors._silent_fallbacks import (
    ManualWireCodecDetector,
    SilentExceptionFallbackDetector,
    SilentMissingPathFallbackDetector,
    SubclassLookupFamilyDetector,
)
from nominal_refactor_advisor.detectors._stratum_boundary import (
    StratumBoundaryViolationDetector,
)


def _make_lazy_module(path: Path, module_name: str, source: str) -> ParsedModule:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source, encoding="utf-8")
    mod = ParsedModule(path, module_name, ast.parse(source), source)
    mod.release_transient_ast_caches()
    assert "module" not in mod.__dict__
    return mod


def test_literal_sentinel_skips_nonmatching_and_uses_transient_ast(tmp_path: Path) -> None:
    plain = _make_lazy_module(
        tmp_path / "plain.py",
        "plain",
        "def helper(x: int) -> int:\n    return x + 1\n",
    )
    matching = _make_lazy_module(
        tmp_path / "record.py",
        "record",
        (
            "from typing import Optional\n"
            "class Record:\n"
            "    mode: Optional[str] = None\n"
            "    def effective_mode(self) -> str:\n"
            '        return self.mode or "auto"\n'
        ),
    )
    module_set = ParsedModuleSet((plain, matching))
    findings = LiteralSentinelCoercionDetector().detect(module_set, DetectorConfig())
    assert len(findings) == 1
    assert "module" not in plain.__dict__
    assert "module" not in matching.__dict__


def test_stratum_boundary_skips_importless_modules_and_preserves_hits(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text(
        (
            "[tool.nominal-refactor-advisor.strata.L1_core]\n"
            'modules = ["core"]\n'
            "allows = []\n\n"
            "[tool.nominal-refactor-advisor.strata.L2_ui]\n"
            'modules = ["ui"]\n'
            'allows = ["L1_core"]\n'
        ),
        encoding="utf-8",
    )
    importless = _make_lazy_module(
        tmp_path / "core" / "constants.py",
        "core.constants",
        "ANSWER = 42\n",
    )
    ui_mod = _make_lazy_module(
        tmp_path / "ui" / "widget.py",
        "ui.widget",
        "class Widget:\n    pass\n",
    )
    # Clean repo with strata configured: no module has imports, so none are parsed.
    clean_set = ParsedModuleSet((importless, ui_mod))
    assert StratumBoundaryViolationDetector().detect(clean_set, DetectorConfig()) == []
    assert "module" not in importless.__dict__
    assert "module" not in ui_mod.__dict__

    # Violating module is still caught and does not pin its AST during import collection.
    violating = _make_lazy_module(
        tmp_path / "core" / "bad.py",
        "core.bad",
        "import ui.widget\n",
    )
    violating_set = ParsedModuleSet((importless, violating, ui_mod))
    findings = StratumBoundaryViolationDetector().detect(violating_set, DetectorConfig())
    assert len(findings) == 1


def test_mirrored_import_fallback_skips_nonmatching_and_preserves_hits(tmp_path: Path) -> None:
    plain = _make_lazy_module(
        tmp_path / "plain.py",
        "plain",
        "def f() -> int:\n    return 1\n",
    )
    mirrored = _make_lazy_module(
        tmp_path / "pkg" / "mod.py",
        "pkg.mod",
        (
            "try:\n"
            "    from .helper import run\n"
            "except ImportError:\n"
            "    from helper import run\n"
        ),
    )
    module_set = ParsedModuleSet((plain, mirrored))
    findings = MirroredImportFallbackDetector().detect(module_set, DetectorConfig())
    assert len(findings) == 1
    assert "module" not in plain.__dict__
    assert "module" not in mirrored.__dict__


def test_per_module_detectors_skip_nonmatching_without_parsing(tmp_path: Path) -> None:
    plain = _make_lazy_module(
        tmp_path / "constants.py",
        "constants",
        "VERSION = '1.0'\nMAX_ITEMS = 100\n",
    )
    module_set = ParsedModuleSet((plain,))
    config = DetectorConfig()
    for detector in (
        RepeatedSequenceIndexInLoopDetector(),
        SilentMissingPathFallbackDetector(),
        SilentExceptionFallbackDetector(),
        SubclassLookupFamilyDetector(),
        ManualWireCodecDetector(),
        ModeBagParametersDetector(),
        RepeatedSiblingPredicateDetector(),
    ):
        assert detector.detect(module_set, config) == []
        assert "module" not in plain.__dict__
