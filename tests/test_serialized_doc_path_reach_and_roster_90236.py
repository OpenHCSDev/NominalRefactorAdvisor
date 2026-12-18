"""Tests for 90236: Path / join directory reachability and declarative data-document repeated-literal roster precision."""

from __future__ import annotations

import tempfile
from pathlib import Path

from nominal_refactor_advisor.analysis import DetectorConfig, analyze_modules
from nominal_refactor_advisor.ast_tools import parse_python_module_roots
from nominal_refactor_advisor.models import PatternId


def test_path_division_and_join_reaches_directory_modules_without_false_dead_module() -> None:
    """Controllers joining a directory via `self.directory / 'recipes'` or `os.path.join` reach modules under that directory, while genuinely unreached modules remain flagged."""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "helper.py").write_text("def tag() -> str:\n    return 'ok'\n", encoding="utf-8")
        (root / "controller.py").write_text(
            "from pathlib import Path\n"
            "import os\n"
            "import helper\n\n"
            "class Runner:\n"
            "    def __init__(self, directory: Path) -> None:\n"
            "        self.directory = directory\n\n"
            "    def recipe_dir(self) -> Path:\n"
            "        return self.directory / 'recipes'\n\n"
            "    def alt_dir(self) -> str:\n"
            "        return os.path.join(str(self.directory), 'alt_recipes')\n\n"
            "if __name__ == '__main__':\n"
            "    Runner(Path('.')).recipe_dir()\n",
            encoding="utf-8",
        )
        recipes = root / "recipes"
        recipes.mkdir()
        (recipes / "site01.py").write_text("pipeline_steps = [1, 2, 3]\n", encoding="utf-8")
        (recipes / "site02.py").write_text("pipeline_steps = [4, 5, 6]\n", encoding="utf-8")

        alt_recipes = root / "alt_recipes"
        alt_recipes.mkdir()
        (alt_recipes / "site03.py").write_text("pipeline_steps = [7, 8, 9]\n", encoding="utf-8")

        (root / "orphan_module.py").write_text(
            "def unused_helper(x: int) -> int:\n"
            "    total = x + 1\n"
            "    return total * 2\n",
            encoding="utf-8",
        )

        modules = parse_python_module_roots((root,), use_parse_cache=False)
        findings = analyze_modules(modules, DetectorConfig(), analysis_workers=0)
        dead_files = {
            Path(ev.file_path).name
            for f in findings
            if f.pattern_id is PatternId.DEAD_MODULE
            for ev in f.evidence
        }
        assert "site01.py" not in dead_files
        assert "site02.py" not in dead_files
        assert "site03.py" not in dead_files
        assert "orphan_module.py" in dead_files


def test_declarative_data_document_skips_same_assignment_repeated_literal_roster() -> None:
    """Serialized Python data documents repeating a literal container inside two entries of one top-level assignment are not flagged as repeated_literal_roster_lead."""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "recipe_doc.py").write_text(
            '"""Rendered pipeline snapshot."""\n'
            "from dataclasses import dataclass\n\n"
            "pipeline_steps = [\n"
            "    dict(name='step_a', channels=('DNA', 'Channel2', 'Channel3', 'Channel4')),\n"
            "    dict(name='step_b', channels=('DNA', 'Channel2', 'Channel3', 'Channel4')),\n"
            "]\n",
            encoding="utf-8",
        )
        modules = parse_python_module_roots((root,), use_parse_cache=False)
        findings = analyze_modules(modules, DetectorConfig(), analysis_workers=0)
        roster = [f for f in findings if f.pattern_id is PatternId.SOURCE_BACKED_ROSTER_LEAD]
        assert roster == [], f"Unexpected roster findings on declarative data doc: {roster}"


def test_code_module_and_separate_top_level_constants_still_flag_repeated_literal_roster() -> None:
    """Code modules and data modules with separate top-level repeated literal assignments are still flagged."""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "code_mod.py").write_text(
            "def first() -> tuple[str, ...]:\n"
            "    return ('DNA', 'Channel2', 'Channel3', 'Channel4')\n\n"
            "def second() -> tuple[str, ...]:\n"
            "    return ('DNA', 'Channel2', 'Channel3', 'Channel4')\n",
            encoding="utf-8",
        )
        (root / "two_consts.py").write_text(
            "MODES_A = ('DNA', 'Channel2', 'Channel3', 'Channel4')\n"
            "MODES_B = ('DNA', 'Channel2', 'Channel3', 'Channel4')\n",
            encoding="utf-8",
        )
        modules = parse_python_module_roots((root,), use_parse_cache=False)
        findings = analyze_modules(modules, DetectorConfig(), analysis_workers=0)
        roster_files = {
            Path(ev.file_path).name
            for f in findings
            if f.pattern_id is PatternId.SOURCE_BACKED_ROSTER_LEAD
            for ev in f.evidence
        }
        assert "code_mod.py" in roster_files
        assert "two_consts.py" in roster_files


if __name__ == "__main__":
    test_path_division_and_join_reaches_directory_modules_without_false_dead_module()
    test_declarative_data_document_skips_same_assignment_repeated_literal_roster()
    test_code_module_and_separate_top_level_constants_still_flag_repeated_literal_roster()
    print("3/3 passed")
