"""Regression test for `100423`: relative target_file in NormalizeRelativeImportsOperation."""

from __future__ import annotations

from pathlib import Path
import pytest

from nominal_refactor_advisor.codemod import (
    CodemodSourceSnapshot,
    NormalizeRelativeImportsOperation,
    RefactorRecipe,
    SourceRewriteTarget,
)


def test_normalize_relative_imports_accepts_relative_target_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pkg = tmp_path / "src" / "demo_pkg"
    pkg.mkdir(parents=True)
    init_path = pkg / "__init__.py"
    helper_path = pkg / "helper.py"
    target = pkg / "mod.py"
    init_path.write_text("", encoding="utf-8")
    helper_path.write_text("VALUE = 1\n", encoding="utf-8")
    target.write_text("from .helper import VALUE\n\nX = VALUE\n", encoding="utf-8")

    snap = CodemodSourceSnapshot.from_source_mapping(
        {
            str(init_path.resolve()): "",
            str(helper_path.resolve()): "VALUE = 1\n",
            str(target.resolve()): "from .helper import VALUE\n\nX = VALUE\n",
        }
    )

    monkeypatch.chdir(tmp_path)
    op = NormalizeRelativeImportsOperation(
        target=SourceRewriteTarget(file_path="src/demo_pkg/mod.py"),
    )
    sim = RefactorRecipe(recipe_id="test-100423", operations=(op,)).simulate(snap)
    rewrites = {rw.file_path: rw.replacement_source for rw in sim.simulation.rewrites}
    canonical = str(target.resolve())
    assert canonical in rewrites
    assert "from demo_pkg.helper import VALUE" in rewrites[canonical]
    assert "from ." not in rewrites[canonical]
