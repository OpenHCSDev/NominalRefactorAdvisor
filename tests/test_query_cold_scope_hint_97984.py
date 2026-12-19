"""Regression tests for cold repo-root query scope hint (`97984` / `98026` / `97939`)."""

from __future__ import annotations

from pathlib import Path

import pytest

from nominal_refactor_advisor.query import QueryProgress
from nominal_refactor_advisor.query_index import RepositoryQueryIndex


def test_cold_multi_module_query_emits_file_root_scope_hint(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Compiling >=50 modules emits a `--root <file.py>` scope hint before work starts."""
    root = tmp_path / "pkg"
    root.mkdir()
    for idx in range(52):
        (root / f"mod_{idx}.py").write_text(f"VALUE_{idx} = {idx}\n", encoding="utf-8")

    with QueryProgress.run():
        RepositoryQueryIndex.load(
            root,
            use_cache=True,
            cache_dir=tmp_path / "cache",
        )

    stderr = capsys.readouterr().err
    assert "Summaries: 52 modules; 52 need compilation" in stderr
    assert "--root <file.py>" in stderr


def test_single_file_query_omits_repo_root_scope_hint(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Single-file `--root <file.py>` queries stay concise without the scope hint."""
    root = tmp_path / "pkg"
    root.mkdir()
    mod = root / "only.py"
    mod.write_text("X = 1\n", encoding="utf-8")

    with QueryProgress.run():
        RepositoryQueryIndex.load(
            mod,
            use_cache=True,
            cache_dir=tmp_path / "cache",
        )

    stderr = capsys.readouterr().err
    assert "Summaries: 1 modules; 1 need compilation" in stderr
    assert "--root <file.py>" not in stderr
