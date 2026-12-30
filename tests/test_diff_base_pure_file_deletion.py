from __future__ import annotations

import subprocess
from pathlib import Path

from nominal_refactor_advisor.analysis import DetectorConfig
from nominal_refactor_advisor.diff_base import run_diff_base_analysis
from nominal_refactor_advisor.ast_tools import PythonSourcePathPolicy


def _git(repo: Path, *args: str) -> None:
    subprocess.run(
        ("git", "-C", str(repo), *args),
        check=True,
        capture_output=True,
        text=True,
    )


def test_diff_base_succeeds_when_only_changed_python_file_is_deleted(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    (repo / "pkg").mkdir(parents=True)
    (repo / "docs").mkdir(parents=True)
    (repo / "pkg/__init__.py").write_text("", encoding="utf-8")
    (repo / "pkg/core.py").write_text(
        "class Item:\n    def value(self) -> int:\n        return 1\n",
        encoding="utf-8",
    )
    (repo / "docs/conf.py").write_text("project = \"demo\"\n", encoding="utf-8")

    _git(repo, "init")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Test")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "initial")

    (repo / "docs/conf.py").unlink()
    report = run_diff_base_analysis(
        (repo,),
        base_ref="HEAD",
        config=DetectorConfig(),
        source_policy=PythonSourcePathPolicy(),
        cache_dir=tmp_path / "nra-cache",
        use_parse_cache=False,
        analysis_workers=1,
        auto_context_root=True,
    )
    assert len(report.new_findings) == 0
