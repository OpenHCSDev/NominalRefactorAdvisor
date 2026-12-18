from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from nominal_refactor_advisor.heavy_run_client import HeavyRunClient, RunsHere
from nominal_refactor_advisor.cli import CliArguments
from nominal_refactor_advisor.runtime_layout import RuntimeManifest, RuntimeRef
from nominal_refactor_advisor.verify import ProbeRun, run_verify_argv


def test_heavy_run_client_runs_locally_when_package_is_outside_installed_runtime(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_runtime_root = tmp_path / "installed_runtime"
    fake_runtime_root.mkdir()
    manifest = RuntimeManifest(
        revision="deadbeef1234567890",
        repository="https://example.invalid/repo",
        package="nominal-refactor-advisor",
        python_tag="cpython-314",
        wheel_sha256="0" * 64,
        environment_sha256="1" * 64,
    )
    fake_ref = RuntimeRef(root=fake_runtime_root)
    monkeypatch.setattr(RuntimeRef, "running", classmethod(lambda cls: fake_ref))
    monkeypatch.setattr(RuntimeRef, "manifest", property(lambda self: manifest))

    outcome = HeavyRunClient.outcome(CliArguments.from_argv((".",)).heavy_request)

    assert type(outcome) is RunsHere
    assert "source checkout" in outcome.reason
    assert "deadbeef1234" in outcome.reason
    assert outcome.result(lambda: 0) == 0


def test_probe_run_records_and_flags_outside_tree_module_origin(tmp_path: Path) -> None:
    expected_tree = tmp_path / "expected"
    shadow_tree = tmp_path / "shadow"
    expected_tree.mkdir()
    shadow_tree.mkdir()
    (expected_tree / "target_mod.py").write_text("VALUE = 'expected'\n", encoding="utf-8")
    (shadow_tree / "target_mod.py").write_text("VALUE = 'shadow'\n", encoding="utf-8")
    probe = expected_tree / "probe.py"
    probe.write_text(
        f"import sys\nsys.path.insert(0, {str(shadow_tree)!r})\nimport target_mod\nprint(target_mod.VALUE)\n",
        encoding="utf-8",
    )

    run = ProbeRun.of(
        expected_tree,
        [sys.executable, str(probe)],
        other_tree=tmp_path / "unrelated",
        tracked_modules=frozenset({"target_mod"}),
    )

    assert run.returncode == 0
    assert run.stdout.strip() == "shadow"
    mismatches = run.outside_tree_origins(expected_tree)
    assert len(mismatches) == 1
    assert mismatches[0].module_name == "target_mod"
    assert mismatches[0].origin == (shadow_tree / "target_mod.py").resolve()


def test_verify_cli_fails_when_probe_imports_edited_module_outside_expected_tree(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo = tmp_path / "repo"
    shadow = tmp_path / "shadow"
    repo.mkdir()
    shadow.mkdir()
    (repo / "demo_pkg").mkdir()
    (repo / "demo_pkg" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "demo_pkg" / "mod.py").write_text("VAL = 1\n", encoding="utf-8")
    subprocess.run(("git", "-C", str(repo), "init", "-q"), check=True)
    subprocess.run(("git", "-C", str(repo), "config", "user.email", "t@example.com"), check=True)
    subprocess.run(("git", "-C", str(repo), "config", "user.name", "Test"), check=True)
    subprocess.run(("git", "-C", str(repo), "add", "."), check=True)
    subprocess.run(("git", "-C", str(repo), "commit", "-qm", "base"), check=True)

    # Edit demo_pkg/mod.py in working tree
    (repo / "demo_pkg" / "mod.py").write_text("VAL = 2\n", encoding="utf-8")
    # Create shadow copy outside repo that probe erroneously prioritizes
    (shadow / "demo_pkg").mkdir()
    (shadow / "demo_pkg" / "__init__.py").write_text("", encoding="utf-8")
    (shadow / "demo_pkg" / "mod.py").write_text("VAL = 999\n", encoding="utf-8")
    probe = repo / "probe.py"
    probe.write_text(
        f"import sys\nsys.path.insert(0, {str(shadow)!r})\nimport demo_pkg.mod\nprint(demo_pkg.mod.VAL)\n",
        encoding="utf-8",
    )

    rc = run_verify_argv(("--root", str(repo), "--diff-base", "HEAD", "--probe", str(probe)))
    out = capsys.readouterr().out

    assert rc == 1
    assert "origin mismatch" in out
    assert "demo_pkg.mod" in out
