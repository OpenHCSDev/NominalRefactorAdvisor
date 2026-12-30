"""Fail-closed codemod chains, plan-time --read-only-path scoping, and plugin-walk screening."""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path

import pytest

from nominal_refactor_advisor.codemod_cli import run_codemod_argv
from nominal_refactor_advisor.heavy_run_client import HeavyRun
from nominal_refactor_advisor.query import execute_query_argv


def test_help_and_cli_forbid_skip_unproved_and_drop_failing(tmp_path: Path) -> None:
    sample = tmp_path / "sample.py"
    sample.write_text("class Sample:\n    pass\n", encoding="utf-8")

    for help_args in (("--help",), ("codemod", "--help"), ("codemod", "chain", "--help"), ("fix", "--help")):
        proc = subprocess.run(
            [sys.executable, "-m", "nominal_refactor_advisor", *help_args],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        assert "--skip-unproved" not in proc.stdout
        assert "--drop-failing" not in proc.stdout

    for rejected_args in (
        ("codemod", "chain", "--skip-unproved", "--step", f"delete-dead-module {sample}"),
        ("fix", "--drop-failing", str(sample)),
        ("--drop-failing", str(sample)),
    ):
        proc = subprocess.run(
            [sys.executable, "-m", "nominal_refactor_advisor", *rejected_args],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode != 0


def test_leverage_emit_chain_excludes_read_only_targets_and_importers_and_applies_fail_closed(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    pkg = repo / "pkg"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "protected_dead.py").write_text(
        "class ProtectedUnused:\n    value: int = 1\n",
        encoding="utf-8",
    )
    (pkg / "called_by_protected.py").write_text(
        "class SharedBase:\n"
        "    def compute(self) -> int:\n"
        "        return 1\n\n"
        "class OnlyChild(SharedBase):\n"
        "    def extra(self) -> int:\n"
        "        return 2\n",
        encoding="utf-8",
    )
    (pkg / "active_pr_file.py").write_text(
        "from pkg.called_by_protected import OnlyChild, SharedBase\n\n"
        "def use_both(item: SharedBase) -> int:\n"
        "    return item.compute() + OnlyChild().extra()\n",
        encoding="utf-8",
    )
    (pkg / "clean_dead.py").write_text(
        "class CleanObsolete:\n    count: int = 42\n",
        encoding="utf-8",
    )

    result = execute_query_argv(
        (
            "leverage",
            str(repo),
            "--read-only-path",
            str(pkg / "protected_dead.py"),
            "--read-only-path",
            str(pkg / "active_pr_file.py"),
            "--emit-chain",
            "--fast-only",
        )
    )
    payload = ast.literal_eval(result.text)
    steps = payload["steps"]
    flat_tokens = " ".join(" ".join(step) for step in steps)
    assert "protected_dead.py" not in flat_tokens
    assert "called_by_protected.py" not in flat_tokens
    assert "clean_dead.py" in flat_tokens
    assert "--skip-unproved" not in payload["chain_command"]
    assert "--read-only-path" in payload["chain_command"]

    plan_file = tmp_path / "plan.py"
    plan_file.write_text(result.text, encoding="utf-8")
    with HeavyRun.entered():
        rc = run_codemod_argv(
            (
                "chain",
                "--root",
                str(repo),
                "--read-only-path",
                str(pkg / "protected_dead.py"),
                "--read-only-path",
                str(pkg / "active_pr_file.py"),
                "--plan",
                str(plan_file),
                "--apply",
            )
        )
    assert rc == 0
    assert not (pkg / "clean_dead.py").exists()
    assert (pkg / "protected_dead.py").exists()
    assert (pkg / "active_pr_file.py").exists()


def test_leverage_emit_chain_screens_pkgutil_dunder_path_plugin_packages(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    plugins = repo / "app" / "plugins"
    plugins.mkdir(parents=True)
    (repo / "app" / "__init__.py").write_text("", encoding="utf-8")
    (plugins / "__init__.py").write_text(
        "import importlib\n"
        "import pkgutil\n\n"
        "REGISTRY: list[type[PluginBase]] = []\n\n"
        "class PluginBase:\n"
        "    def __init_subclass__(cls) -> None:\n"
        "        super().__init_subclass__()\n"
        "        REGISTRY.append(cls)\n\n"
        "def load_all() -> list[type[PluginBase]]:\n"
        "    for mod in pkgutil.iter_modules(__path__):\n"
        "        importlib.import_module(f'{__name__}.{mod.name}')\n"
        "    return list(REGISTRY)\n",
        encoding="utf-8",
    )
    (plugins / "discovered_plugin.py").write_text(
        "from app.plugins import PluginBase\n\n"
        "class RegisteredPlugin(PluginBase):\n"
        "    name: str = 'alpha'\n",
        encoding="utf-8",
    )

    result = execute_query_argv(("leverage", str(repo), "--emit-chain", "--fast-only"))
    payload = ast.literal_eval(result.text)
    flat_tokens = " ".join(" ".join(step) for step in payload["steps"])
    assert "discovered_plugin.py" not in flat_tokens


def test_codemod_chain_fails_closed_on_unproved_explicit_plan_step(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo = tmp_path / "repo"
    pkg = repo / "pkg"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    used = pkg / "used.py"
    used.write_text("VALUE = 7\n", encoding="utf-8")
    caller = pkg / "caller.py"
    caller.write_text("from pkg.used import VALUE\n\nRESULT = VALUE + 1\n", encoding="utf-8")
    dead = pkg / "dead.py"
    dead.write_text("UNUSED = 9\n", encoding="utf-8")

    plan_file = tmp_path / "bad_plan.json"
    plan_file.write_text(
        json.dumps(
            {
                "steps": [
                    ["delete-dead-module", str(dead)],
                    ["delete-dead-module", str(used)],
                ]
            }
        ),
        encoding="utf-8",
    )
    for extra_flags in ((), ("--fixpoint",)):
        with HeavyRun.entered():
            rc = run_codemod_argv(("chain", "--root", str(repo), *extra_flags, "--plan", str(plan_file), "--apply"))
        captured = capsys.readouterr()
        assert rc == 1
        assert "used" in captured.err
        assert dead.exists(), "Fail-closed chain must not partially write when an explicit step fails proof"
        assert used.exists()
