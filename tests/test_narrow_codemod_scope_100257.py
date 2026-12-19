"""Regression tests for #nra 100257 and 99903: narrowing provably file-local codemod scope."""

from __future__ import annotations

from pathlib import Path
import subprocess

from nominal_refactor_advisor.codemod_cli import (
    CodemodInvocation,
    PromoteGuardedImportCodemodVerb,
    ReplacePatternCodemodVerb,
    _build_codemod_parser,
    run_codemod_argv,
)
from nominal_refactor_advisor.heavy_run_client import HeavyRun
from nominal_refactor_advisor.heavy_run_reservations import CodemodFastLane


def _init_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    pkg = repo / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    # Add UTF-8 comment in another module to verify non-ASCII docstrings don't defeat narrowing.
    (pkg / "models.py").write_text(
        "# Measured spacing in µm — UTF-8 comment\nclass Config:\n    pass\n",
        encoding="utf-8",
    )
    (pkg / "helper.py").write_text(
        "def normalize(x: int) -> int:\n    return x + 1\n",
        encoding="utf-8",
    )
    (pkg / "base.py").write_text(
        "class Base:\n    pass\n",
        encoding="utf-8",
    )
    return repo


def _invocation_for(argv: list[str], verb_cls: type) -> CodemodInvocation:
    parser = _build_codemod_parser()
    args = parser.parse_args(argv)
    return CodemodInvocation(argv=("codemod", *argv), args=args, verb_cls=verb_cls)


def test_replace_pattern_with_file_narrows_to_single_module_and_stays_in_fast_lane(
    tmp_path: Path,
) -> None:
    repo = _init_repo(tmp_path)
    target = repo / "pkg" / "parser_models.py"
    target.write_text(
        "def run(x: int) -> int:\n    return old_fn(x)\n",
        encoding="utf-8",
    )
    argv = [
        "replace-pattern",
        "old_fn($X)",
        "normalize($X)",
        "--file",
        str(target),
        "--add-import",
        "from pkg.helper import normalize",
        "--root",
        str(repo),
        "--diff",
    ]
    inv = _invocation_for(argv, ReplacePatternCodemodVerb)
    opts = inv.execution_options
    assert opts.auto_context is False
    assert opts.roots == (str(target.resolve()),)
    assert inv.path_scope.analysis_roots == (target.resolve(),)
    assert CodemodFastLane().effective_for(CodemodFastLane().cold_forecast_kib(1)) == CodemodFastLane()

    with HeavyRun.entered():
        assert run_codemod_argv(argv) == 0


def test_replace_pattern_with_class_base_add_import_stays_full_context(
    tmp_path: Path,
) -> None:
    repo = _init_repo(tmp_path)
    target = repo / "pkg" / "parser_models.py"
    target.write_text(
        "class Child(Base):\n    def run(self, x: int) -> int:\n        return old_fn(x)\n",
        encoding="utf-8",
    )
    argv = [
        "replace-pattern",
        "old_fn($X)",
        "new_fn($X)",
        "--file",
        str(target),
        "--add-import",
        "from pkg.base import Base",
        "--root",
        str(repo),
        "--diff",
    ]
    inv = _invocation_for(argv, ReplacePatternCodemodVerb)
    opts = inv.execution_options
    assert opts.auto_context is True
    assert opts.roots == (str(repo.resolve()),)


def test_promote_guarded_import_on_unimported_script_narrows_to_single_module(
    tmp_path: Path,
) -> None:
    repo = _init_repo(tmp_path)
    scripts = repo / "scripts"
    scripts.mkdir()
    script = scripts / "smoke_installed_gui.py"
    script.write_text(
        "from typing import TYPE_CHECKING\n"
        "if TYPE_CHECKING:\n"
        "    from pkg.models import Config\n"
        "def main(cfg: 'Config') -> None:\n"
        "    pass\n",
        encoding="utf-8",
    )
    argv = [
        "promote-guarded-import",
        str(script),
        "--root",
        str(repo),
        "--diff",
    ]
    inv = _invocation_for(argv, PromoteGuardedImportCodemodVerb)
    opts = inv.execution_options
    assert opts.auto_context is False
    assert opts.roots == (str(script.resolve()),)
    assert inv.path_scope.analysis_roots == (script.resolve(),)

    with HeavyRun.entered():
        assert run_codemod_argv(argv) == 0


def test_promote_guarded_import_on_imported_module_stays_full_context_to_catch_cycles(
    tmp_path: Path,
) -> None:
    repo = _init_repo(tmp_path)
    a_py = repo / "pkg" / "alpha_mod.py"
    b_py = repo / "pkg" / "beta_mod.py"
    a_py.write_text(
        "from typing import TYPE_CHECKING\n"
        "if TYPE_CHECKING:\n"
        "    from pkg.beta_mod import Beta\n"
        "class Alpha:\n"
        "    pass\n",
        encoding="utf-8",
    )
    b_py.write_text(
        "from pkg.alpha_mod import Alpha\n"
        "class Beta:\n"
        "    owner = Alpha\n",
        encoding="utf-8",
    )
    argv = [
        "promote-guarded-import",
        str(a_py),
        "--root",
        str(repo),
        "--diff",
    ]
    inv = _invocation_for(argv, PromoteGuardedImportCodemodVerb)
    opts = inv.execution_options
    assert opts.auto_context is True
    assert opts.roots == (str(repo.resolve()),)


def test_promote_guarded_import_on_init_py_stays_full_context(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)
    init_py = repo / "pkg" / "__init__.py"
    init_py.write_text(
        "from typing import TYPE_CHECKING\n"
        "if TYPE_CHECKING:\n"
        "    from pkg.models import Config\n",
        encoding="utf-8",
    )
    argv = [
        "promote-guarded-import",
        str(init_py),
        "--root",
        str(repo),
        "--diff",
    ]
    inv = _invocation_for(argv, PromoteGuardedImportCodemodVerb)
    assert inv.execution_options.auto_context is True
