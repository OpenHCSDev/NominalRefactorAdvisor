"""Tests for `nra codemod chain` atomic multi-operation CLI transactions."""

from __future__ import annotations

import json
from pathlib import Path

from nominal_refactor_advisor.codemod_cli import (
    ChainCodemodVerb,
    CodemodInvocation,
    _build_codemod_parser,
    _execute_codemod_argv,
)


def run_codemod_argv(argv: list[str]) -> int:
    parser = _build_codemod_parser()
    args = parser.parse_args(argv)
    inv = CodemodInvocation(args=args, verb_cls=ChainCodemodVerb, argv=tuple(argv))
    fn = getattr(_execute_codemod_argv, "__wrapped__", _execute_codemod_argv)
    return int(fn(inv))


def _write_pkg(tmp_path: Path, files: dict[str, str]) -> Path:
    pkg = tmp_path / "pkg"
    pkg.mkdir(parents=True, exist_ok=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    for rel, content in files.items():
        path = pkg / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    return pkg


def test_chain_executes_multiple_verbs_atomically_via_step_flags(tmp_path: Path) -> None:
    pkg = _write_pkg(
        tmp_path,
        {
            "mod.py": """
class HelperMixin:
    def compute(self, x: int) -> int:
        return x + 1

class Owner(HelperMixin):
    def run(self, x: int) -> int:
        return self.compute(x)

def caller(o: Owner) -> int:
    return o.compute(5)
""",
        },
    )
    mod = pkg / "mod.py"
    code = run_codemod_argv(
        [
            "chain",
            "--root",
            str(pkg),
            "--step",
            f"collapse-mixin {mod} HelperMixin",
            "--step",
            f"rename-member {mod} Owner compute calculate",
            "--apply",
        ]
    )
    assert code == 0
    updated = mod.read_text(encoding="utf-8")
    assert "class HelperMixin" not in updated
    assert "def calculate(self, x: int) -> int:" in updated
    assert "self.calculate(x)" in updated
    assert "o.calculate(5)" in updated


def test_chain_loads_steps_from_json_plan_file(tmp_path: Path) -> None:
    pkg = _write_pkg(
        tmp_path,
        {
            "mod.py": """
class MixinA:
    def ping(self) -> int:
        return 42

class Service(MixinA):
    pass

def use(s: Service) -> int:
    return s.ping()
""",
        },
    )
    mod = pkg / "mod.py"
    plan_file = tmp_path / "plan.json"
    plan_file.write_text(
        json.dumps(
            {
                "steps": [
                    ["collapse-mixin", str(mod), "MixinA"],
                    f"rename-member {mod} Service ping health_check",
                ]
            }
        ),
        encoding="utf-8",
    )
    code = run_codemod_argv(
        ["chain", "--root", str(pkg), "--plan", str(plan_file), "--apply"]
    )
    assert code == 0
    updated = mod.read_text(encoding="utf-8")
    assert "class MixinA" not in updated
    assert "def health_check(self) -> int:" in updated
    assert "s.health_check()" in updated


def test_chain_verify_net_negative_blocks_non_shrinking_transaction(tmp_path: Path) -> None:
    pkg = _write_pkg(
        tmp_path,
        {
            "mod.py": """
class Worker:
    def old_name(self) -> int:
        return 1

def call(w: Worker) -> int:
    return w.old_name()
""",
        },
    )
    mod = pkg / "mod.py"
    before = mod.read_text(encoding="utf-8")
    code = run_codemod_argv(
        [
            "chain",
            "--root",
            str(pkg),
            "--step",
            f"rename-member {mod} Worker old_name new_name",
            "--verify-net-negative",
            "--apply",
        ]
    )
    assert code == 1
    assert mod.read_text(encoding="utf-8") == before


def test_chain_verify_net_negative_allows_shrinking_transaction(tmp_path: Path) -> None:
    pkg = _write_pkg(
        tmp_path,
        {
            "mod.py": """
class ExtraMixin:
    def value(self) -> int:
        return 7

class Concrete(ExtraMixin):
    pass
""",
        },
    )
    mod = pkg / "mod.py"
    code = run_codemod_argv(
        [
            "chain",
            "--root",
            str(pkg),
            "--step",
            f"collapse-mixin {mod} ExtraMixin",
            "--verify-net-negative",
            "--apply",
        ]
    )
    assert code == 0
    assert "class ExtraMixin" not in mod.read_text(encoding="utf-8")


def test_chain_rejects_recursive_chain_and_unknown_verbs(tmp_path: Path) -> None:
    pkg = _write_pkg(tmp_path, {"mod.py": "x = 1\n"})
    assert (
        run_codemod_argv(["chain", "--root", str(pkg), "--step", "chain --step 'move a b'"])
        == 1
    )
    assert (
        run_codemod_argv(["chain", "--root", str(pkg), "--step", "does-not-exist foo"])
        == 1
    )


def test_chain_materialize_stdin_argv_rewrites_plan_dash_and_cleans_up(
    monkeypatch,
) -> None:
    import argparse
    import io
    from nominal_refactor_advisor.codemod_cli import ChainCodemodVerb

    monkeypatch.setattr("sys.stdin", io.StringIO('{"steps": []}'))
    args = argparse.Namespace(plan="-")
    result = ChainCodemodVerb.materialize_stdin_argv(
        ("chain", "--root", ".", "--plan", "-", "--apply"), args
    )
    assert result is not None
    rewritten, temp_path = result
    try:
        assert temp_path.exists()
        assert temp_path.read_text(encoding="utf-8") == '{"steps": []}'
        assert args.plan == str(temp_path)
        assert rewritten == ("chain", "--root", ".", "--plan", str(temp_path), "--apply")
    finally:
        temp_path.unlink(missing_ok=True)
