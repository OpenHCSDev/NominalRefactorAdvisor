"""Regression tests for MRO-inherited pickle hooks in extract-mixin (82488)."""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path


def _run_extract_mixin_cli(
    source: str,
    class_names: tuple[str, str],
    member_names: tuple[str, ...],
) -> tuple[int, str, str]:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        mod = root / "layers.py"
        mod.write_text(source, encoding="utf-8")
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "nominal_refactor_advisor",
                "codemod",
                "extract-mixin",
                "--root",
                str(root),
                "--members",
                ",".join(member_names),
                "--from",
                ",".join(f"{mod}:{name}" for name in class_names),
                "--to",
                f"{mod}:_PickleStateMixin",
                "--doc",
                "Shared pickle state hooks.",
                "--apply",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        return proc.returncode, proc.stdout + proc.stderr, mod.read_text(encoding="utf-8")


def test_plain_nn_module_subclasses_extract_pickle_hooks() -> None:
    source = """class Module:
    pass


class LayerA(Module):
    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop("_cache", None)
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._cache = None


class LayerB(Module):
    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop("_cache", None)
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._cache = None
"""
    rc, output, updated = _run_extract_mixin_cli(
        source, ("LayerA", "LayerB"), ("__getstate__", "__setstate__")
    )
    assert rc == 0, f"Expected exit 0, got {rc}: {output}"
    assert "class _PickleStateMixin:" in updated, updated
    assert "class LayerA(_PickleStateMixin, Module):" in updated, updated
    assert "class LayerB(_PickleStateMixin, Module):" in updated, updated
    assert updated.count("def __getstate__") == 1, updated
    assert updated.count("def __setstate__") == 1, updated


def test_dataclass_pickle_hooks_still_refused_with_evidence_note() -> None:
    source = """from dataclasses import dataclass


@dataclass
class RecordA:
    value: int

    def __getstate__(self):
        return {"value": self.value}


@dataclass
class RecordB:
    value: int

    def __getstate__(self):
        return {"value": self.value}
"""
    rc, output, _ = _run_extract_mixin_cli(source, ("RecordA", "RecordB"), ("__getstate__",))
    assert rc != 0, f"Expected non-zero exit for @dataclass __getstate__, got 0: {output}"
    assert "direct_namespace_sensitive_method" in output, output
    assert "plain undecorated classes" in output, output


def test_plain_class_init_dunder_still_refused() -> None:
    source = """class Module:
    pass


class LayerA(Module):
    def __init__(self):
        self.x = 1


class LayerB(Module):
    def __init__(self):
        self.x = 1
"""
    rc, output, _ = _run_extract_mixin_cli(source, ("LayerA", "LayerB"), ("__init__",))
    assert rc != 0, f"Expected non-zero exit for __init__, got 0: {output}"
    assert "direct_namespace_sensitive_method" in output, output


if __name__ == "__main__":
    test_plain_nn_module_subclasses_extract_pickle_hooks()
    test_dataclass_pickle_hooks_still_refused_with_evidence_note()
    test_plain_class_init_dunder_still_refused()
    print("ALL 82488 TESTS PASSED")
