from __future__ import annotations

from pathlib import Path
import pytest

from nominal_refactor_advisor.codemod_cli import run_codemod_argv
from nominal_refactor_advisor.heavy_run_client import HeavyRun


def test_codemod_chain_resolves_relative_step_path_against_root(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = tmp_path / "repo"
    pkg = repo / "pkg"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "envelope.py").write_text(
        """class HardwareEnvelopeCapabilityMixin:
    def capability_tag(self) -> str:
        return "gpu"


class HardwareEnvelope(HardwareEnvelopeCapabilityMixin):
    def summary(self) -> str:
        return self.capability_tag()
""",
        encoding="utf-8",
    )
    unrelated_cwd = tmp_path / "other_cwd"
    unrelated_cwd.mkdir()
    monkeypatch.chdir(unrelated_cwd)

    with HeavyRun.entered():
        rc = run_codemod_argv(
            [
                "chain",
                "--root",
                str(repo),
                "--step",
                "collapse-mixin pkg/envelope.py HardwareEnvelopeCapabilityMixin",
            ]
        )
    assert rc == 0
