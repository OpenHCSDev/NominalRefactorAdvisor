from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import tempfile

from nominal_refactor_advisor.codemod import (
    CodemodSourceSnapshot,
    RefactorRecipe,
    SourceRewriteTarget,
)
from nominal_refactor_advisor.needed_input import NeedsInput
from nominal_refactor_advisor.refactors.parameter_object import IntroduceParameterObjectOperation


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _apply_and_write(root: Path, mapping: dict[str, str], op: IntroduceParameterObjectOperation) -> dict[str, str]:
    snapshot = CodemodSourceSnapshot.from_source_mapping(mapping, analysis_roots=(root,))
    sim = RefactorRecipe(recipe_id="test-82415", operations=(op,)).simulate(snapshot)
    assert sim.preflight_report.reports == (), sim.preflight_report.reports
    updated = dict(mapping)
    for file_path in mapping:
        content = sim.simulation.rewritten_source(file_path)
        if content == mapping[file_path]:
            continue
        Path(file_path).write_text(content, encoding="utf-8")
        updated[file_path] = content
    return updated


def test_method_family_observe_step_and_step_policy_reuse_dataclass() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "pyproject.toml").write_text(
            "[tool.nominal-refactor-advisor]\nclosed-world = true\n",
            encoding="utf-8",
        )
        hw_path = str(root / "hardware_envelope.py")
        ck_path = str(root / "checkpointing_envelope.py")
        rn_path = str(root / "runner.py")
        mapping = {
            hw_path: (
                "class HardwareEnvelope:\n"
                "    def __init__(self) -> None:\n"
                "        self.total_tokens: int = 0\n"
                "        self.peak_ratio: float = 0.0\n\n"
                "    def observe_step(\n"
                "        self,\n"
                "        step_tokens: int,\n"
                "        step_wall_s: float,\n"
                "        peak_vram_bytes: int,\n"
                "        total_vram_bytes: int,\n"
                "    ) -> float:\n"
                "        self.total_tokens += step_tokens\n"
                "        ratio = peak_vram_bytes / total_vram_bytes\n"
                "        if ratio > self.peak_ratio:\n"
                "            self.peak_ratio = ratio\n"
                "        return step_tokens / step_wall_s\n\n"
                "    def step_policy(\n"
                "        self,\n"
                "        state: str,\n"
                "        step_tokens: int,\n"
                "        step_wall_s: float,\n"
                "        peak_vram_bytes: int,\n"
                "        total_vram_bytes: int,\n"
                "    ) -> str:\n"
                "        rate = self.observe_step(step_tokens, step_wall_s, peak_vram_bytes, total_vram_bytes)\n"
                "        return f'{state}:{rate:.1f}:{peak_vram_bytes}/{total_vram_bytes}'\n"
            ),
            ck_path: (
                "from hardware_envelope import HardwareEnvelope\n\n\n"
                "class CheckpointingEnvelope(HardwareEnvelope):\n"
                "    def __init__(self) -> None:\n"
                "        super().__init__()\n"
                "        self.checkpoints: int = 0\n\n"
                "    def observe_step(\n"
                "        self,\n"
                "        step_tokens: int,\n"
                "        step_wall_s: float,\n"
                "        peak_vram_bytes: int,\n"
                "        total_vram_bytes: int,\n"
                "    ) -> float:\n"
                "        if peak_vram_bytes * 2 > total_vram_bytes:\n"
                "            self.checkpoints += 1\n"
                "        return super().observe_step(\n"
                "            step_tokens,\n"
                "            step_wall_s,\n"
                "            peak_vram_bytes,\n"
                "            total_vram_bytes,\n"
                "        )\n\n"
                "    def step_policy(\n"
                "        self,\n"
                "        state: str,\n"
                "        step_tokens: int,\n"
                "        step_wall_s: float,\n"
                "        peak_vram_bytes: int,\n"
                "        total_vram_bytes: int,\n"
                "    ) -> str:\n"
                "        base = super().step_policy(\n"
                "            state,\n"
                "            step_tokens,\n"
                "            step_wall_s,\n"
                "            peak_vram_bytes,\n"
                "            total_vram_bytes,\n"
                "        )\n"
                "        return f'{base}|ckpt={self.checkpoints}'\n"
            ),
            rn_path: (
                "from checkpointing_envelope import CheckpointingEnvelope\n\n\n"
                "def run_once() -> tuple[float, str, int]:\n"
                "    env = CheckpointingEnvelope()\n"
                "    rate = env.observe_step(100, 2.0, 60, 100)\n"
                "    policy = env.step_policy('ok', 200, 4.0, 70, 100)\n"
                "    return rate, policy, env.checkpoints\n"
            ),
        }
        for path, src in mapping.items():
            Path(path).write_text(src, encoding="utf-8")

        # 1) Thread StepObservation across HardwareEnvelope.observe_step family
        op1 = IntroduceParameterObjectOperation(
            target=SourceRewriteTarget(file_path=hw_path, qualname="HardwareEnvelope.observe_step"),
            class_name="StepObservation",
            method_name="observation",
        )
        mapping = _apply_and_write(root, mapping, op1)

        hw1 = mapping[hw_path]
        ck1 = mapping[ck_path]
        rn1 = mapping[rn_path]
        assert "class StepObservation:" in hw1, hw1
        assert "def observe_step(self, observation: StepObservation) -> float:" in hw1, hw1
        assert "def observe_step(self, observation: StepObservation) -> float:" in ck1, ck1
        assert "super().observe_step(observation)" in ck1, ck1
        assert "from hardware_envelope import HardwareEnvelope, StepObservation" in ck1, ck1
        assert "from hardware_envelope import StepObservation" in rn1, rn1
        assert "env.observe_step(StepObservation(" in rn1, rn1

        # 2) Thread the SAME StepObservation across HardwareEnvelope.step_policy family
        #    while preserving the separate `state` parameter via `parameters=(...)`
        op2 = IntroduceParameterObjectOperation(
            target=SourceRewriteTarget(file_path=hw_path, qualname="HardwareEnvelope.step_policy"),
            class_name="StepObservation",
            method_name="observation",
            parameters=("step_tokens", "step_wall_s", "peak_vram_bytes", "total_vram_bytes"),
        )
        mapping = _apply_and_write(root, mapping, op2)

        hw2 = mapping[hw_path]
        ck2 = mapping[ck_path]
        rn2 = mapping[rn_path]
        assert hw2.count("class StepObservation:") == 1, hw2
        assert "def step_policy(self, state: str, observation: StepObservation) -> str:" in hw2, hw2
        assert "def step_policy(self, state: str, observation: StepObservation) -> str:" in ck2, ck2
        assert "super().step_policy(state, observation)" in ck2, ck2
        assert "env.step_policy('ok', StepObservation(" in rn2, rn2

        # 3) Verify runtime behavior matches the original semantics
        sys.path.insert(0, str(root))
        try:
            for mod_name in ("hardware_envelope", "checkpointing_envelope", "runner"):
                sys.modules.pop(mod_name, None)
            runner_mod = _load_module(root / "runner.py", "runner")
            rate, policy, ckpts = runner_mod.run_once()
            assert rate == 50.0, rate
            assert policy == "ok:50.0:70/100|ckpt=2", policy
            assert ckpts == 2, ckpts
        finally:
            sys.path.remove(str(root))
            for mod_name in ("hardware_envelope", "checkpointing_envelope", "runner"):
                sys.modules.pop(mod_name, None)


def test_method_family_refuses_targeting_override() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "pyproject.toml").write_text(
            "[tool.nominal-refactor-advisor]\nclosed-world = true\n",
            encoding="utf-8",
        )
        base_path = str(root / "base.py")
        sub_path = str(root / "sub.py")
        mapping = {
            base_path: (
                "class Base:\n"
                "    def compute(self, x: int, y: int) -> int:\n"
                "        return x + y\n"
            ),
            sub_path: (
                "from base import Base\n\n\n"
                "class Sub(Base):\n"
                "    def compute(self, x: int, y: int) -> int:\n"
                "        return super().compute(x, y) + 1\n"
            ),
        }
        for path, src in mapping.items():
            Path(path).write_text(src, encoding="utf-8")
        snapshot = CodemodSourceSnapshot.from_source_mapping(mapping, analysis_roots=(root,))
        op = IntroduceParameterObjectOperation(
            target=SourceRewriteTarget(file_path=sub_path, qualname="Sub.compute"),
            class_name="Pair",
            method_name="pair",
        )
        try:
            RefactorRecipe(recipe_id='test-82415-override', operations=(op,)).simulate(snapshot)
        except (NeedsInput, ValueError) as exc:
            assert "overrides" in str(exc) and "base declaring method" in str(exc), str(exc)
        else:
            raise AssertionError("Expected NeedsInput when targeting subclass override")


if __name__ == "__main__":
    test_method_family_observe_step_and_step_policy_reuse_dataclass()
    test_method_family_refuses_targeting_override()
    print("ALL 2/2 TESTS PASSED")
