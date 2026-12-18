"""Tests for IntroduceReturnRecordOperation (`nra codemod return-record`)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

from nominal_refactor_advisor.codemod_cli import (
    CodemodInvocation,
    _build_codemod_parser,
    _execute_codemod_argv,
    _registered_codemod_verbs,
)


def _run_return_record(argv: list[str]) -> int:
    parser = _build_codemod_parser()
    args = parser.parse_args(argv)
    verb_cls = _registered_codemod_verbs()[args.verb]
    inv = CodemodInvocation(argv=("codemod", *argv), args=args, verb_cls=verb_cls)
    return _execute_codemod_argv.__wrapped__(inv)


def _load_module(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_return_record_basic_cross_file_migration(tmp_path: Path) -> None:
    provider = tmp_path / "provider.py"
    consumer = tmp_path / "consumer.py"
    provider.write_text(
        "def stack_batch(x: int) -> tuple[int, list[float], str]:\n"
        "    return (x, [float(x)], str(x))\n"
    )
    consumer.write_text(
        "from provider import stack_batch\n\n"
        "def run(n: int) -> tuple[int, float, str]:\n"
        "    ids, weights, vision = stack_batch(n)\n"
        "    return (ids, weights[0], vision)\n"
    )

    code = _run_return_record(
        [
            "return-record",
            str(provider),
            "stack_batch",
            "PackedBatch",
            "--fields",
            "ids,weights,vision",
            "--root",
            str(tmp_path),
            "--apply",
        ]
    )
    assert code == 0

    provider_out = provider.read_text()
    consumer_out = consumer.read_text()
    assert "@dataclass(frozen=True)\nclass PackedBatch:" in provider_out
    assert "def __iter__" not in provider_out
    assert "def stack_batch(x: int) -> PackedBatch:" in provider_out
    assert "return PackedBatch(ids=x, weights=[float(x)], vision=str(x))" in provider_out
    assert "packed_batch = stack_batch(n)" in consumer_out
    assert "return (packed_batch.ids, packed_batch.weights[0], packed_batch.vision)" in consumer_out


def test_return_record_guards_existing_local_binding_collision_83788(tmp_path: Path) -> None:
    """83788: Existing local `batch = ...` must not be clobbered by proposed binding `batch`."""
    mod_file = tmp_path / "prepass.py"
    mod_file.write_text(
        "def stack_batch(x: int) -> tuple[int, int]:\n"
        "    return (x, x + 1)\n\n"
        "def measure(hidden: list[int]) -> tuple[list[int], int, int]:\n"
        "    batch = list(hidden)\n"
        "    ids, lengths = stack_batch(len(batch))\n"
        "    return (batch, ids, lengths)\n"
    )

    code = _run_return_record(
        [
            "return-record",
            str(mod_file),
            "stack_batch",
            "Batch",
            "--fields",
            "ids,lengths",
            "--binding-name",
            "batch",
            "--root",
            str(tmp_path),
            "--apply",
        ]
    )
    assert code == 0
    text = mod_file.read_text()
    assert "batch = list(hidden)" in text
    assert "packed_batch = stack_batch(len(batch))" in text
    assert "return (batch, packed_batch.ids, packed_batch.lengths)" in text

    loaded = _load_module("prepass_83788", mod_file)
    assert loaded.measure([10, 20, 30]) == ([10, 20, 30], 3, 4)


def test_return_record_retains_reassigned_and_sibling_branch_bindings_83629(
    tmp_path: Path,
) -> None:
    """83629: Reassigned unpacked var and sibling-branch unpacked vars retain local bindings."""
    mod_file = tmp_path / "trainer.py"
    mod_file.write_text(
        "def _stack_batch(n: int) -> tuple[int, float, str]:\n"
        "    return (n, float(n), f'v{n}')\n\n"
        "def e2e_step(n: int, scale: float) -> tuple[int, float, str]:\n"
        "    ids, batch_weights, vision = _stack_batch(n)\n"
        "    batch_weights = batch_weights * scale\n"
        "    return (ids, batch_weights, vision)\n\n"
        "def branch_step(packed: bool, n: int) -> tuple[int, float, str]:\n"
        "    if packed:\n"
        "        ids, weights, vision = _stack_batch(n)\n"
        "    else:\n"
        "        ids, weights, vision = (0, 0.0, 'empty')\n"
        "    return (ids, weights, vision)\n"
    )

    code = _run_return_record(
        [
            "return-record",
            str(mod_file),
            "_stack_batch",
            "PackedDistillBatch",
            "--fields",
            "ids,weights,vision",
            "--root",
            str(tmp_path),
            "--apply",
        ]
    )
    assert code == 0
    text = mod_file.read_text()
    # e2e_step: batch_weights is reassigned -> retained local binding; ids/vision projected
    assert "batch_weights = packed_distill_batch.weights" in text
    assert "batch_weights = batch_weights * scale" in text
    assert "return (packed_distill_batch.ids, batch_weights, packed_distill_batch.vision)" in text
    # branch_step: sibling else assigns ids/weights/vision -> all 3 retained locally
    assert "        ids = packed_distill_batch.ids" in text
    assert "        weights = packed_distill_batch.weights" in text
    assert "        vision = packed_distill_batch.vision" in text

    loaded = _load_module("trainer_83629", mod_file)
    assert loaded.e2e_step(4, 2.5) == (4, 10.0, "v4")
    assert loaded.branch_step(True, 3) == (3, 3.0, "v3")
    assert loaded.branch_step(False, 3) == (0, 0.0, "empty")
