"""Regression tests for 82434, 82475, and 82527: inline-forwarder refusal diagnostics."""

from __future__ import annotations

import tempfile
from pathlib import Path

from nominal_refactor_advisor.refactors.function_operations import (
    CodemodSourceSnapshot,
    InlineForwarderOperation,
    SourceRewriteTarget,
)


_KEEPALIVE: list[tempfile.TemporaryDirectory[str]] = []


def _snapshot(files: dict[str, str]) -> tuple[CodemodSourceSnapshot, Path]:
    tmp = tempfile.TemporaryDirectory()
    root = Path(tmp.name)
    mapping: dict[str, str] = {}
    for rel, content in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content)
        mapping[str(p)] = content
    snap = CodemodSourceSnapshot.from_source_mapping(mapping, analysis_roots=(root,))
    _KEEPALIVE.append(tmp)
    return snap, root


def test_bound_method_refusal_groups_siblings_by_params_and_shape_82434_82475() -> None:
    src = """\
class TernaryCpuKernel:
    def _run_quant_linear(self, x, w, scales, c_sym, label):
        return (x, w, scales, c_sym, label)

    def ternary_forward_q8act(self, x, w, scales):
        return self._run_quant_linear(x, w, scales, "ternary_q8", "q8")

    def int8_forward_q8act(self, x, w, scales):
        return self._run_quant_linear(x, w, scales, "int8_q8", "q8")

    def q5_forward(self, x, w):
        return self._run_quant_linear(x, w, None, "q5_sym", "q5")

    def dispatch_table(self):
        return [self.ternary_forward_q8act, self.int8_forward_q8act, self.q5_forward]
"""
    snap, root = _snapshot({"ternary_cpu.py": src})
    op = InlineForwarderOperation(
        target=SourceRewriteTarget.for_symbol(
            str(root / "ternary_cpu.py"), "TernaryCpuKernel.ternary_forward_q8act"
        )
    )
    try:
        op.source_edits_from_snapshot(snap)
        raise AssertionError("Expected ValueError on bound-method value read")
    except ValueError as exc:
        msg = str(exc)
    assert "other than by calling it" in msg, msg
    assert "functools.partialmethod" in msg, msg
    assert "3 sibling forwarders on TernaryCpuKernel targeting self._run_quant_linear" in msg, msg
    # Group 1: (x, w, scales) has ternary_forward_q8act and int8_forward_q8act
    assert "(x, w, scales) [shape: (x, w, scales, <bound>, <bound>)]: ternary_forward_q8act, int8_forward_q8act" in msg, msg
    # Group 2: (x, w) has q5_forward separated by both parameter names and argument shape
    assert "(x, w) [shape: (x, w, <bound>, <bound>, <bound>)]: q5_forward" in msg, msg


def test_bound_method_refusal_without_siblings_stays_plain_82434() -> None:
    src = """\
class SoloKernel:
    def _run(self, x):
        return x

    def forward(self, x):
        return self._run(x)

    def ref(self):
        return self.forward
"""
    snap, root = _snapshot({"solo.py": src})
    op = InlineForwarderOperation(
        target=SourceRewriteTarget.for_symbol(
            str(root / "solo.py"), "SoloKernel.forward"
        )
    )
    try:
        op.source_edits_from_snapshot(snap)
        raise AssertionError("Expected ValueError on bound-method value read")
    except ValueError as exc:
        msg = str(exc)
    assert "other than by calling it" in msg, msg
    assert "partialmethod" not in msg, msg


def test_override_refusal_flags_threaded_parameter_group_82527() -> None:
    src = """\
class _StateOwner:
    def record(self, remaining, key, shared_int8, ptr_counts):
        return (remaining, key, shared_int8, ptr_counts)


class _PackTarget:
    def __init__(self, state: _StateOwner):
        self._state = state

    def pack_dense(self, remaining, key, shared_int8, ptr_counts):
        return self._state.record(remaining, key, shared_int8, ptr_counts)


class _LinearPackTarget(_PackTarget):
    def pack_dense(self, remaining, key, shared_int8, ptr_counts):
        return self._state.record(remaining, key, shared_int8, ptr_counts)


class _TernaryPackTarget(_PackTarget):
    def pack_dense(self, remaining, key, shared_int8, ptr_counts):
        return key
"""
    snap, root = _snapshot({"packer.py": src})
    op = InlineForwarderOperation(
        target=SourceRewriteTarget.for_symbol(
            str(root / "packer.py"), "_LinearPackTarget.pack_dense"
        )
    )
    try:
        op.source_edits_from_snapshot(snap)
        raise AssertionError("Expected ValueError on override refusal")
    except ValueError as exc:
        msg = str(exc)
    assert "overrides" in msg, msg
    assert "override-threaded parameter group (remaining, key, shared_int8, ptr_counts)" in msg, msg
    assert "_PackTarget" in msg and "_LinearPackTarget" in msg, msg
    assert "self._state.record" in msg, msg


def test_override_refusal_with_single_param_stays_plain_82527() -> None:
    src = """\
class Base:
    def compute(self, x):
        return self._impl(x)

    def _impl(self, x):
        return x


class Sub(Base):
    def compute(self, x):
        return x + 1
"""
    snap, root = _snapshot({"simple_override.py": src})
    op = InlineForwarderOperation(
        target=SourceRewriteTarget.for_symbol(
            str(root / "simple_override.py"), "Base.compute"
        )
    )
    try:
        op.source_edits_from_snapshot(snap)
        raise AssertionError("Expected ValueError on override refusal")
    except ValueError as exc:
        msg = str(exc)
    assert "override" in msg, msg
    assert "override-threaded parameter group" not in msg, msg


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS {name}")
