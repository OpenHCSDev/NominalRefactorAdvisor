from __future__ import annotations

from pathlib import Path

import pytest

from nominal_refactor_advisor.codemod_source_edits import NominalSourceEdit, SourceTextMutation
from nominal_refactor_advisor.refactors.function_operations import (
    CodemodSourceSnapshot,
    InlineForwarderOperation,
    NeedsInput,
    SourceRewriteTarget,
)


def _apply_edit(source: str, edit: NominalSourceEdit) -> str:
    assert isinstance(edit, SourceTextMutation)
    out = source
    for repl in sorted(edit.replacements, key=lambda r: r.start_offset, reverse=True):
        out = out[: repl.start_offset] + repl.replacement_source + out[repl.end_offset :]
    return out


def _snapshot(tmp_path: Path, files: dict[str, str]) -> CodemodSourceSnapshot:
    mapping: dict[str, str] = {}
    for rel, content in files.items():
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        mapping[str(path)] = content
    return CodemodSourceSnapshot.from_source_mapping(mapping, analysis_roots=(tmp_path,))


def test_inline_forwarder_derived_arg_with_local_caller_vars_93696(tmp_path: Path) -> None:
    """Exact 93696 repro: derived tuple(adapter.request.artifact_outputs.values()) arg."""
    src = """\
class CellProfilerModuleExecutor:
    def __init__(self, callable_contract):
        self.callable_contract = callable_contract

    def _returned_output_values(self, raw_output, adapter):
        return self.callable_contract.resolve_returned_plan_values(
            raw_output,
            tuple(adapter.request.artifact_outputs.values()),
        )

    def run_direct(self, raw_output, adapter):
        return self._returned_output_values(raw_output, adapter)

    def run_runtime(self, raw_output, cellprofiler_runtime):
        values = self._returned_output_values(raw_output, cellprofiler_runtime)
        return values
"""
    snap = _snapshot(tmp_path, {"module_execution.py": src})
    mod = tmp_path / "module_execution.py"
    op = InlineForwarderOperation(
        target=SourceRewriteTarget.for_symbol(
            str(mod),
            "CellProfilerModuleExecutor._returned_output_values",
        )
    )
    edits = op.source_edits_from_snapshot(snap)
    assert len(edits) == 1
    rewritten = _apply_edit(src, edits[0])
    assert "def _returned_output_values" not in rewritten
    assert (
        "self.callable_contract.resolve_returned_plan_values("
        "raw_output, tuple(adapter.request.artifact_outputs.values()))"
    ) in rewritten
    assert (
        "self.callable_contract.resolve_returned_plan_values("
        "raw_output, tuple(cellprofiler_runtime.request.artifact_outputs.values()))"
    ) in rewritten


def test_inline_function_forwarder_derived_arg_with_local_caller_var_93696(tmp_path: Path) -> None:
    src = """\
def resolve(x, keys):
    return (x, keys)

def _wrap(x, mapping):
    return resolve(x, tuple(mapping.values()))

def caller(a, data):
    return _wrap(a, data)
"""
    snap = _snapshot(tmp_path, {"mod.py": src})
    mod = tmp_path / "mod.py"
    op = InlineForwarderOperation(
        target=SourceRewriteTarget.for_symbol(str(mod), "_wrap")
    )
    edits = op.source_edits_from_snapshot(snap)
    assert len(edits) == 1
    rewritten = _apply_edit(src, edits[0])
    assert "def _wrap" not in rewritten
    assert "resolve(a, tuple(data.values()))" in rewritten


@pytest.mark.parametrize(
    "bad_arg",
    [
        "lambda: adapter.x",
        "[k for k in adapter.x]",
        "(y := adapter.x)",
        "adapter.x if raw_output else None",
        "adapter.x or raw_output",
    ],
)
def test_inline_forwarder_rejects_deferred_or_short_circuit_derived_args(
    tmp_path: Path,
    bad_arg: str,
) -> None:
    src = f"""\
class Exec:
    def _fwd(self, raw_output, adapter):
        return self.target(raw_output, {bad_arg})

    def run(self, raw_output, adapter):
        return self._fwd(raw_output, adapter)
"""
    snap = _snapshot(tmp_path, {"mod.py": src})
    op = InlineForwarderOperation(
        target=SourceRewriteTarget.for_symbol(str(tmp_path / "mod.py"), "Exec._fwd")
    )
    with pytest.raises(NeedsInput, match="effects or deferred bindings"):
        op.source_edits_from_snapshot(snap)


def test_inline_forwarder_rejects_duplicate_or_reordered_param_in_derived_arg(
    tmp_path: Path,
) -> None:
    dup_src = """\
class Exec:
    def _fwd(self, raw_output, adapter):
        return self.target(raw_output, (adapter.a, adapter.b))

    def run(self, raw_output, adapter):
        return self._fwd(raw_output, adapter)
"""
    snap_dup = _snapshot(tmp_path / "dup", {"mod.py": dup_src})
    op_dup = InlineForwarderOperation(
        target=SourceRewriteTarget.for_symbol(str(tmp_path / "dup" / "mod.py"), "Exec._fwd")
    )
    with pytest.raises(NeedsInput, match="does not evaluate each bound argument exactly once"):
        op_dup.source_edits_from_snapshot(snap_dup)

    reord_src = """\
class Exec:
    def _fwd(self, raw_output, adapter):
        return self.target(tuple(adapter.values()), raw_output)

    def run(self, raw_output, adapter):
        return self._fwd(raw_output, adapter)
"""
    snap_reord = _snapshot(tmp_path / "reord", {"mod.py": reord_src})
    op_reord = InlineForwarderOperation(
        target=SourceRewriteTarget.for_symbol(str(tmp_path / "reord" / "mod.py"), "Exec._fwd")
    )
    with pytest.raises(NeedsInput, match="changes bound argument evaluation order"):
        op_reord.source_edits_from_snapshot(snap_reord)


def test_inline_forwarder_rejects_global_and_closure_cell_caller_args(tmp_path: Path) -> None:
    global_src = """\
GLOBAL_ADAPTER = object()

class Exec:
    def _fwd(self, raw_output, adapter):
        return self.contract.resolve(raw_output, tuple(adapter.values()))

    def run(self, raw_output):
        return self._fwd(raw_output, GLOBAL_ADAPTER)
"""
    snap_g = _snapshot(tmp_path / "g", {"mod.py": global_src})
    op_g = InlineForwarderOperation(
        target=SourceRewriteTarget.for_symbol(str(tmp_path / "g" / "mod.py"), "Exec._fwd")
    )
    with pytest.raises(NeedsInput, match="callee lookup cannot change argument reads"):
        op_g.source_edits_from_snapshot(snap_g)

    cell_src = """\
class Exec:
    def _fwd(self, raw_output, adapter):
        return self.contract.resolve(raw_output, tuple(adapter.values()))

    def run(self, raw_output, adapter):
        def mutate():
            nonlocal adapter
            adapter = None
        return self._fwd(raw_output, adapter)
"""
    snap_c = _snapshot(tmp_path / "c", {"mod.py": cell_src})
    op_c = InlineForwarderOperation(
        target=SourceRewriteTarget.for_symbol(str(tmp_path / "c" / "mod.py"), "Exec._fwd")
    )
    with pytest.raises(NeedsInput, match="callee lookup cannot change argument reads"):
        op_c.source_edits_from_snapshot(snap_c)
