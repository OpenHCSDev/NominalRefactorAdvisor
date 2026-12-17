"""Regression tests for indexed reflective lookup proofs and active phase/file progress."""

from __future__ import annotations

import io
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

from nominal_refactor_advisor.codemod_cli import run_codemod
from nominal_refactor_advisor.codemod_progress import CodemodProgress
from nominal_refactor_advisor.codemod_preflight import CodemodPlanPreflightError
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.refactors import answered_method
from nominal_refactor_advisor.refactors.member_rename import RenameClassMemberOperation


def _write_files(root: Path, files: dict[str, str]) -> dict[str, Path]:
    paths: dict[str, Path] = {}
    for rel, content in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        paths[rel] = path
    return paths


def test_rename_member_skips_unrelated_field_names_and_caches_field_literals(tmp_path: Path) -> None:
    files = _write_files(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/target.py": (
                "from dataclasses import dataclass\n\n"
                "@dataclass\n"
                "class RouteState:\n"
                "    jump_edges: int\n\n"
                "def read_state(state: RouteState) -> int:\n"
                "    return state.jump_edges\n"
            ),
            "pkg/unrelated_reader.py": (
                "from dataclasses import dataclass\n"
                "from pkg.target import RouteState\n\n"
                "class Widget:\n"
                "    pass\n\n"
                "@dataclass\n"
                "class FieldSpec:\n"
                "    attr_name: str\n\n"
                "    def read_widget(self, widget: Widget, _state: RouteState) -> object:\n"
                "        return getattr(widget, self.attr_name)\n"
            ),
            "pkg/noise.py": (
                "def helper(x: int) -> int:\n"
                "    return abs(x) + len(str(x))\n"
            ),
        },
    )

    fln_calls = 0
    orig_fln = answered_method._FieldLiteralNames.names.func

    def counting_fln(self: answered_method._FieldLiteralNames) -> frozenset[str] | None:
        nonlocal fln_calls
        fln_calls += 1
        return orig_fln(self)

    op = RenameClassMemberOperation(
        target=SourceRewriteTarget(
            file_path=str(files["pkg/target.py"].resolve()),
            qualname="RouteState",
        ),
        member_name="jump_edges",
        new_name="jumps",
    )

    stderr_buf = io.StringIO()
    with (
        patch.object(
            answered_method._FieldLiteralNames,
            "names",
            answered_method.cached_property(counting_fln),
        ),
        redirect_stderr(stderr_buf),
        CodemodProgress.run(),
    ):
        answered_method._FieldLiteralNames.names.__set_name__(
            answered_method._FieldLiteralNames, "names"
        )
        run_codemod((op,), paths=[tmp_path], apply=True)

    # Widget is declared foreign, so _FieldLiteralNames must not even run for FieldSpec.attr_name.
    assert fln_calls == 0, f"expected 0 _FieldLiteralNames scans for foreign receiver, got {fln_calls}"
    updated = files["pkg/target.py"].read_text(encoding="utf-8")
    assert "jumps: int" in updated
    assert "state.jumps" in updated
    progress_out = stderr_buf.getvalue()
    assert "reflective lookup for 'jump_edges': filtering" in progress_out


def test_reflective_lookup_catches_aliased_field_literal_on_family_receiver(tmp_path: Path) -> None:
    files = _write_files(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/target.py": (
                "from dataclasses import dataclass\n\n"
                "@dataclass\n"
                "class RouteState:\n"
                "    jump_edges: int\n\n"
                "@dataclass\n"
                "class FieldSpec:\n"
                "    attr_name: str\n\n"
                "    def read_state(self, state: RouteState) -> object:\n"
                "        return getattr(state, self.attr_name)\n"
            ),
            "pkg/alias_caller.py": (
                "from pkg.target import FieldSpec as Spec\n\n"
                "SPEC = Spec('jump_edges')\n"
            ),
        },
    )

    op = RenameClassMemberOperation(
        target=SourceRewriteTarget(
            file_path=str(files["pkg/target.py"].resolve()),
            qualname="RouteState",
        ),
        member_name="jump_edges",
        new_name="jumps",
    )

    try:
        run_codemod((op,), paths=[tmp_path], apply=False)
    except CodemodPlanPreflightError as error:
        assert "jump_edges" in str(error)
    else:
        raise AssertionError("Expected aliased FieldSpec('jump_edges') reflective lookup to block rename")


def test_reflective_lookup_emits_active_file_progress_on_slow_scan(tmp_path: Path) -> None:
    files = _write_files(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/target.py": (
                "from dataclasses import dataclass\n\n"
                "@dataclass\n"
                "class RouteState:\n"
                "    jump_edges: int\n"
            ),
            "pkg/other.py": "VALUE = 1\n",
        },
    )

    op = RenameClassMemberOperation(
        target=SourceRewriteTarget(
            file_path=str(files["pkg/target.py"].resolve()),
            qualname="RouteState",
        ),
        member_name="jump_edges",
        new_name="jumps",
    )

    ticks = iter([0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0])
    stderr_buf = io.StringIO()
    with (
        patch.object(answered_method, "monotonic", side_effect=lambda: next(ticks, 20.0)),
        redirect_stderr(stderr_buf),
        CodemodProgress.run(),
    ):
        run_codemod((op,), paths=[tmp_path], apply=False)

    progress_out = stderr_buf.getvalue()
    assert "reflective lookup for 'jump_edges': scanning" in progress_out
    assert str(files["pkg/target.py"].resolve()) in progress_out or str(files["pkg/other.py"].resolve()) in progress_out


def test_rename_member_non_escaping_producer_skips_unrelated_asdict(tmp_path: Path) -> None:
    """When a producer module only uses a dataclass locally and passes it to closed
    same-class helpers without escaping, unrelated modules imported by its callers
    (even ones calling untyped `dataclasses.asdict`) are not pulled into reachability."""

    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "__init__.py").write_text("")
    state_file = tmp_path / "pkg" / "state.py"
    state_file.write_text(
        "from dataclasses import dataclass\n\n"
        "@dataclass\n"
        "class _RouteState:\n"
        "    jump_edges: int\n"
    )
    worker_file = tmp_path / "pkg" / "worker.py"
    worker_file.write_text(
        "from pkg.state import _RouteState\n\n"
        "class Runner:\n"
        "    def _step(self, state: _RouteState) -> int:\n"
        "        return state.jump_edges\n\n"
        "    def run(self) -> int:\n"
        "        state = _RouteState(jump_edges=1)\n"
        "        return self._step(state)\n"
    )
    dump_file = tmp_path / "pkg" / "unrelated_dump.py"
    dump_file.write_text(
        "from dataclasses import asdict\n\n"
        "def dump_any(obj):\n"
        "    return asdict(obj)\n"
    )
    app_file = tmp_path / "pkg" / "app.py"
    app_file.write_text(
        "from pkg.worker import Runner\n"
        "from pkg.unrelated_dump import dump_any\n\n"
        "def main() -> int:\n"
        "    return Runner().run()\n"
    )

    op = RenameClassMemberOperation(
        target=SourceRewriteTarget(file_path=str(state_file), qualname="_RouteState"),
        member_name="jump_edges",
        new_name="jumps",
    )
    run_codemod((op,), paths=[tmp_path], apply=True)
    assert "jumps: int" in state_file.read_text()
    assert "state.jumps" in worker_file.read_text()


def test_rename_member_escaping_producer_still_blocks_downstream_asdict(tmp_path: Path) -> None:
    """Soundness check: if the producer module returns an instance of the dataclass,
    importers and their callees remain reachable and untyped `dataclasses.asdict` blocks."""

    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "__init__.py").write_text("")
    state_file = tmp_path / "pkg" / "state.py"
    state_file.write_text(
        "from dataclasses import dataclass\n\n"
        "@dataclass\n"
        "class _RouteState:\n"
        "    jump_edges: int\n"
    )
    worker_file = tmp_path / "pkg" / "worker.py"
    worker_file.write_text(
        "from pkg.state import _RouteState\n\n"
        "def build_state():\n"
        "    state = _RouteState(jump_edges=1)\n"
        "    return state\n"
    )
    dump_file = tmp_path / "pkg" / "unrelated_dump.py"
    dump_file.write_text(
        "from dataclasses import asdict\n\n"
        "def dump_any(obj):\n"
        "    return asdict(obj)\n"
    )
    app_file = tmp_path / "pkg" / "app.py"
    app_file.write_text(
        "from pkg.worker import build_state\n"
        "from pkg.unrelated_dump import dump_any\n\n"
        "def main():\n"
        "    return dump_any(build_state())\n"
    )

    op = RenameClassMemberOperation(
        target=SourceRewriteTarget(file_path=str(state_file), qualname="_RouteState"),
        member_name="jump_edges",
        new_name="jumps",
    )
    try:
        run_codemod((op,), paths=[tmp_path], apply=False)
    except CodemodPlanPreflightError as err:
        assert "asdict" in str(err) or "field names" in str(err) or "unrelated_dump.py" in str(err)
    else:
        raise AssertionError("Expected escaping producer + downstream asdict to block rename")



def test_rename_member_non_escaping_method_still_narrows_and_self_escape_expands(
    tmp_path: Path,
) -> None:
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "__init__.py").write_text("")
    state_file = tmp_path / "pkg" / "state.py"
    state_file.write_text(
        """from dataclasses import dataclass

@dataclass
class SafeState:
    step_states: list[int]
    count: int = 0

    def bump(self, delta: int) -> int:
        self.count += delta
        return self.count

@dataclass
class LeakingState:
    step_states: list[int]

    def leak(self) -> object:
        return self
"""
    )
    (tmp_path / "pkg" / "producer.py").write_text(
        """from pkg.state import SafeState, LeakingState

def run_safe() -> int:
    st = SafeState(step_states=[1, 2])
    return st.bump(len(st.step_states))

def run_leaking() -> object:
    st = LeakingState(step_states=[1, 2])
    return st.leak()
"""
    )
    (tmp_path / "pkg" / "unrelated.py").write_text(
        """from dataclasses import asdict
from pkg.producer import run_safe, run_leaking

def dump_any(obj):
    _ = run_safe()
    return asdict(obj)

def dump_leaked():
    return asdict(run_leaking())
"""
    )
    safe_op = RenameClassMemberOperation(
        target=SourceRewriteTarget(file_path=str(state_file), qualname="SafeState"),
        member_name="step_states",
        new_name="step_states_v2",
    )
    run_codemod((safe_op,), paths=[tmp_path], apply=True)
    assert "step_states_v2: list[int]" in state_file.read_text()
    assert "st.step_states_v2" in (tmp_path / "pkg" / "producer.py").read_text()

    leaking_op = RenameClassMemberOperation(
        target=SourceRewriteTarget(file_path=str(state_file), qualname="LeakingState"),
        member_name="step_states",
        new_name="step_states_v2",
    )
    try:
        run_codemod((leaking_op,), paths=[tmp_path], apply=False)
    except CodemodPlanPreflightError as err:
        assert "asdict" in str(err) or "field names" in str(err) or "unrelated.py" in str(err)
    else:
        raise AssertionError("self-escaping method must keep downstream asdict blocking")
