from __future__ import annotations

import textwrap
from pathlib import Path

import pytest

from nominal_refactor_advisor.refactors.collapse_mixin import CollapseSingleConsumerMixinOperation
from nominal_refactor_advisor.codemod import run_codemod, snapshot_from_paths
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.needed_input import NeedsInput
from nominal_refactor_advisor.refactors.collapse_sole_subclass import CollapseSoleSubclassOperation
from nominal_refactor_advisor.refactors.dynamic_declaration_lowering import (
    MaterializeDynamicFactoryOperation,
    structural_net_loc_delta_after_dynamic_lowering,
)
from nominal_refactor_advisor.refactors.procedure_class_dissolve import DissolveProcedureClassOperation


def test_collapse_sole_subclass_rewrites_function_local_imports_and_deduplicates(tmp_path: Path) -> None:
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    mod = pkg / "batches.py"
    mod.write_text(
        textwrap.dedent(
            """
            from dataclasses import dataclass


            @dataclass(frozen=True)
            class CalibrationForwardBatch:
                tokens: int


            @dataclass(frozen=True)
            class HealBatch(CalibrationForwardBatch):
                def total_tokens(self) -> int:
                    return self.tokens
            """
        ).lstrip(),
        encoding="utf-8",
    )
    test_mod = pkg / "test_batches.py"
    test_mod.write_text(
        textwrap.dedent(
            """
            def test_local_import_only() -> None:
                from pkg.batches import HealBatch

                batch = HealBatch(tokens=8)
                assert batch.total_tokens() == 8


            def test_local_import_with_base_present() -> None:
                from pkg.batches import CalibrationForwardBatch, HealBatch

                batch: CalibrationForwardBatch = HealBatch(tokens=4)
                assert batch.total_tokens() == 4
            """
        ).lstrip(),
        encoding="utf-8",
    )

    snap = snapshot_from_paths((str(tmp_path),), include_tests=True)
    res = run_codemod(
        (CollapseSoleSubclassOperation(target=SourceRewriteTarget(file_path=str(mod), qualname="HealBatch")),),
        apply=True,
        snapshot=snap,
    )
    assert res.applied
    rewritten_test = test_mod.read_text(encoding="utf-8")
    assert "HealBatch" not in rewritten_test
    assert "    from pkg.batches import CalibrationForwardBatch\n" in rewritten_test
    assert "import CalibrationForwardBatch, CalibrationForwardBatch" not in rewritten_test
    assert "CalibrationForwardBatch(tokens=8)" in rewritten_test


def test_collapse_sole_subclass_refuses_conflicting_local_binding(tmp_path: Path) -> None:
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    mod = pkg / "models.py"
    mod.write_text(
        textwrap.dedent(
            """
            class BaseCard:
                pass


            class SubCard(BaseCard):
                def ping(self) -> int:
                    return 1
            """
        ).lstrip(),
        encoding="utf-8",
    )
    consumer = pkg / "use_cards.py"
    consumer.write_text(
        textwrap.dedent(
            """
            def run(BaseCard: int) -> int:
                from pkg.models import SubCard

                return SubCard().ping() + BaseCard
            """
        ).lstrip(),
        encoding="utf-8",
    )

    snap = snapshot_from_paths((str(tmp_path),), include_tests=True)
    with pytest.raises(ValueError, match="locally binds `BaseCard`"):
        run_codemod(
            (CollapseSoleSubclassOperation(target=SourceRewriteTarget(file_path=str(mod), qualname="SubCard")),),
            apply=False,
            snapshot=snap,
        )


def test_collapse_mixin_onto_dynamic_consumer_passes_structural_compression_and_verify_net_negative(
    tmp_path: Path,
) -> None:
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    mixin_mod = pkg / "oracle_mixin.py"
    mixin_mod.write_text(
        textwrap.dedent(
            """
            class SuffixReplayOracle:
                def score_window(self, x: int) -> int:
                    return x + 1
            """
        ).lstrip(),
        encoding="utf-8",
    )
    consumer_mod = pkg / "consumer.py"
    consumer_mod.write_text(
        textwrap.dedent(
            """
            from dataclasses import make_dataclass
            from pkg.oracle_mixin import SuffixReplayOracle

            LiveReplayConsumer = make_dataclass(
                "LiveReplayConsumer",
                [("a", int, 1), ("b", int, 2), ("c", int, 3), ("d", int, 4), ("e", int, 5), ("f", int, 6), ("g", int, 7), ("h", int, 8)],
                bases=(SuffixReplayOracle,),
                frozen=True,
            )
            """
        ).lstrip(),
        encoding="utf-8",
    )

    before_sources = {
        str(mixin_mod): mixin_mod.read_text(encoding="utf-8"),
        str(consumer_mod): consumer_mod.read_text(encoding="utf-8"),
    }
    snap = snapshot_from_paths((str(tmp_path),), include_tests=True)
    res = run_codemod(
        (CollapseSingleConsumerMixinOperation(target=SourceRewriteTarget(file_path=str(mixin_mod), qualname="SuffixReplayOracle")),),
        apply=True,
        snapshot=snap,
    )
    assert res.applied
    after_sources = {
        str(mixin_mod): mixin_mod.read_text(encoding="utf-8") if mixin_mod.exists() else "",
        str(consumer_mod): consumer_mod.read_text(encoding="utf-8"),
    }
    assert "SuffixReplayOracle" not in after_sources[str(consumer_mod)]
    assert "def score_window" in after_sources[str(consumer_mod)]
    assert structural_net_loc_delta_after_dynamic_lowering(before_sources, after_sources) < 0


def test_dissolve_procedure_class_handles_multiline_indented_constructor_args(tmp_path: Path) -> None:
    mod = tmp_path / "proc.py"
    mod.write_text(
        textwrap.dedent(
            """
            from dataclasses import dataclass


            @dataclass(frozen=True)
            class _LocalHelper:
                left: int
                right: int

                def run(self) -> int:
                    return self.left + self.right


            def compute(x: int) -> int:
                helper = _LocalHelper(
                    left=(
                        x
                        + 1
                    ),
                    right=2,
                )
                return helper.run()
            """
        ).lstrip(),
        encoding="utf-8",
    )
    snap = snapshot_from_paths((str(tmp_path),), include_tests=True)
    try:
        res = run_codemod(
            (DissolveProcedureClassOperation(target=SourceRewriteTarget(file_path=str(mod), qualname="_LocalHelper")),),
            apply=False,
            snapshot=snap,
        )
        assert res.simulation is not None
    except NeedsInput:
        pass



def test_dissolve_procedure_class_refuses_single_field_box_escaping_via_method_return(tmp_path: Path) -> None:
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    roles_mod = pkg / "router_entry.py"
    roles_mod.write_text(
        textwrap.dedent(
            '''
            from dataclasses import dataclass


            @dataclass(frozen=True)
            class LoopRoleSet:
                roles: tuple[str, ...]

                def modules(self) -> tuple[str, ...]:
                    return self.roles


            @dataclass(frozen=True)
            class StudentLoops:
                names: tuple[str, ...]

                def roles(self):
                    return LoopRoleSet(self.names)
            '''
        ).lstrip(),
        encoding="utf-8",
    )
    caller_mod = pkg / "heal_session.py"
    caller_mod.write_text(
        textwrap.dedent(
            '''
            from pkg.router_entry import StudentLoops


            def collect(loops: StudentLoops) -> tuple[str, ...]:
                loop_roles = loops.roles()
                return loop_roles.modules()
            '''
        ).lstrip(),
        encoding="utf-8",
    )
    snap = snapshot_from_paths((str(tmp_path),), include_tests=True)
    with pytest.raises(ValueError, match="preserving nominal class"):
        run_codemod(
            (DissolveProcedureClassOperation(target=SourceRewriteTarget(file_path=str(roles_mod), qualname="LoopRoleSet")),),
            apply=False,
            snapshot=snap,
        )


def test_materialize_register_member_normalizes_two_arg_super_to_zero_arg_super(tmp_path: Path) -> None:
    mod = tmp_path / "modulators.py"
    mod.write_text(
        textwrap.dedent(
            '''
            class ZeroInitStateModulator:
                def __init__(self, hidden_size: int, *, state_dim: int = 8) -> None:
                    self.hidden_size = hidden_size
                    self.state_dim = state_dim


            def register_member(base, name, method_name, **attrs):
                def _wrap(fn):
                    ns = dict(attrs)
                    ns[method_name] = fn
                    return type(name, (base,), ns)
                return _wrap


            @register_member(ZeroInitStateModulator, "TimeSenseModulator", "__init__", feature_dim=4)
            def TimeSenseModulator(self, hidden_size: int, *, time_dim: int = 16) -> None:
                super(TimeSenseModulator, self).__init__(hidden_size, state_dim=time_dim)
                self.time_dim = self.state_dim
            '''
        ).lstrip(),
        encoding="utf-8",
    )
    snap = snapshot_from_paths((str(tmp_path),), include_tests=True)
    res = run_codemod(
        (MaterializeDynamicFactoryOperation(target=SourceRewriteTarget(file_path=str(mod), qualname="TimeSenseModulator")),),
        apply=True,
        snapshot=snap,
    )
    assert res.applied
    lowered = mod.read_text(encoding="utf-8")
    assert "super().__init__(hidden_size, state_dim=time_dim)" in lowered
    assert "super(TimeSenseModulator, self)" not in lowered



def test_collapse_mixin_and_sole_subclass_refuse_base_classmethod_factory_with_added_child_fields(tmp_path: Path) -> None:
    mod = tmp_path / "proprioception.py"
    mod.write_text(
        textwrap.dedent(
            """
            from dataclasses import dataclass


            @dataclass(frozen=True)
            class TokenPassState:
                hidden: int
                stats: int
                measure = classmethod(lambda cls, hidden, start: cls(hidden, hidden - start))


            @dataclass(frozen=True)
            class ConditionedBoundary(TokenPassState):
                sensed: int
                terminal: int


            def observe(hidden: int, start: int) -> TokenPassState:
                return TokenPassState.measure(hidden, start)


            def upgrade(state: TokenPassState) -> ConditionedBoundary:
                return ConditionedBoundary(state.hidden, state.stats, sensed=1, terminal=2)
            """
        ).lstrip(),
        encoding="utf-8",
    )
    snap = snapshot_from_paths((str(tmp_path),), include_tests=True)
    with pytest.raises(ValueError, match="invokes a classmethod"):
        run_codemod(
            (CollapseSingleConsumerMixinOperation(target=SourceRewriteTarget(file_path=str(mod), qualname="TokenPassState")),),
            apply=False,
            snapshot=snap,
        )
    with pytest.raises(ValueError, match="directly constructed.*required field"):
        run_codemod(
            (CollapseSoleSubclassOperation(target=SourceRewriteTarget(file_path=str(mod), qualname="ConditionedBoundary")),),
            apply=False,
            snapshot=snap,
        )


def test_collapse_mixin_and_sole_subclass_slice_single_line_and_semicolon_bodies_cleanly(tmp_path: Path) -> None:
    mod = tmp_path / "routes.py"
    mod.write_text(
        textwrap.dedent(
            """
            from dataclasses import dataclass, field


            @dataclass
            class _RoutedRowHistory: visits: list[int] = field(default_factory=list); trajectory: list[str] = field(default_factory=list)


            @dataclass(kw_only=True)
            class _ReplayRow(_RoutedRowHistory):
                steps: int
                executed: int = 0


            @dataclass(frozen=True)
            class _StepBase:
                hidden: int; visits: list[int]; executed: int


            @dataclass(frozen=True)
            class _StepChild(_StepBase):
                loop_passes: int


            def build_row() -> _ReplayRow:
                return _ReplayRow(steps=3)


            def build_step() -> _StepChild:
                return _StepChild(hidden=1, visits=[0], executed=1, loop_passes=2)
            """
        ).lstrip(),
        encoding="utf-8",
    )
    snap1 = snapshot_from_paths((str(tmp_path),), include_tests=True)
    res1 = run_codemod(
        (CollapseSingleConsumerMixinOperation(target=SourceRewriteTarget(file_path=str(mod), qualname="_RoutedRowHistory")),),
        apply=True,
        snapshot=snap1,
    )
    assert res1.applied
    snap2 = snapshot_from_paths((str(tmp_path),), include_tests=True)
    res2 = run_codemod(
        (CollapseSingleConsumerMixinOperation(target=SourceRewriteTarget(file_path=str(mod), qualname="_StepBase")),),
        apply=True,
        snapshot=snap2,
    )
    assert res2.applied
    src = mod.read_text(encoding="utf-8")
    assert "class _RoutedRowHistory" not in src
    assert src.count("visits: list[int] = field(") == 1
    assert src.count("trajectory: list[str] = field(") == 1
    assert src.count("hidden: int") == 1
    ns: dict[str, object] = {}
    exec(compile(src, str(mod), "exec"), ns)
    row = ns["build_row"]()
    assert getattr(row, "visits") == []
    assert getattr(row, "trajectory") == []
    step = ns["build_step"]()
    assert getattr(step, "loop_passes") == 2


def test_subtree_materialize_dynamic_factory_member_closure_and_slots(tmp_path: Path) -> None:
    pkg = tmp_path / "pkg"
    sub = pkg / "sub"
    ro = pkg / "readonly_consumer"
    sub.mkdir(parents=True)
    ro.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (sub / "__init__.py").write_text("", encoding="utf-8")
    (ro / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "wire.py").write_text(
        "def declare_member(base, name, mod, **kw): return type(name, (base,), kw)\n"
        "def declare_members(base, mod, specs): return tuple(declare_member(base, k, mod, **v) for k, v in specs.items())\n"
        "def register_member(base, name, method, **kw):\n"
        "    def _d(fn): return declare_member(base, name, fn.__module__, **{**kw, method: fn})\n"
        "    return _d\n",
        encoding="utf-8",
    )
    (sub / "knobs.py").write_text(
        "from pkg.wire import declare_members, register_member\n"
        "KnobA, KnobB = declare_members(object, __name__, {'KnobA': {'__slots__': ()}, 'KnobB': {'__slots__': ()}})\n"
        "@register_member(object, 'BlockedParent', 'run')\n"
        "def BlockedParent(self) -> int:\n"
        "    return 1\n"
        "@register_member(object, 'ClosedParent', 'run')\n"
        "def ClosedParent(self) -> int:\n"
        "    return 2\n",
        encoding="utf-8",
    )
    (sub / "closed_child.py").write_text(
        "from pkg.wire import declare_member\n"
        "from pkg.sub.knobs import ClosedParent\n"
        "ClosedChild = declare_member(ClosedParent, 'ClosedChild', __name__, extra=lambda self: 3)\n",
        encoding="utf-8",
    )
    (ro / "ext.py").write_text(
        "from pkg.wire import declare_member\n"
        "from pkg.sub.knobs import BlockedParent\n"
        "ExtChild = declare_member(BlockedParent, 'ExtChild', __name__, ext_only=lambda self: 4)\n",
        encoding="utf-8",
    )

    from nominal_refactor_advisor.codemod_cli import materialize_dynamic_factory_operation
    res = run_codemod(
        materialize_dynamic_factory_operation(str(sub), ""),
        paths=tmp_path,
        read_only_paths=(ro,),
        apply=True,
    )
    assert res.applied
    knobs_after = (sub / "knobs.py").read_text(encoding="utf-8")
    closed_after = (sub / "closed_child.py").read_text(encoding="utf-8")
    assert "class KnobA" in knobs_after
    assert "tuple[object, ...]" not in knobs_after
    assert "__slots__ = ()" in knobs_after
    assert "class ClosedParent" in knobs_after
    assert "class ClosedChild(ClosedParent):" in closed_after
    # BlockedParent has an unlowered declare_member child in read-only ro/ext.py, so it must stay unlowered
    assert "class BlockedParent" not in knobs_after
    assert "BlockedParent" in knobs_after
