from __future__ import annotations

from pathlib import Path

import pytest

import nominal_refactor_advisor.refactors.dispatch_registry_family_recipes  # noqa: F401
import nominal_refactor_advisor.refactors.inheritance_family_recipes  # noqa: F401
from nominal_refactor_advisor.cli import parse_python_module_roots
from nominal_refactor_advisor.codemod import (
    EliminateManufacturedAbsenceOperation,
    EnforceAbstractMethodOperation,
    UnpackTupleSubscriptSideEffectOperation,
    codemod_plan_from_findings,
    snapshot_from_paths,
)
from nominal_refactor_advisor.codemod_runtime import (
    ExecutableRecipeEvaluation,
    MissingRecipeEvaluatorEvaluation,
    RefactorRecipe,
    RejectedRecipeEvaluation,
)
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.detectors._anti_cheat_seals import (
    BaseClassVarDiscriminantOrNoopOptOutDetector,
)
from nominal_refactor_advisor.detectors._consolidated_detectors_1 import (
    RepeatedLiteralRosterLeadDetector,
)
from nominal_refactor_advisor.detectors._mode_bag_and_sibling_predicate import (
    ManufacturedAbsenceDetector,
    TupleSubscriptSideEffectDetector,
)
from nominal_refactor_advisor.needed_input import NeededInput
from nominal_refactor_advisor.refactors.collapse_mixin import (
    CollapseSingleConsumerMixinOperation,
)
from nominal_refactor_advisor.refactors.collapse_sole_subclass import (
    CollapseSoleSubclassOperation,
)


def _write_pkg(tmp_path: Path, files: dict[str, str]) -> Path:
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    for rel, content in files.items():
        target = pkg / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    return pkg


def test_repeated_literal_roster_skips_dynamic_class_factory_field_specs(tmp_path: Path) -> None:
    pkg = _write_pkg(
        tmp_path,
        {
            "dyn_specs.py": (
                "A, B = declare_records(__name__, {\n"
                "    'A': ((('question', 'str', ''), ('answer', 'str', '')), {}),\n"
                "    'B': ((('question', 'str', ''), ('answer', 'str', '')), {}),\n"
                "})\n"
            ),
            "real_roster.py": (
                "def alpha() -> tuple[str, ...]:\n"
                "    return ('north', 'south', 'east')\n\n"
                "def beta() -> tuple[str, ...]:\n"
                "    return ('north', 'south', 'east')\n"
            ),
        },
    )
    dyn_mods = parse_python_module_roots((pkg / "dyn_specs.py",))
    assert RepeatedLiteralRosterLeadDetector().detect(dyn_mods, None) == []

    real_mods = parse_python_module_roots((pkg / "real_roster.py",))
    assert len(RepeatedLiteralRosterLeadDetector().detect(real_mods, None)) == 1


def test_collapse_mixin_promotes_surviving_generic_typevars(tmp_path: Path) -> None:
    pkg = _write_pkg(
        tmp_path,
        {
            "transport.py": (
                "from abc import ABC\n"
                "from typing import Generic, TypeVar\n\n"
                "Call = TypeVar('Call')\n\n"
                "class ToolTransport(ABC, Generic[Call]):\n"
                "    def run(self, call: Call) -> Call:\n"
                "        return call\n\n"
                "class GatedToolTransport(ToolTransport[Call]):\n"
                "    def gate(self) -> bool:\n"
                "        return True\n"
            )
        },
    )
    fp = str(pkg / "transport.py")
    snap = snapshot_from_paths((pkg,))
    op = CollapseSingleConsumerMixinOperation(
        target=SourceRewriteTarget(file_path=fp, qualname="ToolTransport")
    )
    sim = RefactorRecipe(recipe_id="gen", reason="gen").with_operation(op).simulate(snap)
    assert sim.is_clean
    rewritten = sim.simulation.rewritten_sources[fp]
    assert "class GatedToolTransport(ABC, Generic[Call]):" in rewritten
    ns: dict[str, object] = {}
    exec(compile(rewritten, fp, "exec"), ns)
    inst = ns["GatedToolTransport"]()  # type: ignore[operator]
    assert inst.run("ping") == "ping" and inst.gate() is True


def test_collapse_mixin_and_sole_subclass_preserve_classvar_on_unannotated_override(
    tmp_path: Path,
) -> None:
    pkg = _write_pkg(
        tmp_path,
        {
            "mixin_cv.py": (
                "from typing import ClassVar\n\n"
                "class MixinRoot:\n"
                "    pass\n\n"
                "class DeclaredMixinModel(MixinRoot):\n"
                "    declared_name: ClassVar[str]\n\n"
                "class MixinRateLimits(DeclaredMixinModel):\n"
                "    declared_name = 'rate_limits'\n"
                "    limit: int = 100\n"
            ),
            "sole_cv.py": (
                "from typing import ClassVar\n\n"
                "class SoleRoot:\n"
                "    pass\n\n"
                "class DeclaredSoleModel(SoleRoot):\n"
                "    declared_name: ClassVar[str] = 'base'\n\n"
                "class SoleRateLimits(DeclaredSoleModel):\n"
                "    declared_name = 'rate_limits'\n"
            ),
        },
    )
    fp_mixin = str(pkg / "mixin_cv.py")
    fp_sole = str(pkg / "sole_cv.py")
    snap = snapshot_from_paths((pkg,))

    sim_mixin = (
        RefactorRecipe(recipe_id="m", reason="m")
        .with_operation(
            CollapseSingleConsumerMixinOperation(
                target=SourceRewriteTarget(file_path=fp_mixin, qualname="DeclaredMixinModel")
            )
        )
        .simulate(snap)
    )
    assert sim_mixin.is_clean
    out_mixin = sim_mixin.simulation.rewritten_sources[fp_mixin]
    assert "declared_name: ClassVar[str]" in out_mixin
    ns_m: dict[str, object] = {}
    exec(compile(out_mixin, fp_mixin, "exec"), ns_m)
    assert ns_m["MixinRateLimits"].declared_name == "rate_limits"  # type: ignore[attr-defined]

    sim_sole = (
        RefactorRecipe(recipe_id="s", reason="s")
        .with_operation(
            CollapseSoleSubclassOperation(
                target=SourceRewriteTarget(file_path=fp_sole, qualname="SoleRateLimits")
            )
        )
        .simulate(snap)
    )
    assert sim_sole.is_clean
    out_sole = sim_sole.simulation.rewritten_sources[fp_sole]
    assert "declared_name: ClassVar[str] = 'rate_limits'" in out_sole
    ns_s: dict[str, object] = {}
    exec(compile(out_sole, fp_sole, "exec"), ns_s)
    assert ns_s["DeclaredSoleModel"].declared_name == "rate_limits"  # type: ignore[attr-defined]


def test_collapse_sole_subclass_relocates_after_forward_dependency_and_guards_cycles(
    tmp_path: Path,
) -> None:
    pkg = _write_pkg(
        tmp_path,
        {
            "order.py": (
                "class TeamContext:\n"
                "    def base_val(self) -> int:\n"
                "        return 7\n\n"
                "class OrderedProblems:\n"
                "    pass\n\n"
                "class ConcreteTeamContext(TeamContext):\n"
                "    def current(self, order: tuple[type, ...] = (OrderedProblems,)) -> tuple[type, ...]:\n"
                "        return order\n"
            ),
            "cycle.py": (
                "class CycleBase:\n"
                "    tag = 1\n\n"
                "INTERVENING = CycleBase.tag\n\n"
                "class CycleChild(CycleBase):\n"
                "    copied = INTERVENING\n"
            ),
        },
    )
    fp_order = str(pkg / "order.py")
    fp_cycle = str(pkg / "cycle.py")
    snap = snapshot_from_paths((pkg,))

    sim_ok = (
        RefactorRecipe(recipe_id="ord", reason="ord")
        .with_operation(
            CollapseSoleSubclassOperation(
                target=SourceRewriteTarget(file_path=fp_order, qualname="ConcreteTeamContext")
            )
        )
        .simulate(snap)
    )
    assert sim_ok.is_clean
    out_order = sim_ok.simulation.rewritten_sources[fp_order]
    assert out_order.index("class OrderedProblems:") < out_order.index("class TeamContext:")
    ns: dict[str, object] = {}
    exec(compile(out_order, fp_order, "exec"), ns)
    ctx = ns["TeamContext"]()  # type: ignore[operator]
    assert ctx.base_val() == 7 and ctx.current() == (ns["OrderedProblems"],)

    with pytest.raises(ValueError, match="import-time evaluation cycle"):
        RefactorRecipe(recipe_id="cyc", reason="cyc").with_operation(
            CollapseSoleSubclassOperation(
                target=SourceRewriteTarget(file_path=fp_cycle, qualname="CycleChild")
            )
        ).simulate(snap)


def test_collapse_sole_subclass_refuses_child_constructor_when_base_constructed(
    tmp_path: Path,
) -> None:
    pkg = _write_pkg(
        tmp_path,
        {
            "errors.py": (
                "class PiHelperError(Exception):\n"
                "    pass\n\n"
                "class PiHelperCommandError(PiHelperError):\n"
                "    def __init__(self, exit_code: int) -> None:\n"
                "        super().__init__(f'exit={exit_code}')\n"
                "        self.exit_code = exit_code\n\n"
                "def fail_plain() -> None:\n"
                "    raise PiHelperError('plain message')\n"
            )
        },
    )
    fp = str(pkg / "errors.py")
    snap = snapshot_from_paths((pkg,))
    with pytest.raises(ValueError, match="directly constructed"):
        RefactorRecipe(recipe_id="err", reason="err").with_operation(
            CollapseSoleSubclassOperation(
                target=SourceRewriteTarget(file_path=fp, qualname="PiHelperCommandError")
            )
        ).simulate(snap)


def test_manufactured_absence_rewrites_loops_walrus_and_preserves_falsy_values(
    tmp_path: Path,
) -> None:
    pkg = _write_pkg(
        tmp_path,
        {
            "absence.py": (
                "class Node:\n"
                "    pass\n\n"
                "def walk_init_get(parents: dict[int, Node], n: Node) -> int:\n"
                "    steps = 0\n"
                "    cur = parents.get(id(n))\n"
                "    while cur is not None:\n"
                "        steps += 1\n"
                "        cur = parents.get(id(cur))\n"
                "    return steps\n\n"
                "def walk_seed_node(parents: dict[int, Node], n: Node) -> int:\n"
                "    steps = 0\n"
                "    cur: Node | None = n\n"
                "    while cur is not None:\n"
                "        steps += 1\n"
                "        cur = parents.get(id(cur))\n"
                "    return steps\n\n"
                "def lookup_zero_safe(counts: dict[str, int], key: str) -> int:\n"
                "    val = counts.get(key)\n"
                "    if val is not None:\n"
                "        return val + 10\n"
                "    return -1\n\n"
                "def populate_cache(cache: dict[str, int], key: str) -> int:\n"
                "    if (entry := cache.get(key)) is None:\n"
                "        entry = len(key)\n"
                "        cache[key] = entry\n"
                "    return entry\n\n"
                "class HasFlagBag:\n"
                "    has_int: bool = False\n"
                "    int_value: int = 0\n"
                "    has_text: bool = False\n"
                "    text_value: str = ''\n"
            )
        },
    )
    fp = str(pkg / "absence.py")
    mods = parse_python_module_roots((pkg,))
    snap = snapshot_from_paths((pkg,))
    findings = ManufacturedAbsenceDetector().detect(mods, None)
    assert len(findings) == 4

    plan = codemod_plan_from_findings(findings, selector_context=snap)
    evals = [rec.evaluation for rec in plan.report.records]
    assert not any(isinstance(ev, MissingRecipeEvaluatorEvaluation) for ev in evals)
    exec_evals = [ev for ev in evals if isinstance(ev, ExecutableRecipeEvaluation)]
    rej_evals = [ev for ev in evals if isinstance(ev, RejectedRecipeEvaluation)]
    assert len(exec_evals) == 3
    assert len(rej_evals) == 1
    assert rej_evals[0].needs == (NeededInput.SOURCE_CHANGE,)

    sim = plan.simulate(snap)
    rewritten = sim.document_simulation.simulation.rewritten_sources[fp]
    assert "is not None" not in rewritten

    ns: dict[str, object] = {}
    exec(compile(rewritten, fp, "exec"), ns)
    n1, n2, n3 = ns["Node"](), ns["Node"](), ns["Node"]()  # type: ignore[operator]
    parents = {id(n1): n2, id(n2): n3}
    assert ns["walk_init_get"](parents, n1) == 2  # type: ignore[operator]
    assert ns["walk_init_get"](parents, n3) == 0  # type: ignore[operator]
    assert ns["walk_seed_node"](parents, n1) == 3  # type: ignore[operator]
    assert ns["lookup_zero_safe"]({"zero": 0}, "zero") == 10  # type: ignore[operator]
    assert ns["lookup_zero_safe"]({"zero": 0}, "missing") == -1  # type: ignore[operator]
    c: dict[str, int] = {"zero": 0}
    assert ns["populate_cache"](c, "zero") == 0  # type: ignore[operator]
    assert ns["populate_cache"](c, "abcd") == 4 and c["abcd"] == 4  # type: ignore[operator]

    # Also verify direct ternary operation
    p_tern = pkg / "tern.py"
    p_tern.write_text(
        "def probe(table: dict[str, int], k: str) -> int:\n"
        "    return -1 if (v := table.get(k)) is None else v + 1\n",
        encoding="utf-8",
    )
    snap2 = snapshot_from_paths((pkg,))
    sim_tern = (
        RefactorRecipe(recipe_id="tern", reason="tern")
        .with_operation(
            EliminateManufacturedAbsenceOperation(
                target=SourceRewriteTarget(file_path=str(p_tern), qualname="probe"),
                bind_line=2,
                compare_line=2,
            )
        )
        .simulate(snap2)
    )
    assert sim_tern.is_clean
    out_tern = sim_tern.simulation.rewritten_sources[str(p_tern)]
    assert "k not in table" in out_tern and "table[k] + 1" in out_tern
    sim_pop = (
        RefactorRecipe(recipe_id="pop", reason="pop")
        .with_operation(
            EliminateManufacturedAbsenceOperation(
                target=SourceRewriteTarget(file_path=fp, qualname="populate_cache"),
                bind_line=27,
                compare_line=27,
            )
        )
        .simulate(snap2)
    )
    assert sim_pop.is_clean
    assert "if key not in cache:" in sim_pop.simulation.rewritten_sources[fp]


def test_unpack_tuple_subscript_side_effect_handles_inline_multiline_and_post_effects(
    tmp_path: Path,
) -> None:
    pkg = _write_pkg(
        tmp_path,
        {
            "tuples.py": (
                "class Effect:\n"
                "    def inline_void(self, log: list[str]): return (log.append('a'), None)[1]\n\n"
                "    def multi_return(self, log: list[str]) -> int:\n"
                "        return (log.append('b'), 42)[1]\n\n"
                "    def post_effect(self, log: list[str]) -> int:\n"
                "        return (len(log), log.append('after'))[0]\n\n"
                "    def in_lambda(self, log: list[str]):\n"
                "        fn = lambda: (log.append('x'), None)[1]\n"
                "        return fn\n"
            )
        },
    )
    fp = str(pkg / "tuples.py")
    mods = parse_python_module_roots((pkg,))
    snap = snapshot_from_paths((pkg,))
    findings = TupleSubscriptSideEffectDetector().detect(mods, None)
    assert len(findings) >= 3

    plan = codemod_plan_from_findings(findings, selector_context=snap)
    evals = [rec.evaluation for rec in plan.report.records]
    assert not any(isinstance(ev, MissingRecipeEvaluatorEvaluation) for ev in evals)
    for ev in evals:
        if isinstance(ev, RejectedRecipeEvaluation):
            assert ev.needs == (NeededInput.SOURCE_CHANGE,)

    sim = plan.simulate(snap)
    rewritten = sim.document_simulation.simulation.rewritten_sources[fp]
    ns: dict[str, object] = {}
    exec(compile(rewritten, fp, "exec"), ns)
    eff = ns["Effect"]()  # type: ignore[operator]
    events: list[str] = []
    assert eff.inline_void(events) is None
    assert eff.multi_return(events) == 42
    assert eff.post_effect(events) == 2
    assert events == ["a", "b", "after"]

    # Confirm direct operation on lambda line fails closed with SOURCE_CHANGE
    op_lam = UnpackTupleSubscriptSideEffectOperation(
        target=SourceRewriteTarget(file_path=fp, qualname="Effect.in_lambda"),
        line=10,
    )
    with pytest.raises(ValueError, match="nested inside an expression or lambda"):
        RefactorRecipe(recipe_id="lam", reason="lam").with_operation(op_lam).simulate(snap)


def test_discriminant_synthesizer_handles_declared_name_value_family_and_noop_hooks(
    tmp_path: Path,
) -> None:
    pkg = _write_pkg(
        tmp_path,
        {
            "disc.py": (
                "from typing import ClassVar\n\n"
                "class DeclaredFamily:\n"
                "    declared_name: ClassVar[str]\n"
                "    def __init_subclass__(cls, *, declared_name: str | None = None, affix: str = '', **kw):\n"
                "        super().__init_subclass__(**kw)\n\n"
                "class Scope(DeclaredFamily, affix='Scope', declared_name=None):\n"
                "    pass\n\n"
                "class WholeTaskScope(Scope):\n"
                "    pass\n\n"
                "class SlotTaskScope(Scope, declared_name='slot'):\n"
                "    pass\n\n"
                "def adjust_lr(scope: Scope, current_lr: float) -> float:\n"
                "    return current_lr * 0.5 if scope.declared_name == 'slot' else current_lr\n\n"
                "class FlatMetricSpec:\n"
                "    declared_name: str = ''\n"
                "    def eval_metric(self) -> float:\n"
                "        if self.declared_name == 'accuracy':\n"
                "            return 1.0\n"
                "        return 0.0\n\n"
                "class UnusedHookBase:\n"
                "    def dead_hook(self) -> int:\n"
                "        return 1\n\n"
                "class UnusedHookChild(UnusedHookBase):\n"
                "    def dead_hook(self) -> None:\n"
                "        pass\n\n"
                "class ActiveHookBase:\n"
                "    def live_hook(self) -> int:\n"
                "        return 2\n\n"
                "class ActiveHookChild(ActiveHookBase):\n"
                "    def live_hook(self) -> None:\n"
                "        pass\n\n"
                "def invoke_live(h: ActiveHookBase) -> int | None:\n"
                "    return h.live_hook()\n"
            )
        },
    )
    fp = str(pkg / "disc.py")
    mods = parse_python_module_roots((pkg,))
    snap = snapshot_from_paths((pkg,))
    findings = BaseClassVarDiscriminantOrNoopOptOutDetector().detect(
        mods, snap.compact_class_index
    )
    assert len(findings) == 4

    plan = codemod_plan_from_findings(findings, selector_context=snap)
    evals = [rec.evaluation for rec in plan.report.records]
    assert not any(isinstance(ev, MissingRecipeEvaluatorEvaluation) for ev in evals)
    exec_evals = [ev for ev in evals if isinstance(ev, ExecutableRecipeEvaluation)]
    rej_evals = [ev for ev in evals if isinstance(ev, RejectedRecipeEvaluation)]
    assert len(exec_evals) == 2
    assert len(rej_evals) == 2
    for rej in rej_evals:
        assert rej.needs == (NeededInput.SOURCE_CHANGE,)

    sim = plan.simulate(snap)
    rewritten = sim.document_simulation.simulation.rewritten_sources[fp]
    assert "def adjust_lr(self, current_lr: float) -> float:" in rewritten
    assert "-> object:" not in rewritten
    assert "declared_name='slot'" in rewritten
    assert "dead_hook" not in rewritten

    ns: dict[str, object] = {}
    exec(compile(rewritten, fp, "exec"), ns)
    whole = ns["WholeTaskScope"]()  # type: ignore[operator]
    slot = ns["SlotTaskScope"]()  # type: ignore[operator]
    assert ns["adjust_lr"](whole, 2.0) == 2.0  # type: ignore[operator]
    assert ns["adjust_lr"](slot, 2.0) == 1.0  # type: ignore[operator]


def test_enforce_abstractmethod_refuses_enum_descendant_metaclass_conflict(
    tmp_path: Path,
) -> None:
    pkg = _write_pkg(
        tmp_path,
        {
            "colour.py": (
                "from enum import Enum\n\n"
                "class ThemeValue:\n"
                "    def css(self) -> str:\n"
                "        raise NotImplementedError('subclasses implement css')\n\n"
                "class TextStyle(ThemeValue, Enum):\n"
                "    BOLD = 'bold'\n"
            )
        },
    )
    fp = str(pkg / "colour.py")
    snap = snapshot_from_paths((pkg,))
    op = EnforceAbstractMethodOperation(
        target=SourceRewriteTarget(file_path=fp, qualname="ThemeValue")
    )
    with pytest.raises(ValueError, match="metaclass conflict"):
        RefactorRecipe(recipe_id="abc_enum", reason="abc_enum").with_operation(op).simulate(snap)
