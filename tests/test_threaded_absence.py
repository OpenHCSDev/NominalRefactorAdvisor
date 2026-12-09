"""Tests for Pattern 44 (`threaded_absence`) Held/Absent nominal family codemod."""

from __future__ import annotations

from pathlib import Path

import pytest

from nominal_refactor_advisor.ast_tools import (
    PythonSourcePathPolicy,
    parse_python_modules,
)
from nominal_refactor_advisor.codemod import codemod_plan_from_findings
from nominal_refactor_advisor.codemod_runtime import (
    CodemodBackend,
    CodemodPlanDocument,
    CodemodSourceSnapshot,
)
from nominal_refactor_advisor.detectors._base import DetectorConfig
from nominal_refactor_advisor.detectors._relocations import ThreadedAbsenceDetector
from nominal_refactor_advisor.json_reports import json_report_object
from nominal_refactor_advisor.needed_input import NeededInput
from nominal_refactor_advisor.owner_picks import OwnerPick, OwnerPicks
from nominal_refactor_advisor.scan_cache import ScanCache


def _write(root: Path, files: dict[str, str]) -> None:
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)


def _scan(root: Path):
    modules = parse_python_modules(
        root,
        use_parse_cache=False,
        source_policy=PythonSourcePathPolicy(include_tests=False),
    )
    snap = CodemodSourceSnapshot.from_modules(modules)
    with ScanCache.scope():
        findings = ThreadedAbsenceDetector().detect(modules, DetectorConfig())
    return modules, snap, findings


def test_threaded_absence_void_helper_scaffolds_noop_base_and_rewrites_callers(
    tmp_path: Path,
) -> None:
    """A private void helper probing `gallery_dir is not None` scaffolds a base with a
    default no-op method, `Absent<Family>`, `Held<Family>(value: T)`, and `from_optional`,
    and rewrites literal `None`, non-None, ternary, and dynamic callers."""

    source = (
        "from __future__ import annotations\n\n\n"
        "def _record_tag(gallery_dir: str | None, step: int, log: list[str]) -> None:\n"
        "    if gallery_dir is not None:\n"
        "        log.append(f'{gallery_dir}/step_{step}')\n\n\n"
        "def run_all(\n"
        "    step: int, save: bool, root: str, maybe: str | None, log: list[str]\n"
        ") -> None:\n"
        "    _record_tag(None, step, log)\n"
        "    _record_tag(root, step, log)\n"
        "    _record_tag(root if save else None, step, log)\n"
        "    _record_tag(maybe, step, log)\n"
    )
    _write(tmp_path, {"pkg/__init__.py": "", "pkg/gallery.py": source})
    _modules, snap, findings = _scan(tmp_path)
    assert len(findings) == 1
    detector = ThreadedAbsenceDetector()

    unpicked = detector.evaluate_recipe_for_finding(findings[0], snap)
    assert unpicked.recipe is None
    assert NeededInput.OWNER_PICK in unpicked.needs

    picks = OwnerPicks(
        "picks.json",
        "",
        (
            OwnerPick(
                finding=findings[0].stable_id,
                owner="_record_tag",
                because="gallery dir absence belongs on a nominal target family",
                name="GalleryTarget",
                judgement="Nominal gallery export target deciding whether to record a step.",
                hoisted_name="record_step",
                hoisted_judgement="Record this step when a gallery directory is held.",
            ),
        ),
    )
    picked, report = picks.applied(findings)
    assert not report.unmatched
    plan = codemod_plan_from_findings(picked, selector_context=snap)
    assert plan.report.candidate_count == 1
    sim = plan.document.simulate(snap)
    assert sim.is_clean, sim.preflight_report

    replay = CodemodPlanDocument.from_json_value(
        json_report_object(plan.document)
    ).simulate(snap, backend=CodemodBackend.AST_SPAN)
    rewritten = sim.simulation.rewritten_sources[str(tmp_path / "pkg/gallery.py")]
    assert (
        replay.simulation.rewritten_sources[str(tmp_path / "pkg/gallery.py")]
        == rewritten
    )
    sim.apply()

    assert "class GalleryTarget(ABC):" in rewritten
    assert "class AbsentGalleryTarget(GalleryTarget):" in rewritten
    assert "class HeldGalleryTarget(GalleryTarget):" in rewritten
    assert "def from_optional(cls, value: str | None) -> GalleryTarget:" in rewritten
    assert "_record_tag(AbsentGalleryTarget(), step, log)" in rewritten
    assert "_record_tag(HeldGalleryTarget(root), step, log)" in rewritten
    assert (
        "_record_tag(HeldGalleryTarget(root) if save else AbsentGalleryTarget(), step, log)"
        in rewritten
    )
    assert "_record_tag(GalleryTarget.from_optional(maybe), step, log)" in rewritten

    ns: dict[str, object] = {}
    exec(compile(rewritten, "gallery.py", "exec"), ns)
    log1: list[str] = []
    ns["run_all"](7, True, "/g", "/m", log1)  # type: ignore[operator]
    assert log1 == ["/g/step_7", "/g/step_7", "/m/step_7"]
    log2: list[str] = []
    ns["run_all"](9, False, "/g", None, log2)  # type: ignore[operator]
    assert log2 == ["/g/step_9"]

    _, _, after_findings = _scan(tmp_path)
    assert after_findings == []


def test_threaded_absence_returning_method_cross_module_callers_and_embedded_ternary(
    tmp_path: Path,
) -> None:
    """A staticmethod with early return (`if max_tokens is None: return True; ...`)
    and a cross-module caller plus an embedded ternary branch both rewrite cleanly
    with `@abstractmethod`, cross-module imports, and exact runtime parity."""

    _write(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/budget.py": (
                "from __future__ import annotations\n\n"
                "from dataclasses import dataclass\n\n\n"
                "@dataclass(frozen=True)\n"
                "class Row:\n"
                "    tokens: int\n\n\n"
                "class Attempt:\n"
                "    @staticmethod\n"
                "    def _prompt_fits(row: Row, max_tokens: int | None) -> bool:\n"
                "        if max_tokens is None:\n"
                "            return True\n"
                "        return row.tokens < max_tokens\n\n"
                "    def keep_unbounded(self, row: Row) -> bool:\n"
                "        return self._prompt_fits(row, None)\n\n\n"
                "def _announce_verb(previous: str | None) -> str:\n"
                "    verb = 'Hot-swapped' if previous is not None else 'Serving'\n"
                "    return f'[{verb}]'\n\n\n"
                "def format_initial() -> str:\n"
                "    return _announce_verb(None)\n\n\n"
                "def format_swap(prev: str) -> str:\n"
                "    return _announce_verb(prev)\n"
            ),
            "pkg/caller.py": (
                "from __future__ import annotations\n\n"
                "from pkg.budget import Attempt, Row\n\n\n"
                "def check_bounded(tokens: int, limit: int) -> bool:\n"
                "    return Attempt._prompt_fits(Row(tokens), limit)\n"
            ),
        },
    )

    _modules, snap, findings = _scan(tmp_path)
    by_sym = {f.evidence[0].symbol: f for f in findings}
    assert set(by_sym) == {"Attempt._prompt_fits", "_announce_verb"}

    picks = OwnerPicks(
        "picks.json",
        "",
        (
            OwnerPick(
                finding=by_sym["Attempt._prompt_fits"].stable_id,
                owner="Attempt._prompt_fits",
                because="prompt token limit belongs on a nominal budget family",
                name="PromptTokenBudget",
                judgement="Nominal prompt token budget deciding whether a row fits.",
                hoisted_name="fits_row",
            ),
            OwnerPick(
                finding=by_sym["_announce_verb"].stable_id,
                owner="_announce_verb",
                because="previous revision absence belongs on a nominal prior-revision family",
                name="PriorRevision",
                judgement="Nominal prior revision deciding announcement phrasing.",
                hoisted_name="announce_verb",
            ),
        ),
    )
    picked, report = picks.applied(findings)
    assert not report.unmatched
    plan = codemod_plan_from_findings(picked, selector_context=snap)
    assert plan.report.candidate_count == 2
    sim = plan.document.simulate(snap)
    assert sim.is_clean, sim.preflight_report
    sim.apply()

    budget_after = (tmp_path / "pkg/budget.py").read_text()
    caller_after = (tmp_path / "pkg/caller.py").read_text()
    assert "@abstractmethod" in budget_after
    assert "from_optional" not in budget_after
    assert "class PromptTokenBudget(ABC):" in budget_after
    assert "class PriorRevision(ABC):" in budget_after
    assert "HeldPromptTokenBudget" in caller_after
    assert "Attempt._prompt_fits(Row(tokens), HeldPromptTokenBudget(limit))" in caller_after

    budget_ns: dict[str, object] = {}
    exec(compile(budget_after, "budget.py", "exec"), budget_ns)
    assert budget_ns["Attempt"]().keep_unbounded(budget_ns["Row"](500)) is True  # type: ignore[operator]
    assert budget_ns["format_initial"]() == "[Serving]"  # type: ignore[operator]
    assert budget_ns["format_swap"]("v1") == "[Hot-swapped]"  # type: ignore[operator]

    caller_ns: dict[str, object] = {
        "Attempt": budget_ns["Attempt"],
        "Row": budget_ns["Row"],
        "HeldPromptTokenBudget": budget_ns["HeldPromptTokenBudget"],
    }
    caller_exec = "\n".join(
        line
        for line in caller_after.splitlines()
        if not line.startswith("from pkg.budget import")
    )
    exec(compile(caller_exec, "caller.py", "exec"), caller_ns)
    assert caller_ns["check_bounded"](10, 20) is True  # type: ignore[operator]
    assert caller_ns["check_bounded"](25, 20) is False  # type: ignore[operator]

    _, _, after_findings = _scan(tmp_path)
    assert after_findings == []


def test_threaded_absence_refuses_unsound_callers_and_escaped_parameter(
    tmp_path: Path,
) -> None:
    """Parameters still referenced outside the pushed branch, functions passed as
    first-class values, `*args` splats, `__all__` exports, and overridden methods
    must all stay soundly refused."""

    _write(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/unsafe.py": (
                "from __future__ import annotations\n\n"
                "__all__ = ['exported_fn']\n\n\n"
                "def _still_used(x: str | None) -> str | None:\n"
                "    if x is not None:\n"
                "        _ = len(x)\n"
                "    return x\n\n\n"
                "def _callback_fn(x: str | None) -> int:\n"
                "    if x is None:\n"
                "        return 0\n"
                "    return len(x)\n\n\n"
                "def _splatted(x: str | None) -> int:\n"
                "    if x is None:\n"
                "        return 0\n"
                "    return len(x)\n\n\n"
                "def exported_fn(x: str | None) -> int:\n"
                "    if x is None:\n"
                "        return 0\n"
                "    return len(x)\n\n\n"
                "class Base:\n"
                "    def _overridden(self, x: str | None) -> int:\n"
                "        if x is None:\n"
                "            return 0\n"
                "        return len(x)\n\n\n"
                "class Child(Base):\n"
                "    def _overridden(self, x: str | None) -> int:\n"
                "        return len(x or '')\n\n\n"
                "def use_them(args: tuple[str | None, ...]) -> None:\n"
                "    _still_used(None)\n"
                "    cb = _callback_fn\n"
                "    _ = cb(None)\n"
                "    _splatted(*args)\n"
                "    exported_fn(None)\n"
                "    Base()._overridden(None)\n"
            ),
        },
    )

    _modules, snap, findings = _scan(tmp_path)
    by_sym = {f.evidence[0].symbol: f for f in findings}
    detector = ThreadedAbsenceDetector()

    for sym, expected_substr in (
        ("_still_used", "still referenced outside"),
        ("_callback_fn", "references `_callback_fn` as a value"),
        ("_splatted", "uses `*args` or `**kwargs`"),
        ("exported_fn", "listed in `__all__`"),
        ("Base._overridden", "also uses `x` in `_overridden`"),
    ):
        ev = detector.evaluate_recipe_for_finding(by_sym[sym], snap)
        assert ev.recipe is None
        assert NeededInput.OWNER_PICK not in ev.needs, (sym, ev.reason)
        assert expected_substr in ev.reason, (sym, ev.reason)


def test_threaded_absence_compound_boolop_returns_ifs_ifexp_and_comprehension(
    tmp_path: Path,
) -> None:
    """Compound `BoolOp` shapes (`return param is None or ...`, `return bool(param is not None and ...)`,
    `if param is None or ...: return ...`, `if param is not None and ...: ... else: ...`,
    `A if param is None or ... else B`, and comprehension filter) all push cleanly with runtime parity."""

    source = (
        "from __future__ import annotations\n\n\n"
        "def _matches(target: str | None, items: tuple[str, ...]) -> bool:\n"
        "    return target is None or target in items\n\n\n"
        "def _has_prefix(prefix: str | None, text: str) -> bool:\n"
        "    return bool(prefix is not None and text.startswith(prefix))\n\n\n"
        "def _advance(current: str | None, blocked: frozenset[str]) -> str:\n"
        "    if current is None or current in blocked:\n"
        "        return 'stop'\n"
        "    return f'go:{current}'\n\n\n"
        "def _pick_mode(tag: str | None, strict: bool) -> str:\n"
        "    if tag is not None and (strict or len(tag) > 2):\n"
        "        return f'tagged:{tag}'\n"
        "    else:\n"
        "        return 'plain'\n\n\n"
        "def _label(opt: str | None) -> str:\n"
        "    return 'fast' if opt is None or opt == 'auto' else f'custom:{opt}'\n\n\n"
        "def _filter_items(cut: int | None, values: tuple[int, ...]) -> tuple[int, ...]:\n"
        "    return tuple(v for v in values if cut is None or v <= cut)\n\n\n"
        "def run_suite() -> tuple[object, ...]:\n"
        "    return (\n"
        "        _matches(None, ('a',)),\n"
        "        _matches('a', ('a',)),\n"
        "        _matches('b', ('a',)),\n"
        "        _has_prefix(None, 'abc'),\n"
        "        _has_prefix('ab', 'abc'),\n"
        "        _has_prefix('zz', 'abc'),\n"
        "        _advance(None, frozenset({'x'})),\n"
        "        _advance('x', frozenset({'x'})),\n"
        "        _advance('y', frozenset({'x'})),\n"
        "        _pick_mode(None, True),\n"
        "        _pick_mode('a', False),\n"
        "        _pick_mode('a', True),\n"
        "        _pick_mode('long', False),\n"
        "        _label(None),\n"
        "        _label('auto'),\n"
        "        _label('gpu'),\n"
        "        _filter_items(None, (1, 5, 9)),\n"
        "        _filter_items(5, (1, 5, 9)),\n"
        "    )\n"
    )
    _write(tmp_path, {"pkg/__init__.py": "", "pkg/compound.py": source})

    ns_before: dict[str, object] = {}
    exec(compile(source, "compound.py", "exec"), ns_before)
    expected = ns_before["run_suite"]()  # type: ignore[operator]

    _, snap, findings = _scan(tmp_path)
    by_sym = {f.evidence[0].symbol: f for f in findings}
    assert set(by_sym) == {
        "_matches",
        "_has_prefix",
        "_advance",
        "_pick_mode",
        "_label",
        "_filter_items",
    }

    pick_specs = (
        ("_matches", "MatchTarget", "Nominal match target.", None),
        ("_has_prefix", "PrefixFilter", "Nominal prefix filter.", None),
        ("_advance", "StepCursor", "Nominal step cursor.", None),
        ("_pick_mode", "ModeTag", "Nominal mode tag.", None),
        ("_label", "LabelOption", "Nominal label option.", None),
        ("_filter_items", "ItemCutoff", "Nominal item cutoff.", "allows_item"),
    )
    picks = OwnerPicks(
        "picks.json",
        "",
        tuple(
            OwnerPick(
                finding=by_sym[sym].stable_id,
                owner=sym,
                because=f"{sym} owns its absence family",
                name=fam,
                judgement=doc,
                hoisted_name=hoist,
            )
            for sym, fam, doc, hoist in pick_specs
        ),
    )
    picked, report = picks.applied(findings)
    assert not report.unmatched
    plan = codemod_plan_from_findings(picked, selector_context=snap)
    assert plan.report.candidate_count == 6
    sim = plan.document.simulate(snap)
    assert sim.is_clean, sim.preflight_report
    sim.apply()

    rewritten = (tmp_path / "pkg/compound.py").read_text(encoding="utf-8")
    ns_after: dict[str, object] = {}
    exec(compile(rewritten, "compound.py", "exec"), ns_after)
    assert ns_after["run_suite"]() == expected  # type: ignore[operator]

    _, _, after_findings = _scan(tmp_path)
    assert after_findings == []


def test_threaded_absence_single_brancher_overriding_hierarchy_across_modules(
    tmp_path: Path,
) -> None:
    """An overriding hierarchy where one concrete method branches on `param: T | None`
    while every other override is an abstract stub, unused, or `del`-only rewrites
    the parameter across the entire hierarchy (including cross-module subclasses)
    and wraps all closed callers."""

    _write(
        tmp_path,
        {
            "hier/__init__.py": "",
            "hier/core.py": (
                "from __future__ import annotations\n"
                "from abc import ABC, abstractmethod\n\n\n"
                "class BaseValidator(ABC):\n"
                "    @abstractmethod\n"
                "    def format_note(self, field_name: str | None) -> str:\n"
                '        """Format a validation note."""\n\n\n'
                "class DetailedValidator(BaseValidator):\n"
                "    def format_note(self, field_name: str | None) -> str:\n"
                "        if field_name is None:\n"
                "            return 'missing'\n"
                "        return f'field:{field_name}'\n\n\n"
                "class SilentValidator(BaseValidator):\n"
                "    def format_note(self, field_name: str | None) -> str:\n"
                "        del field_name\n"
                "        return 'ok'\n"
            ),
            "hier/ext.py": (
                "from __future__ import annotations\n"
                "from hier.core import BaseValidator, DetailedValidator, SilentValidator\n\n\n"
                "class UnusedValidator(BaseValidator):\n"
                "    def format_note(self, field_name: str | None) -> str:\n"
                "        return 'unused'\n\n\n"
                "def run_all() -> tuple[str, ...]:\n"
                "    items: list[BaseValidator] = [\n"
                "        DetailedValidator(),\n"
                "        SilentValidator(),\n"
                "        UnusedValidator(),\n"
                "    ]\n"
                "    return (\n"
                "        *(v.format_note(None) for v in items),\n"
                "        *(v.format_note('alpha') for v in items),\n"
                "        DetailedValidator().format_note(None),\n"
                "    )\n"
            ),
        },
    )

    _, snap, findings = _scan(tmp_path)
    assert len(findings) == 1
    assert findings[0].evidence[0].symbol == "DetailedValidator.format_note"

    picks = OwnerPicks(
        "picks.json",
        "",
        (
            OwnerPick(
                finding=findings[0].stable_id,
                owner="DetailedValidator.format_note",
                because="field name presence belongs on a nominal family",
                name="FieldNameChoice",
                judgement="Present or absent field name for validation.",
            ),
        ),
    )
    picked, report = picks.applied(findings)
    assert not report.unmatched
    plan = codemod_plan_from_findings(picked, selector_context=snap)
    assert plan.report.candidate_count == 1, plan.report
    sim = plan.document.simulate(snap)
    assert sim.is_clean, sim.preflight_report
    sim.apply()

    after_core = (tmp_path / "hier/core.py").read_text()
    after_ext = (tmp_path / "hier/ext.py").read_text()
    assert "class FieldNameChoice(ABC):" in after_core
    assert after_core.count("field_name: FieldNameChoice") == 3
    assert "field_name: FieldNameChoice" in after_ext
    assert "from hier.core import" in after_ext
    assert "AbsentFieldNameChoice()" in after_ext
    assert "HeldFieldNameChoice('alpha')" in after_ext

    import importlib
    import sys as _sys

    for key in [k for k in _sys.modules if k == "hier" or k.startswith("hier.")]:
        del _sys.modules[key]
    _sys.path.insert(0, str(tmp_path))
    try:
        ext_mod = importlib.import_module("hier.ext")
        assert ext_mod.run_all() == (
            "missing",
            "ok",
            "unused",
            "field:alpha",
            "ok",
            "unused",
            "missing",
        )
    finally:
        if _sys.path and _sys.path[0] == str(tmp_path):
            _sys.path.pop(0)
        for key in [k for k in _sys.modules if k == "hier" or k.startswith("hier.")]:
            del _sys.modules[key]

    _, _, after_findings = _scan(tmp_path)
    assert after_findings == []


def test_threaded_absence_multi_brancher_and_super_forwarding_hierarchy(
    tmp_path: Path,
) -> None:
    """A multi-brancher overriding hierarchy (base + inverse-branching subclass +
    `super()`-forwarding subclass) shares one Held/Absent family with distinct
    methods per brancher and leaves `super()` passthrough calls unwrapped."""

    _write(
        tmp_path,
        {
            "mb/__init__.py": "",
            "mb/rules.py": (
                "from __future__ import annotations\n\n\n"
                "class StatusRule:\n"
                "    label: str = 'status'\n\n"
                "    @classmethod\n"
                "    def check_payload(cls, payload: str | None) -> str:\n"
                "        if payload is not None:\n"
                "            raise ValueError(f'{cls.label} forbids payload')\n"
                "        return f'{cls.label}:empty'\n\n\n"
                "class HitRule(StatusRule):\n"
                "    label = 'hit'\n\n"
                "    @classmethod\n"
                "    def check_payload(cls, payload: str | None) -> str:\n"
                "        if payload is None:\n"
                "            raise ValueError('hit requires payload')\n"
                "        return f'hit:{payload}'\n\n\n"
                "class LoggedHitRule(HitRule):\n"
                "    events: list[str] = []\n\n"
                "    @classmethod\n"
                "    def check_payload(cls, payload: str | None) -> str:\n"
                "        cls.events.append('checked')\n"
                "        return super().check_payload(payload)\n\n\n"
                "def run_rules() -> tuple[str, ...]:\n"
                "    LoggedHitRule.events.clear()\n"
                "    out = [\n"
                "        StatusRule.check_payload(None),\n"
                "        HitRule.check_payload('alpha'),\n"
                "        LoggedHitRule.check_payload('beta'),\n"
                "    ]\n"
                "    for cls, arg in ((StatusRule, 'bad'), (HitRule, None), (LoggedHitRule, None)):\n"
                "        try:\n"
                "            cls.check_payload(arg)\n"
                "        except ValueError as err:\n"
                "            out.append(f'err:{err}')\n"
                "    out.append(f'events:{len(LoggedHitRule.events)}')\n"
                "    return tuple(out)\n"
            ),
        },
    )

    _, snap, findings = _scan(tmp_path)
    by_sym = {f.evidence[0].symbol: f for f in findings}
    assert "StatusRule.check_payload" in by_sym
    assert "HitRule.check_payload" in by_sym

    target_finding = by_sym["StatusRule.check_payload"]
    picks = OwnerPicks(
        "picks.json",
        "",
        (
            OwnerPick(
                finding=target_finding.stable_id,
                owner="StatusRule.check_payload",
                because="payload presence belongs on a shared nominal family",
                name="PayloadPresence",
                judgement="Present or absent cache payload.",
            ),
        ),
    )
    picked, report = picks.applied((target_finding,))
    assert not report.unmatched
    plan = codemod_plan_from_findings(picked, selector_context=snap)
    assert plan.report.candidate_count == 1, plan.report
    sim = plan.document.simulate(snap)
    assert sim.is_clean, sim.preflight_report
    sim.apply()

    after_rules = (tmp_path / "mb/rules.py").read_text()
    assert "class PayloadPresence(ABC):" in after_rules
    assert "def check_payload(" in after_rules
    assert "def check_payload_for_hit_rule(" in after_rules
    assert after_rules.count("payload: PayloadPresence") == 3
    assert "super().check_payload(payload)" in after_rules
    assert "from_optional(payload)" not in after_rules

    import importlib
    import sys as _sys

    for key in [k for k in _sys.modules if k == "mb" or k.startswith("mb.")]:
        del _sys.modules[key]
    _sys.path.insert(0, str(tmp_path))
    try:
        mod = importlib.import_module("mb.rules")
        assert mod.run_rules() == (
            "status:empty",
            "hit:alpha",
            "hit:beta",
            "err:status forbids payload",
            "err:hit requires payload",
            "err:hit requires payload",
            "events:2",
        )
    finally:
        if _sys.path and _sys.path[0] == str(tmp_path):
            _sys.path.pop(0)
        for key in [k for k in _sys.modules if k == "mb" or k.startswith("mb.")]:
            del _sys.modules[key]

    _, _, after_findings = _scan(tmp_path)
    assert after_findings == []


def test_threaded_absence_multi_probe_same_function(tmp_path: Path) -> None:
    """Multiple disjoint absence branches on the same `param: T | None` inside one
    function (void guard + ternary + returning branch) push onto one Held/Absent family."""

    _write(
        tmp_path,
        {
            "mp/__init__.py": "",
            "mp/scorer.py": (
                "from __future__ import annotations\n\n\n"
                "def score_item(name: str, bonus: str | None, *, strict: bool) -> tuple[str, int, str]:\n"
                "    notes: list[str] = []\n"
                "    if bonus is None:\n"
                "        notes.append('no-bonus')\n"
                "    weight = 0 if bonus is None else len(bonus)\n"
                "    if strict:\n"
                "        if bonus is None:\n"
                "            return (name, weight, 'strict-absent')\n"
                "        return (name, weight + 10, f'strict:{bonus}')\n"
                "    tag = ','.join(notes) or 'ok'\n"
                "    return (name, weight, tag)\n\n\n"
                "def run_scores() -> tuple[tuple[str, int, str], ...]:\n"
                "    return (\n"
                "        score_item('a', None, strict=False),\n"
                "        score_item('b', 'hi', strict=False),\n"
                "        score_item('c', None, strict=True),\n"
                "        score_item('d', 'hey', strict=True),\n"
                "    )\n"
            ),
        },
    )

    _, snap, findings = _scan(tmp_path)
    assert len(findings) == 1
    assert findings[0].evidence[0].symbol == "score_item"

    picks = OwnerPicks(
        "picks.json",
        "",
        (
            OwnerPick(
                finding=findings[0].stable_id,
                owner="score_item",
                because="bonus presence drives all three branches in score_item",
                name="BonusChoice",
                judgement="Present or absent bonus tag for scoring.",
                hoisted_name="apply_bonus",
            ),
        ),
    )
    picked, report = picks.applied(findings)
    assert not report.unmatched
    plan = codemod_plan_from_findings(picked, selector_context=snap)
    assert plan.report.candidate_count == 1, plan.report
    sim = plan.document.simulate(snap)
    assert sim.is_clean, sim.preflight_report
    sim.apply()

    after_scorer = (tmp_path / "mp/scorer.py").read_text()
    assert "class BonusChoice(ABC):" in after_scorer
    assert "def apply_bonus(" in after_scorer
    assert "def apply_bonus_2(" in after_scorer
    assert "def apply_bonus_3(" in after_scorer
    assert after_scorer.count("bonus: BonusChoice") == 1
    assert "AbsentBonusChoice()" in after_scorer
    assert "HeldBonusChoice('hi')" in after_scorer

    import importlib
    import sys as _sys

    for key in [k for k in _sys.modules if k == "mp" or k.startswith("mp.")]:
        del _sys.modules[key]
    _sys.path.insert(0, str(tmp_path))
    try:
        mod = importlib.import_module("mp.scorer")
        assert mod.run_scores() == (
            ("a", 0, "no-bonus"),
            ("b", 2, "ok"),
            ("c", 0, "strict-absent"),
            ("d", 13, "strict:hey"),
        )
    finally:
        if _sys.path and _sys.path[0] == str(tmp_path):
            _sys.path.pop(0)
        for key in [k for k in _sys.modules if k == "mp" or k.startswith("mp.")]:
            del _sys.modules[key]

    _, _, after_findings = _scan(tmp_path)
    assert after_findings == []


def test_threaded_absence_prefix_guarded_returning_void_ifexp_and_bool_probe(
    tmp_path: Path,
) -> None:
    """Prefix-guarded returning `and` with trivial tail, void-terminating `or`,
    prefix-guarded `IfExp` (`and`/`or`), and standalone presence boolean probe
    all push cleanly onto Held/Absent families with exact short-circuit semantics."""

    _write(
        tmp_path,
        {
            "pg/__init__.py": "",
            "pg/shapes.py": (
                "from __future__ import annotations\n\n\n"
                "def prefixed_and_ret(flag: bool, name: str | None) -> str | None:\n"
                "    if flag and name is not None:\n"
                "        return f'ok:{name}'\n"
                "    return None\n\n\n"
                "def prefixed_or_void(out: list[str], stop: bool, tag: str | None) -> None:\n"
                "    if stop or tag is None:\n"
                "        return\n"
                "    out.append(tag.upper())\n\n\n"
                "def prefixed_ifexp(enabled: bool, label: str | None) -> str:\n"
                "    return label.upper() if enabled and label is not None else 'none'\n\n\n"
                "def bool_probe_cmp(expected: bool, token: str | None) -> bool:\n"
                "    return (token is not None) == expected\n\n\n"
                "def run_shapes() -> tuple[object, ...]:\n"
                "    seen: list[str] = []\n"
                "    prefixed_or_void(seen, True, 'skip')\n"
                "    prefixed_or_void(seen, False, None)\n"
                "    prefixed_or_void(seen, False, 'go')\n"
                "    return (\n"
                "        prefixed_and_ret(False, 'a'),\n"
                "        prefixed_and_ret(True, None),\n"
                "        prefixed_and_ret(True, 'a'),\n"
                "        tuple(seen),\n"
                "        prefixed_ifexp(False, 'hi'),\n"
                "        prefixed_ifexp(True, None),\n"
                "        prefixed_ifexp(True, 'hi'),\n"
                "        bool_probe_cmp(False, None),\n"
                "        bool_probe_cmp(True, 'tok'),\n"
                "        bool_probe_cmp(True, None),\n"
                "    )\n"
            ),
        },
    )

    _, snap, findings = _scan(tmp_path)
    by_sym = {f.evidence[0].symbol: f for f in findings}
    assert set(by_sym) == {
        "prefixed_and_ret",
        "prefixed_or_void",
        "prefixed_ifexp",
        "bool_probe_cmp",
    }

    picks = OwnerPicks(
        "picks.json",
        "",
        (
            OwnerPick(
                finding=by_sym["prefixed_and_ret"].stable_id,
                owner="prefixed_and_ret",
                because="name presence belongs on a nominal family",
                name="NameChoice",
                judgement="Present or absent name.",
                hoisted_name="format_name",
            ),
            OwnerPick(
                finding=by_sym["prefixed_or_void"].stable_id,
                owner="prefixed_or_void",
                because="tag presence belongs on a nominal family",
                name="TagChoice",
                judgement="Present or absent tag.",
                hoisted_name="record_tag",
            ),
            OwnerPick(
                finding=by_sym["prefixed_ifexp"].stable_id,
                owner="prefixed_ifexp",
                because="label presence belongs on a nominal family",
                name="LabelChoice",
                judgement="Present or absent label.",
                hoisted_name="render_label",
            ),
            OwnerPick(
                finding=by_sym["bool_probe_cmp"].stable_id,
                owner="bool_probe_cmp",
                because="token presence belongs on a nominal family",
                name="TokenChoice",
                judgement="Present or absent token.",
                hoisted_name="is_present",
            ),
        ),
    )
    picked, report = picks.applied(findings)
    assert not report.unmatched
    plan = codemod_plan_from_findings(picked, selector_context=snap)
    assert plan.report.candidate_count == 4, plan.report
    sim = plan.document.simulate(snap)
    assert sim.is_clean, sim.preflight_report
    sim.apply()

    after_src = (tmp_path / "pg/shapes.py").read_text()
    for fam in ("NameChoice", "TagChoice", "LabelChoice", "TokenChoice"):
        assert f"class {fam}(ABC):" in after_src

    import importlib
    import sys as _sys

    for key in [k for k in _sys.modules if k == "pg" or k.startswith("pg.")]:
        del _sys.modules[key]
    _sys.path.insert(0, str(tmp_path))
    try:
        mod = importlib.import_module("pg.shapes")
        assert mod.run_shapes() == (
            None,
            None,
            "ok:a",
            ("GO",),
            "none",
            "none",
            "HI",
            True,
            True,
            False,
        )
    finally:
        if _sys.path and _sys.path[0] == str(tmp_path):
            _sys.path.pop(0)
        for key in [k for k in _sys.modules if k == "pg" or k.startswith("pg.")]:
            del _sys.modules[key]

    _, _, after_findings = _scan(tmp_path)
    assert after_findings == []


def test_threaded_absence_declared_receiver_proof_clears_installed_non_protocol_and_blocks_protocol(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When mypy degrades an unfollowed installed import to `Any`, `MethodOwnerReceiverProof`
    proves non-reaching nominal installed classes (including `__init__`-annotated fields)
    while refusing to dismiss an installed `Protocol` or scanned `Protocol`."""

    ext_root = tmp_path / "ext_site"
    ext_pkg = ext_root / "nra_ext_tok_mod"
    ext_pkg.mkdir(parents=True)
    (ext_pkg / "__init__.py").write_text("")
    (ext_pkg / "tokens.py").write_text(
        "from __future__ import annotations\n"
        "from typing import Protocol\n\n"
        "class ForeignToken:\n"
        "    def accepts(self, value: str) -> bool:\n"
        "        return bool(value)\n\n"
        "class ForeignProto(Protocol):\n"
        "    def accepts(self, value: str) -> bool: ...\n"
    )
    monkeypatch.syspath_prepend(str(ext_root))

    scan_ok = tmp_path / "scan_ok"
    _write(
        scan_ok,
        {
            "app_ok/__init__.py": "",
            "app_ok/gate.py": (
                "from __future__ import annotations\n"
                "from nra_ext_tok_mod.tokens import ForeignToken\n\n"
                "class LocalGate:\n"
                "    def accepts(self, tag: str | None) -> bool:\n"
                "        if tag is None:\n"
                "            return False\n"
                "        return tag == 'ok'\n\n"
                "class Attachment:\n"
                "    def __init__(self, tok: ForeignToken) -> None:\n"
                "        self._tok: ForeignToken = tok\n\n"
                "    def check(self, text: str) -> bool:\n"
                "        return self._tok.accepts(text)\n\n"
                "def call_local(gate: LocalGate, value: str | None) -> bool:\n"
                "    return gate.accepts(value)\n"
            ),
        },
    )
    _, snap_ok, findings_ok = _scan(scan_ok)
    assert len(findings_ok) == 1
    eval_ok = ThreadedAbsenceDetector().evaluate_recipe_for_finding(
        findings_ok[0], snap_ok
    )
    assert eval_ok.needs == (NeededInput.OWNER_PICK,), eval_ok.reason

    # A foreign Protocol must stay blocked on PROOF (a nominal class can satisfy it structurally).
    scan_proto = tmp_path / "scan_proto"
    _write(
        scan_proto,
        {
            "app_proto/__init__.py": "",
            "app_proto/gate.py": (
                "from __future__ import annotations\n"
                "from nra_ext_tok_mod.tokens import ForeignProto\n\n"
                "class LocalGate:\n"
                "    def accepts(self, tag: str | None) -> bool:\n"
                "        if tag is None:\n"
                "            return False\n"
                "        return tag == 'ok'\n\n"
                "def check_proto(proto: ForeignProto, text: str) -> bool:\n"
                "    return proto.accepts(text)\n\n"
                "def call_local(gate: LocalGate, value: str | None) -> bool:\n"
                "    return gate.accepts(value)\n"
            ),
        },
    )
    _, snap_proto, findings_proto = _scan(scan_proto)
    assert len(findings_proto) == 1
    eval_proto = ThreadedAbsenceDetector().evaluate_recipe_for_finding(
        findings_proto[0], snap_proto
    )
    assert NeededInput.PROOF in eval_proto.needs, eval_proto.reason


def test_threaded_absence_closes_functools_partial_and_sync_callbacks(
    tmp_path: Path,
) -> None:
    """`functools.partial(self._fn, arg)` rewrites the bound argument directly,
    sync single-param callbacks (like `push_screen(..., self.picked_bus)` or
    `AnimationClock(self._schedule_animation)`) adapt at the boundary via
    `from_optional`, while `.disconnect(...)` and `async def` callbacks stay refused."""

    source = (
        "from __future__ import annotations\n"
        "from functools import partial\n\n\n"
        "def register(cb) -> None:\n"
        "    cb(None)\n"
        "    cb(0.016)\n\n\n"
        "def run_later(cb) -> None:\n"
        "    cb()\n\n\n"
        "class Window:\n"
        "    def __init__(self) -> None:\n"
        "        self.events: list[str] = []\n"
        "        register(self._schedule_animation)\n"
        "        run_later(partial(self._schedule_animation, None))\n"
        "        run_later(partial(self._schedule_animation, 0.032))\n\n"
        "    def _schedule_animation(self, interval: float | None) -> None:\n"
        "        if interval is None:\n"
        "            self.events.append('stop')\n"
        "        else:\n"
        "            self.events.append(f'start:{interval}')\n"
    )
    _write(tmp_path, {"pkg/__init__.py": "", "pkg/window.py": source})
    _modules, snap, findings = _scan(tmp_path)
    assert len(findings) == 1
    picks = OwnerPicks(
        "picks.json",
        "",
        (
            OwnerPick(
                finding=findings[0].stable_id,
                owner="Window._schedule_animation",
                because="animation schedule absence belongs on a nominal family",
                name="AnimationSchedule",
                judgement="Nominal animation schedule deciding start vs stop.",
                hoisted_name="apply_schedule",
                hoisted_judgement="Apply this schedule to the window timer.",
            ),
        ),
    )
    picked, report = picks.applied(findings)
    assert not report.unmatched
    plan = codemod_plan_from_findings(picked, selector_context=snap)
    assert plan.report.candidate_count == 1
    sim = plan.document.simulate(snap)
    assert sim.is_clean, sim.preflight_report
    rewritten = sim.simulation.rewritten_sources[str(tmp_path / "pkg/window.py")]
    assert "register(lambda interval: self._schedule_animation(AnimationSchedule.from_optional(interval)))" in rewritten
    assert "partial(self._schedule_animation, AbsentAnimationSchedule())" in rewritten
    assert "partial(self._schedule_animation, HeldAnimationSchedule(0.032))" in rewritten

    ns: dict[str, object] = {}
    exec(compile(rewritten, "window.py", "exec"), ns)
    window_cls = ns["Window"]
    win = window_cls()  # type: ignore[operator]
    assert win.events == ["stop", "start:0.016", "stop", "start:0.032"]

    # An `async def` callback cannot be wrapped in a sync lambda (breaks iscoroutinefunction).
    async_root = tmp_path / "async_cb"
    _write(
        async_root,
        {
            "pkg/__init__.py": "",
            "pkg/menu.py": (
                "from __future__ import annotations\n\n"
                "def show_menu(callback) -> None:\n"
                "    del callback\n\n"
                "class Button:\n"
                "    def open(self) -> None:\n"
                "        show_menu(callback=self.chosen)\n\n"
                "    async def chosen(self, action: str | None) -> None:\n"
                "        if action is not None:\n"
                "            print(action)\n"
            ),
        },
    )
    _, async_snap, async_findings = _scan(async_root)
    assert len(async_findings) == 1
    async_eval = ThreadedAbsenceDetector().evaluate_recipe_for_finding(
        async_findings[0], async_snap
    )
    assert NeededInput.PROOF in async_eval.needs
    assert "as a value; callers are not closed" in async_eval.reason

