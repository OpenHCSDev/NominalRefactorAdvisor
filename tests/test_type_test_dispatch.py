"""Pushing OWN_TYPE_TEST dispatches onto polymorphic methods of the tested family."""

from __future__ import annotations

import sys
import types
from pathlib import Path

from nominal_refactor_advisor.ast_tools import (
    PythonSourcePathPolicy,
    parse_python_modules,
)
from nominal_refactor_advisor.codemod import (
    CodemodPlanSequence,
    CodemodSourceSnapshot,
    codemod_plan_from_findings,
)
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.detectors._base import DetectorConfig
from nominal_refactor_advisor.detectors._restated_facts import OwnTypeTestDetector
from nominal_refactor_advisor.needed_input import NeededInput
from nominal_refactor_advisor.owner_picks import OwnerPick, OwnerPicks
from nominal_refactor_advisor.refactors.type_test_dispatch import (
    PushTypeTestDispatchOperation,
)
from nominal_refactor_advisor.scan_cache import ScanCache


def _write(root: Path, files: dict[str, str]) -> None:
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text, encoding="utf-8")


def _findings(root: Path):
    with ScanCache.scope():
        return OwnTypeTestDetector().detect(
            parse_python_modules(
                root,
                use_parse_cache=False,
                source_policy=PythonSourcePathPolicy(include_tests=False),
            ),
            DetectorConfig(),
        )


def _snapshot(root: Path) -> CodemodSourceSnapshot:
    return CodemodSourceSnapshot.from_modules(
        parse_python_modules(
            root,
            use_parse_cache=False,
            source_policy=PythonSourcePathPolicy(include_tests=False),
        )
    )


def _apply(root: Path, recipe) -> None:
    simulation = CodemodPlanSequence.from_operations(recipe.operations).simulate(
        _snapshot(root)
    )
    assert simulation.is_clean
    simulation.apply()


def test_pushes_whole_function_if_elif_else_dispatch_and_clears_finding(tmp_path: Path):
    _write(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/failures.py": (
                "class Failure:\n"
                "    pass\n\n\n"
                "class NotANumber(Failure):\n"
                "    pass\n\n\n"
                "class OutOfRange(Failure):\n"
                "    def __init__(self, limit: int) -> None:\n"
                "        self.limit = limit\n\n\n"
                "def describe_failure(failure: Failure, prefix: str) -> str:\n"
                "    if isinstance(failure, NotANumber):\n"
                "        return f'{prefix}: not a number'\n"
                "    elif isinstance(failure, OutOfRange):\n"
                "        return f'{prefix}: exceeds {failure.limit}'\n"
                "    else:\n"
                "        return f'{prefix}: invalid'\n"
            ),
        },
    )
    (finding,) = _findings(tmp_path)
    evaluation = OwnTypeTestDetector().evaluate_recipe_for_finding(
        finding, _snapshot(tmp_path)
    )
    recipe = evaluation.executable_recipe
    (operation,) = recipe.operations
    assert isinstance(operation, PushTypeTestDispatchOperation)
    assert operation.method_name == "describe_failure"
    _apply(tmp_path, recipe)

    after = (tmp_path / "pkg" / "failures.py").read_text()
    assert "isinstance" not in after
    assert "return failure.describe_failure(prefix)" in after
    ns: dict[str, object] = {}
    exec(after, ns)
    assert ns["describe_failure"](ns["Failure"](), "err") == "err: invalid"  # type: ignore[operator]
    assert ns["describe_failure"](ns["NotANumber"](), "err") == "err: not a number"  # type: ignore[operator]
    assert ns["describe_failure"](ns["OutOfRange"](5), "err") == "err: exceeds 5"  # type: ignore[operator]
    assert _findings(tmp_path) == []


def test_pushes_ternary_tuple_dispatch_and_migrates_cross_module_imports(tmp_path: Path):
    _write(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/helpers.py": "def format_symbol(name: str) -> str:\n    return f'<{name}>'\n",
            "pkg/bindings.py": (
                "class Binding:\n"
                "    pass\n\n\n"
                "class NamedBinding(Binding):\n"
                "    def __init__(self, symbol: str) -> None:\n"
                "        self.symbol = symbol\n\n\n"
                "class OtherBinding(Binding):\n"
                "    def __init__(self, symbol: str) -> None:\n"
                "        self.symbol = symbol\n"
            ),
            "pkg/use.py": (
                "from pkg.bindings import Binding, NamedBinding, OtherBinding\n"
                "from pkg.helpers import format_symbol\n\n\n"
                "def binding_label(binding: Binding) -> str | None:\n"
                "    return format_symbol(binding.symbol) if isinstance(binding, (NamedBinding, OtherBinding)) else None\n"
            ),
        },
    )
    (finding,) = _findings(tmp_path)
    evaluation = OwnTypeTestDetector().evaluate_recipe_for_finding(
        finding, _snapshot(tmp_path)
    )
    _apply(tmp_path, evaluation.executable_recipe)

    use_after = (tmp_path / "pkg" / "use.py").read_text()
    bindings_after = (tmp_path / "pkg" / "bindings.py").read_text()
    assert "return binding.binding_label()" in use_after
    assert "NamedBinding" not in use_after
    assert "OtherBinding" not in use_after
    assert "from pkg.helpers import format_symbol" in bindings_after
    assert "def binding_label(self) -> str | None:" in bindings_after
    assert _findings(tmp_path) == []


def test_pushes_class_identity_and_issubclass_as_classmethod_and_refuses_exact_with_descendant(
    tmp_path: Path,
):
    _write(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/bars.py": (
                "class Bar:\n"
                "    pass\n\n\n"
                "class SolidBar(Bar):\n"
                "    pass\n\n\n"
                "class NoBar(Bar):\n"
                "    pass\n\n\n"
                "def barred(bar: type[Bar], text: str) -> str:\n"
                "    if bar is NoBar:\n"
                "        return text\n"
                "    return f'|{text}'\n"
            ),
        },
    )
    (finding,) = _findings(tmp_path)
    evaluation = OwnTypeTestDetector().evaluate_recipe_for_finding(
        finding, _snapshot(tmp_path)
    )
    _apply(tmp_path, evaluation.executable_recipe)
    after = (tmp_path / "pkg" / "bars.py").read_text()
    assert "@classmethod" in after
    assert "return bar.barred(text)" in after
    ns: dict[str, object] = {}
    exec(after, ns)
    assert ns["barred"](ns["NoBar"], "hi") == "hi"  # type: ignore[operator]
    assert ns["barred"](ns["SolidBar"], "hi") == "|hi"  # type: ignore[operator]
    assert _findings(tmp_path) == []


def test_refuses_exact_identity_test_when_tested_class_has_scanned_descendant(
    tmp_path: Path,
):
    _write(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/bars.py": (
                "class Bar:\n"
                "    pass\n\n\n"
                "class NoBar(Bar):\n"
                "    pass\n\n\n"
                "class CustomNoBar(NoBar):\n"
                "    pass\n\n\n"
                "def barred(bar: type[Bar], text: str) -> str:\n"
                "    if bar is NoBar:\n"
                "        return text\n"
                "    return f'|{text}'\n"
            ),
        },
    )
    (finding,) = _findings(tmp_path)
    evaluation = OwnTypeTestDetector().evaluate_recipe_for_finding(
        finding, _snapshot(tmp_path)
    )
    assert evaluation.recipe is None
    assert "CustomNoBar" in evaluation.rejection_reason
    assert NeededInput.PROOF in evaluation.needs


def test_pushes_match_class_pattern_and_void_guard_with_owner_pick(tmp_path: Path):
    _write(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/layouts.py": (
                "class Layout:\n"
                "    def __init__(self) -> None:\n"
                "        self.height = 0\n\n\n"
                "class GridLayout(Layout):\n"
                "    pass\n\n\n"
                "def configure(layout: Layout, height: int) -> int:\n"
                "    applied = height + 1\n"
                "    if isinstance(layout, GridLayout):\n"
                "        layout.height = applied\n"
                "    return applied\n"
            ),
        },
    )
    (finding,) = _findings(tmp_path)
    # Embedded inside a larger function: asks for OWNER_PICK first.
    first_eval = OwnTypeTestDetector().evaluate_recipe_for_finding(
        finding, _snapshot(tmp_path)
    )
    assert first_eval.recipe is None
    assert NeededInput.OWNER_PICK in first_eval.needs

    picks = OwnerPicks(
        "picks.json",
        "",
        (
            OwnerPick(
                finding=finding.stable_id,
                owner="configure",
                because="grid layouts apply stretch height",
                name="apply_height",
                judgement="Apply configured height to layouts that support it.",
            ),
        ),
    )
    picked, report = picks.applied((finding,))
    assert [outcome.outcome for outcome in report.outcomes] == ["picked"]
    evaluation = OwnTypeTestDetector().evaluate_recipe_for_finding(
        picked[0], _snapshot(tmp_path)
    )
    _apply(tmp_path, evaluation.executable_recipe)
    after = (tmp_path / "pkg" / "layouts.py").read_text()
    assert "layout.apply_height(applied)" in after
    ns: dict[str, object] = {}
    exec(after, ns)
    grid = ns["GridLayout"]()  # type: ignore[operator]
    plain = ns["Layout"]()  # type: ignore[operator]
    assert ns["configure"](grid, 9) == 10  # type: ignore[operator]
    assert grid.height == 10
    assert ns["configure"](plain, 9) == 10  # type: ignore[operator]
    assert plain.height == 0
    assert _findings(tmp_path) == []


def test_pushes_match_class_patterns_with_alias(tmp_path: Path):
    _write(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/items.py": (
                "class Item:\n"
                "    pass\n\n\n"
                "class NumberItem(Item):\n"
                "    def __init__(self, value: int) -> None:\n"
                "        self.value = value\n\n\n"
                "def score(item: Item) -> int:\n"
                "    match item:\n"
                "        case NumberItem() as num:\n"
                "            return num.value * 2\n"
                "        case _:\n"
                "            return 0\n"
            ),
        },
    )
    (finding,) = _findings(tmp_path)
    evaluation = OwnTypeTestDetector().evaluate_recipe_for_finding(
        finding, _snapshot(tmp_path)
    )
    _apply(tmp_path, evaluation.executable_recipe)
    after = (tmp_path / "pkg" / "items.py").read_text()
    assert "return item.score()" in after
    assert "match " not in after
    ns: dict[str, object] = {}
    exec(after, ns)
    assert ns["score"](ns["NumberItem"](7)) == 14  # type: ignore[operator]
    assert ns["score"](ns["Item"]()) == 0  # type: ignore[operator]
    assert _findings(tmp_path) == []


def test_pushes_negated_raise_guard_and_boolean_return_predicate(tmp_path: Path):
    _write(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/events.py": (
                "class Event:\n"
                "    pass\n\n\n"
                "class Resize(Event):\n"
                "    pass\n\n\n"
                "def is_resize(event: Event) -> bool:\n"
                "    return isinstance(event, Resize)\n\n\n"
                "def require_resize(event: Event) -> None:\n"
                "    if not isinstance(event, Resize):\n"
                "        raise RuntimeError('need resize')\n"
            ),
        },
    )
    (finding,) = _findings(tmp_path)
    evaluation = OwnTypeTestDetector().evaluate_recipe_for_finding(
        finding, _snapshot(tmp_path)
    )
    _apply(tmp_path, evaluation.executable_recipe)

    events_file = tmp_path / "pkg" / "events.py"
    events_path = str(events_file.resolve())
    guard_line = next(
        idx
        for idx, line in enumerate(events_file.read_text().splitlines(), start=1)
        if "if not isinstance(event, Resize):" in line
    )
    guard_op = PushTypeTestDispatchOperation(
        target=SourceRewriteTarget(file_path=events_path, qualname="require_resize"),
        test_line=guard_line,
        base=SourceRewriteTarget(file_path=events_path, qualname="Event"),
        method_name="require_resize",
    )
    simulation = CodemodPlanSequence.from_operations((guard_op,)).simulate(
        _snapshot(tmp_path)
    )
    assert simulation.is_clean
    simulation.apply()

    after = (tmp_path / "pkg" / "events.py").read_text()
    assert "isinstance" not in after
    ns: dict[str, object] = {}
    exec(after, ns)
    assert ns["is_resize"](ns["Resize"]()) is True  # type: ignore[operator]
    assert ns["is_resize"](ns["Event"]()) is False  # type: ignore[operator]
    ns["require_resize"](ns["Resize"]())  # type: ignore[operator]
    try:
        ns["require_resize"](ns["Event"]())  # type: ignore[operator]
    except RuntimeError:
        pass
    else:
        raise AssertionError("expected RuntimeError for non-Resize Event")
    assert _findings(tmp_path) == []


def test_pushes_compound_and_return_with_outer_self_rename(tmp_path: Path):
    _write(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/messages.py": (
                "class Message:\n"
                "    pass\n\n\n"
                "class CoreEventMessage(Message):\n"
                "    def __init__(self, topic: str, seq: int) -> None:\n"
                "        self.topic = topic\n"
                "        self.seq = seq\n\n\n"
                "class CarrierMatcher:\n"
                "    def __init__(self, topic: str, seq: int) -> None:\n"
                "        self.topic = topic\n"
                "        self.seq = seq\n\n"
                "    def matches_carrier(self, message: Message) -> bool:\n"
                "        return (\n"
                "            isinstance(message, CoreEventMessage)\n"
                "            and self.topic == message.topic\n"
                "            and self.seq <= message.seq\n"
                "        )\n"
            ),
        },
    )
    (finding,) = _findings(tmp_path)
    evaluation = OwnTypeTestDetector().evaluate_recipe_for_finding(
        finding, _snapshot(tmp_path)
    )
    recipe = evaluation.executable_recipe
    _apply(tmp_path, recipe)

    after = (tmp_path / "pkg" / "messages.py").read_text()
    assert "isinstance" not in after
    assert "message.matches_carrier(self)" in after
    assert "def matches_carrier(self, owner) -> bool:" in after
    ns: dict[str, object] = {}
    exec(after, ns)
    matcher = ns["CarrierMatcher"]("bus", 1)  # type: ignore[operator]
    b = ns["CoreEventMessage"]("bus", 2)  # type: ignore[operator]
    earlier = ns["CoreEventMessage"]("bus", 0)  # type: ignore[operator]
    c = ns["CoreEventMessage"]("other", 2)  # type: ignore[operator]
    plain = ns["Message"]()  # type: ignore[operator]
    assert matcher.matches_carrier(b) is True
    assert matcher.matches_carrier(earlier) is False
    assert matcher.matches_carrier(c) is False
    assert matcher.matches_carrier(plain) is False
    assert _findings(tmp_path) == []


def test_pushes_prefix_guarded_void_if_and_match_keyword_bindings(tmp_path: Path):
    _write(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/offers.py": (
                "class Offer:\n"
                "    pass\n\n\n"
                "class TailnetOffer(Offer):\n"
                "    def __init__(self, endpoint: str) -> None:\n"
                "        self.endpoint = endpoint\n"
                "        self.settled: list[str] = []\n\n\n"
                "def resolve_endpoint(offer: Offer) -> str:\n"
                "    match offer:\n"
                "        case TailnetOffer(endpoint=served):\n"
                "            return f'https://{served}'\n"
                "    return 'none'\n\n\n"
                "def publish(offer: Offer, answers: tuple[str, ...]) -> None:\n"
                "    if answers and isinstance(offer, TailnetOffer):\n"
                "        offer.settled.extend(answers)\n"
            ),
        },
    )
    findings = _findings(tmp_path)
    assert len(findings) == 2
    by_fn = {f.evidence[0].symbol: f for f in findings}

    match_eval = OwnTypeTestDetector().evaluate_recipe_for_finding(
        by_fn["resolve_endpoint"], _snapshot(tmp_path)
    )
    _apply(tmp_path, match_eval.executable_recipe)

    (publish_finding,) = _findings(tmp_path)
    unpicked = OwnTypeTestDetector().evaluate_recipe_for_finding(
        publish_finding, _snapshot(tmp_path)
    )
    assert unpicked.recipe is None
    assert NeededInput.OWNER_PICK in unpicked.needs

    picks = OwnerPicks(
        "picks.json",
        "",
        (
            OwnerPick(
                finding=publish_finding.stable_id,
                owner="publish",
                because="tailnet offers settle answered deliveries",
                name="settle_answers",
                judgement="Record settled answer IDs when applicable.",
            ),
        ),
    )
    picked, _ = picks.applied((publish_finding,))
    publish_eval = OwnTypeTestDetector().evaluate_recipe_for_finding(
        picked[0], _snapshot(tmp_path)
    )
    _apply(tmp_path, publish_eval.executable_recipe)

    after = (tmp_path / "pkg" / "offers.py").read_text()
    assert "isinstance" not in after
    assert "match " not in after
    assert "if answers:\n        offer.settle_answers(answers)" in after
    ns: dict[str, object] = {}
    exec(after, ns)
    tailnet = ns["TailnetOffer"]("bus.ts.net")  # type: ignore[operator]
    plain = ns["Offer"]()  # type: ignore[operator]
    assert ns["resolve_endpoint"](tailnet) == "https://bus.ts.net"  # type: ignore[operator]
    assert ns["resolve_endpoint"](plain) == "none"  # type: ignore[operator]
    ns["publish"](tailnet, ())  # type: ignore[operator]
    assert tailnet.settled == []
    ns["publish"](tailnet, ("a1", "a2"))  # type: ignore[operator]
    assert tailnet.settled == ["a1", "a2"]
    ns["publish"](plain, ("a1",))  # type: ignore[operator]
    assert _findings(tmp_path) == []


def test_pushes_compound_or_return_and_embedded_issubclass_conjunction(tmp_path: Path):
    _write(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/settings.py": (
                "class Declaration:\n"
                "    pass\n\n\n"
                "class SettingsDeclaration(Declaration):\n"
                "    @classmethod\n"
                "    def admits_field(cls, field_name: str) -> bool:\n"
                "        return field_name.startswith('ok_')\n\n\n"
                "def allows_missing_or_ready(decl: Declaration) -> bool:\n"
                "    return not isinstance(decl, SettingsDeclaration) or decl.admits_field('ok_x')\n\n\n"
                "def admits(owner: type[Declaration], field_name: str) -> bool:\n"
                "    key = field_name.strip()\n"
                "    return (\n"
                "        issubclass(owner, SettingsDeclaration)\n"
                "        and owner.admits_field(key)\n"
                "    )\n"
            ),
        },
    )
    findings = _findings(tmp_path)
    assert len(findings) == 2
    by_fn = {f.evidence[0].symbol: f for f in findings}

    # Whole-function `not isinstance(...) or REST` synthesizes automatically.
    or_eval = OwnTypeTestDetector().evaluate_recipe_for_finding(
        by_fn["allows_missing_or_ready"], _snapshot(tmp_path)
    )
    _apply(tmp_path, or_eval.executable_recipe)

    # Embedded `issubclass(...) and REST` asks for OWNER_PICK, then executes cleanly.
    re_findings = _findings(tmp_path)
    assert len(re_findings) == 1
    admits_finding = re_findings[0]
    unpicked = OwnTypeTestDetector().evaluate_recipe_for_finding(
        admits_finding, _snapshot(tmp_path)
    )
    assert unpicked.recipe is None
    assert NeededInput.OWNER_PICK in unpicked.needs
    assert "supply `owner` `admits`" in unpicked.rejection_reason

    wrong_picks = OwnerPicks(
        "picks.json",
        "",
        (
            OwnerPick(
                finding=admits_finding.stable_id,
                owner="Declaration",
                because="wrong owner",
                name="admits_setting_field",
                judgement="Whether this declaration admits the named field.",
            ),
        ),
    )
    _, wrong_report = wrong_picks.applied((admits_finding,))
    assert wrong_report.outcomes[0].outcome == "rejected"
    assert "is not the consumer `admits`" in wrong_report.outcomes[0].detail

    picks = OwnerPicks(
        "picks.json",
        "",
        (
            OwnerPick(
                finding=admits_finding.stable_id,
                owner="admits",
                because="settings declarations own field admission",
                name="admits_setting_field",
                judgement="Whether this declaration admits the named field.",
            ),
        ),
    )
    picked, _ = picks.applied((admits_finding,))
    admits_eval = OwnTypeTestDetector().evaluate_recipe_for_finding(
        picked[0], _snapshot(tmp_path)
    )
    _apply(tmp_path, admits_eval.executable_recipe)

    after = (tmp_path / "pkg" / "settings.py").read_text()
    assert "isinstance" not in after
    assert "issubclass" not in after
    assert "@classmethod" in after
    ns: dict[str, object] = {}
    exec(after, ns)
    assert ns["allows_missing_or_ready"](ns["Declaration"]()) is True  # type: ignore[operator]
    assert ns["allows_missing_or_ready"](ns["SettingsDeclaration"]()) is True  # type: ignore[operator]
    assert ns["admits"](ns["SettingsDeclaration"], " ok_a ") is True  # type: ignore[operator]
    assert ns["admits"](ns["SettingsDeclaration"], " bad ") is False  # type: ignore[operator]
    assert ns["admits"](ns["Declaration"], " ok_a ") is False  # type: ignore[operator]
    assert _findings(tmp_path) == []


def test_pushes_compound_if_and_guard_and_or_early_return(tmp_path: Path):
    _write(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/nodes.py": (
                "class Node:\n"
                "    pass\n\n\n"
                "class ActiveNode(Node):\n"
                "    def __init__(self, label: str, active: bool) -> None:\n"
                "        self.label = label\n"
                "        self.active = active\n\n\n"
                "def active_label(node: Node) -> str:\n"
                "    if isinstance(node, ActiveNode) and node.active:\n"
                "        return node.label\n"
                "    return 'idle'\n\n\n"
                "def required_label(node: Node) -> str:\n"
                "    if not isinstance(node, ActiveNode) or not node.active:\n"
                "        return 'none'\n"
                "    return node.label\n"
            ),
        },
    )
    for fn_name in ("active_label", "required_label"):
        findings = _findings(tmp_path)
        target_finding = next(f for f in findings if f.evidence[0].symbol == fn_name)
        evaluation = OwnTypeTestDetector().evaluate_recipe_for_finding(
            target_finding, _snapshot(tmp_path)
        )
        _apply(tmp_path, evaluation.executable_recipe)

    after = (tmp_path / "pkg" / "nodes.py").read_text()
    assert "isinstance" not in after
    ns: dict[str, object] = {}
    exec(after, ns)
    on = ns["ActiveNode"]("go", True)  # type: ignore[operator]
    off = ns["ActiveNode"]("go", False)  # type: ignore[operator]
    plain = ns["Node"]()  # type: ignore[operator]
    assert ns["active_label"](on) == "go"  # type: ignore[operator]
    assert ns["active_label"](off) == "idle"  # type: ignore[operator]
    assert ns["active_label"](plain) == "idle"  # type: ignore[operator]
    assert ns["required_label"](on) == "go"  # type: ignore[operator]
    assert ns["required_label"](off) == "none"  # type: ignore[operator]
    assert ns["required_label"](plain) == "none"  # type: ignore[operator]
    assert _findings(tmp_path) == []


def test_pushes_void_early_return_and_rejects_loop_early_return(tmp_path: Path):
    _write(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/handles.py": (
                "class Handle:\n"
                "    def __init__(self) -> None:\n"
                "        self.events: list[str] = []\n\n"
                "    def release(self, tag: str) -> None:\n"
                "        self.events.append(f'release:{tag}')\n\n\n"
                "class OpenHandle(Handle):\n"
                "    def close(self) -> None:\n"
                "        self.events.append('close')\n\n\n"
                "def settle_handle(handle: Handle, tag: str) -> None:\n"
                "    if isinstance(handle, OpenHandle):\n"
                "        handle.close()\n"
                "        return\n"
                "    handle.release(tag)\n\n\n"
                "def stop_on_open(handles: list[Handle], log: list[str]) -> None:\n"
                "    for handle in handles:\n"
                "        if isinstance(handle, OpenHandle):\n"
                "            handle.close()\n"
                "            return\n"
                "        log.append('kept')\n"
            ),
        },
    )
    findings = _findings(tmp_path)
    by_fn = {f.evidence[0].symbol: f for f in findings}

    # Whole-function void early-return pushes automatically.
    settle_eval = OwnTypeTestDetector().evaluate_recipe_for_finding(
        by_fn["settle_handle"], _snapshot(tmp_path)
    )
    _apply(tmp_path, settle_eval.executable_recipe)

    # Loop-nested early return exits the whole function, not just the loop iteration, so must not push.
    loop_eval = OwnTypeTestDetector().evaluate_recipe_for_finding(
        by_fn["stop_on_open"], _snapshot(tmp_path)
    )
    assert loop_eval.recipe is None
    assert "not a pushable dispatch shape" in loop_eval.rejection_reason

    after = (tmp_path / "pkg" / "handles.py").read_text()
    assert "handle.settle_handle(tag)" in after
    ns: dict[str, object] = {}
    exec(after, ns)
    open_h = ns["OpenHandle"]()  # type: ignore[operator]
    plain_h = ns["Handle"]()  # type: ignore[operator]
    ns["settle_handle"](open_h, "x")  # type: ignore[operator]
    ns["settle_handle"](plain_h, "x")  # type: ignore[operator]
    assert open_h.events == ["close"]
    assert plain_h.events == ["release:x"]


def test_pushes_loop_continue_guard_and_non_first_boolop_operand(tmp_path: Path):
    _write(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/commands.py": (
                "class Command:\n"
                "    pass\n\n\n"
                "class SpecialCommand(Command):\n"
                "    def __init__(self, name: str, active: bool = True) -> None:\n"
                "        self.name = name\n"
                "        self.active = active\n\n\n"
                "def collect_special(commands: list[Command], out: list[str]) -> None:\n"
                "    for cmd in commands:\n"
                "        if not isinstance(cmd, SpecialCommand):\n"
                "            continue\n"
                "        out.append(cmd.name)\n\n\n"
                "def accepts(flag: bool, cmd_type: type[Command]) -> bool:\n"
                "    return flag or issubclass(\n"
                "        cmd_type,\n"
                "        SpecialCommand,\n"
                "    )\n\n\n"
                "def accepts_active(flag: bool, cmd: Command) -> bool:\n"
                "    return (\n"
                "        flag\n"
                "        and isinstance(cmd, SpecialCommand)\n"
                "        and cmd.active\n"
                "    )\n"
            ),
        },
    )
    for fn_name, method_name in (
        ("collect_special", "append_if_special"),
        ("accepts", "is_special_command"),
        ("accepts_active", "is_active_special"),
    ):
        findings = _findings(tmp_path)
        target_finding = next(f for f in findings if f.evidence[0].symbol == fn_name)
        unpicked = OwnTypeTestDetector().evaluate_recipe_for_finding(
            target_finding, _snapshot(tmp_path)
        )
        assert unpicked.recipe is None
        assert NeededInput.OWNER_PICK in unpicked.needs
        picks = OwnerPicks(
            "picks.json",
            "",
            (
                OwnerPick(
                    finding=target_finding.stable_id,
                    owner=fn_name,
                    because="command subclasses own their behavior",
                    name=method_name,
                    judgement="Command family dispatch method.",
                ),
            ),
        )
        picked, _ = picks.applied((target_finding,))
        evaluation = OwnTypeTestDetector().evaluate_recipe_for_finding(
            picked[0], _snapshot(tmp_path)
        )
        _apply(tmp_path, evaluation.executable_recipe)

    after = (tmp_path / "pkg" / "commands.py").read_text()
    assert "isinstance" not in after
    assert "issubclass" not in after
    ns: dict[str, object] = {}
    exec(after, ns)
    out: list[str] = []
    special_on = ns["SpecialCommand"]("go", True)  # type: ignore[operator]
    special_off = ns["SpecialCommand"]("no", False)  # type: ignore[operator]
    plain = ns["Command"]()  # type: ignore[operator]
    ns["collect_special"]([plain, special_on, plain], out)  # type: ignore[operator]
    assert out == ["go"]
    assert ns["accepts"](True, ns["Command"]) is True  # type: ignore[operator]
    assert ns["accepts"](False, ns["Command"]) is False  # type: ignore[operator]
    assert ns["accepts"](False, ns["SpecialCommand"]) is True  # type: ignore[operator]
    assert ns["accepts_active"](True, special_on) is True  # type: ignore[operator]
    assert ns["accepts_active"](True, special_off) is False  # type: ignore[operator]
    assert ns["accepts_active"](False, special_on) is False  # type: ignore[operator]
    assert ns["accepts_active"](True, plain) is False  # type: ignore[operator]
    assert _findings(tmp_path) == []


def test_decodes_mypy_intersection_type_for_pushed_dispatch(tmp_path: Path):
    _write(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/detectors.py": (
                "class Detector:\n"
                "    pass\n\n\n"
                "class CompactMixin:\n"
                "    pass\n\n\n"
                "class MultiCompactMixin(CompactMixin):\n"
                "    pass\n\n\n"
                "class SingleDetector(CompactMixin, Detector):\n"
                "    pass\n\n\n"
                "class MultiDetector(MultiCompactMixin, Detector):\n"
                "    pass\n\n\n"
                "def classify(detectors: list[type[Detector]]) -> list[str]:\n"
                "    compact = [d for d in detectors if issubclass(d, CompactMixin)]\n"
                "    out: list[str] = []\n"
                "    for det in compact:\n"
                "        if issubclass(det, MultiCompactMixin):\n"
                "            out.append('multi')\n"
                "        else:\n"
                "            out.append('single')\n"
                "    return out\n"
            ),
        },
    )
    findings = _findings(tmp_path)
    inner_finding = next(
        f for f in findings if "MultiCompactMixin" in f.summary or f.evidence[0].line > 23
    )
    unpicked = OwnTypeTestDetector().evaluate_recipe_for_finding(
        inner_finding, _snapshot(tmp_path)
    )
    assert unpicked.recipe is None
    assert NeededInput.OWNER_PICK in unpicked.needs
    assert "CompactMixin" in unpicked.rejection_reason

    picks = OwnerPicks(
        "picks.json",
        "",
        (
            OwnerPick(
                finding=inner_finding.stable_id,
                owner="classify",
                because="compact mixins own single vs multi classification",
                name="record_compact_kind",
                judgement="Append this compact mixin's kind label to out.",
            ),
        ),
    )
    picked, _ = picks.applied((inner_finding,))
    evaluation = OwnTypeTestDetector().evaluate_recipe_for_finding(
        picked[0], _snapshot(tmp_path)
    )
    _apply(tmp_path, evaluation.executable_recipe)

    after = (tmp_path / "pkg" / "detectors.py").read_text()
    assert "MultiCompactMixin" in after
    assert "det.record_compact_kind(out)" in after
    ns: dict[str, object] = {}
    exec(after, ns)
    assert ns["classify"]([ns["SingleDetector"], ns["MultiDetector"], ns["Detector"]]) == [  # type: ignore[operator]
        "single",
        "multi",
    ]


def test_pushes_multiple_inheritance_mixin_dispatch_and_rejects_bad_c3_or_collision(
    tmp_path: Path,
):
    """Pushes `isinstance`/`issubclass` against a composed mixin onto `(Base, Mixin)` when
    C3 MRO puts `Mixin` ahead of `Base`, and refuses reversed C3 order or mixin hierarchy collisions."""

    good = tmp_path / "good"
    _write(
        good,
        {
            "pkg/__init__.py": "",
            "pkg/cli.py": (
                "class Command:\n"
                "    pass\n\n\n"
                "class ApplyMixin:\n"
                "    pass\n\n\n"
                "class ApplyCommand(ApplyMixin, Command):\n"
                "    pass\n\n\n"
                "class Unrelated(ApplyMixin):\n"
                "    def colliding(self) -> bool:\n"
                "        return False\n\n\n"
                "def accepts(cmd_type: type[Command]) -> bool:\n"
                "    return issubclass(cmd_type, ApplyMixin)\n\n\n"
                "def colliding(cmd_type: type[Command]) -> bool:\n"
                "    return issubclass(cmd_type, ApplyMixin)\n"
            ),
        },
    )
    findings = _findings(good)
    by_sym = {f.evidence[0].symbol: f for f in findings}
    assert set(by_sym) == {"accepts", "colliding"}

    # Unrelated subclass of ApplyMixin already declares `colliding`: must be refused.
    colliding_eval = OwnTypeTestDetector().evaluate_recipe_for_finding(
        by_sym["colliding"], _snapshot(good)
    )
    assert colliding_eval.recipe is None
    assert "along mixin `ApplyMixin`'s hierarchy" in colliding_eval.rejection_reason

    # `accepts` pushes cleanly onto Command (default False) and ApplyMixin (override True).
    accepts_eval = OwnTypeTestDetector().evaluate_recipe_for_finding(
        by_sym["accepts"], _snapshot(good)
    )
    _apply(good, accepts_eval.executable_recipe)
    after = (good / "pkg" / "cli.py").read_text()
    assert "return cmd_type.accepts()" in after
    ns: dict[str, object] = {}
    exec(after, ns)
    assert ns["accepts"](ns["Command"]) is False  # type: ignore[operator]
    assert ns["accepts"](ns["ApplyCommand"]) is True  # type: ignore[operator]

    # Reversed C3 order `class BadOrder(Command, ApplyMixin):` with zero member overlap
    # reorders lookup-neutrally to `class BadOrder(ApplyMixin, Command):` and pushes cleanly.
    reordered = tmp_path / "reordered"
    _write(
        reordered,
        {
            "pkg/__init__.py": "",
            "pkg/cli.py": (
                "class Command:\n"
                "    pass\n\n\n"
                "class ApplyMixin:\n"
                "    pass\n\n\n"
                "class BadOrder(Command, ApplyMixin):\n"
                "    pass\n\n\n"
                "def accepts(cmd_type: type[Command]) -> bool:\n"
                "    return issubclass(cmd_type, ApplyMixin)\n"
            ),
        },
    )
    (reordered_finding,) = _findings(reordered)
    reordered_eval = OwnTypeTestDetector().evaluate_recipe_for_finding(
        reordered_finding, _snapshot(reordered)
    )
    assert reordered_eval.executable_recipe is not None, reordered_eval.rejection_reason
    _apply(reordered, reordered_eval.executable_recipe)
    reordered_after = (reordered / "pkg" / "cli.py").read_text()
    assert "class BadOrder(ApplyMixin, Command):" in reordered_after
    assert "return cmd_type.accepts()" in reordered_after
    ns_reordered: dict[str, object] = {}
    exec(reordered_after, ns_reordered)
    assert ns_reordered["accepts"](ns_reordered["Command"]) is False  # type: ignore[operator]
    assert ns_reordered["accepts"](ns_reordered["BadOrder"]) is True  # type: ignore[operator]
    assert _findings(reordered) == []

    # Unresolvable subclass-vs-superclass branch order (`if Parent ... elif Child`) is still refused.
    bad = tmp_path / "bad"
    _write(
        bad,
        {
            "pkg/__init__.py": "",
            "pkg/order.py": (
                "class Base:\n"
                "    pass\n\n\n"
                "class Parent(Base):\n"
                "    pass\n\n\n"
                "class Child(Parent):\n"
                "    pass\n\n\n"
                "def label(item: Base) -> str:\n"
                "    if isinstance(item, Parent):\n"
                "        return 'parent'\n"
                "    elif isinstance(item, Child):\n"
                "        return 'child'\n"
                "    return 'base'\n"
            ),
        },
    )
    (bad_finding,) = _findings(bad)
    bad_eval = OwnTypeTestDetector().evaluate_recipe_for_finding(
        bad_finding, _snapshot(bad)
    )
    assert bad_eval.recipe is None
    assert "disagrees with the original type-test branch order" in bad_eval.rejection_reason


def test_pushes_prefix_guarded_or_not_isinstance_preserving_short_circuit(tmp_path: Path):
    """`if PREFIX or not isinstance(x, Sub): return fallback; ...` preserves PREFIX
    short-circuiting and pushes the `isinstance` dispatch onto `(Base, Sub)`."""

    _write(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/metrics.py": (
                "class Base:\n"
                "    pass\n\n\n"
                "class Sub(Base):\n"
                "    def __init__(self, label: str) -> None:\n"
                "        self.label = label\n\n\n"
                "def evaluate(ctx: object | None, item: Base) -> str:\n"
                "    if ctx is None or not isinstance(item, Sub):\n"
                "        return 'skip'\n"
                "    return f'ok:{item.label}'\n"
            ),
        },
    )
    (finding,) = _findings(tmp_path)
    unpicked = OwnTypeTestDetector().evaluate_recipe_for_finding(
        finding, _snapshot(tmp_path)
    )
    assert unpicked.recipe is None
    assert NeededInput.OWNER_PICK in unpicked.needs

    picks = OwnerPicks(
        "picks.json",
        "",
        (
            OwnerPick(
                finding=finding.stable_id,
                owner="evaluate",
                because="Base family owns item evaluation",
                name="eval_item",
                judgement="Evaluate item when context is present.",
            ),
        ),
    )
    picked, _ = picks.applied((finding,))
    evaluation = OwnTypeTestDetector().evaluate_recipe_for_finding(
        picked[0], _snapshot(tmp_path)
    )
    _apply(tmp_path, evaluation.executable_recipe)

    after = (tmp_path / "pkg" / "metrics.py").read_text()
    assert "isinstance" not in after
    assert "if ctx is None:" in after
    assert "return item.eval_item()" in after
    ns: dict[str, object] = {}
    exec(after, ns)
    assert ns["evaluate"](None, None) == "skip"  # type: ignore[operator]
    assert ns["evaluate"](object(), ns["Base"]()) == "skip"  # type: ignore[operator]
    assert ns["evaluate"](object(), ns["Sub"]("win")) == "ok:win"  # type: ignore[operator]
    assert _findings(tmp_path) == []


def test_pushes_multi_continue_loop_and_refuses_escaping_loop_local(tmp_path: Path):
    """Loop-`continue` tails with further `continue` guards push cleanly by rewriting
    direct-loop `continue`s to `return`, while escaping outer-local stores are refused."""

    _write(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/items.py": (
                "class Item:\n"
                "    pass\n\n\n"
                "class Named(Item):\n"
                "    def __init__(self, name: str) -> None:\n"
                "        self.name = name\n\n\n"
                "def collect(items: list[Item]) -> list[str]:\n"
                "    out: list[str] = []\n"
                "    for item in items:\n"
                "        if not isinstance(item, Named):\n"
                "            continue\n"
                "        if not item.name:\n"
                "            continue\n"
                "        out.append(item.name)\n"
                "    return out\n\n\n"
                "def escaping_local(items: list[Item]) -> str | None:\n"
                "    last: str | None = None\n"
                "    for item in items:\n"
                "        if not isinstance(item, Named):\n"
                "            continue\n"
                "        last = item.name\n"
                "    return last\n"
            ),
        },
    )
    findings = _findings(tmp_path)
    by_sym = {f.primary_evidence.symbol: f for f in findings}
    assert set(by_sym) == {"collect", "escaping_local"}

    det = OwnTypeTestDetector()
    esc_ev = det.evaluate_recipe_for_finding(by_sym["escaping_local"], _snapshot(tmp_path))
    assert esc_ev.recipe is None
    assert esc_ev.needs == (NeededInput.OWNER_PICK,)

    picks = OwnerPicks(
        "picks.json",
        "",
        (
            OwnerPick(
                finding=by_sym["collect"].stable_id,
                owner="collect",
                because="Item owns appending its non-empty name",
                name="append_non_empty",
                judgement="Append name to out when named and non-empty.",
            ),
            OwnerPick(
                finding=by_sym["escaping_local"].stable_id,
                owner="escaping_local",
                because="Item owns updating the last seen name",
                name="resolve_last",
                judgement="Return item name when named, else keep last.",
            ),
        ),
    )
    picked, _ = picks.applied((by_sym["collect"], by_sym["escaping_local"]))
    plan = codemod_plan_from_findings(picked, selector_context=_snapshot(tmp_path))
    sim = plan.document.simulate(_snapshot(tmp_path))
    assert sim.is_clean
    sim.apply()

    after = (tmp_path / "pkg" / "items.py").read_text()
    ns: dict[str, object] = {}
    exec(after, ns)
    Item = ns["Item"]
    Named = ns["Named"]
    assert ns["collect"]([Item(), Named(""), Named("ok")]) == ["ok"]  # type: ignore[operator]
    assert ns["escaping_local"]([Item(), Named("a"), Item(), Named("b"), Item()]) == "b"  # type: ignore[operator]
    assert ns["escaping_local"]([Item()]) is None  # type: ignore[operator]
    assert _findings(tmp_path) == []


def test_except_handler_variable_is_not_captured_as_outer_param(tmp_path: Path):
    """An `except ValueError as error:` binding inside a pushed arm is bound locally
    in that arm and must never be captured as a parameter from the caller."""

    _write(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/plans.py": (
                "class Plan:\n"
                "    pass\n\n\n"
                "class CutPlan(Plan):\n"
                "    def __init__(self, fail: bool) -> None:\n"
                "        self.fail = fail\n\n"
                "    def run(self) -> str:\n"
                "        if self.fail:\n"
                "            raise ValueError('bad cut')\n"
                "        return 'cut'\n\n\n"
                "def execute(plan: Plan) -> str:\n"
                "    if isinstance(plan, CutPlan):\n"
                "        try:\n"
                "            return plan.run()\n"
                "        except ValueError as error:\n"
                "            return f'err:{error}'\n"
                "    return 'skip'\n\n\n"
                "def execute_trailing(plan: Plan) -> str:\n"
                "    if isinstance(plan, CutPlan):\n"
                "        try:\n"
                "            result = plan.run()\n"
                "        except ValueError as error:\n"
                "            return f'err:{error}'\n"
                "        return result\n"
                "    return 'skip'\n"
            ),
        },
    )
    for sym in ("execute", "execute_trailing"):
        findings = _findings(tmp_path)
        finding = next(f for f in findings if f.primary_evidence.symbol == sym)
        ev = OwnTypeTestDetector().evaluate_recipe_for_finding(finding, _snapshot(tmp_path))
        _apply(tmp_path, ev.executable_recipe)

    after = (tmp_path / "pkg" / "plans.py").read_text()
    assert "plan.execute()" in after
    assert "plan.execute_trailing()" in after
    assert "def execute(self) -> str:" in after
    assert "def execute_trailing(self) -> str:" in after
    ns: dict[str, object] = {}
    exec(after, ns)
    for fn_name in ("execute", "execute_trailing"):
        assert ns[fn_name](ns["Plan"]()) == "skip"  # type: ignore[operator]
        assert ns[fn_name](ns["CutPlan"](False)) == "cut"  # type: ignore[operator]
        assert ns[fn_name](ns["CutPlan"](True)) == "err:bad cut"  # type: ignore[operator]
    assert _findings(tmp_path) == []


def test_pushes_negated_void_and_prefix_guarded_negated_and_positive_or(tmp_path: Path):
    """Covers symmetric polarities: standalone void `if not isinstance`,
    `if PREFIX and not issubclass`, and `if PREFIX or cls is Sub`."""

    _write(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/neg.py": (
                "class Ref:\n"
                "    def __init__(self) -> None:\n"
                "        self.admitted = 0\n\n"
                "    def admit(self) -> None:\n"
                "        self.admitted += 1\n\n\n"
                "class OpenRef(Ref):\n"
                "    pass\n\n\n"
                "class Cmd:\n"
                "    pass\n\n\n"
                "class PlanCmd(Cmd):\n"
                "    pass\n\n\n"
                "def admit_all(refs: list[Ref]) -> None:\n"
                "    for ref in refs:\n"
                "        if not isinstance(ref, OpenRef):\n"
                "            ref.admit()\n\n\n"
                "def record_non_plan(flag: bool, cls: type[Cmd], log: list[str]) -> None:\n"
                "    if flag and not issubclass(cls, PlanCmd):\n"
                "        log.append(cls.__name__)\n\n\n"
                "def route_cmd(fast: bool, cls: type[Cmd]) -> str:\n"
                "    if fast or cls is PlanCmd:\n"
                "        return 'direct'\n"
                "    return 'fallback'\n"
            ),
        },
    )
    findings = _findings(tmp_path)
    by_sym = {f.primary_evidence.symbol: f for f in findings}
    assert set(by_sym) == {"admit_all", "record_non_plan", "route_cmd"}

    det = OwnTypeTestDetector()
    for sym, method_name, judgement in (
        ("admit_all", "admit_if_closed", "Admit non-open references."),
        ("record_non_plan", "record_if_non_plan", "Record non-plan command names."),
        ("route_cmd", "route_label", "Return routing label."),
    ):
        current = next(f for f in _findings(tmp_path) if f.primary_evidence.symbol == sym)
        picks = OwnerPicks(
            "picks.json",
            "",
            (
                OwnerPick(
                    finding=current.stable_id,
                    owner=sym,
                    because="family owns dispatch",
                    name=method_name,
                    judgement=judgement,
                ),
            ),
        )
        picked, _ = picks.applied((current,))
        ev = det.evaluate_recipe_for_finding(picked[0], _snapshot(tmp_path))
        assert ev.recipe is not None, ev.rejection_reason
        _apply(tmp_path, ev.executable_recipe)

    after = (tmp_path / "pkg" / "neg.py").read_text()
    assert "isinstance" not in after
    assert "issubclass" not in after
    assert " is PlanCmd" not in after
    ns: dict[str, object] = {}
    exec(after, ns)
    r1, r2 = ns["Ref"](), ns["OpenRef"]()  # type: ignore[operator]
    ns["admit_all"]([r1, r2])  # type: ignore[operator]
    assert (r1.admitted, r2.admitted) == (1, 0)  # type: ignore[attr-defined]
    log: list[str] = []
    ns["record_non_plan"](False, ns["Cmd"], log)  # type: ignore[operator]
    ns["record_non_plan"](True, ns["PlanCmd"], log)  # type: ignore[operator]
    ns["record_non_plan"](True, ns["Cmd"], log)  # type: ignore[operator]
    assert log == ["Cmd"]
    assert ns["route_cmd"](True, ns["Cmd"]) == "direct"  # type: ignore[operator]
    assert ns["route_cmd"](False, ns["PlanCmd"]) == "direct"  # type: ignore[operator]
    assert ns["route_cmd"](False, ns["Cmd"]) == "fallback"  # type: ignore[operator]
    assert _findings(tmp_path) == []


def test_pushes_if_elif_else_with_mixed_early_returns_and_terminating_tail(tmp_path: Path):
    """An `if/elif/else` where some arms return early and others assign a local
    consumed by a terminating tail absorbs the tail into non-terminating arms."""

    _write(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/moves.py": (
                "class Move:\n"
                "    pass\n\n\n"
                "class Compose(Move):\n"
                "    pass\n\n\n"
                "class Extract(Move):\n"
                "    pass\n\n\n"
                "def build(move: type[Move], ok: bool) -> str:\n"
                "    if move is Compose:\n"
                "        if not ok:\n"
                "            return 'bad-compose'\n"
                "        label = 'composed'\n"
                "    elif move is Extract:\n"
                "        label = 'extracted'\n"
                "    else:\n"
                "        return 'unsupported'\n"
                "    return f'done:{label}'\n"
            ),
        },
    )
    (finding,) = _findings(tmp_path)
    ev = OwnTypeTestDetector().evaluate_recipe_for_finding(finding, _snapshot(tmp_path))
    assert ev.executable_recipe is not None, ev.rejection_reason
    _apply(tmp_path, ev.executable_recipe)

    after = (tmp_path / "pkg" / "moves.py").read_text()
    assert " is Compose" not in after
    assert " is Extract" not in after
    assert "return move.build(ok)" in after
    ns: dict[str, object] = {}
    exec(after, ns)
    assert ns["build"](ns["Compose"], False) == "bad-compose"  # type: ignore[operator]
    assert ns["build"](ns["Compose"], True) == "done:composed"  # type: ignore[operator]
    assert ns["build"](ns["Extract"], False) == "done:extracted"  # type: ignore[operator]
    assert ns["build"](ns["Move"], True) == "unsupported"  # type: ignore[operator]
    assert _findings(tmp_path) == []


def test_boolop_suffix_preserves_balanced_parens_around_trailing_boolop(tmp_path: Path):
    """`BoolOpSuffixDispatchSite` consumes the closing `)` of a parenthesized
    trailing `BoolOp` so `if not (a and isinstance(x, Sub) and (p or q)):` stays valid."""

    _write(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/parens.py": (
                "class Owner:\n"
                "    pass\n\n\n"
                "class DeclOwner(Owner):\n"
                "    pass\n\n\n"
                "def check(ready: bool, owner: Owner, pos: int | None) -> bool:\n"
                "    if not (\n"
                "        ready\n"
                "        and isinstance(owner, DeclOwner)\n"
                "        and (pos is None or pos > 0)\n"
                "    ):\n"
                "        return False\n"
                "    return True\n"
            ),
        },
    )
    (finding,) = _findings(tmp_path)
    picks = OwnerPicks(
        "picks.json",
        "",
        (
            OwnerPick(
                finding=finding.stable_id,
                owner="check",
                because="Owner owns position match",
                name="matches_pos",
                judgement="Return whether owner matches position.",
            ),
        ),
    )
    picked, _ = picks.applied((finding,))
    ev = OwnTypeTestDetector().evaluate_recipe_for_finding(picked[0], _snapshot(tmp_path))
    assert ev.recipe is not None, ev.rejection_reason
    _apply(tmp_path, ev.executable_recipe)

    after = (tmp_path / "pkg" / "parens.py").read_text()
    assert "isinstance" not in after
    ns: dict[str, object] = {}
    exec(after, ns)
    assert ns["check"](True, ns["DeclOwner"](), None) is True  # type: ignore[operator]
    assert ns["check"](True, ns["DeclOwner"](), 5) is True  # type: ignore[operator]
    assert ns["check"](True, ns["DeclOwner"](), 0) is False  # type: ignore[operator]
    assert ns["check"](True, ns["Owner"](), None) is False  # type: ignore[operator]
    assert ns["check"](False, ns["DeclOwner"](), None) is False  # type: ignore[operator]
    assert _findings(tmp_path) == []


def test_mro_dispatch_order_proof_fails_before_owner_pick_on_name_collision(
    tmp_path: Path,
) -> None:
    _write(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/order.py": (
                "class Base:\n"
                "    def handle(self) -> int:\n"
                "        return -1\n\n\n"
                "class Mid(Base):\n"
                "    pass\n\n\n"
                "class Leaf(Mid):\n"
                "    pass\n\n\n"
                "def handle(x: Base) -> int:\n"
                "    if isinstance(x, Mid):\n"
                "        return 1\n"
                "    elif isinstance(x, Leaf):\n"
                "        return 2\n"
                "    return 0\n"
            ),
        },
    )
    (finding,) = _findings(tmp_path)
    ev = OwnTypeTestDetector().evaluate_recipe_for_finding(finding, _snapshot(tmp_path))
    assert ev.recipe is None
    assert ev.needs == (NeededInput.PROOF,)
    assert "branch order" in (ev.rejection_reason or "")


def test_two_own_type_test_sites_in_one_function_compose_without_nominal_conflict(
    tmp_path: Path,
) -> None:
    _write(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/multi.py": (
                "class Left:\n"
                "    pass\n\n\n"
                "class LeftSpecial(Left):\n"
                "    pass\n\n\n"
                "class Right:\n"
                "    pass\n\n\n"
                "class RightSpecial(Right):\n"
                "    pass\n\n\n"
                "def score(left: Left, right: Right) -> int:\n"
                "    total = 1 if isinstance(left, LeftSpecial) else 0\n"
                "    total += 2 if isinstance(right, RightSpecial) else 0\n"
                "    return total\n"
            ),
        },
    )
    findings = _findings(tmp_path)
    assert len(findings) == 2
    by_line = {f.primary_evidence.line: f for f in findings}
    picks = OwnerPicks(
        "picks.json",
        "",
        (
            OwnerPick(
                finding=by_line[18].stable_id,
                owner="score",
                because="Left family owns its score contribution",
                name="left_score",
                judgement="Return this Left member's score contribution.",
            ),
            OwnerPick(
                finding=by_line[19].stable_id,
                owner="score",
                because="Right family owns its score contribution",
                name="right_score",
                judgement="Return this Right member's score contribution.",
            ),
        ),
    )
    picked, _ = picks.applied(findings)
    snapshot = _snapshot(tmp_path)
    plan = codemod_plan_from_findings(picked, selector_context=snapshot)
    assert plan.report.candidate_count == 2
    simulation = plan.document.simulate(snapshot)
    assert simulation.is_clean
    simulation.apply()
    after = (tmp_path / "pkg" / "multi.py").read_text()
    assert "isinstance" not in after
    ns: dict[str, object] = {}
    exec(after, ns)
    assert ns["score"](ns["Left"](), ns["Right"]()) == 0  # type: ignore[operator]
    assert ns["score"](ns["LeftSpecial"](), ns["Right"]()) == 1  # type: ignore[operator]
    assert ns["score"](ns["Left"](), ns["RightSpecial"]()) == 2  # type: ignore[operator]
    assert ns["score"](ns["LeftSpecial"](), ns["RightSpecial"]()) == 3  # type: ignore[operator]
    assert _findings(tmp_path) == []


def test_two_own_type_tests_pushing_distinct_methods_onto_same_pass_class_family_compose_in_one_batch(
    tmp_path: Path,
) -> None:
    """Two dispatches targeting the exact same empty `pass`-body family compose in
    one batch: `pass` deletions coalesce and both methods insert commutatively."""

    _write(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/same_family.py": (
                "class Node:\n"
                "    pass\n\n\n"
                "class Special(Node):\n"
                "    pass\n\n\n"
                "def weight(node: Node) -> int:\n"
                "    return 10 if isinstance(node, Special) else 1\n\n\n"
                "def tag(node: Node) -> str:\n"
                "    return 'special' if isinstance(node, Special) else 'plain'\n"
            ),
        },
    )
    findings = _findings(tmp_path)
    assert len(findings) == 2
    snapshot = _snapshot(tmp_path)
    plan = codemod_plan_from_findings(findings, selector_context=snapshot)
    assert plan.report.candidate_count == 2
    sim = plan.document.simulate(snapshot)
    assert sim.is_clean
    sim.apply()

    after = (tmp_path / "pkg" / "same_family.py").read_text()
    assert "isinstance" not in after
    assert "    pass" not in after
    assert "def tag(self) -> str:" in after
    assert "def weight(self) -> int:" in after
    ns: dict[str, object] = {}
    exec(after, ns)
    assert ns["weight"](ns["Node"]()) == 1  # type: ignore[operator]
    assert ns["weight"](ns["Special"]()) == 10  # type: ignore[operator]
    assert ns["tag"](ns["Node"]()) == "plain"  # type: ignore[operator]
    assert ns["tag"](ns["Special"]()) == "special"  # type: ignore[operator]
    assert _findings(tmp_path) == []


def test_partial_return_if_without_else_falls_through_to_terminating_tail(
    tmp_path: Path,
) -> None:
    """`if isinstance(x, Sub): if cond: return A` without `else:` followed by a
    terminating tail extends the arm with the tail and pushes onto the family."""

    _write(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/partial.py": (
                "class Evaluator:\n"
                "    def fallback(self, target: int) -> bool:\n"
                "        return target > 0\n\n\n"
                "class DelegatedEvaluator(Evaluator):\n"
                "    def shortcut(self, target: int) -> bool | None:\n"
                "        return True if target == 42 else None\n\n\n"
                "def check(evaluator: Evaluator, target: int) -> bool:\n"
                "    if isinstance(evaluator, DelegatedEvaluator):\n"
                "        possible = evaluator.shortcut(target)\n"
                "        if possible is not None:\n"
                "            return possible\n"
                "    return evaluator.fallback(target)\n"
            ),
        },
    )
    (finding,) = _findings(tmp_path)
    ev = OwnTypeTestDetector().evaluate_recipe_for_finding(finding, _snapshot(tmp_path))
    assert ev.executable_recipe is not None, ev.rejection_reason
    _apply(tmp_path, ev.executable_recipe)

    after = (tmp_path / "pkg" / "partial.py").read_text()
    assert "isinstance" not in after
    assert "return evaluator.check(target)" in after
    assert "return super().check(target)" in after
    assert after.count("self.fallback(target)") == 1
    ns: dict[str, object] = {}
    exec(after, ns)
    assert ns["check"](ns["Evaluator"](), 5) is True  # type: ignore[operator]
    assert ns["check"](ns["Evaluator"](), -1) is False  # type: ignore[operator]
    assert ns["check"](ns["DelegatedEvaluator"](), 42) is True  # type: ignore[operator]
    assert ns["check"](ns["DelegatedEvaluator"](), -1) is False  # type: ignore[operator]
    assert _findings(tmp_path) == []


def test_match_with_call_subject_subpatterns_and_guard_folds_and_evaluates_once(
    tmp_path: Path,
) -> None:
    """`match <call>:` with keyword subpatterns and a guard evaluates `<call>` once,
    folds single-arm base matches directly onto the base class, and pushes subclass
    matches onto the tested subclass."""

    _write(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/match_dispatch.py": (
                "from dataclasses import dataclass\n\n\n"
                "@dataclass(frozen=True)\n"
                "class Payload:\n"
                "    value: int\n\n\n"
                "@dataclass(frozen=True)\n"
                "class Lookup:\n"
                "    hit: bool\n"
                "    payload: Payload | None\n\n\n"
                "class Loader:\n"
                "    def __init__(self, lookup: Lookup) -> None:\n"
                "        self.lookup = lookup\n"
                "        self.calls = 0\n\n"
                "    def load(self) -> Lookup:\n"
                "        self.calls += 1\n"
                "        return self.lookup\n\n\n"
                "def resolve_payload(loader: Loader, fallback: int) -> Payload:\n"
                "    match loader.load():\n"
                "        case Lookup(hit=hit, payload=Payload() as payload) if hit:\n"
                "            return payload\n"
                "    return Payload(fallback)\n\n\n"
                "class CallExpr:\n"
                "    pass\n\n\n"
                "@dataclass(frozen=True)\n"
                "class SetattrCall(CallExpr):\n"
                "    target: str\n\n\n"
                "def decode_call(name: str, counter: list[int]) -> CallExpr:\n"
                "    counter.append(1)\n"
                "    return SetattrCall(name) if name else CallExpr()\n\n\n"
                "def collect_type_setattr(name: str, counter: list[int], out: list[str]) -> None:\n"
                "    match decode_call(name, counter):\n"
                "        case SetattrCall(target=target) as call if target.endswith('type'):\n"
                "            out.append(f'{call.target}!')\n"
            ),
        },
    )
    findings = _findings(tmp_path)
    # 3 findings: outer Lookup match, nested Payload subpattern on the same line, and SetattrCall match.
    # Only the outer Lookup and SetattrCall findings execute; nested Payload must neither piggyback nor collide.
    assert len(findings) == 3
    snap = _snapshot(tmp_path)
    plan = codemod_plan_from_findings(findings, selector_context=snap)
    assert plan.report.candidate_count == 2
    sim = plan.document.simulate(snap)
    assert sim.is_clean
    sim.apply()

    after = (tmp_path / "pkg" / "match_dispatch.py").read_text()
    assert "case Lookup(" not in after
    assert "case SetattrCall(" not in after
    assert "return loader.load().resolve_payload(fallback)" in after
    assert "decode_call(name, counter).collect_type_setattr(out)" in after
    ns: dict[str, object] = {}
    exec(after, ns)
    Lookup = ns["Lookup"]
    Payload = ns["Payload"]
    Loader = ns["Loader"]
    loader_hit = Loader(Lookup(True, Payload(7)))  # type: ignore[operator]
    assert ns["resolve_payload"](loader_hit, 0) == Payload(7)  # type: ignore[operator]
    assert loader_hit.calls == 1
    loader_miss = Loader(Lookup(False, Payload(7)))  # type: ignore[operator]
    assert ns["resolve_payload"](loader_miss, 9) == Payload(9)  # type: ignore[operator]
    assert loader_miss.calls == 1
    counter: list[int] = []
    out: list[str] = []
    ns["collect_type_setattr"]("my_type", counter, out)  # type: ignore[operator]
    ns["collect_type_setattr"]("other", counter, out)  # type: ignore[operator]
    ns["collect_type_setattr"]("", counter, out)  # type: ignore[operator]
    assert counter == [1, 1, 1]
    assert out == ["my_type!"]
    remaining = _findings(tmp_path)
    assert len(remaining) == 1
    assert "Payload" in remaining[0].summary


def test_nested_function_dispatch_captures_enclosing_locals_and_outer_self(
    tmp_path: Path,
) -> None:
    """A type test inside a nested helper captures enclosing-function locals and
    aliases outer `self` cleanly instead of refusing `nested inside non-class`."""

    _write(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/nested.py": (
                "class Item:\n"
                "    pass\n\n\n"
                "class SpecialItem(Item):\n"
                "    pass\n\n\n"
                "class Formatter:\n"
                "    def __init__(self, tag: str) -> None:\n"
                "        self.tag = tag\n\n"
                "    def render_all(self, prefix: str, items: list[Item]) -> list[str]:\n"
                "        def format_one(item: Item) -> str:\n"
                "            if isinstance(item, SpecialItem):\n"
                "                return f'{prefix}:{self.tag}:special'\n"
                "            return f'{prefix}:{self.tag}:plain'\n"
                "        return [format_one(item) for item in items]\n"
            ),
        },
    )
    (finding,) = _findings(tmp_path)
    ev = OwnTypeTestDetector().evaluate_recipe_for_finding(finding, _snapshot(tmp_path))
    assert ev.executable_recipe is not None, ev.rejection_reason
    _apply(tmp_path, ev.executable_recipe)

    after = (tmp_path / "pkg" / "nested.py").read_text()
    assert "isinstance" not in after
    assert "return item.format_one(prefix, self)" in after
    ns: dict[str, object] = {}
    exec(after, ns)
    fmt = ns["Formatter"]("v1")  # type: ignore[operator]
    assert fmt.render_all("p", [ns["Item"](), ns["SpecialItem"]()]) == [
        "p:v1:plain",
        "p:v1:special",
    ]
    assert _findings(tmp_path) == []


def test_partial_return_fallthrough_skips_super_when_intermediate_arm_sits_between(
    tmp_path: Path,
) -> None:
    """When `Leaf -> Mid -> Base` has an arm on `Mid` and a partial-return arm on `Leaf`,
    `Leaf` must NOT call `super()` (which would dispatch to `Mid`), and instead inlines
    the base tail directly."""

    _write(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/chain.py": (
                "class Base:\n"
                "    pass\n\n\n"
                "class Mid(Base):\n"
                "    pass\n\n\n"
                "class Leaf(Mid):\n"
                "    pass\n\n\n"
                "def classify(x: Base, flag: bool) -> int:\n"
                "    if isinstance(x, Leaf):\n"
                "        if flag:\n"
                "            return 1\n"
                "    elif isinstance(x, Mid):\n"
                "        return 2\n"
                "    return 0\n"
            ),
        },
    )
    (finding,) = _findings(tmp_path)
    ev = OwnTypeTestDetector().evaluate_recipe_for_finding(finding, _snapshot(tmp_path))
    assert ev.executable_recipe is not None, ev.rejection_reason
    _apply(tmp_path, ev.executable_recipe)

    after = (tmp_path / "pkg" / "chain.py").read_text()
    assert "isinstance" not in after
    assert "super()" not in after
    ns: dict[str, object] = {}
    exec(after, ns)
    assert ns["classify"](ns["Leaf"](), True) == 1  # type: ignore[operator]
    assert ns["classify"](ns["Leaf"](), False) == 0  # type: ignore[operator]
    assert ns["classify"](ns["Mid"](), False) == 2  # type: ignore[operator]
    assert ns["classify"](ns["Base"](), False) == 0  # type: ignore[operator]
    assert _findings(tmp_path) == []


def test_defensive_not_isinstance_base_guard_is_not_folded_and_cross_module_imports_clean_up(
    tmp_path: Path,
) -> None:
    """(1) `if not isinstance(x, Base):` must not fold onto `Base` and drop its guard.
    (2) Moving a `match` body cross-module drops imports used only inside the moved
    subpattern/body (such as `Kind`) while keeping imports still used at the consumer."""

    _write(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/models.py": (
                "from dataclasses import dataclass\n"
                "from enum import Enum\n\n\n"
                "class Kind(Enum):\n"
                "    PLAIN = 1\n"
                "    OTHER = 2\n\n\n"
                "class Facet:\n"
                "    pass\n\n\n"
                "@dataclass(frozen=True)\n"
                "class Authority(Facet):\n"
                "    kind: Kind\n\n\n"
                "@dataclass(frozen=True)\n"
                "class CacheKey:\n"
                "    value: int\n"
            ),
            "pkg/consumer.py": (
                "from pkg.models import Authority, CacheKey, Facet, Kind\n\n\n"
                "def check_guard(key: CacheKey) -> str:\n"
                "    if not isinstance(key, CacheKey):\n"
                "        return 'corrupt'\n"
                "    return 'ok'\n\n\n"
                "def is_plain(facet: Facet) -> bool:\n"
                "    match facet:\n"
                "        case Authority(kind=Kind.PLAIN):\n"
                "            return True\n"
                "    return False\n"
            ),
        },
    )
    findings = _findings(tmp_path)
    by_sym = {f.primary_evidence.symbol: f for f in findings}
    assert set(by_sym) == {"check_guard", "is_plain"}
    snap = _snapshot(tmp_path)

    guard_ev = OwnTypeTestDetector().evaluate_recipe_for_finding(by_sym["check_guard"], snap)
    assert guard_ev.recipe is None

    plain_ev = OwnTypeTestDetector().evaluate_recipe_for_finding(by_sym["is_plain"], snap)
    assert plain_ev.executable_recipe is not None, plain_ev.rejection_reason
    _apply(tmp_path, plain_ev.executable_recipe)

    consumer_after = (tmp_path / "pkg" / "consumer.py").read_text()
    assert "Authority" not in consumer_after
    assert "Kind" not in consumer_after
    assert "return facet.is_plain()" in consumer_after


def test_preserves_parameter_owner_and_return_annotations_and_skips_cyclic_imports(
    tmp_path: Path,
) -> None:
    """Pushed methods preserve parameter, annotated-local, `owner: EnclosingClass`
    (under PEP 563), and return annotations, auto-import cycle-free annotation types,
    and omit only annotations whose cross-module import would create a cycle."""

    _write(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/items.py": (
                "from __future__ import annotations\n\n\n"
                "class Item:\n"
                "    pass\n\n\n"
                "class SpecialItem(Item):\n"
                "    def __init__(self, tag: str) -> None:\n"
                "        self.tag = tag\n\n\n"
                "class SameModuleConsumer:\n"
                "    def __init__(self, prefix: str | None) -> None:\n"
                "        self.prefix = prefix\n\n"
                "    def format_item(self, item: Item, count: int) -> str:\n"
                "        if isinstance(item, SpecialItem):\n"
                "            return f'{self.prefix}:{item.tag}:{count}'\n"
                "        return f'{self.prefix}:plain:{count}'\n"
            ),
            "pkg/consumer.py": (
                "from __future__ import annotations\n"
                "from pathlib import Path\n"
                "from pkg.items import Item, SpecialItem\n\n\n"
                "class ExternalConsumer:\n"
                "    def __init__(self, suffix: str) -> None:\n"
                "        self.suffix = suffix\n\n"
                "    def item_path_label(self, item: Item, root: Path) -> str:\n"
                "        if isinstance(item, SpecialItem):\n"
                "            return f'{root}/{item.tag}{self.suffix}'\n"
                "        return f'{root}/plain{self.suffix}'\n"
            ),
        },
    )
    findings = _findings(tmp_path)
    by_sym = {f.primary_evidence.symbol: f for f in findings}
    assert set(by_sym) == {
        "SameModuleConsumer.format_item",
        "ExternalConsumer.item_path_label",
    }
    snap = _snapshot(tmp_path)
    plan = codemod_plan_from_findings(findings, selector_context=snap)
    assert plan.report.candidate_count == 2
    sim = plan.document.simulate(snap)
    assert sim.is_clean
    sim.apply()

    items_after = (tmp_path / "pkg" / "items.py").read_text()
    # Same-module push preserves `owner: SameModuleConsumer`, `count: int`, and `-> str`.
    assert (
        "def format_item(self, count: int, owner: SameModuleConsumer) -> str:"
        in items_after
    )
    # Cross-module push imports `Path` cleanly, preserves `root: Path` and `-> str`,
    # and omits `owner: ExternalConsumer` because importing `pkg.consumer` would cycle.
    assert "from pathlib import Path" in items_after
    assert "def item_path_label(self, root: Path, owner) -> str:" in items_after
    assert "from pkg.consumer" not in items_after
    assert _findings(tmp_path) == []


def test_resolves_mi_mixin_after_base_via_tier2_super_precedence_when_members_overlap(
    tmp_path: Path,
) -> None:
    """When `class Mid(Base, Mixin):` cannot reorder bases because `Base` and `Mixin`
    share an existing member (`hook`), NRA keeps `(Base, Mixin)` intact and emits a
    minimal C3-proved `super(Base, self/cls)` precedence binding on `Mid` (Paper 1 Thm 4.17),
    covering both instance and `@classmethod` dispatches and all descendants of `Mid`."""

    _write(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/detectors.py": (
                "from __future__ import annotations\n\n\n"
                "class BaseDetector:\n"
                "    def hook(self) -> str:\n"
                "        return 'base_hook'\n\n\n"
                "class CompactMixin:\n"
                "    def hook(self) -> str:\n"
                "        return 'mixin_hook'\n\n\n"
                "class CompactCandidate(BaseDetector, CompactMixin):\n"
                "    pass\n\n\n"
                "class LeafCandidate(CompactCandidate):\n"
                "    pass\n\n\n"
                "class PlainDetector(BaseDetector):\n"
                "    pass\n\n\n"
                "def supports_compact(detector_cls: type[BaseDetector]) -> bool:\n"
                "    return issubclass(detector_cls, CompactMixin)\n\n\n"
                "def bucket_name(detector: BaseDetector, prefix: str) -> str:\n"
                "    if isinstance(detector, CompactMixin):\n"
                "        return f'{prefix}:compact'\n"
                "    return f'{prefix}:plain'\n"
            ),
        },
    )
    findings = _findings(tmp_path)
    by_sym = {f.primary_evidence.symbol: f for f in findings}
    assert set(by_sym) == {"supports_compact", "bucket_name"}
    snap = _snapshot(tmp_path)
    plan = codemod_plan_from_findings(findings, selector_context=snap)
    assert plan.report.candidate_count == 2
    sim = plan.document.simulate(snap)
    assert sim.is_clean
    sim.apply()

    after = (tmp_path / "pkg" / "detectors.py").read_text()
    # Base order MUST stay `(BaseDetector, CompactMixin)` so `hook()` still resolves to BaseDetector!
    assert "class CompactCandidate(BaseDetector, CompactMixin):" in after
    assert "return super(BaseDetector, cls).supports_compact()" in after
    assert "return super(BaseDetector, self).bucket_name(prefix)" in after
    # LeafCandidate inherits the precedence binding from CompactCandidate — zero duplication on leaves!
    assert after.count("super(BaseDetector, cls)") == 1
    assert after.count("super(BaseDetector, self)") == 1

    ns: dict[str, object] = {}
    exec(after, ns)
    BaseDetector = ns["BaseDetector"]
    CompactCandidate = ns["CompactCandidate"]
    LeafCandidate = ns["LeafCandidate"]
    PlainDetector = ns["PlainDetector"]
    assert CompactCandidate().hook() == "base_hook"  # type: ignore[operator]
    assert LeafCandidate().hook() == "base_hook"  # type: ignore[operator]
    assert ns["supports_compact"](PlainDetector) is False  # type: ignore[operator]
    assert ns["supports_compact"](CompactCandidate) is True  # type: ignore[operator]
    assert ns["supports_compact"](LeafCandidate) is True  # type: ignore[operator]
    assert ns["bucket_name"](PlainDetector(), "p") == "p:plain"  # type: ignore[operator]
    assert ns["bucket_name"](CompactCandidate(), "p") == "p:compact"  # type: ignore[operator]
    assert ns["bucket_name"](LeafCandidate(), "p") == "p:compact"  # type: ignore[operator]
    assert _findings(tmp_path) == []


def test_aliases_and_annotates_outer_self_when_instance_method_pushes_classmethod(
    tmp_path: Path,
) -> None:
    """When an instance method (`self: Attribution`) pushes a `@classmethod` (`cls`),
    outer `self` is aliased to `owner: Attribution` instead of emitting a non-receiver
    `self` parameter inside a `@classmethod`."""

    _write(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/origin.py": (
                "from __future__ import annotations\n\n\n"
                "class ChangeKind:\n"
                "    pass\n\n\n"
                "class Attributed:\n"
                "    pass\n\n\n"
                "class DirectChange(ChangeKind, Attributed):\n"
                "    pass\n\n\n"
                "class Attribution:\n"
                "    def __init__(self) -> None:\n"
                "        self.items: list[str] = []\n\n"
                "    def record(self, kind: type[ChangeKind], label: str) -> None:\n"
                "        if issubclass(kind, Attributed):\n"
                "            self.items.append(label)\n"
            ),
        },
    )
    (finding,) = _findings(tmp_path)
    ev = OwnTypeTestDetector().evaluate_recipe_for_finding(finding, _snapshot(tmp_path))
    assert ev.executable_recipe is not None, ev.rejection_reason
    _apply(tmp_path, ev.executable_recipe)

    after = (tmp_path / "pkg" / "origin.py").read_text()
    assert "class DirectChange(Attributed, ChangeKind):" in after
    assert "def record(cls, label: str, owner: Attribution) -> None:" in after
    assert "owner.items.append(label)" in after
    assert "kind.record(label, self)" in after
    ns: dict[str, object] = {}
    exec(after, ns)
    attr = ns["Attribution"]()  # type: ignore[operator]
    attr.record(ns["ChangeKind"], "ignored")
    attr.record(ns["DirectChange"], "kept")
    assert attr.items == ["kept"]
    assert _findings(tmp_path) == []


def test_push_type_test_dispatch_try_finally_tail(tmp_path: Path) -> None:
    """An early-return type test followed by a `try: return ... finally: ...` tail
    pushes cleanly onto the family."""

    _write(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/sessions.py": (
                "from __future__ import annotations\n\n\n"
                "class Sources:\n"
                "    pass\n\n\n"
                "class InlineSources(Sources):\n"
                "    def __init__(self, cached: str | None) -> None:\n"
                "        self.cached = cached\n\n\n"
                "class FileSources(Sources):\n"
                "    pass\n\n\n"
                "def resolve(sources: Sources, log: list[str]) -> str:\n"
                "    if isinstance(sources, InlineSources):\n"
                "        if sources.cached is not None:\n"
                "            return sources.cached\n"
                "    log.append('open')\n"
                "    try:\n"
                "        return 'built'\n"
                "    finally:\n"
                "        log.append('close')\n"
            ),
        },
    )
    (finding,) = _findings(tmp_path)
    ev = OwnTypeTestDetector().evaluate_recipe_for_finding(finding, _snapshot(tmp_path))
    assert ev.executable_recipe is not None, ev.rejection_reason
    _apply(tmp_path, ev.executable_recipe)

    after = (tmp_path / "pkg" / "sessions.py").read_text()
    assert "return sources.resolve(log)" in after
    ns: dict[str, object] = {}
    exec(after, ns)
    log: list[str] = []
    assert ns["resolve"](ns["InlineSources"]("hit"), log) == "hit"  # type: ignore[operator]
    assert log == []
    assert ns["resolve"](ns["InlineSources"](None), log) == "built"  # type: ignore[operator]
    assert log == ["open", "close"]
    log.clear()
    assert ns["resolve"](ns["FileSources"](), log) == "built"  # type: ignore[operator]
    assert log == ["open", "close"]
    assert _findings(tmp_path) == []


def test_push_type_test_dispatch_consecutive_early_return_ifs(tmp_path: Path) -> None:
    """Consecutive early-return `if isinstance(x, A): return ...; if isinstance(x, B): return ...`
    statements on the same subject merge into one multi-arm polymorphic method."""

    _write(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/kinds.py": (
                "from __future__ import annotations\n\n\n"
                "class Declared:\n"
                "    pass\n\n\n"
                "class DeclaredClass(Declared):\n"
                "    pass\n\n\n"
                "class DeclaredInst(Declared):\n"
                "    pass\n\n\n"
                "class DeclaredOther(Declared):\n"
                "    pass\n\n\n"
                "def classify(declared: Declared, fallback: str) -> str:\n"
                "    if isinstance(declared, DeclaredClass):\n"
                "        return 'class'\n"
                "    if isinstance(declared, DeclaredInst):\n"
                "        return 'instance'\n"
                "    return fallback\n"
            ),
        },
    )
    (finding,) = _findings(tmp_path)
    ev = OwnTypeTestDetector().evaluate_recipe_for_finding(finding, _snapshot(tmp_path))
    assert ev.executable_recipe is not None, ev.rejection_reason
    _apply(tmp_path, ev.executable_recipe)

    after = (tmp_path / "pkg" / "kinds.py").read_text()
    assert "return declared.classify(fallback)" in after
    ns: dict[str, object] = {}
    exec(after, ns)
    assert ns["classify"](ns["DeclaredClass"](), "fb") == "class"  # type: ignore[operator]
    assert ns["classify"](ns["DeclaredInst"](), "fb") == "instance"  # type: ignore[operator]
    assert ns["classify"](ns["DeclaredOther"](), "fb") == "fb"  # type: ignore[operator]
    assert _findings(tmp_path) == []


def test_push_type_test_dispatch_prefix_guarded_ternary(tmp_path: Path) -> None:
    """Prefix-guarded `IfExp` (`A if guard and isinstance(x, Sub) else B` and
    `A if guard or isinstance(x, Sub) else B`) preserve short-circuit guard order
    while pushing the type test onto the family."""

    _write(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/picks.py": (
                "from __future__ import annotations\n\n\n"
                "class Metrics:\n"
                "    pass\n\n\n"
                "class PickMetrics(Metrics):\n"
                "    def __init__(self, tag: str) -> None:\n"
                "        self.tag = tag\n\n\n"
                "class PlainMetrics(Metrics):\n"
                "    pass\n\n\n"
                "def apply_and(metrics: Metrics, enabled: bool, default_tag: str) -> str:\n"
                "    chosen = (\n"
                "        metrics.tag\n"
                "        if enabled and isinstance(metrics, PickMetrics)\n"
                "        else default_tag\n"
                "    )\n"
                "    return chosen\n\n\n"
                "def apply_or(metrics: Metrics, force_empty: bool) -> str:\n"
                "    chosen = (\n"
                "        'empty'\n"
                "        if force_empty or isinstance(metrics, PlainMetrics)\n"
                "        else 'picked'\n"
                "    )\n"
                "    return chosen\n"
            ),
        },
    )
    findings = _findings(tmp_path)
    assert len(findings) == 2
    by_sym = {f.primary_evidence.symbol: f for f in findings}
    picks = OwnerPicks(
        "picks.json",
        "",
        (
            OwnerPick(
                finding=by_sym["apply_and"].stable_id,
                owner="apply_and",
                because="Metrics family owns selected tag",
                name="selected_tag",
                judgement="Tag selected when enabled.",
            ),
            OwnerPick(
                finding=by_sym["apply_or"].stable_id,
                owner="apply_or",
                because="Metrics family owns status label",
                name="status_label",
                judgement="Label when not forced empty.",
            ),
        ),
    )
    picked, _ = picks.applied(findings)
    snap = _snapshot(tmp_path)
    plan = codemod_plan_from_findings(picked, selector_context=snap)
    assert plan.report.candidate_count == 2
    sim = plan.document.simulate(snap)
    assert sim.is_clean
    sim.apply()

    after = (tmp_path / "pkg" / "picks.py").read_text()
    assert "metrics.selected_tag(default_tag) if enabled else default_tag" in after
    assert "'empty' if force_empty else metrics.status_label()" in after
    ns: dict[str, object] = {}
    exec(after, ns)
    pm = ns["PickMetrics"]("base")  # type: ignore[operator]
    plain = ns["PlainMetrics"]()  # type: ignore[operator]
    assert ns["apply_and"](pm, True, "def") == "base"  # type: ignore[operator]
    assert ns["apply_and"](pm, False, "def") == "def"  # type: ignore[operator]
    assert ns["apply_and"](plain, True, "def") == "def"  # type: ignore[operator]
    assert ns["apply_or"](pm, True) == "empty"  # type: ignore[operator]
    assert ns["apply_or"](pm, False) == "picked"  # type: ignore[operator]
    assert ns["apply_or"](plain, False) == "empty"  # type: ignore[operator]
    assert _findings(tmp_path) == []


def test_push_type_test_dispatch_inline_boolean_and_nested_all(tmp_path: Path) -> None:
    """Bare inline type tests inside `any(...)`, `all(...)`, and assignments push
    onto the tested family, and a compound `if` whose first operand is another
    type test does not steal a nested `all(isinstance(...))` on a later line."""

    _write(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/kinds.py": (
                "from __future__ import annotations\n\n\n"
                "class Kind:\n"
                "    pass\n\n\n"
                "class PropKind(Kind):\n"
                "    pass\n\n\n"
                "class CachedKind(Kind):\n"
                "    pass\n\n\n"
                "class PlainKind(Kind):\n"
                "    pass\n\n\n"
                "def has_cached_cls(kinds: tuple[type[Kind], ...]) -> bool:\n"
                "    if not any(issubclass(k, CachedKind) for k in kinds):\n"
                "        return False\n"
                "    return True\n\n\n"
                "def flag_cached(kind: Kind) -> bool:\n"
                "    is_cached = isinstance(kind, CachedKind)\n"
                "    return is_cached\n\n\n"
                "def check_pair(parent: Kind, children: tuple[Kind, ...]) -> bool:\n"
                "    if (\n"
                "        isinstance(parent, PropKind)\n"
                "        and children\n"
                "        and all(isinstance(child, CachedKind) for child in children)\n"
                "    ):\n"
                "        return True\n"
                "    return False\n"
            ),
        },
    )
    findings = _findings(tmp_path)
    snap = _snapshot(tmp_path)
    # Locate the 3 specific sites: has_cached_cls, flag_cached, and the nested `child` in check_pair.
    target_sites = [
        (
            f.primary_evidence.symbol,
            f.primary_evidence.line,
            f.metrics.tested_symbols,
        )
        for f in findings
    ]
    assert any(sym == "has_cached_cls" for sym, _, _ in target_sites)
    assert any(sym == "flag_cached" for sym, _, _ in target_sites)
    child_findings = [
        f
        for f in findings
        if f.primary_evidence.symbol == "check_pair"
        and any(s.endswith(".CachedKind") for s in f.metrics.tested_symbols)
    ]
    assert len(child_findings) == 1
    child_finding = child_findings[0]

    # Verify all three push cleanly via OwnerPicks + codemod_plan_from_findings.
    f_any = next(f for f in findings if f.primary_evidence.symbol == "has_cached_cls")
    f_flag = next(f for f in findings if f.primary_evidence.symbol == "flag_cached")
    picks = OwnerPicks(
        "picks.json",
        "",
        (
            OwnerPick(
                finding=f_any.stable_id,
                owner="has_cached_cls",
                because="Kind class owns cached capability",
                name="is_cached_kind_cls",
                judgement="Whether this kind class is cached.",
            ),
            OwnerPick(
                finding=f_flag.stable_id,
                owner="flag_cached",
                because="Kind instance owns cached capability",
                name="is_cached_instance",
                judgement="Whether this kind instance is cached.",
            ),
            OwnerPick(
                finding=child_finding.stable_id,
                owner="check_pair",
                because="Kind child owns cached capability",
                name="is_cached_child",
                judgement="Whether this child kind is cached.",
            ),
        ),
    )
    picked, _ = picks.applied([f_any, f_flag, child_finding])
    plan = codemod_plan_from_findings(picked, selector_context=snap)
    assert plan.report.candidate_count == 3
    sim = plan.document.simulate(snap)
    assert sim.is_clean
    sim.apply()

    after = (tmp_path / "pkg" / "kinds.py").read_text()
    assert "k.is_cached_kind_cls()" in after
    assert "kind.is_cached_instance()" in after
    assert "child.is_cached_child()" in after
    ns: dict[str, object] = {}
    exec(after, ns)
    PropKind = ns["PropKind"]
    CachedKind = ns["CachedKind"]
    PlainKind = ns["PlainKind"]
    assert ns["has_cached_cls"]((PlainKind, CachedKind)) is True  # type: ignore[operator]
    assert ns["has_cached_cls"]((PlainKind, PropKind)) is False  # type: ignore[operator]
    assert ns["flag_cached"](CachedKind()) is True  # type: ignore[operator]
    assert ns["flag_cached"](PlainKind()) is False  # type: ignore[operator]
    assert ns["check_pair"](PropKind(), (CachedKind(),)) is True  # type: ignore[operator]
    assert ns["check_pair"](PropKind(), (PlainKind(),)) is False  # type: ignore[operator]


def test_non_pushable_if_test_does_not_downgrade_to_boolean_predicate(
    tmp_path: Path,
) -> None:
    """A non-pushable `if isinstance(x, Sub): return x.sub_only` inside a loop
    must stay refused instead of downgrading to `if x.is_sub():` (which breaks
    narrowing and exports a derived boolean)."""

    _write(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/loop.py": (
                "from __future__ import annotations\n\n\n"
                "class Item:\n"
                "    pass\n\n\n"
                "class Special(Item):\n"
                "    def __init__(self, payload: str) -> None:\n"
                "        self.payload = payload\n\n\n"
                "class Plain(Item):\n"
                "    pass\n\n\n"
                "def first_payload(items: list[Item]) -> str | None:\n"
                "    for item in items:\n"
                "        if isinstance(item, Special):\n"
                "            return item.payload\n"
                "    return None\n"
            ),
        },
    )
    (finding,) = _findings(tmp_path)
    ev = OwnTypeTestDetector().evaluate_recipe_for_finding(finding, _snapshot(tmp_path))
    assert ev.recipe is None
    assert "not a pushable dispatch shape" in (ev.rejection_reason or "")


def test_staticmethod_first_param_uses_declared_annotation_not_enclosing_class(
    tmp_path: Path,
) -> None:
    """A `@staticmethod` declared on an unrelated class has no `self`/`cls` receiver,
    so dispatching on its first parameter resolves that parameter's own annotation
    rather than the enclosing class."""

    _write(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/session.py": (
                "from __future__ import annotations\n\n\n"
                "class Sources:\n"
                "    pass\n\n\n"
                "class InlineSources(Sources):\n"
                "    def __init__(self, cached: str | None) -> None:\n"
                "        self.cached = cached\n\n\n"
                "class FileSources(Sources):\n"
                "    pass\n\n\n"
                "class Session:\n"
                "    @staticmethod\n"
                "    def answers(sources: Sources, log: list[str]) -> str:\n"
                "        if isinstance(sources, InlineSources):\n"
                "            if sources.cached is not None:\n"
                "                return sources.cached\n"
                "        log.append('build')\n"
                "        try:\n"
                "            return 'built'\n"
                "        finally:\n"
                "            log.append('stop')\n"
            ),
        },
    )
    (finding,) = _findings(tmp_path)
    ev = OwnTypeTestDetector().evaluate_recipe_for_finding(finding, _snapshot(tmp_path))
    assert ev.executable_recipe is not None, ev.rejection_reason
    _apply(tmp_path, ev.executable_recipe)

    after = (tmp_path / "pkg" / "session.py").read_text()
    assert "return sources.answers(log)" in after
    ns: dict[str, object] = {}
    exec(after, ns)
    log: list[str] = []
    assert ns["Session"].answers(ns["InlineSources"]("hit"), log) == "hit"  # type: ignore[attr-defined]
    assert log == []
    assert ns["Session"].answers(ns["FileSources"](), log) == "built"  # type: ignore[attr-defined]
    assert log == ["build", "stop"]
    assert _findings(tmp_path) == []


def test_reuses_existing_matching_family_method_without_owner_pick(
    tmp_path: Path,
) -> None:
    """When the base and tested classes already declare a polymorphic method whose
    C3 dispatch matches every family member's arm body identically, NRA auto-reuses
    it with zero OWNER_PICK and zero duplicate methods."""

    _write(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/context.py": (
                "from __future__ import annotations\n\n\n"
                "class SelectorContext:\n"
                "    def context_for_recipe(self, recipe: str) -> SelectorContext:\n"
                "        '''Return the context used for a recipe.'''\n"
                "        return self\n\n\n"
                "class SourceSnapshot(SelectorContext):\n"
                "    def recipe_derivation_context(self, recipe: str) -> SelectorContext:\n"
                "        return self\n\n"
                "    def context_for_recipe(self, recipe: str) -> SelectorContext:\n"
                "        return self.recipe_derivation_context(recipe)\n\n\n"
                "class OtherContext(SelectorContext):\n"
                "    pass\n"
            ),
            "pkg/consumer.py": (
                "from __future__ import annotations\n\n"
                "from pkg.context import SelectorContext, SourceSnapshot\n\n\n"
                "def derive_all(ctx: SelectorContext, recipes: list[str]) -> list[SelectorContext]:\n"
                "    return [\n"
                "        ctx.recipe_derivation_context(r)\n"
                "        if isinstance(ctx, SourceSnapshot)\n"
                "        else ctx\n"
                "        for r in recipes\n"
                "    ]\n"
            ),
        },
    )
    (finding,) = _findings(tmp_path)
    ev = OwnTypeTestDetector().evaluate_recipe_for_finding(finding, _snapshot(tmp_path))
    assert ev.executable_recipe is not None, ev.rejection_reason
    _apply(tmp_path, ev.executable_recipe)

    after_context = (tmp_path / "pkg" / "context.py").read_text()
    after_consumer = (tmp_path / "pkg" / "consumer.py").read_text()
    assert after_context.count("def context_for_recipe") == 2
    assert "ctx.context_for_recipe(r)" in after_consumer
    assert "SourceSnapshot" not in after_consumer
    assert _findings(tmp_path) == []


def test_does_not_reuse_existing_method_when_subclass_override_diverges(
    tmp_path: Path,
) -> None:
    """An existing base method is NOT reused if any family subclass overrides it
    with a body that disagrees with the consumer's type test."""

    _write(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/family.py": (
                "from __future__ import annotations\n\n\n"
                "class Node:\n"
                "    def label(self) -> str:\n"
                "        return 'default'\n\n\n"
                "class SpecialNode(Node):\n"
                "    def label(self) -> str:\n"
                "        return 'special'\n\n\n"
                "class DivergentNode(Node):\n"
                "    def label(self) -> str:\n"
                "        return 'divergent'\n\n\n"
                "def format_node(node: Node) -> str:\n"
                "    tag = 'special' if isinstance(node, SpecialNode) else 'default'\n"
                "    return f'[{tag}]'\n"
            ),
        },
    )
    (finding,) = _findings(tmp_path)
    ev = OwnTypeTestDetector().evaluate_recipe_for_finding(finding, _snapshot(tmp_path))
    assert ev.recipe is None
    assert NeededInput.OWNER_PICK in ev.needs


def test_push_type_test_dispatch_prefix_guarded_and_returning(tmp_path: Path) -> None:
    """`if PREFIX and isinstance(x, Sub) [and SUFFIX]: return ...` with a trivial pure
    fallback return preserves PREFIX short-circuiting and pushes onto the family."""

    _write(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/cache.py": (
                "from __future__ import annotations\n\n\n"
                "class Entry:\n"
                "    pass\n\n\n"
                "class LiveEntry(Entry):\n"
                "    def __init__(self, value: str, ready: bool = True) -> None:\n"
                "        self.value = value\n"
                "        self.ready = ready\n\n\n"
                "class StaleEntry(Entry):\n"
                "    pass\n\n\n"
                "def lookup_tail(entry: Entry, active: bool) -> str | None:\n"
                "    if active and isinstance(entry, LiveEntry):\n"
                "        return entry.value\n"
                "    return None\n\n\n"
                "def lookup_else(entry: Entry, active: bool, default: str) -> str:\n"
                "    if active and isinstance(entry, LiveEntry) and entry.ready:\n"
                "        return entry.value\n"
                "    else:\n"
                "        return default\n"
            ),
        },
    )
    findings = _findings(tmp_path)
    assert len(findings) == 2
    by_sym = {f.primary_evidence.symbol: f for f in findings}
    picks = OwnerPicks(
        "picks.json",
        "",
        (
            OwnerPick(
                finding=by_sym["lookup_tail"].stable_id,
                owner="lookup_tail",
                because="Entry owns live value extraction",
                name="live_value",
                judgement="Return live entry value or None.",
            ),
            OwnerPick(
                finding=by_sym["lookup_else"].stable_id,
                owner="lookup_else",
                because="Entry owns ready value extraction",
                name="ready_value",
                judgement="Return ready live value or default.",
            ),
        ),
    )
    picked, _ = picks.applied(findings)
    snap = _snapshot(tmp_path)
    plan = codemod_plan_from_findings(picked, selector_context=snap)
    assert plan.report.candidate_count == 2
    sim = plan.document.simulate(snap)
    assert sim.is_clean
    sim.apply()

    after = (tmp_path / "pkg" / "cache.py").read_text()
    assert "if active:\n        return entry.live_value()\n    return None" in after
    assert "if active:\n        return entry.ready_value(default)\n    return default" in after
    ns: dict[str, object] = {}
    exec(after, ns)
    live = ns["LiveEntry"]("ok", True)  # type: ignore[operator]
    unready = ns["LiveEntry"]("no", False)  # type: ignore[operator]
    stale = ns["StaleEntry"]()  # type: ignore[operator]
    assert ns["lookup_tail"](live, True) == "ok"  # type: ignore[operator]
    assert ns["lookup_tail"](live, False) is None  # type: ignore[operator]
    assert ns["lookup_tail"](stale, True) is None  # type: ignore[operator]
    assert ns["lookup_else"](live, True, "fb") == "ok"  # type: ignore[operator]
    assert ns["lookup_else"](unready, True, "fb") == "fb"  # type: ignore[operator]
    assert ns["lookup_else"](live, False, "fb") == "fb"  # type: ignore[operator]
    assert ns["lookup_else"](stale, True, "fb") == "fb"  # type: ignore[operator]
    assert _findings(tmp_path) == []


def test_push_type_test_dispatch_assigning_statement_and_prefix_guarded(
    tmp_path: Path,
) -> None:
    """Single-target definite-assign, conditional rebind, subject self-rebind,
    prefix-guarded assign, and AugAssign promote to `target = x.method(...)`,
    while multi-local escapes remain refused."""

    _write(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/assigning.py": (
                "from __future__ import annotations\n\n\n"
                "class Kind:\n"
                "    pass\n\n\n"
                "class SpecialKind(Kind):\n"
                "    def __init__(self, label: str, bonus: int = 2) -> None:\n"
                "        self.label = label\n"
                "        self.bonus = bonus\n\n\n"
                "class PlainKind(Kind):\n"
                "    pass\n\n\n"
                "def definite_assign(kind: Kind) -> str:\n"
                "    if isinstance(kind, SpecialKind):\n"
                "        tag = kind.label\n"
                "    else:\n"
                "        tag = 'plain'\n"
                "    return f'[{tag}]'\n\n\n"
                "def conditional_rebind(kind: Kind, upgrade: bool) -> Kind:\n"
                "    effective = kind\n"
                "    if isinstance(kind, SpecialKind) and upgrade:\n"
                "        effective = PlainKind()\n"
                "    return effective\n\n\n"
                "def subject_rebind(kind: Kind) -> Kind:\n"
                "    if isinstance(kind, SpecialKind):\n"
                "        kind = PlainKind()\n"
                "    return kind\n\n\n"
                "def prefix_assign(kind: Kind, enabled: bool) -> str:\n"
                "    tag = 'init'\n"
                "    if enabled and isinstance(kind, SpecialKind):\n"
                "        tag = kind.label\n"
                "    return tag\n\n\n"
                "def aug_assign(kind: Kind, total: int) -> int:\n"
                "    if isinstance(kind, SpecialKind):\n"
                "        total += kind.bonus\n"
                "    return total\n\n\n"
                "def two_escapes(kind: Kind) -> tuple[str, int]:\n"
                "    a = 'base'\n"
                "    b = 0\n"
                "    if isinstance(kind, SpecialKind):\n"
                "        a = kind.label\n"
                "        b = kind.bonus\n"
                "    return a, b\n"
            ),
        },
    )
    findings = _findings(tmp_path)
    by_sym = {f.primary_evidence.symbol: f for f in findings}
    assert set(by_sym) == {
        "definite_assign",
        "conditional_rebind",
        "subject_rebind",
        "prefix_assign",
        "aug_assign",
        "two_escapes",
    }
    snap = _snapshot(tmp_path)
    ev_two = OwnTypeTestDetector().evaluate_recipe_for_finding(by_sym["two_escapes"], snap)
    assert ev_two.recipe is None
    assert ev_two.needs == (NeededInput.OWNER_PICK,)

    picks = OwnerPicks(
        "picks.json",
        "",
        (
            OwnerPick(
                finding=by_sym["definite_assign"].stable_id,
                owner="definite_assign",
                because="Kind owns tag selection",
                name="tag_name",
                judgement="Tag string for this kind.",
            ),
            OwnerPick(
                finding=by_sym["conditional_rebind"].stable_id,
                owner="conditional_rebind",
                because="Kind owns effective upgrade",
                name="effective_kind",
                judgement="Upgraded kind when enabled.",
            ),
            OwnerPick(
                finding=by_sym["subject_rebind"].stable_id,
                owner="subject_rebind",
                because="Kind owns normalization",
                name="normalized_kind",
                judgement="Normalized kind instance.",
            ),
            OwnerPick(
                finding=by_sym["prefix_assign"].stable_id,
                owner="prefix_assign",
                because="Kind owns override tag",
                name="override_tag",
                judgement="Override tag when enabled.",
            ),
            OwnerPick(
                finding=by_sym["aug_assign"].stable_id,
                owner="aug_assign",
                because="Kind owns total contribution",
                name="add_bonus",
                judgement="Accumulate kind bonus into total.",
            ),
            OwnerPick(
                finding=by_sym["two_escapes"].stable_id,
                owner="two_escapes",
                because="Kind owns resolving label and bonus pair",
                name="label_and_bonus",
                judgement="Return updated (label, bonus) pair for this kind.",
            ),
        ),
    )
    pushable = [
        by_sym[name]
        for name in (
            "definite_assign",
            "conditional_rebind",
            "subject_rebind",
            "prefix_assign",
            "aug_assign",
            "two_escapes",
        )
    ]
    picked, _ = picks.applied(pushable)
    plan = codemod_plan_from_findings(picked, selector_context=snap)
    assert plan.report.candidate_count == 6
    sim = plan.document.simulate(snap)
    assert sim.is_clean
    sim.apply()

    after = (tmp_path / "pkg" / "assigning.py").read_text()
    assert "tag = kind.tag_name()" in after
    assert "effective = kind.effective_kind(upgrade, effective)" in after
    assert "kind = kind.normalized_kind()" in after
    assert "if enabled:\n        tag = kind.override_tag(tag)" in after
    assert "total = kind.add_bonus(total)" in after
    assert "a, b = kind.label_and_bonus(a, b)" in after
    ns: dict[str, object] = {}
    exec(after, ns)
    sp = ns["SpecialKind"]("hi", 5)  # type: ignore[operator]
    pl = ns["PlainKind"]()  # type: ignore[operator]
    assert ns["definite_assign"](sp) == "[hi]"  # type: ignore[operator]
    assert ns["definite_assign"](pl) == "[plain]"  # type: ignore[operator]
    assert isinstance(ns["conditional_rebind"](sp, True), ns["PlainKind"])  # type: ignore[arg-type,operator]
    assert ns["conditional_rebind"](sp, False) is sp  # type: ignore[operator]
    assert ns["conditional_rebind"](pl, True) is pl  # type: ignore[operator]
    assert isinstance(ns["subject_rebind"](sp), ns["PlainKind"])  # type: ignore[arg-type,operator]
    assert ns["subject_rebind"](pl) is pl  # type: ignore[operator]
    assert ns["prefix_assign"](sp, True) == "hi"  # type: ignore[operator]
    assert ns["prefix_assign"](sp, False) == "init"  # type: ignore[operator]
    assert ns["prefix_assign"](pl, True) == "init"  # type: ignore[operator]
    assert ns["aug_assign"](sp, 10) == 15  # type: ignore[operator]
    assert ns["aug_assign"](pl, 10) == 10  # type: ignore[operator]
    assert ns["two_escapes"](sp) == ("hi", 5)  # type: ignore[operator]
    assert ns["two_escapes"](pl) == ("base", 0)  # type: ignore[operator]
    assert _findings(tmp_path) == []


def test_push_type_test_dispatch_multi_test_boolop(tmp_path: Path) -> None:
    """Multi-arm `BoolOp` chains (`A or (B and C)`, `not A or B`, `A and not B`)
    collapse all same-subject tests into one polymorphic predicate dispatch."""

    _write(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/moves.py": (
                "from __future__ import annotations\n\n\n"
                "class Move:\n"
                "    pass\n\n\n"
                "class ExtractMixin(Move):\n"
                "    pass\n\n\n"
                "class ComposeExisting(Move):\n"
                "    pass\n\n\n"
                "class OtherMove(Move):\n"
                "    pass\n\n\n"
                "class Decl:\n"
                "    pass\n\n\n"
                "class AnswerFree(Decl):\n"
                "    pass\n\n\n"
                "class AnswerDecl(Decl):\n"
                "    pass\n\n\n"
                "class MixedDecl(AnswerDecl, AnswerFree):\n"
                "    pass\n\n\n"
                "class PlainDecl(Decl):\n"
                "    pass\n\n\n"
                "class Node:\n"
                "    pass\n\n\n"
                "class BranchNode(Node):\n"
                "    pass\n\n\n"
                "class ExcludedBranch(BranchNode):\n"
                "    pass\n\n\n"
                "def allows_move(move: type[Move], has_conflict: bool) -> bool:\n"
                "    return move is ExtractMixin or (move is ComposeExisting and not has_conflict)\n\n\n"
                "def contributes_to(owner: type[Decl]) -> bool:\n"
                "    return not issubclass(owner, AnswerFree) or issubclass(owner, AnswerDecl)\n\n\n"
                "def included_branch(node: Node) -> bool:\n"
                "    return isinstance(node, BranchNode) and not isinstance(node, ExcludedBranch)\n"
            ),
        },
    )
    findings = _findings(tmp_path)
    assert len(findings) == 3
    snap = _snapshot(tmp_path)
    plan = codemod_plan_from_findings(findings, selector_context=snap)
    assert plan.report.candidate_count == 3
    sim = plan.document.simulate(snap)
    assert sim.is_clean
    sim.apply()

    after = (tmp_path / "pkg" / "moves.py").read_text()
    assert "return move.allows_move(has_conflict)" in after
    assert "return owner.contributes_to()" in after
    assert "return node.included_branch()" in after
    ns: dict[str, object] = {}
    exec(after, ns)
    assert ns["allows_move"](ns["ExtractMixin"], True) is True  # type: ignore[operator]
    assert ns["allows_move"](ns["ComposeExisting"], False) is True  # type: ignore[operator]
    assert ns["allows_move"](ns["ComposeExisting"], True) is False  # type: ignore[operator]
    assert ns["allows_move"](ns["OtherMove"], False) is False  # type: ignore[operator]
    assert ns["contributes_to"](ns["PlainDecl"]) is True  # type: ignore[operator]
    assert ns["contributes_to"](ns["AnswerFree"]) is False  # type: ignore[operator]
    assert ns["contributes_to"](ns["AnswerDecl"]) is True  # type: ignore[operator]
    assert ns["contributes_to"](ns["MixedDecl"]) is True  # type: ignore[operator]
    assert ns["included_branch"](ns["Node"]()) is False  # type: ignore[operator]
    assert ns["included_branch"](ns["BranchNode"]()) is True  # type: ignore[operator]
    assert ns["included_branch"](ns["ExcludedBranch"]()) is False  # type: ignore[operator]
    assert _findings(tmp_path) == []


def test_push_type_test_dispatch_absorbs_trailing_boolean_return(tmp_path: Path) -> None:
    """`if x is A: return E1; return x is B and E2` absorbs the trailing same-subject
    boolean return into one whole-function dispatch executable without OWNER_PICK."""

    _write(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/plain.py": (
                "from __future__ import annotations\n\n\n"
                "class Move:\n"
                "    pass\n\n\n"
                "class ExtractMixin(Move):\n"
                "    pass\n\n\n"
                "class ComposeExisting(Move):\n"
                "    pass\n\n\n"
                "class OtherMove(Move):\n"
                "    pass\n\n\n"
                "def is_plain(move: type[Move], owner: str | None) -> bool:\n"
                "    if move is ExtractMixin:\n"
                "        return True\n"
                "    return move is ComposeExisting and owner is not None\n"
            ),
        },
    )
    (finding,) = _findings(tmp_path)
    ev = OwnTypeTestDetector().evaluate_recipe_for_finding(finding, _snapshot(tmp_path))
    assert ev.executable_recipe is not None, ev.rejection_reason
    _apply(tmp_path, ev.executable_recipe)

    after = (tmp_path / "pkg" / "plain.py").read_text()
    assert "return move.is_plain(owner)" in after
    ns: dict[str, object] = {}
    exec(after, ns)
    assert ns["is_plain"](ns["ExtractMixin"], None) is True  # type: ignore[operator]
    assert ns["is_plain"](ns["ComposeExisting"], "ok") is True  # type: ignore[operator]
    assert ns["is_plain"](ns["ComposeExisting"], None) is False  # type: ignore[operator]
    assert ns["is_plain"](ns["OtherMove"], "ok") is False  # type: ignore[operator]
    assert _findings(tmp_path) == []


def test_split_base_method_in_place_for_instance_ternary_classmethod_and_property(
    tmp_path: Path,
) -> None:
    """Whole-method `isinstance(self, Sub)` / `issubclass(cls, Sub)` declared on `Base`
    itself splits in place with zero OWNER_PICK: `Base` keeps its signature, docstring,
    and default body while tested subclasses gain matching overrides (preserving unused
    params, defaults, `@classmethod`, and `@property`)."""

    _write(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/plans.py": (
                "from __future__ import annotations\n\n\n"
                "class HubPlan:\n"
                "    def __init__(self, label: str) -> None:\n"
                "        self.label = label\n\n"
                "    def evaluate(self, unused_ctx: object, suffix: str = '!') -> str:\n"
                "        '''Evaluate this hub plan.'''\n"
                "        if not isinstance(self, HubCut):\n"
                "            return f'stop:{self.label}{suffix}'\n"
                "        return f'cut:{self.label}:{self.target}{suffix}'\n\n"
                "    def priority(self) -> int:\n"
                "        '''Parallel synthesis priority.'''\n"
                "        return 1 if isinstance(self, HubCut) else 0\n\n"
                "    @property\n"
                "    def is_actionable(self) -> bool:\n"
                "        return isinstance(self, HubCut)\n\n"
                "    @classmethod\n"
                "    def owner_tag(cls) -> str:\n"
                "        if issubclass(cls, HubCut):\n"
                "            return 'cut-cls'\n"
                "        return 'plan-cls'\n\n\n"
                "class HubCut(HubPlan):\n"
                "    def __init__(self, label: str, target: str) -> None:\n"
                "        super().__init__(label)\n"
                "        self.target = target\n\n\n"
                "class HubSkip(HubPlan):\n"
                "    pass\n"
            ),
        },
    )
    findings = _findings(tmp_path)
    assert len(findings) == 4
    snap = _snapshot(tmp_path)
    plan = codemod_plan_from_findings(findings, selector_context=snap)
    assert plan.report.candidate_count == 4
    sim = plan.document.simulate(snap)
    assert sim.is_clean
    sim.apply()

    after = (tmp_path / "pkg" / "plans.py").read_text()
    assert "isinstance(" not in after
    assert "issubclass(" not in after
    assert "return 0" in after
    assert "return 1" in after
    assert "return False" in after
    assert "return True" in after
    ns: dict[str, object] = {}
    exec(after, ns)
    cut = ns["HubCut"]("h", "dest")  # type: ignore[operator]
    skip = ns["HubSkip"]("s")  # type: ignore[operator]
    assert cut.evaluate(None) == "cut:h:dest!"  # type: ignore[attr-defined]
    assert cut.evaluate(None, suffix="?") == "cut:h:dest?"  # type: ignore[attr-defined]
    assert skip.evaluate(None) == "stop:s!"  # type: ignore[attr-defined]
    assert cut.priority() == 1  # type: ignore[attr-defined]
    assert skip.priority() == 0  # type: ignore[attr-defined]
    assert cut.is_actionable is True  # type: ignore[attr-defined]
    assert skip.is_actionable is False  # type: ignore[attr-defined]
    assert ns["HubCut"].owner_tag() == "cut-cls"  # type: ignore[attr-defined]
    assert ns["HubSkip"].owner_tag() == "plan-cls"  # type: ignore[attr-defined]
    assert ns["HubPlan"].owner_tag() == "plan-cls"  # type: ignore[attr-defined]
    assert _findings(tmp_path) == []


def test_split_base_method_in_place_allows_disjoint_sibling_override_and_refuses_arm_descendant(
    tmp_path: Path,
) -> None:
    """In-place base splitting preserves an existing sibling override that does not
    inherit any tested arm class (even if it calls `super()`), while refusing when
    a descendant of a tested arm class already overrides the method."""

    disjoint = tmp_path / "disjoint"
    _write(
        disjoint,
        {
            "pkg/__init__.py": "",
            "pkg/sibling.py": (
                "from __future__ import annotations\n\n\n"
                "class Base:\n"
                "    def score(self) -> int:\n"
                "        return 1 if isinstance(self, Special) else 0\n\n\n"
                "class Special(Base):\n"
                "    pass\n\n\n"
                "class Custom(Base):\n"
                "    def score(self) -> int:\n"
                "        return super().score() + 99\n"
            ),
        },
    )
    (finding,) = _findings(disjoint)
    ev = OwnTypeTestDetector().evaluate_recipe_for_finding(finding, _snapshot(disjoint))
    assert ev.executable_recipe is not None, ev.rejection_reason
    _apply(disjoint, ev.executable_recipe)
    after = (disjoint / "pkg" / "sibling.py").read_text()
    assert "isinstance(" not in after
    ns: dict[str, object] = {}
    exec(after, ns)
    assert ns["Base"]().score() == 0  # type: ignore[attr-defined,operator]
    assert ns["Special"]().score() == 1  # type: ignore[attr-defined,operator]
    assert ns["Custom"]().score() == 99  # type: ignore[attr-defined,operator]
    assert _findings(disjoint) == []

    arm_desc = tmp_path / "arm_desc"
    _write(
        arm_desc,
        {
            "pkg/__init__.py": "",
            "pkg/collide.py": (
                "from __future__ import annotations\n\n\n"
                "class Base:\n"
                "    def score(self) -> int:\n"
                "        return 1 if isinstance(self, Special) else 0\n\n\n"
                "class Special(Base):\n"
                "    pass\n\n\n"
                "class CustomSpecial(Special):\n"
                "    def score(self) -> int:\n"
                "        return 99\n"
            ),
        },
    )
    (finding_desc,) = _findings(arm_desc)
    ev_desc = OwnTypeTestDetector().evaluate_recipe_for_finding(
        finding_desc, _snapshot(arm_desc)
    )
    assert ev_desc.recipe is None
    assert "already declares `score` ahead of `Base`" in (
        ev_desc.rejection_reason or ""
    )


def test_split_base_method_in_place_with_tier2_mi_precedence_override(
    tmp_path: Path,
) -> None:
    """In-place base splitting of a `@classmethod` when an MI subclass lists `Base`
    ahead of a tested mixin (with an existing shared member preventing Tier-1 base
    reordering) emits a Tier-2 `super(Base, cls)` override without falsely flagging
    `Base` itself as shadowing the mixin."""

    _write(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/stores.py": (
                "from __future__ import annotations\n\n\n"
                "class RootFile:\n"
                "    tag = 'root'\n\n"
                "    @classmethod\n"
                "    def declaring_owner(cls) -> str:\n"
                "        if issubclass(cls, StoreLockFile):\n"
                "            return f'lock:{cls.__name__}'\n"
                "        return f'root:{cls.__name__}'\n\n\n"
                "class StoreLockFile:\n"
                "    tag = 'lock'\n\n\n"
                "class LockedFile(RootFile, StoreLockFile):\n"
                "    pass\n\n\n"
                "class ContextStore(LockedFile):\n"
                "    pass\n\n\n"
                "class PlainFile(RootFile):\n"
                "    pass\n"
            ),
        },
    )
    (finding,) = _findings(tmp_path)
    ev = OwnTypeTestDetector().evaluate_recipe_for_finding(finding, _snapshot(tmp_path))
    assert ev.executable_recipe is not None, ev.rejection_reason
    _apply(tmp_path, ev.executable_recipe)

    after = (tmp_path / "pkg" / "stores.py").read_text()
    assert "issubclass(" not in after
    assert "super(RootFile, cls).declaring_owner()" in after
    ns: dict[str, object] = {}
    exec(after, ns)
    # Existing `tag` lookup order is preserved (RootFile still wins over StoreLockFile).
    assert ns["LockedFile"].tag == "root"  # type: ignore[attr-defined]
    assert ns["ContextStore"].tag == "root"  # type: ignore[attr-defined]
    assert ns["PlainFile"].declaring_owner() == "root:PlainFile"  # type: ignore[attr-defined]
    assert ns["LockedFile"].declaring_owner() == "lock:LockedFile"  # type: ignore[attr-defined]
    assert ns["ContextStore"].declaring_owner() == "lock:ContextStore"  # type: ignore[attr-defined]
    assert _findings(tmp_path) == []


def test_widened_in_membership_issubclass_type_impure_subject_elif_void_and_boolop(
    tmp_path: Path,
) -> None:
    """Widened OwnTypeTest dispatch shapes: `cls in (A, B)`, `issubclass(type(x), Sub)`,
    single-evaluation `Call`/`Subscript` subjects (refusing repeated calls), non-type-test
    `elif` as `default_body`, consecutive exact void `if`s, and inline `BoolOp` suffix
    predicate inside an unpushable loop `if`."""

    _write(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/shapes.py": (
                "from __future__ import annotations\n"
                "from dataclasses import dataclass\n\n\n"
                "@dataclass(frozen=True)\n"
                "class Base:\n"
                "    tag: str\n\n\n"
                "class SubA(Base):\n"
                "    pass\n\n\n"
                "class SubASub(SubA):\n"
                "    pass\n\n\n"
                "class SubB(Base):\n"
                "    pass\n\n\n"
                "class SubC(Base):\n"
                "    pass\n\n\n"
                "CALLS: list[str] = []\n\n\n"
                "def fetch(key: str) -> Base:\n"
                "    CALLS.append(key)\n"
                "    if key == 'a':\n"
                "        return SubA('a')\n"
                "    if key == 'b':\n"
                "        return SubB('b')\n"
                "    return Base(key)\n\n\n"
                "def kind_label(cls: type[Base]) -> str:\n"
                "    return 'bc' if cls in (SubB, SubC) else 'other'\n\n\n"
                "def exact_with_subclass_refused(cls: type[Base]) -> str:\n"
                "    return 'ab' if cls in (SubA, SubB) else 'other'\n\n\n"
                "def is_sub_a_via_type(item: Base) -> bool:\n"
                "    return issubclass(type(item), SubA)\n\n\n"
                "def fetched_is_sub_a(key: str) -> bool:\n"
                "    return isinstance(fetch(key), SubA)\n\n\n"
                "def first_cls_is_sub_b(classes: tuple[type[Base], ...]) -> bool:\n"
                "    return issubclass(classes[0], SubB)\n\n\n"
                "def repeated_call_refused(key: str) -> str:\n"
                "    if isinstance(fetch(key), SubA):\n"
                "        return fetch(key).tag\n"
                "    return 'none'\n\n\n"
                "def elif_default(item: Base, fallback: bool) -> str:\n"
                "    if isinstance(item, SubA):\n"
                "        return f'a:{item.tag}'\n"
                "    elif fallback:\n"
                "        return 'fallback'\n"
                "    else:\n"
                "        return 'plain'\n\n\n"
                "def record_exact(cls: type[Base], out: list[str]) -> None:\n"
                "    if cls is SubB:\n"
                "        out.append('B')\n"
                "    if cls is SubC:\n"
                "        out.append('C')\n\n\n"
                "def filter_special_tags(\n"
                "    items: list[Base], allowed: set[str], ready: bool | None\n"
                ") -> list[str]:\n"
                "    kept: list[str] = []\n"
                "    for item in items:\n"
                "        if (\n"
                "            ready is not None\n"
                "            and type(item) is SubB\n"
                "            and item.tag in allowed\n"
                "        ):\n"
                "            kept.append(item.tag)\n"
                "            continue\n"
                "        if item.tag == 'stop':\n"
                "            break\n"
                "    return kept\n"
            ),
        },
    )
    findings = _findings(tmp_path)
    snap = _snapshot(tmp_path)
    by_fn = {f.primary_evidence.symbol: f for f in findings}
    assert set(by_fn) == {
        "kind_label",
        "exact_with_subclass_refused",
        "is_sub_a_via_type",
        "fetched_is_sub_a",
        "first_cls_is_sub_b",
        "repeated_call_refused",
        "elif_default",
        "record_exact",
        "filter_special_tags",
    }

    # Impure Call subject referenced again in the arm body MUST stay refused.
    rep_ev = OwnTypeTestDetector().evaluate_recipe_for_finding(
        by_fn["repeated_call_refused"], snap
    )
    assert rep_ev.recipe is None
    assert "not a pushable dispatch shape" in (rep_ev.rejection_reason or "")

    # Exact `in (SubA, SubB)` when `SubA` has a subclass MUST stay refused.
    exact_sub_ev = OwnTypeTestDetector().evaluate_recipe_for_finding(
        by_fn["exact_with_subclass_refused"], snap
    )
    assert exact_sub_ev.recipe is None
    assert "disagrees with the original type-test branch order" in (
        exact_sub_ev.rejection_reason or ""
    )

    # Whole-function shapes execute directly; embedded BoolOp suffix requests OWNER_PICK.
    picks = OwnerPicks(
        "picks.json",
        "",
        (
            OwnerPick(
                finding=by_fn["filter_special_tags"].stable_id,
                owner="filter_special_tags",
                because="Base owns exact SubB allowed-tag matching",
                name="matches_allowed_tag",
                judgement="True when this is an exact SubB whose tag is in allowed.",
            ),
        ),
    )
    picked, report = picks.applied(
        tuple(
            f
            for sym, f in by_fn.items()
            if sym not in {"repeated_call_refused", "exact_with_subclass_refused"}
        )
    )
    assert not report.unmatched
    plan = codemod_plan_from_findings(picked, selector_context=snap)
    assert plan.report.candidate_count == 7, plan.report
    sim = plan.document.simulate(snap)
    assert sim.is_clean, sim.preflight_report
    sim.apply()

    after = (tmp_path / "pkg" / "shapes.py").read_text()
    assert "cls.kind_label()" in after
    assert "item.is_sub_a_via_type()" in after
    assert "fetch(key).fetched_is_sub_a()" in after
    assert "classes[0].first_cls_is_sub_b()" in after
    assert "item.elif_default(fallback)" in after
    assert "cls.record_exact(out)" in after
    assert "and item.matches_allowed_tag(allowed)" in after

    ns: dict[str, object] = {}
    exec(compile(after, str(tmp_path / "pkg/shapes.py"), "exec"), ns)
    Base, SubA, SubASub, SubB, SubC = (
        ns["Base"],
        ns["SubA"],
        ns["SubASub"],
        ns["SubB"],
        ns["SubC"],
    )
    assert ns["kind_label"](SubB) == "bc"  # type: ignore[operator]
    assert ns["kind_label"](SubC) == "bc"  # type: ignore[operator]
    assert ns["kind_label"](SubA) == "other"  # type: ignore[operator]
    assert ns["kind_label"](Base) == "other"  # type: ignore[operator]

    assert ns["is_sub_a_via_type"](SubA("x")) is True  # type: ignore[operator]
    assert ns["is_sub_a_via_type"](SubASub("x")) is True  # type: ignore[operator]
    assert ns["is_sub_a_via_type"](SubB("x")) is False  # type: ignore[operator]

    calls: list[str] = ns["CALLS"]  # type: ignore[assignment]
    assert ns["fetched_is_sub_a"]("a") is True  # type: ignore[operator]
    assert ns["fetched_is_sub_a"]("b") is False  # type: ignore[operator]
    assert calls == ["a", "b"]

    assert ns["first_cls_is_sub_b"]((SubB, SubA)) is True  # type: ignore[operator]
    assert ns["first_cls_is_sub_b"]((SubA, SubB)) is False  # type: ignore[operator]

    assert ns["elif_default"](SubA("hi"), False) == "a:hi"  # type: ignore[operator]
    assert ns["elif_default"](SubB("hi"), True) == "fallback"  # type: ignore[operator]
    assert ns["elif_default"](SubB("hi"), False) == "plain"  # type: ignore[operator]

    recorded: list[str] = []
    ns["record_exact"](SubB, recorded)  # type: ignore[operator]
    ns["record_exact"](SubA, recorded)  # type: ignore[operator]
    ns["record_exact"](SubC, recorded)  # type: ignore[operator]
    ns["record_exact"](Base, recorded)  # type: ignore[operator]
    assert recorded == ["B", "C"]

    assert ns["filter_special_tags"](  # type: ignore[operator]
        [SubB("ok"), SubA("ok"), SubC("ok"), SubB("ok"), SubB("stop"), SubB("ok")],
        {"ok"},
        True,
    ) == ["ok", "ok"]
    assert ns["filter_special_tags"](  # type: ignore[operator]
        [SubB("ok"), SubA("stop"), SubB("ok")],
        {"ok"},
        True,
    ) == ["ok"]
    assert ns["filter_special_tags"]([SubB("ok")], {"ok"}, None) == []  # type: ignore[operator]


def test_own_type_test_widened_shapes_loop_returns_and_same_line_disambiguation(
    tmp_path: Path,
) -> None:
    """Exercise same-subject `or`, `with`-terminated tail, same-line multi-test
    disambiguation, enclosing-block trivial fallback return, and proved loop
    early-return sites (both `bool` and proved non-`None`) end-to-end."""

    src = """\
from __future__ import annotations

from contextlib import nullcontext


class Item:
    def __init__(self, tag: str) -> None:
        self.tag = tag


class SubA(Item):
    def maybe_none(self) -> str | None:
        return None if self.tag == "empty" else self.tag


class SubB(Item):
    pass


class SubC(Item):
    pass


class Inner:
    pass


class InnerHit(Inner):
    def __init__(self, value: int) -> None:
        self.value = value


class Box:
    pass


class FullBox(Box):
    def __init__(self, inner: Inner) -> None:
        self.inner = inner


def zone_weight(zone: type[Item]) -> float:
    if zone is SubA or zone is SubB:
        return 0.0
    return 1.0


def with_tail_tag(item: Item, skip: bool) -> str | None:
    if skip or not isinstance(item, SubA):
        return None
    with nullcontext():
        return item.tag


def nested_fallback_tag(item: Item, enabled: bool) -> str | None:
    if enabled:
        if isinstance(item, SubA):
            return item.tag
    return None


def same_line_inner_hit(box: Box) -> int | None:
    if isinstance(box, FullBox) and isinstance(box.inner, InnerHit):
        return box.inner.value
    return None


def has_winner(items: list[Item]) -> bool:
    for item in items:
        if not isinstance(item, SubA):
            continue
        if item.tag == "skip":
            continue
        if item.tag == "win":
            return True
    return False


def first_hit_tuple(items: list[Item]) -> tuple[str, ...]:
    for item in items:
        if not isinstance(item, SubA):
            continue
        if item.tag == "hit":
            return (item.tag,)
        if item.tag == "empty_hit":
            return ()
    return ("none",)


def unsafe_maybe_none_loop(items: list[Item]) -> str | None:
    for item in items:
        if isinstance(item, SubA):
            return item.maybe_none()
    return "fallback"
"""
    _write(tmp_path, {"pkg/__init__.py": "", "pkg/widened.py": src})

    modules = parse_python_modules(tmp_path)
    with ScanCache.scope():
        findings = OwnTypeTestDetector().detect(modules, DetectorConfig())
    snap = CodemodSourceSnapshot.from_modules(modules, findings)

    # Verify the potentially-None loop return stays soundly unpushable.
    unsafe_findings = [
        f
        for f in findings
        if f.evidence and f.evidence[0].symbol == "unsafe_maybe_none_loop"
    ]
    assert len(unsafe_findings) == 1
    unsafe_eval = OwnTypeTestDetector().evaluate_recipe_for_finding(
        unsafe_findings[0], snap
    )
    assert not hasattr(unsafe_eval, "executable_recipe") or unsafe_eval.executable_recipe is None

    # Apply picks for the 5 embedded sites + automatic whole-function `zone_weight`.
    # For `same_line_inner_hit`, target the SECOND test (`InnerHit` on `box.inner`).
    target_findings = [
        f
        for f in findings
        if f.evidence
        and (
            f.evidence[0].symbol
            in (
                "zone_weight",
                "with_tail_tag",
                "nested_fallback_tag",
                "has_winner",
                "first_hit_tuple",
            )
            or (
                f.evidence[0].symbol == "same_line_inner_hit"
                and any(
                    sym.endswith(".InnerHit")
                    for sym in getattr(f.metrics, "tested_symbols", ())
                )
            )
        )
    ]
    assert len(target_findings) == 6

    by_key = {
        f.evidence[0].symbol: f for f in target_findings if f.evidence
    }
    picks = OwnerPicks(
        "picks.json",
        "",
        (
            OwnerPick(
                finding=by_key["with_tail_tag"].stable_id,
                owner="with_tail_tag",
                because="Item owns context-wrapped tag reading.",
                name="tag_in_context",
                judgement="Return the item tag inside the context.",
            ),
            OwnerPick(
                finding=by_key["nested_fallback_tag"].stable_id,
                owner="nested_fallback_tag",
                because="Item owns nested fallback tag reading.",
                name="nested_tag",
                judgement="Return the item tag when enabled.",
            ),
            OwnerPick(
                finding=by_key["same_line_inner_hit"].stable_id,
                owner="same_line_inner_hit",
                because="Inner owns reading its hit value.",
                name="inner_hit_value",
                judgement="Return the inner hit value when present.",
            ),
            OwnerPick(
                finding=by_key["has_winner"].stable_id,
                owner="has_winner",
                because="Item owns the loop win predicate.",
                name="is_winner_item",
                judgement="Whether this item satisfies the win condition.",
            ),
            OwnerPick(
                finding=by_key["first_hit_tuple"].stable_id,
                owner="first_hit_tuple",
                because="Item owns loop hit tuple extraction.",
                name="hit_tuple_or_none",
                judgement="Return the matched tag tuple or None to continue.",
            ),
        ),
    )
    picked, report = picks.applied(tuple(target_findings))
    assert not report.unmatched
    plan = codemod_plan_from_findings(picked, selector_context=snap)
    assert plan.report.candidate_count == 6, plan.report
    sim = plan.document.simulate(snap)
    assert sim.is_clean, sim.preflight_report
    sim.apply()

    after = (tmp_path / "pkg" / "widened.py").read_text()
    assert "return zone.zone_weight()" in after
    assert "return item.tag_in_context()" in after
    assert "return item.nested_tag()" in after
    assert "return box.inner.inner_hit_value()" in after
    assert "if item.is_winner_item():" in after
    assert "if (_found := item.hit_tuple_or_none()) is not None:" in after

    before_ns: dict[str, object] = {}
    after_ns: dict[str, object] = {}
    exec(compile(src, str(tmp_path / "pkg/widened.py"), "exec"), before_ns)
    exec(compile(after, str(tmp_path / "pkg/widened.py"), "exec"), after_ns)

    def probe(ns: dict[str, object]) -> tuple[object, ...]:
        SubA = ns["SubA"]
        SubB = ns["SubB"]
        SubC = ns["SubC"]
        Inner = ns["Inner"]
        InnerHit = ns["InnerHit"]
        Box = ns["Box"]
        FullBox = ns["FullBox"]
        return (
            ns["zone_weight"](SubA),  # type: ignore[operator]
            ns["zone_weight"](SubB),  # type: ignore[operator]
            ns["zone_weight"](SubC),  # type: ignore[operator]
            ns["with_tail_tag"](SubA("ok"), False),  # type: ignore[operator]
            ns["with_tail_tag"](SubA("ok"), True),  # type: ignore[operator]
            ns["with_tail_tag"](SubB("ok"), False),  # type: ignore[operator]
            ns["nested_fallback_tag"](SubA("ok"), True),  # type: ignore[operator]
            ns["nested_fallback_tag"](SubA("ok"), False),  # type: ignore[operator]
            ns["nested_fallback_tag"](SubB("ok"), True),  # type: ignore[operator]
            ns["same_line_inner_hit"](FullBox(InnerHit(7))),  # type: ignore[operator]
            ns["same_line_inner_hit"](FullBox(Inner())),  # type: ignore[operator]
            ns["same_line_inner_hit"](Box()),  # type: ignore[operator]
            ns["has_winner"]([SubB("win"), SubA("skip"), SubA("win")]),  # type: ignore[operator]
            ns["has_winner"]([SubB("win"), SubA("skip")]),  # type: ignore[operator]
            ns["first_hit_tuple"]([SubB("hit"), SubA("other"), SubA("hit")]),  # type: ignore[operator]
            ns["first_hit_tuple"]([SubB("hit"), SubA("empty_hit"), SubA("hit")]),  # type: ignore[operator]
            ns["first_hit_tuple"]([SubB("hit"), SubA("other")]),  # type: ignore[operator]
        )

    assert probe(after_ns) == probe(before_ns)


def test_reaching_bound_once_pushes_first_sequential_for_loop_and_refuses_second(
    tmp_path: Path,
) -> None:
    src = (
        "class Band:\n"
        "    label = 'base'\n\n\n"
        "class EarlyBand(Band):\n"
        "    label = 'early'\n\n\n"
        "class LateBand(Band):\n"
        "    label = 'late'\n\n\n"
        "class Other:\n"
        "    pass\n\n\n"
        "def curate(bands: tuple[type[Band], ...], others: tuple[type[Other], ...]) -> list[str]:\n"
        "    out: list[str] = []\n"
        "    for band in bands:\n"
        "        if band is EarlyBand:\n"
        "            out.append('first:' + band.label)\n"
        "        else:\n"
        "            out.append('rest:' + band.label)\n"
        "    for band in others:\n"
        "        out.append(band.__name__)\n"
        "    return out\n\n\n"
        "def second_loop_refused(others: tuple[type[Other], ...], bands: tuple[type[Band], ...]) -> list[str]:\n"
        "    out: list[str] = []\n"
        "    for band in others:\n"
        "        out.append(band.__name__)\n"
        "    for band in bands:\n"
        "        if band is EarlyBand:\n"
        "            out.append('first')\n"
        "        else:\n"
        "            out.append('rest')\n"
        "    return out\n"
    )
    _write(tmp_path, {"pkg/__init__.py": "", "pkg/bands.py": src})
    findings = _findings(tmp_path)
    by_fn = {f.primary_evidence.symbol: f for f in findings}
    assert set(by_fn) == {"curate", "second_loop_refused"}

    snap = _snapshot(tmp_path)
    first_eval = OwnTypeTestDetector().evaluate_recipe_for_finding(by_fn["curate"], snap)
    assert NeededInput.OWNER_PICK in first_eval.needs
    second_eval = OwnTypeTestDetector().evaluate_recipe_for_finding(
        by_fn["second_loop_refused"], snap
    )
    assert NeededInput.PROOF in second_eval.needs
    assert "bound more than once" in second_eval.rejection_reason

    picks = OwnerPicks(
        "picks.json",
        "",
        (
            OwnerPick(
                finding=by_fn["curate"].stable_id,
                owner="curate",
                because="Band owns its curation label formatting.",
                name="band_entry",
                judgement="Format the band entry label.",
            ),
        ),
    )
    (picked_finding,), report = picks.applied((by_fn["curate"],))
    assert not report.unmatched
    picked = OwnTypeTestDetector().evaluate_recipe_for_finding(picked_finding, snap)
    _apply(tmp_path, picked.executable_recipe)

    after = (tmp_path / "pkg/bands.py").read_text(encoding="utf-8")
    assert "band.band_entry(" in after
    before_ns: dict[str, object] = {}
    after_ns: dict[str, object] = {}
    exec(compile(src, str(tmp_path / "pkg/bands.py"), "exec"), before_ns)
    exec(compile(after, str(tmp_path / "pkg/bands.py"), "exec"), after_ns)
    assert after_ns["curate"](  # type: ignore[operator]
        (after_ns["EarlyBand"], after_ns["LateBand"]), (after_ns["Other"],)
    ) == before_ns["curate"](  # type: ignore[operator]
        (before_ns["EarlyBand"], before_ns["LateBand"]), (before_ns["Other"],)
    )
    remaining = {f.primary_evidence.symbol for f in _findings(tmp_path)}
    assert remaining == {"second_loop_refused"}


def test_closed_multi_root_scanned_union_pushes_whole_and_embedded_and_guards_uncovered(
    tmp_path: Path,
) -> None:
    src = (
        "class Message:\n"
        "    def __init__(self, text: str) -> None:\n"
        "        self.text = text\n\n\n"
        "class Assistant(Message):\n"
        "    pass\n\n\n"
        "class Barrier:\n"
        "    def __init__(self, reason: str) -> None:\n"
        "        self.reason = reason\n\n\n"
        "class SubBarrier(Barrier):\n"
        "    pass\n\n\n"
        "class Common:\n"
        "    def __init__(self, value: int) -> None:\n"
        "        self.value = value\n\n\n"
        "class BranchA(Common):\n"
        "    pass\n\n\n"
        "class BranchB(Common):\n"
        "    pass\n\n\n"
        "class Sentinel:\n"
        "    pass\n\n\n"
        "class Ghost:\n"
        "    pass\n\n\n"
        "Entry = Message | Barrier\n\n\n"
        "def format_entry(entry: Entry, prefix: str) -> str:\n"
        "    if isinstance(entry, Barrier):\n"
        "        return f'{prefix}:barrier:{entry.reason}'\n"
        "    return f'{prefix}:msg:{entry.text}'\n\n\n"
        "def unwrap_or_zero(item: BranchA | BranchB | Sentinel, scale: int) -> int:\n"
        "    if isinstance(item, Sentinel):\n"
        "        return 0\n"
        "    return item.value * scale\n\n\n"
        "def embedded_entry(entry: Entry, flag: bool) -> str:\n"
        "    if not flag:\n"
        "        return 'off'\n"
        "    if isinstance(entry, Barrier):\n"
        "        return f'B:{entry.reason}'\n"
        "    return f'M:{entry.text}'\n\n\n"
        "def two_uncovered_roots_refused(entry: Entry) -> str:\n"
        "    if isinstance(entry, Assistant):\n"
        "        return 'assistant'\n"
        "    return 'other'\n\n\n"
        "def exact_leaves_subclass_uncovered_refused(entry: Entry) -> str:\n"
        "    if type(entry) is Barrier:\n"
        "        return 'exact-barrier'\n"
        "    return 'other'\n\n\n"
        "def unrelated_tested_class_refused(entry: Entry) -> str:\n"
        "    if isinstance(entry, Ghost):\n"
        "        return 'ghost'\n"
        "    return 'other'\n"
    )
    _write(tmp_path, {"pkg/__init__.py": "", "pkg/unions.py": src})
    findings = _findings(tmp_path)
    by_fn = {f.primary_evidence.symbol: f for f in findings}
    assert set(by_fn) == {
        "format_entry",
        "unwrap_or_zero",
        "embedded_entry",
        "two_uncovered_roots_refused",
        "exact_leaves_subclass_uncovered_refused",
        "unrelated_tested_class_refused",
    }

    snap = _snapshot(tmp_path)
    detector = OwnTypeTestDetector()

    # Negative soundness checks: all 3 stay refused with no duplicated default method.
    for refused_name in (
        "two_uncovered_roots_refused",
        "exact_leaves_subclass_uncovered_refused",
        "unrelated_tested_class_refused",
    ):
        ev = detector.evaluate_recipe_for_finding(by_fn[refused_name], snap)
        assert NeededInput.SOURCE_CHANGE in ev.needs
        assert "share no scanned base class" in ev.rejection_reason

    # Whole-function dispatches are directly executable; embedded asks for OWNER_PICK on Message.
    assert detector.evaluate_recipe_for_finding(by_fn["format_entry"], snap).rejection_reason == ""
    assert detector.evaluate_recipe_for_finding(by_fn["unwrap_or_zero"], snap).rejection_reason == ""
    emb_ev = detector.evaluate_recipe_for_finding(by_fn["embedded_entry"], snap)
    assert NeededInput.OWNER_PICK in emb_ev.needs
    assert "`Message`" in emb_ev.rejection_reason

    picks = OwnerPicks(
        "picks.json",
        "",
        (
            OwnerPick(
                finding=by_fn["embedded_entry"].stable_id,
                owner="embedded_entry",
                because="Entry members own their formatted tag.",
                name="entry_tag",
                judgement="Format this entry's short tag.",
            ),
        ),
    )
    targets = (by_fn["format_entry"], by_fn["unwrap_or_zero"], by_fn["embedded_entry"])
    picked, report = picks.applied(targets)
    assert not report.unmatched
    plan = codemod_plan_from_findings(picked, selector_context=snap)
    assert plan.report.candidate_count == 3, plan.report
    sim = plan.document.simulate(snap)
    assert sim.is_clean, sim.preflight_report
    sim.apply()

    after = (tmp_path / "pkg/unions.py").read_text(encoding="utf-8")
    assert "return entry.format_entry(prefix)" in after
    assert "return item.unwrap_or_zero(scale)" in after
    assert "return entry.entry_tag()" in after

    before_ns: dict[str, object] = {}
    after_ns: dict[str, object] = {}
    exec(compile(src, str(tmp_path / "pkg/unions.py"), "exec"), before_ns)
    exec(compile(after, str(tmp_path / "pkg/unions.py"), "exec"), after_ns)

    def probe(ns: dict[str, object]) -> tuple[object, ...]:
        Message = ns["Message"]
        Assistant = ns["Assistant"]
        Barrier = ns["Barrier"]
        SubBarrier = ns["SubBarrier"]
        BranchA = ns["BranchA"]
        BranchB = ns["BranchB"]
        Sentinel = ns["Sentinel"]
        return (
            ns["format_entry"](Message("hi"), "p"),  # type: ignore[operator]
            ns["format_entry"](Assistant("yo"), "p"),  # type: ignore[operator]
            ns["format_entry"](Barrier("cut"), "p"),  # type: ignore[operator]
            ns["format_entry"](SubBarrier("sub"), "p"),  # type: ignore[operator]
            ns["unwrap_or_zero"](BranchA(3), 4),  # type: ignore[operator]
            ns["unwrap_or_zero"](BranchB(5), 4),  # type: ignore[operator]
            ns["unwrap_or_zero"](Sentinel(), 4),  # type: ignore[operator]
            ns["embedded_entry"](Message("hi"), False),  # type: ignore[operator]
            ns["embedded_entry"](Message("hi"), True),  # type: ignore[operator]
            ns["embedded_entry"](Barrier("cut"), True),  # type: ignore[operator]
        )

    assert probe(after_ns) == probe(before_ns)
    remaining = {f.primary_evidence.symbol for f in _findings(tmp_path)}
    assert remaining == {
        "two_uncovered_roots_refused",
        "exact_leaves_subclass_uncovered_refused",
        "unrelated_tested_class_refused",
    }


def test_in_place_multi_statement_default_keeps_imported_name_used_in_remaining_body(
    tmp_path: Path,
) -> None:
    locks_src = """from __future__ import annotations


class StoreLockFile:
    members: tuple[type, ...] = ()

    @classmethod
    def members_with(cls, target: type) -> tuple[type, ...]:
        return tuple(m for m in cls.members if issubclass(m, target))
"""
    store_src = """from __future__ import annotations

from pkg.locks import StoreLockFile


class RootFile:
    filename: str = ""

    @classmethod
    def declaring_owner(cls) -> type[RootFile]:
        if issubclass(cls, StoreLockFile):
            return cls
        stores = tuple(
            owner
            for owner in StoreLockFile.members_with(cls)
            if issubclass(owner, RootFile) and owner.filename == cls.filename
        )
        if not stores:
            return cls
        return stores[0]


class PlainFile(RootFile):
    filename = "bus.db"


class LockedBusFile(PlainFile, StoreLockFile):
    filename = "bus.db"


StoreLockFile.members = (LockedBusFile,)
"""
    _write(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/locks.py": locks_src,
            "pkg/store.py": store_src,
        },
    )
    findings = _findings(tmp_path)
    assert len(findings) == 1
    snap = _snapshot(tmp_path)
    plan = codemod_plan_from_findings(findings, selector_context=snap)
    assert plan.report.candidate_count == 1, plan.report
    sim = plan.document.simulate(snap)
    assert sim.is_clean, sim.preflight_report
    sim.apply()

    after_store = (tmp_path / "pkg/store.py").read_text(encoding="utf-8")
    assert "from pkg.locks import StoreLockFile" in after_store
    assert "if issubclass(cls, StoreLockFile):" not in after_store

    locks_ns: dict[str, object] = {}
    exec(
        compile((tmp_path / "pkg/locks.py").read_text(encoding="utf-8"), str(tmp_path / "pkg/locks.py"), "exec"),
        locks_ns,
    )
    pkg_mod = types.ModuleType("pkg")
    locks_mod = types.ModuleType("pkg.locks")
    locks_mod.__dict__.update(locks_ns)
    old_pkg = sys.modules.get("pkg")
    old_locks = sys.modules.get("pkg.locks")
    sys.modules["pkg"] = pkg_mod
    sys.modules["pkg.locks"] = locks_mod
    try:
        store_ns: dict[str, object] = {}
        exec(compile(after_store, str(tmp_path / "pkg/store.py"), "exec"), store_ns)
        assert store_ns["PlainFile"].declaring_owner() is store_ns["LockedBusFile"]  # type: ignore[attr-defined]
        assert store_ns["LockedBusFile"].declaring_owner() is store_ns["LockedBusFile"]  # type: ignore[attr-defined]
    finally:
        if old_pkg is None:
            sys.modules.pop("pkg", None)
        else:
            sys.modules["pkg"] = old_pkg
        if old_locks is None:
            sys.modules.pop("pkg.locks", None)
        else:
            sys.modules["pkg.locks"] = old_locks
















