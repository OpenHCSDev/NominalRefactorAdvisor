"""The same pure measurement taken twice on an unchanged value: memoize it at its owner.

pm-trainer-b-chat 29860 #3. Stage 0b's `prune_and_heal` measured the held-out CE of unchanged
weights three times before step 1: `lineage.seed(self.model, ...)` reaches
`PrunedSeed.identity` → `ModalityCe.measure` → `_measure_calibration_ce`, and the next statement,
`lineage.warm_start(self.model, normalized_val)`, reaches `ModalityCe.measure` again. Nothing
wrote `self.model` between them, so the second pass measures what the first already measured.

- **A measurement** is a function that, inside a loop over one parameter, calls or passes
  another parameter (a forward pass over batches), and mutates neither: no assignment through a
  parameter, no `backward`, `step`, `zero_grad`, `load_state_dict` or in-place tensor op. Mode
  switches (`eval`, `train`) are allowed: a measurement restores them.
- **A measuring call** reaches a measurement without a known state effect anywhere in its
  resolved call graph. Virtual self-calls include known overrides; restoring a temporary change
  does not make the reading inside it independent of that state.
- **A repeat** is two measuring calls in one function sharing an argument (`self.model`), the
  earlier on the later's path (not a sibling branch or a loop body), with no write to the
  argument and no non-measuring call given it (or `self`) between them.

Object writes invalidate readings even through local aliases, and context entry/exit are
explicit events. Unresolved callees and hidden mutations without a scanned implementation
remain outside this syntactic analysis. It reports the measurements both calls reach, so the owner to
memoize (keyed on whatever changes its input, such as parameter versions) is named.
"""

from __future__ import annotations

import ast
import inspect
from collections import defaultdict, deque
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import ClassVar

from nominal_refactor_advisor.ast_projection import (
    ExpressionReference,
    ShallowAstNodeProbe,
)
from nominal_refactor_advisor.ast_tools import (
    CollectedFamily,
    CollectedFamilyCacheContext,
    ParsedModule,
)
from nominal_refactor_advisor.diff_gate_findings import DiffGateFinding
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.dispatch_receiver import DispatchReceiver
from nominal_refactor_advisor.source_location import SourceLocation
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag

MUTATING_CALLS = frozenset(
    {
        "backward", "step", "zero_grad", "load_state_dict", "requires_grad_", "copy_", "fill_",
        "zero_", "add_", "sub_", "mul_", "div_", "clamp_", "normal_", "uniform_", "set_",
        "resize_", "register_buffer", "register_parameter",
    }
)
"""Calls that change what a later measurement would read."""

CONTAINER_MUTATORS = frozenset(
    {"append", "extend", "insert", "update", "add", "pop", "remove", "clear", "setdefault",
     "discard", "put", "write", "popitem", "sort", "reverse"}
)
"""Methods that change the container they are called on."""

UNRESOLVED_NAMES = frozenset(
    name
    for container in (list, dict, set, str, bytes, tuple, frozenset, object)
    for name in dir(container)
) | {"to", "cpu", "cuda", "item", "numpy", "detach", "clone", "float", "half", "view"}
"""Names a builtin container or tensor also answers: a call spelling one is not resolved to the
repository function that happens to share it."""

INFERENCE_SCOPES = frozenset({"no_grad", "inference_mode", "eval_mode"})
"""Contexts and decorators that run their body without training: a measurement's mark."""

IMPLICIT_PARAMETERS = frozenset(
    kind.receiver for kind in DispatchReceiver.__subclasses__() if not inspect.isabstract(kind)
)
"""The receivers `DispatchReceiver` declares (`self`, `cls`): what a method measures is its other
parameters, and every method shares its receiver."""

SHARED_NAME_LIMIT = 5
"""A call on an arbitrary object resolves to every repository function of its name only when
this few share it: a polymorphic family member (`lineage.seed`, 2 definitions) resolves, a
generic verb (`run`, 104 in personal-model) does not."""


@dataclass(frozen=True)
class Event:
    """One thing a function does, in source order: a call or a write."""

    state_write: ClassVar[bool] = False

    line: int
    text: str
    path: tuple[tuple[int, str], ...]

    def handed_over(self) -> tuple[str, ...]:
        """The expressions this event touches."""
        raise NotImplementedError

    def invalidates(self, graph: MeasurementGraph, caller: FunctionFacts) -> bool:
        """Whether this event changes state a prior reading may have observed."""
        return self.state_write

    def targets(self, by_name: Mapping[str, list[FunctionFacts]]) -> list[FunctionFacts]:
        """The functions this event can run."""
        del by_name
        return []

    def passed_from(self, caller: FunctionFacts) -> bool:
        """Whether this event hands the caller's own parameters on."""
        del caller
        return False


@dataclass(frozen=True)
class CallEvent(Event):
    """A call: its name, the class it names (`Cls.name`), the expressions it hands over (its
    receiver first, when `receiver`)."""

    name: str
    owner: str
    arguments: tuple[str, ...]
    receiver: bool
    enclosing_class: str
    file: str

    def changes_inputs(self, caller: FunctionFacts) -> bool:
        receiver_root = _root(self.arguments[0]) if self.receiver else ""
        return self.name in MUTATING_CALLS or (
            self.name in CONTAINER_MUTATORS and receiver_root in caller.params
        )

    def invalidates(self, graph: MeasurementGraph, caller: FunctionFacts) -> bool:
        return self.changes_inputs(caller) or graph.call_mutates(self)

    def handed_over(self) -> tuple[str, ...]:
        return tuple(argument for argument in self.arguments if argument not in IMPLICIT_PARAMETERS)

    def passed_from(self, caller: FunctionFacts) -> bool:
        return caller.hands_on_parameter(self)

    def targets(self, by_name: Mapping[str, list[FunctionFacts]]) -> list[FunctionFacts]:
        """What Python can bind the call to: `Cls.name` that class's method; `self.name` the
        known implementations, including overrides; a bare `name(...)` its own module's
        function, else any module function;
        `obj.name` every same-named function when few share the name and no builtin answers it."""
        candidates = by_name.get(self.name, [])
        if self.owner:
            return [f for f in candidates if f.owner == self.owner]
        if not self.receiver:
            functions = [f for f in candidates if not f.owner]
            return [f for f in functions if f.file == self.file] or functions
        if self.arguments[0] in IMPLICIT_PARAMETERS:
            return candidates
        if self.name in UNRESOLVED_NAMES or len(candidates) > SHARED_NAME_LIMIT:
            return []
        return candidates


@dataclass(frozen=True)
class WriteEvent(Event):
    """An assignment through an expression (`self.model = ...`, `x.weight[...] = ...`)."""

    state_write = True

    def handed_over(self) -> tuple[str, ...]:
        return (self.text,)


@dataclass(frozen=True)
class BindingEvent(WriteEvent):
    """A local name changes its binding, not the object previously bound to it."""

    state_write = False


@dataclass(frozen=True)
class ContextBoundaryEvent(Event):
    """An unresolved context may change state at either boundary."""

    state_write = True

    def handed_over(self) -> tuple[str, ...]:
        return ()


@dataclass(frozen=True)
class CalledContextExitEvent(ContextBoundaryEvent):
    """The matching exit of a context-producing call already seen at entry."""

    call: CallEvent
    state_write = False

    def invalidates(self, graph: MeasurementGraph, caller: FunctionFacts) -> bool:
        return self.call.invalidates(graph, caller)


@dataclass
class FunctionFacts:
    """What one function does that the rule needs."""

    qualname: str
    name: str
    owner: str
    file: str
    line: int
    params: frozenset[str]
    events: list[Event] = field(default_factory=list)
    forward_loop: bool = False
    mutates: bool = False
    returns_value: bool = False
    inference: bool = False

    @property
    def measures(self) -> bool:
        """A forward pass in inference mode that answers with a value and changes nothing."""
        return self.forward_loop and self.inference and self.returns_value and not self.mutates

    def hands_on_parameter(self, call: CallEvent) -> bool:
        """Whether `call` is given one of this function's own parameters: a caller measures only
        what it passes on."""
        return bool({_root(argument) for argument in call.arguments} & (self.params - IMPLICIT_PARAMETERS))

    def mutation(self, call: CallEvent, in_param_loop: bool) -> None:
        roots = {_root(argument) for argument in call.arguments}
        if in_param_loop and roots & (self.params - IMPLICIT_PARAMETERS):
            self.forward_loop = True
        receiver_root = _root(call.arguments[0]) if call.receiver else ""
        if call.name in INFERENCE_SCOPES or (call.name == "eval" and receiver_root in self.params):
            self.inference = True
        if call.changes_inputs(self):
            self.mutates = True


class _Arguments(ShallowAstNodeProbe):
    """The plain expressions a call hands over: its receiver and its name or attribute arguments."""

    def __init__(self) -> None:
        self.texts: list[str] = []

    def visit_Name(self, node: ast.Name) -> None:
        self.texts.append(node.id)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        self.texts.append(ast.unparse(node))

    @classmethod
    def of(cls, call: ast.Call) -> tuple[tuple[str, ...], bool]:
        """The expressions, receiver first, and whether the call has a receiver."""
        probe = cls()
        receiver = ExpressionReference.decoded(call.func).attribute_projection
        for projection in filter(None, (receiver,)):
            probe.texts.append(projection[0])
        for argument in (*call.args, *(keyword.value for keyword in call.keywords)):
            probe.visit(argument)
        return tuple(dict.fromkeys(probe.texts)), receiver is not None


class _FunctionCollector(ast.NodeVisitor):
    """Every function's facts in one module, nested functions and methods included."""

    def __init__(self, file: str, module_name: str) -> None:
        self.file = file
        self.module_name = module_name
        self.functions: list[FunctionFacts] = []
        self._scope: list[str] = [module_name]
        self._classes: list[str] = []
        self._current: list[FunctionFacts] = []
        self._loops: list[bool] = []
        self._path: list[tuple[int, str]] = []
        self._block_id = 0
        self._calls_by_node: dict[ast.expr, CallEvent] = {}

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._scope.append(node.name)
        self._classes.append(node.name)
        self.generic_visit(node)
        self._classes.pop()
        self._scope.pop()

    def _function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        self._scope.append(node.name)
        arguments = (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs)
        facts = FunctionFacts(
            ".".join(self._scope),
            node.name,
            self._classes[-1] if self._classes else "",
            self.file,
            node.lineno,
            frozenset(argument.arg for argument in arguments),
        )
        facts.inference = any(
            (ExpressionReference.decoded(decorator).attribute_chain or ("",))[-1] in INFERENCE_SCOPES
            for decorator in node.decorator_list
        )
        self.functions.append(facts)
        self._current.append(facts)
        saved_loops, saved_path = self._loops, self._path
        self._loops, self._path = [], []
        for statement in node.body:
            self.visit(statement)
        self._loops, self._path = saved_loops, saved_path
        self._current.pop()
        self._scope.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._function(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._function(node)

    def visit_Lambda(self, node: ast.Lambda) -> None:
        del node

    def visit_Return(self, node: ast.Return) -> None:
        self.generic_visit(node)
        if self._current and _ReturnsValue.of(node):
            self._current[-1].returns_value = True

    def _block(
        self, node: ast.stmt | ast.excepthandler, label: str, body: list[ast.stmt], loop: bool
    ) -> None:
        del node
        self._block_id += 1
        self._path.append((self._block_id, label))
        self._loops.append(loop)
        for statement in body:
            self.visit(statement)
        self._loops.pop()
        self._path.pop()

    def _loop(self, node: ast.For | ast.AsyncFor) -> None:
        self.visit(node.iter)
        over = ExpressionReference.decoded(node.iter).identifier or ""
        param_loop = bool(self._current) and over in self._current[-1].params
        self._block(node, "loop", node.body, param_loop)
        self._block(node, "else", node.orelse, False)

    def visit_For(self, node: ast.For) -> None:
        self._loop(node)

    def visit_AsyncFor(self, node: ast.AsyncFor) -> None:
        self._loop(node)

    def visit_While(self, node: ast.While) -> None:
        self.visit(node.test)
        self._block(node, "loop", node.body, False)
        self._block(node, "else", node.orelse, False)

    def visit_If(self, node: ast.If) -> None:
        self.visit(node.test)
        self._block(node, "body", node.body, False)
        self._block(node, "else", node.orelse, False)

    def visit_Try(self, node: ast.Try) -> None:
        self._block(node, "body", node.body, False)
        for handler in node.handlers:
            self._block(handler, "handler", handler.body, False)
        self._block(node, "else", node.orelse, False)
        for statement in node.finalbody:
            self.visit(statement)

    def _with(self, node: ast.With | ast.AsyncWith) -> None:
        exits: list[Event] = []
        for item in node.items:
            self.visit(item.context_expr)
            if not self._current:
                continue
            expr_text = _short(ast.unparse(item.context_expr))
            match self._calls_by_node.get(item.context_expr):
                case CallEvent() as call:
                    exit_event: Event = CalledContextExitEvent(
                        node.end_lineno or node.lineno, expr_text,
                        tuple(self._path), call,
                    )
                case None:
                    self._current[-1].events.append(ContextBoundaryEvent(
                        node.lineno, expr_text, tuple(self._path),
                    ))
                    exit_event = ContextBoundaryEvent(
                        node.end_lineno or node.lineno, expr_text, tuple(self._path),
                    )
            self._current[-1].mutates |= exit_event.state_write
            exits.append(exit_event)
            if item.optional_vars is not None:
                self._writes((item.optional_vars,), node.lineno)
        self._block(node, "context", node.body, False)
        if self._current:
            self._current[-1].events.extend(reversed(exits))

    def visit_With(self, node: ast.With) -> None:
        self._with(node)

    def visit_AsyncWith(self, node: ast.AsyncWith) -> None:
        self._with(node)

    def visit_Call(self, node: ast.Call) -> None:
        self.generic_visit(node)
        if not self._current:
            return
        reference = ExpressionReference.decoded(node.func)
        chain = reference.attribute_chain or ()
        name = chain[-1] if chain else ""
        if not name:
            return
        owner = chain[0] if len(chain) == 2 and chain[0][:1].isupper() else ""
        arguments, has_receiver = _Arguments.of(node)
        call = CallEvent(
            node.lineno,
            _short(ast.unparse(node)),
            tuple(self._path),
            name,
            owner,
            arguments,
            has_receiver,
            self._classes[-1] if self._classes else "",
            self.file,
        )
        facts = self._current[-1]
        self._calls_by_node[node] = call
        facts.events.append(call)
        facts.mutation(call, any(self._loops))

    def _writes(self, targets: Iterable[ast.expr], line: int) -> None:
        if not self._current:
            return
        facts = self._current[-1]
        for target in targets:
            for event in _WrittenThrough.of(target, line, tuple(self._path)):
                facts.events.append(event)
                facts.mutates |= event.state_write

    def visit_Assign(self, node: ast.Assign) -> None:
        self.visit(node.value)
        self._writes(node.targets, node.lineno)

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        self.visit(node.value)
        self._writes((node.target,), node.lineno)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        self.generic_visit(node)
        self._writes((node.target,), node.lineno)


def _root(expression: str) -> str:
    return expression.split(".", 1)[0].split("[", 1)[0]


class _ReturnsValue(ShallowAstNodeProbe):
    """Whether a `return` returns something other than `None`."""

    def __init__(self) -> None:
        self.value = False

    def visit_Return(self, node: ast.Return) -> None:
        match node.value:
            case None | ast.Constant(value=None):
                self.value = False
            case _:
                self.value = True

    @classmethod
    def of(cls, node: ast.Return) -> bool:
        probe = cls()
        probe.visit(node)
        return probe.value


class _WrittenThrough(ShallowAstNodeProbe):
    """Keep local rebinding distinct from writes through objects, including aliases."""

    def __init__(self, line: int, path: tuple[tuple[int, str], ...]) -> None:
        self.line = line
        self.path = path
        self.written: tuple[WriteEvent, ...] = ()

    def visit_Name(self, node: ast.Name) -> None:
        self.written = (BindingEvent(self.line, node.id, self.path),)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        self.written = (WriteEvent(self.line, ast.unparse(node), self.path),)

    def visit_Subscript(self, node: ast.Subscript) -> None:
        self.written = (WriteEvent(self.line, ast.unparse(node.value), self.path),)

    def visit_Tuple(self, node: ast.Tuple) -> None:
        self.written = tuple(event for element in node.elts for event in self.of(element, self.line, self.path))

    def visit_List(self, node: ast.List) -> None:
        self.written = tuple(event for element in node.elts for event in self.of(element, self.line, self.path))

    def visit_Starred(self, node: ast.Starred) -> None:
        self.written = self.of(node.value, self.line, self.path)

    @classmethod
    def of(cls, target: ast.expr, line: int, path: tuple[tuple[int, str], ...]) -> tuple[WriteEvent, ...]:
        probe = cls(line, path)
        probe.visit(target)
        return probe.written


class MeasurementGraph:
    """Measurement reachability and state effects over the same resolved call edges."""

    def __init__(self, functions: Iterable[FunctionFacts]) -> None:
        self.functions = list(functions)
        self.by_name: dict[str, list[FunctionFacts]] = defaultdict(list)
        for facts in self.functions:
            self.by_name[facts.name].append(facts)
        # Held functions keep every event alive. Per-occurrence target lookup must
        # not force display text; measurement history still uses value equality.
        self._targets = {
            id(event): tuple(event.targets(self.by_name))
            for facts in self.functions for event in facts.events
        }
        callers: dict[str, set[str]] = defaultdict(set)
        measuring_callers: dict[str, set[str]] = defaultdict(set)
        for facts in self.functions:
            for event in facts.events:
                for callee in self._targets[id(event)]:
                    callers[callee.qualname].add(facts.qualname)
                    if event.passed_from(facts):
                        measuring_callers[callee.qualname].add(facts.qualname)

        self.mutating = {facts.qualname for facts in self.functions if facts.mutates}
        pending = deque(self.mutating)
        while pending:
            for caller in callers[pending.popleft()]:
                if caller not in self.mutating:
                    self.mutating.add(caller)
                    pending.append(caller)

        self.reaches: dict[str, frozenset[str]] = {
            facts.qualname: frozenset({facts.qualname})
            for facts in self.functions
            if facts.measures and facts.qualname not in self.mutating
        }
        pending = deque(self.reaches)
        while pending:
            callee_name = pending.popleft()
            for caller in measuring_callers[callee_name]:
                if caller in self.mutating:
                    continue
                before = self.reaches.get(caller, frozenset())
                after = before | self.reaches[callee_name]
                if after != before:
                    self.reaches[caller] = after
                    pending.append(caller)

    def call_mutates(self, event: CallEvent) -> bool:
        return any(callee.qualname in self.mutating for callee in self._targets[id(event)])

    def reached_by(self, event: Event) -> frozenset[str]:
        """The measurements an event reaches through its known implementations."""
        return frozenset(
            measurement
            for callee in self._targets[id(event)]
            for measurement in self.reaches.get(callee.qualname, ())
        )


@dataclass(frozen=True)
class RepeatedMeasurement(DiffGateFinding):
    """A second measuring call on a value the first already measured, nothing changing it between."""

    file: str
    function: str
    argument: str
    first: Event
    second: Event
    measurements: tuple[str, ...]

    pattern_id: ClassVar[PatternId] = PatternId.REPEATED_PURE_MEASUREMENT
    detector_id = "repeated_pure_measurement"
    title = "The same pure measurement is taken twice on an unchanged value"
    why = (
        "Both calls reach the same measurement with the same input and nothing writes it between "
        "them, so the second recomputes the first; memoizing at the measurement's owner, keyed on "
        "what changes its input, removes every repeat at once (Paper1 Thm 4.6)."
    )
    capability_gap = "memoize the measurement at its owner, keyed on what changes its input"
    capability_tags = (CapabilityTag.SHARED_ALGORITHM_AUTHORITY,)
    observation_tags = (ObservationTag.METHOD_ROLE,)

    @property
    def summary(self) -> str:
        return (
            f"{self.argument} measured again in `{self.function}`: line {self.second.line} "
            f"`{_short(self.second.text)}` after line {self.first.line} `{_short(self.first.text)}`, "
            f"with no write between; both reach {', '.join(f'`{m}`' for m in self.measurements)}. "
            "Memoize at that owner, keyed on what changes its input."
        )

    @property
    def evidence(self) -> tuple[SourceLocation, ...]:
        return (
            SourceLocation(self.file, self.second.line, self.function),
            SourceLocation(self.file, self.first.line, self.function),
        )


def _short(text: str) -> str:
    return text if len(text) <= 70 else f"{text[:67]}..."


def _dominates(earlier: Event, later: Event) -> bool:
    """Whether every run reaching `later` passed `earlier`: its block path is a prefix, outside
    any loop body (a measurement repeated per iteration is the loop's to answer)."""
    return later.path[: len(earlier.path)] == earlier.path and all(
        label != "loop" for _node, label in earlier.path[len(later.path) :]
    )


def measurement_history_clear(entries: dict[str, tuple[Event, frozenset[str]]], roots: dict[str, set[str]]) -> None:
    entries.clear()
    roots.clear()


def measurement_history_forget(entries: dict[str, tuple[Event, frozenset[str]]], roots: dict[str, set[str]], arguments: tuple[str, ...]) -> None:
    for root in {_root(argument) for argument in arguments}:
        for held in roots.pop(root, ()):
            del entries[held]


def measurement_history_remember(entries: dict[str, tuple[Event, frozenset[str]]], roots: dict[str, set[str]], argument: str, event: Event, reached: frozenset[str]) -> None:
    entries[argument] = (event, reached)
    roots.setdefault(_root(argument), set()).add(argument)


def repeated_measurements(
    graph: MeasurementGraph,
    *,
    only_files: frozenset[str] | None = None,
) -> list[RepeatedMeasurement]:
    """Repeated readings with unchanged explicit inputs and no intervening known state effect."""
    repeats: list[RepeatedMeasurement] = []
    for facts in graph.functions:
        if only_files is not None and facts.file not in only_files:
            continue
        _history_entries: dict[str, tuple[Event, frozenset[str]]] = {}
        _history_roots: dict[str, set[str]] = {}
        for event in facts.events:
            if event.invalidates(graph, facts):
                measurement_history_clear(_history_entries, _history_roots)
                continue
            reached = graph.reached_by(event)
            handed = event.handed_over()
            if not reached:
                measurement_history_forget(_history_entries, _history_roots, handed)
                continue
            if _from_one_earlier_call(handed, _history_entries):
                first, first_reached = _history_entries[handed[0]]
                if first_reached & reached and _dominates(first, event):
                    repeats.append(
                        RepeatedMeasurement(
                            facts.file, facts.qualname,
                            ", ".join(f"`{argument}`" for argument in handed),
                            first, event, tuple(sorted(first_reached & reached)),
                        )
                    )
            for argument in handed:
                measurement_history_remember(_history_entries, _history_roots, argument, event, reached)
    return repeats


def _from_one_earlier_call(
    handed: tuple[str, ...], last: Mapping[str, tuple[Event, frozenset[str]]]
) -> bool:
    """Whether every argument a call hands over was last measured by one and the same call."""
    sources = {last[argument][0] for argument in handed if argument in last}
    return len(sources) == 1 and set(handed) <= set(last)




def collect_functions(modules: Iterable[tuple[str, str, ast.Module]]) -> list[FunctionFacts]:
    """Facts for every function in `modules` (repository-relative path, module name, tree)."""
    functions: list[FunctionFacts] = []
    for file, module_name, tree in modules:
        collector = _FunctionCollector(file, module_name)
        collector.visit(tree)
        functions.extend(collector.functions)
    return functions


_INFERENCE_SOURCE_MARKERS = (*INFERENCE_SCOPES, ".eval(")


class MeasurementFunctionFactsFamily(CollectedFamily[FunctionFacts]):
    """Disk-cached per-module `FunctionFacts` for repeated-measurement call-graph analysis."""

    item_type = FunctionFacts
    cache_payload_max_bytes = 2 * 1024 * 1024

    @classmethod
    def collect(cls, parsed_module: ParsedModule) -> list[FunctionFacts]:
        collector = _FunctionCollector(parsed_module.module_name, parsed_module.module_name)
        collector.visit(parsed_module.module)
        return collector.functions


def _cached_module_function_facts(modules: Iterable[ParsedModule]) -> list[FunctionFacts]:
    module_list = list(modules)
    if not module_list:
        return []
    CollectedFamilyCacheContext.preload_family_batches(
        module_list, MeasurementFunctionFactsFamily
    )
    facts: list[FunctionFacts] = []
    for module in module_list:
        facts.extend(module.family_batch(MeasurementFunctionFactsFamily).items)
    return facts


def _reachable_measurement_facts(
    parsed: Sequence[tuple[str, ParsedModule]],
    changed: frozenset[str],
    candidate_paths: frozenset[str],
    candidate_facts: list[FunctionFacts],
) -> tuple[list[FunctionFacts], frozenset[str]]:
    """Load the sound backward-reachable closure of modules that can reach any
    measuring function, plus all `changed` modules. Every repeat in the full repo
    must also appear in this subgraph (omitted modules can only add mutations)."""

    loaded_paths: set[str] = set(candidate_paths)
    facts: list[FunctionFacts] = list(candidate_facts)
    changed_unloaded = [
        module for path, module in parsed if path in changed and path not in loaded_paths
    ]
    if changed_unloaded:
        loaded_paths.update(path for path, _ in parsed if path in changed)
        facts.extend(_cached_module_function_facts(changed_unloaded))

    active_names: set[str] = {fn.name for fn in candidate_facts if fn.measures}
    # Close `active_names` over wrapper functions already inside `candidate_facts`
    # before scanning `remaining`, so callers of those wrappers are never missed.
    changed_seed = True
    while changed_seed:
        changed_seed = False
        for fn in candidate_facts:
            if fn.name in active_names:
                continue
            for event in fn.events:
                if (
                    isinstance(event, CallEvent)
                    and event.name in active_names
                    and event.passed_from(fn)
                ):
                    active_names.add(fn.name)
                    changed_seed = True
                    break
    frontier_names: set[str] = set(active_names)
    remaining = [(path, module) for path, module in parsed if path not in loaded_paths]

    while frontier_names and remaining:
        matched_modules: list[ParsedModule] = []
        still_remaining: list[tuple[str, ParsedModule]] = []
        for path, module in remaining:
            src = module.source
            if any(name in src for name in frontier_names):
                loaded_paths.add(path)
                matched_modules.append(module)
            else:
                still_remaining.append((path, module))
        remaining = still_remaining
        if not matched_modules:
            break
        new_facts = _cached_module_function_facts(matched_modules)
        facts.extend(new_facts)
        next_frontier: set[str] = set()
        for fn in new_facts:
            if fn.name in active_names:
                continue
            for event in fn.events:
                if (
                    isinstance(event, CallEvent)
                    and event.name in active_names
                    and event.passed_from(fn)
                ):
                    active_names.add(fn.name)
                    next_frontier.add(fn.name)
                    break
        frontier_names = next_frontier

    return facts, frozenset(loaded_paths)


def repeated_measurements_written(
    modules: Iterable[tuple[str, ParsedModule]],
    changed: frozenset[str],
    base_sources: Mapping[str, str],
) -> tuple[RepeatedMeasurement, ...]:
    """The repeats in changed files where either call's line is absent from the base copy: the
    measurement graph is built over every module, the report kept to what the diff wrote."""

    parsed = list(modules)
    if not changed:
        return ()
    inference_candidates = [
        (path, module)
        for path, module in parsed
        if any(marker in module.source for marker in _INFERENCE_SOURCE_MARKERS)
    ]
    if not inference_candidates:
        return ()
    candidate_facts = _cached_module_function_facts(
        module for _, module in inference_candidates
    )
    if not any(facts.measures for facts in candidate_facts):
        return ()
    candidate_paths = frozenset(path for path, _ in inference_candidates)
    changed_mod_names = frozenset(
        module.module_name for path, module in parsed if path in changed
    )
    if not changed_mod_names:
        return ()

    narrow_facts, loaded_paths = _reachable_measurement_facts(
        parsed, changed, candidate_paths, candidate_facts
    )
    narrow_graph = MeasurementGraph(narrow_facts)
    narrow_repeats = repeated_measurements(narrow_graph, only_files=changed_mod_names)
    if not narrow_repeats:
        return ()

    if len(loaded_paths) < len(parsed):
        remaining_facts = _cached_module_function_facts(
            module for path, module in parsed if path not in loaded_paths
        )
        graph = MeasurementGraph((*narrow_facts, *remaining_facts))
        candidates = repeated_measurements(graph, only_files=changed_mod_names)
    else:
        candidates = narrow_repeats

    mod_to_rel = {module.module_name: path for path, module in parsed}
    lines = {path: module.source.splitlines() for path, module in parsed if path in changed}
    base_lines = {
        path: frozenset(line.strip() for line in source.splitlines())
        for path, source in base_sources.items()
    }

    def written(path: str, line: int) -> bool:
        text = lines[path][line - 1].strip()
        return text not in base_lines.get(path, frozenset())

    results: list[RepeatedMeasurement] = []
    for repeat in candidates:
        rel_path = mod_to_rel.get(repeat.file, repeat.file)
        if rel_path in lines and (
            written(rel_path, repeat.first.line) or written(rel_path, repeat.second.line)
        ):
            results.append(
                repeat if repeat.file == rel_path else replace(repeat, file=rel_path)
            )
    return tuple(results)
