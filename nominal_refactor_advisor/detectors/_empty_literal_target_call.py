"""Detect empty literal target collections passed to scanned policy contexts (PatternId 103).

Entering `with policy.active((), device):` or `with scope.method([], ...):` when
`method` is declared in the scanned repository and sibling call sites pass real
targets silently turns the policy scope into a no-op (`IMPL-10`).
"""

from __future__ import annotations

import ast
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

from nominal_refactor_advisor.ast_projection import ShallowAstNodeProbe
from nominal_refactor_advisor.ast_tools import ParsedModule
from nominal_refactor_advisor.detectors._relocation_escapes import (
    GroupMembershipEscapeDetector,
    is_test_module_path,
)
from nominal_refactor_advisor.detectors._restated_facts import RestatedFact, _listed
from nominal_refactor_advisor.foreign_family import FunctionDefinition
from nominal_refactor_advisor.observation_shapes import RestatingSite
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.relocation_escape_observations import (
    ScanModule,
    ScanSiteFamily,
)
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag


@dataclass(frozen=True)
class TargetContextFacts:
    """Scanned class methods and context-manager methods called with a non-empty first arg."""

    declared_methods: frozenset[str]
    nonempty_first_arg_methods: frozenset[str]


class _EmptyCollectionProbe(ShallowAstNodeProbe):
    """True when an expression is literally `()` or `[]`."""

    def __init__(self) -> None:
        self.is_empty = False

    def visit_Tuple(self, node: ast.Tuple) -> None:
        self.is_empty = len(node.elts) == 0

    def visit_List(self, node: ast.List) -> None:
        self.is_empty = len(node.elts) == 0

    @classmethod
    def matches(cls, expr: ast.expr) -> bool:
        probe = cls()
        probe.visit(expr)
        return probe.is_empty


class _AttrNameOnlyProbe(ShallowAstNodeProbe):
    """Capture `node.attr` on an `ast.Attribute`."""

    def __init__(self) -> None:
        self.attr = ""

    def visit_Attribute(self, node: ast.Attribute) -> None:
        self.attr = node.attr


class _WithCallArgProbe(ShallowAstNodeProbe):
    """Inspect a `with` item context expression when it is an attribute call with positional args."""

    def __init__(self) -> None:
        self.call: ast.Call | None = None
        self.method_name = ""
        self.first_arg_empty = False

    def visit_Call(self, node: ast.Call) -> None:
        if not node.args:
            return
        attr_probe = _AttrNameOnlyProbe()
        attr_probe.visit(node.func)
        if not attr_probe.attr:
            return
        self.call = node
        self.method_name = attr_probe.attr
        self.first_arg_empty = _EmptyCollectionProbe.matches(node.args[0])


class _TargetContextVisitor(ast.NodeVisitor):
    """Collect declared methods, non-empty `with` target calls, and empty `with` target calls."""

    def __init__(self) -> None:
        self.declared: set[str] = set()
        self.nonempty: set[str] = set()
        self.empty_calls: list[tuple[ast.Call, str]] = []

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        for fn in FunctionDefinition.within(node.body):
            if not fn.name.startswith("_"):
                self.declared.add(fn.name)
        self.generic_visit(node)

    def _inspect_with(self, node: ast.With | ast.AsyncWith) -> None:
        for item in node.items:
            probe = _WithCallArgProbe()
            probe.visit(item.context_expr)
            if probe.call and probe.method_name:
                if probe.first_arg_empty:
                    self.empty_calls.append((probe.call, probe.method_name))
                else:
                    self.nonempty.add(probe.method_name)
        self.generic_visit(node)

    def visit_With(self, node: ast.With) -> None:
        self._inspect_with(node)

    def visit_AsyncWith(self, node: ast.AsyncWith) -> None:
        self._inspect_with(node)


class EmptyLiteralTargetCallSiteFamily(
    ScanSiteFamily[RestatingSite, TargetContextFacts]
):
    """Collect `with <obj>.<method>((), ...)` calls and non-empty sibling call sites."""

    item_type = ScanModule

    @classmethod
    def facts(cls, parsed_module: ParsedModule) -> TargetContextFacts:
        visitor = _TargetContextVisitor()
        visitor.visit(parsed_module.module)
        return TargetContextFacts(frozenset(visitor.declared), frozenset(visitor.nonempty))

    @classmethod
    def sites(cls, parsed_module: ParsedModule) -> Iterator[RestatingSite]:
        if is_test_module_path(parsed_module.file_path):
            return
        visitor = _TargetContextVisitor()
        visitor.visit(parsed_module.module)
        for call_node, method_name in visitor.empty_calls:
            yield cls.site(
                parsed_module,
                call_node,
                method_name,
                method_name,
                (ast.unparse(call_node),),
            )


class EmptyLiteralTargetCallDetector(
    GroupMembershipEscapeDetector[TargetContextFacts]
):
    """Context-manager method called with empty `()`/`[]` where sibling callers pass targets."""

    module_projection_family = EmptyLiteralTargetCallSiteFamily

    def joined(
        self, modules: Sequence[ScanModule[RestatingSite, TargetContextFacts]]
    ) -> frozenset[str]:
        declared: set[str] = set()
        nonempty: set[str] = set()
        for module in modules:
            declared.update(module.facts.declared_methods)
            nonempty.update(module.facts.nonempty_first_arg_methods)
        return frozenset(declared & nonempty)

    restated = RestatedFact(
        fact="This `with` call passes an empty literal `()` or `[]` as the target collection to a policy/context method whose sibling callers pass real target objects, silently turning the scope into a no-op (IMPL-10).",
        owner="The target objects (or their target-slot capability mixin) belong in the first argument, and the policy should reject empty targets at entry.",
        factoring=(
            "Pass the owned target module(s)/object(s) to the context manager and inherit the required target-slot capability mixin on the target class. "
            "Template: `class TargetModel(ProvidesCompileTargetSlots, BaseModel): ...` and `with policy.active((model,), device): ...`."
        ),
    )
    finding_spec = restated.spec(
        PatternId.EMPTY_LITERAL_TARGET_CALL,
        "Empty literal target collection passed to policy context",
        "owned target objects passed to the context manager with target-slot capability inherited",
        "`with obj.method((), ...)` passes empty collection literal where sibling call sites pass non-empty targets",
        (CapabilityTag.FAIL_LOUD_CONTRACTS, CapabilityTag.PROVENANCE),
        (ObservationTag.PARTIAL_VIEW, ObservationTag.BUILDER_CALL),
    )

    def describe(
        self,
        sites: Sequence[RestatingSite],
        context: frozenset[str],
    ) -> str:
        del context
        calls = _listed(f"`{site.detail[0]}`" for site in sites)
        return (
            f"{len(sites)} `with` scope(s) pass an empty literal target collection ({calls}) "
            "where sibling callers pass real targets — silently disabling the policy."
        )


__all__ = [
    "EmptyLiteralTargetCallDetector",
    "EmptyLiteralTargetCallSiteFamily",
    "TargetContextFacts",
]
