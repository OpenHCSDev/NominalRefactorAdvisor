"""Detect borrowed context-manager entry on caller-owned parameters (PatternId 97).

Entering `with param:` or `async with param:` on a parameter the function did not
construct invokes `param.__exit__` on return and silently closes or tears down
the caller's open resource handle (Paper 1 §2; IDEN-1 / lifecycle ownership).
"""

from __future__ import annotations

import ast
from collections.abc import Iterator, Sequence

from nominal_refactor_advisor.ast_field_decoders import declared_annotations
from nominal_refactor_advisor.ast_projection import (
    ExpressionReference,
    ShallowAstNodeProbe,
)
from nominal_refactor_advisor.ast_tools import ParsedModule
from nominal_refactor_advisor.detectors._base import NonNestedScopeVisitor
from nominal_refactor_advisor.detectors._restated_facts import (
    RestatedFact,
    SingleFamilyRestatedFactDetector,
)
from nominal_refactor_advisor.observation_shapes import RestatingSite
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.relocation_observations import scoped_definitions
from nominal_refactor_advisor.restated_fact_observations import (
    RestatingSiteFamily,
    RestatingSiteModule,
)
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag

_REUSABLE_CONTEXT_ANNOTATIONS = frozenset(
    {
        "Lock",
        "RLock",
        "Semaphore",
        "BoundedSemaphore",
        "Condition",
        "Barrier",
        "ExitStack",
        "AsyncExitStack",
        "AbstractContextManager",
        "AbstractAsyncContextManager",
        "ContextManager",
        "AsyncContextManager",
        "nullcontext",
    }
)
_REUSABLE_CONTEXT_NAMES = frozenset(
    {
        "lock",
        "mutex",
        "semaphore",
        "guard",
        "stack",
        "exit_stack",
        "cm",
        "ctx",
        "context",
        "context_manager",
        "manager",
        "scope",
    }
)
_CM_DECORATOR_NAMES = frozenset({"contextmanager", "asynccontextmanager"})


def _decorator_leaf_names(
    function: ast.FunctionDef | ast.AsyncFunctionDef,
) -> frozenset[str]:
    if not function.decorator_list:
        return frozenset()
    return frozenset(
        ast.unparse(decorator).split("(", 1)[0].rsplit(".", 1)[-1]
        for decorator in function.decorator_list
    )


class _IsClassScopeProbe(ShallowAstNodeProbe):
    """True when an enclosing `ScopedDefinition.owner` is a `ClassDef`."""

    def __init__(self) -> None:
        self.is_class = False

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        del node
        self.is_class = True

    @classmethod
    def is_class_owner(cls, owner: ast.AST) -> bool:
        probe = cls()
        probe.visit(owner)
        return probe.is_class


class _ShallowBorrowedWithCollector(NonNestedScopeVisitor):
    """Collect `with <name>:` entries and local rebindings within one function body."""

    def __init__(self, param_names: frozenset[str]) -> None:
        self._param_names = param_names
        self.rebound_names: set[str] = set()
        self.entered: list[tuple[ast.With | ast.AsyncWith, str]] = []

    def visit_Lambda(self, node: ast.Lambda) -> None:
        del node

    def visit_Assign(self, node: ast.Assign) -> None:
        for target in node.targets:
            name = ExpressionReference.decoded(target).identifier
            if name in self._param_names:
                self.rebound_names.add(name)
        self.generic_visit(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if node.value:
            name = ExpressionReference.decoded(node.target).identifier
            if name in self._param_names:
                self.rebound_names.add(name)
        self.generic_visit(node)

    def visit_NamedExpr(self, node: ast.NamedExpr) -> None:
        name = ExpressionReference.decoded(node.target).identifier
        if name in self._param_names:
            self.rebound_names.add(name)
        self.generic_visit(node)

    def _record_with(self, node: ast.With | ast.AsyncWith) -> None:
        for item in node.items:
            name = ExpressionReference.decoded(item.context_expr).identifier
            if name in self._param_names:
                self.entered.append((node, name))
        self.generic_visit(node)

    def visit_With(self, node: ast.With) -> None:
        self._record_with(node)

    def visit_AsyncWith(self, node: ast.AsyncWith) -> None:
        self._record_with(node)


class BorrowedContextManagerSiteFamily(RestatingSiteFamily[RestatingSiteModule]):
    """Per-module collector for `with param:` / `async with param:` on borrowed parameters."""

    item_type = RestatingSiteModule

    @classmethod
    def sites(cls, parsed_module: ParsedModule) -> Iterator[RestatingSite]:
        if "with " not in parsed_module.source:
            return
        for definition in scoped_definitions(parsed_module):
            node = definition.node
            decorators = _decorator_leaf_names(node)
            if node.name.startswith("test_") or (decorators & _CM_DECORATOR_NAMES):
                continue
            has_receiver = (
                _IsClassScopeProbe.is_class_owner(definition.owner)
                and "staticmethod" not in decorators
            )
            parameters = (
                *node.args.posonlyargs,
                *node.args.args,
                *node.args.kwonlyargs,
            )
            eligible: dict[str, str] = {}
            for pos, arg in enumerate(parameters):
                if pos == 0 and has_receiver:
                    continue
                if arg.arg in _REUSABLE_CONTEXT_NAMES:
                    continue
                ann_leaf = next(
                    (
                        ast.unparse(annotation).split("[", 1)[0].rsplit(".", 1)[-1]
                        for annotation in declared_annotations(arg)
                    ),
                    "",
                )
                if ann_leaf in _REUSABLE_CONTEXT_ANNOTATIONS:
                    continue
                eligible[arg.arg] = ann_leaf
            if not eligible:
                continue
            collector = _ShallowBorrowedWithCollector(frozenset(eligible))
            for stmt in node.body:
                collector.visit(stmt)
            fn_symbol = definition.qualname
            seen_names: set[str] = set()
            for with_node, param_name in collector.entered:
                if param_name in collector.rebound_names or param_name in seen_names:
                    continue
                seen_names.add(param_name)
                yield cls.site(
                    parsed_module,
                    with_node,
                    fn_symbol,
                    f"{fn_symbol}:{param_name}",
                    (param_name, eligible[param_name]),
                )


class BorrowedContextManagerEntryDetector(SingleFamilyRestatedFactDetector):
    """Entering `with param:` on a borrowed parameter closes the caller's resource."""

    module_projection_family = BorrowedContextManagerSiteFamily
    restated = RestatedFact(
        fact="The function enters `with <param>:` (or `async with <param>:`) on a parameter it did not construct, invoking `__exit__` on return and silently closing or tearing down the caller's open handle.",
        owner="The owner of a context manager's lifecycle is the scope that constructs it (or an explicit sub-context factory like `param.reading()` / `param.transaction()`), never a callee borrowing an already-open handle.",
        factoring="Remove the borrowed `with <param>:` wrapper and use the already-open parameter directly (letting the constructing caller own `with`), or acquire a dedicated scoped handle via a method on the parameter.",
    )
    finding_spec = restated.spec(
        PatternId.BORROWED_CONTEXT_MANAGER_ENTRY,
        "Function enters `with` on a borrowed parameter",
        "caller-owned resource lifecycle instead of entering `with` on a borrowed parameter",
        "a non-test, non-@contextmanager function whose body executes `with <param>:` or `async with <param>:` on an un-reassigned non-receiver, non-lock parameter",
        (CapabilityTag.FAIL_LOUD_CONTRACTS, CapabilityTag.PROVENANCE),
        (ObservationTag.PARTIAL_VIEW,),
    )

    def describe(self, sites: Sequence[RestatingSite], context: None) -> str:
        del context
        site = sites[0]
        param_name, ann_leaf = site.detail
        typed = f": {ann_leaf}" if ann_leaf else ""
        return (
            f"`{site.symbol}` enters `with {param_name}` on borrowed parameter "
            f"`{param_name}{typed}` without constructing it, invoking `__exit__` on "
            "the caller's handle."
        )


__all__ = (
    "BorrowedContextManagerEntryDetector",
    "BorrowedContextManagerSiteFamily",
)
