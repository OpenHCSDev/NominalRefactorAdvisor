"""Detect ambient process-global RNG seeding inside library or stage code (PatternId 101).

Calling `torch.manual_seed`, `torch.cuda.manual_seed*`, `random.seed`, or
`np.random.seed` inside library/stage functions or class constructors mutates
process-global RNG state shared across unrelated components (`IDEN-5`): any
upstream cache hit/miss or import reorder shifts global RNG cursors and
silently invalidates downstream weights and content-addressed caches.
"""

from __future__ import annotations

import ast
from collections.abc import Iterator, Sequence

from nominal_refactor_advisor.ast_projection import (
    ExpressionReference,
    ShallowAstNodeProbe,
)
from nominal_refactor_advisor.ast_tools import ParsedModule
from nominal_refactor_advisor.detectors._base import NonNestedScopeVisitor
from nominal_refactor_advisor.detectors._relocation_escapes import is_test_module_path
from nominal_refactor_advisor.detectors._restated_facts import (
    RestatedFact,
    SingleFamilyRestatedFactDetector,
    _listed,
)
from nominal_refactor_advisor.observation_shapes import RestatingSite
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.relocation_observations import scoped_definitions
from nominal_refactor_advisor.restated_fact_observations import (
    RestatingSiteFamily,
    RestatingSiteModule,
)
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag

_GLOBAL_SEED_CALLS = frozenset(
    {
        "random.seed",
        "torch.manual_seed",
        "torch.cuda.manual_seed",
        "torch.cuda.manual_seed_all",
        "np.random.seed",
        "numpy.random.seed",
    }
)
_ENTRYPOINT_FUNCTION_NAMES = frozenset({"main", "cli", "entrypoint"})
_CLI_ARG_NAMESPACE_ANNOTATIONS = frozenset({"Namespace", "argparse.Namespace"})
_SCOPED_RNG_TOKENS = ("fork_rng", "local_rng", "scoped_rng")


def _takes_cli_namespace(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    for arg in (*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs):
        annotation = arg.annotation
        if annotation is None:
            continue
        target = ExpressionReference.decoded(annotation).qualified_name or ""
        if target in _CLI_ARG_NAMESPACE_ANNOTATIONS:
            return True
    return False


def _is_exempt_entrypoint(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    if fn.name.startswith("test_") or fn.name in _ENTRYPOINT_FUNCTION_NAMES:
        return True
    return _takes_cli_namespace(fn)


class _ContextTargetProbe(ShallowAstNodeProbe):
    """Extract the dotted callable target of a `with` item's context expression."""

    def __init__(self) -> None:
        self.target = ""

    def visit_Call(self, node: ast.Call) -> None:
        self.target = ExpressionReference.decoded(node.func).qualified_name or ""

    def visit_Attribute(self, node: ast.Attribute) -> None:
        self.target = ExpressionReference.decoded(node).qualified_name or ""

    def visit_Name(self, node: ast.Name) -> None:
        self.target = node.id

    @classmethod
    def target_of(cls, expr: ast.expr) -> str:
        probe = cls()
        probe.visit(expr)
        return probe.target


def _is_scoped_rng_context(node: ast.With | ast.AsyncWith) -> bool:
    for item in node.items:
        target = _ContextTargetProbe.target_of(item.context_expr)
        if any(token in target for token in _SCOPED_RNG_TOKENS):
            return True
    return False


class _AmbientGlobalSeedCollector(NonNestedScopeVisitor):
    """Collect global RNG seed calls not shielded by a `fork_rng` context."""

    def __init__(self) -> None:
        self.calls: list[tuple[ast.Call, str]] = []

    def visit_With(self, node: ast.With) -> None:
        if _is_scoped_rng_context(node):
            return
        self.generic_visit(node)

    def visit_AsyncWith(self, node: ast.AsyncWith) -> None:
        if _is_scoped_rng_context(node):
            return
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        target = ExpressionReference.decoded(node.func).qualified_name or ""
        if target in _GLOBAL_SEED_CALLS:
            self.calls.append((node, target))
        self.generic_visit(node)


class AmbientGlobalRngSiteFamily(RestatingSiteFamily):
    """Collect ambient global RNG seed mutations inside non-entrypoint code."""

    item_type = RestatingSiteModule

    @classmethod
    def sites(cls, parsed_module: ParsedModule) -> Iterator[RestatingSite]:
        if is_test_module_path(parsed_module.file_path):
            return
        if "seed" not in parsed_module.source:
            return
        for definition in scoped_definitions(parsed_module):
            if _is_exempt_entrypoint(definition.node):
                continue
            collector = _AmbientGlobalSeedCollector()
            for stmt in definition.node.body:
                collector.visit(stmt)
            for call_node, target in collector.calls:
                yield cls.site(
                    parsed_module,
                    call_node,
                    definition.qualname,
                    target,
                    (target,),
                )


class AmbientGlobalRngMutationDetector(SingleFamilyRestatedFactDetector):
    """Library or stage code mutates process-wide global RNG state."""

    module_projection_family = AmbientGlobalRngSiteFamily

    restated = RestatedFact(
        fact="This function mutates process-global RNG state (`torch.manual_seed` / `random.seed` / `np.random.seed`) outside a scoped `fork_rng` or CLI `main()`: any upstream cache hit, miss, or import reorder silently shifts downstream random initializations and busts caches (IDEN-5).",
        owner="Each stochastic component owns its own deterministic local generator (`torch.Generator().manual_seed(seed)`, `random.Random(seed)`, `np.random.default_rng(seed)`) or isolates global draws inside `with torch.random.fork_rng(...)`.",
        factoring=(
            "Delete the global `*.seed(...)` / `manual_seed(...)` call. "
            "Template: `rng = random.Random(seed)` / `gen = torch.Generator(device=device).manual_seed(seed)` / `np_rng = np.random.default_rng(seed)`, "
            "or for module init: `with torch.random.fork_rng(devices=()): torch.manual_seed(component_seed); module = Model(...)`."
        ),
    )
    finding_spec = restated.spec(
        PatternId.AMBIENT_GLOBAL_RNG_MUTATION,
        "Ambient process-global RNG mutation in library or stage code",
        "component-local deterministic RNG (`Generator`, `random.Random`, `default_rng`, or `fork_rng`)",
        "non-entrypoint function calls global `torch.manual_seed` / `random.seed` / `np.random.seed` outside `fork_rng`",
        (CapabilityTag.PROVENANCE, CapabilityTag.FAIL_LOUD_CONTRACTS),
        (ObservationTag.PARTIAL_VIEW, ObservationTag.DATAFLOW_ROOT),
    )

    def describe(
        self,
        sites: Sequence[RestatingSite],
        context: None,
    ) -> str:
        del context
        symbol = sites[0].symbol
        targets = _listed(site.group for site in sites)
        return (
            f"`{symbol}` mutates ambient process-global RNG via {targets} — "
            "upstream cache hits/misses will shift global RNG cursors and corrupt downstream state."
        )


__all__ = [
    "AmbientGlobalRngMutationDetector",
    "AmbientGlobalRngSiteFamily",
]
