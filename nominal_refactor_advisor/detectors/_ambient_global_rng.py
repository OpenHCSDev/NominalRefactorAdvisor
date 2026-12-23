from __future__ import annotations
from nominal_refactor_advisor.restated_fact_observations import site_family, restating_site
from nominal_refactor_advisor.ast_projection import visit_children, ExpressionReference
import ast
from collections.abc import Iterator, Sequence
from nominal_refactor_advisor.ast_tools import ParsedModule
from nominal_refactor_advisor.detectors._relocation_escapes import is_test_module_path
from nominal_refactor_advisor.detectors._restated_facts import RestatedFact, SingleFamilyRestatedFactDetector, _listed
from nominal_refactor_advisor.observation_shapes import RestatingSite
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.relocation_observations import scoped_definitions
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag
_GLOBAL_SEED_CALLS = frozenset({'random.seed', 'torch.manual_seed', 'torch.cuda.manual_seed', 'torch.cuda.manual_seed_all', 'np.random.seed', 'numpy.random.seed'})
_ENTRYPOINT_FUNCTION_NAMES = frozenset({'main', 'cli', 'entrypoint'})
_CLI_ARG_NAMESPACE_ANNOTATIONS = frozenset({'Namespace', 'argparse.Namespace'})
_SCOPED_RNG_TOKENS = ('fork_rng', 'local_rng', 'scoped_rng')

def _takes_cli_namespace(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    for arg in (*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs):
        if (annotation := arg.annotation) is not None and (ExpressionReference.decoded(annotation).qualified_name or '') in _CLI_ARG_NAMESPACE_ANNOTATIONS: return True
    return False

def _context_target_probe(node: ast.AST):
    match node:
        case ast.Call(): return ExpressionReference.decoded(node.func).qualified_name or ''
        case ast.Attribute(): return ExpressionReference.decoded(node).qualified_name or ''
        case ast.Name(): return node.id
        case _: return ''

def _is_scoped_rng_context(node: ast.With | ast.AsyncWith) -> bool:
    for item in node.items:
        target = _context_target_probe(item.context_expr)
        if any((token in target for token in _SCOPED_RNG_TOKENS)): return True
    return False

def _ambient_global_seed_collector(_roots):
    (calls): list[tuple[ast.Call, str]] = []
    def _visit(_node):
        match _node:
            case ast.With() as node:
                if _is_scoped_rng_context(node): return
                visit_children(node, _visit)
            case ast.AsyncWith() as node:
                if _is_scoped_rng_context(node): return
                visit_children(node, _visit)
            case ast.Call() as node:
                if (target := (ExpressionReference.decoded(node.func).qualified_name or '')) in _GLOBAL_SEED_CALLS: calls.append((node, target))
                visit_children(node, _visit)
            case ast.FunctionDef() | ast.AsyncFunctionDef() | ast.ClassDef(): return
            case _: visit_children(_node, _visit)
    for _item in _roots: _visit(_item)
    return calls

def _ambient_global_rng_site_family_sites(parsed_module: ParsedModule) -> Iterator[RestatingSite]:
    if is_test_module_path(parsed_module.file_path) or 'seed' not in parsed_module.source:
        return
    for definition in scoped_definitions(parsed_module):
        if not (True if definition.node.name.startswith('test_') or definition.node.name in _ENTRYPOINT_FUNCTION_NAMES else _takes_cli_namespace(definition.node)):
            for call_node, target in _ambient_global_seed_collector(definition.node.body):
                yield restating_site(parsed_module, call_node, definition.qualname, target, (target,))
AmbientGlobalRngSiteFamily = site_family('AmbientGlobalRngSiteFamily', _ambient_global_rng_site_family_sites)

class AmbientGlobalRngMutationDetector(SingleFamilyRestatedFactDetector):
    module_projection_family = AmbientGlobalRngSiteFamily
    restated = RestatedFact(fact='This function mutates process-global RNG state (`torch.manual_seed` / `random.seed` / `np.random.seed`) outside a scoped `fork_rng` or CLI `main()`: any upstream cache hit, miss, or import reorder silently shifts downstream random initializations and busts caches (IDEN-5).', owner='Each stochastic component owns its own deterministic local generator (`torch.Generator().manual_seed(seed)`, `random.Random(seed)`, `np.random.default_rng(seed)`) or isolates global draws inside `with torch.random.fork_rng(...)`.', factoring='Delete the global `*.seed(...)` / `manual_seed(...)` call. Template: `rng = random.Random(seed)` / `gen = torch.Generator(device=device).manual_seed(seed)` / `np_rng = np.random.default_rng(seed)`, or for module init: `with torch.random.fork_rng(devices=()): torch.manual_seed(component_seed); module = Model(...)`.')
    finding_spec = restated.spec(PatternId.AMBIENT_GLOBAL_RNG_MUTATION, 'Ambient process-global RNG mutation in library or stage code', 'component-local deterministic RNG (`Generator`, `random.Random`, `default_rng`, or `fork_rng`)', 'non-entrypoint function calls global `torch.manual_seed` / `random.seed` / `np.random.seed` outside `fork_rng`', (CapabilityTag.PROVENANCE, CapabilityTag.FAIL_LOUD_CONTRACTS), (ObservationTag.PARTIAL_VIEW, ObservationTag.DATAFLOW_ROOT))
    def describe(self, sites: Sequence[RestatingSite], context: None) -> str: return f'`{sites[0].symbol}` mutates ambient process-global RNG via {_listed((site.group for site in sites))} — upstream cache hits/misses will shift global RNG cursors and corrupt downstream state.'
__all__ = ['AmbientGlobalRngMutationDetector', 'AmbientGlobalRngSiteFamily']
