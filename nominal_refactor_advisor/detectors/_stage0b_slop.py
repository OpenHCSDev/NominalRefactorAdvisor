from __future__ import annotations
from nominal_refactor_advisor.restated_fact_observations import site_family
import ast
import dataclasses
import typing
from collections import defaultdict
from collections.abc import Iterator, Sequence
from nominal_refactor_advisor.ast_field_decoders import optional_values
from nominal_refactor_advisor.ast_tools import ParsedModule, is_docstring_statement
from nominal_refactor_advisor.detectors._relocation_escapes import is_test_module_path
from nominal_refactor_advisor.detectors._restated_facts import RestatedFact, SingleFamilyRestatedFactDetector, _listed
from nominal_refactor_advisor.observation_shapes import RestatingSite
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.semantic_match import is_dataclass_class as _is_dataclass_class
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag
_FunctionNode = ast.FunctionDef | ast.AsyncFunctionDef
_ABC_BASE_NAMES = frozenset({'ABC', 'ABCMeta', 'Protocol'})
_KNOWN_CONCRETE_BASES = frozenset({'object', 'Module', 'nn.Module', 'NamedTuple', 'TypedDict'})
_ZERO_ARG_FACTORY_NAMES = frozenset({'empty', 'default', 'zero', 'zeros', 'blank', 'none', 'null'})
_MIN_SIBLING_STMTS = 10
_MIN_SIBLING_LINES = 14
_MIN_SIBLING_JACCARD = 0.72
_MIN_SIBLING_SHARED_SHINGLES = 6
_DC_FIELD_FN = dataclasses.field.__name__
_DC_DEFAULT_KWS: frozenset[str] = frozenset(dataclasses.field.__code__.co_varnames[:2])
_DC_NON_FIELD_TYPES: frozenset[str] = frozenset((str(typing.ClassVar).rsplit('.', 1)[-1], dataclasses.InitVar.__name__))
_COUNTED_STMT_TYPES = (ast.Assign, ast.AugAssign, ast.AnnAssign, ast.If, ast.For, ast.AsyncFor, ast.While, ast.Return, ast.Expr, ast.With, ast.AsyncWith, ast.Try)
_ORDER_OP_TYPES = (ast.Gt, ast.GtE, ast.Lt, ast.LtE)

def _leaf_name(node: ast.AST) -> str:
    match node:
        case ast.Name(): return node.id
        case ast.Attribute(): return node.attr
        case ast.Call(): return _leaf_name(node.func)
    return ''

def _iter_class_defs(node: ast.Module | ast.ClassDef, prefix: tuple[str, ...] = ()) -> Iterator[tuple[str, ast.ClassDef]]:
    for stmt in node.body:
        if isinstance(stmt, ast.ClassDef):
            next_prefix = (*prefix, stmt.name)
            yield ('.'.join(next_prefix), stmt)
            yield from _iter_class_defs(stmt, next_prefix)

def _pseudo_abstract_method_site_family_sites(parsed_module: ParsedModule) -> Iterator[RestatingSite]:
    if is_test_module_path(parsed_module.file_path) or 'NotImplementedError' not in parsed_module.source:
        return
    for qual, cls_node in _iter_class_defs(parsed_module.module):
        has_abc = any((_leaf_name(base) in _ABC_BASE_NAMES for base in cls_node.bases)) or any((kw.arg == 'metaclass' and _leaf_name(kw.value) == 'ABCMeta' for kw in cls_node.keywords))
        concrete_only_bases = not cls_node.bases or all((_leaf_name(base) in _KNOWN_CONCRETE_BASES for base in cls_node.bases))
        for method in (s for s in cls_node.body if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef))):
            body = [stmt for stmt in method.body if not is_docstring_statement(stmt)]
            if len(body) != 1 or not (isinstance(body[0], ast.Raise) and body[0].exc is not None and (_leaf_name(body[0].exc) == 'NotImplementedError')):
                continue
            if (has_abstract_dec := ('abstractmethod' in {_leaf_name(d) for d in method.decorator_list})) and (has_abc or not concrete_only_bases):
                continue
            reason = 'missing @abstractmethod' if not has_abstract_dec else 'decorated @abstractmethod on non-ABC class'
            yield RestatingSite(parsed_module.file_path, method.lineno, f'{qual}.{method.name}', reason, (f'{qual}.{method.name}: {reason}',))
PseudoAbstractMethodSiteFamily = site_family('PseudoAbstractMethodSiteFamily', _pseudo_abstract_method_site_family_sites)

class PseudoAbstractMethodDetector(SingleFamilyRestatedFactDetector):
    module_projection_family = PseudoAbstractMethodSiteFamily
    restated = RestatedFact(fact='This method raises `NotImplementedError` without an enforced `ABC` + `@abstractmethod` contract: concrete subclasses that forget to override it instantiate cleanly and only crash later at runtime.', owner='Inherit from `abc.ABC` (or `metaclass=ABCMeta`) and decorate the abstract method with `@abstractmethod` so missing overrides fail immediately on instantiation.', factoring='Add `ABC` to the base class list and `@abstractmethod` on the method declaration (keeping `@property` / `@classmethod` / `@staticmethod` outermost).')
    finding_spec = restated.spec(PatternId.PSEUDO_ABSTRACT_METHOD, 'Pseudo-abstract method without enforced ABC + @abstractmethod', 'enforced `ABC` base with `@abstractmethod`', 'method body only raises `NotImplementedError` without `ABC` + `@abstractmethod`', (CapabilityTag.FAIL_LOUD_CONTRACTS, CapabilityTag.NOMINAL_IDENTITY), (ObservationTag.PARTIAL_VIEW,))
    def describe(self, sites: Sequence[RestatingSite], context: None) -> str: return f'`{sites[0].symbol}` raises `NotImplementedError` ({_listed((site.group for site in sites))}) — missing overrides will not fail at instantiation time.'

def _dataclass_factory_omits_defaulted_field_site_family_sites(parsed_module: ParsedModule) -> Iterator[RestatingSite]:
    if is_test_module_path(parsed_module.file_path) or 'dataclass' not in parsed_module.source:
        return
    for qual, cls_node in _iter_class_defs(parsed_module.module):
        if not _is_dataclass_class(cls_node):
            continue
        required_count, defaulted = (0, set())
        for stmt in cls_node.body:
            if not isinstance(stmt, ast.AnnAssign) or not (name := _leaf_name(stmt.target)):
                continue
            if _leaf_name(stmt.annotation.value if isinstance(stmt.annotation, ast.Subscript) else stmt.annotation) in _DC_NON_FIELD_TYPES:
                continue
            if not (values := optional_values(stmt)):
                required_count += 1
                continue
            if isinstance((val := values[0]), ast.Call) and _leaf_name(val.func) == _DC_FIELD_FN:
                if any((kw.arg == 'init' and isinstance(kw.value, ast.Constant) and (kw.value.value is False) for kw in val.keywords)):
                    continue
                if any((kw.arg in _DC_DEFAULT_KWS for kw in val.keywords)):
                    defaulted.add(name)
                else:
                    required_count += 1
            else:
                defaulted.add(name)
        if not defaulted or required_count + len(defaulted) < 2:
            continue
        for method in (s for s in cls_node.body if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef))):
            if method.name.startswith('__') and method.name.endswith('__') or method.name in _ZERO_ARG_FACTORY_NAMES:
                continue
            for call in (n for stmt in method.body for n in ast.walk(stmt) if isinstance(n, ast.Call) and _leaf_name(n.func) in {'cls', cls_node.name}):
                if not call.args and all((kw.arg for kw in call.keywords)) and (provided := {kw.arg for kw in call.keywords if kw.arg}) and (omitted := sorted(defaulted - provided)):
                    yield RestatingSite(parsed_module.file_path, call.lineno, f'{qual}.{method.name}', ', '.join(omitted), (f"omits {', '.join(omitted)}",))
DataclassFactoryOmitsDefaultedFieldSiteFamily = site_family('DataclassFactoryOmitsDefaultedFieldSiteFamily', _dataclass_factory_omits_defaulted_field_site_family_sites)

class DataclassFactoryOmitsDefaultedFieldDetector(SingleFamilyRestatedFactDetector):
    module_projection_family = DataclassFactoryOmitsDefaultedFieldSiteFamily
    restated = RestatedFact(fact='This same-type `@dataclass` factory or transform constructs the class by keyword arguments while silently omitting one or more declared defaulted fields, reverting them to defaults and risking invariant drift.', owner='Same-type dataclass builders and transforms should explicitly pass every declared field or derive from `self` via `dataclasses.replace(self, ...)`.', factoring='Pass the omitted defaulted field(s) explicitly in the `cls(...)` / `Class(...)` call, or use `dataclasses.replace(self, ...)` for instance transforms.')
    finding_spec = restated.spec(PatternId.DATACLASS_FACTORY_OMITS_DEFAULTED_FIELD, 'Same-type dataclass factory silently omits defaulted field(s)', 'explicit forwarding of all dataclass fields or `dataclasses.replace(...)`', 'same-type keyword constructor omits declared defaulted field(s)', (CapabilityTag.FAIL_LOUD_CONTRACTS, CapabilityTag.AUTHORITATIVE_DISPATCH), (ObservationTag.PARTIAL_VIEW,))
    def describe(self, sites: Sequence[RestatingSite], context: None) -> str: return f'`{sites[0].symbol}` constructs its own dataclass while omitting defaulted field(s) {_listed((site.group for site in sites))} — this silently drops those fields back to defaults.'

def _node_shape_token(node: ast.AST) -> str:
    match node:
        case ast.Attribute(): return f'Attr:{node.attr}'
        case ast.Call(): return f'Call:{name}' if (name := _leaf_name(node.func)) else 'Call'
        case ast.Compare(): return f"Cmp:{','.join((type(op).__name__ for op in node.ops))}"
    return type(node).__name__

def _intra_class_near_duplicate_sibling_site_family_sites(parsed_module: ParsedModule) -> Iterator[RestatingSite]:
    if is_test_module_path(parsed_module.file_path):
        return
    for qual, cls_node in _iter_class_defs(parsed_module.module):
        candidates: list[tuple[_FunctionNode, set[tuple[str, str, str]]]] = []
        for method in (s for s in cls_node.body if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef))):
            if method.name.startswith('__') and method.name.endswith('__') or (method.end_lineno or method.lineno) - method.lineno + 1 < _MIN_SIBLING_LINES:
                continue
            body = [stmt for stmt in method.body if not is_docstring_statement(stmt)]
            if len(body) + sum((1 for stmt in body for child in ast.walk(stmt) if isinstance(child, _COUNTED_STMT_TYPES))) < _MIN_SIBLING_STMTS:
                continue
            tokens = [_node_shape_token(node) for stmt in body for node in ast.walk(stmt)]
            if len((shingles := ({(tokens[i], tokens[i + 1], tokens[i + 2]) for i in range(len(tokens) - 2)} if len(tokens) >= 3 else set()))) >= _MIN_SIBLING_SHARED_SHINGLES:
                candidates.append((method, shingles))
        for idx, (m_a, sh_a) in enumerate(candidates):
            for m_b, sh_b in candidates[idx + 1:]:
                if not (union_len := len(sh_a | sh_b)):
                    continue
                shared, jaccard, min_len = (len(sh_a & sh_b), len(sh_a & sh_b) / union_len, min(len(sh_a), len(sh_b)))
                if shared >= _MIN_SIBLING_SHARED_SHINGLES and jaccard >= _MIN_SIBLING_JACCARD or (shared >= 12 and jaccard >= 0.48 and ((shared / min_len if min_len else 0.0) >= 0.65)):
                    pct = round(jaccard * 100)
                    yield RestatingSite(parsed_module.file_path, m_a.lineno, f'{qual}.{m_a.name}', f'{m_b.name} ({pct}% structural overlap)', (f'matches {m_b.name} ({pct}%)',))
IntraClassNearDuplicateSiblingSiteFamily = site_family('IntraClassNearDuplicateSiblingSiteFamily', _intra_class_near_duplicate_sibling_site_family_sites)

class IntraClassNearDuplicateSiblingDetector(SingleFamilyRestatedFactDetector):
    module_projection_family = IntraClassNearDuplicateSiblingSiteFamily
    restated = RestatedFact(fact='These sibling methods on the same class execute near-identical multi-step control flow and attribute operations, so fixes to one branch silently drift from the other.', owner='Parameterize the shared state machine into one private helper on the class and let each sibling supply only the varying step or input adapter.', factoring='Extract the shared multi-step body into one helper method on the class and delegate both sibling methods to it.')
    finding_spec = restated.spec(PatternId.INTRA_CLASS_NEAR_DUPLICATE_SIBLING_METHODS, 'Intra-class near-duplicate sibling methods', 'single parameterized helper method on the class', 'two substantial sibling methods share >=72% structural AST shape', (CapabilityTag.AUTHORITATIVE_DISPATCH, CapabilityTag.NOMINAL_IDENTITY), (ObservationTag.PARTIAL_VIEW,))
    def describe(self, sites: Sequence[RestatingSite], context: None) -> str: return f'`{sites[0].symbol}` duplicates the control-flow body of sibling method(s) {_listed((site.group for site in sites))} — parameterize the shared state machine into one helper.'

def _bound_source_pair(expr: ast.AST) -> tuple[str, str] | None:
    match expr:
        case ast.Attribute(): return (recv, expr.attr) if (recv := _leaf_name(expr.value)) and recv not in {'self', 'cls'} else None
        case ast.Call(): return _bound_source_pair(expr.func)
    return None

def _collect_bound_sources_in_expr(expr: ast.AST, bindings: dict[str, tuple[str, str]], order_aliases: dict[str, tuple[tuple[str, str], ...]], out: dict[str, set[str]]) -> None:
    for node in ast.walk(expr):
        if (pair := _bound_source_pair(node)) is not None: out[pair[0]].add(pair[1])
        elif (name := _leaf_name(node)) in bindings: out[bindings[name][0]].add(bindings[name][1])
        elif name in order_aliases:
            for recv, attr in order_aliases[name]: out[recv].add(attr)

def _contains_order_compare(expr: ast.AST, order_aliases: dict[str, tuple[tuple[str, str], ...]]) -> bool:
    return any(((isinstance(n, ast.Compare) and any((isinstance(op, _ORDER_OP_TYPES) for op in n.ops))) or (_leaf_name(n) in order_aliases) for n in ast.walk(expr)))

def _split_predicate_feature_envy_site_family_sites(parsed_module: ParsedModule) -> Iterator[RestatingSite]:
    if is_test_module_path(parsed_module.file_path):
        return
    by_attr_sig: dict[tuple[str, ...], list[tuple[int, str, str]]] = defaultdict(list)
    funcs: list[tuple[str, _FunctionNode]] = [(s.name, s) for s in parsed_module.module.body if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef))]
    funcs.extend(((f'{qual}.{m.name}', m) for qual, cls_node in _iter_class_defs(parsed_module.module) for m in cls_node.body if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))))
    for qual_fn, fn_node in funcs:
        fn_nodes = tuple(ast.walk(fn_node))
        bindings: dict[str, tuple[str, str]] = {}
        for node in fn_nodes:
            if isinstance(node, ast.Assign) and (pair := _bound_source_pair(node.value)) is not None:
                for target in node.targets:
                    if (name := _leaf_name(target)):
                        bindings[name] = pair
            elif isinstance(node, ast.AnnAssign) and (values := optional_values(node)) and ((pair := _bound_source_pair(values[0])) is not None) and (name := _leaf_name(node.target)):
                bindings[name] = pair
        order_aliases: dict[str, tuple[tuple[str, str], ...]] = {}
        for node in fn_nodes:
            if isinstance(node, ast.Assign) and _contains_order_compare(node.value, order_aliases):
                by_recv: dict[str, set[str]] = defaultdict(set)
                _collect_bound_sources_in_expr(node.value, bindings, order_aliases, by_recv)
                if (pairs := tuple(((recv, attr) for recv, attrs in sorted(by_recv.items()) for attr in sorted(attrs)))):
                    for target in node.targets:
                        if (name := _leaf_name(target)):
                            order_aliases[name] = pairs
        seen_in_fn: set[tuple[str, ...]] = set()
        for node in fn_nodes:
            if isinstance(node, ast.BoolOp) and len((order_branches := [val for val in node.values if _contains_order_compare(val, order_aliases)])) >= 2:
                by_recv = defaultdict(set)
                for branch_expr in order_branches:
                    _collect_bound_sources_in_expr(branch_expr, bindings, order_aliases, by_recv)
                for recv, attrs in by_recv.items():
                    if len(attrs) >= 2 and (sig := tuple(sorted(attrs))) not in seen_in_fn:
                        seen_in_fn.add(sig)
                        by_attr_sig[sig].append((node.lineno, qual_fn, recv))
    for attrs, occurrences in by_attr_sig.items():
        if len(occurrences) < 2:
            continue
        attr_label = ', '.join(attrs)
        for lineno, qual_fn, recv in occurrences:
            yield RestatingSite(parsed_module.file_path, lineno, qual_fn, f'{recv}.{{{attr_label}}} ({len(occurrences)} callers)', (f'inline predicate over {recv}.{{{attr_label}}}',))
SplitPredicateFeatureEnvySiteFamily = site_family('SplitPredicateFeatureEnvySiteFamily', _split_predicate_feature_envy_site_family_sites)

class SplitPredicateFeatureEnvyDetector(SingleFamilyRestatedFactDetector):
    module_projection_family = SplitPredicateFeatureEnvySiteFamily
    restated = RestatedFact(fact='Multiple callers pull the same scalar bounds out of one owner object and re-implement the same compound comparison inline instead of asking the owner via one predicate.', owner='Move the compound bound check into a single predicate method on the owner type so new invariants (such as a second cap dimension) apply everywhere automatically.', factoring='Add one predicate method on the owner object (e.g. `caps.exceeds(...)` / `caps.fits(...)`) and replace each inline compound comparison across callers with a call to it.')
    finding_spec = restated.spec(PatternId.SPLIT_PREDICATE_FEATURE_ENVY, 'Split-predicate / feature-envy invariant check across callers', 'single predicate method on the bound-owning object', 'multiple callers extract >=2 scalar bounds from one receiver and re-implement compound comparison', (CapabilityTag.AUTHORITATIVE_DISPATCH, CapabilityTag.NOMINAL_IDENTITY), (ObservationTag.PARTIAL_VIEW,))
    def describe(self, sites: Sequence[RestatingSite], context: None) -> str: return f'`{sites[0].symbol}` re-implements a compound bound predicate inline over {_listed((site.group for site in sites))} — move the check to one predicate method on the owner.'

__all__ = ['DataclassFactoryOmitsDefaultedFieldDetector', 'DataclassFactoryOmitsDefaultedFieldSiteFamily', 'IntraClassNearDuplicateSiblingDetector', 'IntraClassNearDuplicateSiblingSiteFamily', 'PseudoAbstractMethodDetector', 'PseudoAbstractMethodSiteFamily', 'SplitPredicateFeatureEnvyDetector', 'SplitPredicateFeatureEnvySiteFamily']
