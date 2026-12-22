from __future__ import annotations
import ast
import builtins
import inspect
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Self, TypeVar
from nominal_refactor_advisor.ast_projection import AstNameFamily, ExpressionReference
from nominal_refactor_advisor.ast_tools import CollectedFamily, ModuleSyntaxIndex, ParsedModule, ParsedModuleSet
from nominal_refactor_advisor.builtin_calls import BuiltinCallName
from nominal_refactor_advisor.class_families.declarative import declare_record
from nominal_refactor_advisor.class_index import CompactModuleClassProjectionFamily, module_import_aliases
from nominal_refactor_advisor.collection_algebra import sorted_tuple
from nominal_refactor_advisor.declared_root import DeclaredRoot
from nominal_refactor_advisor.detectors._base import CompactGroupedShapeIssueDetector, CompactMultiModuleProjectionDetectorMixin, CompactProjectionGroups, DetectorConfig, FocusedCompactScopeContext, IssueDetector, PerModuleIssueDetector, RequireAnyTargetProjectionMixin, _typed_family_items, finding_spec_template
from nominal_refactor_advisor.models import AggregateSiteCountMetrics, ForeignTypeSwitchMetrics, RefactorFinding, RepeatedModuleExpressionMetrics
from nominal_refactor_advisor.observation_families import ModuleExpressionShapeFamily, TypeTestModuleFamily
from nominal_refactor_advisor.observation_shapes import DeclaredClassScope, ModuleExpressionShape, TypeTestModule, TypeTestShape
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.refactors.finding_recipes import SourceDesignLeadRecipeSynthesizer
from nominal_refactor_advisor.refactors.repeated_literal_roster import RepeatedLiteralRosterFindingRecipeSynthesizer
from nominal_refactor_advisor.refactors.repeated_module_expression import RepeatedModuleExpressionFindingRecipeSynthesizer
from nominal_refactor_advisor.semantic_algebra import UndirectedGraph, VertexIndexEdge
from nominal_refactor_advisor.source_location import SourceLocation
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag
T = TypeVar('T')
DIVERGENCE_LISTING_LIMIT = 8
_UNAMBIGUOUS_JIT_KERNEL_DECORATORS = AstNameFamily.from_names(frozenset({'njit', 'guvectorize', 'cfunc', 'stencil'}))
_QUALIFIED_JIT_KERNEL_DECORATORS: frozenset[str] = frozenset({'numba.jit', 'numba.njit', 'numba.vectorize', 'numba.guvectorize', 'numba.cfunc', 'numba.stencil', 'numba.cuda.jit', 'triton.jit', 'jax.jit', 'taichi.kernel'})
_EXPRESSION_KEY_TOKEN_RE = re.compile("(?:attr|id)='([^']+)'")

def _resolved_decorator_name(decorator: ast.expr, import_aliases: Mapping[str, str]) -> str:
    target = decorator.func if isinstance(decorator, ast.Call) else decorator
    chain = ExpressionReference.decoded(target).attribute_chain
    return '.'.join((import_aliases.get(chain[0], chain[0]), *chain[1:])) if chain else ''

def _jit_kernel_function_indices(module: ParsedModule, index: ModuleSyntaxIndex) -> frozenset[int]:
    decorated = [(fn_index, tuple(fn_node.decorator_list)) for fn_index, fn_node in (*index.indexed_nodes_of_type(ast.FunctionDef), *index.indexed_nodes_of_type(ast.AsyncFunctionDef)) if fn_node.decorator_list]
    if not decorated: return frozenset()
    aliases = module_import_aliases(module)
    return frozenset((fn_index for fn_index, decorators in decorated if any((_UNAMBIGUOUS_JIT_KERNEL_DECORATORS.matches(d) or _resolved_decorator_name(d, aliases) in _QUALIFIED_JIT_KERNEL_DECORATORS for d in decorators))))

class LongConditionFactoringLeadDetector(PerModuleIssueDetector, SourceDesignLeadRecipeSynthesizer):
    source_change_reason = 'trace each boolean term to its owner and fold into a named method or rule family while preserving short-circuit order and effects'
    finding_spec = finding_spec_template(PatternId.SOURCE_BACKED_CONDITION_LEAD, 'Long boolean decision splits an owned predicate across inline terms', "A long decision usually restates an owned state check, probes another object's state, or fuses independent rules into one anonymous boolean. Trace the terms to their owner and replace with a named method or rule family while preserving Python's short-circuit order and effects.", 'collapse into an owned method or rule family once short-circuit order and effects are traced', 'three or more direct boolean terms in one original if/while decision test', (CapabilityTag.PROVENANCE,), (ObservationTag.PARTIAL_VIEW,))

    def _findings_for_module(self, module: ParsedModule, config: DetectorConfig) -> list[RefactorFinding]:
        index = module.syntax_index
        jit_functions = _jit_kernel_function_indices(module, index)
        findings: list[RefactorFinding] = []
        for node_index, node in sorted((*index.indexed_nodes_of_type(ast.If), *index.indexed_nodes_of_type(ast.While))):
            if jit_functions and any((fi in jit_functions for fi in index.scopes[index.scope_ids[node_index]].function_node_indices)) or not isinstance((test := node.test), ast.BoolOp) or len(test.values) < 3: continue
            symbol = index.lexical_symbol(node_index)
            original_terms = tuple((module.source_segment(term) or ast.unparse(term) for term in test.values))
            op_name = 'and' if isinstance(test.op, ast.And) else 'or'
            findings.append(self.build_finding(f'decision in {symbol} has {len(original_terms)} direct {op_name} terms in source order {original_terms}; trace the owning class and fold into a named method or rule family while preserving short-circuit effects.', (SourceLocation(module.file_path, node.lineno, symbol),)))
        return findings
RepeatedLiteralRosterMetrics = declare_record('RepeatedLiteralRosterMetrics', [('module_name', 'str'), ('container_kind', 'str'), ('literals', 'tuple[str, ...]')], _bases=(AggregateSiteCountMetrics,), namespace={'aggregate_identity_key': lambda self: f'roster={self.module_name}:{self.container_kind}:{self.literals!r}', 'action_key_child_subject': lambda self: f'{self.container_kind}:{self.literals!r}'})

class RepeatedLiteralRosterLeadDetector(RepeatedLiteralRosterFindingRecipeSynthesizer, PerModuleIssueDetector):
    finding_spec = finding_spec_template(PatternId.SOURCE_BACKED_ROSTER_LEAD, 'Repeated literal roster duplicates membership outside its owner', 'Identical local literal containers restate one family, capability, or schema across sites. Derive them from the owning family or hoist them to one declared constant.', 'derive from the owning family or hoist to one shared constant', 'two or more literal string containers of at least three values (at least two distinct) with identical values and container kind within a module', (CapabilityTag.PROVENANCE,), (ObservationTag.PARTIAL_VIEW,))

    @staticmethod
    def _enclosing_top_stmt_index(module: ParsedModule, node: ast.AST, top_stmt_indices: dict[ast.stmt, int]) -> tuple[int, bool]:
        parent_by_node = module.syntax_index.parent_by_node
        current: ast.AST = node
        hops = 0
        while (parent := parent_by_node.get(current)) is not None:
            if parent in top_stmt_indices: return (top_stmt_indices[parent], hops >= 1)
            current = parent
            hops += 1
        return (-1, False)

    def _findings_for_module(self, module: ParsedModule, config: DetectorConfig) -> list[RefactorFinding]:
        index = module.syntax_index
        assignments: set[ast.AST] = {*(n for _, n in index.indexed_nodes_of_type(ast.Assign)), *(n for _, n in index.indexed_nodes_of_type(ast.AnnAssign))}
        allowed: set[ast.AST] = assignments | {*(n for _, n in index.indexed_nodes_of_type(ast.Import)), *(n for _, n in index.indexed_nodes_of_type(ast.ImportFrom))}
        body = module.module.body[1:] if ast.get_docstring(module.module, clean=False) is not None else module.module.body
        is_data_doc = any((s in assignments for s in body)) and all((s in allowed for s in body))
        top_stmt_indices = {stmt: idx for idx, stmt in enumerate(module.module.body)}
        literal_slices = {sub.slice for _, sub in index.indexed_nodes_of_type(ast.Subscript) if ExpressionReference.decoded(sub.value).terminal_name == 'Literal'}
        groups: dict[tuple[str, tuple[str, ...]], list[tuple[SourceLocation, int, bool]]] = defaultdict(list)
        for node_index, node in sorted((*index.indexed_nodes_of_type(ast.Set), *index.indexed_nodes_of_type(ast.Tuple), *index.indexed_nodes_of_type(ast.List))):
            if node in literal_slices or len((values := node.elts)) < 2 or (not all((isinstance(v, ast.Constant) and isinstance(v.value, str) for v in values))): continue
            literals = tuple((v.value for v in values))
            distinct = set(literals)
            if len(distinct) < 2: continue
            if isinstance(node, ast.Set):
                if len(distinct) != len(literals): continue
                literals = tuple(sorted(literals))
            kind = type(node).__name__
            stmt_idx, is_nested = self._enclosing_top_stmt_index(module, node, top_stmt_indices)
            groups[kind, literals].append((SourceLocation(module.file_path, node.lineno, index.lexical_symbol(node_index)), stmt_idx, is_nested))
        findings: list[RefactorFinding] = []
        for (kind, literals), entries in groups.items():
            if len(entries) < 2 or (is_data_doc and all((n for _, _, n in entries)) and (len({si for _, si, _ in entries}) == 1)): continue
            sites = tuple((loc for loc, _, _ in entries))
            findings.append(self.build_finding(f'{module.path} repeats {kind} literals {literals} at original source lines {tuple((s.line for s in sites))}; classify as family, capability, schema or unrelated and collapse into one declared owner or constant.', sites, metrics=RepeatedLiteralRosterMetrics(site_count=len(sites), module_name=module.module_name, container_kind=kind, literals=literals)))
        return findings

class RepeatedModuleExpressionLeadDetector(RequireAnyTargetProjectionMixin, RepeatedModuleExpressionFindingRecipeSynthesizer, CompactGroupedShapeIssueDetector[ModuleExpressionShape, str]):
    module_projection_family = ModuleExpressionShapeFamily
    supports_focused_report_scope = True
    finding_spec = finding_spec_template(PatternId.SOURCE_BACKED_MODULE_EXPRESSION_LEAD, 'Repeated module expression duplicates one owned value across sites', 'An expression computed only from imported modules and constants, written out at several sites, restates one value each time. Hoist it to one named declaration owned by the domain concept.', 'hoist repeated module expression to one shared declaration', 'one maximal expression over imported-module attributes and constants at or above the configured site count across the scanned modules', (CapabilityTag.PROVENANCE,), (ObservationTag.PARTIAL_VIEW,))

    @classmethod
    def focused_context_modules_by_family(cls, scope_context: FocusedCompactScopeContext) -> Mapping[type[CollectedFamily], frozenset[str] | None] | None:
        target_shapes = tuple((s for s in scope_context.target_items_by_family.get(ModuleExpressionShapeFamily, ()) if isinstance(s, ModuleExpressionShape)))
        if not target_shapes: return {}
        token_groups = tuple((tuple(dict.fromkeys(_EXPRESSION_KEY_TOKEN_RE.findall(k))) for k in frozenset((s.expression_key for s in target_shapes))))
        req_mods = set(scope_context.target_module_names)
        for mod_name, source in scope_context.sources_by_mod.items():
            if mod_name not in req_mods and any((tokens and all((tok in source for tok in tokens)) for tokens in token_groups)): req_mods.add(mod_name)
        return {ModuleExpressionShapeFamily: frozenset(req_mods)}

    def _collect_shapes(self, modules: ParsedModuleSet, config: DetectorConfig) -> list[ModuleExpressionShape]:
        return [s for m in modules for s in _typed_family_items(m, ModuleExpressionShapeFamily, ModuleExpressionShape)]

    def _group_key(self, shape: ModuleExpressionShape) -> str:
        return shape.expression_key

    def _finding_from_group(self, shapes: tuple[ModuleExpressionShape, ...], config: DetectorConfig) -> RefactorFinding | None:
        if len(shapes) < config.min_repeated_module_expression_sites: return None
        sites = sorted(shapes, key=lambda s: (s.file_path, s.lineno))
        modules = {s.file_path for s in sites}
        return self.build_finding(f'`{sites[0].expression_text}` is written out at {len(sites)} sites in {len(modules)} module(s); declare one shared owner for this value and import it instead of repeating the expression.', tuple((SourceLocation(s.file_path, s.lineno, s.symbol) for s in sites)), metrics=RepeatedModuleExpressionMetrics(site_count=len(sites), expression_key=sites[0].expression_key, module_count=len(modules)))

@dataclass(frozen=True)
class ForeignTypeCohortMetrics(ForeignTypeSwitchMetrics):
    type_names: tuple[str, ...]

    def aggregate_identity_key(self) -> str:
        return f'{super().aggregate_identity_key()};types={self.type_names!r}'

def _counted_list(entries: Sequence[tuple[T, int]], render: Callable[[T], str], noun: str) -> str:
    shown = entries[:DIVERGENCE_LISTING_LIMIT]
    text = '; '.join((f'{render(item)} x{count}' for item, count in shown))
    return f'{text}; and {hidden} more {noun}' if (hidden := (len(entries) - len(shown))) else text

def _type_set_text(type_set: tuple[str, ...]) -> str:
    return '`' + ' | '.join(type_set) + '`'

@dataclass(frozen=True)
class ForeignClassRelations:
    twins_by_name: Mapping[str, frozenset[str]]
    classes_by_name: Mapping[str, type]
    unresolved_names: frozenset[str]

    @classmethod
    def from_type_sets(cls, type_sets: Iterable[tuple[str, ...]]) -> Self:
        names = {name for ts in type_sets for name in ts}
        classes_by_name: dict[str, type] = {}
        names_by_shape: dict[tuple[object, ...], set[str]] = defaultdict(set)
        for name in names:
            mod_name, _, attr = name.rpartition('.')
            mod = sys.modules.get(mod_name)
            if mod is not None and isinstance((declared := vars(mod).get(attr)), type):
                classes_by_name[name] = declared
                if (mfields := vars(declared).get('__match_args__', ())):
                    shape = (declared.__bases__, mfields, tuple(((fn, repr(ft)) for fn, ft in inspect.get_annotations(declared).items())))
                    names_by_shape[shape].add(name)
        twins = {n: frozenset(ns - {n}) for ns in names_by_shape.values() if len(ns) > 1 for n in ns}
        return cls(twins, classes_by_name, frozenset(names - classes_by_name.keys()))

    def groups(self, sites: tuple[TypeTestShape, ...]) -> tuple[tuple[TypeTestShape, ...], ...]:
        if self.unresolved_names: return (sites,)
        classes: list[type] = []
        positions: dict[int, int] = {}
        for declared in self.classes_by_name.values():
            if id(declared) not in positions:
                positions[id(declared)] = len(classes)
                classes.append(declared)
        cedges: set[VertexIndexEdge] = set()
        for idx, declared in enumerate(classes):
            for base in declared.__bases__:
                if base is object: continue
                if id(base) not in positions:
                    positions[id(base)] = len(classes)
                    classes.append(base)
                cedges.add(VertexIndexEdge.from_indices(idx, positions[id(base)]))
        nominal_families = {id(d): ci for ci, comp in enumerate(UndirectedGraph(tuple(classes), tuple(cedges)).connected_components) for d in comp}
        first_by_id: dict[object, int] = {}
        edges: set[VertexIndexEdge] = set()
        for idx, site in enumerate(sites):
            identities: list[object] = list(site.type_names)
            if site.subject: identities.append((site.file_path, site.symbol, site.subject))
            identities.extend((nominal_families[id(self.classes_by_name[n])] for n in site.type_names))
            edges.update((VertexIndexEdge.from_indices(first, idx) for ident in identities if (first := first_by_id.setdefault(ident, idx)) != idx))
        return UndirectedGraph(sites, tuple(edges)).connected_components

    def misses(self, type_sets: Iterable[tuple[str, ...]]) -> tuple[tuple[tuple[str, ...], tuple[str, ...]], ...]:
        return tuple(((ts, missing) for ts in sorted(type_sets) if (missing := sorted_tuple({t for n in ts for t in self.twins_by_name.get(n, ())} - set(ts)))))

class ForeignTypeSwitchDetector(CompactMultiModuleProjectionDetectorMixin, IssueDetector, SourceDesignLeadRecipeSynthesizer):
    source_change_reason = 'decide whether these foreign type tests form a closed domain family and assign an owner in source'
    module_projection_families = (TypeTestModuleFamily, CompactModuleClassProjectionFamily)
    supports_focused_report_scope = True
    finding_spec = finding_spec_template(PatternId.FOREIGN_TYPE_SWITCH_LEAD, 'Foreign type tests raise a family-ownership question', 'Several sites test related foreign classes or have unavailable class-relation evidence. Determine the admitted domain and its boundary owner before treating the tests as one closed family.', 'trace the admitted foreign domain and its owner; closedness and migration remain OPEN', 'foreign type tests connected by a tested class, lexical subject or known non-object ancestor; unavailable declarations remain an OPEN namespace lead', (CapabilityTag.PROVENANCE,), (ObservationTag.PARTIAL_VIEW,))

    @classmethod
    def focused_context_modules_by_family(cls, scope_context: FocusedCompactScopeContext) -> Mapping[type[CollectedFamily], frozenset[str] | None] | None:
        scope = DeclaredClassScope(tuple(scope_context.sources_by_mod))
        repo_roots = {r for p in scope_context.roots if (r := DeclaredRoot.enclosing_repo_root(p)) is not None}
        if not repo_roots: repo_roots = {r for fp in scope_context.target_file_paths if (r := DeclaredRoot.enclosing_repo_root(Path(fp))) is not None}
        local_cache: dict[str, bool] = {}

        def _is_external(owner: str) -> bool:
            if not owner: return False
            if (cached := local_cache.get(owner)) is None:
                cached = any((DeclaredRoot.module_file(r, owner) is not None for r in repo_roots))
                local_cache[owner] = cached
            return not cached
        target_owners = {owner for item in scope_context.target_items_by_family.get(TypeTestModuleFamily, ()) if isinstance(item, TypeTestModule) for shape in item.sites if len(shape.owners) == 1 and shape.is_foreign_to(scope) and _is_external((owner := next(iter(shape.owners))))}
        if not target_owners: return {}
        builtins_owner = builtins.__name__
        needs_builtins = builtins_owner in target_owners
        owner_tokens = sorted({o.partition('.')[0] for o in target_owners if o != builtins_owner})
        owner_re = re.compile('\\b(?:' + '|'.join((re.escape(t) for t in owner_tokens)) + ')\\b') if owner_tokens else None
        test_tokens = (BuiltinCallName.ISINSTANCE.value, BuiltinCallName.ISSUBCLASS.value, f'{BuiltinCallName.TYPE.value}(', 'match ')
        req_mods = set(scope_context.target_module_names)
        for mod_name, source in scope_context.sources_by_mod.items():
            if mod_name not in req_mods and any((t in source for t in test_tokens)) and (needs_builtins or (owner_re is not None and owner_re.search(source) is not None)): req_mods.add(mod_name)
        return {TypeTestModuleFamily: frozenset(req_mods)}

    def _findings_from_compact_projection_groups_context(self, projections_by_family: CompactProjectionGroups, context: object | None, config: DetectorConfig) -> list[RefactorFinding]:
        tt_mods = TypeTestModuleFamily.modules_in(projections_by_family)
        scope = DeclaredClassScope(tuple((p.module_name for p in CompactModuleClassProjectionFamily.modules_in(projections_by_family))))
        repo_roots = {r for p in tt_mods for s in p.sites[:1] if (r := DeclaredRoot.enclosing_repo_root(Path(s.file_path))) is not None}
        groups: dict[str, list[TypeTestShape]] = defaultdict(list)
        for proj in tt_mods:
            for shape in proj.sites:
                if len(shape.owners) == 1 and shape.is_foreign_to(scope) and (owner := next(iter(shape.owners))) and (not any((DeclaredRoot.module_file(r, owner) is not None for r in repo_roots))): groups[owner].append(shape)
        findings: list[RefactorFinding] = []
        for owner, shapes in groups.items():
            rels = ForeignClassRelations.from_type_sets((s.type_names for s in shapes))
            findings.extend((f for cohort in rels.groups(tuple(shapes)) if (f := self._finding_from_group(owner, cohort, rels, config)) is not None))
        return findings

    def _finding_from_group(self, owner: str, shapes: tuple[TypeTestShape, ...], relations: ForeignClassRelations, config: DetectorConfig) -> RefactorFinding | None:
        if len(shapes) < config.min_foreign_type_switch_sites: return None
        sites = sorted(shapes, key=lambda s: (s.file_path, s.lineno))
        type_sets = Counter((s.type_names for s in sites))
        modules = {s.file_path for s in sites}
        lines = [f'{len(sites)} type tests (isinstance/issubclass, class patterns, type(x) is C) in {len(modules)} module(s) test classes of `{owner}`, which this repository does not declare. Type sets seen: ' + _counted_list(type_sets.most_common(), _type_set_text, 'type sets') + '. Closedness, the admitted domain and its boundary owner remain OPEN.']
        if relations.unresolved_names: lines.append('Class relationships are unavailable for ' + _type_set_text(tuple(sorted(relations.unresolved_names))) + '; a shared module is provenance, not proof of one family.')
        else: lines.append('Sites connect through an identical tested class, one lexical tested subject, or a shared declared non-object ancestor. This connection does not prove a closed family or a required migration.')
        if (misses := relations.misses(type_sets)): lines.append(f'{sum((type_sets[ts] for ts, _ in misses))} sites test a class without its same-shape twin (possible missed case): ' + _counted_list(sorted(((m, type_sets[m[0]]) for m in misses), key=lambda i: -i[1]), lambda m: f'{_type_set_text(m[0])} without {_type_set_text(m[1])}', 'type sets'))
        return self.build_finding('\n'.join(lines), tuple((SourceLocation(s.file_path, s.lineno, s.symbol) for s in sites)), metrics=ForeignTypeCohortMetrics(foreign_owner=owner, type_names=tuple(sorted({n for s in sites for n in s.type_names})), site_count=len(sites), module_count=len(modules)))
