from __future__ import annotations
from nominal_refactor_advisor.restated_fact_observations import site_family, restating_site
from nominal_refactor_advisor.ast_tools import collected_family
from nominal_refactor_advisor.ast_tools import _site_items_have_sites
from nominal_refactor_advisor.import_cycle_cuts import CycleCutEdge
import ast
import math
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from functools import cached_property
from nominal_refactor_advisor.ast_annotation_types import _dotted_name, _extract_imports, _parse_annotation_expr
from nominal_refactor_advisor.ast_field_decoders import declared_annotations, match_guards, match_patterns, optional_values
from nominal_refactor_advisor.ast_projection import ExpressionReference, visit_children
from nominal_refactor_advisor.ast_tools import CollectedFamily, CollectedFamilyCacheContext, ParsedModule, ParsedModuleSet, ScanCache, suspend_cyclic_gc, walk_function_body_nodes
from nominal_refactor_advisor.class_identity_observations import DeclaredIdentities, InstalledDeclaredIdentityFamily
from nominal_refactor_advisor.class_index import CompactClassFamilyIndex, CompactClassReferenceResolver, CompactModuleClassProjectionFamily
from nominal_refactor_advisor.class_overlap import ClassOverlapVerdicts
from nominal_refactor_advisor.codemod_authority_claims import ast_target_authority_claim_from_target
from nominal_refactor_advisor.codemod_preflight import CodemodOperationPreflightError
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot, FindingRecipeActionKey, FindingRecipeEvaluation, RefactorRecipe
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext, ResolvedClassTarget
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.detectors._base import CandidateFindingRenderer, CompactClassIndexMultiProjectionDetector, CompactClassRepositoryContext, CompactMultiModuleProjectionDetectorMixin, CompactProjectionGroups, DetectorConfig, FocusedCompactScopeContext, IssueDetector, finding_spec_template
from nominal_refactor_advisor.detectors._class_overlap import FocusedClassOverlapDetectorBase, _focused_header_overlap_state, _hydrate_overlap_verdicts
from nominal_refactor_advisor.detectors._hidden_imports import CompactHiddenImportCandidateDetector
from nominal_refactor_advisor.detectors._restated_facts import RestatedFact, SingleFamilyRestatedFactDetector
from nominal_refactor_advisor.foreign_family import FunctionDefinition, ast_within
from nominal_refactor_advisor.hidden_imports import CompactHiddenImportPlan, HiddenImportModuleFamily
from nominal_refactor_advisor.models import DeclaredBasePickMetrics, FindingMetrics, HiddenImportCycleMetrics, ImpactDelta, RefactorFinding
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.observation_shapes import LinenoSymbolObservationMixin, RestatingSite
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.product_factorization import ProductFactorizationCandidate, focused_product_factorization_seed_symbols, product_factorization_candidates
from nominal_refactor_advisor.refactor_concepts import ClassBodyCompositionConcept, NominalBoundaryConcept
from nominal_refactor_advisor.refactors.class_overlap import PrewarmSynthesizerMixin
from nominal_refactor_advisor.refactors.finding_recipes import FindingEvidenceActionKeysMixin, FindingRecipeSynthesizer, PrimaryEvidenceActionKeysMixin, SourceContextFindingRecipeSynthesizer, SourceDesignLeadRecipeSynthesizer
from nominal_refactor_advisor.refactors.hidden_import_cuts import HiddenImportCuts, HubCut, HubRetype, HubStays
from nominal_refactor_advisor.refactors.owner_default_literal_override import DropRedundantOwnerDefaultArgOperation, OwnerDefaultCallSiteSpec, OwnerDefaultConstant, owner_default_literal_override_site_matches_owner_default, _decode_scalar_literal, _extract_class_owner_defaults, _is_test_path
from nominal_refactor_advisor.refactors.product_mixins import plan_from_bundles
from nominal_refactor_advisor.refactors.type_only_readers import ContractBaseCandidate, DeclareContractBaseOperation
from nominal_refactor_advisor.relocation_escape_observations import FunctionNode, qualified, statements_after_docstring
from nominal_refactor_advisor.relocation_observations import scoped_definitions
from nominal_refactor_advisor.restated_fact_observations import RestatingSiteModule
from nominal_refactor_advisor.role_suffixes import AstNodeVisitorDispatch
from nominal_refactor_advisor.semantic_descent import SemanticAuthorityKind
from nominal_refactor_advisor.semantic_match import is_ast
from nominal_refactor_advisor.source_location import SourceLocation
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag
from nominal_refactor_advisor.type_checker_session import TypeErrors
from pathlib import Path
from typing import ClassVar
from nominal_refactor_advisor.import_cycle_cuts import ImportEdgeRecord

FALLS_THROUGH = '<falls through>'
'The branch of a literal a chain names no arm for and has no else: the code after it.'
REFUSES = '<refuses>'
'An else that raises: the literal set is closed.'
EXACT_COLOURING_LIMIT = 12
'Families up to this many literals are coloured exactly; larger ones greedily.'
DECODER_NAMES = frozenset({'decode', 'parse', 'from_wire', 'from_json', 'from_dict', 'load', 'loads', 'member_named'})
'Function names whose string tests read a foreign value: the one place strings belong.'
_AST_CLASS_NAMES: frozenset[str] = frozenset((name for name, value in vars(ast).items() if value.__class__ is type and issubclass(value, ast.AST)))
_AST_NODE_PRODUCERS: frozenset[str] = frozenset({'ast.parse'})
_AST_NODE_ITERATORS: frozenset[str] = frozenset({'ast.walk', 'ast.iter_child_nodes'})
_AST_WRAPPER_TYPES: frozenset[str] = frozenset({'Optional', 'Union', 'Annotated', 'ClassVar', 'Final'})
_AST_SEQUENCE_TYPES: frozenset[str] = frozenset({'list', 'tuple', 'set', 'frozenset', 'Sequence', 'MutableSequence', 'Iterable', 'Iterator', 'Collection', 'List', 'Tuple', 'Set', 'FrozenSet'})
_AST_STRING_FIELDS: frozenset[str] = frozenset({'name', 'id', 'attr', 'arg', 'asname', 'module', 'rest'})
class _StdlibAstModuleContext:
    def __init__(self, parsed_module: ParsedModule) -> None:
        self._imports = _extract_imports(parsed_module.module_name, parsed_module.module)
        self.imports_ast = any((target == 'ast' or target.startswith('ast.') for target in self._imports.values()))
        self._visitor_methods: set[int] = set()
        if self.imports_ast:
            for node in ast.walk(parsed_module.module):
                match node:
                    case ast.ClassDef(bases=bases, body=body) if any((self._resolves_target(base) in AstNodeVisitorDispatch.roots for base in bases)):
                        for stmt in body:
                            match stmt:
                                case ast.FunctionDef(name=name) | ast.AsyncFunctionDef(name=name) if AstNodeVisitorDispatch.dispatches(name) or name == 'generic_visit': self._visitor_methods.add(id(stmt))
    def _resolves_target(self, expr: ast.expr) -> str | None:
        if (dotted := _dotted_name(expr)) is None: return None
        head, sep, tail = dotted.partition('.')
        return None if (imported := self._imports.get(head)) is None else f'{imported}.{tail}' if sep else imported
    def is_ast_class_expr(self, expr: ast.expr) -> bool:
        match (resolved := _parse_annotation_expr(expr)):
            case ast.Tuple(elts=elts) if elts: return all((self.is_ast_class_expr(elt) for elt in elts))
            case ast.BinOp(op=ast.BitOr(), left=left, right=right):
                return self.is_ast_class_expr(right) if self._is_none_expr(left) else self.is_ast_class_expr(left) if self._is_none_expr(right) else self.is_ast_class_expr(left) and self.is_ast_class_expr(right)
            case ast.Subscript(value=base, slice=inner):
                if (leaf := (_dotted_name(base) or '').rpartition('.')[2]) in _AST_WRAPPER_TYPES:
                    match inner:
                        case ast.Tuple(elts=elts):
                            arms = [e for e in elts if not self._is_none_expr(e)]
                            return bool(elts) and self.is_ast_class_expr(elts[0]) if leaf == 'Annotated' else bool(arms) and all((self.is_ast_class_expr(a) for a in arms))
                    return self.is_ast_class_expr(inner)
                return False
        return False if (target := self._resolves_target(resolved)) is None or not target.startswith('ast.') else target.partition('.')[2] in _AST_CLASS_NAMES
    def is_ast_sequence_annotation(self, expr: ast.expr) -> bool:
        match _parse_annotation_expr(expr):
            case ast.Subscript(value=base, slice=inner):
                if (_dotted_name(base) or '').rpartition('.')[2] in _AST_SEQUENCE_TYPES:
                    match inner:
                        case ast.Tuple(elts=[first, ast.Constant(value=val)]) if val is Ellipsis: return self.is_ast_class_expr(first)
                        case ast.Tuple(elts=elts) if elts: return all((self.is_ast_class_expr(elt) for elt in elts))
                    return self.is_ast_class_expr(inner)
        return False
    @staticmethod
    def _is_none_expr(expr: ast.expr) -> bool:
        match expr:
            case ast.Constant(value=None) | ast.Name(id='None'): return True
        return False
    def initial_scope(self, function: ast.FunctionDef | ast.AsyncFunctionDef) -> tuple[frozenset[str], frozenset[str]]:
        if not self.imports_ast: return (frozenset(), frozenset())
        ast_vars: set[str] = set()
        ast_seqs: set[str] = set()
        for arg in (*function.args.posonlyargs, *function.args.args, *function.args.kwonlyargs):
            match arg:
                case ast.arg(annotation=None): continue
                case ast.arg(annotation=ann):
                    if self.is_ast_class_expr(ann): ast_vars.add(arg.arg)
                    elif self.is_ast_sequence_annotation(ann): ast_seqs.add(arg.arg)
        if id(function) in self._visitor_methods and len((positional := (*function.args.posonlyargs, *function.args.args))) >= 2: ast_vars.add(positional[1].arg)
        return (frozenset(ast_vars), frozenset(ast_seqs))
    def expr_is_ast_node(self, expr: ast.expr, ast_vars: frozenset[str]) -> bool:
        match expr:
            case ast.Name(id=name): return name in ast_vars
            case ast.Attribute(value=inner, attr=attr) if attr not in _AST_STRING_FIELDS: return self.expr_is_ast_node(inner, ast_vars)
            case ast.Call(func=fn): return self._resolves_target(fn) in _AST_NODE_PRODUCERS
        return False
    def expr_is_ast_sequence(self, expr: ast.expr, ast_vars: frozenset[str], ast_seqs: frozenset[str]) -> bool:
        match expr:
            case ast.Name(id=name): return name in ast_seqs
            case ast.Attribute(value=inner): return self.expr_is_ast_node(inner, ast_vars)
            case ast.Call(func=fn): return self._resolves_target(fn) in _AST_NODE_ITERATORS
        return False
    def narrowed_ast_vars(self, test: ast.expr) -> frozenset[str]:
        found: set[str] = set()
        stack = [test]
        while stack:
            match stack.pop():
                case ast.BoolOp(op=ast.And(), values=values): stack.extend(values)
                case ast.Call(func=ast.Name(id='isinstance'), args=[ast.Name(id=var_name), type_expr], keywords=[]) if self.is_ast_class_expr(type_expr): found.add(var_name)
        return frozenset(found)
    def match_case_ast_vars(self, subject: ast.expr, pattern: ast.pattern) -> frozenset[str]:
        found: set[str] = set()
        stack = [pattern]
        while stack:
            match (pat := stack.pop()):
                case ast.MatchClass(cls=cls_expr):
                    if self.is_ast_class_expr(cls_expr):
                        match subject:
                            case ast.Name(id=subj_name) if pat is pattern: found.add(subj_name)
                case ast.MatchAs(pattern=inner, name=bound) if inner is not None:
                    match inner:
                        case ast.MatchClass(cls=cls_expr) if self.is_ast_class_expr(cls_expr):
                            if bound: found.add(bound)
                            match subject:
                                case ast.Name(id=subj_name) if pat is pattern: found.add(subj_name)
                    stack.append(inner)
                case ast.MatchOr(patterns=alts) if alts:
                    if all((self._pattern_matches_ast_class(alt) for alt in alts)):
                        match subject:
                            case ast.Name(id=subj_name) if pat is pattern: found.add(subj_name)
        return frozenset(found)
    def _pattern_matches_ast_class(self, pat: ast.pattern) -> bool:
        match pat:
            case ast.MatchClass(cls=cls_expr): return self.is_ast_class_expr(cls_expr)
            case ast.MatchAs(pattern=inner) if inner is not None: return self._pattern_matches_ast_class(inner)
        return False
    def is_ast_attribute_subject(self, subject: ast.expr, ast_vars: frozenset[str]) -> bool:
        if not ast_vars: return False
        match subject:
            case ast.Attribute(value=receiver): return self.expr_is_ast_node(receiver, ast_vars)
        return False
def _behaviour(body: list[ast.stmt]) -> str: return FALLS_THROUGH if not body else ast.dump(ast.Module(body=body, type_ignores=[]), annotate_fields=False)
def _key(subject: ast.expr) -> str:
    match subject:
        case ast.Attribute(attr=attr): return attr
        case ast.Name(id=name): return name
        case ast.Call(func=ast.Attribute(attr='get'), args=[ast.Constant(value=str() as name), *_]): return name
        case ast.Subscript(slice=ast.Constant(value=str() as name)): return name
    return ''
def _raw_read(subject: ast.expr) -> bool:
    match subject:
        case ast.Subscript(slice=ast.Constant(value=str())): return True
        case ast.Call(func=ast.Attribute(attr='get'), args=[ast.Constant(value=str()), *_]): return True
    return False
def _builds_a_class(body: list[ast.stmt]) -> bool:
    match body:
        case [ast.Return(value=ast.Call(func=ast.Name(id=name)) | ast.Name(id=name))]: return name[:1].isupper()
    return False
def _literals(test: ast.expr) -> tuple[ast.expr, tuple[str, ...], bool] | None:
    match test:
        case ast.Compare(left=left, ops=[ast.Eq() | ast.NotEq() as op], comparators=[ast.Constant(value=str() as literal)]): return (left, (literal,), isinstance(op, ast.NotEq))
        case ast.Compare(left=ast.Constant(value=str() as literal), ops=[ast.Eq() | ast.NotEq() as op], comparators=[right]): return (right, (literal,), isinstance(op, ast.NotEq))
        case ast.Compare(left=left, ops=[ast.In() | ast.NotIn() as op], comparators=[ast.Tuple(elts=elements) | ast.Set(elts=elements) | ast.List(elts=elements)]):
            if (values := tuple((e.value for e in elements if isinstance(e, ast.Constant) and isinstance(e.value, str)))) and len(values) == len(elements): return (left, values, isinstance(op, ast.NotIn))
        case ast.Call(func=ast.Attribute(value=subject, attr='startswith'), args=[ast.Constant(value=str() as prefix)]): return (subject, (prefix + '*',), False)
    return None
@dataclass(frozen=True)
class StringKeySite(LinenoSymbolObservationMixin):
    file_path: str
    lineno: int
    symbol: str
    key: str
    subject: str
    arms: tuple[tuple[str, str], ...]
    default: str
    boundary: bool
    @property
    def closed(self): return self.default == REFUSES
    @property
    def location(self): return SourceLocation(self.file_path, self.lineno, self.symbol)
    @property
    def literals(self): return frozenset((literal for literal, _branch in self.arms))
    def branch(self, literal): return dict(self.arms).get(literal, self.default)
@dataclass(frozen=True)
class StringKeySiteModule:
    module_name: str
    sites: tuple[StringKeySite, ...]
def _iter_module_functions(stmts: list[ast.stmt]) -> Iterator[ast.FunctionDef | ast.AsyncFunctionDef]:
    stack: list[list[ast.stmt]] = [stmts]
    while stack:
        for stmt in stack.pop():
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                yield stmt
                stack.append(stmt.body)
            elif isinstance(stmt, ast.ClassDef): stack.append(stmt.body)
            elif isinstance(stmt, (ast.If, ast.For, ast.AsyncFor, ast.While)):
                stack.append(stmt.body)
                if stmt.orelse: stack.append(stmt.orelse)
            elif isinstance(stmt, (ast.With, ast.AsyncWith)): stack.append(stmt.body)
            elif isinstance(stmt, (ast.Try, ast.TryStar)):
                stack.append(stmt.body)
                stack.extend((handler.body for handler in stmt.handlers))
                if stmt.orelse: stack.append(stmt.orelse)
                if stmt.finalbody: stack.append(stmt.finalbody)
            elif isinstance(stmt, ast.Match): stack.extend((case.body for case in stmt.cases))
def _string_key_site_family_collect(parsed_module: ParsedModule) -> list[StringKeySiteModule]:
    return [StringKeySiteModule(parsed_module.module_name, tuple(_string_key_site_family_sites(parsed_module)))]
def _string_key_site_family_sites(parsed_module: ParsedModule) -> Iterator[StringKeySite]:
    ast_ctx = _StdlibAstModuleContext(parsed_module)
    for function in _iter_module_functions(parsed_module.module.body):
        decoder = function.name in DECODER_NAMES
        nested: set[int] = set()
        init_vars, init_seqs = ast_ctx.initial_scope(function)
        for node, ast_vars in _string_key_site_family__walk_statements(function.body, ast_ctx, init_vars, init_seqs):
            if isinstance(node, ast.If) and id(node) not in nested:
                site = _string_key_site_family_chain(parsed_module, function, node, nested, decoder, ast_ctx, ast_vars)
            elif isinstance(node, ast.Match):
                site = _string_key_site_family_matched(parsed_module, function, node, decoder, ast_ctx, ast_vars)
            else:
                continue
            if site is not None:
                yield site
def _string_key_site_family__walk_statements(body: list[ast.stmt], ast_ctx: _StdlibAstModuleContext, ast_vars: frozenset[str], ast_seqs: frozenset[str]) -> Iterator[tuple[ast.stmt, frozenset[str]]]:
    cur_vars = ast_vars
    cur_seqs = ast_seqs
    for stmt in body:
        match stmt:
            case ast.FunctionDef() | ast.AsyncFunctionDef() | ast.ClassDef():
                continue
            case ast.AnnAssign(target=ast.Name(id=name), annotation=ann):
                if ast_ctx.imports_ast:
                    if ast_ctx.is_ast_class_expr(ann):
                        cur_vars = cur_vars | {name}
                    elif ast_ctx.is_ast_sequence_annotation(ann):
                        cur_seqs = cur_seqs | {name}
            case ast.Assign(targets=[ast.Name(id=name)], value=value):
                if ast_ctx.imports_ast:
                    if ast_ctx.expr_is_ast_node(value, cur_vars):
                        cur_vars = cur_vars | {name}
                    elif ast_ctx.expr_is_ast_sequence(value, cur_vars, cur_seqs):
                        cur_seqs = cur_seqs | {name}
            case ast.If(test=test, body=if_body, orelse=orelse):
                yield (stmt, cur_vars)
                yield from _string_key_site_family__walk_statements(if_body, ast_ctx, cur_vars | ast_ctx.narrowed_ast_vars(test) if ast_ctx.imports_ast else cur_vars, cur_seqs)
                yield from _string_key_site_family__walk_statements(orelse, ast_ctx, cur_vars, cur_seqs)
            case ast.For(target=target, iter=iter_expr, body=loop_body, orelse=orelse) | ast.AsyncFor(target=target, iter=iter_expr, body=loop_body, orelse=orelse):
                loop_vars = cur_vars
                if ast_ctx.imports_ast and ast_ctx.expr_is_ast_sequence(iter_expr, cur_vars, cur_seqs):
                    match target:
                        case ast.Name(id=loop_name):
                            loop_vars = cur_vars | {loop_name}
                yield from _string_key_site_family__walk_statements(loop_body, ast_ctx, loop_vars, cur_seqs)
                yield from _string_key_site_family__walk_statements(orelse, ast_ctx, cur_vars, cur_seqs)
            case ast.While(body=loop_body, orelse=orelse):
                yield from _string_key_site_family__walk_statements(loop_body, ast_ctx, cur_vars, cur_seqs)
                yield from _string_key_site_family__walk_statements(orelse, ast_ctx, cur_vars, cur_seqs)
            case ast.With(body=with_body) | ast.AsyncWith(body=with_body):
                yield from _string_key_site_family__walk_statements(with_body, ast_ctx, cur_vars, cur_seqs)
            case ast.Try(body=try_body, handlers=handlers, orelse=orelse, finalbody=finalbody) | ast.TryStar(body=try_body, handlers=handlers, orelse=orelse, finalbody=finalbody):
                yield from _string_key_site_family__walk_statements(try_body, ast_ctx, cur_vars, cur_seqs)
                for handler in handlers:
                    yield from _string_key_site_family__walk_statements(handler.body, ast_ctx, cur_vars, cur_seqs)
                yield from _string_key_site_family__walk_statements(orelse, ast_ctx, cur_vars, cur_seqs)
                yield from _string_key_site_family__walk_statements(finalbody, ast_ctx, cur_vars, cur_seqs)
            case ast.Match(subject=subject, cases=cases):
                yield (stmt, cur_vars)
                for case in cases:
                    yield from _string_key_site_family__walk_statements(case.body, ast_ctx, cur_vars | ast_ctx.match_case_ast_vars(subject, case.pattern) if ast_ctx.imports_ast else cur_vars, cur_seqs)
def _string_key_site_family__site(parsed_module: ParsedModule, function: ast.FunctionDef | ast.AsyncFunctionDef, node: ast.stmt, subject: ast.expr, arms: list[tuple[str, list[ast.stmt]]], default: list[ast.stmt] | None, decoder: bool, ast_ctx: _StdlibAstModuleContext, ast_vars: frozenset[str]) -> StringKeySite | None:
    return None if not arms or not _key(subject) or ast_ctx.is_ast_attribute_subject(subject, ast_vars) else StringKeySite(file_path=parsed_module.file_path, lineno=node.lineno, symbol=f'{parsed_module.module_name}.{function.name}', key=_key(subject), subject=ast.unparse(subject), arms=tuple(sorted(((literal, _behaviour(body)) for literal, body in arms))), default=FALLS_THROUGH if default is None else REFUSES if len(default) == 1 and isinstance(default[0], ast.Raise) else _behaviour(default), boundary=decoder or _raw_read(subject) or all((_builds_a_class(body) for _literal, body in arms)))
def _string_key_site_family_chain(parsed_module: ParsedModule, function: ast.FunctionDef | ast.AsyncFunctionDef, node: ast.If, nested: set[int], decoder: bool, ast_ctx: _StdlibAstModuleContext, ast_vars: frozenset[str]) -> StringKeySite | None:
    arms: list[tuple[str, list[ast.stmt]]] = []
    subject_text: str | None = None
    subject: ast.expr | None = None
    current: ast.If | None = node
    default: list[ast.stmt] | None = None
    while current is not None:
        if (found := _literals(current.test)) is None or (found[2] and arms):
            default = [current]
            break
        tested, literals, negated = found
        if subject_text is None:
            subject_text, subject = (ast.unparse(tested), tested)
        elif ast.unparse(tested) != subject_text:
            default = [current]
            break
        if negated:
            arms.extend(((literal, current.orelse) for literal in literals))
            default = current.body
            break
        arms.extend(((literal, current.body) for literal in literals))
        nested.add(id(current))
        match current.orelse:
            case [ast.If() as following]:
                current = following
            case []:
                current = None
            case orelse:
                default, current = (orelse, None)
    return None if subject is None else _string_key_site_family__site(parsed_module, function, node, subject, arms, default, decoder, ast_ctx, ast_vars)
def _string_key_site_family_matched(parsed_module: ParsedModule, function: ast.FunctionDef | ast.AsyncFunctionDef, node: ast.Match, decoder: bool, ast_ctx: _StdlibAstModuleContext, ast_vars: frozenset[str]) -> StringKeySite | None:
    arms: list[tuple[str, list[ast.stmt]]] = []
    default: list[ast.stmt] | None = None
    for case in node.cases:
        if (literals := _string_key_site_family_pattern_literals(case.pattern)):
            arms.extend(((literal, case.body) for literal in literals))
        elif isinstance(case.pattern, ast.MatchAs) and (not match_patterns(case.pattern)) and (not match_guards(case)):
            default = case.body
    return _string_key_site_family__site(parsed_module, function, node, node.subject, arms, default, decoder, ast_ctx, ast_vars)
def _string_key_site_family_pattern_literals(pattern: ast.pattern) -> tuple[str, ...]:
    match pattern:
        case ast.MatchValue(value=ast.Constant(value=str() as literal)):
            return (literal,)
        case ast.MatchOr(patterns=patterns):
            return found if len((found := tuple((p.value.value for p in patterns if isinstance(p, ast.MatchValue) and isinstance(p.value, ast.Constant) and isinstance(p.value.value, str))))) == len(patterns) else ()
    return ()
StringKeySiteFamily = collected_family('StringKeySiteFamily', _string_key_site_family_collect, item_type=StringKeySiteModule, report_presence_predicate=_site_items_have_sites)
@dataclass(frozen=True)
class StringFamily:
    key: str
    sites: tuple[StringKeySite, ...]
    @classmethod
    def joined(cls, sites: Iterable[StringKeySite]) -> tuple[StringFamily, ...]:
        by_key: dict[str, list[StringKeySite]] = defaultdict(list)
        for site in sites: by_key[site.key].append(site)
        families = []
        for key, keyed in sorted(by_key.items()):
            parent = list(range(len(keyed)))
            def find(index: int) -> int:
                while parent[index] != index:
                    parent[index] = parent[parent[index]]
                    index = parent[index]
                return index
            owners: dict[tuple[str, str], int] = {}
            for index, site in enumerate(keyed):
                anchors = [('literal', literal) for literal in site.literals]
                if site.subject != site.key: anchors.append(('module', site.file_path))
                for anchor in anchors:
                    if anchor in owners: parent[find(index)] = find(owners[anchor])
                    else: owners[anchor] = index
            groups: dict[int, list[StringKeySite]] = defaultdict(list)
            for index, site in enumerate(keyed): groups[find(index)].append(site)
            families.extend((cls(key, tuple(sorted(group, key=lambda s: (s.file_path, s.lineno)))) for _root, group in sorted(groups.items())))
        return tuple(families)
    @cached_property
    def literals(self) -> tuple[str, ...]: return tuple(sorted(frozenset().union(*(site.literals for site in self.sites))))
    @cached_property
    def edges(self) -> frozenset[tuple[str, str]]: return frozenset(((first, second) for index, first in enumerate(self.literals) for second in self.literals[index + 1:] if any((site.branch(first) != site.branch(second) for site in self.sites))))
    @cached_property
    def members(self) -> tuple[tuple[str, ...], ...]:
        colours = self._colouring()
        groups: dict[int, list[str]] = defaultdict(list)
        for literal in self.literals: groups[colours[literal]].append(literal)
        return tuple(sorted((tuple(group) for group in groups.values())))
    @property
    def exact(self) -> bool: return len(self.literals) <= EXACT_COLOURING_LIMIT
    @cached_property
    def clique(self) -> int:
        neighbours = self._neighbours()
        best = 1 if self.literals else 0
        for start in self.literals:
            clique = [start]
            for literal in sorted(neighbours[start], key=lambda l: -len(neighbours[l])):
                if all((literal in neighbours[member] for member in clique)): clique.append(literal)
            best = max(best, len(clique))
        return best
    def _neighbours(self) -> dict[str, set[str]]:
        neighbours: dict[str, set[str]] = {literal: set() for literal in self.literals}
        for first, second in self.edges:
            neighbours[first].add(second)
            neighbours[second].add(first)
        return neighbours
    def _colouring(self) -> dict[str, int]:
        neighbours = self._neighbours()
        order = sorted(self.literals, key=lambda literal: (-len(neighbours[literal]), literal))
        greedy: dict[str, int] = {}
        for literal in order:
            used = {greedy[other] for other in neighbours[literal] if other in greedy}
            greedy[literal] = next((colour for colour in range(len(order) + 1) if colour not in used))
        if not self.exact: return greedy
        for count in range(self.clique, max(greedy.values(), default=-1) + 1):
            if (found := self._colour_with(order, neighbours, count, {})) is not None: return found
        return greedy
    def _colour_with(self, order: list[str], neighbours: dict[str, set[str]], count: int, given: dict[str, int]) -> dict[str, int] | None:
        if len(given) == len(order): return dict(given)
        literal = order[len(given)]
        used = {given[other] for other in neighbours[literal] if other in given}
        for colour in range(min(count, max(given.values(), default=-1) + 2)):
            if colour in used: continue
            given[literal] = colour
            if (found := self._colour_with(order, neighbours, count, given)) is not None: return found
            del given[literal]
        return None
    @property
    def merges(self) -> tuple[tuple[str, ...], ...]: return tuple((member for member in self.members if len(member) > 1))
    @property
    def boundary_share(self) -> float: return sum((site.boundary for site in self.sites)) / len(self.sites)
    @property
    def confidence(self) -> float: return 1.0 / (1.0 + math.exp(-(1.0 * math.log(len(self.sites)) + 0.5 * math.log(len(self.literals)) + (0.5 if any((site.closed for site in self.sites)) else 0.0) + (0.5 if self.merges else 0.0) - 3.0 * self.boundary_share)))
    @property
    def weight(self) -> int: return len(self.sites) * len(self.literals)
_REUSABLE_CONTEXT_ANNOTATIONS = frozenset({'Lock', 'RLock', 'Semaphore', 'BoundedSemaphore', 'Condition', 'Barrier', 'ExitStack', 'AsyncExitStack', 'AbstractContextManager', 'AbstractAsyncContextManager', 'ContextManager', 'AsyncContextManager', 'nullcontext'})
_REUSABLE_CONTEXT_NAMES = frozenset({'lock', 'mutex', 'semaphore', 'guard', 'stack', 'exit_stack', 'cm', 'ctx', 'context', 'context_manager', 'manager', 'scope'})
_CM_DECORATOR_NAMES = frozenset({'contextmanager', 'asynccontextmanager'})
def _shallow_borrowed_with_collector(_roots, param_names: frozenset[str]):
    (rebound_names): set[str] = set()
    (entered): list[tuple[ast.With | ast.AsyncWith, str]] = []
    def _record_with(node: ast.With | ast.AsyncWith) -> None:
        entered.extend(((node, name) for item in node.items if (name := ExpressionReference.decoded(item.context_expr).identifier) in param_names))
        visit_children(node, _visit)
    def _visit(_node):
        match _node:
            case ast.Lambda(): pass
            case ast.Assign() as node:
                rebound_names.update((name for target in node.targets if (name := ExpressionReference.decoded(target).identifier) in param_names))
                visit_children(node, _visit)
            case ast.AnnAssign() as node:
                if node.value and (name := ExpressionReference.decoded(node.target).identifier) in param_names: rebound_names.add(name)
                visit_children(node, _visit)
            case ast.NamedExpr() as node:
                if (name := ExpressionReference.decoded(node.target).identifier) in param_names: rebound_names.add(name)
                visit_children(node, _visit)
            case ast.With() as node: _record_with(node)
            case ast.AsyncWith() as node: _record_with(node)
            case ast.FunctionDef() | ast.AsyncFunctionDef() | ast.ClassDef(): return
            case _: visit_children(_node, _visit)
    for _item in _roots: _visit(_item)
    return (entered, rebound_names)
def _borrowed_context_manager_site_family_sites(parsed_module: ParsedModule) -> Iterator[RestatingSite]:
    if 'with ' not in parsed_module.source:
        return
    for definition in scoped_definitions(parsed_module):
        node = definition.node
        decorators = frozenset() if not node.decorator_list else frozenset((ast.unparse(decorator).split('(', 1)[0].rsplit('.', 1)[-1] for decorator in node.decorator_list))
        if node.name.startswith('test_') or decorators & _CM_DECORATOR_NAMES:
            continue
        has_receiver = is_ast(definition.owner, ast.ClassDef) and 'staticmethod' not in decorators
        eligible: dict[str, str] = {arg.arg: ann_leaf for pos, arg in enumerate((*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs)) if not (pos == 0 and has_receiver or arg.arg in _REUSABLE_CONTEXT_NAMES) if (ann_leaf := next((ast.unparse(annotation).split('[', 1)[0].rsplit('.', 1)[-1] for annotation in declared_annotations(arg)), '')) not in _REUSABLE_CONTEXT_ANNOTATIONS}
        if not eligible:
            continue
        _collector_entered, _collector_rebound_names = _shallow_borrowed_with_collector(node.body, frozenset(eligible))
        fn_symbol = definition.qualname
        seen_names: set[str] = set()
        for with_node, param_name in _collector_entered:
            if param_name in _collector_rebound_names or param_name in seen_names:
                continue
            seen_names.add(param_name)
            yield restating_site(parsed_module, with_node, fn_symbol, f'{fn_symbol}:{param_name}', (param_name, eligible[param_name]))
BorrowedContextManagerSiteFamily = site_family('BorrowedContextManagerSiteFamily', _borrowed_context_manager_site_family_sites)
class BorrowedContextManagerEntryDetector(SingleFamilyRestatedFactDetector):
    module_projection_family = BorrowedContextManagerSiteFamily
    restated = RestatedFact(fact="The function enters `with <param>:` (or `async with <param>:`) on a parameter it did not construct, invoking `__exit__` on return and silently closing or tearing down the caller's open handle.", owner="The owner of a context manager's lifecycle is the scope that constructs it (or an explicit sub-context factory like `param.reading()` / `param.transaction()`), never a callee borrowing an already-open handle.", factoring='Remove the borrowed `with <param>:` wrapper and use the already-open parameter directly (letting the constructing caller own `with`), or acquire a dedicated scoped handle via a method on the parameter.')
    finding_spec = restated.spec(PatternId.BORROWED_CONTEXT_MANAGER_ENTRY, 'Function enters `with` on a borrowed parameter', 'caller-owned resource lifecycle instead of entering `with` on a borrowed parameter', 'a non-test, non-@contextmanager function whose body executes `with <param>:` or `async with <param>:` on an un-reassigned non-receiver, non-lock parameter', (CapabilityTag.FAIL_LOUD_CONTRACTS, CapabilityTag.PROVENANCE), (ObservationTag.PARTIAL_VIEW,))
    def describe(self, sites: Sequence[RestatingSite], context: None) -> str:
        site = sites[0]
        param_name, ann_leaf = site.detail
        return f"`{site.symbol}` enters `with {param_name}` on borrowed parameter `{param_name}{(f': {ann_leaf}' if ann_leaf else '')}` without constructing it, invoking `__exit__` on the caller's handle."
_TRAMPOLINE_PREFIXES = ('handle_', 'when_has_', 'for_row_')
_MIN_TRAMPOLINE_PARAMS = 6
def _is_trampoline_method_name(name: str) -> bool: return name.startswith(_TRAMPOLINE_PREFIXES) or name == 'when_applicable' or (name.startswith('for_') and name.endswith('_kept'))
def _non_receiver_param_names(method: FunctionNode) -> tuple[str, ...]:
    is_static = any((ast.unparse(dec).rsplit('.', 1)[-1] == staticmethod.__name__ for dec in method.decorator_list))
    positional = (*method.args.posonlyargs, *method.args.args)
    return tuple((arg.arg for arg in (*(positional if is_static else positional[1:]), *method.args.kwonlyargs)))
def _noop_expr_probe(node: ast.AST, param_names: frozenset[str]):
    match node:
        case ast.Constant(): return node.value is None
        case ast.Name(): return node.id in param_names
        case ast.Tuple(): return bool(node.elts) and all((_noop_expr_probe(elt, frozenset()) for elt in node.elts))
        case _: return False
def _noop_stmt_probe(node: ast.AST, param_names: frozenset[str]):
    match node:
        case ast.Pass(): return True
        case ast.Expr(): return ast.unparse(node.value) == '...'
        case ast.Return():
            _result = False
            return True if not (returned := optional_values(node)) else _noop_expr_probe(returned[0], param_names)
        case _: return False
def _is_noop_stub_method(method: FunctionNode, param_names: frozenset[str]) -> bool: return True if not (body := [stmt for stmt in statements_after_docstring(method.body) if not is_ast(stmt, ast.Delete)]) else False if len(body) != 1 else _noop_stmt_probe(body[0], param_names)
def _dispatch_trampoline_site_family_sites(parsed_module: ParsedModule) -> Iterator[RestatingSite]:
    if not (classes := tuple((index := parsed_module.syntax_index).indexed_nodes_of_type(ast.ClassDef))):
        return
    noop_method_names: set[str] = {stmt.name for _cls_index, class_node in classes for stmt in ast_within(class_node.body, FunctionDefinition) if _is_trampoline_method_name(stmt.name) and _is_noop_stub_method(stmt, frozenset(_non_receiver_param_names(stmt)))}
    for cls_index, class_node in classes:
        cls_symbol = qualified(index.lexical_symbol(cls_index), class_node.name)
        for stmt in ast_within(class_node.body, FunctionDefinition):
            if (name := stmt.name).startswith('__') and name.endswith('__'):
                continue
            param_names = _non_receiver_param_names(stmt)
            if name.startswith('handle_handle_'):
                yield restating_site(parsed_module, stmt, f'{cls_symbol}.{name}', f'{cls_symbol}.{name}', ('double-prefixed', str(len(param_names)), ''))
                continue
            if not _is_trampoline_method_name(name) or len(param_names) < _MIN_TRAMPOLINE_PARAMS:
                continue
            if (suspicious := tuple((param for param in param_names if (True if param.startswith('_') and param != '_' else len(param) >= 2 and param[0].isupper() and any((ch.islower() for ch in param)))))):
                yield restating_site(parsed_module, stmt, f'{cls_symbol}.{name}', f'{cls_symbol}.{name}', ('class-or-helper-bag', str(len(param_names)), ', '.join(suspicious[:6])))
                continue
            if name in noop_method_names and (not _is_noop_stub_method(stmt, frozenset(param_names))):
                yield restating_site(parsed_module, stmt, f'{cls_symbol}.{name}', f'{cls_symbol}.{name}', ('noop-base-scope-dump', str(len(param_names)), ', '.join(param_names[:6])))
DispatchTrampolineSiteFamily = site_family('DispatchTrampolineSiteFamily', _dispatch_trampoline_site_family_sites, focused_report_local_only=True)
class DispatchTrampolineMethodDetector(SingleFamilyRestatedFactDetector):
    module_projection_family = DispatchTrampolineSiteFamily
    restated = RestatedFact(fact='The dispatch hook relocates an entire caller block by shoveling caller locals, class objects, or private helper functions into its parameter list (or stacking `handle_handle_*` prefixes) instead of declaring a cohesive method on the family owner.', owner="The owner is the class family or the consumer's real domain record: each subclass should supply only its own missing domain data or focused behavior without capturing the caller's environment.", factoring='Delete the trampoline hook; return or compute only the family-owned domain value (or pass a single typed context object if multiple collaborators genuinely share it) and keep caller orchestration at the consumer.')
    finding_spec = restated.spec(PatternId.DISPATCH_TRAMPOLINE_METHOD, 'Dispatch trampoline method shovels caller scope across the boundary', 'cohesive domain method on the family owner instead of a high-arity caller-scope trampoline', 'a `handle_handle_*` method, or a `handle_*`/`when_has_*`/`when_applicable`/`for_row_*`/`for_*_kept` method taking >= 6 non-receiver parameters that either passes class/private-helper objects or overrides a no-op stub', (CapabilityTag.CLOSED_FAMILY_DISPATCH, CapabilityTag.SHARED_ALGORITHM_AUTHORITY), (ObservationTag.CLASS_FAMILY, ObservationTag.BRANCH_DISPATCH))
    def describe(self, sites: Sequence[RestatingSite], context: None) -> str:
        site = sites[0]
        kind, arity, sample = site.detail
        return f"`{site.symbol}` is a `{kind}` dispatch trampoline taking {arity} non-receiver parameter(s){(f' (captured: {sample})' if sample else '')}."
@dataclass(frozen=True)
class HiddenImportCycleCandidate:
    hub: str
    file_path: str
    readers: tuple[str, ...]
    reader_locations: tuple[SourceLocation, ...] = ()
    cut_edges: tuple[ImportEdgeRecord, ...] = ()
@ScanCache.cached
def _focused_hidden_import_plan(modules: ParsedModuleSet) -> CompactHiddenImportPlan:
    with suspend_cyclic_gc():
        CollectedFamilyCacheContext.preload_family_batches(modules.modules, HiddenImportModuleFamily)
        return CompactHiddenImportPlan.from_projections(tuple((fact for module in modules.modules for fact in module.family_batch(HiddenImportModuleFamily).items)))
class HiddenImportCycleDetector(PrimaryEvidenceActionKeysMixin, SourceContextFindingRecipeSynthesizer, NominalBoundaryConcept, CompactHiddenImportCandidateDetector[HiddenImportCycleCandidate]):
    action_key_child_subject = 'hidden_import_cycle'
    prefers_parallel_synthesis = True
    candidate_type = HiddenImportCycleCandidate
    supports_focused_report_scope = True
    finding_spec = finding_spec_template(PatternId.HIDDEN_IMPORT_CYCLE, "A hub's declarations sit above the modules that read them", 'Modules import names from this hub under `TYPE_CHECKING` or inside functions, and importing them at the top would close a cycle, since the hub already loads them: the names are declared above their readers.', 'the declarations the readers take, in a module below the hub that loads no reader', 'a module that cycle-refused hidden imports read names from', (CapabilityTag.PROVENANCE,), (ObservationTag.PARTIAL_VIEW,))
    def detect_focused_report_scope(self, modules: ParsedModuleSet, config: DetectorConfig, includes_path: Callable[[Path], bool]) -> list[RefactorFinding]:
        if not (target_modules := frozenset((module.module_name for module in modules if includes_path(module.path)))): return []
        context = _focused_hidden_import_plan(modules)
        candidates = tuple((HiddenImportCycleCandidate(hub, context.paths_by_module[hub], readers, tuple((SourceLocation(context.paths_by_module[reader], context.hub_reader_lines.get((hub, reader), 1), reader) for reader in readers if reader in context.paths_by_module)), context.hub_cut_edges.get(hub, ())) for hub, readers in sorted(context.hub_readers.items()) if hub in context.paths_by_module and (hub in target_modules or not target_modules.isdisjoint(readers))))
        return [self._finding_for_candidate(candidate) for candidate in candidates]
    def _candidates_from_compact_context(self, context: CompactHiddenImportPlan, config: DetectorConfig) -> tuple[HiddenImportCycleCandidate, ...]:
        return tuple((HiddenImportCycleCandidate(hub, context.paths_by_module[hub], readers, tuple((SourceLocation(context.paths_by_module[reader], context.hub_reader_lines.get((hub, reader), 1), reader) for reader in readers if reader in context.paths_by_module)), context.hub_cut_edges.get(hub, ())) for hub, readers in sorted(context.hub_readers.items()) if hub in context.paths_by_module))
    def _finding_for_candidate(self, candidate: HiddenImportCycleCandidate) -> RefactorFinding:
        return self.build_finding(f'`{candidate.hub}` loads {len(candidate.readers)} module(s) that import it only by hiding the import: ' + ', '.join((f'`{reader}`' for reader in candidate.readers)) + f".{(' Cheapest cut edge(s): ' + '; '.join((edge.format_prescription() for edge in candidate.cut_edges)) + '.' if candidate.cut_edges else '')}", (SourceLocation(candidate.file_path, 1, candidate.hub), *candidate.reader_locations), metrics=HiddenImportCycleMetrics(hub=candidate.hub, readers=candidate.readers))
    @classmethod
    def prewarm_parallel_synthesis(cls, snapshot: CodemodSourceSnapshot, findings: Sequence[RefactorFinding]) -> None:
        cuts = HiddenImportCuts.of(snapshot)
        _ = snapshot.module_import_graph.import_edges_by_module
        has_retype = False
        for finding in findings:
            if not (finding.detector_id != cls.effective_detector_id() or (evidence := finding.primary_evidence) is None):
                if (plans := cuts.plans_for_hub(evidence.symbol)) and isinstance(next((plan for plan in plans if isinstance(plan, HubCut | HubRetype)), plans[-1]), HubRetype) or isinstance(finding.metrics, DeclaredBasePickMetrics) and finding.metrics.picked_base is not None: has_retype = True
        if has_retype and TypeErrors.is_available(): _ = snapshot.type_errors
    @classmethod
    def parallel_synthesis_priority(cls, finding: RefactorFinding, snapshot: CodemodSourceSnapshot | None=None) -> int:
        return 0 if snapshot is None or finding.primary_evidence is None else 0 if not (plans := HiddenImportCuts.of(snapshot).plans_for_hub(finding.primary_evidence.symbol)) else next((plan for plan in plans if isinstance(plan, HubCut | HubRetype)), plans[-1]).synthesis_priority()
    missing_context_reason: ClassVar[str] = 'cutting a hidden cycle needs source context and its hub'
    missing_context_inputs = (NeededInput.OPERATION,)
    min_evidence_count = 1
    missing_evidence_reason = 'cutting a hidden cycle needs source context and its hub'
    missing_evidence_inputs = (NeededInput.OPERATION,)
    def synthesize_recipe_for_finding(self, finding: RefactorFinding, context: CodemodSelectorContext) -> FindingRecipeEvaluation:
        evidence = finding.evidence[0]
        if not (plans := (cuts := HiddenImportCuts.of((snapshot := context.execution_snapshot()))).plans_for_hub(evidence.symbol)):
            return self.rejected_evaluation(f'`{evidence.symbol}` keeps no cycle a hidden import closes', (NeededInput.SOURCE_CHANGE,))
        if isinstance((plan := next((plan for plan in plans if isinstance(plan, HubCut | HubRetype)), plans[-1])), HubStays):
            picked = finding.metrics.picked_base if isinstance(finding.metrics, DeclaredBasePickMetrics) else None
            candidate = ContractBaseCandidate.for_needs(snapshot, cuts.imports, plan.hub, plan.needs, contract_name=None if picked is None else picked.name)
            if candidate is not None and (not candidate.accessed_members):
                return self.stopped_evaluation(NeedsInput(f"{', '.join((f'`{r}`' for r in candidate.reader_modules))} read{('s' if len(candidate.reader_modules) == 1 else '')} `{candidate.owner_module}.{candidate.class_name}` only by name: move it below its readers or delete the dependency; a contract with no members would only rename the cycle", NeededInput.SOURCE_CHANGE))
            if candidate is not None:
                if picked is None:
                    return self.stopped_evaluation(NeedsInput(f"""declare a nominal contract base for `{candidate.owner_module}.{candidate.class_name}` {(f'in `{candidate.destination_module}`' if candidate.destination_module is not None else 'in a new module below its readers')} for {', '.join((f'`{r}`' for r in candidate.reader_modules))}{f" (contract members: {', '.join((f'`{m}`' for m in candidate.accessed_members))})"}: pick `owner={plan.hub!r}`, `name`, and `judgement`""", NeededInput.OWNER_PICK))
                assert candidate.destination_module is not None
                operation = DeclareContractBaseOperation(target=SourceRewriteTarget(file_path=candidate.owner_file_path, qualname=candidate.class_name), readers=candidate.readers, hubs=candidate.read_hubs, class_name=candidate.class_name, contract_name=picked.name, docstring=picked.judgement, destination_module=candidate.destination_module)
                return self.prove_operation_for_finding(finding, context, operation, f'Declaring nominal contract base `{picked.name}` in `{candidate.destination_module}` for `{candidate.class_name}` lets {len(candidate.readers)} guarded import(s) load with no cycle.', recipe_id=f'{finding.stable_id}-{operation.operation_key()}')
        return plan.evaluate_plan_recipe(context, self, finding)
_DECODER_NAMES = frozenset({'from_wire', 'from_wire_row', 'from_dict', 'from_mapping', 'from_json', 'from_row', 'from_payload', 'decode', '_decode', 'parse', 'load', 'deserialize'})
_DECODER_PREFIXES = ('from_wire', 'from_dict', 'from_mapping', 'from_row', 'from_payload', 'decode_')
_SENTINEL_NAMES = frozenset({'_MISSING_KEY', '_require_mapping_key'})
_MIN_RAW_MAPPING_KEYS = 2
def _fast_expr_source(node: ast.expr) -> str:
    if isinstance(node, ast.Name): return node.id
    if isinstance(node, ast.Attribute):
        parts = [node.attr]
        cur = node.value
        while isinstance(cur, ast.Attribute):
            parts.append(cur.attr)
            cur = cur.value
        if isinstance(cur, ast.Name): return '.'.join(reversed((*parts, cur.id)))
    return ast.unparse(node)
def _iter_scoped_functions(node: ast.AST, prefix: str) -> Iterator[tuple[str, FunctionNode]]:
    for ch in ast.iter_child_nodes(node):
        if isinstance(ch, ast.ClassDef): yield from _iter_scoped_functions(ch, f'{prefix}.{ch.name}' if prefix else ch.name)
        elif isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef)):
            sym = qualified(prefix, ch.name)
            yield (sym, ch)
            yield from _iter_scoped_functions(ch, sym)
        elif isinstance(ch, ast.stmt) or isinstance(ch, (ast.ExceptHandler, ast.match_case)): yield from _iter_scoped_functions(ch, prefix)
def _inline_wire_hand_map_site_family_sites(parsed_module: ParsedModule) -> Iterator[RestatingSite]:
    for fn_sym, fn in _iter_scoped_functions(parsed_module.module, parsed_module.module_name):
        if fn.name in _DECODER_NAMES or fn.name.startswith(_DECODER_PREFIXES):
            continue
        assigned: list[tuple[ast.stmt, str, ast.Call]] = []
        attr_ids: dict[str, set[int]] = {}
        load_ids: dict[str, set[int]] = {}
        for node in walk_function_body_nodes(fn.body):
            match node:
                case ast.Assign(targets=[ast.Name(id=vn)], value=ast.Call() as c) | ast.AnnAssign(target=ast.Name(id=vn), value=ast.Call() as c):
                    assigned.append((node, vn, c))
                case ast.Attribute(value=ast.Name(id=vn) as v):
                    attr_ids.setdefault(vn, set()).add(id(v))
                case ast.Name(id=vn, ctx=ast.Load()):
                    load_ids.setdefault(vn, set()).add(id(node))
        for stmt, vname, call in assigned:
            if call.args or not call.keywords or (not (leaf := ExpressionReference.decoded(call.func).terminal_name)) or (not ((st := leaf.lstrip('_')) and st[0].isupper())):
                continue
            counts: Counter[str] = Counter()
            uses_sentinel = False
            for kw in call.keywords:
                src, kw_sent = ('', False)
                match kw.value:
                    case ast.Subscript(value=val, slice=ast.Constant(value=str())):
                        src = _fast_expr_source(val)
                    case ast.Call(func=ast.Attribute(value=val, attr='get'), args=[ast.Constant(value=str()), *_]):
                        src = _fast_expr_source(val)
                    case ast.Call(func=ast.Name(id='_require_mapping_key') | ast.Attribute(attr='_require_mapping_key'), args=[arg0, ast.Constant(value=str()), *_]):
                        src, kw_sent = (_fast_expr_source(arg0), True)
                if kw_sent or any((isinstance(ch, ast.Name) and ch.id in _SENTINEL_NAMES for ch in ast.walk(kw.value))):
                    uses_sentinel = True
                if src:
                    counts[src] += 1
            max_keys = max(counts.values(), default=0)
            if uses_sentinel and max_keys >= 1:
                yield restating_site(parsed_module, stmt, f'{fn_sym}.{vname}', f'{fn_sym}:{stmt.lineno}', (leaf, vname, str(max_keys), 'missing-key-sentinel'))
            elif max_keys >= _MIN_RAW_MAPPING_KEYS and (aids := attr_ids.get(vname)) and (load_ids.get(vname, set()) <= aids):
                yield restating_site(parsed_module, stmt, f'{fn_sym}.{vname}', f'{fn_sym}:{stmt.lineno}', (leaf, vname, str(max_keys), 'local-unpack'))
InlineWireHandMapSiteFamily = site_family('InlineWireHandMapSiteFamily', _inline_wire_hand_map_site_family_sites, focused_report_local_only=True)
class InlineWireHandMapDetector(SingleFamilyRestatedFactDetector):
    module_projection_family = InlineWireHandMapSiteFamily
    restated = RestatedFact(fact="The consumer hand-constructs a local wire record from raw mapping `.get(...)`/`['key']` reads (or `_MISSING_KEY`/`_require_mapping_key`) only to unpack its fields immediately, duplicating the record's boundary schema outside its decoder.", owner='The owner is the wire record class itself (`.from_wire(...)` / `.from_mapping(...)` / `FieldCodec.decode(...)`), which should decode once at the ingestion boundary.', factoring='Move raw mapping extraction into a single `@classmethod` decoder (`from_mapping` / `from_wire`) or `FieldCodec.decode` on the record class and call it once at the boundary instead of hand-mapping keys inline.')
    finding_spec = restated.spec(PatternId.INLINE_WIRE_HAND_MAP, 'Inline raw-mapping hand-map bypasses boundary decoder', 'single boundary decoder (`.from_mapping` / `.from_wire` / `FieldCodec.decode`) on the record class', "a non-decoder function constructing a CamelCase record from raw mapping `.get(...)`/`['key']` reads with `_MISSING_KEY`/`_require_mapping_key` or >= 2 keys solely to unpack its attributes locally", (CapabilityTag.AUTHORITATIVE_MAPPING, CapabilityTag.PROVENANCE), (ObservationTag.BUILDER_CALL, ObservationTag.KEYWORD_MAPPING))
    def describe(self, sites: Sequence[RestatingSite], context: None) -> str:
        cname, vname, kcnt, kind = sites[0].detail
        return f'`{vname} = {cname}(...)` inline-maps {kcnt} raw key(s) ({kind}) outside a boundary decoder.'
@dataclass(frozen=True)
class CompactLiteralKwargCall(RestatingSite):
    enclosing_classes: tuple[str, ...]
    col_offset: int
    func_parts: tuple[str, ...]
    literal_kwargs: tuple[tuple[str, int | float | bool, str], ...]
@dataclass(frozen=True)
class OwnerDefaultProjectionSite(RestatingSite):
    module_name: str
    owner_defaults: tuple[OwnerDefaultConstant, ...]
    literal_calls: tuple[CompactLiteralKwargCall, ...]
def _owner_default_literal_override_projection_family_sites(parsed_module: ParsedModule) -> Iterator[OwnerDefaultProjectionSite]:
    if _is_test_path(parsed_module.file_path):
        return
    cls_prefix: list[str] = []
    scope_parts: list[str] = []
    enclosing: list[str] = []
    defaults: list[OwnerDefaultConstant] = []
    calls: list[CompactLiteralKwargCall] = []

    def _visit(node: ast.AST) -> None:
        match node:
            case ast.ClassDef():
                cls_prefix.append(node.name)
                qn = '.'.join(cls_prefix)
                if not scope_parts or len(scope_parts) == len(cls_prefix) - 1:
                    defaults.extend(_extract_class_owner_defaults(node, owner_symbol=f'{parsed_module.module_name}.{qn}', owner_qualname=qn, owner_file_path=parsed_module.file_path).values())
                scope_parts.append(node.name)
                enclosing.append(f"{parsed_module.module_name}.{'.'.join(scope_parts)}")
                for ch in node.body:
                    _visit(ch)
                enclosing.pop()
                scope_parts.pop()
                cls_prefix.pop()
            case ast.FunctionDef() | ast.AsyncFunctionDef():
                scope_parts.append(node.name)
                for ch in node.body:
                    _visit(ch)
                scope_parts.pop()
            case ast.Call():
                if (parts := ExpressionReference.decoded(node.func).attribute_chain) and node.keywords and (kws := tuple(((kw.arg, d[0], d[1]) for kw in node.keywords if kw.arg and (d := _decode_scalar_literal(kw.value))))):
                    lbl = '.'.join(scope_parts) or '<module>'
                    calls.append(CompactLiteralKwargCall(file_path=parsed_module.file_path, lineno=node.lineno, symbol=lbl, group=lbl, detail=parts, enclosing_classes=tuple(enclosing), col_offset=node.col_offset, func_parts=parts, literal_kwargs=kws))
                for ch in ast.iter_child_nodes(node):
                    _visit(ch)
            case _:
                for ch in ast.iter_child_nodes(node):
                    _visit(ch)
    for stmt in parsed_module.module.body:
        _visit(stmt)
    if defaults or calls:
        yield OwnerDefaultProjectionSite(file_path=parsed_module.file_path, lineno=1, symbol=parsed_module.module_name, group=parsed_module.module_name, detail=(), module_name=parsed_module.module_name, owner_defaults=tuple(defaults), literal_calls=tuple(calls))
OwnerDefaultLiteralOverrideProjectionFamily = site_family('OwnerDefaultLiteralOverrideProjectionFamily', _owner_default_literal_override_projection_family_sites, focused_report_local_only=False)
class OwnerDefaultLiteralOverrideDetector(FindingRecipeSynthesizer, NominalBoundaryConcept, CompactClassIndexMultiProjectionDetector, IssueDetector):
    module_projection_families = (OwnerDefaultLiteralOverrideProjectionFamily, CompactModuleClassProjectionFamily)
    supports_focused_report_scope = True
    finding_spec = finding_spec_template(PatternId.OWNER_DEFAULT_LITERAL_OVERRIDE, 'Call site passes bare scalar literal for owner-defaulted parameter (TIME-7)', "Passing a bare scalar literal for a parameter whose default is owned by an `ALL_CAPS` class constant either copies the owner default or silently overrides the owner's invariant from a consumer call site (TIME-7 / Paper1 Theorem 4.13).", 'drop the redundant literal or declare a named constant/policy on the owning class', 'constructor call passing a bare scalar literal for a keyword parameter bound to an owner `ALL_CAPS` class constant', (CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.PROVENANCE), (ObservationTag.METHOD_ROLE,))
    @classmethod
    def focused_context_modules_by_family(cls, scope_context: FocusedCompactScopeContext) -> dict[type[CollectedFamily], frozenset[str] | None]:
        local_sites = [p for i in scope_context.target_items_by_family.get(OwnerDefaultLiteralOverrideProjectionFamily, ()) if not any((_is_test_path(p.file_path) for p in i.sites)) for p in i.sites]  # type: ignore[attr-defined]
        local_calls = [(p.module_name, c) for p in local_sites for c in p.literal_calls]
        local_owners = frozenset((d.owner_qualname.rsplit('.', 1)[-1] for p in local_sites for d in p.owner_defaults))
        if not local_calls and not local_owners: return {}
        ci = scope_context.class_index
        resolver = CompactClassReferenceResolver.from_index(scope_context.class_projections, ci)
        needed = set(scope_context.target_module_names)
        for mname, call in local_calls:
            if (res := resolver.symbol_for(module_name=mname, reference_parts=call.func_parts)) and res not in call.enclosing_classes and (idx := ci.classes_by_symbol.get(res)) is not None: needed.add(idx.module_name)
        if local_owners:
            for mname, src in scope_context.sources_by_mod.items():
                if mname not in needed and not ((fp := scope_context.file_path_by_mod.get(mname, '')) and _is_test_path(fp)) and any((n in src for n in local_owners)): needed.add(mname)
        return {OwnerDefaultLiteralOverrideProjectionFamily: frozenset(needed)}
    def _findings_from_compact_projection_groups_context(self, projections_by_family: CompactProjectionGroups, context: object | None, config: DetectorConfig) -> list[RefactorFinding]:
        resolver = CompactClassReferenceResolver.from_index(CompactModuleClassProjectionFamily.modules_in(projections_by_family), CompactClassFamilyIndex.require(context))
        proj_mods = OwnerDefaultLiteralOverrideProjectionFamily.modules_in(projections_by_family)
        defaults: dict[str, dict[str, OwnerDefaultConstant]] = {}
        for mod in proj_mods:
            for p in mod.sites:
                for d in p.owner_defaults: defaults.setdefault(d.owner_symbol, {})[d.param_name] = d
        if not defaults: return []
        findings: list[RefactorFinding] = []
        for mod in proj_mods:
            for p in mod.sites:
                for call in p.literal_calls:
                    if not (res := resolver.symbol_for(module_name=p.module_name, reference_parts=call.func_parts)) or res in call.enclosing_classes or not (odefs := defaults.get(res)): continue
                    for kw, val, rep in call.literal_kwargs:
                        if (od := odefs.get(kw)) is None: continue
                        _site_call_file_path, _site_caller_symbol, _site_call_line, _site_call_col, _site_owner_default, _site_arg_value, _site_arg_repr = call.file_path, call.symbol, call.lineno, call.col_offset, od, val, rep
                        msg = f"`{(_site_caller_symbol)}` passes redundant `{od.param_name}={rep}` duplicating `{od.owner_qualname}.{od.constant_name} = {od.literal_repr}` (TIME-7); drop the argument so the caller inherits the owner's default." if owner_default_literal_override_site_matches_owner_default(_f_call_file_path=_site_call_file_path, _f_caller_symbol=_site_caller_symbol, _f_call_line=_site_call_line, _f_call_col=_site_call_col, _f_owner_default=_site_owner_default, _f_arg_value=_site_arg_value, _f_arg_repr=_site_arg_repr) else f"`{(_site_caller_symbol)}` passes bare literal `{od.param_name}={rep}` silently overriding `{od.owner_qualname}.{od.constant_name} = {od.literal_repr}` (TIME-7 / Paper1 Thm 4.13); inherit the owner's default or declare a named constant/policy on `{od.owner_qualname}`."
                        findings.append(self.build_finding(msg, (SourceLocation(call.file_path, call.lineno, f'{call.symbol}:{od.param_name}'), SourceLocation(od.owner_file_path, od.constant_line, f'{od.owner_qualname}.{od.constant_name}'))))
        return findings
    def action_keys_for_finding(self, finding: RefactorFinding) -> tuple[FindingRecipeActionKey, ...]:
        return () if not finding.evidence else FindingRecipeActionKey.from_finding_file_subjects(finding, (((loc := finding.evidence[0]).file_path, f'{loc.symbol}@{loc.line}'),))
    def evaluate_recipe_for_finding(self, finding: RefactorFinding, context: CodemodSelectorContext | None=None) -> FindingRecipeEvaluation:
        if context is None or len(finding.evidence) < 2: return self.rejected_evaluation('owner default override synthesis requires call-site and owner-constant evidence', (NeededInput.PROOF,))
        if ':' not in (cloc := finding.evidence[0]).symbol or '.' not in (oloc := finding.evidence[1]).symbol: return self.rejected_evaluation('owner default override evidence must name `caller:param` and `Owner.CONSTANT`', (NeededInput.PROOF,))
        _, param_name = cloc.symbol.rsplit(':', 1)
        owner_qn, const_name = oloc.symbol.rsplit('.', 1)
        snapshot = context.execution_snapshot()
        try: cpaths, opaths = (context.resolve_source_paths((cloc.file_path,)), context.resolve_source_paths((oloc.file_path,)))
        except ValueError: return self.rejected_evaluation('call-site or owner source path could not be resolved', (NeededInput.PROOF,))
        if len(cpaths) != 1 or len(opaths) != 1: return self.rejected_evaluation('call-site or owner source path did not resolve uniquely', (NeededInput.PROOF,))
        otarget = SourceRewriteTarget.for_symbol(next(iter(opaths)), owner_qn)
        op = DropRedundantOwnerDefaultArgOperation(target=otarget, site=OwnerDefaultCallSiteSpec(file_path=next(iter(cpaths)), line=cloc.line, param_name=param_name, constant_name=const_name))
        return self.prove_operation_for_finding(finding, snapshot, op, f'Drop redundant `{param_name}` literal duplicating `{owner_qn}.{const_name}`.', authority_claim=ast_target_authority_claim_from_target(ResolvedClassTarget.from_rewrite_target(snapshot, otarget), authority_kind=SemanticAuthorityKind.CLASS_FAMILY))
class ManualProductEnumerationDetector(FocusedClassOverlapDetectorBase[ProductFactorizationCandidate], PrewarmSynthesizerMixin, FindingEvidenceActionKeysMixin, FindingRecipeSynthesizer, ClassBodyCompositionConcept):
    finding_spec = finding_spec_template(PatternId.MANUAL_PRODUCT_ENUMERATION, 'Classes manually enumerate a crossing product of capabilities', 'Three or more classes in a connected component manually re-declare crossing capability bundles (single-parent ancestry gap d_down > 0), including manual Cartesian products. Extracting pairwise mixins one overlap at a time leaves the crossing fragmented; declaring each orthogonal capability mixin once and composing them via multiple inheritance at the owner derives the whole product automatically (Paper 1 Proposition 4.2, Theorem 4.5, Corollary 4.12).', 'one orthogonal mixin per capability bundle composed via multiple inheritance at the owning classes', 'connected component of >= 3 classes with >= 2 crossing capability bundles (each >= 1 identical concrete method or >= 2 identical declarations) and positive single-parent ancestry gap d_down > 0', (CapabilityTag.SHARED_ALGORITHM_AUTHORITY, CapabilityTag.MRO_ORDERING), (ObservationTag.CLASS_FAMILY, ObservationTag.NORMALIZED_AST))
    finding_renderer = CandidateFindingRenderer(summary=lambda candidate: candidate.summary(), evidence=lambda candidate: candidate.evidence, metrics=lambda candidate: candidate.metrics())
    def detect_focused_report_scope(self, modules: ParsedModuleSet, config: DetectorConfig, includes_path: Callable[[Path], bool]) -> list[RefactorFinding]:
        if not (target_symbols := self._focused_target_symbols(modules, includes_path)): return []
        with suspend_cyclic_gc():
            light_projections, class_index, bodies, _aliases = _focused_header_overlap_state(modules)
            light_verdicts = ClassOverlapVerdicts(light_projections, class_index)
            light_verdicts.__dict__['bodies'] = bodies
            pass1_seed, pass2_seed = focused_product_factorization_seed_symbols(light_verdicts, target_symbols)
            if not pass1_seed and (not pass2_seed): return []
            if pass2_seed:
                if (overlap_hydrate_seed := frozenset((sym for candidate in light_verdicts.candidates_touching(pass2_seed) for sym in (candidate.owner.symbol, *candidate.restating_symbols)))):
                    verdicts = _hydrate_overlap_verdicts(modules, overlap_hydrate_seed)
                    reportable = verdicts.reportable_candidates_touching(overlap_hydrate_seed)
                else:
                    verdicts = light_verdicts
                    reportable = ()
                combined_seed = pass1_seed | pass2_seed
            else:
                verdicts = light_verdicts
                reportable = ()
                combined_seed = pass1_seed
            candidates = tuple((candidate for candidate in product_factorization_candidates(verdicts, reportable_candidates=reportable, seed_symbols=combined_seed, pass2_symbols=pass2_seed) if candidate.class_symbols & target_symbols))
        return [self._finding_for_candidate(candidate) for candidate in candidates]
    def _candidates_from_compact_context(self, context: CompactClassRepositoryContext, config: DetectorConfig) -> tuple[ProductFactorizationCandidate, ...]:
        verdicts = self._verdicts_for_compact_context(context)
        if (target_symbols := context.focused_class_symbols) is not None:
            if not target_symbols: return ()
            pass1_seed, pass2_seed = focused_product_factorization_seed_symbols(verdicts, target_symbols)
            if not pass1_seed and (not pass2_seed): return ()
            if pass2_seed:
                overlap_seed = frozenset((sym for candidate in verdicts.candidates_touching(pass2_seed) for sym in (candidate.owner.symbol, *candidate.restating_symbols)))
                reportable = verdicts.reportable_candidates_touching(overlap_seed) if overlap_seed else ()
            else: reportable = ()
            return tuple((candidate for candidate in product_factorization_candidates(verdicts, reportable_candidates=reportable, seed_symbols=pass1_seed | pass2_seed, pass2_symbols=pass2_seed) if candidate.class_symbols & target_symbols))
        return product_factorization_candidates(verdicts)
    def evaluate_recipe_for_finding(self, finding: RefactorFinding, context: CodemodSelectorContext | None=None) -> FindingRecipeEvaluation:
        if context is None: return self.stopped_evaluation(NeedsInput('a manual product enumeration finding needs source context', NeededInput.PROOF))
        try:
            NeedsInput.fail_if(not (bundles := finding.metrics.product_factorization_bundles()), 'a manual product enumeration finding needs its bundles', NeededInput.PROOF)
            plan = NeedsInput.require_some(plan_from_bundles(context.execution_snapshot(), finding.metrics.product_factorization_family_base(), bundles), 'crossing capability bundles are no longer present in the current source', NeededInput.PROOF)
            base_pick = finding.metrics.picked_base
            owner_name = finding.metrics.base_pick_owner_name(finding.authority_evidence)
            NeedsInput.fail_if(not (explicit_axes := (() if base_pick is None else base_pick.explicit_product_axes())), plan.owner_pick_hint(owner_name), NeededInput.OWNER_PICK)
            operation = plan.with_picks(plan.axes[0].anchor, {tuple(sorted(axis_pick.members)): axis_pick for axis_pick in explicit_axes})
            recipe = RefactorRecipe(recipe_id=f'{finding.stable_id}-product-mixins', reason=finding.summary).with_proved_operation(operation, context)
        except (NeedsInput, CodemodOperationPreflightError) as error: return self.stopped_evaluation(error)
        return self.executable_evaluation(recipe)
LISTED = 6
@dataclass(frozen=True)
class StringFamilyMetrics(FindingMetrics):
    key: str
    members: tuple[tuple[str, ...], ...]
    methods: tuple[str, ...]
    minimum: int
    lower_bound: int
    exact: bool
    confidence: float
    @property
    def impact_delta(self): return ImpactDelta(lower_bound_removable_loc=(arms := (len(self.methods) * sum((len(member) for member in self.members)))), upper_bound_removable_loc=2 * arms, loci_of_change_before=arms, loci_of_change_after=1)
class StringKeyedFamilyDetector(
    CompactMultiModuleProjectionDetectorMixin,
    IssueDetector,
    SourceDesignLeadRecipeSynthesizer,
):
    source_change_reason = 'declare the cross-module nominal class family for this string axis and migrate callers in source'
    module_projection_families = (StringKeySiteFamily, InstalledDeclaredIdentityFamily)
    supports_focused_report_scope = True
    @classmethod
    def focused_context_modules_by_family(
        cls,
        scope_context: FocusedCompactScopeContext,
    ) -> dict[type[CollectedFamily], frozenset[str] | None]:
        local_keys = frozenset(
            site.key  # type: ignore[attr-defined]
            for item in scope_context.target_items_by_family.get(
                StringKeySiteFamily, ()
            )
            if isinstance(item, RestatingSiteModule)
            for site in item.sites
        )
        if not local_keys: return {}
        matching = frozenset(
            mod_name
            for mod_name, src in scope_context.sources_by_mod.items()
            if any(key in src for key in local_keys)
        )
        return {
            StringKeySiteFamily: matching,
            InstalledDeclaredIdentityFamily: None,
        }
    compact_shared_group_context_builder = staticmethod(DeclaredIdentities.from_projection_groups)
    finding_spec = finding_spec_template(PatternId.STRING_KEYED_FAMILY, 'A string key restates a family at several sites', "Each site that compares the key with string literals restates which strings belong to the family and what each one does; a member added later must be found at every site, and two sites can disagree. The strings no site tells apart are one member spelled several ways; the fewest members that keep every site's answer is the chromatic number of the graph joining literals some site sends to different branches (paper1 Thm 3.2).", 'a class family with one member per literal group and one method per selecting site, the strings kept only in the boundary decoder', "a key compared with string literals in two or more functions, two or more literals in all, the sites' literals overlapping", (CapabilityTag.CLOSED_FAMILY_DISPATCH, CapabilityTag.NOMINAL_IDENTITY), (ObservationTag.STRING_DISPATCH,))
    def _findings_from_compact_projection_groups_context(self, projections_by_family: CompactProjectionGroups, context: DeclaredIdentities, config: DetectorConfig) -> list[RefactorFinding]:
        families = StringFamily.joined((site for module in StringKeySiteFamily.modules_in(projections_by_family) for site in module.sites))
        found = []
        for family in sorted(families, key=lambda family: -family.weight):
            declared = context.members.get(family.key)
            extended = () if declared is None else declared.families_spelling(family.literals)
            spelled = {value for _base, group in extended for value, _location in group}
            if self.admits(family) and (not set(family.literals) <= spelled): found.append(self._finding(family, extended, spelled))
        return found
    @staticmethod
    def admits(family: StringFamily) -> bool: return len(family.literals) >= 2 and len({site.symbol for site in family.sites}) >= 2 and (family.boundary_share < 1.0)
    def _finding(self, family: StringFamily, extended: tuple[tuple[str, tuple[tuple[str, SourceLocation], ...]], ...], spelled: set[str]) -> RefactorFinding:
        members = family.members
        listed = ', '.join(('{' + ', '.join((repr(literal) for literal in member)) + '}' if len(member) > 1 else repr(member[0]) for member in members[:LISTED]))
        methods = tuple(dict.fromkeys((site.symbol.rpartition('.')[2] for site in family.sites)))
        count = f'{len(members)} member(s), the minimum' if family.exact else f'{len(members)} member(s) by greedy colouring, at least {family.clique}'
        merged = f'; {len(family.merges)} member(s) are spelled more than one way' if family.merges else ''
        boundary = f'; {sum((site.boundary for site in family.sites))} of the sites decode a foreign value and keep their strings' if family.boundary_share else ''
        declared_at = tuple(dict.fromkeys((location for _base, group in extended for _value, location in group)))
        if not extended: owner = 'Declare the family base with one method per site, one member per literal group overriding each'
        else:
            missing = ', '.join((repr(literal) for literal in family.literals if literal not in spelled))
            owner = f"The family is declared below {', '.join((f'`{base}`' for base in sorted({base for base, _group in extended})[:LISTED]))}, whose `{family.key}` spells some of the literals; add a member for each of {missing}, declare one method per site on the base, override it in each member"
        return self.build_finding(f"`.{family.key}` selects behaviour by {len(family.literals)} string(s) at {len(family.sites)} site(s) in {len(methods)} function(s) ({', '.join((f'`{name}`' for name in methods[:LISTED]))}): the family needs {count}: {listed}{merged}{boundary}. Confidence {family.confidence:.2f} (uncalibrated). {owner}, and decode the strings once at the boundary (`member_named`). No codemod operation moves a multi-site family yet; this finding is the prescription.", (*(site.location for site in family.sites), *declared_at), metrics=StringFamilyMetrics(key=family.key, members=members, methods=methods, minimum=len(members), lower_bound=family.clique, exact=family.exact, confidence=round(family.confidence, 3)))
