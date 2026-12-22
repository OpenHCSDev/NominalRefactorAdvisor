from __future__ import annotations
import ast
import copy
import keyword as keyword_module
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import ClassVar
from nominal_refactor_advisor.ast_field_decoders import optional_values, variadic_parameters
from nominal_refactor_advisor.ast_projection import LOOP_STATEMENT_NODES, SCOPE_DECLARATION_NODES, YIELD_EXPRESSION_NODES, ast_line_span, ast_node_covers_line, visit_children
from nominal_refactor_advisor.ast_tools import PythonSourcePathPolicy
from nominal_refactor_advisor.class_families.declarative import declare_member, declare_record
from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot, FindingRecipeEvaluation, RefactorRecipe
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext, ResolvedClassTarget
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.codemod_source_edits import NominalSourceEdit, SourceTextGeometry, SourceTextSpanReplacement
from nominal_refactor_advisor.declared_receivers import DeclaredClassObject, DeclaredInstance, DeclaredReceiverTyping
from nominal_refactor_advisor.descriptor_algebra import AliasProperty, ConstantProperty
from nominal_refactor_advisor.expression_span import ReceiverSpan
from nominal_refactor_advisor.foreign_family import FunctionDefinition
from nominal_refactor_advisor.fresh_names import has_numbered_declaration_suffix
from nominal_refactor_advisor.local_dataflow import FunctionNode, escaping_local_stores, names_stored_in
from nominal_refactor_advisor.models import ForeignAbsenceProbeMetrics, RefactorFinding
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.probe_owner import InferredReceiverType, ProbeOwnerResolver
from nominal_refactor_advisor.refactors.class_overlap import source_rewrite_target
from nominal_refactor_advisor.refactors.finding_recipes import PrewarmTypeCheckerMixin
from nominal_refactor_advisor.refactors.optional_ast_field import OptionalAstFieldDecoderFindingRecipeSynthesizer
from nominal_refactor_advisor.refactors.type_test_dispatch import AnalysisDispatchSiteAdapter, AssigningCallSiteMixin, ClassDispatchKind, CompOffsetsMixin, ComprehensionFlatteningRenderMixin, CapturedArgument, DispatchKind, DispatchSite, ElifSiteMixin, FunctionEnclosure, GeneratorComprehensionRenderMixin, InlineCallReplacementMixin, InstanceDispatchKind, LocalEscapeCheckedNonPropagatingSiteMixin, MethodTargetProofABC, NestedFunctionEnclosure, NodeOffsetsMixin, OrElseGuardedRenderMixin, PrefixGuardedAndAssigningRenderMixin, PrefixGuardedAndReturningSiteMixin, PrefixGuardedAndStatementSiteMixin, PrefixGuardedAndTernaryRenderMixin, PrefixGuardedOrSiteMixin, PrefixGuardedOrTernaryRenderMixin, PrefixGuardedTernarySiteMixin, PushableCallSiteMixin, ResolvedMethodAnnotations, ReturningCallSiteMixin, StatementSpanSiteMixin, TypeTestDispatchProof, VoidSiteMixin, VoidStatementSiteMixin, _all_returns_proved_non_none, _always_terminates, _always_void_terminates, _analyze_arm_bodies, _body_without_docstring, _class_append_edits, _cross_module_imports_for_body, _definitely_assigns_in_block, _ends_with_continue_only, _expr_call, _expr_name_id, _expr_proved_non_none, _has_any_return, _has_break_or_continue, _has_loop_escape, _has_non_continue_loop_escape, _has_value_return, _is_definitely_bound_before, _is_dispatchable_match_subject, _is_none_const_expr, _is_not_none_guard_dumps, _is_pure_subject, _normalized_body_dumps, _outer_receiver_aliases, _reads_before_assign_in_block, _render_method, _rewrite_bare_returns_for_assigning_targets, _rewrite_loop_continues_to_returns, _rewrite_subject_to_receiver, _statement_list_children, _trivial_pure_return, require_non_trampoline_dispatch
from nominal_refactor_advisor.relocation_observations import PURE_BUILTINS, effective_method_statements

NON_CONCRETE_OWNER_BASES = frozenset(('typing.Protocol', 'typing_extensions.Protocol', 'typing.TypedDict', 'typing_extensions.TypedDict'))
_UNPUSHABLE_EXPR_NODES = (ast.NamedExpr, ast.Yield, ast.YieldFrom, ast.Lambda)
_AST_MODULE_NAMES = ('ast', '_ast')
ParsedAbsenceProbe = declare_record('ParsedAbsenceProbe', [('subject', 'ast.expr'), ('attr_name', 'str'), ('node', 'ast.Compare')])


def _is_pure_slice(expr: ast.expr) -> bool:
    match expr:
        case ast.Constant(): return True
        case ast.Name() | ast.Attribute(): return _is_pure_subject(expr)
        case ast.Tuple(elts=elts): return all(_is_pure_slice(e) for e in elts)
    return False


def _is_pure_subscript(expr: ast.expr) -> bool:
    match expr:
        case ast.Subscript(value=val, slice=sl): return (_is_pure_subject(val) or _is_pure_subscript(val)) and _is_pure_slice(sl)
        case ast.Attribute(value=val): return _is_pure_subscript(val)
    return False


def _fresh_comp_item_name(function: FunctionNode, comp: ast.AST) -> str:
    used = {n.id for r in (function, comp) for n in ast.walk(r) if isinstance(n, ast.Name)}
    for cand in ('_item', '_value', '_elem', '_yielded'):
        if cand not in used: return cand
    idx = 2
    while f'_item_{idx}' in used: idx += 1
    return f'_item_{idx}'


def _parse_absence_probe(node: ast.AST) -> ParsedAbsenceProbe | None:
    match node:
        case ast.Compare(left=ast.Attribute(value=subj, attr=attr), ops=[ast.Is() | ast.IsNot()], comparators=[ast.Constant(value=None)]) if _is_dispatchable_match_subject(subj) and not (isinstance(subj, ast.Name) and subj.id in ('self', 'cls')):
            return ParsedAbsenceProbe(subject=subj, attr_name=attr, node=node)
    return None


def _absence_probes_in(node: ast.AST, target_lines: frozenset[int]) -> tuple[ParsedAbsenceProbe, ...]:
    return tuple(p for c in ast.walk(node) if any(ast_node_covers_line(c, ln) for ln in target_lines) and (p := _parse_absence_probe(c)) is not None)


def _leading_unconditional_probe(expr: ast.expr) -> ParsedAbsenceProbe | None:
    if (p := _parse_absence_probe(expr)) is not None: return p
    match expr:
        case ast.UnaryOp(op=ast.Not(), operand=op): return _leading_unconditional_probe(op)
        case ast.BoolOp(values=[first, *_]): return _leading_unconditional_probe(first)
    return None


def _unconditional_absence_probes_in(test: ast.expr, target_lines: frozenset[int], subject_source: str | None=None) -> tuple[ParsedAbsenceProbe, ...]:
    if (leading := _leading_unconditional_probe(test)) is None: return ()
    leading_dump = ast.dump(leading.subject)
    if subject_source is not None and ast.unparse(leading.subject) != subject_source: return ()
    probes = tuple(p for p in _absence_probes_in(test, target_lines) if subject_source is None or ast.unparse(p.subject) == subject_source)
    return () if not probes or any(ast.dump(p.subject) != leading_dump for p in probes) else probes


def _skip_trivial_ternary(body: ast.expr, orelse: ast.expr) -> bool:
    if isinstance(body, ast.Constant) and isinstance(body.value, bool) and isinstance(orelse, ast.Constant) and isinstance(orelse.value, bool): return True
    return isinstance(body, ast.Tuple) and isinstance(orelse, ast.Tuple) and {len(body.elts), len(orelse.elts)} == {0, 1}


@dataclass(frozen=True)
class AbsenceBranchSite(PushableCallSiteMixin):
    subject: ast.expr
    probe_nodes: tuple[ast.Compare, ...]
    method_body: tuple[ast.stmt, ...]
    is_whole_function: bool
    returns_bool = ConstantProperty[bool](False)
    yields_items: ClassVar[bool] = False
    def with_assigning_targets(self, target_names: tuple[str, ...], method_body: tuple[ast.stmt, ...], *, reassigned_targets: frozenset[str]=frozenset()) -> AbsenceBranchSite | None: return None
    def guard_exprs(self) -> tuple[ast.expr, ...]: return ()
    def subject_allowed(self) -> bool:
        subj, probes, body, extra = self.subject, self.probe_nodes, self.method_body, self.guard_exprs()
        if _is_pure_subject(subj): return True
        if not _is_dispatchable_match_subject(subj): return False
        excluded = frozenset(id(p.left.value) for p in probes if isinstance(p.left, ast.Attribute))
        if not any(isinstance(c, ast.expr) and id(c) not in excluded and ast.dump(c) == ast.dump(subj) for r in (*body, *extra) for c in ast.walk(r)):
            return len(probes) == 1
        if _is_pure_subscript(subj):
            snames = frozenset(c.id for c in ast.walk(subj) if isinstance(c, ast.Name) and isinstance(c.ctx, ast.Load))
            if snames & names_stored_in(body): return False
            return not any(isinstance(c, ast.Subscript) and isinstance(c.value, ast.Name) and isinstance(c.ctx, (ast.Store, ast.Del)) and c.value.id in snames for st in body for c in ast.walk(st))
        return False
    def covers_lines(self, lines: Sequence[int]) -> bool:
        if not (nodes := self.replaced_ast_nodes()): return False
        spans = [ast_line_span(n) or (0, 0) for n in nodes]
        return all(min(s[0] for s in spans) <= ln <= max(s[1] for s in spans) for ln in lines)
    def as_dispatch_adapter(self, dispatch_kind: DispatchKind=InstanceDispatchKind()) -> DispatchSite:
        return AnalysisDispatchSiteAdapter(subject=self.subject, kind=dispatch_kind, arms=(), default_body=self.method_body, is_whole_function=self.is_whole_function, test_nodes=self.probe_nodes, _reassigned_targets=self.reassigned_targets, _is_yielding=self.yields_items)


_SingleGuardExprMixin = declare_member('_SingleGuardExprMixin', _annotations={'guard_expr': 'ast.expr'}, guard_exprs=lambda self: (self.guard_expr,))
_StatementAbsenceBranchSite = declare_record('_StatementAbsenceBranchSite', _bases=(StatementSpanSiteMixin, AbsenceBranchSite))
_SingleExprAbsenceBranchSite = declare_record('_SingleExprAbsenceBranchSite', [('node', 'ast.expr')], _bases=(InlineCallReplacementMixin, NodeOffsetsMixin, AbsenceBranchSite), namespace={'replaced_ast_nodes': lambda self: (self.node,)})
ReturningAbsenceBranchSite = declare_record('ReturningAbsenceBranchSite', _bases=(ReturningCallSiteMixin, _StatementAbsenceBranchSite))
AssigningAbsenceBranchSite = declare_record('AssigningAbsenceBranchSite', _bases=(AssigningCallSiteMixin, _StatementAbsenceBranchSite))
VoidAbsenceBranchSite = declare_record('VoidAbsenceBranchSite', _bases=(VoidStatementSiteMixin, _StatementAbsenceBranchSite), namespace={'with_assigning_targets': lambda self, target_names, method_body, *, reassigned_targets=frozenset(): AssigningAbsenceBranchSite(subject=self.subject, probe_nodes=self.probe_nodes, method_body=method_body, is_whole_function=False, replaced_nodes=self.replaced_nodes, target_names=target_names, _reassigned_targets=reassigned_targets)})
PrefixGuardedAndAssigningAbsenceBranchSite = declare_record('PrefixGuardedAndAssigningAbsenceBranchSite', _bases=(_SingleGuardExprMixin, PrefixGuardedAndAssigningRenderMixin, AssigningAbsenceBranchSite))
TernaryAbsenceBranchSite = declare_record('TernaryAbsenceBranchSite', [('node', 'ast.IfExp')], _bases=(_SingleExprAbsenceBranchSite,))
_PrefixGuardedTernaryBase = declare_record('_PrefixGuardedTernaryBase', _bases=(_SingleGuardExprMixin, PrefixGuardedTernarySiteMixin, TernaryAbsenceBranchSite))
_PrefixGuardedOrSite = declare_record('_PrefixGuardedOrSite', _bases=(_SingleGuardExprMixin, PrefixGuardedOrSiteMixin, _StatementAbsenceBranchSite))
_OrElseGuardedSite = declare_record('_OrElseGuardedSite', _bases=(OrElseGuardedRenderMixin, _PrefixGuardedOrSite))
_PrefixGuardedAndSite = declare_record('_PrefixGuardedAndSite', _bases=(_SingleGuardExprMixin, PrefixGuardedAndStatementSiteMixin, LocalEscapeCheckedNonPropagatingSiteMixin, VoidSiteMixin, _StatementAbsenceBranchSite), namespace={'with_assigning_targets': lambda self, target_names, method_body, *, reassigned_targets=frozenset(): PrefixGuardedAndAssigningAbsenceBranchSite(subject=self.subject, probe_nodes=self.probe_nodes, method_body=method_body, is_whole_function=False, replaced_nodes=self.replaced_nodes, target_names=target_names, _reassigned_targets=reassigned_targets, guard_expr=self.guard_expr)})
_PrefixGuardedAndReturningSite = declare_record('_PrefixGuardedAndReturningSite', _bases=(_SingleGuardExprMixin, PrefixGuardedAndReturningSiteMixin, _StatementAbsenceBranchSite))
_PrefixGuardedOrTernarySite = declare_record('_PrefixGuardedOrTernarySite', _bases=(PrefixGuardedOrTernaryRenderMixin, _PrefixGuardedTernaryBase))
_PrefixGuardedAndTernarySite = declare_record('_PrefixGuardedAndTernarySite', _bases=(PrefixGuardedAndTernaryRenderMixin, _PrefixGuardedTernaryBase))


@dataclass(frozen=True)
class _TemplatedStatementSite(LocalEscapeCheckedNonPropagatingSiteMixin, _StatementAbsenceBranchSite):
    render_fn: Callable[[str, str], str] = lambda c, i: c
    guards: tuple[ast.expr, ...] = ()
    returns_bool_flag: bool = False
    is_void_flag: bool = False
    @property
    def returns_bool(self) -> bool: return self.returns_bool_flag
    @property
    def is_void_method(self) -> bool: return self.is_void_flag
    def guard_exprs(self) -> tuple[ast.expr, ...]: return self.guards
    def render_call_replacement(self, call_expr: str, line_indent: str='') -> str: return self.render_fn(call_expr, line_indent)


@dataclass(frozen=True)
class _TemplatedExprSite(_SingleExprAbsenceBranchSite):
    render_fn: Callable[[str, str], str] | None = None
    guards: tuple[ast.expr, ...] = ()
    returns_bool_flag: bool = False
    pure_or_subscript_only: bool = False
    @property
    def returns_bool(self) -> bool: return self.returns_bool_flag
    def guard_exprs(self) -> tuple[ast.expr, ...]: return self.guards
    def subject_allowed(self) -> bool:
        return (_is_pure_subject(self.subject) or _is_pure_subscript(self.subject)) if self.pure_or_subscript_only else super().subject_allowed()
    def render_call_replacement(self, call_expr: str, line_indent: str='') -> str:
        return self.render_fn(call_expr, line_indent) if self.render_fn is not None else super().render_call_replacement(call_expr, line_indent)


@dataclass(frozen=True)
class _ElifAbsenceBranchSite(ElifSiteMixin, AbsenceBranchSite):
    inner: AbsenceBranchSite
    returns_bool = AliasProperty[bool]('inner.returns_bool')
    def subject_allowed(self) -> bool: return self.inner.subject_allowed()
    def guard_exprs(self) -> tuple[ast.expr, ...]: return self.inner.guard_exprs()
    def with_assigning_targets(self, target_names: tuple[str, ...], method_body: tuple[ast.stmt, ...], *, reassigned_targets: frozenset[str]=frozenset()) -> AbsenceBranchSite | None:
        return None if (p := self.inner.with_assigning_targets(target_names, method_body, reassigned_targets=reassigned_targets)) is None else _ElifAbsenceBranchSite(subject=self.subject, probe_nodes=self.probe_nodes, method_body=p.method_body, is_whole_function=False, inner=p)


@dataclass(frozen=True)
class _GenCompAbsenceSite(GeneratorComprehensionRenderMixin, CompOffsetsMixin, AbsenceBranchSite):
    comp: ast.GeneratorExp
    remaining_last_ifs: tuple[ast.expr, ...]
    returns_bool_flag: bool = False
    @property
    def returns_bool(self) -> bool: return self.returns_bool_flag
    def replaced_ast_nodes(self) -> tuple[ast.AST, ...]: return (self.comp,)
    def guard_exprs(self) -> tuple[ast.expr, ...]: return self.remaining_last_ifs


@dataclass(frozen=True)
class _PredicateCompFilterSite(CompOffsetsMixin, AbsenceBranchSite):
    comp: ast.GeneratorExp | ast.ListComp | ast.SetComp
    remaining_last_ifs: tuple[ast.expr, ...]
    trailing_ifs: tuple[ast.expr, ...] = ()
    returns_bool = ConstantProperty[bool](True)
    def replaced_ast_nodes(self) -> tuple[ast.AST, ...]: return (self.comp,)
    def guard_exprs(self) -> tuple[ast.expr, ...]: return (*self.remaining_last_ifs, *self.trailing_ifs)
    def render_call_replacement(self, call_expr: str, line_indent: str='') -> str:
        new_comp = copy.deepcopy(self.comp)
        new_comp.generators[-1].ifs = [*(copy.deepcopy(e) for e in self.remaining_last_ifs), ast.parse(call_expr, mode='eval').body, *(copy.deepcopy(e) for e in self.trailing_ifs)]
        return ast.unparse(ast.fix_missing_locations(new_comp))


@dataclass(frozen=True)
class _YieldingCompFilterSite(ComprehensionFlatteningRenderMixin, CompOffsetsMixin, AbsenceBranchSite):
    comp: ast.GeneratorExp | ast.ListComp | ast.SetComp
    remaining_last_ifs: tuple[ast.expr, ...]
    trailing_ifs: tuple[ast.expr, ...] = ()
    item_name: str = '_item'
    yields_items: ClassVar[bool] = True
    def replaced_ast_nodes(self) -> tuple[ast.AST, ...]: return (self.comp,)
    def guard_exprs(self) -> tuple[ast.expr, ...]: return (*self.remaining_last_ifs, *self.trailing_ifs)


def _extract_comprehension_filter_absence_site(function: FunctionNode, target_lines: frozenset[int], *, subject_source: str | None=None) -> AbsenceBranchSite | None:
    for node in ast.walk(function):
        if not isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp)) or not node.generators or any(g.is_async for g in node.generators) or any(isinstance(s, _UNPUSHABLE_EXPR_NODES) for s in ast.walk(node)) or not (lg := node.generators[-1]).ifs:
            continue
        for idx, if_expr in enumerate(lg.ifs):
            probes = _unconditional_absence_probes_in(if_expr, target_lines, subject_source=subject_source)
            prefix_expr: ast.expr | None = None
            rem_test: ast.expr | None = if_expr if probes else None
            if not probes:
                if (sp := _split_prefix_guarded_boolop(if_expr, target_lines, subject_source=subject_source)) is None or not isinstance(sp[0], ast.And): continue
                _, prefix_expr, rem_test, probes = sp
            assert rem_test is not None
            subj, sdump = probes[0].subject, ast.dump(probes[0].subject)
            if any(oi != idx and any((p := _parse_absence_probe(c)) is not None and ast.dump(p.subject) == sdump for c in ast.walk(oif)) for oi, oif in enumerate(lg.ifs)): continue
            rem_ifs = (*lg.ifs[:idx], *((prefix_expr,) if prefix_expr is not None else ()))
            trail_ifs = tuple(lg.ifs[idx + 1:])
            probed_attrs = frozenset(p.attr_name for p in probes)
            needs_yield = any(isinstance(s, ast.Attribute) and s.attr in probed_attrs and ast.dump(s.value) == sdump for r in (node.elt, *trail_ifs) for s in ast.walk(r)) or any((p := _parse_absence_probe(c)) is not None and ast.dump(p.subject) == sdump for c in ast.walk(node.elt))
            pnodes = tuple(p.node for p in probes)
            if needs_yield:
                yt, kept = copy.deepcopy(rem_test), []
                for tif in trail_ifs:
                    if any(isinstance(s, ast.expr) and ast.dump(s) == sdump for s in ast.walk(tif)): yt = ast.BoolOp(op=ast.And(), values=[yt, copy.deepcopy(tif)])
                    else: kept.append(tif)
                site: AbsenceBranchSite = _YieldingCompFilterSite(subject=subj, probe_nodes=pnodes, method_body=(ast.If(test=yt, body=[ast.Expr(value=ast.Yield(value=copy.deepcopy(node.elt)))], orelse=[]),), is_whole_function=False, comp=node, remaining_last_ifs=rem_ifs, trailing_ifs=tuple(kept), item_name=_fresh_comp_item_name(function, node))
            else:
                site = _PredicateCompFilterSite(subject=subj, probe_nodes=pnodes, method_body=(ast.Return(value=copy.deepcopy(rem_test)),), is_whole_function=False, comp=node, remaining_last_ifs=rem_ifs, trailing_ifs=trail_ifs)
            if site.subject_allowed(): return site
    return None


def _extract_any_all_comprehension_absence_site(function: FunctionNode, target_lines: frozenset[int], *, subject_source: str | None=None) -> AbsenceBranchSite | None:
    for node in ast.walk(function):
        match node:
            case ast.Call(func=ast.Name(id='any' | 'all'), args=[ast.GeneratorExp(elt=elt, generators=gens) as comp], keywords=[]) if gens: pass
            case _: continue
        if any(isinstance(s, _UNPUSHABLE_EXPR_NODES) for s in ast.walk(comp)) or (lg := gens[-1]).is_async or not isinstance(lg.target, ast.Name) or (probe := _parse_absence_probe(elt)) is None or probe.node.lineno not in target_lines or not (isinstance(probe.subject, ast.Name) and probe.subject.id == lg.target.id) or (subject_source is not None and ast.unparse(probe.subject) != subject_source):
            continue
        sdump = ast.dump(probe.subject)
        if any(ast.dump(o.subject) == sdump for ie in lg.ifs for o in _absence_probes_in(ie, target_lines)): continue
        if (site := _GenCompAbsenceSite(subject=probe.subject, probe_nodes=(probe.node,), method_body=(ast.Return(value=copy.deepcopy(elt)),), is_whole_function=False, comp=comp, remaining_last_ifs=tuple(lg.ifs), returns_bool_flag=True)).subject_allowed():
            return site
    return None


def _extract_sum_comprehension_absence_site(function: FunctionNode, target_lines: frozenset[int], *, subject_source: str | None=None) -> AbsenceBranchSite | None:
    for node in ast.walk(function):
        match node:
            case ast.Call(func=ast.Name(id='sum'), args=[ast.GeneratorExp(elt=elt, generators=gens) as comp], keywords=[]) if gens and not any(g.is_async for g in gens):
                if not (lg := gens[-1]).ifs or any(isinstance(s, _UNPUSHABLE_EXPR_NODES) for e in (elt, *lg.ifs) for s in ast.walk(e)): continue
                last_if = lg.ifs[-1]
                probes = _unconditional_absence_probes_in(last_if, target_lines, subject_source=subject_source)
                prefix_expr, pushed_cond = (None, last_if) if probes else (None, None)
                if not probes and (sp := _split_prefix_guarded_boolop(last_if, target_lines, subject_source=subject_source)) is not None and isinstance(sp[0], ast.And):
                    _, prefix_expr, pushed_cond, probes = sp
                if not probes or pushed_cond is None: continue
                rem = (*lg.ifs[:-1], *((prefix_expr,) if prefix_expr is not None else ()))
                mbody = (ast.If(test=copy.deepcopy(pushed_cond), body=[ast.Return(value=copy.deepcopy(elt))], orelse=[]), ast.Return(value=ast.Constant(value=0)))
                if (site := _GenCompAbsenceSite(subject=probes[0].subject, probe_nodes=tuple(p.node for p in probes), method_body=mbody, is_whole_function=False, comp=comp, remaining_last_ifs=rem)).subject_allowed():
                    return site
    return None


def _has_break_or_yield(statements: Sequence[ast.stmt]) -> bool:
    stack: list[ast.AST] = list(statements)
    while stack:
        if isinstance((node := stack.pop()), (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)): continue
        if isinstance(node, (ast.Break, *YIELD_EXPRESSION_NODES)): return True
        if isinstance(node, LOOP_STATEMENT_NODES):
            if any(isinstance(s, YIELD_EXPRESSION_NODES) for s in ast.walk(node)): return True
            continue
        stack.extend(ast.iter_child_nodes(node))
    return False


def _is_bare_subject_attr(expr: ast.expr, subject_dump: str) -> bool: return isinstance(expr, ast.Attribute) and ast.dump(expr.value) == subject_dump


def _is_vacuous_attr_return(stmt: ast.If, subject_dump: str) -> bool:
    return len(stmt.body) == 1 and isinstance(stmt.body[0], ast.Return) and bool(vals := optional_values(stmt.body[0])) and _is_bare_subject_attr(vals[0], subject_dump)


def _rewrite_exits_to_true(statements: Sequence[ast.stmt], target_cls: type[ast.stmt], *, stop_loops: bool) -> tuple[ast.stmt, ...]:
    stop_types = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, *(LOOP_STATEMENT_NODES if stop_loops else ()))
    def _rw(node: ast.AST) -> ast.AST:
        if isinstance(node, stop_types): return node
        if isinstance(node, target_cls): return ast.Return(value=ast.Constant(value=True))
        for fname, val in ast.iter_fields(node):
            if isinstance(val, list): setattr(node, fname, [_rw(x) if isinstance(x, ast.AST) else x for x in val])
            elif isinstance(val, ast.AST): setattr(node, fname, _rw(val))
        return node
    return tuple(_rw(copy.deepcopy(st)) for st in statements)  # type: ignore[misc]


def _all_subject_probes_in(nodes: Sequence[ast.AST], subject_dump: str) -> tuple[ast.Compare, ...]:
    return tuple(p.node for r in nodes for n in ast.walk(r) if (p := _parse_absence_probe(n)) is not None and ast.dump(p.subject) == subject_dump)


def _non_none_callee_names(snapshot: CodemodSourceSnapshot, source_path: str, enclosure: FunctionEnclosure, function: FunctionNode) -> frozenset[str]:
    classes, auth = snapshot.compact_class_index.classes_by_symbol, snapshot.compact_class_index.declared_mro_authority
    def never_none(sym: str) -> bool: return sym in classes and (mro := auth.resolve(sym).mro_type) is not None and not any('__new__' in d.member_binding_names for d in mro.declarations)
    parsed = snapshot.parsed_module_for_source_path(source_path)
    safe = {d.qualname for d in classes.values() if d.file_path == source_path and '.' not in d.qualname and never_none(d.symbol)}
    for n in parsed.module.body:
        if isinstance(n, ast.ImportFrom) and (rm := parsed.module_path_identity.resolve_import_from_module(imported_module=n.module, level=n.level)) is not None:
            for a in n.names:
                if a.name != '*' and never_none(f'{rm}.{a.name}'): safe.add(a.asname or a.name)
    if (enc_sym := enclosure.class_receiver_symbol(snapshot)) is not None and never_none(enc_sym) and any(isinstance(d, ast.Name) and d.id == 'classmethod' for d in function.decorator_list) and function.args.args:
        safe.add(function.args.args[0].arg)
    return frozenset(safe)


def _extract_absence_if_site(container: list[ast.stmt], index: int, stmt: ast.If, whole_fn_body: list[ast.stmt], probes: tuple[ParsedAbsenceProbe, ...], *, in_loop_body: bool, allow_found_walrus: bool=False, non_none_callees: frozenset[str]=frozenset()) -> AbsenceBranchSite | None:
    subject, sdump, pnodes = probes[0].subject, ast.dump(probes[0].subject), tuple(p.node for p in probes)
    tail = container[index + 1:]
    if stmt.orelse:
        rep = (stmt,)
        is_w = container is whole_fn_body and len(whole_fn_body) == 1
        if _has_any_return(rep):
            if _always_terminates(stmt.body) and _always_terminates(stmt.orelse): return ReturningAbsenceBranchSite(subject=subject, probe_nodes=pnodes, method_body=rep, is_whole_function=is_w, replaced_nodes=rep)
            if tail and _always_terminates(tail) and not _has_break_or_continue((stmt, *tail)):
                ext = tuple(container[index:])
                return ReturningAbsenceBranchSite(subject=subject, probe_nodes=pnodes, method_body=ext, is_whole_function=container is whole_fn_body and index == 0, replaced_nodes=ext)
            return None
        return None if _has_loop_escape(rep) else VoidAbsenceBranchSite(subject=subject, probe_nodes=pnodes, method_body=rep, is_whole_function=is_w, replaced_nodes=rep)
    if tail and _always_terminates(tail) and (_always_terminates(stmt.body) or _has_any_return(stmt.body)) and not _has_break_or_continue((stmt, *tail)):
        rep, is_w = tuple(container[index:]), container is whole_fn_body and index == 0
        return (ReturningAbsenceBranchSite if _has_any_return(rep) else VoidAbsenceBranchSite)(subject=subject, probe_nodes=pnodes, method_body=rep, is_whole_function=is_w, replaced_nodes=rep)
    if container is whole_fn_body and tail and _always_void_terminates(stmt.body) and not _has_value_return(tail):
        rep = tuple(container[index:])
        return VoidAbsenceBranchSite(subject=subject, probe_nodes=pnodes, method_body=rep, is_whole_function=index == 0, replaced_nodes=rep)
    if container is not whole_fn_body and tail and _always_void_terminates(stmt.body) and _has_any_return(stmt.body) and not _has_value_return(tail) and not _has_loop_escape(tail):
        rep = tuple(container[index:])
        return _TemplatedStatementSite(subject=subject, probe_nodes=_all_subject_probes_in(rep, sdump) or pnodes, method_body=(*_rewrite_exits_to_true(rep, ast.Return, stop_loops=False), ast.Return(value=ast.Constant(value=False))), is_whole_function=False, replaced_nodes=rep, returns_bool_flag=True, render_fn=lambda c, i: f'if {c}:\n{i}    return')
    if in_loop_body and tail and _ends_with_continue_only(stmt.body) and not _has_non_continue_loop_escape(tail):
        rw_if = ast.If(test=stmt.test, body=[*stmt.body[:-1], ast.Return(value=None)], orelse=[])
        return VoidAbsenceBranchSite(subject=subject, probe_nodes=pnodes, method_body=(rw_if, *_rewrite_loop_continues_to_returns(tail)), is_whole_function=False, replaced_nodes=tuple(container[index:]))
    if not in_loop_body and len(tail) >= 2 and isinstance(tail[-1], ast.Continue) and _ends_with_continue_only(stmt.body) and not _has_non_continue_loop_escape(tail):
        rw_if = ast.If(test=stmt.test, body=[*stmt.body[:-1], ast.Return(value=None)], orelse=[])
        return _TemplatedStatementSite(subject=subject, probe_nodes=pnodes, method_body=(rw_if, *_rewrite_loop_continues_to_returns(tail[:-1])), is_whole_function=False, replaced_nodes=tuple(container[index:]), is_void_flag=True, render_fn=lambda c, i: f'{c}\n{i}continue')
    if allow_found_walrus and in_loop_body and _has_value_return((lslice := tuple(container[index:]))) and not _has_break_or_yield(lslice) and _all_returns_proved_non_none(lslice, sdump, non_none_callees) and (len(lslice) > 1 or not _is_vacuous_attr_return(stmt, sdump)):
        return _TemplatedStatementSite(subject=subject, probe_nodes=_all_subject_probes_in(lslice, sdump) or pnodes, method_body=(*_rewrite_loop_continues_to_returns(lslice), ast.Return(value=ast.Constant(value=None))), is_whole_function=False, replaced_nodes=lslice, render_fn=lambda c, i: f'if (_found := {c}) is not None:\n{i}    return _found')
    if allow_found_walrus and _always_terminates(stmt.body) and _has_value_return(stmt.body) and not _has_break_or_continue(stmt.body) and not _has_break_or_yield(stmt.body) and _all_returns_proved_non_none((stmt,), sdump, non_none_callees) and not _is_vacuous_attr_return(stmt, sdump):
        return _TemplatedStatementSite(subject=subject, probe_nodes=pnodes, method_body=(stmt, ast.Return(value=ast.Constant(value=None))), is_whole_function=False, replaced_nodes=(stmt,), render_fn=lambda c, i: f'if (_found := {c}) is not None:\n{i}    return _found')
    if not _has_any_return(stmt.body) and not _has_loop_escape(stmt.body):
        sname, end_idx = subject.id if isinstance(subject, ast.Name) else None, index
        for ci in range(index + 1, len(container)):
            sib = container[ci]
            if _has_any_return((sib,)) or _has_loop_escape((sib,)) or (sname is not None and sname in names_stored_in((sib,))): break
            if _all_subject_probes_in((sib,), sdump): end_idx = ci
        rep = tuple(container[index:end_idx + 1])
        return VoidAbsenceBranchSite(subject=subject, probe_nodes=_all_subject_probes_in(rep, sdump) or pnodes, method_body=rep, is_whole_function=container is whole_fn_body and index == 0 and end_idx == len(whole_fn_body) - 1, replaced_nodes=rep)
    return None


def _split_prefix_guarded_boolop(test: ast.expr, target_lines: frozenset[int], *, subject_source: str | None=None) -> tuple[ast.boolop, ast.expr, ast.expr, tuple[ParsedAbsenceProbe, ...]] | None:
    if not isinstance(test, ast.BoolOp) or len(test.values) < 2: return None
    all_p = tuple(p for p in _absence_probes_in(test, target_lines) if subject_source is None or ast.unparse(p.subject) == subject_source)
    if not all_p or len((dumps := frozenset(ast.dump(p.subject) for p in all_p))) != 1: return None
    tdump, = dumps
    for idx, val in enumerate(test.values[1:], start=1):
        if (cand := _leading_unconditional_probe(val)) is None or ast.dump(cand.subject) != tdump or (subject_source is not None and ast.unparse(cand.subject) != subject_source): continue
        pre, rem = test.values[:idx], test.values[idx:]
        if any(ast.dump(p.subject) == tdump for pe in pre for p in _absence_probes_in(pe, target_lines)): return None
        rem_p = tuple(p for re_ in rem for p in _absence_probes_in(re_, target_lines) if ast.dump(p.subject) == tdump)
        return None if len(rem_p) != len(all_p) else (test.op, pre[0] if len(pre) == 1 else ast.BoolOp(op=test.op, values=pre), rem[0] if len(rem) == 1 else ast.BoolOp(op=test.op, values=rem), rem_p)
    return None


def _extract_prefix_guarded_absence_if_site(container: list[ast.stmt], index: int, stmt: ast.If, whole_fn_body: list[ast.stmt], target_lines: frozenset[int], *, subject_source: str | None=None, in_loop_body: bool, allow_found_walrus: bool=False, non_none_callees: frozenset[str]=frozenset()) -> AbsenceBranchSite | None:
    same_elif = stmt.orelse[0] if len(stmt.orelse) == 1 and isinstance(stmt.orelse[0], ast.If) else None
    if (sp := _split_prefix_guarded_boolop(stmt.test, target_lines, subject_source=subject_source)) is None: return None
    op, gexpr, rem_test, probes = sp
    subject, sdump, pnodes = probes[0].subject, ast.dump(probes[0].subject), tuple(p.node for p in probes)
    if same_elif is not None:
        if not isinstance(op, ast.And) or same_elif.orelse or ast.dump(same_elif.test) != ast.dump(gexpr): return None
        inner = ast.If(test=rem_test, body=list(stmt.body), orelse=list(same_elif.body))
        return None if _has_any_return((inner,)) or _has_loop_escape((inner,)) else _PrefixGuardedAndSite(subject=subject, probe_nodes=pnodes, method_body=(inner,), is_whole_function=False, replaced_nodes=(stmt,), guard_expr=gexpr)
    tail = container[index + 1:]
    if isinstance(op, ast.Or):
        if stmt.orelse:
            return _PrefixGuardedOrSite(subject=subject, probe_nodes=pnodes, method_body=(ast.If(test=rem_test, body=list(stmt.body), orelse=list(stmt.orelse)),), is_whole_function=False, replaced_nodes=(stmt,), guard_expr=gexpr, guard_body=tuple(stmt.body), returns_value=True) if _has_any_return((stmt,)) and _always_terminates(stmt.body) and _always_terminates(stmt.orelse) else None
        if tail and _always_terminates(stmt.body) and _always_terminates(tail):
            rep = tuple(container[index:])
            return _PrefixGuardedOrSite(subject=subject, probe_nodes=pnodes, method_body=(ast.If(test=rem_test, body=list(stmt.body), orelse=[]), *tail), is_whole_function=False, replaced_nodes=rep, guard_expr=gexpr, guard_body=tuple(stmt.body), returns_value=_has_any_return(rep))
        if container is whole_fn_body and tail and _always_void_terminates(stmt.body) and not _has_value_return(tail):
            return _PrefixGuardedOrSite(subject=subject, probe_nodes=pnodes, method_body=(ast.If(test=rem_test, body=list(stmt.body), orelse=[]), *tail), is_whole_function=False, replaced_nodes=tuple(container[index:]), guard_expr=gexpr, guard_body=tuple(stmt.body), returns_value=False)
        if in_loop_body and tail and _ends_with_continue_only(stmt.body) and not _has_non_continue_loop_escape(tail):
            return _PrefixGuardedOrSite(subject=subject, probe_nodes=pnodes, method_body=(ast.If(test=rem_test, body=[*stmt.body[:-1], ast.Return(value=None)], orelse=[]), *_rewrite_loop_continues_to_returns(tail)), is_whole_function=False, replaced_nodes=tuple(container[index:]), guard_expr=gexpr, guard_body=tuple(stmt.body), returns_value=False)
        if not _has_any_return(stmt.body) and not _has_loop_escape(stmt.body):
            return (_PrefixGuardedOrSite if _always_terminates(stmt.body) else _OrElseGuardedSite)(subject=subject, probe_nodes=pnodes, method_body=(ast.If(test=rem_test, body=list(stmt.body), orelse=[]),), is_whole_function=False, replaced_nodes=(stmt,), guard_expr=gexpr, guard_body=tuple(stmt.body), returns_value=False)
        return None
    if isinstance(op, ast.And):
        gsrc = ast.unparse(gexpr)
        if stmt.orelse:
            return _PrefixGuardedAndReturningSite(subject=subject, probe_nodes=pnodes, method_body=(ast.If(test=rem_test, body=list(stmt.body), orelse=list(stmt.orelse)),), is_whole_function=False, replaced_nodes=(stmt,), guard_expr=gexpr, fallback_return=fb) if _always_terminates(stmt.body) and _has_any_return(stmt.body) and (fb := _trivial_pure_return(stmt.orelse)) is not None else None
        if tail and _always_terminates(stmt.body) and _has_any_return(stmt.body) and (fb := _trivial_pure_return(tail)) is not None:
            return _PrefixGuardedAndReturningSite(subject=subject, probe_nodes=pnodes, method_body=(ast.If(test=rem_test, body=list(stmt.body), orelse=[]), *tail), is_whole_function=False, replaced_nodes=tuple(container[index:]), guard_expr=gexpr, fallback_return=fb)
        if allow_found_walrus and _always_terminates(stmt.body) and _has_value_return(stmt.body) and not _has_break_or_continue(stmt.body) and not _has_break_or_yield(stmt.body) and _all_returns_proved_non_none((ast.If(test=rem_test, body=list(stmt.body), orelse=[]),), sdump, non_none_callees) and not _is_vacuous_attr_return(stmt, sdump):
            return _TemplatedStatementSite(subject=subject, probe_nodes=pnodes, method_body=(ast.If(test=rem_test, body=list(stmt.body), orelse=[]), ast.Return(value=ast.Constant(value=None))), is_whole_function=False, replaced_nodes=(stmt,), guards=(gexpr,), render_fn=lambda c, i, gs=gsrc: f'if {gs} and (_found := {c}) is not None:\n{i}    return _found')
        if in_loop_body and not _has_any_return(stmt.body) and not _has_non_continue_loop_escape(stmt.body) and _has_break_or_continue(stmt.body):
            return _TemplatedStatementSite(subject=subject, probe_nodes=pnodes, method_body=(ast.If(test=rem_test, body=list(_rewrite_exits_to_true(stmt.body, ast.Continue, stop_loops=True)), orelse=[]), ast.Return(value=ast.Constant(value=False))), is_whole_function=False, replaced_nodes=(stmt,), guards=(gexpr,), returns_bool_flag=True, render_fn=lambda c, i, gs=gsrc: f'if {gs} and {c}:\n{i}    continue')
        if not _has_any_return(stmt.body) and not _has_loop_escape(stmt.body):
            return _PrefixGuardedAndSite(subject=subject, probe_nodes=pnodes, method_body=(ast.If(test=rem_test, body=list(stmt.body), orelse=[]),), is_whole_function=False, replaced_nodes=(stmt,), guard_expr=gexpr)
    return None


def _is_trivial_short_circuit_expr(expr: ast.expr, subject: ast.expr) -> bool:
    match expr:
        case ast.Constant() | ast.Tuple(elts=[]) | ast.List(elts=[]) | ast.Set(elts=[]) | ast.Dict(keys=[]): return True
        case ast.Name(): return ast.dump(expr) != ast.dump(subject)
    return False


def _extract_prefix_guarded_absence_ternary_site(node: ast.IfExp, target_lines: frozenset[int], *, subject_source: str | None=None, allow_found_walrus: bool=False, non_none_callees: frozenset[str]=frozenset()) -> AbsenceBranchSite | None:
    if _skip_trivial_ternary(node.body, node.orelse) or (sp := _split_prefix_guarded_boolop(node.test, target_lines, subject_source=subject_source)) is None: return None
    op, gexpr, rem_test, probes = sp
    inner = ast.IfExp(test=rem_test, body=node.body, orelse=node.orelse)
    pnodes = tuple(p.node for p in probes)
    if isinstance(op, ast.Or) and _is_trivial_short_circuit_expr(node.body, probes[0].subject):
        return _PrefixGuardedOrTernarySite(subject=probes[0].subject, probe_nodes=pnodes, method_body=(ast.Return(value=inner),), is_whole_function=False, node=node, guard_expr=gexpr, short_circuit_expr=node.body)
    if isinstance(op, ast.And) and _is_trivial_short_circuit_expr(node.orelse, probes[0].subject):
        return _PrefixGuardedAndTernarySite(subject=probes[0].subject, probe_nodes=pnodes, method_body=(ast.Return(value=inner),), is_whole_function=False, node=node, guard_expr=gexpr, short_circuit_expr=node.orelse)
    if isinstance(op, ast.And) and allow_found_walrus:
        subj, sdump, gdump = probes[0].subject, ast.dump(probes[0].subject), ast.dump(gexpr)
        if _expr_proved_non_none(node.body, _is_not_none_guard_dumps(rem_test), sdump, non_none_callees) and not _is_bare_subject_attr(node.body, sdump):
            arms, cprobes, tail_expr = [(rem_test, node.body)], [p.node for p in probes], node.orelse
            while isinstance(tail_expr, ast.IfExp):
                if (ns := _split_prefix_guarded_boolop(tail_expr.test, frozenset(range(tail_expr.test.lineno, (tail_expr.test.end_lineno or tail_expr.test.lineno) + 1)), subject_source=subject_source)) is None: break
                nop, ng, nr, np = ns
                if not isinstance(nop, ast.And) or ast.dump(ng) != gdump or ast.dump(np[0].subject) != sdump or not _expr_proved_non_none(tail_expr.body, _is_not_none_guard_dumps(nr), sdump, non_none_callees) or _is_bare_subject_attr(tail_expr.body, sdump): break
                arms.append((nr, tail_expr.body)); cprobes.extend(p.node for p in np); tail_expr = tail_expr.orelse
            mexpr: ast.expr = ast.Constant(value=None)
            for at, ab in reversed(arms): mexpr = ast.IfExp(test=at, body=ab, orelse=mexpr)
            gsrc, scsrc = ast.unparse(gexpr), ast.unparse(tail_expr)
            return _TemplatedExprSite(subject=subj, probe_nodes=tuple(cprobes), method_body=(ast.Return(value=mexpr),), is_whole_function=False, node=node, guards=(gexpr,), render_fn=lambda c, _i, gs=gsrc, sc=scsrc: f'(_found if {gs} and (_found := {c}) is not None else {sc})')
    return None


def _extract_composite_ternary_site(function: FunctionNode, body: list[ast.stmt], target_lines: frozenset[int], *, subject_source: str | None=None) -> AbsenceBranchSite | None:
    whole_ret = body[0].value if len(body) == 1 and isinstance(body[0], ast.Return) else None
    if not target_lines: return None
    min_t, max_t = min(target_lines), max(target_lines)
    walked = list(ast.walk(function))
    all_ifexps = [s for s in walked if isinstance(s, ast.IfExp)]
    if len(all_ifexps) < 2 or not any(s.lineno <= max_t and (s.end_lineno or s.lineno) >= min_t for s in all_ifexps): return None
    best: tuple[int, AbsenceBranchSite] | None = None
    for node in walked:
        if not isinstance(node, (ast.Tuple, ast.List, ast.Dict, ast.Call)) or (node.end_lineno or node.lineno) < min_t or node.lineno > max_t: continue
        sub_nodes = list(ast.walk(node))
        if any(isinstance(s, (*_UNPUSHABLE_EXPR_NODES, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)) for s in sub_nodes): continue
        ifexps = [s for s in sub_nodes if isinstance(s, ast.IfExp)]
        if len(ifexps) < 2: continue
        msubj: ast.expr | None = None
        mdump: str | None = None
        pnodes: list[ast.Compare] = []
        valid_cnt, hits = 0, False
        for ie in ifexps:
            if _skip_trivial_ternary(ie.body, ie.orelse) or (lead := _leading_unconditional_probe(ie.test)) is None or (subject_source is not None and ast.unparse(lead.subject) != subject_source): continue
            cd = ast.dump(lead.subject)
            if mdump is None: msubj, mdump = lead.subject, cd
            elif cd != mdump: continue
            ie_p = tuple(p for sub in ast.walk(ie.test) if (p := _parse_absence_probe(sub)) is not None and ast.dump(p.subject) == mdump)
            if not ie_p: continue
            valid_cnt += 1
            for p in ie_p:
                pnodes.append(p.node)
                if p.node.lineno in target_lines: hits = True
        if not hits or valid_cnt < 2 or msubj is None or mdump is None: continue
        cids = {id(p) for p in pnodes}
        if any((p := _parse_absence_probe(s)) is not None and ast.dump(p.subject) == mdump and id(p.node) not in cids for s in sub_nodes): continue
        span = (node.end_lineno or node.lineno) - node.lineno
        cand = _TemplatedExprSite(subject=msubj, probe_nodes=tuple(pnodes), method_body=(ast.Return(value=node),), is_whole_function=node is whole_ret, node=node, pure_or_subscript_only=True)
        if best is None or span < best[0]: best = (span, cand)
    return None if best is None else best[1]


def _is_statically_bool_expr(expr: ast.expr) -> bool:
    match expr:
        case ast.Compare() | ast.UnaryOp(op=ast.Not()) | ast.Constant(value=bool()) | ast.Call(func=ast.Name(id='bool' | 'isinstance' | 'issubclass' | 'any' | 'all')): return True
        case ast.BoolOp(values=values): return all(_is_statically_bool_expr(v) for v in values)
    return False


def _boolop_is_domain_predicate(expr: ast.BoolOp, subject: ast.expr) -> bool:
    if len(expr.values) < 2 or any(isinstance(s, _UNPUSHABLE_EXPR_NODES) for s in ast.walk(expr)): return False
    sdump = ast.dump(subject)
    def _has_ext(n: ast.AST) -> bool:
        if isinstance(n, ast.expr) and ast.dump(n) == sdump: return False
        match n:
            case ast.Call(func=ast.Name(id=nm)) if nm not in PURE_BUILTINS: return True
            case ast.Call(func=ast.Attribute()): return True
            case ast.Name(id=nm, ctx=ast.Load()) if nm not in PURE_BUILTINS: return True
        return any(_has_ext(c) for c in ast.iter_child_nodes(n))
    return _has_ext(expr)


def _extract_boolop_absence_site(function: FunctionNode, body: list[ast.stmt], target_lines: frozenset[int], *, subject_source: str | None=None) -> AbsenceBranchSite | None:
    whole_ret = body[0].value if len(body) == 1 and isinstance(body[0], ast.Return) else None
    for node in ast.walk(function):
        if not isinstance(node, ast.BoolOp) or len(node.values) < 2: continue
        if (probes := _unconditional_absence_probes_in(node, target_lines, subject_source=subject_source)) and _boolop_is_domain_predicate(node, probes[0].subject):
            site = _TemplatedExprSite(subject=probes[0].subject, probe_nodes=tuple(p.node for p in probes), method_body=(ast.Return(value=node),), is_whole_function=node is whole_ret, node=node, returns_bool_flag=_is_statically_bool_expr(node))
            if site.subject_allowed(): return site
        if (sp := _split_prefix_guarded_boolop(node, target_lines, subject_source=subject_source)) is not None:
            op, gexpr, rem_test, sps = sp
            if isinstance(rem_test, ast.BoolOp) and _boolop_is_domain_predicate(rem_test, sps[0].subject):
                gsrc, kw = ast.unparse(gexpr), 'and' if isinstance(op, ast.And) else 'or'
                gsite = _TemplatedExprSite(subject=sps[0].subject, probe_nodes=tuple(p.node for p in sps), method_body=(ast.Return(value=rem_test),), is_whole_function=False, node=node, guards=(gexpr,), returns_bool_flag=_is_statically_bool_expr(rem_test), render_fn=lambda c, _i, gs=gsrc, opk=kw: f'{gs} {opk} {c}')
                if gsite.subject_allowed(): return gsite
    return None


def _enclosing_comprehension_locals(function: FunctionNode, target: ast.AST, subject: ast.expr) -> frozenset[str]:
    tid, sname = id(target), subject.id if isinstance(subject, ast.Name) else None
    return frozenset(sub.id for n in ast.walk(function) if isinstance(n, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)) and any(id(s) == tid for s in ast.walk(n)) for g in n.generators for sub in ast.walk(g.target) if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store) and sub.id != sname)


def find_absence_branch_site(function: FunctionNode, source_text: str, test_line: int, *, subject_source: str | None=None, non_none_callees: frozenset[str]=frozenset()) -> AbsenceBranchSite | None:
    target_lines = frozenset((test_line,))
    allow_walrus = not any(isinstance(n, ast.Name) and n.id == '_found' for n in ast.walk(function))
    body = _body_without_docstring(function)
    src_lines = source_text.splitlines()
    def _try_ternary(ie: ast.IfExp, is_whole: bool) -> AbsenceBranchSite | None:
        if (probes := _unconditional_absence_probes_in(ie.test, target_lines, subject_source=subject_source)) and not _skip_trivial_ternary(ie.body, ie.orelse):
            t = TernaryAbsenceBranchSite(subject=probes[0].subject, probe_nodes=tuple(p.node for p in probes), method_body=(ast.Return(value=ie),), is_whole_function=is_whole, node=ie)
            if t.subject_allowed(): return t
        if (pg := _extract_prefix_guarded_absence_ternary_site(ie, target_lines, subject_source=subject_source, allow_found_walrus=allow_walrus, non_none_callees=non_none_callees)) is not None and pg.subject_allowed(): return pg
        return None
    for container, index, stmt, in_loop in _statement_list_children(body):
        if isinstance(stmt, ast.If):
            is_elif = 1 <= stmt.lineno <= len(src_lines) and src_lines[stmt.lineno - 1].lstrip().startswith('elif ')
            ec, ei, el = ([stmt], 0, False) if is_elif else (container, index, in_loop)
            probes = _unconditional_absence_probes_in(stmt.test, target_lines, subject_source=subject_source)
            ext = _extract_absence_if_site(ec, ei, stmt, body, probes, in_loop_body=el, allow_found_walrus=allow_walrus, non_none_callees=non_none_callees) if probes else None
            if ext is None: ext = _extract_prefix_guarded_absence_if_site(ec, ei, stmt, body, target_lines, subject_source=subject_source, in_loop_body=el, allow_found_walrus=allow_walrus, non_none_callees=non_none_callees)
            if ext is not None:
                if is_elif:
                    if ext.replaced_ast_nodes() == (stmt,) and (es := _ElifAbsenceBranchSite(subject=ext.subject, probe_nodes=ext.probe_nodes, method_body=ext.method_body, is_whole_function=False, inner=ext)).subject_allowed(): return es
                elif ext.subject_allowed(): return ext
        if isinstance(stmt, ast.Return) and isinstance(stmt.value, ast.IfExp) and (ext := _try_ternary(stmt.value, container is body and len(body) == 1)) is not None: return ext
    if (comp := _extract_composite_ternary_site(function, body, target_lines, subject_source=subject_source)) is not None and comp.subject_allowed(): return comp
    for node in ast.walk(function):
        if isinstance(node, ast.IfExp) and (ext := _try_ternary(node, False)) is not None: return ext
    return _extract_sum_comprehension_absence_site(function, target_lines, subject_source=subject_source) or _extract_any_all_comprehension_absence_site(function, target_lines, subject_source=subject_source) or _extract_comprehension_filter_absence_site(function, target_lines, subject_source=subject_source) or _extract_boolop_absence_site(function, body, target_lines, subject_source=subject_source)


def _call_argument_for_parameter(call: ast.Call, param_name: str, positional_indices: tuple[int, ...]) -> ast.expr | None:
    for kw in call.keywords:
        if kw.arg == param_name: return kw.value
    return next((None if pi >= len(call.args) or any(isinstance(a, ast.Starred) for a in call.args[:pi + 1]) else call.args[pi] for pi in positional_indices), None)


def _require_parameter_callers_within_owner(snapshot: CodemodSourceSnapshot, source_path: str, enclosure: FunctionEnclosure, function: FunctionNode, site: AbsenceBranchSite, owner_symbol: str, owner_qualname: str) -> None:
    if not isinstance(site.subject, ast.Name): return
    param_name = site.subject.id
    all_pos = (*function.args.posonlyargs, *function.args.args)
    call_pos = all_pos[1:] if enclosure.receiver_symbol(snapshot) is not None or enclosure.class_receiver_symbol(snapshot) is not None else all_pos
    pos_idxs = tuple(i for i, a in enumerate(call_pos) if a.arg == param_name)
    if not pos_idxs and param_name not in {a.arg for a in function.args.kwonlyargs}: return
    index = snapshot.compact_class_index
    classes = index.classes_by_symbol
    owner_family = frozenset((owner_symbol, *index.descendant_symbols(owner_symbol)))
    typing = DeclaredReceiverTyping.from_projections(snapshot.compact_class_projections, index)
    sdump = ast.dump(site.subject)
    probed_attrs = frozenset(n.attr for e in site.guard_exprs() for n in ast.walk(e) if isinstance(n, ast.Attribute) and ast.dump(n.value) == sdump)
    ancs_with_attr = tuple(anc for anc in index.ancestor_symbols(owner_symbol) if (d := classes.get(anc)) is not None and any(a in d.member_binding_names for a in probed_attrs))
    decl_cls = enclosure.declaring_class_symbol(snapshot)
    callee_fam = frozenset((decl_cls, *index.descendant_symbols(decl_cls), *index.ancestor_symbols(decl_cls))) if decl_cls is not None else frozenset()
    src_mod, bindings = snapshot.parsed_module_for_source_path(source_path), snapshot.module_binding_proof
    exp_qual = f'{src_mod.module_name}.{function.name}'
    cand_mods = ((src_mod, tuple(n for n in ast.walk(enclosure.enclosing_function_chain()[0]) if isinstance(n, ast.Call))),) if isinstance(enclosure, NestedFunctionEnclosure) else tuple((p, p.syntax_index.instances_of(ast.Call)) for p in snapshot.parsed_modules if function.name in p.source)
    unproved: list[tuple[str, int, ast.expr]] = []
    for parsed, calls in cand_mods:
        resolver = ProbeOwnerResolver.of(parsed)
        for call in calls:
            if decl_cls is not None:
                if not (isinstance(call.func, ast.Attribute) and call.func.attr == function.name): continue
                if (rsyms := resolver.owner(call.func.value).path.declared(typing).class_symbols()) and all(s in classes and s not in callee_fam and callee_fam.isdisjoint(index.descendant_symbols(s)) for s in rsyms): continue
            else:
                if not ((isinstance(call.func, ast.Name) and call.func.id == function.name) or (isinstance(call.func, ast.Attribute) and call.func.attr == function.name)): continue
                if (w := bindings.reference_or_builtin_witness_at(parsed, call.func, line=call.lineno)) is not None and w.qualified_name != exp_qual: continue
            if (arg_expr := _call_argument_for_parameter(call, param_name, pos_idxs)) is None: continue
            NeedsInput.fail_if(isinstance(arg_expr, ast.Constant) and arg_expr.value is None, f'{parsed.file_path}:{call.lineno} passes `None` to `{function.name}({param_name}: {owner_qualname})`; pushing onto `{owner_qualname}` would raise `AttributeError` at runtime', NeededInput.SOURCE_CHANGE)
            if (po := resolver.owner(arg_expr)).path.declared(typing).class_symbols():
                if (out := po.outside_family_symbols(typing, owner_family)):
                    raise NeedsInput(f"{parsed.file_path}:{call.lineno} passes `{ast.unparse(arg_expr)}` of type `{out[0]}` to `{function.name}({param_name}: {owner_qualname})`, outside `{owner_qualname}`'s hierarchy; widen `{function.name}`'s parameter annotation or narrow the caller before pushing", NeededInput.SOURCE_CHANGE)
                continue
            if ancs_with_attr: unproved.append((parsed.file_path, call.lineno, arg_expr))
    if unproved:
        spans = tuple(ReceiverSpan.of(fp, expr) for fp, _, expr in unproved)
        inferred = snapshot.type_checker.receiver_types(spans)
        for (fp, ln, ae), sp in zip(unproved, spans):
            if isinstance((ans := inferred.get(sp)), InferredReceiverType) and ans.classes and any(s not in owner_family for s in ans.classes):
                raise NeedsInput(f"{fp}:{ln} passes `{ast.unparse(ae)}` of inferred type `{ans.spelled}` to `{function.name}({param_name}: {owner_qualname})`, outside `{owner_qualname}`'s hierarchy; widen `{function.name}`'s parameter annotation or narrow the caller before pushing", NeededInput.SOURCE_CHANGE)


def _matching_existing_method_names(owner_node: ast.ClassDef, index: object, owner_symbol: str, rewritten_body: tuple[ast.stmt, ...], captured_args: tuple[CapturedArgument, ...], is_async: bool, import_edits: tuple[NominalSourceEdit, ...], dispatch_kind: DispatchKind=InstanceDispatchKind()) -> tuple[str, ...]:
    if import_edits: return ()
    gen_params = (dispatch_kind.receiver, *(a.param_name for a in captured_args))
    if (gen_dumps := _normalized_body_dumps(rewritten_body, gen_params)) is None: return ()
    classes = index.classes_by_symbol  # type: ignore[attr-defined]
    desc_names = {n for ds in index.descendant_symbols(owner_symbol) if (d := classes.get(ds)) is not None for n in d.member_binding_names}  # type: ignore[attr-defined]
    matches: list[str] = []
    for st in FunctionDefinition.within(owner_node.body):
        if not dispatch_kind.matches_method_decorators(st.decorator_list) or isinstance(st, ast.AsyncFunctionDef) != is_async or (st.name.startswith('__') and st.name.endswith('__')) or st.name in desc_names: continue
        a = st.args
        if a.posonlyargs or a.kwonlyargs or variadic_parameters(a) or a.defaults or len(a.args) != len(gen_params): continue
        if _normalized_body_dumps(st.body, tuple(x.arg for x in a.args)) == gen_dumps: matches.append(st.name)
    return tuple(matches)


def _upgrade_to_assigning_site(function: FunctionNode, site: AbsenceBranchSite, escaping: Sequence[str]) -> AbsenceBranchSite | None:
    if not escaping: return None
    tnames, tset = tuple(escaping), frozenset(escaping)
    if not site.method_body or not isinstance(site.method_body[0], ast.If) or any(isinstance(n, SCOPE_DECLARATION_NODES) and any(nm in tset for nm in n.names) for n in ast.walk(function)) or any(isinstance(n, ast.Name) and isinstance(n.ctx, ast.Del) and n.id in tset for st in site.method_body for n in ast.walk(st)):
        return None
    has_subj = isinstance(site.subject, ast.Name) and site.subject.id in tset
    replaced = site.replaced_ast_nodes()
    ret_val: ast.expr = ast.Name(id=tnames[0], ctx=ast.Load()) if len(tnames) == 1 else ast.Tuple(elts=[ast.Name(id=nm, ctx=ast.Load()) for nm in tnames], ctx=ast.Load())
    all_rebind = bool(replaced) and not _has_any_return(replaced) and all(_is_definitely_bound_before(function, replaced[0], nm) for nm in tnames)
    if len(site.method_body) > 1:
        return None if has_subj or not all_rebind or (rw := _rewrite_bare_returns_for_assigning_targets(site.method_body, tnames)) is None else site.with_assigning_targets(tnames, (*rw, ast.Return(value=ret_val)), reassigned_targets=tset)
    if_st = site.method_body[0]
    fresh = frozenset(nm for nm in tnames if if_st.orelse and not _has_any_return((if_st,)) and _definitely_assigns_in_block((if_st,), nm) and not _reads_before_assign_in_block((if_st,), nm))
    if not has_subj and fresh == tset: return site.with_assigning_targets(tnames, (if_st, ast.Return(value=ret_val)), reassigned_targets=frozenset())
    prebound = tset - fresh
    if if_st.orelse and not has_subj and bool(replaced) and not _has_any_return(replaced) and all(_is_definitely_bound_before(function, replaced[0], nm) for nm in prebound):
        return None if (rw := _rewrite_bare_returns_for_assigning_targets((if_st,), tnames)) is None else site.with_assigning_targets(tnames, (*rw, ast.Return(value=ret_val)), reassigned_targets=prebound)
    if not if_st.orelse and all_rebind:
        if (rw := _rewrite_bare_returns_for_assigning_targets((if_st,), tnames)) is None: return None
        rw_if = rw[0]
        assert isinstance(rw_if, ast.If)
        if len(tnames) == 1 and rw_if.body:
            match rw_if.body[-1]:
                case ast.Assign(targets=[ast.Name(id=lhs)], value=rhs) if lhs == tnames[0] and tnames[0] not in names_stored_in(rw_if.body[:-1]):
                    return site.with_assigning_targets(tnames, (ast.If(test=rw_if.test, body=[*rw_if.body[:-1], ast.Return(value=rhs)], orelse=[]), ast.Return(value=ret_val)), reassigned_targets=frozenset())
        if not has_subj: return site.with_assigning_targets(tnames, (rw_if, ast.Return(value=ret_val)), reassigned_targets=tset)
    return None


def _recv_attr(node: ast.AST, receiver: str) -> str | None:
    return node.attr if isinstance(node, ast.Attribute) and _expr_name_id(node.value) == receiver else None


def _is_simple_trampoline_stmt(stmt: ast.stmt, param_names: frozenset[str]) -> bool:
    match stmt:
        case ast.Return(): return True
        case ast.Expr(value=val): return (c := _expr_call(val)) is not None and _expr_name_id(c.func) in param_names
        case ast.If(body=b, orelse=o): return all(_is_simple_trampoline_stmt(ch, param_names) for ch in (*b, *o))
    return False


def _optional_callback_trampoline_reason(body: tuple[ast.stmt, ...], receiver: str, owner_name: str, param_names: frozenset[str]) -> str | None:
    if not param_names: return None
    probed: set[str] = set()
    cb_calls: list[tuple[ast.Call, str]] = []
    wrapped: set[int] = set()
    has_other = False
    def _is_owner_ctor(call: ast.Call) -> bool:
        if _expr_name_id(call.func) == owner_name: return True
        return (inn := _expr_call(call.func)) is not None and _expr_name_id(inn.func) == 'type' and len(inn.args) == 1 and not inn.keywords and _expr_name_id(inn.args[0]) == receiver
    def _visit(node: ast.AST) -> None:
        nonlocal has_other
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and len(node.comparators) == 1 and isinstance(node.ops[0], (ast.Is, ast.IsNot)):
            if _is_none_const_expr(node.comparators[0]) and (a := _recv_attr(node.left, receiver)) is not None: probed.add(a)
            elif _is_none_const_expr(node.left) and (a := _recv_attr(node.comparators[0], receiver)) is not None: probed.add(a)
        elif isinstance(node, ast.Call):
            if (callee := _expr_name_id(node.func)) is not None and callee in param_names: cb_calls.append((node, callee))
            else:
                has_other = True
                if _is_owner_ctor(node): wrapped.update(id(arg) for arg in (*node.args, *(kw.value for kw in node.keywords)) if _expr_call(arg) is not None)
        visit_children(node, _visit)
    for st in body: _visit(st)
    if not probed or not cb_calls: return None
    eff = effective_method_statements(list(body), param_names)
    is_pure = not has_other and bool(eff) and all(_is_simple_trampoline_stmt(st, param_names) for st in eff)
    fwd = any(id(c) not in wrapped and any((a := _recv_attr(arg, receiver)) is not None and a in probed for arg in (*c.args, *(kw.value for kw in c.keywords))) for c, _ in cb_calls)
    return None if not (is_pure or fwd) else f"pushing this absence branch onto flat `{owner_name}` would synthesize an optional-field callback trampoline (Pattern 82: probing `self.{', '.join(sorted(probed))}` to invoke caller callback(s) `{', '.join(sorted({cb for _, cb in cb_calls}))}`); split `{owner_name}` into present/absent state subtypes owning the domain behavior instead"


@dataclass(frozen=True, kw_only=True)
class ForeignAbsenceBranchProof(MethodTargetProofABC):
    site: AbsenceBranchSite
    owner: ResolvedClassTarget
    owner_symbol: str
    method_body: tuple[ast.stmt, ...]
    method_name: str
    docstring: str | None = None
    reuses_existing: bool = False
    matching_existing_methods: tuple[str, ...] = ()
    dispatch_kind: DispatchKind = InstanceDispatchKind()
    def rationale(self) -> str:
        verb = f'Reuse existing `{self.owner.qualname}.{self.method_name}` for foreign absence branch on `{ast.unparse(self.site.subject)}` in `{self.function.name}`.' if self.reuses_existing else f'Push foreign absence branch on `{ast.unparse(self.site.subject)}` in `{self.function.name}` onto `{self.owner.qualname}.{self.method_name}`.'
        return verb
    @classmethod
    def proved(cls, snapshot: CodemodSourceSnapshot, target: SourceRewriteTarget, test_line: int, owner_target: SourceRewriteTarget | None, method_name: str, docstring: str | None=None, *, subject_source: str | None=None) -> ForeignAbsenceBranchProof:
        NeedsInput.fail_if(not cls.is_non_dunder_identifier(method_name), f'`{method_name}` is not a valid non-dunder method name', NeededInput.OWNER_PICK)
        NeedsInput.fail_if(has_numbered_declaration_suffix(method_name), f'method name `{method_name}` uses a numbered suffix; choose a domain method name', NeededInput.OWNER_PICK)
        source_path, enclosure, function = TypeTestDispatchProof.locate_function(snapshot, target, test_line=test_line)
        site = NeedsInput.require_some(find_absence_branch_site(function, snapshot.sources_by_file_path[source_path], test_line, subject_source=subject_source, non_none_callees=_non_none_callee_names(snapshot, source_path, enclosure, function)), f'absence probe at {source_path}:{test_line} is not a pushable branch shape', NeededInput.SOURCE_CHANGE)
        parsed = snapshot.parsed_module_for_source_path(source_path)
        index = snapshot.compact_class_index
        classes = index.classes_by_symbol
        typing = DeclaredReceiverTyping.from_projections(snapshot.compact_class_projections, index)
        declared = ProbeOwnerResolver.of(parsed).owner(site.subject).path.declared(typing)
        owner_symbol: str | None = None
        dk: DispatchKind = InstanceDispatchKind()
        if isinstance(declared, DeclaredClassObject):
            NeedsInput.fail_if(len((syms := declared.class_symbols())) != 1 or syms[0] not in classes, f'`{ast.unparse(site.subject)}` has no single scanned class owner', NeededInput.SOURCE_CHANGE)
            owner_symbol, dk = syms[0], ClassDispatchKind()
        elif isinstance(declared, DeclaredInstance) and len((syms := declared.class_symbols())) == 1 and syms[0] in classes: owner_symbol = syms[0]
        if owner_symbol is None:
            span = ReceiverSpan.of(source_path, site.subject)
            NeedsInput.fail_if(not isinstance((ans := snapshot.type_checker.receiver_types((span,)).get(span)), InferredReceiverType) or not ans.classes, f'`{ast.unparse(site.subject)}` has no single scanned instance owner class', NeededInput.SOURCE_CHANGE)
            NeedsInput.fail_if(bool(re.search('\\bNone\\b', ans.spelled)) or len(ans.classes) != 1 or ans.classes[0] not in classes, f'the type checker infers `{ans.spelled}` for `{ast.unparse(site.subject)}`, which is not a single non-None scanned class', NeededInput.SOURCE_CHANGE)
            owner_symbol = ans.classes[0]
            if not ans.instances: dk = ClassDispatchKind()
        owner_idx = classes[owner_symbol]
        ancs = frozenset((owner_symbol, *index.ancestor_symbols(owner_symbol)))
        NeedsInput.fail_if(bool(ancs & NON_CONCRETE_OWNER_BASES) or any('.'.join(r.resolved_parts) in NON_CONCRETE_OWNER_BASES for s in ancs if (d := classes.get(s)) is not None for r in d.base_references), f'`{owner_idx.qualname}` is a Protocol or TypedDict and cannot own concrete methods', NeededInput.SOURCE_CHANGE)
        resolved_owner = ResolvedClassTarget.from_rewrite_target(snapshot, source_rewrite_target(owner_idx))
        NeedsInput.fail_if(PythonSourcePathPolicy.crosses_test_to_production_boundary(source_path, resolved_owner.file_path), f'test module {source_path} cannot push absence branch `{method_name}` onto production class `{resolved_owner.qualname}` in {resolved_owner.file_path}', NeededInput.SOURCE_CHANGE)
        resolved_sym = resolved_owner.required_symbol(snapshot)
        _require_parameter_callers_within_owner(snapshot, source_path, enclosure, function, site, resolved_sym, resolved_owner.qualname)
        if owner_target is not None and (exp := ResolvedClassTarget.from_rewrite_target(snapshot, owner_target)).required_symbol(snapshot) != resolved_sym:
            raise NeedsInput(f'explicit owner `{exp.qualname}` does not match proved owner `{resolved_owner.qualname}`', NeededInput.PROOF)
        if site.checks_local_store_escapes and (esc := escaping_local_stores(function, site.replaced_ast_nodes(), (site.method_body,))):
            if (up := _upgrade_to_assigning_site(function, site, esc)) is not None: site = up
            else: raise NeedsInput(f"`{function.name}` assigns outer local(s) {', '.join(esc)} inside the absence branch", NeededInput.SOURCE_CHANGE)
        adapter = site.as_dispatch_adapter(dk)
        enc_locals = enclosure.enclosing_local_names() | _enclosing_comprehension_locals(function, site.replaced_ast_nodes()[0], site.subject)
        outer_aliases = _outer_receiver_aliases(function, adapter, (site.method_body,), enclosing_locals=enc_locals)
        rw_body = _rewrite_subject_to_receiver(site.method_body, site.subject, dk.receiver, outer_receiver_aliases=outer_aliases)
        captured_args, is_async = _analyze_arm_bodies(function, adapter, (rw_body,), outer_receiver_aliases=outer_aliases, enclosing_locals=enc_locals)
        NeedsInput.fail_if((tr := _optional_callback_trampoline_reason(rw_body, dk.receiver, resolved_owner.node.name, frozenset(a.param_name for a in captured_args))) is not None, tr, NeededInput.SOURCE_CHANGE)
        require_non_trampoline_dispatch(resolved_owner.qualname, (rw_body,), captured_args, dk.receiver, check_church=False)
        local_excl = frozenset((dk.receiver, *(a.param_name for a in captured_args), *names_stored_in(rw_body)))
        try: imp_edits = _cross_module_imports_for_body(snapshot, parsed, test_line, resolved_owner, rw_body, local_excl, rationale=f'Import symbols needed by `{resolved_owner.qualname}.{method_name}`.')
        except NeedsInput: raise
        except ValueError as err: raise NeedsInput(str(err), NeededInput.SOURCE_CHANGE) from err
        matching = _matching_existing_method_names(resolved_owner.node, index, resolved_sym, rw_body, captured_args, is_async, imp_edits, dk)
        reuses = method_name in matching
        if not reuses:
            for s in (resolved_sym, *index.ancestor_symbols(resolved_sym), *index.descendant_symbols(resolved_sym)):
                if (d := classes.get(s)) is not None and method_name in d.member_binding_names: raise NeedsInput(f'`{d.qualname}` already declares `{method_name}`', NeededInput.OWNER_PICK)
        return cls(source_path=source_path, test_line=test_line, function=function, site=site, owner=resolved_owner, owner_symbol=resolved_sym, method_body=rw_body, captured_args=captured_args, is_async=is_async, method_name=method_name, docstring=docstring, reuses_existing=reuses, matching_existing_methods=matching, enclosure=enclosure, outer_receiver_aliases=outer_aliases, dispatch_kind=dk)
    def edits(self, snapshot: CodemodSourceSnapshot, rationale: str) -> tuple[NominalSourceEdit, ...]:
        if self.reuses_existing: owner_edits, imp_edits = (), ()
        else:
            params = tuple(a.param_name for a in self.captured_args)
            mann = ResolvedMethodAnnotations.for_push(snapshot, snapshot.parsed_module_for_source_path(self.source_path), self.test_line, self.enclosure, self.function, self.outer_receiver_aliases, self.captured_args, (self.owner,), propagates_function_return_type=self.site.propagates_function_return_type, is_void_method=self.site.is_void_method, constant_bool_return=self.site.returns_bool, rationale=rationale)
            owner_edits = _class_append_edits(self.owner.file_path, SourceTextGeometry(snapshot.sources_by_file_path[self.owner.file_path]), self.owner.node, _render_method(self.dispatch_kind, self.method_name, params, self.method_body, is_async=self.is_async, docstring=self.docstring, param_annotations=mann.param_map, return_annotation=mann.return_annotation), member_names=(self.method_name,), rationale=rationale)
            imp_edits = (*mann.import_edits, *_cross_module_imports_for_body(snapshot, snapshot.parsed_module_for_source_path(self.source_path), self.test_line, self.owner, self.method_body, frozenset((self.dispatch_kind.receiver, *params, *names_stored_in(self.method_body))), rationale=rationale))
        call = f"{'await ' if self.is_async else ''}{ast.unparse(self.site.subject)}.{self.method_name}({', '.join(a.call_expr for a in self.captured_args)})"
        cgeom = SourceTextGeometry(snapshot.sources_by_file_path[self.source_path])
        rs, re_ = self.site.replaced_offsets(cgeom)
        ind = raw if (raw := cgeom.source[cgeom.source.rfind('\n', 0, rs) + 1:rs]).isspace() else ''
        return (*owner_edits, cgeom.nominal_edit(file_path=self.source_path, replacements=(SourceTextSpanReplacement.from_offsets(start_offset=rs, end_offset=re_, replacement_source=self.site.render_call_replacement(call, ind)),), rationale=rationale), *imp_edits)


@dataclass(frozen=True, kw_only=True)
class PushForeignAbsenceBranchOperation(RepositorySourceReprovedOperation):
    test_line: int
    owner: SourceRewriteTarget | None = None
    method_name: str
    docstring: str | None = None
    subject_source: str | None = None
    def __post_init__(self) -> None:
        if self.test_line < 1: raise ValueError('test_line must be a positive line number')
        if not self.method_name.isidentifier() or keyword_module.iskeyword(self.method_name): raise ValueError('method_name must be a Python identifier')
    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[NominalSourceEdit, ...]:
        if self.owner is None: raise ValueError('PushForeignAbsenceBranchOperation requires owner')
        proof = ForeignAbsenceBranchProof.proved(snapshot, self.target, self.test_line, self.owner, self.method_name, self.docstring, subject_source=self.subject_source)
        return proof.edits(snapshot, self.rationale_text(proof.rationale()))


class ForeignAbsenceProbeFindingRecipeSynthesizer(OptionalAstFieldDecoderFindingRecipeSynthesizer, PrewarmTypeCheckerMixin):
    def evaluate_recipe_for_finding(self, finding: RefactorFinding, context: CodemodSelectorContext | None=None) -> FindingRecipeEvaluation:
        if not (ast_eval := super().evaluate_recipe_for_finding(finding, context)).rejection_reason or context is None or not finding.evidence: return ast_eval
        snapshot = context.execution_snapshot()
        metrics = finding.metrics if isinstance(finding.metrics, ForeignAbsenceProbeMetrics) else None
        if (owner_symbol := (None if metrics is None else metrics.owner_symbol)) is None:
            imports_ast = any(any((isinstance(n, ast.Import) and any(a.name in _AST_MODULE_NAMES for a in n.names)) or (isinstance(n, ast.ImportFrom) and n.module in _AST_MODULE_NAMES) for n in ast.walk(snapshot.parsed_module_for_source_path(ev.file_path).module)) for ev in finding.evidence)
            return self.stopped_evaluation(NeedsInput(f"probed receiver `{(metrics.subject_source if metrics is not None and metrics.subject_source else 'receiver')}` has no resolved scanned owner class", NeededInput.SOURCE_CHANGE)) if ast_eval.needs == (NeededInput.OPERATION,) or not imports_ast else ast_eval
        classes = snapshot.compact_class_index.classes_by_symbol
        if owner_symbol not in classes:
            return ast_eval if owner_symbol.startswith(('ast.', '_ast.')) else self.stopped_evaluation(NeedsInput(f'owner `{owner_symbol}` is outside the scanned repository', NeededInput.SOURCE_CHANGE))
        primary = finding.evidence[0]
        target = SourceRewriteTarget(file_path=primary.file_path, qualname=primary.symbol)
        subj_src = None if metrics is None else metrics.subject_source
        probe_lines = metrics.probe_lines if metrics is not None and metrics.probe_lines else tuple(sorted({ev.line for ev in finding.evidence}))
        try: _, enc, fn = TypeTestDispatchProof.locate_function(snapshot, target, test_line=probe_lines[0])
        except ValueError as err: return self.stopped_evaluation(err)
        src_text = snapshot.sources_by_file_path[primary.file_path]
        nn_callees = _non_none_callee_names(snapshot, primary.file_path, enc, fn)
        site = find_absence_branch_site(fn, src_text, probe_lines[0], subject_source=subj_src, non_none_callees=nn_callees)
        disjoint: list[tuple[int, AbsenceBranchSite]] = []
        if site is not None and site.covers_lines(probe_lines): disjoint.append((probe_lines[0], site))
        else:
            geom, covered, used_spans = SourceTextGeometry(src_text), set(), []
            for ln in probe_lines:
                if ln in covered: continue
                if (cand := find_absence_branch_site(fn, src_text, ln, subject_source=subj_src, non_none_callees=nn_callees)) is None:
                    return self.stopped_evaluation(NeedsInput(f'absence probe at {primary.file_path}:{ln} is not a pushable branch shape', NeededInput.SOURCE_CHANGE))
                try: cs, ce = cand.replaced_offsets(geom)
                except ValueError as err: return self.stopped_evaluation(err)
                if any(not (ce <= s or cs >= e) for s, e in used_spans):
                    return self.stopped_evaluation(NeedsInput(f'absence probe at {primary.file_path}:{ln} overlaps another branch in `{primary.symbol}`', NeededInput.SOURCE_CHANGE))
                used_spans.append((cs, ce)); disjoint.append((ln, cand))
                covered.update(pl for pl in probe_lines if cand.covers_lines((pl,)))
        pick, owner_target = finding.metrics.picked_base, source_rewrite_target(classes[owner_symbol])
        is_dunder = fn.name.startswith('__') and fn.name.endswith('__')
        planned: list[tuple[int, str, str | None, ForeignAbsenceBranchProof]] = []
        new_cnt = 0
        for sln, sitem in disjoint:
            try: pp = ForeignAbsenceBranchProof.proved(snapshot, target, sln, owner_target, '__nra_probe_absence_method', None, subject_source=subj_src)
            except ValueError as err: return self.stopped_evaluation(err)
            if len(pp.matching_existing_methods) == 1: cname, cdoc = pp.matching_existing_methods[0], None
            elif (mp := next((pn for _, pn, _, pr in planned if pr.is_async == pp.is_async and tuple(a.param_name for a in pr.captured_args) == tuple(a.param_name for a in pp.captured_args) and tuple(ast.dump(s) for s in pr.method_body) == tuple(ast.dump(s) for s in pp.method_body)), None)) is not None:
                cname, cdoc = mp, None
            elif pick is not None:
                new_cnt += 1
                if new_cnt > 1: return self.stopped_evaluation(NeedsInput(f'`{primary.symbol}` has {len(disjoint)} distinct absence branches; supply distinct domain method names instead of numbering `{pick.name}`', NeededInput.OWNER_PICK))
                cname, cdoc = pick.name, pick.judgement
            elif len(disjoint) == 1 and sitem.is_whole_function and not is_dunder: cname, cdoc = fn.name, ast.get_docstring(fn)
            else:
                return self.stopped_evaluation(NeedsInput(f'embedded absence probe in `{primary.symbol}` ({len(disjoint)} branch(es)) can push onto `{pp.owner.qualname}`; supply `owner` `{primary.symbol}` with a method name and one-line judgement in `--codemod-owner-picks`', NeededInput.OWNER_PICK))
            try: ps = ForeignAbsenceBranchProof.proved(snapshot, target, sln, owner_target, cname, cdoc, subject_source=subj_src)
            except ValueError as err: return self.stopped_evaluation(err)
            planned.append((sln, cname, cdoc, ps))
        recipe = RefactorRecipe(recipe_id=f'{finding.stable_id}-{PushForeignAbsenceBranchOperation.operation_key_value}', reason=planned[0][3].rationale())
        try:
            for sln, cname, cdoc, ps in planned:
                recipe = recipe.with_proved_operation(PushForeignAbsenceBranchOperation(target=target, test_line=sln, owner=SourceRewriteTarget(file_path=ps.owner.file_path, qualname=ps.owner.qualname), method_name=cname, docstring=cdoc, subject_source=subj_src), context)
        except ValueError as err: return self.stopped_evaluation(err)
        return self.executable_evaluation(recipe)


__all__ = ('AbsenceBranchSite', 'AssigningAbsenceBranchSite', 'ForeignAbsenceBranchProof', 'ForeignAbsenceProbeFindingRecipeSynthesizer', 'ParsedAbsenceProbe', 'PrefixGuardedAndAssigningAbsenceBranchSite', 'PushForeignAbsenceBranchOperation', 'ReturningAbsenceBranchSite', 'TernaryAbsenceBranchSite', 'VoidAbsenceBranchSite', 'find_absence_branch_site')
