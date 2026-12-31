from __future__ import annotations
import ast
import keyword as keyword_module
import re
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import ClassVar, Final, cast
from nominal_refactor_advisor.ast_projection import CONDITIONAL_BRANCH_NODES, ast_node_covers_line, iter_ast_preorder
from nominal_refactor_advisor.ast_tools import PythonSourcePathPolicy
from nominal_refactor_advisor.class_index import CompactIndexedClass, ModuleNominalBindingAuthority
from nominal_refactor_advisor.codemod_payload import BooleanPayloadValueCodec, codemod_payload_field
from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot, FindingRecipeEvaluation, RefactorRecipe
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext, ResolvedClassTarget
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.codemod_source_edits import NominalSourceEdit, SourceTextGeometry, SourceTextSpanReplacement
from nominal_refactor_advisor.codemod_statement_source import StatementDeletionSource
from nominal_refactor_advisor.declared_family import DeclaredFamily
from nominal_refactor_advisor.descriptor_algebra import AliasProperty
from nominal_refactor_advisor.semantic_match import constant_str, is_none_constant
from nominal_refactor_advisor.foreign_family import NestedScope
from nominal_refactor_advisor.local_dataflow import FunctionNode, escaping_local_stores
from nominal_refactor_advisor.models import ConstantSubtypeAnswerMetrics, RefactorFinding
from nominal_refactor_advisor.module_node_index import ModuleNodeIndex
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.query_ast import _function_signature
from nominal_refactor_advisor.refactor_concepts import ClassFamilyAuthorityConcept
from nominal_refactor_advisor.refactors.class_overlap import obsolete_import_edits, source_rewrite_target
from nominal_refactor_advisor.refactors.finding_recipes import FindingEvidenceActionKeysMixin, PrewarmTypeCheckerMixin, SourceContextFindingRecipeSynthesizer
from nominal_refactor_advisor.refactors.foreign_absence_branch import PushForeignAbsenceBranchOperation, _fresh_comp_item_name, _is_pure_subscript
from nominal_refactor_advisor.refactors.restated_overrides import NamespaceReaders
from nominal_refactor_advisor.refactors.type_test_dispatch import CapturedArgument, ClassDispatchKind, ComprehensionFlatteningRenderMixin, ConsumerBranchProofBase, DispatchKind, DispatchSite, ElifDispatchSite, FunctionEnclosure, GeneratorComprehensionRenderMixin, InstanceDispatchKind, OrElseGuardedStatementDispatchSite, OuterReceiverAlias, ParsedTypeTest, ResolvedMethodAnnotations, TypeTestArm, TypeTestDispatchProof, _GuardedNoTautologicalUnwrap, _analyze_arm_bodies, _body_without_docstring, _class_append_edits, _cross_module_imports_for_body, _expr_occurs_in_nodes, _extract_boolean_expr_site, _extract_if_site, _extract_ternary_site, _forward_unimportable_consumer_globals, _is_dispatchable_match_subject, _is_pure_subject, _outer_receiver_aliases, _render_method, _rewrite_subject_to_receiver, _statement_list_children, _strip_cyclic_local_annotations, _upgrade_dispatch_site_to_assigning, require_non_trampoline_dispatch
from metaclass_registry.mro_dispatch import MroDispatch, handles
from nominal_refactor_advisor.relocation_observations import ClassBodyReading, declares_abstract, int_equality_constants, is_equality_op, is_equality_or_identity_op, is_negated_equality_op

_SEQUENCE_COMPREHENSION_NODES: Final = (ast.GeneratorExp, ast.ListComp, ast.SetComp)
_KNOWN_STDLIB_BASES: frozenset[str] = frozenset({'object', 'ABC', 'Generic', 'Protocol', 'NamedTuple'})
_DECLARED_FAMILY_BASE_NAMES: frozenset[str] = frozenset({
    DeclaredFamily.__name__,
    f'metaclass_registry.{DeclaredFamily.__name__}',
    f'metaclass_registry.declarations.{DeclaredFamily.__name__}',
})
ConstantValue = bool | int | float | str
ComprehensionNode = ast.GeneratorExp | ast.ListComp | ast.SetComp

@dataclass(frozen=True)
class ParsedAnswerTest:
    subject: ast.expr
    tested_value: ConstantValue
    negated: bool
    test_node: ast.expr
@dataclass(frozen=True)
class AnswerBranchSite:
    dispatch: DispatchSite
    arm_values: tuple[ConstantValue, ...]
@dataclass(frozen=True)
class SumComprehensionDispatchSite(GeneratorComprehensionRenderMixin, _GuardedNoTautologicalUnwrap, DispatchSite):
    comp: ast.GeneratorExp
    remaining_last_ifs: tuple[ast.expr, ...]
@dataclass(frozen=True)
class ComprehensionFilterDispatchSite(ComprehensionFlatteningRenderMixin, _GuardedNoTautologicalUnwrap, DispatchSite):
    comp: ComprehensionNode
    remaining_last_ifs: tuple[ast.expr, ...]
    trailing_ifs: tuple[ast.expr, ...]
    item_name: str

def _subject_allowed_for_site(site: DispatchSite) -> bool:
    if _is_pure_subject((subject := site.subject)): return True
    if not _is_dispatchable_match_subject(subject): return False
    bodies = (*(arm.body for arm in site.arms), site.default_body)
    return True if not _expr_occurs_in_nodes(ast.dump(subject), tuple(s for b in bodies for s in b)) else _is_pure_subscript(subject) and all(len(b) == 1 and isinstance(b[0], ast.Return) for b in bodies)

def _extract_answer_read(expr: ast.expr, member_name: str) -> ast.expr | None:
    match expr:
        case ast.Attribute(value=subj, attr=a) if a == member_name and _is_dispatchable_match_subject(subj): return subj
        case ast.Call(func=ast.Attribute(value=subj, attr=a), args=[], keywords=[]) if a == member_name and _is_dispatchable_match_subject(subj): return subj
    return None

AnswerExprSummary = tuple[tuple[ParsedAnswerTest, ...], tuple[ConstantValue, ...]]
_EMPTY_ANSWER_SUMMARY: AnswerExprSummary = ((), ())


class _AnswerTestProjection(MroDispatch):
    @classmethod
    def const_side(cls, op: ast.cmpop, node: ast.expr) -> tuple[ConstantValue, ...]:
        symbolic = cast(AnswerExprSummary, cls.project(node, '', False, node))[1]
        if symbolic:
            return symbolic
        return int_equality_constants(node) if is_equality_op(op) else ()

    @classmethod
    def parse_compare(cls, inner: ast.expr, member_name: str, negated: bool, outer_expr: ast.expr) -> ParsedAnswerTest | None:
        parsed = cast(AnswerExprSummary, cls.project(inner, member_name, negated, outer_expr))[0]
        return parsed[0] if parsed else None

    @handles(bool, str)
    @staticmethod
    def _on_symbolic(value: bool | str) -> tuple[ConstantValue, ...]:
        return (value,)

    @handles(ast.Constant)
    @classmethod
    def _on_const(cls, node: ast.Constant, _member_name: str, _negated: bool, _outer_expr: ast.expr) -> AnswerExprSummary:
        return ((), cast(tuple[ConstantValue, ...], cls.project(node.value)))

    @handles(ast.Compare)
    @classmethod
    def _on_compare(cls, node: ast.Compare, member_name: str, negated: bool, outer_expr: ast.expr) -> AnswerExprSummary:
        if len(node.ops) == 1 and len(node.comparators) == 1:
            op, right = node.ops[0], node.comparators[0]
            if is_equality_or_identity_op(op):
                neg = negated ^ is_negated_equality_op(op)
                for side_read, side_const in ((node.left, right), (right, node.left)):
                    consts = cls.const_side(op, side_const)
                    if consts and (subj := _extract_answer_read(side_read, member_name)) is not None:
                        return ((ParsedAnswerTest(subj, consts[0], neg, outer_expr),), ())
        return _EMPTY_ANSWER_SUMMARY

    @handles(ast.expr)
    @staticmethod
    def _on_other_expr(_node: ast.expr, _member_name: str, _negated: bool, _outer_expr: ast.expr) -> AnswerExprSummary:
        return _EMPTY_ANSWER_SUMMARY

    @handles(object)
    @staticmethod
    def _on_other_val(_value: object) -> tuple[()]:
        return ()


def _parse_answer_test(expr: ast.expr, member_name: str) -> ParsedAnswerTest | None:
    negated, inner = (True, expr.operand) if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, ast.Not) else (False, expr)
    if (subj := _extract_answer_read(inner, member_name)) is not None: return ParsedAnswerTest(subj, True, negated, expr)
    return _AnswerTestProjection.parse_compare(inner, member_name, negated, expr)

def _match_comp_and_filter(if_expr: ast.expr, test_line: int, member_name: str) -> tuple[ParsedAnswerTest, ast.expr | None, ast.expr | None] | None:
    if (direct := _parse_answer_test(if_expr, member_name)) is not None and ast_node_covers_line(if_expr, test_line): return (direct, None, None)
    if isinstance(if_expr, ast.BoolOp) and isinstance(if_expr.op, ast.And) and len(if_expr.values) >= 2:
        for idx, val in enumerate(if_expr.values):
            if not ast_node_covers_line(val, test_line) or (parsed := _parse_answer_test(val, member_name)) is None: continue
            pre, suf = if_expr.values[:idx], if_expr.values[idx + 1:]
            return (parsed, None if not pre else pre[0] if len(pre) == 1 else ast.BoolOp(op=ast.And(), values=pre), None if not suf else suf[0] if len(suf) == 1 else ast.BoolOp(op=ast.And(), values=suf))
    return None

def _has_named_expr(nodes: Sequence[ast.AST]) -> bool: return any(isinstance(c, ast.NamedExpr) for r in nodes for c in ast.walk(r))

def _extract_sum_comprehension(call: ast.Call, test_line: int, member_name: str, kind: DispatchKind) -> AnswerBranchSite | None:
    match call:
        case ast.Call(func=ast.Name(id='sum'), args=[ast.GeneratorExp() as comp], keywords=[]): pass
        case _: return None
    if not comp.generators or any(g.is_async for g in comp.generators) or not (lg := comp.generators[-1]).ifs or _has_named_expr((comp.elt, *lg.ifs)) or (matched := _match_comp_and_filter(lg.ifs[-1], test_line, member_name)) is None or matched[2] is not None:
        return None
    parsed, prefix_expr, _ = matched
    rem = [*lg.ifs[:-1], *((prefix_expr,) if prefix_expr is not None else ())]
    present, absent = (ast.Return(value=comp.elt),), (ast.Return(value=ast.Constant(value=0)),)
    return AnswerBranchSite(SumComprehensionDispatchSite(subject=parsed.subject, kind=kind, arms=(TypeTestArm((), absent if parsed.negated else present, False),), default_body=present if parsed.negated else absent, is_whole_function=False, test_nodes=(parsed.test_node,), comp=comp, remaining_last_ifs=tuple(rem)), (parsed.tested_value,))

def _extract_comprehension_filter(function: FunctionNode, comp: ComprehensionNode, test_line: int, member_name: str, kind: DispatchKind) -> AnswerBranchSite | None:
    if not comp.generators or any(g.is_async for g in comp.generators) or not (lg := comp.generators[-1]).ifs or _has_named_expr((comp.elt, *lg.ifs)): return None
    for idx, if_expr in enumerate(lg.ifs):
        if (matched := _match_comp_and_filter(if_expr, test_line, member_name)) is None: continue
        parsed, prefix_expr, suffix_expr = matched
        rem = (*lg.ifs[:idx], *((prefix_expr,) if prefix_expr is not None else ()))
        trail = (*((suffix_expr,) if suffix_expr is not None else ()), *lg.ifs[idx + 1:])
        present, absent = (ast.Return(value=ast.Tuple(elts=[comp.elt], ctx=ast.Load())),), (ast.Return(value=ast.Tuple(elts=[], ctx=ast.Load())),)
        return AnswerBranchSite(ComprehensionFilterDispatchSite(subject=parsed.subject, kind=kind, arms=(TypeTestArm((), absent if parsed.negated else present, False),), default_body=present if parsed.negated else absent, is_whole_function=False, test_nodes=(parsed.test_node,), comp=comp, remaining_last_ifs=rem, trailing_ifs=trail, item_name=_fresh_comp_item_name(function, comp)), (parsed.tested_value,))
    return None

def _covers_test_line(test: ast.expr, test_line: int) -> bool:
    return ast_node_covers_line(test, test_line) or (isinstance(test, ast.BoolOp) and any(ast_node_covers_line(v, test_line) for v in test.values))

def find_answer_dispatch_site(function: FunctionNode, test_line: int, member_name: str, kind: DispatchKind) -> AnswerBranchSite | None:
    def _parse(expr: ast.expr) -> ParsedTypeTest | None:
        return None if (p := _parse_answer_test(expr, member_name)) is None else ParsedTypeTest(subject=p.subject, tested_exprs=(), kind=kind, negated=p.negated, exact=False, test_node=p.test_node, arm_key=p.tested_value)
    def _wrap(site: DispatchSite | None) -> AnswerBranchSite | None:
        return None if site is None or not _subject_allowed_for_site(site) else AnswerBranchSite(site, tuple(cast(ConstantValue, a.arm_key) for a in site.arms))
    body = _body_without_docstring(function)
    children = _statement_list_children(body)
    elif_ids = frozenset(id(st.orelse[0]) for _, _, st, _ in children if isinstance(st, ast.If) and len(st.orelse) == 1 and isinstance(st.orelse[0], ast.If) and st.orelse[0].col_offset == st.col_offset)
    for container, index, stmt, in_loop in children:
        if isinstance(stmt, ast.If) and _covers_test_line(stmt.test, test_line) and (ext := _wrap(_extract_if_site(container, index, stmt, body, test_line, in_loop_body=in_loop, parse_test=_parse, prefer_raise_guard=True))) is not None:
            if id(stmt) in elif_ids:
                if ext.dispatch.replaced_ast_nodes() == (stmt,): return AnswerBranchSite(ElifDispatchSite.wrapping(ext.dispatch), ext.arm_values)
                continue
            return ext
        if isinstance(stmt, ast.Return):
            is_whole = container is body and len(body) == 1
            match stmt.value:
                case ast.IfExp() as ifexp if _covers_test_line(ifexp.test, test_line):
                    if (ext := _wrap(_extract_ternary_site(ifexp, is_whole, test_line=test_line, parse_test=_parse))) is not None: return ext
                case ast.BoolOp() as boolop if any(ast_node_covers_line(v, test_line) for v in boolop.values):
                    if (ext := _wrap(_extract_boolean_expr_site(boolop, is_whole, test_line=test_line, parse_test=_parse, allow_bare=False, allow_multi=False))) is not None: return ext
    walked = list(ast.walk(function))
    branch_tests = {id(n.test) for n in walked if isinstance(n, CONDITIONAL_BRANCH_NODES)}
    comp_ifs = {id(ie) for n in walked if isinstance(n, _SEQUENCE_COMPREHENSION_NODES) for g in n.generators for ie in g.ifs}
    for n in walked:
        if isinstance(n, ast.Call) and (ext := _extract_sum_comprehension(n, test_line, member_name, kind)) is not None and _subject_allowed_for_site(ext.dispatch): return ext
    for n in walked:
        if isinstance(n, _SEQUENCE_COMPREHENSION_NODES) and (ext := _extract_comprehension_filter(function, n, test_line, member_name, kind)) is not None and _subject_allowed_for_site(ext.dispatch): return ext
        if isinstance(n, ast.IfExp) and _covers_test_line(n.test, test_line) and (ext := _wrap(_extract_ternary_site(n, False, test_line=test_line, parse_test=_parse))) is not None: return ext
        if isinstance(n, ast.BoolOp) and id(n) not in branch_tests and id(n) not in comp_ifs and any(ast_node_covers_line(v, test_line) for v in n.values) and (ext := _wrap(_extract_boolean_expr_site(n, False, test_line=test_line, parse_test=_parse, allow_bare=False, allow_multi=False))) is not None: return ext
    return None

@dataclass(frozen=True)
class ConstantAnswerFamily:
    base: ResolvedClassTarget
    base_symbol: str
    member_name: str
    family_symbols: tuple[str, ...]
    resolved_answers: dict[str, ConstantValue]
    declaring_statements: dict[str, tuple[ResolvedClassTarget, ast.stmt]]
    is_class_level: bool
    @classmethod
    def resolve(cls, snapshot: CodemodSourceSnapshot, base_target: SourceRewriteTarget, member_name: str) -> ConstantAnswerFamily:
        verdicts = snapshot.class_overlap_verdicts
        index = verdicts.class_index
        classes = index.classes_by_symbol
        base = ResolvedClassTarget.from_rewrite_target(snapshot, base_target)
        NeedsInput.fail_if((base_symbol := base.required_symbol(snapshot)) not in classes, f'`{base_symbol}` is not in the scanned class index', NeededInput.PROOF)
        family_symbols = (base_symbol, *sorted(index.descendant_symbols(base_symbol), key=lambda sym: (len(index.ancestor_symbols(sym)), sym)))
        declared: dict[str, ConstantValue] = {}
        decl_stmts: dict[str, tuple[ResolvedClassTarget, ast.stmt]] = {}
        uninit_anns: set[str] = set()
        affix_by_sym: dict[str, str] = {}
        uses_declared_family_kw = False
        cls_markers, inst_markers = 0, 0
        for sym in family_symbols:
            if (indexed := classes.get(sym)) is None: continue
            target = ResolvedClassTarget.from_rewrite_target(snapshot, SourceRewriteTarget(file_path=indexed.file_path, qualname=indexed.qualname))
            bindings = ModuleNominalBindingAuthority(snapshot.parsed_module_for_source_path(indexed.file_path)).snapshots_before((target.node.lineno,))[target.node.lineno]
            reading = ClassBodyReading.of(target.node, bindings)
            NeedsInput.fail_if(member_name in reading.computed, f'`{indexed.qualname}.{member_name}` is computed, not a constant answer', NeededInput.PROOF)
            for ans in reading.answers:
                if ans.member == member_name:
                    NeedsInput.fail_if(bool(ans.interval_tag), f'`{indexed.qualname}.{member_name}` answers via interval expression `{ans.value}`, requiring manual polymorphic method factoring', NeededInput.SOURCE_CHANGE)
                    declared[sym] = ast.literal_eval(ans.value)
                    break
            for st in target.node.body:
                match st:
                    case ast.FunctionDef(name=n) | ast.AsyncFunctionDef(name=n) if n == member_name:
                        decl_stmts[sym] = (target, st)
                        if any(isinstance(d, ast.Name) and d.id == 'classmethod' for d in st.decorator_list): cls_markers += 1
                        elif not declares_abstract(st, bindings): inst_markers += 1
                    case ast.Assign(targets=[ast.Name(id=n)]) if n == member_name: decl_stmts[sym] = (target, st); cls_markers += 1
                    case ast.AnnAssign(target=ast.Name(id=n), value=val) if n == member_name:
                        decl_stmts[sym] = (target, st); cls_markers += 1
                        if val is None: uninit_anns.add(sym)
            if frozenset(indexed.declared_base_names) & _DECLARED_FAMILY_BASE_NAMES:
                uses_declared_family_kw = True
            kw_by_arg = {kw.arg: kw.value for kw in target.node.keywords if kw.arg}
            if member_name in kw_by_arg:
                kw_node = kw_by_arg[member_name]
                if (kw_str := constant_str(kw_node)) is not None:
                    declared.setdefault(sym, kw_str)
                    cls_markers += 1
                    uses_declared_family_kw = True
                elif is_none_constant(kw_node):
                    uninit_anns.add(sym)
                    uses_declared_family_kw = True
            if 'affix' in kw_by_arg:
                if (affix_str := constant_str(kw_by_arg['affix'])) is not None:
                    affix_by_sym[sym] = affix_str
                    uses_declared_family_kw = True
        if uses_declared_family_kw and member_name == 'declared_name':
            for sym in family_symbols:
                if sym in declared or sym in uninit_anns:
                    continue
                if sym not in classes:
                    continue
                indexed = classes[sym]
                is_non_leaf_root = sym == base_symbol or bool(indexed.abstract_method_names)
                if is_non_leaf_root or indexed.simple_name.startswith('_'):
                    uninit_anns.add(sym)
                    continue
                order = verdicts.linearized(sym)
                affix = next((affix_by_sym[a] for a in order if a in affix_by_sym), '')
                stem = indexed.simple_name
                if affix and stem != affix:
                    if stem.endswith(affix):
                        stem = stem[:-len(affix)]
                declared[sym] = re.sub(r'(?<!^)(?=[A-Z])', '_', stem).lower()
                cls_markers += 1
        NeedsInput.fail_if(len(declared) < 2, f'`{base.qualname}.{member_name}` has fewer than two constant answers in its family', NeededInput.PROOF)
        resolved: dict[str, ConstantValue] = {}
        for sym in family_symbols:
            order = verdicts.linearized(sym)
            if (found := next((declared[a] for a in order if a in declared), None)) is not None: resolved[sym] = found; continue
            indexed = classes[sym]
            NeedsInput.fail_if(not (bool(indexed.abstract_method_names) or any(a in classes and bool(classes[a].abstract_method_names) for a in order)) and not (sym in uninit_anns and bool(index.descendant_symbols(sym))), f'concrete class `{indexed.qualname}` inherits no constant answer for `{member_name}`', NeededInput.PROOF)
        return cls(base=base, base_symbol=base_symbol, member_name=member_name, family_symbols=family_symbols, resolved_answers=resolved, declaring_statements=decl_stmts, is_class_level=cls_markers > 0 and inst_markers == 0)
    def existing_dispatch_summary(self, snapshot: CodemodSourceSnapshot) -> str:
        classes = snapshot.class_overlap_verdicts.class_index.classes_by_symbol
        decls: dict[str, list[str]] = {}
        for sym in self.family_symbols:
            idx = classes[sym]
            for st in ResolvedClassTarget.from_rewrite_target(snapshot, source_rewrite_target(idx)).node.body:
                if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)) and st.name != self.member_name:
                    decls.setdefault(st.name, []).append(f'  {sym}.{st.name}: {_function_signature(st)} ({idx.file_path}:{st.lineno})')
        rows = tuple(r for _, owners in sorted(decls.items()) if len(owners) > 1 for r in owners)
        return '' if not rows else '\nExisting family override declarations (source evidence, not equivalence proofs):\n' + '\n'.join(rows)

def _method_header_text(function: FunctionNode, source_geometry: SourceTextGeometry) -> str:
    start, _ = source_geometry.required_node_offsets(function.decorator_list[0] if function.decorator_list else function)
    line_start = source_geometry.source.rfind('\n', 0, start) + 1
    body_start, _ = source_geometry.required_node_offsets(function.body[0])
    NeedsInput.fail_if((colon_idx := source_geometry.source.rfind(':', start, body_start)) < 0, f'cannot locate header colon for `{function.name}`', NeededInput.PROOF)
    base_indent = function.col_offset
    return '\n'.join(line[base_indent:] if len(line) >= base_indent and line[:base_indent].isspace() else line.lstrip() for line in source_geometry.source[line_start:colon_idx + 1].splitlines())

def _render_in_place_override(header_text: str, body: tuple[ast.stmt, ...]) -> str:
    lines = header_text.splitlines()
    for stmt in body: lines.extend(f'    {rl}' if rl else '' for rl in ast.unparse(ast.fix_missing_locations(stmt)).splitlines())
    return '\n'.join(lines)

def _contains_super_call(statements: Sequence[ast.stmt]) -> bool:
    return any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == 'super' for st in statements for n in ast.walk(st))

def _family_prefers_class_dispatch(snapshot: CodemodSourceSnapshot, family: ConstantAnswerFamily, function: FunctionNode, site: DispatchSite) -> bool:
    if not family.is_class_level: return False
    subj_dump = ast.dump(site.subject)
    if any(isinstance(n, ast.Attribute) and ast.dump(n.value) == subj_dump and n.attr != family.member_name for b in (*(a.body for a in site.arms), site.default_body) for st in b for n in ast.walk(st)):
        return False
    classes = snapshot.class_overlap_verdicts.class_index.classes_by_symbol
    member_names = frozenset(classes[s].qualname.rpartition('.')[2] for s in family.family_symbols if s in classes)
    for n in ast.walk(function):
        if isinstance(n, ast.Compare) and len(n.ops) == 1 and isinstance(n.ops[0], (ast.Is, ast.IsNot)):
            c = n.comparators[0]
            if (ast.dump(n.left) == subj_dump and isinstance(c, ast.Name) and c.id in member_names) or (ast.dump(c) == subj_dump and isinstance(n.left, ast.Name) and n.left.id in member_names):
                return True
    saw_cm = False
    for sym in family.family_symbols:
        if (idx := classes.get(sym)) is None: continue
        cn = ResolvedClassTarget.from_rewrite_target(snapshot, SourceRewriteTarget(file_path=idx.file_path, qualname=idx.qualname)).node
        if any((isinstance(d, ast.Name) and d.id == 'dataclass') or (isinstance(d, ast.Attribute) and d.attr == 'dataclass') or (isinstance(d, ast.Call) and ((isinstance(d.func, ast.Name) and d.func.id == 'dataclass') or (isinstance(d.func, ast.Attribute) and d.func.attr == 'dataclass'))) for d in cn.decorator_list):
            return False
        for st in cn.body:
            if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if any(isinstance(d, ast.Name) and d.id in {'classmethod', 'staticmethod'} for d in st.decorator_list): saw_cm = True
                elif not (st.name.startswith('__') and st.name.endswith('__')) or st.name == '__init__': return False
    return saw_cm

def _resolve_dispatch_kind(snapshot: CodemodSourceSnapshot, source_path: str, function: FunctionNode, enclosure: FunctionEnclosure, subject: ast.expr) -> DispatchKind:
    positional = (*function.args.posonlyargs, *function.args.args)
    return enclosure.dispatch_kind_for_receiver(subject, positional[0].arg if positional else None, function, source_path, snapshot)

def _statement_full_line_span(geometry: SourceTextGeometry, statement: ast.stmt) -> tuple[int, int, str]:
    start, _ = geometry.required_node_offsets(statement.decorator_list[0] if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and statement.decorator_list else statement)
    _, end = geometry.required_node_offsets(statement)
    line_start = geometry.source.rfind('\n', 0, start) + 1
    raw_prefix = geometry.source[line_start:start]
    return (line_start, end, (raw_prefix[:len(raw_prefix) - len(raw_prefix.lstrip(' \t'))] or (' ' * statement.col_offset if statement.col_offset > 0 else '')))

def _indent_methods(methods: Sequence[str], indent: str) -> str:
    return '\n'.join(f'{indent}{line}' if line else '' for line in '\n\n'.join(m.strip('\n') for m in methods).splitlines())

def _iter_direct_returns(statements: Sequence[ast.stmt]) -> Iterator[ast.Return]:
    stack: list[ast.AST] = list(reversed(statements))
    while stack:
        if isinstance((node := stack.pop()), NestedScope.__args__): continue
        if isinstance(node, ast.Return): yield node; continue
        stack.extend(reversed(list(ast.iter_child_nodes(node))))

def _join_types(exprs: Sequence[ast.expr | None], param_map: Mapping[str, ast.expr] | None = None) -> str:
    ts = list(dict.fromkeys(_infer_expr_type_name(e, param_map) if e is not None else 'object' for e in exprs))
    return ' | '.join(ts) if len(ts) > 1 else ts[0]

def _infer_expr_type_name(expr: ast.expr, param_map: Mapping[str, ast.expr] | None = None) -> str:
    match expr:
        case ast.Constant(value=None): return 'None'
        case ast.Constant(value=bool()): return 'bool'
        case ast.Constant(value=int()): return 'int'
        case ast.Constant(value=float()): return 'float'
        case ast.Constant(value=str()): return 'str'
        case ast.Constant(value=bytes()): return 'bytes'
        case ast.Tuple(elts=elts): return f'tuple[{_join_types(elts, param_map)}, ...]' if elts else 'tuple[object, ...]'
        case ast.List(elts=elts): return f'list[{_join_types(elts, param_map)}]' if elts else 'list[object]'
        case ast.Set(elts=elts): return f'set[{_join_types(elts, param_map)}]' if elts else 'set[object]'
        case ast.Dict(keys=ks, values=vs): return f'dict[{_join_types(ks, param_map)}, {_join_types(vs, param_map)}]' if ks else 'dict[object, object]'
        case ast.Compare() | ast.BoolOp() | ast.UnaryOp(op=ast.Not()): return 'bool'
        case ast.Name(id=nm) if param_map and nm in param_map: return ast.unparse(param_map[nm])
    return 'object'

def _infer_branch_return_annotation(bodies: Sequence[tuple[ast.stmt, ...]], param_map: Mapping[str, ast.expr] | None = None) -> ast.expr:
    inferred: list[str] = []
    saw = False
    for body in bodies:
        for ret in _iter_direct_returns(body):
            saw = True
            if (tn := ('None' if ret.value is None else _infer_expr_type_name(ret.value, param_map))) not in inferred: inferred.append(tn)
    if not saw: return ast.Constant(value=None)
    if 'tuple[object, ...]' in inferred and any(t.startswith('tuple[') and t != 'tuple[object, ...]' for t in inferred):
        inferred = [t for t in inferred if t != 'tuple[object, ...]']
    return ast.Name(id='object', ctx=ast.Load()) if 'object' in inferred else ast.parse(' | '.join(inferred), mode='eval').body

@dataclass(frozen=True, kw_only=True)
class AnswerBranchPushProofABC(ConsumerBranchProofBase, ABC):
    branch_site: AnswerBranchSite
    in_place_base_method: bool
    method_name: str
    docstring: str | None
    @property
    @abstractmethod
    def in_place_default_body(self) -> tuple[ast.stmt, ...]: raise NotImplementedError
    def consumer_replacement(self, geometry: SourceTextGeometry) -> tuple[int, int, str]:
        site = self.branch_site.dispatch
        start, end = site.replaced_offsets(geometry)
        line_indent = raw if (raw := geometry.source[geometry.source.rfind('\n', 0, start) + 1:start]).isspace() else ''
        if self.in_place_base_method:
            rendered = site.render_in_place_default(self.in_place_default_body, line_indent)
            assert rendered is not None
            return (start, end, rendered)
        subj_txt = ast.unparse(site.subject)
        if not isinstance(site.subject, (ast.Name, ast.Attribute, ast.Call, ast.Subscript)): subj_txt = f'({subj_txt})'
        return (start, end, site.render_call_replacement((f"{'await ' if self.is_async else ''}{subj_txt}.{self.method_name}({', '.join(a.call_expr for a in self.captured_args)})"), line_indent))

def _validate_pushed_receiver_attributes(classes: Mapping[str, CompactIndexedClass], target_symbol: str, receiver: str, statements: tuple[ast.stmt, ...]) -> None:
    attrs = [n.attr for r in statements for n in iter_ast_preorder(r) if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == receiver and not (n.attr.startswith('__') and n.attr.endswith('__'))]
    if not attrs or target_symbol not in classes: return
    declared: set[str] = set()
    visited: set[str] = set()
    stack = [target_symbol]
    while stack:
        if (sym := stack.pop()) in visited: continue
        visited.add(sym)
        if (ci := classes.get(sym)) is None or not ci.base_references_are_complete or len([b for b in ci.declared_base_names if b not in _KNOWN_STDLIB_BASES]) > len(ci.resolved_base_symbols):
            return
        declared.update(ci.method_names, (d.name for d in ci.direct_member_declarations), (d.name for d in ci.body_declarations), (a for a, _ in ci.init_attribute_annotations), (a for a, _ in ci.init_attribute_calls))
        for base_sym in ci.resolved_base_symbols:
            if base_sym not in classes: return
            stack.append(base_sym)
    for attr in attrs: NeedsInput.fail_if(attr not in declared, f'pushed body accesses `{receiver}.{attr}` which is not declared on `{classes[target_symbol].qualname}` or its MRO', NeededInput.SOURCE_CHANGE)

@dataclass(frozen=True, kw_only=True)
class ConstantAnswerPushProof(AnswerBranchPushProofABC):
    family: ConstantAnswerFamily
    owner: ResolvedClassTarget
    base_body: tuple[ast.stmt, ...]
    overrides: tuple[tuple[ResolvedClassTarget, tuple[ast.stmt, ...]], ...]
    in_place_default_body = AliasProperty[tuple[ast.stmt, ...]]('base_body')
    @classmethod
    def proved(cls, snapshot: CodemodSourceSnapshot, target: SourceRewriteTarget, test_line: int, base_target: SourceRewriteTarget, member_name: str, method_name: str, docstring: str | None=None, family: ConstantAnswerFamily | None=None) -> ConstantAnswerPushProof:
        NeedsInput.fail_if(not cls.is_non_dunder_identifier(method_name), f'`{method_name}` is not a valid non-dunder method name', NeededInput.OWNER_PICK)
        resolved_family = family if family is not None else ConstantAnswerFamily.resolve(snapshot, base_target, member_name)
        source_path, enclosure, function = TypeTestDispatchProof.locate_function(snapshot, target, test_line=test_line)
        raw_site = NeedsInput.require_some(find_answer_dispatch_site(function, test_line, member_name, InstanceDispatchKind()), f'branch on `{member_name}` at {source_path}:{test_line} is not a pushable dispatch shape', NeededInput.SOURCE_CHANGE)
        kind = _resolve_dispatch_kind(snapshot, source_path, function, enclosure, raw_site.dispatch.subject)
        if isinstance(kind, InstanceDispatchKind) and _family_prefers_class_dispatch(snapshot, resolved_family, function, raw_site.dispatch): kind = ClassDispatchKind()
        branch_site = AnswerBranchSite(replace(raw_site.dispatch, kind=kind), raw_site.arm_values)
        site = branch_site.dispatch
        positional = (*function.args.posonlyargs, *function.args.args)
        enc_sym = enclosure.class_receiver_symbol(snapshot)
        in_place = enc_sym is not None and enc_sym in resolved_family.family_symbols and isinstance(site.subject, ast.Name) and site.subject.id == (positional[0].arg if positional else None) and site.is_whole_function and method_name == function.name
        if not in_place and site.checks_local_store_escapes and (esc := escaping_local_stores(function, site.replaced_ast_nodes(), (*(a.body for a in site.arms), site.default_body))) and (up := _upgrade_dispatch_site_to_assigning(function, site, esc)) is not None:
            site, branch_site = up, AnswerBranchSite(up, branch_site.arm_values)
        verdicts = snapshot.class_overlap_verdicts
        index, classes = verdicts.class_index, verdicts.class_index.classes_by_symbol
        if in_place and enc_sym is not None:
            owner_symbol = enc_sym
            owner_target = ResolvedClassTarget.from_rewrite_target(snapshot, SourceRewriteTarget.for_symbol(classes[owner_symbol].file_path, classes[owner_symbol].qualname))
            scope_symbols = (owner_symbol, *sorted(index.descendant_symbols(owner_symbol), key=lambda sym: (len(index.ancestor_symbols(sym)), sym)))
        else:
            owner_symbol, owner_target, scope_symbols = resolved_family.base_symbol, resolved_family.base, resolved_family.family_symbols
        NeedsInput.fail_if(PythonSourcePathPolicy.crosses_test_to_production_boundary(source_path, owner_target.file_path), f'test module {source_path} cannot push constant-answer branch `{method_name}` onto production class `{owner_target.qualname}` in {owner_target.file_path}', NeededInput.SOURCE_CHANGE)
        for sym in scope_symbols:
            if in_place and sym == owner_symbol: continue
            tc = ResolvedClassTarget.from_rewrite_target(snapshot, SourceRewriteTarget(file_path=classes[sym].file_path, qualname=classes[sym].qualname))
            NeedsInput.fail_if(method_name in tc.bound_names, f'`{tc.qualname}` already binds `{method_name}`', NeededInput.OWNER_PICK if not in_place else NeededInput.SOURCE_CHANGE)
        has_non_bool_num = any(v is not True and v is not False and not (v == str(v)) for v in resolved_family.resolved_answers.values())
        has_bool_arm = any(av is True or av is False for av in branch_site.arm_values)
        NeedsInput.fail_if(has_non_bool_num and has_bool_arm, f'truthiness branch on numeric answer `{member_name}` at {source_path}:{test_line} requires manual polymorphic method factoring', NeededInput.SOURCE_CHANGE)
        NeedsInput.fail_if(has_non_bool_num and any(v is True or v is False for v in resolved_family.resolved_answers.values()), f'mixed bool and numeric answers for `{member_name}` require manual polymorphic method factoring', NeededInput.SOURCE_CHANGE)
        body_by_val = {val: arm.body for val, arm in zip(branch_site.arm_values, site.arms, strict=True)}
        def raw_body_for(val: ConstantValue) -> tuple[ast.stmt, ...]: return body_by_val.get(val, site.default_body)
        if owner_symbol in resolved_family.resolved_answers: base_value = resolved_family.resolved_answers[owner_symbol]
        else:
            counts = Counter(resolved_family.resolved_answers[s] for s in scope_symbols if s in resolved_family.resolved_answers)
            NeedsInput.fail_if(not counts, f'no member under `{owner_target.qualname}` resolves a constant answer for `{member_name}`', NeededInput.PROOF)
            base_value = max(counts, key=lambda v: (counts[v], 0 if v is False else 1, str(v)))
        assigned: dict[str, ConstantValue] = {owner_symbol: base_value}
        override_syms: list[tuple[str, ConstantValue]] = []
        for sym in scope_symbols[1:]:
            if sym in resolved_family.resolved_answers and next((assigned[a] for a in verdicts.linearized(sym)[1:] if a in assigned), None) != (wanted := resolved_family.resolved_answers[sym]):
                assigned[sym] = wanted; override_syms.append((sym, wanted))
        NeedsInput.fail_if(not override_syms, f'every member of `{owner_target.qualname}` takes the same branch for `{member_name}` at {source_path}:{test_line}', NeededInput.PROOF)
        outer_aliases: tuple[OuterReceiverAlias, ...] = ()
        parsed_source = snapshot.parsed_module_for_source_path(source_path)
        if in_place:
            NeedsInput.fail_if(any(_contains_super_call(b) for b in (raw_body_for(base_value), *(raw_body_for(v) for _, v in override_syms))), f'`{function.name}` calls `super()`, which cannot move onto subclasses automatically', NeededInput.SOURCE_CHANGE)
            NeedsInput.fail_if(site.render_in_place_default((base_body := raw_body_for(base_value))) is None, f'`{function.name}` branch shape at {source_path}:{test_line} cannot render in place', NeededInput.SOURCE_CHANGE)
            overrides = tuple((ResolvedClassTarget.from_rewrite_target(snapshot, SourceRewriteTarget.for_symbol(classes[sym].file_path, classes[sym].qualname)), raw_body_for(val)) for sym, val in override_syms)
            captured_args: tuple[CapturedArgument, ...] = ()
            is_async = isinstance(function, ast.AsyncFunctionDef)
            local_excl = frozenset(a.arg for a in ast.walk(function.args) if isinstance(a, ast.arg))
        else:
            receiver, enc_locals = site.kind.receiver, enclosure.enclosing_local_names()
            outer_aliases = _outer_receiver_aliases(function, site, (raw_body_for(base_value), *(raw_body_for(v) for _, v in override_syms)), enclosing_locals=enc_locals)
            base_body = _rewrite_subject_to_receiver(raw_body_for(base_value), site.subject, receiver, outer_receiver_aliases=outer_aliases)
            overrides = tuple((ResolvedClassTarget.from_rewrite_target(snapshot, SourceRewriteTarget.for_symbol(classes[sym].file_path, classes[sym].qualname)), _rewrite_subject_to_receiver(raw_body_for(val), site.subject, receiver, outer_receiver_aliases=outer_aliases)) for sym, val in override_syms)
            captured_args, is_async = _analyze_arm_bodies(function, site, (base_body, *(b for _, b in overrides)), outer_receiver_aliases=outer_aliases, enclosing_locals=enc_locals)
            captured_args, fwd = _forward_unimportable_consumer_globals(snapshot, parsed_source, test_line, function, receiver, enc_locals, captured_args, ((owner_target, base_body), *overrides), forward_unindexed_module_globals=True)
            if fwd:
                base_body = _strip_cyclic_local_annotations(base_body, fwd)
                overrides = tuple((tc, _strip_cyclic_local_annotations(ob, fwd)) for tc, ob in overrides)
            require_non_trampoline_dispatch(owner_target.qualname, (base_body, *(ob for _, ob in overrides)), captured_args, receiver)
            local_excl = frozenset((receiver, *(a.param_name for a in captured_args)))
        _validate_pushed_receiver_attributes(classes, owner_symbol, site.kind.receiver, base_body)
        for (sym, _), (_, ob) in zip(override_syms, overrides): _validate_pushed_receiver_attributes(classes, sym, site.kind.receiver, ob)
        probe_rat = f'Push `{member_name}` branch onto `{owner_target.qualname}.{method_name}`.'
        for tc, b in ((owner_target, base_body), *overrides): _cross_module_imports_for_body(snapshot, parsed_source, test_line, tc, b, local_excl, probe_rat)
        return cls(source_path=source_path, test_line=test_line, function=function, enclosure=enclosure, family=resolved_family, owner=owner_target, branch_site=branch_site, in_place_base_method=in_place, base_body=base_body, overrides=overrides, captured_args=captured_args, is_async=is_async, method_name=method_name, docstring=docstring.strip() if docstring else None, outer_receiver_aliases=outer_aliases)
    def consumed_attribute_ids(self) -> frozenset[int]:
        member = self.family.member_name
        return frozenset(id(n) for tn in self.branch_site.dispatch.test_nodes for n in ast.walk(tn) if isinstance(n, ast.Attribute) and n.attr == member)
    def _resolved_annotations(self, snapshot: CodemodSourceSnapshot, rationale: str) -> ResolvedMethodAnnotations:
        site = self.branch_site.dispatch
        return ResolvedMethodAnnotations.for_push(snapshot, snapshot.parsed_module_for_source_path(self.source_path), self.test_line, self.enclosure, self.function, self.outer_receiver_aliases, self.captured_args, (self.family.base, *(tc for tc, _ in self.overrides)), propagates_function_return_type=site.propagates_function_return_type, is_void_method=site.is_void_method, constant_bool_return=site.returns_constant_bool, rationale=rationale).preserving_tuple_item(tuple(a.param_name for a in self.captured_args), (self.base_body, *(b for _, b in self.overrides)))
    def appended_methods(self, snapshot: CodemodSourceSnapshot, source_geometry: SourceTextGeometry, rationale: str='') -> tuple[tuple[str, ResolvedClassTarget, str], ...]:
        if self.in_place_base_method:
            hdr = _method_header_text(self.function, source_geometry)
            return tuple((tc.required_symbol(snapshot), tc, _render_in_place_override(hdr, ob)) for tc, ob in self.overrides)
        site, params = self.branch_site.dispatch, tuple(a.param_name for a in self.captured_args)
        mann = self._resolved_annotations(snapshot, rationale)
        ret_ann = mann.return_annotation or _infer_branch_return_annotation((self.base_body, *(ob for _, ob in self.overrides)), mann.param_map)
        return ((self.family.base_symbol, self.family.base, _render_method(site.kind, self.method_name, params, self.base_body, is_async=self.is_async, docstring=self.docstring, param_annotations=mann.param_map, return_annotation=ret_ann, type_parameters=mann.type_parameters)), *(tuple((tc.required_symbol(snapshot), tc, _render_method(site.kind, self.method_name, params, ob, is_async=self.is_async, param_annotations=mann.param_map, return_annotation=ret_ann, type_parameters=mann.type_parameters)) for tc, ob in self.overrides)))
    def cross_module_import_edits(self, snapshot: CodemodSourceSnapshot, rationale: str) -> tuple[NominalSourceEdit, ...]:
        if self.in_place_base_method:
            local_excl, ann_imps = frozenset(a.arg for a in ast.walk(self.function.args) if isinstance(a, ast.arg)), ()
        else:
            local_excl = frozenset((self.branch_site.dispatch.kind.receiver, *(a.param_name for a in self.captured_args)))
            ann_imps = self._resolved_annotations(snapshot, rationale).import_edits
        parsed_source = snapshot.parsed_module_for_source_path(self.source_path)
        return (*ann_imps, *(e for tc, b in ((self.owner, self.base_body), *self.overrides) for e in _cross_module_imports_for_body(snapshot, parsed_source, self.test_line, tc, b, local_excl, rationale)))

def _can_delete_constant_answer(snapshot: CodemodSourceSnapshot, family: ConstantAnswerFamily, consumed_ids: frozenset[int]) -> bool:
    for parsed in snapshot.parsed_modules:
        if family.member_name in parsed.source and any(id(n) not in consumed_ids for n in parsed.fact(ModuleNodeIndex).attributes_by_attr.get(family.member_name, ())): return False
    classes = snapshot.overlap_class_index.classes_by_symbol
    for sym in family.declaring_statements:
        try: NamespaceReaders(snapshot).require_unread(classes[sym], frozenset((family.member_name,)))
        except ValueError: return False
        if sym == family.base_symbol and classes[sym].abstract_method_names == frozenset((family.member_name,)): return False
    return True

@dataclass(frozen=True, kw_only=True)
class PushConstantSubtypeAnswerOperation(RepositorySourceReprovedOperation):
    member_name: str
    consumers: tuple[PushForeignAbsenceBranchOperation, ...]
    delete_if_unread: bool = codemod_payload_field(BooleanPayloadValueCodec(), default=True)
    def __post_init__(self) -> None:
        if not self.member_name.isidentifier() or keyword_module.iskeyword(self.member_name): raise ValueError('member_name must be a Python identifier')
        if not self.consumers: raise ValueError('consumers must be non-empty')
    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[NominalSourceEdit, ...]:
        family = ConstantAnswerFamily.resolve(snapshot, self.target, self.member_name)
        proofs: list[ConstantAnswerPushProof] = []
        seen: set[str] = set()
        for c in self.consumers:
            NeedsInput.fail_if(c.method_name in seen, f'duplicate method name `{c.method_name}` for consumers of `{family.base.qualname}.{self.member_name}`', NeededInput.OWNER_PICK)
            seen.add(c.method_name)
            proofs.append(ConstantAnswerPushProof.proved(snapshot, c.target, c.test_line, self.target, self.member_name, c.method_name, c.docstring, family=family))
        delete_ans = self.delete_if_unread and _can_delete_constant_answer(snapshot, family, frozenset().union(*(p.consumed_attribute_ids() for p in proofs)))
        rationale = self.rationale_text(f"Pushes `{family.base.qualname}.{self.member_name}` branch(es) onto {', '.join(f'`{p.method_name}`' for p in proofs)}{(f' and deletes unread `{self.member_name}`' if delete_ans else '')}.")
        geoms: dict[str, SourceTextGeometry] = {}
        reps_by_file: dict[str, list[tuple[int, int, str]]] = {}
        def geom(fp: str) -> SourceTextGeometry: return geoms.setdefault(fp, SourceTextGeometry(snapshot.sources_by_file_path[fp]))
        appended: dict[str, tuple[ResolvedClassTarget, list[tuple[str, str]]]] = {}
        extra: list[NominalSourceEdit] = []
        for p in proofs:
            sg = geom(p.source_path)
            reps_by_file.setdefault(p.source_path, []).append(p.consumer_replacement(sg))
            for sym, tc, rendered in p.appended_methods(snapshot, sg, rationale): appended.setdefault(sym, (tc, []))[1].append((p.method_name, rendered))
            extra.extend(p.cross_module_import_edits(snapshot, rationale))
        dropped: dict[str, list[ast.AST]] = {}
        for sym in family.family_symbols:
            app_entry = appended.get(sym)
            if (decl_entry := (family.declaring_statements.get(sym) if delete_ans else None)) is None and app_entry is None: continue
            if decl_entry is None and app_entry is not None:
                tc, methods = app_entry
                for mname, rendered in methods: extra.extend(_class_append_edits(tc.file_path, geom(tc.file_path), tc.node, rendered, member_names=(mname,), rationale=rationale))
            elif decl_entry is not None and app_entry is None:
                tc, stmt = decl_entry
                for sr in StatementDeletionSource(source=snapshot.sources_by_file_path[tc.file_path], node=tc.node, file_path=tc.file_path).replacements_for_statements((stmt,)):
                    reps_by_file.setdefault(tc.file_path, []).append((sr.start_offset, sr.end_offset, sr.replacement_source))
                dropped.setdefault(tc.file_path, []).append(stmt)
            elif decl_entry is not None and app_entry is not None:
                tc, stmt = decl_entry
                ls, end, indent = _statement_full_line_span(geom(tc.file_path), stmt)
                reps_by_file.setdefault(tc.file_path, []).append((ls, end, _indent_methods([r for _n, r in app_entry[1]], indent)))
                dropped.setdefault(tc.file_path, []).append(stmt)
        for fp, drp in dropped.items(): extra.extend(obsolete_import_edits(snapshot, fp, tuple(drp), rationale))
        return (*tuple(geom(fp).nominal_edit(file_path=fp, replacements=tuple(SourceTextSpanReplacement.from_offsets(start_offset=s, end_offset=e, replacement_source=t) for s, e, t in spans), rationale=rationale) for fp, spans in reps_by_file.items()), *extra)

@dataclass(frozen=True, kw_only=True)
class DeleteConstantSubtypeAnswerOperation(RepositorySourceReprovedOperation):
    member_name: str
    def __post_init__(self) -> None:
        if not self.member_name.isidentifier() or keyword_module.iskeyword(self.member_name): raise ValueError('member_name must be a Python identifier')
    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[NominalSourceEdit, ...]:
        family = ConstantAnswerFamily.resolve(snapshot, self.target, self.member_name)
        for parsed in snapshot.parsed_modules:
            if self.member_name in parsed.source:
                for n in parsed.fact(ModuleNodeIndex).attributes_by_attr.get(self.member_name, ()): raise NeedsInput(f'{parsed.file_path}:{n.lineno} still reads `.{self.member_name}`', NeededInput.SOURCE_CHANGE)
        classes = snapshot.overlap_class_index.classes_by_symbol
        for sym in family.declaring_statements:
            NamespaceReaders(snapshot).require_unread(classes[sym], frozenset((self.member_name,)))
            NeedsInput.fail_if(sym == family.base_symbol and classes[sym].abstract_method_names == frozenset((self.member_name,)), f'deleting `{self.member_name}` would remove the sole `@abstractmethod` on `{classes[sym].qualname}`', NeededInput.PROOF)
        rationale = self.rationale_text(f'Deletes unread constant subtype answer `{self.member_name}` from `{family.base.qualname}` family.')
        edits: list[NominalSourceEdit] = []
        by_file: dict[str, list[ast.AST]] = {}
        for _, (tc, stmt) in family.declaring_statements.items():
            deletion = StatementDeletionSource(source=snapshot.sources_by_file_path[tc.file_path], node=tc.node, file_path=tc.file_path)
            edits.extend(deletion.physical_edits(file_path=tc.file_path, replacements=deletion.replacements_for_statements((stmt,)), rationale=rationale))
            by_file.setdefault(tc.file_path, []).append(stmt)
        for fp, drp in by_file.items(): edits.extend(obsolete_import_edits(snapshot, fp, tuple(drp), rationale))
        return tuple(edits)

class ConstantSubtypeAnswerFindingRecipeSynthesizer(FindingEvidenceActionKeysMixin, SourceContextFindingRecipeSynthesizer, PrewarmTypeCheckerMixin, ClassFamilyAuthorityConcept):
    missing_context_reason: ClassVar[str] = 'pushing a constant subtype answer needs source context and family metrics'
    required_metrics_type = ConstantSubtypeAnswerMetrics
    def synthesize_recipe_for_finding(self, finding: RefactorFinding, context: CodemodSelectorContext) -> FindingRecipeEvaluation:
        if not (metrics := finding.metrics).consumer_locations: return self.rejected_evaluation('finding carries no branch-read consumers', (NeededInput.PROOF,))
        if metrics.declaring_family.startswith('open ') or ', ' in metrics.declaring_family:
            return self.stopped_evaluation(NeedsInput(f'family `{metrics.declaring_family}` is open or spans multiple roots', NeededInput.PROOF))
        snapshot = context.execution_snapshot()
        classes = snapshot.overlap_class_index.classes_by_symbol
        if (base_idx := classes.get(metrics.declaring_family)) is None: return self.rejected_evaluation(f'declaring family `{metrics.declaring_family}` left the source', (NeededInput.PROOF,))
        base_target = source_rewrite_target(base_idx)
        family = ConstantAnswerFamily.resolve(snapshot, base_target, metrics.member_name)
        pick = metrics.picked_base
        bound_names = frozenset(name for sym in family.family_symbols for name in ResolvedClassTarget.from_rewrite_target(snapshot, SourceRewriteTarget(file_path=classes[sym].file_path, qualname=classes[sym].qualname)).bound_names)
        resolved: list[tuple[object, SourceRewriteTarget, ast.FunctionDef | ast.AsyncFunctionDef, object, bool]] = []
        skipped_tests = 0
        for c in metrics.consumer_locations:
            if PythonSourcePathPolicy.crosses_test_to_production_boundary(c.file_path, base_idx.file_path): skipped_tests += 1; continue
            ct = SourceRewriteTarget(file_path=c.file_path, qualname=c.symbol)
            _, enc, fn = TypeTestDispatchProof.locate_function(snapshot, ct)
            if (rs := find_answer_dispatch_site(fn, c.line, metrics.member_name, InstanceDispatchKind())) is None:
                return self.stopped_evaluation(NeedsInput(f'branch on `{metrics.member_name}` at {c.file_path}:{c.line} is not a pushable dispatch shape', NeededInput.SOURCE_CHANGE))
            is_dunder = fn.name.startswith('__') and fn.name.endswith('__')
            pos = (*fn.args.posonlyargs, *fn.args.args)
            enc_sym = enc.class_receiver_symbol(snapshot)
            already_bound = not (enc_sym is not None and enc_sym in family.family_symbols and isinstance(rs.dispatch.subject, ast.Name) and rs.dispatch.subject.id == (pos[0].arg if pos else None) and rs.dispatch.is_whole_function) and fn.name in bound_names
            resolved.append((c, ct, fn, rs, not (rs.dispatch.is_whole_function and not is_dunder) or already_bound))
        if not resolved and skipped_tests > 0:
            return self.stopped_evaluation(NeedsInput(f'test-module consumer(s) cannot push `{metrics.member_name}` onto production family `{base_idx.qualname}` in {base_idx.file_path}', NeededInput.SOURCE_CHANGE))
        whole_counts = Counter(fn.name for _, _, fn, _, np in resolved if not np)
        resolved = [(c, ct, fn, rs, np or whole_counts[fn.name] > 1) for c, ct, fn, rs, np in resolved]
        embedded = [c for c, _, _, _, np in resolved if np]
        existing_disp = family.existing_dispatch_summary(snapshot)
        consumers: list[PushForeignAbsenceBranchOperation] = []
        for c, ct, fn, _, np in resolved:
            if not np: mname, doc = fn.name, ast.get_docstring(fn)
            elif pick is not None and pick.consumer_methods:
                matched = [e for e in pick.consumer_methods if e.line == c.line and (e.symbol is None or e.symbol == c.symbol)]
                if len(matched) != 1: return self.stopped_evaluation(NeedsInput(f'embedded branch on `{metrics.member_name}` at {c.symbol}:{c.line} needs one matching entry in `consumer_methods` (found {len(matched)})' + existing_disp, NeededInput.OWNER_PICK))
                mname, doc = matched[0].name, matched[0].judgement
            elif pick is not None and len(embedded) == 1: mname, doc = pick.name, pick.judgement
            else:
                ConstantAnswerPushProof.proved(snapshot, ct, c.line, base_target, metrics.member_name, '__nra_probe_answer_method', None, family=family)
                msg = f"multiple embedded branches ({len(embedded)}) on `{metrics.member_name}` can push onto `{base_idx.qualname}` ({', '.join(f'{s.symbol}:{s.line}' for s in embedded)}); supply `owner` `{metrics.consumer_symbol}` with `consumer_methods` entries (`line`, `name`, `judgement`) in `--codemod-owner-picks`" if len(embedded) > 1 else f'embedded branch on `{metrics.member_name}` in `{c.symbol}` can push onto `{base_idx.qualname}`; supply `owner` `{metrics.consumer_symbol}` with a method name and one-line judgement in `--codemod-owner-picks`'
                return self.stopped_evaluation(NeedsInput(msg + existing_disp, NeededInput.OWNER_PICK))
            consumers.append(PushForeignAbsenceBranchOperation(target=ct, test_line=c.line, method_name=mname, docstring=doc))
        if len(set((chosen := [e.method_name for e in consumers]))) != len(chosen):
            return self.stopped_evaluation(NeedsInput(f'pushed method names for `{metrics.member_name}` on `{base_idx.qualname}` must be distinct (got {chosen})', NeededInput.OWNER_PICK))
        op = PushConstantSubtypeAnswerOperation(target=base_target, member_name=metrics.member_name, consumers=tuple(consumers), delete_if_unread=metrics.member_name != 'declared_name')
        recipe = RefactorRecipe(recipe_id=f'{finding.stable_id}-push-constant-subtype-answer', reason=f'Pushes branch consumer(s) of `{base_idx.qualname}.{metrics.member_name}` onto polymorphic methods on the family.' + existing_disp).with_operation(op)
        if not recipe.simulate(snapshot).is_clean: return self.stopped_evaluation(NeedsInput(f'pushing `{metrics.member_name}` consumers produced conflicting edits', NeededInput.SOURCE_CHANGE))
        return self.executable_evaluation(recipe)

__all__ = ('AnswerBranchSite', 'ConstantAnswerFamily', 'ConstantAnswerPushProof', 'ConstantSubtypeAnswerFindingRecipeSynthesizer', 'DeleteConstantSubtypeAnswerOperation', 'OrElseGuardedStatementDispatchSite', 'ParsedAnswerTest', 'PushConstantSubtypeAnswerOperation', 'find_answer_dispatch_site')
