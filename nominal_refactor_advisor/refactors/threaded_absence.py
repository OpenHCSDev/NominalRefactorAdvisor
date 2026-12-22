from __future__ import annotations
from nominal_refactor_advisor.class_families.declarative import declare_record
import ast
import builtins
import copy
import keyword as keyword_module
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from nominal_refactor_advisor.expression_span import ReceiverSpan
from nominal_refactor_advisor.foreign_family import NestedScope
from nominal_refactor_advisor.ast_field_decoders import declared_annotations, optional_values, variadic_parameters
from nominal_refactor_advisor.ast_projection import CallKeywords, ast_node_covers_line
from nominal_refactor_advisor.ast_tools import ParsedModule
from nominal_refactor_advisor.audit.family import snake_case
from nominal_refactor_advisor.codemod_imports import ModuleImportMutation
from nominal_refactor_advisor.codemod_payload import OptionalStringPayloadValueCodec, RequiredStringPayloadValueCodec, codemod_payload_field
from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.codemod_source_edits import NominalSourceEdit, SourceTextGeometry, SourceTextSpanReplacement
from nominal_refactor_advisor.module_node_index import ModuleNodeIndex
from nominal_refactor_advisor.fresh_names import has_numbered_declaration_suffix
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.probe_owner import MethodOwnerReceiverProof
from nominal_refactor_advisor.local_dataflow import FunctionNode, body_bound_names, escaping_local_stores, names_referenced_outside, names_stored_in
from nominal_refactor_advisor.descriptor_algebra import AliasProperty
from nominal_refactor_advisor.refactors.type_test_dispatch import BooleanPredicateDispatchSite, DispatchSite, ElifDispatchSite, EnclosedFunctionMixin, FunctionEnclosure, InstanceDispatchKind, MAX_DISPATCH_CAPTURED_ARGS, OuterReceiverAlias, ParsedTypeTest, PushedBranchCallCaptureMixin, ResolvedMethodAnnotations, TypeTestArm, TypeTestDispatchProof, _analyze_arm_bodies, _body_without_docstring, _extract_if_site, _extract_ternary_site, _has_future_annotations, _is_bound_before_line, _outer_receiver_aliases, _render_method, _statement_list_children, _upgrade_dispatch_site_to_assigning


def _is_none_const(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and node.value is None


def _parse_param_probe(node: ast.AST, param_name: str) -> tuple[bool, ast.Compare] | None:
    match node:
        case ast.Compare(left=ast.Name(id=name), ops=[ast.Is() | ast.IsNot() as op], comparators=[comp]) if name == param_name and _is_none_const(comp):
            return (isinstance(op, ast.Is), node)
        case ast.Compare(left=comp, ops=[ast.Is() | ast.IsNot() as op], comparators=[ast.Name(id=name)]) if name == param_name and _is_none_const(comp):
            return (isinstance(op, ast.Is), node)
    return None


def _strip_none_from_annotation(annotation: ast.expr) -> ast.expr | None:
    if isinstance(annotation, ast.BinOp) and isinstance(annotation.op, ast.BitOr):
        parts: list[ast.expr] = []
        stack: list[ast.expr] = [annotation]
        while stack:
            cur = stack.pop()
            if isinstance(cur, ast.BinOp) and isinstance(cur.op, ast.BitOr):
                stack.extend((cur.right, cur.left))
            else:
                parts.append(cur)
        non_none = [p for p in parts if not _is_none_const(p)]
        if len(non_none) == len(parts) or not non_none:
            return None
        result = copy.deepcopy(non_none[0])
        for extra in non_none[1:]:
            result = ast.BinOp(left=result, op=ast.BitOr(), right=copy.deepcopy(extra))
        return result
    if isinstance(annotation, ast.Subscript):
        base_name = annotation.value.id if isinstance(annotation.value, ast.Name) else annotation.value.attr if isinstance(annotation.value, ast.Attribute) else None
        if base_name == 'Optional':
            return copy.deepcopy(annotation.slice)
        if base_name == 'Union' and isinstance(annotation.slice, ast.Tuple):
            elts = [e for e in annotation.slice.elts if not _is_none_const(e)]
            if len(elts) == len(annotation.slice.elts) or not elts:
                return None
            return copy.deepcopy(elts[0]) if len(elts) == 1 else ast.Subscript(value=copy.deepcopy(annotation.value), slice=ast.Tuple(elts=[copy.deepcopy(e) for e in elts], ctx=ast.Load()), ctx=ast.Load())
    return None


def _is_noop_body(statements: Sequence[ast.stmt]) -> bool:
    if not statements:
        return True
    if len(statements) != 1:
        return False
    match statements[0]:
        case ast.Pass() | ast.Return(value=None) | ast.Return(value=ast.Constant(value=None)):
            return True
    return False


def _is_self_value_attr(node: ast.AST) -> bool:
    return isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == 'self' and node.attr == 'value'


def _rewrite_and_simplify_ast(node: ast.AST, param_name: str | None, outer_map: Mapping[str, str], *, simplify: bool) -> ast.AST | list[ast.stmt]:
    if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
        if param_name is not None and node.id == param_name:
            return ast.Attribute(value=ast.Name(id='self', ctx=ast.Load()), attr='value', ctx=ast.Load())
        if node.id in outer_map:
            return ast.Name(id=outer_map[node.id], ctx=ast.Load())
        return node
    for field_name, old_value in ast.iter_fields(node):
        if isinstance(old_value, list):
            new_list: list[object] = []
            for item in old_value:
                if isinstance(item, ast.AST):
                    replaced = _rewrite_and_simplify_ast(item, param_name, outer_map, simplify=simplify)
                    if isinstance(replaced, list):
                        new_list.extend(replaced)
                    else:
                        new_list.append(replaced)
                else:
                    new_list.append(item)
            setattr(node, field_name, new_list)
        elif isinstance(old_value, ast.AST):
            setattr(node, field_name, _rewrite_and_simplify_ast(old_value, param_name, outer_map, simplify=simplify))
    if not simplify:
        return node
    if isinstance(node, ast.Compare) and len(node.ops) == 1 and len(node.comparators) == 1:
        left, right = node.left, node.comparators[0]
        if (_is_self_value_attr(left) and _is_none_const(right)) or (_is_none_const(left) and _is_self_value_attr(right)):
            if isinstance(node.ops[0], ast.Is):
                return ast.Constant(value=False)
            if isinstance(node.ops[0], ast.IsNot):
                return ast.Constant(value=True)
    elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not) and isinstance(node.operand, ast.Constant) and isinstance(node.operand.value, bool):
        return ast.Constant(value=not node.operand.value)
    elif isinstance(node, ast.BoolOp) and isinstance(node.op, (ast.Or, ast.And)):
        short_val = isinstance(node.op, ast.Or)
        kept: list[ast.expr] = []
        for val in node.values:
            if isinstance(val, ast.Constant) and isinstance(val.value, bool):
                if val.value is (not short_val):
                    continue
                if not kept:
                    return ast.Constant(value=short_val)
            kept.append(val)
        if not kept:
            return ast.Constant(value=not short_val)
        if len(kept) == 1:
            return kept[0]
        node.values = kept
    elif isinstance(node, ast.IfExp) and isinstance(node.test, ast.Constant) and isinstance(node.test.value, bool):
        return node.body if node.test.value else node.orelse
    elif isinstance(node, ast.If) and isinstance(node.test, ast.Constant) and isinstance(node.test.value, bool):
        return list(node.body) if node.test.value else list(node.orelse)
    return node


def _rewrite_statements(statements: tuple[ast.stmt, ...], param_name: str | None, outer_receiver_aliases: tuple[OuterReceiverAlias, ...], *, simplify: bool) -> tuple[ast.stmt, ...]:
    if param_name is None and not outer_receiver_aliases and not simplify:
        return tuple(copy.deepcopy(stmt) for stmt in statements)
    outer_map = {item.source_name: item.param_name for item in outer_receiver_aliases}
    out: list[ast.stmt] = []
    for stmt in statements:
        visited = _rewrite_and_simplify_ast(copy.deepcopy(stmt), param_name, outer_map, simplify=simplify)
        if isinstance(visited, list):
            out.extend(visited)
        elif isinstance(visited, ast.stmt):
            out.append(visited)
    return tuple(ast.fix_missing_locations(stmt) for stmt in out)


ThreadedAbsenceBranchSite = declare_record('ThreadedAbsenceBranchSite', [('param_name', 'str'), ('probe_node', 'ast.Compare'), ('dispatch', 'DispatchSite')], namespace={'absent_body': property(lambda self: self.dispatch.arms[0].body), 'held_body': property(lambda self: self.dispatch.default_body), 'is_whole_function': AliasProperty[bool]('dispatch.is_whole_function'), 'reassigned_targets': AliasProperty[frozenset[str]]('dispatch.reassigned_targets'), 'checks_local_store_escapes': AliasProperty[bool]('dispatch.checks_local_store_escapes'), 'propagates_function_return_type': AliasProperty[bool]('dispatch.propagates_function_return_type'), 'is_void_method': AliasProperty[bool]('dispatch.is_void_method'), 'replaced_ast_nodes': lambda self: self.dispatch.replaced_ast_nodes(), 'replaced_offsets': lambda self, geometry: self.dispatch.replaced_offsets(geometry), 'render_call_replacement': lambda self, call_expr, line_indent='': self.dispatch.render_call_replacement(call_expr, line_indent), 'as_dispatch_adapter': lambda self: self.dispatch})


def _make_threaded_test_parser(param_name: str, probe_line: int) -> Callable[[ast.expr], ParsedTypeTest | None]:
    def parse_test(expr: ast.expr) -> ParsedTypeTest | None:
        if not ast_node_covers_line(expr, probe_line) or (parsed := _parse_param_probe(expr, param_name)) is None:
            return None
        is_none, probe_node = parsed
        return ParsedTypeTest(subject=ast.Name(id=param_name, ctx=ast.Load()), tested_exprs=(), kind=InstanceDispatchKind(), negated=not is_none, exact=True, test_node=probe_node)
    return parse_test


def _wrap_threaded_dispatch_site(param_name: str, dispatch: DispatchSite | None) -> ThreadedAbsenceBranchSite | None:
    return None if dispatch is None or len(dispatch.arms) != 1 or not dispatch.test_nodes or not isinstance(dispatch.test_nodes[0], ast.Compare) else ThreadedAbsenceBranchSite(param_name=param_name, probe_node=dispatch.test_nodes[0], dispatch=dispatch)


def _extract_threaded_boolop_expr_site(expr: ast.expr, param_name: str, probe_line: int, *, is_whole_function: bool) -> ThreadedAbsenceBranchSite | None:
    wrapped_bool = False
    target_boolop: ast.BoolOp | None = None
    match expr:
        case ast.Call(func=ast.Name(id='bool'), args=[ast.BoolOp() as inner_op], keywords=[]):
            wrapped_bool, target_boolop = True, inner_op
        case ast.BoolOp() as inner_op:
            target_boolop = inner_op
    if target_boolop is None or len(target_boolop.values) < 2 or not ast_node_covers_line(target_boolop.values[0], probe_line) or (parsed := _parse_param_probe(target_boolop.values[0], param_name)) is None:
        return None
    is_none, probe_node = parsed
    suffix_values = target_boolop.values[1:]
    suffix_expr: ast.expr = suffix_values[0] if len(suffix_values) == 1 else ast.BoolOp(op=target_boolop.op, values=suffix_values)
    continue_expr: ast.expr = ast.Call(func=ast.Name(id='bool', ctx=ast.Load()), args=[suffix_expr], keywords=[]) if wrapped_bool else suffix_expr
    is_or = isinstance(target_boolop.op, ast.Or)
    short_circuit = ast.Constant(value=is_or)
    absent_expr, held_expr = (short_circuit, continue_expr) if is_or == is_none else (continue_expr, short_circuit)
    return ThreadedAbsenceBranchSite(param_name=param_name, probe_node=probe_node, dispatch=BooleanPredicateDispatchSite(subject=ast.Name(id=param_name, ctx=ast.Load()), kind=InstanceDispatchKind(), arms=(TypeTestArm((), (ast.Return(value=absent_expr),), True),), default_body=(ast.Return(value=held_expr),), is_whole_function=is_whole_function, test_nodes=(probe_node,), predicate_expr=expr))


def find_threaded_absence_site(function: FunctionNode, param_name: str, probe_line: int) -> ThreadedAbsenceBranchSite | None:
    body = _body_without_docstring(function)
    children = _statement_list_children(body)
    parse_test = _make_threaded_test_parser(param_name, probe_line)
    elif_if_ids = frozenset(id(stmt.orelse[0]) for _c, _i, stmt, _l in children if isinstance(stmt, ast.If) and len(stmt.orelse) == 1 and isinstance(stmt.orelse[0], ast.If) and stmt.orelse[0].col_offset == stmt.col_offset)
    for container, index, stmt, in_loop_body in children:
        if isinstance(stmt, ast.If) and (extracted := _wrap_threaded_dispatch_site(param_name, _extract_if_site(container, index, stmt, body, probe_line, in_loop_body=in_loop_body, parse_test=parse_test))) is not None:
            if id(stmt) in elif_if_ids:
                if extracted.replaced_ast_nodes() == (stmt,):
                    return ThreadedAbsenceBranchSite(param_name=param_name, probe_node=extracted.probe_node, dispatch=ElifDispatchSite.wrapping(extracted.dispatch))
                continue
            return extracted
        if isinstance(stmt, ast.Return):
            is_whole = container is body and len(body) == 1
            for ret_val in optional_values(stmt):
                if isinstance(ret_val, ast.IfExp) and (site := _wrap_threaded_dispatch_site(param_name, _extract_ternary_site(ret_val, is_whole, test_line=probe_line, parse_test=parse_test))) is not None:
                    return site
                if (bool_site := _extract_threaded_boolop_expr_site(ret_val, param_name, probe_line, is_whole_function=is_whole)) is not None:
                    return bool_site
    ifexps: list[ast.IfExp] = []
    bool_calls: list[ast.Call] = []
    boolops: list[ast.BoolOp] = []
    for node in ast.walk(function):
        if isinstance(node, ast.IfExp):
            ifexps.append(node)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'bool':
            bool_calls.append(node)
        elif isinstance(node, ast.BoolOp):
            boolops.append(node)
    for node in ifexps:
        if (site := _wrap_threaded_dispatch_site(param_name, _extract_ternary_site(node, False, test_line=probe_line, parse_test=parse_test))) is not None:
            return site
    for expr_node in (*bool_calls, *boolops):
        if (bool_site := _extract_threaded_boolop_expr_site(expr_node, param_name, probe_line, is_whole_function=False)) is not None:
            return bool_site
    stack: list[ast.AST] = list(function.body)
    while stack:
        if isinstance((cur := stack.pop()), NestedScope.members):
            continue
        if isinstance(cur, ast.Compare) and ast_node_covers_line(cur, probe_line) and (parsed := _parse_param_probe(cur, param_name)) is not None:
            is_none, probe_node = parsed
            return ThreadedAbsenceBranchSite(param_name=param_name, probe_node=probe_node, dispatch=BooleanPredicateDispatchSite(subject=ast.Name(id=param_name, ctx=ast.Load()), kind=InstanceDispatchKind(), arms=(TypeTestArm((), (ast.Return(value=ast.Constant(value=is_none)),), True),), default_body=(ast.Return(value=ast.Constant(value=not is_none)),), is_whole_function=False, test_nodes=(probe_node,), predicate_expr=probe_node))
        stack.extend(ast.iter_child_nodes(cur))
    return None


@dataclass(frozen=True)
class _RewrittenCallArg:
    file_path: str
    arg_expr: ast.expr
    render: Callable[[str, str], str]
    symbol_prefixes: tuple[str, ...]
    uses_from_optional: bool = False
    is_always_held: bool = False
    def needed_symbols(self, family_name: str) -> tuple[str, ...]:
        return tuple(f'{prefix}{family_name}' for prefix in self.symbol_prefixes)


def _is_syntactically_non_none(expr: ast.expr) -> bool:
    if isinstance(expr, ast.Constant):
        return expr.value is not None
    return isinstance(expr, (ast.List, ast.Tuple, ast.Set, ast.Dict, ast.JoinedStr, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp, ast.Lambda))


def _slice_expr(source: str, expr: ast.expr) -> str:
    start, end = SourceTextGeometry(source).required_node_offsets(expr)
    return source[start:end]


def _classify_call_args_batched(raw_args: Sequence[tuple[str, ast.expr]]) -> tuple[_RewrittenCallArg, ...]:
    results: list[_RewrittenCallArg] = []
    for file_path, expr in raw_args:
        if _is_none_const(expr):
            item = _RewrittenCallArg(file_path, expr, lambda _src, fam: f'Absent{fam}()', ('Absent',))
        elif isinstance(expr, ast.IfExp) and _is_none_const(expr.orelse) and _is_syntactically_non_none(expr.body):
            item = _RewrittenCallArg(file_path, expr, lambda src, fam, e=expr: f'Held{fam}({_slice_expr(src, e.body)}) if {_slice_expr(src, e.test)} else Absent{fam}()', ('Absent', 'Held'))
        elif isinstance(expr, ast.IfExp) and _is_none_const(expr.body) and _is_syntactically_non_none(expr.orelse):
            item = _RewrittenCallArg(file_path, expr, lambda src, fam, e=expr: f'Absent{fam}() if {_slice_expr(src, e.test)} else Held{fam}({_slice_expr(src, e.orelse)})', ('Absent', 'Held'))
        elif _is_syntactically_non_none(expr):
            item = _RewrittenCallArg(file_path, expr, lambda src, fam, e=expr: f'Held{fam}({_slice_expr(src, e)})', ('Held',), is_always_held=True)
        else:
            item = _RewrittenCallArg(file_path, expr, lambda src, fam, e=expr: f'{fam}.from_optional({_slice_expr(src, e)})', ('',), uses_from_optional=True)
        results.append(item)
    return tuple(results)


def _locate_parameter(function: FunctionNode, param_name: str, *, skip_first_receiver: bool) -> tuple[ast.arg, ast.expr, int | None, ast.expr | None]:
    args = function.args
    positional = (*args.posonlyargs, *args.args)
    defaults_offset = len(positional) - len(args.defaults)
    for idx, arg in enumerate(positional):
        if arg.arg != param_name:
            continue
        NeedsInput.fail_if(not (anns := tuple(declared_annotations(arg))), f'parameter `{param_name}` of `{function.name}` has no type annotation', NeededInput.PROOF)
        NeedsInput.fail_if((call_pos := (idx - 1 if skip_first_receiver else idx)) < 0, f'`{param_name}` is the receiver parameter of `{function.name}`', NeededInput.PROOF)
        return (arg, anns[0], call_pos, args.defaults[idx - defaults_offset] if idx >= defaults_offset else None)
    for idx, arg in enumerate(args.kwonlyargs):
        if arg.arg != param_name:
            continue
        NeedsInput.fail_if(not (anns := tuple(declared_annotations(arg))), f'parameter `{param_name}` of `{function.name}` has no type annotation', NeededInput.PROOF)
        return (arg, anns[0], None, args.kw_defaults[idx])
    raise NeedsInput(f'`{function.name}` declares no parameter `{param_name}`', NeededInput.SOURCE_CHANGE)


def _extract_call_argument(call: ast.Call, param_name: str, call_pos: int | None, has_default: bool) -> ast.expr | None:
    if any(isinstance(arg, ast.Starred) for arg in call.args) or CallKeywords.of(call.keywords).splats:
        raise NeedsInput(f'call at line {call.lineno} uses `*args` or `**kwargs`; cannot prove `{param_name}` argument', NeededInput.PROOF)
    for kw in CallKeywords.of(call.keywords).named:
        if kw.name == param_name:
            return kw.value
    if call_pos is not None and call_pos < len(call.args):
        return call.args[call_pos]
    if has_default:
        return None
    raise NeedsInput(f'call at line {call.lineno} does not supply `{param_name}`', NeededInput.PROOF)


def _module_exports_name(module: ast.Module, name: str) -> bool:
    for stmt in module.body:
        match stmt:
            case ast.Assign(targets=[ast.Name(id='__all__')], value=ast.Tuple(elts=elts) | ast.List(elts=elts)):
                if any(isinstance(elt, ast.Constant) and elt.value == name for elt in elts):
                    return True
    return False


def _top_level_enclosing_stmt(module: ast.Module, line: int) -> ast.stmt | None:
    return next((stmt for stmt in module.body if stmt.lineno <= line <= (stmt.end_lineno or stmt.lineno)), None)


def _module_top_level_bound_names(module: ast.Module) -> frozenset[str]:
    names: set[str] = set()
    for stmt in module.body:
        match stmt:
            case ast.ClassDef(name=n) | ast.FunctionDef(name=n) | ast.AsyncFunctionDef(name=n):
                names.add(n)
            case ast.Assign(targets=targets):
                names.update(target.id for target in targets if isinstance(target, ast.Name))
            case ast.AnnAssign(target=ast.Name(id=n)):
                names.add(n)
            case ast.Import(names=aliases) | ast.ImportFrom(names=aliases):
                names.update(alias.asname or alias.name.split('.', 1)[0] for alias in aliases)
    return frozenset(names)


def _is_abstract_or_stub_body(function: FunctionNode) -> bool:
    body = list(function.body)
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str):
        body = body[1:]
    return not body or (len(body) == 1 and (isinstance(body[0], (ast.Pass, ast.Raise)) or (isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) and body[0].value.value is Ellipsis)))


def _locate_class_method(mod: ParsedModule, class_symbol: str, method_name: str) -> tuple[ast.ClassDef, FunctionNode] | None:
    return next(((cls_node, stmt) for _cls_idx, cls_node in mod.syntax_index.indexed_nodes_of_type(ast.ClassDef) if f'{mod.module_name}.{cls_node.name}' == class_symbol for stmt in cls_node.body if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and stmt.name == method_name), None)


@dataclass(frozen=True, kw_only=True)
class _ParamSignatureRewriteMixin:
    file_path: str
    param_annotations: tuple[ast.expr, ...]
    default_exprs: tuple[ast.expr, ...]
    def needed_family_names(self, family_name: str) -> tuple[str, ...]:
        return tuple(n for cond, n in ((self.param_annotations, family_name), (self.default_exprs, f'Absent{family_name}')) if cond)
    def span_replacements(self, geometry: SourceTextGeometry, family_name: str) -> tuple[SourceTextSpanReplacement, ...]:
        reps = [SourceTextSpanReplacement.from_offsets(*geometry.required_node_offsets(ann), replacement_source=family_name) for ann in self.param_annotations]
        reps.extend(SourceTextSpanReplacement.from_offsets(*geometry.required_node_offsets(expr), replacement_source=f'Absent{family_name}()') for expr in self.default_exprs)
        return tuple(reps)


_ProvedBranch = declare_record('_ProvedBranch', [('probe_line', 'int'), ('site', 'ThreadedAbsenceBranchSite'), ('absent_body', 'tuple[ast.stmt, ...]'), ('held_body', 'tuple[ast.stmt, ...]')], _bases=(PushedBranchCallCaptureMixin,), kw_only=True)
_FamilyMethodSpec = declare_record('_FamilyMethodSpec', [('param_name', 'str'), ('method_name', 'str'), ('method_docstring', 'str | None')], _bases=(_ProvedBranch, _ParamSignatureRewriteMixin, EnclosedFunctionMixin), kw_only=True, namespace={'absent_is_noop': property(lambda self: _is_noop_body(self.absent_body))})
_ResolvedFamilyHierarchyMixin = declare_record('_ResolvedFamilyHierarchyMixin', [('family_anchor_line', 'int'), ('reaching_symbols', 'frozenset[str]'), ('owner_qualnames_by_file', 'Mapping[str, frozenset[str]]')], kw_only=True)
_ResolvedThreadedHierarchy = declare_record('_ResolvedThreadedHierarchy', [('passive_overrides', 'tuple[_ParamSignatureRewriteMixin, ...]'), ('branching_overrides', 'tuple[_FamilyMethodSpec, ...]'), ('passthrough_super_args', 'frozenset[tuple[str, int, int]]')], _bases=(_ResolvedFamilyHierarchyMixin,), kw_only=True)


def _extract_passthrough_arg(call: ast.Call, param_name: str, call_pos: int | None) -> ast.Name | None:
    for kw in call.keywords:
        if kw.arg == param_name:
            return kw.value if isinstance(kw.value, ast.Name) and kw.value.id == param_name else None
    if call_pos is not None and call_pos < len(call.args):
        if any(isinstance(a, ast.Starred) for a in call.args[:call_pos + 1]):
            return None
        if isinstance((arg := call.args[call_pos]), ast.Name) and arg.id == param_name:
            return arg
    return None


def _collect_param_probe_lines(function: FunctionNode, param_name: str) -> tuple[int, ...]:
    lines: list[int] = []
    seen: set[int] = set()
    stack: list[ast.AST] = list(reversed(function.body))
    while stack:
        if isinstance((node := stack.pop()), NestedScope.members):
            continue
        if isinstance(node, ast.Compare) and _parse_param_probe(node, param_name) is not None and node.lineno not in seen:
            seen.add(node.lineno)
            lines.append(node.lineno)
        stack.extend(reversed(list(ast.iter_child_nodes(node))))
    return tuple(lines)


def _resolve_local_store_escapes(function: FunctionNode, site: ThreadedAbsenceBranchSite) -> ThreadedAbsenceBranchSite:
    if not site.checks_local_store_escapes or not (escaping := escaping_local_stores(function, site.replaced_ast_nodes(), (site.absent_body, site.held_body))):
        return site
    if (upgraded := _wrap_threaded_dispatch_site(site.param_name, _upgrade_dispatch_site_to_assigning(function, site.dispatch, escaping))) is not None:
        return upgraded
    raise NeedsInput(f"`{function.name}` assigns outer local(s) {', '.join(escaping)} inside the absence branch", NeededInput.SOURCE_CHANGE)


def _site_ast_ids(site: ThreadedAbsenceBranchSite) -> set[int]:
    return {id(node) for root in site.replaced_ast_nodes() for node in ast.walk(root) if isinstance(node, (ast.stmt, ast.expr))}


def _prove_pushed_branches(source_path: str, enclosure: FunctionEnclosure, function: FunctionNode, parameter_name: str, probe_line: int) -> tuple[_ProvedBranch, ...]:
    primary_site = _resolve_local_store_escapes(function, NeedsInput.require_some(find_threaded_absence_site(function, parameter_name, probe_line), f'absence probe on `{parameter_name}` at {source_path}:{probe_line} is not a pushable branch shape', NeededInput.SOURCE_CHANGE))
    selected: list[tuple[int, ThreadedAbsenceBranchSite]] = [(probe_line, primary_site)]
    if parameter_name in names_referenced_outside(function, primary_site.replaced_ast_nodes()):
        covered_ids = _site_ast_ids(primary_site)
        for other_line in _collect_param_probe_lines(function, parameter_name):
            if other_line == probe_line or (extra_site := find_threaded_absence_site(function, parameter_name, other_line)) is None or _site_ast_ids(extra_site) & covered_ids:
                continue
            try:
                extra_site = _resolve_local_store_escapes(function, extra_site)
            except NeedsInput:
                continue
            if (extra_ids := _site_ast_ids(extra_site)) & covered_ids:
                continue
            selected.append((other_line, extra_site))
            covered_ids |= extra_ids
    NeedsInput.fail_if(parameter_name in names_referenced_outside(function, tuple(node for _, site in selected for node in site.replaced_ast_nodes())), f'parameter `{parameter_name}` is still referenced outside the pushed absence branch', NeededInput.SOURCE_CHANGE)
    for _, site in selected:
        NeedsInput.fail_if(any(isinstance(child, ast.Name) and child.id == parameter_name for root in site.absent_body for child in ast.walk(root)), f'absent branch still reads `{parameter_name}`', NeededInput.SOURCE_CHANGE)
    NeedsInput.fail_if(parameter_name in names_stored_in(function.body), f'`{function.name}` rebinds `{parameter_name}`', NeededInput.SOURCE_CHANGE)
    enclosing_locals = enclosure.enclosing_local_names()
    proved: list[_ProvedBranch] = []
    for line, site in selected:
        adapter = site.as_dispatch_adapter()
        outer_aliases = _outer_receiver_aliases(function, adapter, (site.absent_body, site.held_body), enclosing_locals=enclosing_locals)
        rewritten_absent = _rewrite_statements(site.absent_body, None, outer_aliases, simplify=False)
        rewritten_held = _rewrite_statements(site.held_body, parameter_name, outer_aliases, simplify=True)
        captured_args, is_async = _analyze_arm_bodies(function, adapter, (rewritten_absent, rewritten_held), outer_receiver_aliases=outer_aliases, enclosing_locals=enclosing_locals)
        proved.append(_ProvedBranch(probe_line=line, site=site, absent_body=rewritten_absent, held_body=rewritten_held, captured_args=captured_args, is_async=is_async, outer_receiver_aliases=outer_aliases))
    return tuple(proved)


def _method_specs_for_branches(*, file_path: str, function: FunctionNode, enclosure: FunctionEnclosure, param_name: str, param_annotations: tuple[ast.expr, ...], default_exprs: tuple[ast.expr, ...], base_method_name: str, primary_docstring: str | None, branches: Sequence[_ProvedBranch], used_method_names: set[str]) -> tuple[_FamilyMethodSpec, ...]:
    specs: list[_FamilyMethodSpec] = []
    for idx, branch in enumerate(branches):
        NeedsInput.fail_if(idx > 0, f'`{function.name}` has {len(branches)} separate absence probes on `{param_name}`; supply distinct domain method names instead of numbering `{base_method_name}`', NeededInput.OWNER_PICK)
        NeedsInput.fail_if(not base_method_name.isidentifier() or keyword_module.iskeyword(base_method_name) or base_method_name in used_method_names, f'generated method name `{base_method_name}` collides on family', NeededInput.OWNER_PICK)
        used_method_names.add(base_method_name)
        specs.append(_FamilyMethodSpec(file_path=file_path, probe_line=branch.probe_line, function=function, enclosure=enclosure, param_name=param_name, param_annotations=param_annotations if idx == 0 else (), default_exprs=default_exprs if idx == 0 else (), site=branch.site, method_name=base_method_name, method_docstring=primary_docstring if idx == 0 else None, absent_body=branch.absent_body, held_body=branch.held_body, captured_args=branch.captured_args, is_async=branch.is_async, outer_receiver_aliases=branch.outer_receiver_aliases))
    return tuple(specs)


def _collect_super_passthrough_arg_nodes(function: FunctionNode, method_name: str, param_name: str, call_pos: int | None) -> tuple[ast.Name, ...]:
    if param_name in names_stored_in(function.body):
        return ()
    matched: list[ast.Name] = []
    matched_ids: set[int] = set()
    for stmt in function.body:
        for node in ast.walk(stmt):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == method_name and isinstance(node.func.value, ast.Call) and isinstance(node.func.value.func, ast.Name) and node.func.value.func.id == 'super' and (arg_node := _extract_passthrough_arg(node, param_name, call_pos)) is not None and id(arg_node) not in matched_ids:
                matched_ids.add(id(arg_node))
                matched.append(arg_node)
    if not matched:
        return ()
    if any(isinstance(node, ast.Name) and node.id == param_name and isinstance(node.ctx, ast.Load) and id(node) not in matched_ids for stmt in function.body for node in ast.walk(stmt)):
        return ()
    return tuple(matched)


def _validate_override_param_ann_default(function_name: str, param_name: str, arg: ast.arg, default_expr: ast.expr | None) -> tuple[tuple[ast.expr, ...], tuple[ast.expr, ...]]:
    if (anns := declared_annotations(arg)) and _strip_none_from_annotation(anns[0]) is None:
        raise NeedsInput(f'override `{function_name}` annotation `{ast.unparse(anns[0])}` on `{param_name}` is not `T | None`', NeededInput.PROOF)
    if default_expr is not None:
        if not _is_none_const(default_expr):
            raise NeedsInput(f'override `{function_name}` parameter `{param_name}` has non-None default `{ast.unparse(default_expr)}`', NeededInput.SOURCE_CHANGE)
        return (anns, (default_expr,))
    return (anns, ())


def _locate_passive_override_param(function: FunctionNode, param_name: str, call_pos: int | None, *, skip_first_receiver: bool) -> tuple[tuple[ast.expr, ...], tuple[ast.expr, ...]]:
    args = function.args
    pos_args = [*args.posonlyargs, *args.args]
    pos_params = pos_args[1 if skip_first_receiver and pos_args else 0:]
    pos_defaults_start = len(pos_params) - len(args.defaults)
    for idx, arg in enumerate(pos_params):
        if arg.arg != param_name:
            continue
        NeedsInput.fail_if(call_pos is None or idx != call_pos, f'override `{function.name}` places `{param_name}` at a different parameter position', NeededInput.PROOF)
        default_expr = args.defaults[idx - pos_defaults_start] if idx >= pos_defaults_start else None
        return _validate_override_param_ann_default(function.name, param_name, arg, default_expr)
    for idx, arg in enumerate(args.kwonlyargs):
        if arg.arg != param_name:
            continue
        NeedsInput.fail_if(call_pos is not None, f'override `{function.name}` makes `{param_name}` keyword-only', NeededInput.PROOF)
        return _validate_override_param_ann_default(function.name, param_name, arg, args.kw_defaults[idx])
    if variadic_parameters(args):
        return ((), ())
    raise NeedsInput(f'override `{function.name}` does not accept parameter `{param_name}`', NeededInput.PROOF)


_ForwardedCalleeTarget = declare_record('_ForwardedCalleeTarget', [('is_method', 'bool'), ('name', 'str'), ('param_name', 'str'), ('call_pos', 'int | None'), ('param_ann', 'ast.expr'), ('default_expr', 'ast.expr | None'), ('branches', 'tuple[_ProvedBranch, ...]'), ('origin_arg_locs', 'frozenset[tuple[str, int, int]]')], _bases=(EnclosedFunctionMixin,), kw_only=True)


def _function_body_param_refs_and_parents(function: FunctionNode, param_name: str) -> tuple[list[ast.Name], dict[int, ast.AST]] | None:
    refs: list[ast.Name] = []
    parents: dict[int, ast.AST] = {}
    stack: list[ast.AST] = list(function.body)
    while stack:
        if isinstance((node := stack.pop()), NestedScope.members):
            continue
        if isinstance(node, ast.Name) and node.id == param_name:
            if not isinstance(node.ctx, ast.Load):
                return None
            refs.append(node)
        for child in ast.iter_child_nodes(node):
            parents[id(child)] = node
            stack.append(child)
    return (refs, parents) if refs else None


def _enclosing_call_for_arg(ref: ast.Name, parents: Mapping[int, ast.AST]) -> ast.Call | None:
    parent = parents.get(id(ref))
    if isinstance(parent, ast.Call) and ref in parent.args:
        return parent
    if isinstance(parent, ast.keyword) and parent.value is ref and isinstance((grand := parents.get(id(parent))), ast.Call):
        return grand
    return None


def _callee_param_name_for_arg(callee_fn: FunctionNode, callee_skip_first: bool, call: ast.Call, arg_node: ast.Name) -> str | None:
    for kw in call.keywords:
        if kw.value is arg_node:
            return kw.arg
    pos_args = (*callee_fn.args.posonlyargs, *callee_fn.args.args)
    effective_pos = pos_args[1:] if callee_skip_first else pos_args
    return next((None if any(isinstance(a, ast.Starred) for a in call.args[:idx + 1]) else effective_pos[idx].arg if idx < len(effective_pos) else None for idx, pos_val in enumerate(call.args) if pos_val is arg_node), None)


def _matching_forwarded_arg_locs(file_path: str, function: FunctionNode, param_name: str, callee_target: _ForwardedCalleeTarget) -> frozenset[tuple[str, int, int]] | None:
    if (found := _function_body_param_refs_and_parents(function, param_name)) is None:
        return None
    refs, parents = found
    first_pos = (*function.args.posonlyargs, *function.args.args)
    first_name = first_pos[0].arg if first_pos else None
    locs: set[tuple[str, int, int]] = set()
    for ref in refs:
        if (call := _enclosing_call_for_arg(ref, parents)) is None:
            return None
        if callee_target.is_method:
            if not (isinstance(call.func, ast.Attribute) and isinstance(call.func.value, ast.Name) and call.func.value.id == first_name and call.func.attr == callee_target.name):
                return None
        elif not (isinstance(call.func, ast.Name) and call.func.id == callee_target.name):
            return None
        if _callee_param_name_for_arg(callee_target.function, callee_target.is_method, call, ref) != callee_target.param_name:
            return None
        locs.add((file_path, ref.lineno, ref.col_offset))
    return frozenset(locs) if locs else None


def _resolve_forwarded_probing_callee(snapshot: CodemodSourceSnapshot, source_path: str, enclosure: FunctionEnclosure, function: FunctionNode, parameter_name: str, inner_type: ast.expr) -> _ForwardedCalleeTarget | None:
    if _collect_param_probe_lines(function, parameter_name) or (found := _function_body_param_refs_and_parents(function, parameter_name)) is None:
        return None
    refs, parents = found
    first_pos = (*function.args.posonlyargs, *function.args.args)
    first_name = first_pos[0].arg if first_pos else None
    owner_symbol = enclosure.declaring_class_symbol(snapshot)
    owner_qualname = snapshot.compact_class_index.classes_by_symbol[owner_symbol].qualname if owner_symbol is not None and owner_symbol in snapshot.compact_class_index.classes_by_symbol else None
    callee_key: tuple[bool, str] | None = None
    call_pairs: list[tuple[ast.Call, ast.Name]] = []
    for ref in refs:
        if (call := _enclosing_call_for_arg(ref, parents)) is None:
            return None
        match call.func:
            case ast.Name(id=fn_name) if fn_name.startswith('_'):
                cand_key = (False, fn_name)
            case ast.Attribute(value=ast.Name(id=recv), attr=m_name) if owner_qualname is not None and recv == first_name and m_name.startswith('_'):
                cand_key = (True, m_name)
            case _:
                return None
        if callee_key is None:
            callee_key = cand_key
        elif callee_key != cand_key:
            return None
        call_pairs.append((call, ref))
    if callee_key is None:
        return None
    is_method, callee_name = callee_key
    try:
        _, callee_enclosure, callee_fn = TypeTestDispatchProof.locate_function(snapshot, SourceRewriteTarget.for_symbol(source_path, f'{owner_qualname}.{callee_name}' if is_method and owner_qualname is not None else callee_name))
    except ValueError:
        return None
    if callee_fn is function:
        return None
    callee_skip_first = callee_enclosure.class_receiver_symbol(snapshot) is not None
    if len((callee_param_names := {_callee_param_name_for_arg(callee_fn, callee_skip_first, call, ref) for call, ref in call_pairs})) != 1:
        return None
    callee_param_name, = callee_param_names
    if callee_param_name is None:
        return None
    try:
        _, callee_ann, callee_call_pos, callee_default = _locate_parameter(callee_fn, callee_param_name, skip_first_receiver=callee_skip_first)
    except ValueError:
        return None
    if (callee_default is not None and not _is_none_const(callee_default)) or (callee_inner := _strip_none_from_annotation(callee_ann)) is None or ast.unparse(callee_inner) != ast.unparse(inner_type):
        return None
    if not (callee_probe_lines := _collect_param_probe_lines(callee_fn, callee_param_name)):
        return None
    return _ForwardedCalleeTarget(is_method=is_method, name=callee_name, param_name=callee_param_name, call_pos=callee_call_pos, enclosure=callee_enclosure, function=callee_fn, param_ann=callee_ann, default_expr=callee_default, branches=_prove_pushed_branches(source_path, callee_enclosure, callee_fn, callee_param_name, callee_probe_lines[0]), origin_arg_locs=frozenset((source_path, ref.lineno, ref.col_offset) for _, ref in call_pairs))


def _resolve_threaded_hierarchy(snapshot: CodemodSourceSnapshot, source_path: str, enclosure: FunctionEnclosure, function: FunctionNode, param_name: str, inner_type: ast.expr, method_name: str, used_method_names: set[str], call_pos: int | None, forwarded_callee: _ForwardedCalleeTarget | None=None) -> _ResolvedThreadedHierarchy:
    if (owner_symbol := enclosure.declaring_class_symbol(snapshot)) is None:
        return _ResolvedThreadedHierarchy(family_anchor_line=function.lineno, passive_overrides=(), branching_overrides=(), passthrough_super_args=frozenset(), reaching_symbols=frozenset(), owner_qualnames_by_file={})
    NeedsInput.fail_if(owner_symbol not in (classes := (index := snapshot.compact_class_index).classes_by_symbol), f'`{owner_symbol}` is not in the scanned class index', NeededInput.PROOF)
    declared_syms: set[str] = {owner_symbol}
    queue = [owner_symbol]
    while queue:
        sym = queue.pop()
        for other_sym in (*index.ancestor_symbols(sym), *index.descendant_symbols(sym)):
            if other_sym not in declared_syms and (decl := classes.get(other_sym)) is not None and function.name in decl.member_binding_names:
                declared_syms.add(other_sym)
                queue.append(other_sym)
    is_async = isinstance(function, ast.AsyncFunctionDef)
    skip_first = enclosure.class_receiver_symbol(snapshot) is not None
    primary_inner_src = ast.unparse(inner_type)
    passive_overrides: list[_ParamSignatureRewriteMixin] = []
    branching_overrides: list[_FamilyMethodSpec] = []
    passthrough_super_args: set[tuple[str, int, int]] = set()
    anchor_lines: list[int] = [function.lineno]
    qualnames_by_file: dict[str, set[str]] = {source_path: {classes[owner_symbol].qualname}}
    for sym in sorted(declared_syms):
        if sym == owner_symbol:
            continue
        if (found := _locate_class_method(snapshot.parsed_module_for_source_path((decl := classes[sym]).file_path), sym, function.name)) is None:
            raise NeedsInput(f'`{decl.qualname}` also declares `{function.name}`; overriding hierarchy is not rewritten', NeededInput.PROOF)
        cls_node, other_fn = found
        NeedsInput.fail_if(isinstance(other_fn, ast.AsyncFunctionDef) != is_async, f'`{decl.qualname}.{function.name}` mixes sync and async overrides', NeededInput.PROOF)
        NeedsInput.fail_if(any(isinstance(dec, ast.Name) and dec.id == 'staticmethod' for dec in other_fn.decorator_list) == skip_first, f'`{decl.qualname}.{function.name}` mixes staticmethod and bound-method overrides', NeededInput.PROOF)
        anns, defs = _locate_passive_override_param(other_fn, param_name, call_pos, skip_first_receiver=skip_first)
        if _is_abstract_or_stub_body(other_fn) or not any(isinstance(node, ast.Name) and node.id == param_name and isinstance(node.ctx, ast.Load) for stmt in other_fn.body for node in ast.walk(stmt)):
            passive_overrides.append(_ParamSignatureRewriteMixin(file_path=decl.file_path, param_annotations=anns, default_exprs=defs))
        else:
            passthrough = _collect_super_passthrough_arg_nodes(other_fn, function.name, param_name, call_pos)
            forwarded_sibling_locs = _matching_forwarded_arg_locs(decl.file_path, other_fn, param_name, forwarded_callee) if forwarded_callee is not None and decl.file_path == source_path else None
            if passthrough or forwarded_sibling_locs:
                passive_overrides.append(_ParamSignatureRewriteMixin(file_path=decl.file_path, param_annotations=anns, default_exprs=defs))
                passthrough_super_args.update((decl.file_path, arg_node.lineno, arg_node.col_offset) for arg_node in passthrough)
                if forwarded_sibling_locs:
                    passthrough_super_args.update(forwarded_sibling_locs)
            elif decl.file_path == source_path:
                NeedsInput.fail_if(anns and ((other_inner := _strip_none_from_annotation(anns[0])) is None or ast.unparse(other_inner) != primary_inner_src), f'override `{decl.qualname}.{function.name}` parameter `{param_name}` inner type does not match `{primary_inner_src}`', NeededInput.PROOF)
                proved_specs: tuple[_FamilyMethodSpec, ...] = ()
                for other_probe_line in _collect_param_probe_lines(other_fn, param_name):
                    try:
                        _, other_enclosure, located_fn = TypeTestDispatchProof.locate_function(snapshot, SourceRewriteTarget(file_path=decl.file_path, qualname=f'{decl.qualname}.{function.name}'), test_line=other_probe_line)
                        other_branches = _prove_pushed_branches(decl.file_path, other_enclosure, located_fn, param_name, other_probe_line)
                    except NeedsInput:
                        continue
                    proved_specs = _method_specs_for_branches(file_path=decl.file_path, function=located_fn, enclosure=other_enclosure, param_name=param_name, param_annotations=anns, default_exprs=defs, base_method_name=f"{method_name}_for_{snake_case(decl.qualname.rsplit('.', 1)[-1])}", primary_docstring=None, branches=other_branches, used_method_names=used_method_names)
                    break
                NeedsInput.fail_if(not proved_specs, f'`{decl.qualname}` also uses `{param_name}` in `{function.name}`; overriding hierarchy is not rewritten', NeededInput.PROOF)
                branching_overrides.extend(proved_specs)
            else:
                raise NeedsInput(f'`{decl.qualname}` also uses `{param_name}` in `{function.name}`; overriding hierarchy is not rewritten', NeededInput.PROOF)
        qualnames_by_file.setdefault(decl.file_path, set()).add(decl.qualname)
        if decl.file_path == source_path:
            anchor_lines.append(cls_node.lineno)
    return _ResolvedThreadedHierarchy(family_anchor_line=min(anchor_lines), passive_overrides=tuple(passive_overrides), branching_overrides=tuple(branching_overrides), passthrough_super_args=frozenset(passthrough_super_args), reaching_symbols=frozenset().union(*(frozenset((sym, *index.descendant_symbols(sym))) for sym in declared_syms)), owner_qualnames_by_file={fp: frozenset(names) for fp, names in qualnames_by_file.items()})


_IDENTITY_CALLBACK_CONSUMERS = frozenset({'disconnect', 'unsubscribe', 'remove', 'discard', 'pop', 'index', 'count'})
_NON_LAMBDA_CALLBACK_KEYWORDS = frozenset({'initializer', 'target'})
_INDIRECT_ARGS_KEYWORDS = frozenset({'initargs', 'args', 'kwargs'})
_PROCESS_BOUNDARY_METHODS = frozenset({'submit', 'apply', 'apply_async', 'map', 'map_async', 'starmap', 'starmap_async'})
_PROCESS_BOUNDARY_MODULES = ('multiprocessing', 'concurrent.futures', 'threading', 'pickle', 'copyreg')
_CLOSED_METHOD_DECORATORS = frozenset({'staticmethod', 'classmethod', 'abstractmethod', 'override'})
_JIT_DECORATOR_NAMES = frozenset({'njit', 'jit', 'cfunc', 'vectorize', 'guvectorize'})


@dataclass(frozen=True)
class _CallbackAdapterArg:
    file_path: str
    ref_expr: ast.expr
    lambda_param: str
    has_default: bool
    def render(self, source: str, family_name: str) -> str:
        return f"lambda {(f'{self.lambda_param}=None' if self.has_default else self.lambda_param)}: {_slice_expr(source, self.ref_expr)}({family_name}.from_optional({self.lambda_param}))"


def _extract_partial_argument(partial_call: ast.Call, param_name: str, call_pos: int | None, partial_parent: ast.AST | None) -> ast.expr | None:
    bound_args = partial_call.args[1:]
    if any(isinstance(arg, ast.Starred) for arg in bound_args) or any(kw.arg is None for kw in partial_call.keywords):
        raise NeedsInput(f'line {partial_call.lineno} passes starred `*`/`**` arguments through `functools.partial`', NeededInput.PROOF)
    return bound_args[call_pos] if call_pos is not None and call_pos < len(bound_args) else next((kw.value for kw in partial_call.keywords if kw.arg == param_name and isinstance(partial_parent, (ast.Call, ast.keyword))), None)


def _single_param_callback_lambda_name(function: FunctionNode, param_name: str, skip_first_receiver: bool, ref_node: ast.expr, parent: ast.AST | None, grandparent: ast.AST | None, bindings: object, mod: ParsedModule) -> str | None:
    if isinstance(function, ast.AsyncFunctionDef) or function.args.vararg is not None or function.args.kwarg is not None:
        return None
    all_pos = (*function.args.posonlyargs, *function.args.args)
    if len((non_receiver := (*(all_pos[1:] if skip_first_receiver else all_pos), *function.args.kwonlyargs))) != 1 or non_receiver[0].arg != param_name:
        return None
    outer_call: ast.Call | None = None
    if isinstance(parent, ast.Call) and ref_node in parent.args:
        outer_call = parent
    elif isinstance(parent, ast.keyword) and parent.value is ref_node and isinstance(grandparent, ast.Call):
        if parent.arg in _NON_LAMBDA_CALLBACK_KEYWORDS:
            return None
        outer_call = grandparent
    if outer_call is None or any(kw.arg in _INDIRECT_ARGS_KEYWORDS for kw in outer_call.keywords):
        return None
    if isinstance(outer_call.func, ast.Attribute) and (outer_call.func.attr in _IDENTITY_CALLBACK_CONSUMERS or outer_call.func.attr in _PROCESS_BOUNDARY_METHODS):
        return None
    if (outer_witness := bindings.reference_or_builtin_witness_at(mod, outer_call.func, line=outer_call.lineno)) is not None and any(outer_witness.qualified_name == prefix or outer_witness.qualified_name.startswith(f'{prefix}.') for prefix in _PROCESS_BOUNDARY_MODULES):  # type: ignore[attr-defined]
        return None
    used_names = {node.id for node in ast.walk(ref_node) if isinstance(node, ast.Name)}
    return next((cand for cand in (param_name, f'_{param_name}', '_value') if cand not in used_names), '_callback_value')


def _has_jit_decorator(function: FunctionNode) -> bool:
    return any((isinstance((expr := (dec.func if isinstance(dec, ast.Call) else dec)), ast.Name) and expr.id in _JIT_DECORATOR_NAMES) or (isinstance(expr, ast.Attribute) and expr.attr in _JIT_DECORATOR_NAMES) for dec in function.decorator_list)


def _is_unshadowed_in_enclosing_function(node: ast.Name, target_name: str, parents: Mapping[ast.AST, ast.AST]) -> bool:
    in_function = False
    cursor: ast.AST | None = parents.get(node)
    while cursor is not None:
        match cursor:
            case ast.FunctionDef() | ast.AsyncFunctionDef():
                in_function = True
                if target_name in {arg.arg for arg in ast.walk(cursor.args) if isinstance(arg, ast.arg)} or (target_name in set(body_bound_names(cursor.body)) and not any(isinstance(stmt, ast.Global) and target_name in stmt.names for stmt in cursor.body)):
                    return False
            case ast.Lambda():
                in_function = True
                if target_name in {arg.arg for arg in ast.walk(cursor.args) if isinstance(arg, ast.arg)}:
                    return False
            case ast.ListComp(generators=gens) | ast.SetComp(generators=gens) | ast.DictComp(generators=gens) | ast.GeneratorExp(generators=gens):
                if any(isinstance(t, ast.Name) and isinstance(t.ctx, ast.Store) and t.id == target_name for gen in gens for t in ast.walk(gen.target)):
                    return False
            case ast.Module():
                break
        cursor = parents.get(cursor)
    return in_function


def _resolve_non_call_value_ref(mod: ParsedModule, node: ast.expr, node_index: ModuleNodeIndex, bindings: object, function: FunctionNode, param_name: str, call_pos: int | None, has_default: bool, *, skip_first_receiver: bool, label: str) -> tuple[ast.expr | None, _CallbackAdapterArg | None]:
    parent = node_index.parents.get(node)
    if isinstance(parent, ast.Call) and parent.args and parent.args[0] is node and (witness := bindings.reference_or_builtin_witness_at(mod, parent.func, line=parent.lineno)) is not None and witness.qualified_name == 'functools.partial':  # type: ignore[attr-defined]
        if (partial_arg := _extract_partial_argument(parent, param_name, call_pos, node_index.parents.get(parent))) is not None:
            return (partial_arg, None)
    if (lambda_param := _single_param_callback_lambda_name(function, param_name, skip_first_receiver, node, parent, node_index.parents.get(parent) if parent is not None else None, bindings, mod)) is not None:
        return (None, _CallbackAdapterArg(mod.file_path, node, lambda_param, has_default))
    raise NeedsInput(f'{mod.file_path}:{node.lineno} references `{label}` as a value; callers are not closed', NeededInput.PROOF)


def _collect_closed_call_args(snapshot: CodemodSourceSnapshot, source_path: str, enclosure: FunctionEnclosure, function: FunctionNode, param_name: str, call_pos: int | None, has_default: bool, hierarchy: _ResolvedThreadedHierarchy) -> tuple[tuple[_RewrittenCallArg, ...], tuple[_CallbackAdapterArg, ...]]:
    is_private = function.name.startswith('_')
    bindings = snapshot.module_binding_proof
    source_module = snapshot.parsed_module_for_source_path(source_path)
    raw_args: list[tuple[str, ast.expr]] = []
    callback_adapters: list[_CallbackAdapterArg] = []
    if (owner_symbol := enclosure.declaring_class_symbol(snapshot)) is None:
        NeedsInput.fail_if(enclosure.enclosing_function_chain(), f'`{function.name}` is nested inside another function; cannot prove closed callers', NeededInput.PROOF)
        NeedsInput.fail_if(function.decorator_list, f'`{function.name}` is decorated; indirect callers through its decorator are not closed', NeededInput.PROOF)
        NeedsInput.fail_if(_module_exports_name(source_module.module, function.name), f'`{function.name}` is listed in `__all__`; callers are not closed', NeededInput.PROOF)
        target_symbol = f'{source_module.module_name}.{function.name}'
        proven_call_sites = 0
        for mod in snapshot.parsed_modules:
            if function.name not in mod.source:
                continue
            node_index = mod.fact(ModuleNodeIndex)
            for node in (*(n for n in node_index.names_by_id.get(function.name, ()) if isinstance(n.ctx, ast.Load)), *node_index.attributes_by_attr.get(function.name, ())):
                if (witness := bindings.reference_or_builtin_witness_at(mod, node, line=node.lineno)) is None and mod.file_path == source_path and isinstance(node, ast.Name) and node.lineno < function.lineno and _is_unshadowed_in_enclosing_function(node, function.name, node_index.parents):
                    witness = bindings.reference_or_builtin_witness_at(mod, node, line=(mod.module.body[-1].end_lineno or function.lineno) + 1 if mod.module.body else function.lineno + 1)
                if witness is None or witness.qualified_name != target_symbol:
                    continue
                proven_call_sites += 1
                if not (isinstance((parent := node_index.parents.get(node)), ast.Call) and parent.func is node):
                    partial_arg, cb = _resolve_non_call_value_ref(mod, node, node_index, bindings, function, param_name, call_pos, has_default, skip_first_receiver=False, label=function.name)
                    if partial_arg is not None:
                        raw_args.append((mod.file_path, partial_arg))
                    elif cb is not None:
                        callback_adapters.append(cb)
                elif (arg_expr := _extract_call_argument(parent, param_name, call_pos, has_default)) is not None and (mod.file_path, arg_expr.lineno, arg_expr.col_offset) not in hierarchy.passthrough_super_args:
                    raw_args.append((mod.file_path, arg_expr))
        NeedsInput.fail_if(proven_call_sites == 0 or (not is_private and not raw_args and not callback_adapters), f'function `{function.name}` has no scanned callers; cannot prove callers are closed', NeededInput.PROOF)
        return (_classify_call_args_batched(raw_args), tuple(callback_adapters))
    if any(not ((isinstance(dec, ast.Name) and dec.id in _CLOSED_METHOD_DECORATORS) or (isinstance(dec, ast.Attribute) and dec.attr in _CLOSED_METHOD_DECORATORS)) for dec in function.decorator_list):
        raise NeedsInput(f'`{owner_symbol}.{function.name}` carries a decorator whose indirect callers are not closed', NeededInput.PROOF)
    classes = snapshot.compact_class_index.classes_by_symbol
    reaching_symbols = hierarchy.reaching_symbols
    owner_qualname = classes[owner_symbol].qualname
    reaching_files = frozenset((source_path, *(classes[sym].file_path for sym in reaching_symbols if sym in classes)))
    definite_hits: list[tuple[ParsedModule, ast.Attribute, ast.Call | None]] = []
    deferred_checks: list[tuple[ParsedModule, ast.Attribute, ast.Call | None, ReceiverSpan]] = []
    for mod in snapshot.parsed_modules:
        if function.name not in mod.source or not (attr_nodes := (node_index := mod.fact(ModuleNodeIndex)).attributes_by_attr.get(function.name, ())):
            continue
        reaching_class_ranges = [(cls_node.lineno, cls_node.end_lineno or cls_node.lineno) for _cls_idx, cls_node in mod.syntax_index.indexed_nodes_of_type(ast.ClassDef) if f'{mod.module_name}.{cls_node.name}' in reaching_symbols] if mod.file_path in reaching_files else []
        local_owner_qualnames = hierarchy.owner_qualnames_by_file.get(mod.file_path, frozenset())
        for node in attr_nodes:
            parent = node_index.parents.get(node)
            parent_call = parent if isinstance(parent, ast.Call) and parent.func is node else None
            if ((isinstance(node.value, ast.Name) and node.value.id in ('self', 'cls')) or (isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name) and node.value.func.id == 'super')) and any(lo <= node.lineno <= hi for lo, hi in reaching_class_ranges):
                definite_hits.append((mod, node, parent_call))
            elif isinstance(node.value, ast.Name) and node.value.id in local_owner_qualnames:
                definite_hits.append((mod, node, parent_call))
            elif (witness := bindings.reference_or_builtin_witness_at(mod, node.value, line=node.lineno)) is not None and witness.qualified_name in reaching_symbols:
                definite_hits.append((mod, node, parent_call))
            else:
                deferred_checks.append((mod, node, parent_call, ReceiverSpan.of(mod.file_path, node.value)))
    for mod, node, parent_call in definite_hits:
        if parent_call is None:
            _resolve_non_call_value_ref(mod, node, mod.fact(ModuleNodeIndex), bindings, function, param_name, call_pos, has_default, skip_first_receiver=True, label=f'.{function.name}')
    receiver_proof = MethodOwnerReceiverProof(snapshot.compact_class_index, snapshot.declared_receiver_typing, reaching_symbols)
    unresolved_checks = [item for item in deferred_checks if receiver_proof.declared_verdict(item[0], item[1].value, method_name=function.name) is not False]
    inferred_receivers = snapshot.type_checker.receiver_types(tuple(dict.fromkeys(span for _, _, _, span in unresolved_checks))) if unresolved_checks else {}
    all_hits = [*definite_hits, *((mod, node, parent_call) for mod, node, parent_call, span in unresolved_checks if receiver_proof.reaches(inferred_receivers.get(span), mod, node.value, method_name=function.name, line=node.lineno))]
    for mod, node, parent_call in all_hits:
        if parent_call is None:
            partial_arg, cb = _resolve_non_call_value_ref(mod, node, mod.fact(ModuleNodeIndex), bindings, function, param_name, call_pos, has_default, skip_first_receiver=True, label=f'.{function.name}')
            if partial_arg is not None:
                raw_args.append((mod.file_path, partial_arg))
            elif cb is not None:
                callback_adapters.append(cb)
        elif (arg_expr := _extract_call_argument(parent_call, param_name, call_pos, has_default)) is not None and (mod.file_path, arg_expr.lineno, arg_expr.col_offset) not in hierarchy.passthrough_super_args:
            raw_args.append((mod.file_path, arg_expr))
    NeedsInput.fail_if(not all_hits or (not is_private and not raw_args and not callback_adapters), f'method `{owner_qualname}.{function.name}` has no scanned callers; cannot prove callers are closed', NeededInput.PROOF)
    return (_classify_call_args_batched(raw_args), tuple(callback_adapters))


_PLACEHOLDER_PRESENCE_DOCSTRING_RE = re.compile('^Presence family for .+ in .+\\.?$', re.IGNORECASE)


def _existing_shared_presence_hint(snapshot: CodemodSourceSnapshot) -> str:
    return next((f' (existing `{indexed.qualname}` at `{indexed.file_path}:{indexed.line}`)' for indexed in snapshot.compact_class_index.classes_by_symbol.values() if indexed.qualname.rsplit('.', 1)[-1] == 'OptionalPresence'), '')


NewNominalFamilySpecMixin = declare_record('NewNominalFamilySpecMixin', [('family_name', 'str', codemod_payload_field(RequiredStringPayloadValueCodec())), ('family_docstring', 'str', codemod_payload_field(RequiredStringPayloadValueCodec()))], kw_only=True)
NewNominalFamilyMethodSpecMixin = declare_record('NewNominalFamilyMethodSpecMixin', [('method_name', 'str', codemod_payload_field(RequiredStringPayloadValueCodec())), ('method_docstring', 'str | None', codemod_payload_field(OptionalStringPayloadValueCodec(), default=None))], _bases=(NewNominalFamilySpecMixin,), kw_only=True)


def _dedup_by_loc(items: Sequence[object], key_fn: Callable[[object], tuple[str, int, int]]) -> tuple[object, ...]:
    seen: set[tuple[str, int, int]] = set()
    out: list[object] = []
    for item in items:
        if (key := key_fn(item)) not in seen:
            seen.add(key)
            out.append(item)
    return tuple(out)


@dataclass(frozen=True, kw_only=True)
class ThreadedAbsenceProof(NewNominalFamilySpecMixin):
    source_path: str
    function: FunctionNode
    param_arg: ast.arg
    param_annotation: ast.expr
    inner_type: ast.expr
    site: ThreadedAbsenceBranchSite
    method_specs: tuple[_FamilyMethodSpec, ...]
    call_args: tuple[_RewrittenCallArg, ...]
    callback_adapters: tuple[_CallbackAdapterArg, ...]
    passive_overrides: tuple[_ParamSignatureRewriteMixin, ...]
    insert_before_stmt: ast.stmt
    @classmethod
    def proved(cls, snapshot: CodemodSourceSnapshot, target: SourceRewriteTarget, parameter_name: str, probe_line: int, family_name: str, family_docstring: str, method_name: str, method_docstring: str | None=None) -> ThreadedAbsenceProof:
        for label, ident in (('family_name', family_name), ('method_name', method_name)):
            NeedsInput.fail_if(not ident.isidentifier() or keyword_module.iskeyword(ident) or (ident.startswith('__') and ident.endswith('__')), f'`{ident}` is not a valid non-dunder {label}', NeededInput.OWNER_PICK)
            NeedsInput.fail_if(has_numbered_declaration_suffix(ident), f'`{ident}` uses a numbered suffix for `{label}`; choose a domain concept name or reuse an existing presence family', NeededInput.OWNER_PICK)
        if _PLACEHOLDER_PRESENCE_DOCSTRING_RE.match(family_docstring.strip()):
            raise NeedsInput(f'placeholder docstring `{family_docstring.strip()}` restates the parameter; state the domain concept this family models', NeededInput.OWNER_PICK)
        source_path, enclosure, function = TypeTestDispatchProof.locate_function(snapshot, target, test_line=probe_line)
        NeedsInput.fail_if(function.name.startswith('__') and function.name.endswith('__'), f'`{function.name}` is a dunder method whose signature is fixed by Python', NeededInput.PROOF)
        if _has_jit_decorator(function):
            raise NeedsInput(f'`{function.name}` is a JIT-compiled kernel (`@njit`/`@jit`) that cannot accept a Presence family', NeededInput.SOURCE_CHANGE)
        param_arg, param_ann, call_pos, default_expr = _locate_parameter(function, parameter_name, skip_first_receiver=enclosure.class_receiver_symbol(snapshot) is not None)
        if default_expr is not None and not _is_none_const(default_expr):
            raise NeedsInput(f'parameter `{parameter_name}` has non-None default `{ast.unparse(default_expr)}`', NeededInput.SOURCE_CHANGE)
        if (inner_type := _strip_none_from_annotation(param_ann)) is None:
            raise NeedsInput(f'annotation `{ast.unparse(param_ann)}` on `{parameter_name}` is not a `T | None` union', NeededInput.PROOF)
        used_method_names: set[str] = {'from_optional'}
        forwarded_callee = _resolve_forwarded_probing_callee(snapshot, source_path, enclosure, function, parameter_name, inner_type) if find_threaded_absence_site(function, parameter_name, probe_line) is None else None
        if forwarded_callee is not None:
            primary_specs = _method_specs_for_branches(file_path=source_path, function=forwarded_callee.function, enclosure=forwarded_callee.enclosure, param_name=forwarded_callee.param_name, param_annotations=(forwarded_callee.param_ann,), default_exprs=(forwarded_callee.default_expr,) if forwarded_callee.default_expr is not None else (), base_method_name=method_name, primary_docstring=method_docstring, branches=forwarded_callee.branches, used_method_names=used_method_names)
        else:
            primary_branches = _prove_pushed_branches(source_path, enclosure, function, parameter_name, probe_line)
            primary_specs = _method_specs_for_branches(file_path=source_path, function=function, enclosure=enclosure, param_name=parameter_name, param_annotations=(param_ann,), default_exprs=(default_expr,) if default_expr is not None else (), base_method_name=method_name, primary_docstring=method_docstring, branches=primary_branches, used_method_names=used_method_names)
        source_module = snapshot.parsed_module_for_source_path(source_path)
        existing_top = _module_top_level_bound_names(source_module.module)
        for new_name in (family_name, f'Absent{family_name}', f'Held{family_name}'):
            NeedsInput.fail_if(new_name in existing_top, f'`{new_name}` is already bound in {source_path}', NeededInput.OWNER_PICK)
        hierarchy = _resolve_threaded_hierarchy(snapshot, source_path, enclosure, function, parameter_name, inner_type, method_name, used_method_names, call_pos, forwarded_callee=forwarded_callee)
        if forwarded_callee is not None:
            raw_ch = _resolve_threaded_hierarchy(snapshot, source_path, forwarded_callee.enclosure, forwarded_callee.function, forwarded_callee.param_name, inner_type, method_name, used_method_names, forwarded_callee.call_pos)
            callee_hierarchy = _ResolvedThreadedHierarchy(family_anchor_line=raw_ch.family_anchor_line, passive_overrides=raw_ch.passive_overrides, branching_overrides=raw_ch.branching_overrides, passthrough_super_args=raw_ch.passthrough_super_args | forwarded_callee.origin_arg_locs | hierarchy.passthrough_super_args, reaching_symbols=raw_ch.reaching_symbols, owner_qualnames_by_file=raw_ch.owner_qualnames_by_file)
            anchor_line = min(hierarchy.family_anchor_line, callee_hierarchy.family_anchor_line)
            all_passive_overrides = (_ParamSignatureRewriteMixin(file_path=source_path, param_annotations=(param_ann,), default_exprs=(default_expr,) if default_expr is not None else ()), *hierarchy.passive_overrides, *callee_hierarchy.passive_overrides)
            all_branching_overrides = (*hierarchy.branching_overrides, *callee_hierarchy.branching_overrides)
            origin_args, origin_cbs = _collect_closed_call_args(snapshot, source_path, enclosure, function, parameter_name, call_pos, default_expr is not None, hierarchy)
            callee_args, callee_cbs = _collect_closed_call_args(snapshot, source_path, forwarded_callee.enclosure, forwarded_callee.function, forwarded_callee.param_name, forwarded_callee.call_pos, forwarded_callee.default_expr is not None, callee_hierarchy)
            call_args: tuple[_RewrittenCallArg, ...] = _dedup_by_loc((*origin_args, *callee_args), lambda i: (i.file_path, i.arg_expr.lineno, i.arg_expr.col_offset))  # type: ignore[assignment,attr-defined]
            callback_adapters: tuple[_CallbackAdapterArg, ...] = _dedup_by_loc((*origin_cbs, *callee_cbs), lambda c: (c.file_path, c.ref_expr.lineno, c.ref_expr.col_offset))  # type: ignore[assignment,attr-defined]
        else:
            anchor_line = hierarchy.family_anchor_line
            all_passive_overrides = hierarchy.passive_overrides
            all_branching_overrides = hierarchy.branching_overrides
            call_args, callback_adapters = _collect_closed_call_args(snapshot, source_path, enclosure, function, parameter_name, call_pos, default_expr is not None, hierarchy)
        NeedsInput.fail_if(bool(call_args) and all(item.is_always_held for item in call_args) and not callback_adapters and default_expr is None, f'every caller of `{function.name}` passes a non-None value for `{parameter_name}`; narrow `{parameter_name}` to non-optional and delete the dead `is None` branch instead of minting an `Absent`/`Held` family', NeededInput.SOURCE_CHANGE)
        single_branch = forwarded_callee is None and len(primary_specs) == 1 and not all_passive_overrides and not all_branching_overrides
        if single_branch and (len(call_args) + len(callback_adapters) <= 1 or (not callback_adapters and all(item.file_path == source_path for item in call_args) and len(call_args) <= 2)):
            raise NeedsInput(f'`{function.name}` is a single-probe function with at most {len(call_args) + len(callback_adapters)} local call site(s) on `{parameter_name}` — minting a 3-class `Absent`/`Held` family would violate Pattern 84 (`single_site_family`); split into two non-optional entrypoints, narrow `{parameter_name}`, or declare the default on the owning request/config class{_existing_shared_presence_hint(snapshot)} instead', NeededInput.SOURCE_CHANGE)
        for spec in (*primary_specs, *all_branching_overrides):
            if len(spec.captured_args) > MAX_DISPATCH_CAPTURED_ARGS:
                raise NeedsInput(f"pushing `{spec.function.name}` onto `{family_name}` would synthesize a {len(spec.captured_args)}-parameter trampoline ({', '.join(arg.param_name for arg in spec.captured_args)}; limit {MAX_DISPATCH_CAPTURED_ARGS}); split the consumer or move the owning state first", NeededInput.SOURCE_CHANGE)
        if single_branch and (any(item.uses_from_optional for item in call_args) or bool(callback_adapters)) and not any(not item.uses_from_optional for item in call_args):
            raise NeedsInput(f'every caller of `{function.name}` passes a dynamic `T | None` for `{parameter_name}` requiring `from_optional`, so minting a per-site 3-class `*Presence` family only relocates `is None` without removing any absence test (AGENT-6); type the upstream producer or reuse `OptionalPresence[T]`{_existing_shared_presence_hint(snapshot)} instead', NeededInput.SOURCE_CHANGE)
        NeedsInput.fail_if((insert_before := _top_level_enclosing_stmt(source_module.module, anchor_line)) is None, f'cannot locate top-level declaration enclosing `{function.name}`', NeededInput.PROOF)
        import_graph = snapshot.module_import_graph
        external_imports_needed = [
            *((item.file_path, item.needed_symbols(family_name)) for item in call_args if item.file_path != source_path),
            *((adapter.file_path, (family_name,)) for adapter in callback_adapters if adapter.file_path != source_path),
            *((override.file_path, override.needed_family_names(family_name)) for override in all_passive_overrides if override.file_path != source_path),
        ]
        for ext_file, sym_names in external_imports_needed:
            ext_bound = _module_top_level_bound_names(snapshot.parsed_module_for_source_path(ext_file).module)
            for sym_name in sym_names:
                NeedsInput.fail_if(sym_name in ext_bound, f'`{sym_name}` is already bound in {ext_file}', NeededInput.OWNER_PICK)
                try:
                    import_graph.required_import_source(importing_file_path=ext_file, imported_file_path=source_path, imported_name=sym_name)
                except ValueError as error:
                    raise NeedsInput(str(error), NeededInput.SOURCE_CHANGE) from error
        all_method_specs = (*primary_specs, *all_branching_overrides)
        geoms: dict[str, SourceTextGeometry] = {}
        def _geom(fp: str) -> SourceTextGeometry: return geoms.setdefault(fp, SourceTextGeometry(snapshot.sources_by_file_path[fp]))
        spans_by_file: dict[str, list[tuple[int, int, str]]] = {}
        source_geom = _geom(source_path)
        for spec in all_method_specs:
            spans_by_file.setdefault(source_path, []).append((*spec.site.replaced_offsets(source_geom), f'absence branch in `{spec.function.name}`'))
            spans_by_file[source_path].extend((*source_geom.required_node_offsets(ann), f'parameter annotation in `{spec.function.name}`') for ann in spec.param_annotations)
            spans_by_file[source_path].extend((*source_geom.required_node_offsets(expr), f'parameter default in `{spec.function.name}`') for expr in spec.default_exprs)
        for item in call_args:
            spans_by_file.setdefault(item.file_path, []).append((*_geom(item.file_path).required_node_offsets(item.arg_expr), f'caller argument at line {item.arg_expr.lineno}'))
        for adapter in callback_adapters:
            spans_by_file.setdefault(adapter.file_path, []).append((*_geom(adapter.file_path).required_node_offsets(adapter.ref_expr), f'callback reference at line {adapter.ref_expr.lineno}'))
        for checked_file, file_spans in spans_by_file.items():
            ordered_spans = sorted(file_spans, key=lambda span: (span[0], span[1]))
            for prev_span, next_span in zip(ordered_spans, ordered_spans[1:]):
                if prev_span[1] > next_span[0]:
                    raise NeedsInput(f'overlapping threaded-absence rewrite spans ({prev_span[2]} and {next_span[2]}) in {checked_file}', NeededInput.OPERATION)
        return cls(source_path=source_path, function=function, param_arg=param_arg, param_annotation=param_ann, inner_type=inner_type, site=primary_specs[0].site, family_name=family_name, family_docstring=family_docstring, method_specs=all_method_specs, call_args=call_args, callback_adapters=callback_adapters, passive_overrides=all_passive_overrides, insert_before_stmt=insert_before)
    def rationale(self) -> str:
        return f'Replace threaded optional parameter `{self.param_arg.arg}` in `{self.function.name}` with `{self.family_name}` (`Absent{self.family_name}` / `Held{self.family_name}`).'
    def _render_family_classes(self, source_module: ParsedModule, source_module_future_ann: bool, rendered_specs: Sequence[tuple[_FamilyMethodSpec, ResolvedMethodAnnotations]]) -> tuple[str, bool]:
        def format_annotation(ann_expr: ast.expr) -> str:
            rendered = ast.unparse(ann_expr)
            if source_module_future_ann:
                return rendered
            insertion_line = self.insert_before_stmt.lineno
            return repr(rendered) if any(isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id not in builtins.__dict__ and not _is_bound_before_line(source_module.module, n.id, insertion_line) for n in ast.walk(ann_expr)) else rendered
        needs_abstractmethod = any(not spec.absent_is_noop for spec, _ in rendered_specs)
        needs_from_optional = any(item.uses_from_optional for item in self.call_args) or bool(self.callback_adapters)
        base_lines = [f'class {self.family_name}(ABC):', f'    """{self.family_docstring}"""']
        absent_lines = ['', '', '@dataclass(frozen=True)', f'class Absent{self.family_name}({self.family_name}):', f'    """Absent `{self.family_name}` carrying no value."""']
        held_lines = ['', '', '@dataclass(frozen=True)', f'class Held{self.family_name}({self.family_name}):', f'    """Held `{self.family_name}` carrying its present value."""', '', f'    value: {format_annotation(self.inner_type)}']
        for spec, resolved in rendered_specs:
            params = tuple(arg.param_name for arg in spec.captured_args)
            base_lines.append('')
            if spec.absent_is_noop:
                base_body: tuple[ast.stmt, ...] = (ast.Pass(),)
            else:
                base_lines.append('    @abstractmethod')
                base_body = (ast.Expr(value=ast.Constant(value=...)),)
                absent_lines.append('')
                absent_lines.extend(f'    {line}' if line else '' for line in _render_method(InstanceDispatchKind(), spec.method_name, params, spec.absent_body, is_async=spec.is_async, docstring=None, param_annotations=resolved.param_map, return_annotation=resolved.return_annotation).splitlines())
            base_lines.extend(f'    {line}' if line else '' for line in _render_method(InstanceDispatchKind(), spec.method_name, params, base_body, is_async=spec.is_async, docstring=spec.method_docstring, param_annotations=resolved.param_map, return_annotation=resolved.return_annotation).splitlines())
            held_lines.append('')
            held_lines.extend(f'    {line}' if line else '' for line in _render_method(InstanceDispatchKind(), spec.method_name, params, spec.held_body or (ast.Pass(),), is_async=spec.is_async, docstring=None, param_annotations=resolved.param_map, return_annotation=resolved.return_annotation).splitlines())
        if needs_from_optional:
            base_lines.extend(['', '    @classmethod', f'    def from_optional(cls, value: {format_annotation(self.param_annotation)}) -> {(self.family_name if source_module_future_ann else repr(self.family_name))}:', f'        return Absent{self.family_name}() if value is None else Held{self.family_name}(value)'])
        return ('\n'.join((*base_lines, *absent_lines, *held_lines)) + '\n\n\n', needs_abstractmethod)
    def edits(self, snapshot: CodemodSourceSnapshot, rationale: str) -> tuple[NominalSourceEdit, ...]:
        source_module = snapshot.parsed_module_for_source_path(self.source_path)
        geoms: dict[str, SourceTextGeometry] = {}
        def _geom(fp: str) -> SourceTextGeometry: return geoms.setdefault(fp, SourceTextGeometry(snapshot.sources_by_file_path[fp]))
        source_geometry = _geom(self.source_path)
        family_block, needs_abstractmethod = self._render_family_classes(source_module, _has_future_annotations(source_module.module), tuple((spec, ResolvedMethodAnnotations.for_push(snapshot, source_module, spec.probe_line, spec.enclosure, spec.function, spec.outer_receiver_aliases, spec.captured_args, (), propagates_function_return_type=spec.site.propagates_function_return_type, is_void_method=spec.site.is_void_method, insertion_line=self.insert_before_stmt.lineno, rationale=rationale)) for spec in self.method_specs))
        replacements_by_file: dict[str, list[SourceTextSpanReplacement]] = {}
        ins_node = self.insert_before_stmt.decorator_list[0] if isinstance(self.insert_before_stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and self.insert_before_stmt.decorator_list else self.insert_before_stmt
        ins_line_start = source_geometry.source.rfind('\n', 0, source_geometry.required_node_offsets(ins_node)[0]) + 1
        replacements_by_file.setdefault(self.source_path, []).append(SourceTextSpanReplacement.from_offsets(ins_line_start, ins_line_start, replacement_source=family_block))
        for spec in self.method_specs:
            replacements_by_file[self.source_path].extend(spec.span_replacements(source_geometry, self.family_name))
            raw_call = f"{spec.param_name}.{spec.method_name}({', '.join(arg.call_expr for arg in spec.captured_args)})"
            call_expr = f'await {raw_call}' if spec.is_async else raw_call
            rep_start, rep_end = spec.site.replaced_offsets(source_geometry)
            if not (line_indent := source_geometry.source[source_geometry.source.rfind('\n', 0, rep_start) + 1:rep_start]).isspace():
                line_indent = ''
            replacements_by_file[self.source_path].append(SourceTextSpanReplacement.from_offsets(rep_start, rep_end, replacement_source=spec.site.render_call_replacement(call_expr, line_indent)))
        needed_caller_imports: dict[tuple[str, str], ModuleImportMutation] = {}
        import_graph = snapshot.module_import_graph
        def _need_imports(fp: str, sym_names: Sequence[str]) -> None:
            if fp == self.source_path:
                return
            for sym_name in sym_names:
                if (key := (fp, sym_name)) not in needed_caller_imports:
                    needed_caller_imports[key] = ModuleImportMutation.from_source(file_path=fp, import_source=import_graph.required_import_source(importing_file_path=fp, imported_file_path=self.source_path, imported_name=sym_name), rationale=rationale)
        for item in self.call_args:
            g = _geom(item.file_path)
            replacements_by_file.setdefault(item.file_path, []).append(SourceTextSpanReplacement.from_offsets(*g.required_node_offsets(item.arg_expr), replacement_source=item.render(g.source, self.family_name)))
            _need_imports(item.file_path, item.needed_symbols(self.family_name))
        for adapter in self.callback_adapters:
            g = _geom(adapter.file_path)
            replacements_by_file.setdefault(adapter.file_path, []).append(SourceTextSpanReplacement.from_offsets(*g.required_node_offsets(adapter.ref_expr), replacement_source=adapter.render(g.source, self.family_name)))
            _need_imports(adapter.file_path, (self.family_name,))
        for override in self.passive_overrides:
            replacements_by_file.setdefault(override.file_path, []).extend(override.span_replacements(_geom(override.file_path), self.family_name))
            _need_imports(override.file_path, override.needed_family_names(self.family_name))
        all_edits: list[NominalSourceEdit] = []
        bound_in_source = _module_top_level_bound_names(source_module.module)
        if (abc_needed := [name for name in (('ABC', 'abstractmethod') if needs_abstractmethod else ('ABC',)) if name not in bound_in_source]):
            all_edits.append(ModuleImportMutation.from_source(file_path=self.source_path, import_source=f"from abc import {', '.join(abc_needed)}", rationale=rationale))
        if 'dataclass' not in bound_in_source:
            all_edits.append(ModuleImportMutation.from_source(file_path=self.source_path, import_source='from dataclasses import dataclass', rationale=rationale))
        all_edits.extend(needed_caller_imports.values())
        all_edits.extend(_geom(fp).nominal_edit(file_path=fp, replacements=tuple(sorted(reps, key=lambda r: (r.start_offset, r.end_offset))), rationale=rationale) for fp, reps in replacements_by_file.items())
        return tuple(all_edits)


NewNominalFamilyOperationABC = declare_record('NewNominalFamilyOperationABC', _bases=(RepositorySourceReprovedOperation, NewNominalFamilyMethodSpecMixin), kw_only=True)


@dataclass(frozen=True, kw_only=True)
class ThreadedAbsenceToFamilyOperation(NewNominalFamilyOperationABC):
    parameter_name: str
    probe_line: int
    def __post_init__(self) -> None:
        if self.probe_line < 1:
            raise ValueError('probe_line must be a positive line number')
        for label, value in (('parameter_name', self.parameter_name), ('family_name', self.family_name), ('method_name', self.method_name)):
            if not value.isidentifier() or keyword_module.iskeyword(value):
                raise ValueError(f'{label} must be a Python identifier')
    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[NominalSourceEdit, ...]:
        proof = ThreadedAbsenceProof.proved(snapshot, self.target, self.parameter_name, self.probe_line, self.family_name, self.family_docstring, self.method_name, self.method_docstring)
        return proof.edits(snapshot, self.rationale_text(proof.rationale()))


__all__ = ('ThreadedAbsenceBranchSite', 'ThreadedAbsenceFindingRecipeSynthesizer', 'ThreadedAbsenceProof', 'ThreadedAbsenceToFamilyOperation', 'find_threaded_absence_site')
