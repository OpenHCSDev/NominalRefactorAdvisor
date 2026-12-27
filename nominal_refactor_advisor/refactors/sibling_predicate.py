from __future__ import annotations
from typing import Any
from nominal_refactor_advisor.ast_projection import ExpressionReference, iter_ast_non_nested
import ast
import builtins
import keyword
import re
from collections import defaultdict
from collections.abc import Iterator, Iterable
from dataclasses import dataclass
from nominal_refactor_advisor.ast_field_decoders import declared_annotations
from nominal_refactor_advisor.class_index import CompactModuleClassProjection
from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_source_edits import NominalSourceEdit, SourceInsertion
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.refactors.converter_chain import MultilineAstSpanEdit, coalesce_multiline_span_edits
from nominal_refactor_advisor.refactors.enum_switch_push import _collect_bound_names_in_stmts
from nominal_refactor_advisor.refactors.sibling_override_block import MethodBindingKind, _StaticMethodBinding, _method_binding_kind
from nominal_refactor_advisor.relocation_observations import function_nodes
from nominal_refactor_advisor.source_geometry import SourceByteSpan
_BUILTIN_NAMES: frozenset[str] = frozenset(dir(builtins))
_IDENT_WORDS_RE = re.compile('[a-zA-Z][a-zA-Z0-9]*')
_MIN_BOOLOP_EXPR_NODES = 8
_MIN_COMPARE_EXPR_NODES = 7
_QUANTIFIER_BUILTINS = frozenset({'all', 'any'})
_PREDICATE_NAME_STOPWORDS: frozenset[str] = frozenset((kw.lower() for kw in keyword.kwlist)) | frozenset({'self', 'cls'}) | _QUANTIFIER_BUILTINS
_SKIP_DECORATOR_NAMES = frozenset({'overload', 'boundary_decoder'})

def _is_dunder(name: str) -> bool: return name.startswith('__') and name.endswith('__')

def _terminal_name(expr: ast.expr) -> str: return ExpressionReference.decoded(expr).terminal_name or ''

def _name_only(node: ast.AST) -> str: return node.id if isinstance(node, ast.Name) else ''
def _is_bool_literal(node: ast.AST) -> bool: return isinstance(node, ast.Constant) and (node.value is True or node.value is False)
def _is_none_literal(node: ast.AST) -> bool: return isinstance(node, ast.Constant) and node.value is None
def _has_skipped_decorator(node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool: return any((_terminal_name(decorator.func if isinstance(decorator, ast.Call) else decorator) in _SKIP_DECORATOR_NAMES for decorator in node.decorator_list))
def _expr_node_count(expr: ast.expr) -> int: return sum(not isinstance(n, ast.expr_context) for n in ast.walk(expr))
def _contains_none_identity_compare(expr: ast.Compare) -> bool: return any((isinstance(op, (ast.Is, ast.IsNot)) and _is_none_literal(comp) for op, comp in zip(expr.ops, expr.comparators, strict=True)))
def _is_trivial_guard_term(node: ast.AST) -> bool:
    match node:
        case ast.Name() | ast.Attribute(): return True
        case ast.UnaryOp(op=ast.Not(), operand=opnd): return _is_trivial_guard_term(opnd)
        case ast.Compare(): return _contains_none_identity_compare(node)
        case ast.Call(func=ast.Name(id='isinstance')): return True
    return False
def _strip_outer_not(expr: ast.expr) -> ast.expr:
    while isinstance(expr, ast.UnaryOp) and isinstance(expr.op, ast.Not): expr = expr.operand
    return expr

def _extract_set_literal_elts(expr: ast.expr) -> tuple[ast.expr, ...] | None:
    if isinstance(expr, ast.Set) and expr.elts:
        return tuple(expr.elts)
    if (
        isinstance(expr, ast.Call)
        and isinstance(expr.func, ast.Name)
        and expr.func.id in {'set', 'frozenset'}
        and len(expr.args) == 1
        and not expr.keywords
        and isinstance(expr.args[0], (ast.Tuple, ast.List, ast.Set))
        and expr.args[0].elts
    ):
        return tuple(expr.args[0].elts)
    return None

def _canonical_uniform_membership_key(expr: ast.AST) -> str | None:
    if isinstance(expr, ast.Compare) and len(expr.ops) == 1 and len(expr.comparators) == 1:
        op, left, right = expr.ops[0], expr.left, expr.comparators[0]
        if isinstance(op, (ast.Eq, ast.LtE)) and (l_elts := _extract_set_literal_elts(left)) and (r_elts := _extract_set_literal_elts(right)):
            if len(l_elts) >= 2 and len(r_elts) == 1:
                items = sorted(ast.unparse(e) for e in l_elts)
                return f'_all_eq({ast.unparse(r_elts[0])}; {", ".join(items)})'
            if isinstance(op, ast.Eq) and len(r_elts) >= 2 and len(l_elts) == 1:
                items = sorted(ast.unparse(e) for e in r_elts)
                return f'_all_eq({ast.unparse(l_elts[0])}; {", ".join(items)})'
    if isinstance(expr, ast.BoolOp) and isinstance(expr.op, ast.And) and len(expr.values) >= 2:
        pairs: list[tuple[str, str]] = []
        for term in expr.values:
            if not (isinstance(term, ast.Compare) and len(term.ops) == 1 and isinstance(term.ops[0], (ast.Eq, ast.Is)) and len(term.comparators) == 1):
                return None
            pairs.append((ast.unparse(term.left), ast.unparse(term.comparators[0])))
        for target in {pairs[0][0], pairs[0][1]}:
            subjects: list[str] = []
            for lhs, rhs in pairs:
                if rhs == target: subjects.append(lhs)
                elif lhs == target: subjects.append(rhs)
                else: break
            else:
                return f'_all_eq({target}; {", ".join(sorted(subjects))})'
    return None

def _is_nontrivial_predicate(node: ast.AST) -> bool:
    if _canonical_uniform_membership_key(node) is not None: return True
    if isinstance(node, ast.Call): return isinstance(node.func, ast.Name) and node.func.id in _QUANTIFIER_BUILTINS and len(node.args) == 1 and isinstance(node.args[0], (ast.GeneratorExp, ast.ListComp, ast.SetComp))
    if isinstance(node, ast.BoolOp): return len(node.values) >= 2 and _expr_node_count(node) >= _MIN_BOOLOP_EXPR_NODES and any(not _is_trivial_guard_term(v) for v in node.values)
    return not _contains_none_identity_compare(node) and (len(node.ops) >= 2 or _expr_node_count(node) >= _MIN_COMPARE_EXPR_NODES) if isinstance(node, ast.Compare) else False

def _normalize_predicate_key(expr: ast.expr) -> str:
    scopes: list[dict[str, str]] = []
    counter = 0
    def bind_target(node: ast.expr, mapping: dict[str, str]) -> ast.expr:
        nonlocal counter
        if isinstance(node, ast.Name):
            rep = f'_v{counter}'
            counter += 1
            mapping[node.id] = rep
            return ast.Name(id=rep, ctx=node.ctx)
        return ast.Tuple(elts=[bind_target(e, mapping) for e in node.elts], ctx=node.ctx) if isinstance(node, ast.Tuple) else node
    def rewrite(node: ast.AST) -> ast.AST:
        if isinstance(node, (ast.GeneratorExp, ast.ListComp, ast.SetComp)):
            mapping: dict[str, str] = {}
            new_gens: list[ast.comprehension] = []
            for gen in node.generators:
                iter_node = rewrite(gen.iter)
                scopes.append(mapping)
                new_target = bind_target(gen.target, mapping)
                new_ifs = [rewrite(c) for c in gen.ifs]
                scopes.pop()
                new_gens.append(ast.comprehension(target=new_target, iter=iter_node, ifs=new_ifs, is_async=gen.is_async))
            scopes.append(mapping)
            elt = rewrite(node.elt)
            scopes.pop()
            return type(node)(elt=elt, generators=new_gens)
        if isinstance(node, ast.Name): return next((ast.Name(id=s[node.id], ctx=node.ctx) for s in reversed(scopes) if node.id in s), node)
        for field_name, val in ast.iter_fields(node):
            if isinstance(val, list): setattr(node, field_name, [rewrite(v) if isinstance(v, ast.AST) else v for v in val])
            elif isinstance(val, ast.AST): setattr(node, field_name, rewrite(val))
        return node
    rewritten = rewrite(ast.parse(ast.unparse(expr), mode='eval').body)
    if (uniform := _canonical_uniform_membership_key(rewritten)) is not None:
        return uniform
    return ast.unparse(rewritten)

def _iter_method_predicates(method: ast.FunctionDef | ast.AsyncFunctionDef) -> Iterator[tuple[int, str, str]]:
    for node in function_nodes(method):
        if isinstance(node, (ast.If, ast.IfExp, ast.While, ast.Assert)) and _is_nontrivial_predicate((cand := _strip_outer_not(node.test))):
            yield (node.lineno, _normalize_predicate_key(cand), ast.unparse(cand))
        elif isinstance(node, ast.Return) and node.value is not None and _is_nontrivial_predicate((cand := _strip_outer_not(node.value))):
            yield (node.lineno, _normalize_predicate_key(cand), ast.unparse(cand))

def class_body_collector_visit(root: ast.AST, *, _f_coll_classes: list[tuple[str, list[ast.FunctionDef | ast.AsyncFunctionDef]]], _f_coll_class_bases: dict[str, tuple[str, ...]]) -> None:
    prefix: list[str] = []
    def walk(node: ast.AST) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)): return
        if isinstance(node, ast.ClassDef):
            prefix.append(node.name)
            qn = '.'.join(prefix)
            _f_coll_class_bases[qn] = tuple(ast.unparse(base).rsplit('.', 1)[-1] for base in node.bases)
            _f_coll_classes.append((qn, [s for s in node.body if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef)) and not _is_dunder(s.name) and not _has_skipped_decorator(s)]))
            for s in node.body: walk(s)
            prefix.pop()
            return
        for child in ast.iter_child_nodes(node): walk(child)
    walk(root)

_UNSAFE_EXPR_REASONS: dict[type[ast.AST], str] = {ast.NamedExpr: 'contains walrus assignment (`:=`)', ast.Yield: 'contains `yield`', ast.YieldFrom: 'contains `yield from`', ast.Await: 'contains `await`', ast.Lambda: 'contains nested `lambda`'}

def _free_vars(expr: ast.AST) -> tuple[str, ...]:
    bound_scopes: list[set[str]] = []
    free_names: list[str] = []
    seen: set[str] = set()
    def walk(node: ast.AST) -> None:
        if isinstance(node, (ast.GeneratorExp, ast.ListComp, ast.SetComp, ast.DictComp)):
            scope: set[str] = set()
            bound_scopes.append(scope)
            try:
                for gen in node.generators:
                    walk(gen.iter)
                    scope.update(n.id for n in ast.walk(gen.target) if isinstance(n, ast.Name))
                    for cond in gen.ifs: walk(cond)
                if isinstance(node, ast.DictComp): walk(node.key); walk(node.value)
                else: walk(node.elt)
            finally: bound_scopes.pop()
            return
        if isinstance(node, ast.Name):
            if not any(node.id in s for s in bound_scopes) and node.id not in seen:
                seen.add(node.id)
                free_names.append(node.id)
            return
        for child in ast.iter_child_nodes(node): walk(child)
    walk(expr)
    return tuple(free_names)

def _predicate_occurrences(roots: Iterable[ast.AST], target_key: str) -> list[ast.expr]:
    return [cand for root in roots for node in iter_ast_non_nested(root) if isinstance(node, (ast.If, ast.IfExp, ast.While, ast.Assert)) and _is_nontrivial_predicate((cand := _strip_outer_not(node.test))) and _normalize_predicate_key(cand) == target_key]

def find(module: ast.Module, target_qualname: str) -> ast.ClassDef | None:
    stack: list[str] = []
    def walk(node: ast.AST) -> ast.ClassDef | None:
        if isinstance(node, ast.ClassDef):
            stack.append(node.name)
            if '.'.join(stack) == target_qualname: return node
            for child in ast.iter_child_nodes(node):
                if (found := walk(child)) is not None: return found
            stack.pop()
            return None
        for child in ast.iter_child_nodes(node):
            if (found := walk(child)) is not None: return found
        return None
    return walk(module)

def _choose_helper_name(predicate_text: str, forbidden: frozenset[str], explicit: str | None) -> str:
    if explicit:
        NeedsInput.fail_if(not explicit.isidentifier(), f'helper name `{explicit}` is not a valid identifier', NeededInput.OPERATION)
        NeedsInput.fail_if(explicit in forbidden, f'helper name `{explicit}` already exists on the class hierarchy', NeededInput.OPERATION)
        return explicit
    words = [w.lower() for w in _IDENT_WORDS_RE.findall(predicate_text) if w.lower() not in _PREDICATE_NAME_STOPWORDS]
    if not (base := f"_matches_{('_'.join(words[:2]) if words else 'shared')}_predicate").isidentifier(): base = '_matches_shared_predicate'
    candidate = base
    counter = 2
    while candidate in forbidden:
        candidate = f'{base}_{counter}'
        counter += 1
    return candidate

@dataclass(frozen=True, kw_only=True)
class ExtractSiblingPredicateHelperOperation(RepositorySourceReprovedOperation):
    predicate_key: str = ''
    helper_name: str | None = None
    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[NominalSourceEdit, ...]:
        NeedsInput.fail_if(not self.target.file_path, 'extract-sibling-predicate requires a target file path', NeededInput.OPERATION)
        parsed = snapshot.parsed_module_for_source_path(self.target.file_path)
        NeedsInput.fail_if(not (class_qualname := (self.target.qualname or '')), 'extract-sibling-predicate requires a class qualname', NeededInput.OPERATION)
        if (cls_node := find(parsed.module, class_qualname)) is None: raise NeedsInput(f'class `{class_qualname}` not found in `{parsed.file_path}`', NeededInput.OPERATION)
        _collector_coll_classes: list[Any] = []
        _collector_coll_class_bases: dict[Any, Any] = {}
        class_body_collector_visit(parsed.module, _f_coll_classes=_collector_coll_classes, _f_coll_class_bases=_collector_coll_class_bases)
        NeedsInput.fail_if(len((methods := next((m_list for qn, m_list in (_collector_coll_classes) if qn == class_qualname), ()))) < 3, f'class `{class_qualname}` has fewer than 3 direct non-dunder methods', NeededInput.PROOF)
        if not (target_key := self.predicate_key.strip()):
            counts: dict[str, set[str]] = defaultdict(set)
            for method in methods:
                for _ln, key, _disp in _iter_method_predicates(method): counts[key].add(method.name)
            NeedsInput.fail_if(not (viable := [(len(names), key) for key, names in counts.items() if len(names) >= 3]), f'no predicate is repeated across >=3 sibling methods on `{class_qualname}`', NeededInput.PROOF)
            viable.sort(key=lambda item: (-item[0], item[1]))
            target_key = viable[0][1]
        matched_by_method: list[tuple[ast.FunctionDef | ast.AsyncFunctionDef, MethodBindingKind, list[ast.expr]]] = [(method, _method_binding_kind(method), occ) for method in methods if (occ := _predicate_occurrences(method.body, target_key))]
        NeedsInput.fail_if(len(matched_by_method) < 3, f'fewer than 3 sibling methods on `{class_qualname}` match the target predicate', NeededInput.PROOF)
        global_names = _BUILTIN_NAMES | {name for name, _ in CompactModuleClassProjection.from_module(parsed).import_aliases} | _collect_bound_names_in_stmts(parsed.module.body)
        canonical_expr: ast.expr | None = None
        canonical_free_locals: tuple[str, ...] | None = None
        uses_receiver = False
        receiver_param = ''
        receiver_binding: MethodBindingKind = MethodBindingKind()
        binding_types: set[type[MethodBindingKind]] = set()
        for method, binding, exprs in matched_by_method:
            binding_types.add(type(binding))
            pos_args = tuple((a.arg for a in (*method.args.posonlyargs, *method.args.args)))
            first_param = binding.receiver_from_params(pos_args) if pos_args else ''
            for expr in exprs:
                NeedsInput.fail_if((unsafe := _UNSAFE_EXPR_REASONS.get(type(expr), '')), f'`{class_qualname}.{method.name}` predicate {unsafe}', NeededInput.PROOF)
                local_vars = tuple((v for v in _free_vars(expr) if v not in global_names))
                if first_param and first_param in local_vars:
                    uses_receiver = True
                    receiver_param = first_param
                    receiver_binding = binding
                    non_recv = tuple((v for v in local_vars if v != first_param))
                else: non_recv = local_vars
                if canonical_free_locals is None:
                    canonical_free_locals = non_recv
                    canonical_expr = expr
                else: NeedsInput.fail_if(non_recv != canonical_free_locals, f'predicate free variables differ across sibling methods on `{class_qualname}` ({canonical_free_locals} vs {non_recv})', NeededInput.PROOF)
        assert canonical_expr is not None and canonical_free_locals is not None
        if uses_receiver and len(binding_types) > 1: raise NeedsInput(f'predicate uses receiver across mixed method kinds ({sorted((cls.__name__ for cls in binding_types))}) on `{class_qualname}`', NeededInput.PROOF)
        class_index = snapshot.compact_class_index
        cls_sym = f'{parsed.module_name}.{class_qualname}'
        forbidden: set[str] = set()
        for sym in (cls_sym, *class_index.ancestor_symbols(cls_sym), *class_index.descendant_symbols(cls_sym)):
            if (rec := class_index.class_for(sym)) is not None: forbidden.update(rec.direct_declared_member_names)
        forbidden.update(_collect_bound_names_in_stmts(cls_node.body))
        expr_src = ast.get_source_segment(parsed.source, canonical_expr) or ast.unparse(canonical_expr)
        helper_name = _choose_helper_name(expr_src, frozenset(forbidden), self.helper_name)
        lines = parsed.source.splitlines(keepends=True)
        first_method = matched_by_method[0][0]
        line_text = lines[first_method.lineno - 1]
        method_indent = line_text[:len(line_text) - len(line_text.lstrip(' \t'))]
        params_list = list(canonical_free_locals)
        param_ann_by_name: dict[str, str] = {arg.arg: ast.get_source_segment(parsed.source, ann_expr) or ast.unparse(ann_expr) for arg in (*first_method.args.posonlyargs, *first_method.args.args, *first_method.args.kwonlyargs) for ann_expr in declared_annotations(arg)}
        typed_params = tuple((f'{p}: {param_ann_by_name[p]}' if p in param_ann_by_name else f'{p}: object' for p in params_list))
        helper_binding: MethodBindingKind = receiver_binding if uses_receiver else _StaticMethodBinding()
        helper_block = f"{''.join((f'{method_indent}{dec}\n' for dec in helper_binding.decorator_lines()))}{method_indent}def {helper_name}({', '.join(helper_binding.signature_params(receiver_param, typed_params))}) -> bool:\n{method_indent + '    '}return bool({expr_src})\n\n"
        arg_call = ', '.join(params_list)
        span_edits: list[MultilineAstSpanEdit] = []
        for method, binding, exprs in matched_by_method:
            pos_args = tuple((a.arg for a in (*method.args.posonlyargs, *method.args.args)))
            call_text = f'{binding.call_prefix(pos_args[0] if pos_args else cls_node.name, cls_node.name)}.{helper_name}({arg_call})'
            span_edits.extend((MultilineAstSpanEdit(span=span, replacement=call_text) for expr in exprs if (span := SourceByteSpan.from_node(expr)) is not None))
        NeedsInput.fail_if(not span_edits, f'could not compute source spans for predicate occurrences on `{class_qualname}`', NeededInput.PROOF)
        rationale = self.rationale_text(f'Extract predicate repeated across {len(matched_by_method)} sibling methods on `{class_qualname}` into `{helper_name}`.')
        return (SourceInsertion(file_path=parsed.file_path, insertion_line=min((dec.lineno for dec in first_method.decorator_list)) if first_method.decorator_list else first_method.lineno, inserted_lines=tuple(helper_block.splitlines(keepends=True)), declared_member_names=(helper_name,), rationale=rationale), *coalesce_multiline_span_edits(parsed.file_path, parsed.source, tuple(span_edits), rationale))
__all__ = ['ExtractSiblingPredicateHelperOperation', 'find', '_has_skipped_decorator', '_is_bool_literal', '_is_dunder', '_is_none_literal', '_iter_method_predicates', '_name_only', '_terminal_name']
