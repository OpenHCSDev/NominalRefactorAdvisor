from __future__ import annotations
import ast
import copy
import hashlib
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import cached_property
from pathlib import Path
from typing import ClassVar, Self, TypeAlias
from nominal_refactor_advisor.ast_field_decoders import match_guards
from nominal_refactor_advisor.ast_projection import EFFECTFUL_EXPRESSION_NODES, EXIT_STATEMENT_NODES, LOOP_CONTROL_NODES, SCOPE_DECLARATION_NODES, YIELD_EXPRESSION_NODES
from nominal_refactor_advisor.ast_tools import statements_without_docstring, walk_function_body_nodes
from nominal_refactor_advisor.class_families.declarative import declare_member, declare_record
from nominal_refactor_advisor.codemod_architecture_guards import ArchitectureGuardRule, ArchitectureGuardTargetScope, ForbiddenDispatchArchitectureGuardConstraint
from nominal_refactor_advisor.codemod_declaration_source import NamedDeclarationSourceAuthority
from nominal_refactor_advisor.codemod_imports import ModuleImportMutation
from nominal_refactor_advisor.codemod_reproof import SourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot, FindingRecipeEvaluation
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.codemod_source_edits import NominalSourceEdit, SourceInsertion, SourceLineSpan, SourceSpanReplacement, SourceTargetEditor
from nominal_refactor_advisor.collection_algebra import sorted_tuple
from nominal_refactor_advisor.descriptor_algebra import AliasProperty
from nominal_refactor_advisor.finding_recipe_actions import FindingRecipeActionKey
from nominal_refactor_advisor.fresh_names import require_fresh_declaration_name
from nominal_refactor_advisor.lexical_bindings import ImportBoundNameProjection, LEXICAL_SCOPE_BINDING_AUTHORITY
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.name_algebra import CLASS_NAME_ALGEBRA
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.quoted_reference import DeclaredInterpreter, ModuleReferenceScope
from nominal_refactor_advisor.refactor_concepts import AutoRegisterConcept
from nominal_refactor_advisor.refactors.finding_recipes import FindingRecipeSynthesizer
from nominal_refactor_advisor.refactors.source_insertion import EnsureImportOperation
from nominal_refactor_advisor.semantic_descent import AuthorityClaim, SemanticAuthorityKind
from nominal_refactor_advisor.source_index import AstTargetDigest, AstTargetNode, AstTargetNodeKind

def _unparsed_lines(statements: Iterable[ast.stmt]) -> tuple[str, ...]: return tuple(line for stmt in statements for line in ast.unparse(stmt).splitlines())
def _return_expr_node(expr_source: str) -> ast.Return: return ast.Return(value=ast.parse(expr_source, mode='eval').body)

def _bound_target_names_in_order(target: ast.AST) -> tuple[str, ...]:
    names: list[str] = []
    seen: set[str] = set()
    def _collect(node: ast.AST) -> None:
        match node:
            case ast.Name(id=name) if name not in seen:
                seen.add(name)
                names.append(name)
            case ast.Tuple(elts=elts) | ast.List(elts=elts):
                for element in elts: _collect(element)
            case ast.Starred(value=value): _collect(value)
    _collect(target)
    return tuple(names)

def _parameter_names_of_args(arguments: ast.arguments) -> tuple[str, ...]:
    names = [arg.arg for arg in (*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs)]
    if arguments.vararg is not None: names.append(arguments.vararg.arg)
    if arguments.kwarg is not None: names.append(arguments.kwarg.arg)
    return tuple(names)

def _free_loaded_names(statements: Iterable[ast.stmt]) -> frozenset[str]:
    loaded: set[str] = set()
    def _walk(node: ast.AST, masked: frozenset[str]) -> None:
        match node:
            case ast.Name(id=name, ctx=ast.Load()):
                if name not in masked: loaded.add(name)
            case ast.FunctionDef() | ast.AsyncFunctionDef():
                for child in (*node.decorator_list, *node.args.defaults, *(i for i in node.args.kw_defaults if i is not None)): _walk(child, masked)
                for arg in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs):
                    if arg.annotation is not None: _walk(arg.annotation, masked)
                if node.returns is not None: _walk(node.returns, masked)
                inner = masked | frozenset(_parameter_names_of_args(node.args)) | LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names(node.body)
                for stmt in node.body: _walk(stmt, inner)
            case ast.Lambda():
                for child in (*node.args.defaults, *(i for i in node.args.kw_defaults if i is not None)): _walk(child, masked)
                _walk(node.body, masked | frozenset(_parameter_names_of_args(node.args)))
            case ast.ClassDef():
                for child in (*node.bases, *node.keywords, *node.decorator_list): _walk(child, masked)
                inner = masked | LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names(node.body)
                for stmt in node.body: _walk(stmt, inner)
            case ast.ListComp() | ast.SetComp() | ast.GeneratorExp() | ast.DictComp():
                _walk(node.generators[0].iter, masked)
                comp_masked = set(masked)
                for idx, gen in enumerate(node.generators):
                    if idx > 0: _walk(gen.iter, frozenset(comp_masked))
                    comp_masked.update(_bound_target_names_in_order(gen.target))
                    for cond in gen.ifs: _walk(cond, frozenset(comp_masked))
                frozen = frozenset(comp_masked)
                for expr in ((node.key, node.value) if isinstance(node, ast.DictComp) else (node.elt,)): _walk(expr, frozen)
            case ast.ExceptHandler():
                if node.type is not None: _walk(node.type, masked)
                inner = masked | frozenset((node.name,)) if node.name else masked
                for stmt in node.body: _walk(stmt, inner)
            case _:
                for child in ast.iter_child_nodes(node): _walk(child, masked)
    empty: frozenset[str] = frozenset()
    for stmt in statements: _walk(stmt, empty)
    return frozenset(loaded)

def _merge_ordered(first: Iterable[str], second: Iterable[str], *, exclude: frozenset[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(name for name in (*first, *second) if name not in exclude))

def _definitely_bound_names_in_order(statements: Iterable[ast.stmt]) -> tuple[str, ...]:
    ordered: list[str] = []
    bound: set[str] = set()
    def _record(names: Iterable[str]) -> None:
        for name in names:
            if name not in bound:
                bound.add(name)
                ordered.append(name)
    for stmt in statements:
        match stmt:
            case ast.Assign(targets=targets):
                for target in targets: _record(_bound_target_names_in_order(target))
            case ast.AnnAssign(target=target, value=value) if value is not None: _record(_bound_target_names_in_order(target))
            case ast.With(items=items, body=body) | ast.AsyncWith(items=items, body=body):
                for item in items:
                    if item.optional_vars is not None: _record(_bound_target_names_in_order(item.optional_vars))
                _record(_definitely_bound_names_in_order(body))
            case ast.If(body=body, orelse=orelse):
                bt, ot = _DispatchExtractor.terminal(body), _DispatchExtractor.terminal(orelse)
                if bt and not ot: _record(_definitely_bound_names_in_order(orelse))
                elif ot and not bt: _record(_definitely_bound_names_in_order(body))
                elif body and orelse:
                    ob = frozenset(_definitely_bound_names_in_order(orelse))
                    _record(name for name in _definitely_bound_names_in_order(body) if name in ob)
            case ast.Try(body=body, handlers=handlers, orelse=orelse, finalbody=finalbody):
                if handlers and all(_DispatchExtractor.terminal(h.body) for h in handlers):
                    _record(_definitely_bound_names_in_order(body))
                    _record(_definitely_bound_names_in_order(orelse))
                _record(_definitely_bound_names_in_order(finalbody))
            case ast.Delete(targets=targets):
                if (removed := frozenset(name for target in targets for name in _bound_target_names_in_order(target))):
                    bound.difference_update(removed)
                    ordered = [name for name in ordered if name not in removed]
    return tuple(ordered)

def _analyze_arm_control_flow(statements: Iterable[ast.stmt], *, allow_tail_return_none: bool, allow_loop_continue: bool, allow_loop_break: bool) -> tuple[bool, bool, bool]:
    has_continue = False
    has_break = False
    def _check(node: ast.AST, in_nested_loop: bool) -> bool:
        nonlocal has_continue, has_break
        match node:
            case ast.FunctionDef() | ast.AsyncFunctionDef() | ast.ClassDef(): return True
            case ast.Yield() | ast.YieldFrom(): return False
            case ast.Return(value=value): return allow_tail_return_none and value is None
            case ast.Continue():
                if in_nested_loop: return True
                if not allow_loop_continue: return False
                has_continue = True
                return True
            case ast.Break():
                if in_nested_loop: return True
                if not allow_loop_break: return False
                has_break = True
                return True
            case ast.For(body=b, orelse=o) | ast.AsyncFor(body=b, orelse=o) | ast.While(body=b, orelse=o):
                return all(_check(c, True) for c in b) and all(_check(c, in_nested_loop) for c in o)
            case _: return all(_check(c, in_nested_loop) for c in ast.iter_child_nodes(node))
    return (all(_check(stmt, False) for stmt in statements), has_continue, has_break)

def _rewrite_ast_nodes(node: ast.AST, transform: Callable[[ast.AST], ast.AST | None]) -> ast.AST:
    if (replaced := transform(node)) is not None: return replaced
    for field_name, value in ast.iter_fields(node):
        if isinstance(value, list): setattr(node, field_name, [_rewrite_ast_nodes(item, transform) if isinstance(item, ast.AST) else item for item in value])
        elif isinstance(value, ast.AST): setattr(node, field_name, _rewrite_ast_nodes(value, transform))
    return node

def _rewrite_loop_exits(statements: tuple[ast.stmt, ...], *, continue_return: ast.Return, break_return: ast.Return) -> tuple[ast.stmt, ...]:
    def _walk(node: ast.AST, depth: int) -> ast.AST:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)): return node
        if isinstance(node, (ast.For, ast.AsyncFor, ast.While)):
            node.body = [_walk(s, depth + 1) for s in node.body]  # type: ignore[misc]
            node.orelse = [_walk(s, depth) for s in node.orelse]  # type: ignore[misc]
            return node
        if depth == 0 and isinstance(node, ast.Continue): return ast.copy_location(copy.deepcopy(continue_return), node)
        if depth == 0 and isinstance(node, ast.Break): return ast.copy_location(copy.deepcopy(break_return), node)
        for field_name, value in ast.iter_fields(node):
            if isinstance(value, list): setattr(node, field_name, [_walk(i, depth) if isinstance(i, ast.AST) else i for i in value])
            elif isinstance(value, ast.AST): setattr(node, field_name, _walk(value, depth))
        return node
    return tuple(_walk(copy.deepcopy(stmt), 0) for stmt in statements)  # type: ignore[misc]

def _has_control_escape(statements: Iterable[ast.stmt]) -> bool:
    return not _analyze_arm_control_flow(statements, allow_tail_return_none=False, allow_loop_continue=False, allow_loop_break=False)[0]

def _conditional_expr_assignment(statement: ast.stmt) -> tuple[str, ast.IfExp] | None:
    match statement:
        case ast.Assign(targets=[ast.Name(id=target_name)], value=ast.IfExp() as expr): return (target_name, expr)
        case ast.AnnAssign(target=ast.Name(id=target_name), annotation=annotation, value=ast.IfExp() as expr): return (f'{target_name}: {ast.unparse(annotation)}', expr)
    return None

@dataclass(frozen=True)
class DispatchAxis:
    root_name: str
    attribute_path: tuple[str, ...]
    mapping_key: str | None = None
    @classmethod
    def decoded(cls, expression: ast.expr, root_names: Iterable[str]) -> DispatchAxis | None:
        mapping_key: str | None = None
        current = expression
        match current:
            case ast.Call(func=ast.Attribute(value=receiver, attr='get'), args=[ast.Constant(value=str() as key)], keywords=[]):
                mapping_key, current = key, receiver
        attribute_path: list[str] = []
        while isinstance(current, ast.Attribute):
            attribute_path.append(current.attr)
            current = current.value
        roots = root_names if isinstance(root_names, frozenset) else frozenset(root_names)
        return cls(current.id, tuple(reversed(attribute_path)), mapping_key=mapping_key) if isinstance(current, ast.Name) and current.id in roots else None
    def selects(self, expression: ast.expr) -> bool: return self.decoded(expression, frozenset((self.root_name,))) == self
    @property
    def expression(self) -> ast.expr:
        expr: ast.expr = ast.Name(id=self.root_name, ctx=ast.Load())
        for attr in self.attribute_path: expr = ast.Attribute(value=expr, attr=attr, ctx=ast.Load())
        if self.mapping_key is not None: expr = ast.Call(func=ast.Attribute(value=expr, attr='get', ctx=ast.Load()), args=[ast.Constant(value=self.mapping_key)], keywords=[])
        return expr
    @property
    def source(self) -> str: return ast.unparse(self.expression)

@dataclass(frozen=True)
class DispatchPolymorphismArm:
    literals: tuple[ast.Constant, ...]
    statements: tuple[ast.stmt, ...]
    guard: ast.expr | None = None
    @property
    def is_guarded(self) -> bool: return self.guard is not None
    @property
    def cases(self) -> tuple[DispatchPolymorphismCase, ...]: return tuple(DispatchPolymorphismCase(lit, self) for lit in self.literals)
    def guard_return_statements(self) -> tuple[ast.stmt, ...]: return (ast.Return(value=self.guard),) if self.guard is not None else ()
    def guard_loaded_names(self) -> frozenset[str]: return _free_loaded_names((ast.Expr(value=self.guard),)) if self.guard is not None else frozenset()

@dataclass(frozen=True)
class DispatchPolymorphismCase:
    literal: ast.Constant
    arm: DispatchPolymorphismArm
    @property
    def registry_key(self) -> str | int | float:
        NeedsInput.fail_if(not isinstance((value := self.literal.value), str | int | float), f'Unsupported dispatch registry key {value!r}', NeededInput.OPERATION)
        return value
    @property
    def literal_source(self) -> str: return ast.unparse(self.literal)
    def _case_stem(self) -> tuple[str, str]:
        case_name = CLASS_NAME_ALGEBRA.pascal_identifier(str(self.registry_key))
        digest = hashlib.blake2s(self.literal_source.encode('utf-8'), digest_size=3).hexdigest()
        return (case_name, digest)
    def class_name_for(self, base_name: str) -> str:
        case_name, digest = self._case_stem()
        stem = case_name if case_name and case_name.isidentifier() else f"Case{case_name or 'Value'}{digest}"
        return f'{stem}{base_name}'
    def disambiguated_class_name_for(self, base_name: str) -> str:
        case_name, digest = self._case_stem()
        stem = case_name if case_name and case_name.isidentifier() else f"Case{case_name or 'Value'}"
        return f'{stem}{digest}{base_name}'

DispatchPolymorphismCases: TypeAlias = tuple[DispatchPolymorphismCase, ...]

@dataclass(frozen=True)
class DispatchPolymorphismExtraction:
    arms: tuple[DispatchPolymorphismArm, ...]
    fallback_statements: tuple[ast.stmt, ...]
    replaced_statements: tuple[ast.stmt, ...]
    captured_locals: tuple[str, ...]
    kind: str = 'void'  # 'terminal' | 'conditional_expr' | 'void' | 'assigning' | 'yield'
    elif_else: bool = False
    break_binding: str = ''
    guarded: bool = False
    assigned_names: tuple[str, ...] = ()
    target_lhs: str = ''
    fallback_source: str = ''
    returning_yield: bool = False
    @property
    def cases(self) -> DispatchPolymorphismCases: return tuple(case for arm in self.arms for case in arm.cases)
    @property
    def target_source(self) -> str: return ', '.join(self.assigned_names)
    @property
    def return_expression_source(self) -> str: return self.assigned_names[0] if len(self.assigned_names) == 1 else f'({self.target_source})'
    def case_statement_lines(self, statements: tuple[ast.stmt, ...]) -> tuple[str, ...]:
        body_lines = tuple(f'        {line}' for line in _unparsed_lines(statements))
        if statements and isinstance(statements[-1], EXIT_STATEMENT_NODES): return body_lines
        if self.kind == 'assigning':
            exit_lines = (f'        return (False, {self.return_expression_source})',) if self.break_binding else (f'        return {self.return_expression_source}',)
        else:
            exit_lines = ('        return False',) if self.break_binding else ()
        return (*body_lines, *exit_lines)
    def extra_base_lines(self, *, matches_signature: str) -> tuple[str, ...]:
        return ('', f'    {matches_signature}:', '        return True') if self.guarded else ()
    def extra_case_lines(self, arm: DispatchPolymorphismArm, *, matches_signature: str, rewrite_statements: Callable[[tuple[ast.stmt, ...]], tuple[ast.stmt, ...]]) -> tuple[str, ...]:
        if not self.guarded or not (guard_stmts := arm.guard_return_statements()): return ()
        return ('', f'    {matches_signature}:', *(f'        {line}' for line in _unparsed_lines(rewrite_statements(guard_stmts))))
    def dispatch_call_lines(self, *, case_type_binding: str, base_name: str, axis_source: str, method_name: str, call_arguments: str) -> tuple[str, ...]:
        lookup_line = f'{case_type_binding} = {base_name}.__registry__.get({axis_source})'
        call_expr = f'{case_type_binding}().{method_name}({call_arguments})'
        fallback_lines = _unparsed_lines(self.fallback_statements) if self.fallback_statements else ()
        if self.kind == 'conditional_expr':
            lines: tuple[str, ...] = (lookup_line, f'{self.target_lhs} = {self.fallback_source} if {case_type_binding} is None else {call_expr}')
        elif self.kind == 'terminal':
            return_line = f'return {call_expr}'
            if self.guarded: lines = (lookup_line, f'if {case_type_binding} is not None and {case_type_binding}().matches({call_arguments}):', f'    {return_line}', *fallback_lines)
            else: lines = (lookup_line, f'if {case_type_binding} is None:', *(f'    {line}' for line in fallback_lines), return_line)
        else:
            if self.kind == 'yield': hit_lines: tuple[str, ...] = (f'yield from {call_expr}',)
            elif self.kind == 'assigning': hit_lines = (f'{self.break_binding}, {self.target_source} = {call_expr}', f'if {self.break_binding}:', '    break') if self.break_binding else (f'{self.target_source} = {call_expr}',)
            else: hit_lines = (f'if {call_expr}:', '    break') if self.break_binding else (call_expr,)
            if self.guarded:
                lines = (lookup_line, f'if {case_type_binding} is not None and {case_type_binding}().matches({call_arguments}):', *(f'    {line}' for line in hit_lines), *(('else:', *(f'    {line}' for line in fallback_lines)) if fallback_lines else ()))
            elif fallback_lines:
                lines = (lookup_line, f'if {case_type_binding} is None:', *(f'    {line}' for line in fallback_lines), 'else:', *(f'    {line}' for line in hit_lines))
            else:
                lines = (lookup_line, f'if {case_type_binding} is not None:', *(f'    {line}' for line in hit_lines))
            if self.returning_yield: lines = (*lines, 'return')
        return ('else:', *(f'    {line}' for line in lines)) if self.elif_else else lines

_DispatchScope = declare_record('_DispatchScope', [('statements', 'tuple[ast.stmt, ...]'), ('enclosing_prefix_bound_order', 'tuple[str, ...]'), ('enclosing_all_prefix_bound', 'frozenset[str]'), ('enclosing_outside_statements', 'tuple[ast.stmt, ...]'), ('enclosing_outside_loads', 'frozenset[str]'), ('allows_terminal', 'bool'), ('allows_yield_loop_tail', 'bool', False), ('in_loop', 'bool', False), ('wrap_return', 'bool', False), ('wrap_elif_else', 'bool', False)])

@dataclass(frozen=True, kw_only=True)
class _DispatchExtractor:
    node: ast.FunctionDef
    axis: DispatchAxis
    @classmethod
    def compared_expressions(cls, node: ast.FunctionDef) -> tuple[ast.expr, ...]:
        return tuple(expr for child in walk_function_body_nodes(node.body) for expr in ((child.left, *child.comparators) if isinstance(child, ast.Compare) else (child.subject,) if isinstance(child, ast.Match) else ()))
    def extract(self) -> DispatchPolymorphismExtraction | None:
        if self.unsupported_signature: return None
        for scope in self._candidate_scopes():
            if (extraction := self._extract_from_scope(scope)) is not None and len((keys := tuple(c.registry_key for c in extraction.cases))) >= 2 and len(frozenset(keys)) == len(keys):
                return extraction
        return None
    def _candidate_scopes(self) -> tuple[_DispatchScope, ...]:
        scopes: list[_DispatchScope] = []
        param_set = frozenset(self.parameter_names)
        def _collect(statements: tuple[ast.stmt, ...], prefix_order: tuple[str, ...], prefix_all: frozenset[str], outside_stmts: tuple[ast.stmt, ...], outside_loads: frozenset[str], allows_terminal: bool, allows_yield_loop_tail: bool, in_loop: bool, wrap_return: bool=False) -> None:
            scopes.append(_DispatchScope(statements, prefix_order, prefix_all, outside_stmts, outside_loads, allows_terminal, allows_yield_loop_tail, in_loop, wrap_return=wrap_return))
            for idx, stmt in enumerate(statements):
                before, after = statements[:idx], statements[idx + 1:]
                before_order = _merge_ordered(prefix_order, _definitely_bound_names_in_order(before), exclude=param_set)
                before_all = prefix_all | LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names(before) - param_set
                after_loads = outside_loads | _free_loaded_names(after)
                tail_term, tail_yield = allows_terminal and not after, allows_yield_loop_tail and not after
                match stmt:
                    case ast.For(target=target, body=lb, orelse=lo) | ast.AsyncFor(target=target, body=lb, orelse=lo):
                        after_loop = (*after, *lo)
                        lt = _bound_target_names_in_order(target)
                        _collect(tuple(lb), _merge_ordered(before_order, lt, exclude=param_set), before_all | frozenset(lt) - param_set, (*outside_stmts, *before, *after_loop), outside_loads | _free_loaded_names(after_loop), False, True, True)
                        if lo: _collect(tuple(lo), before_order, before_all | LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names(lb) - param_set, (*outside_stmts, *before, *lb, *after), after_loads, tail_term, tail_yield, in_loop)
                    case ast.While(test=wt, body=lb, orelse=lo):
                        after_loop = (*after, *lo)
                        test_expr = ast.Expr(value=wt)
                        _collect(tuple(lb), before_order, before_all, (*outside_stmts, *before, test_expr, *after_loop), outside_loads | _free_loaded_names((test_expr, *after_loop)), False, True, True)
                        if lo: _collect(tuple(lo), before_order, before_all | LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names(lb) - param_set, (*outside_stmts, *before, test_expr, *lb, *after), after_loads, tail_term, tail_yield, in_loop)
                    case ast.With(items=items, body=wb) | ast.AsyncWith(items=items, body=wb):
                        wt_names = tuple(name for item in items for name in (_bound_target_names_in_order(item.optional_vars) if isinstance(item.optional_vars, ast.expr) else ()))
                        item_exprs = tuple(ast.Expr(value=item.context_expr) for item in items)
                        _collect(tuple(wb), _merge_ordered(before_order, wt_names, exclude=param_set), before_all | frozenset(wt_names) - param_set, (*outside_stmts, *before, *item_exprs, *after), after_loads, tail_term, tail_yield, in_loop)
                    case ast.Try(body=tb, handlers=handlers, orelse=to, finalbody=tf) if not to:
                        hs = tuple(s for h in handlers for s in h.body)
                        fs = tuple(tf)
                        _collect(tuple(tb), before_order, before_all, (*outside_stmts, *before, *after, *hs, *fs), outside_loads | _free_loaded_names((*after, *hs, *fs)), tail_term and not fs, tail_yield and not fs, in_loop)
                    case ast.If():
                        prior: list[ast.stmt] = []
                        cur: ast.If = stmt
                        while True:
                            test_stmt = ast.Expr(value=cur.test)
                            next_elif = cand if len(cur.orelse) == 1 and isinstance((cand := cur.orelse[0]), ast.If) and cand.col_offset == cur.col_offset else None
                            body_tuple = tuple(cur.body)
                            body_is_guard = allows_terminal and not cur.orelse and not prior and self.terminal(body_tuple) and not self.selects_axis_within((test_stmt,))
                            _collect(body_tuple, before_order, before_all, (*outside_stmts, *before, *prior, test_stmt, *cur.orelse, *after), after_loads, True if body_is_guard else tail_term, tail_yield, in_loop, wrap_return=body_is_guard and bool(after))
                            prior.extend((test_stmt, *body_tuple))
                            if next_elif is not None:
                                if not self.selects_axis_within((*outside_stmts, *before, *prior)):
                                    scopes.append(_DispatchScope((next_elif,), before_order, before_all, (*outside_stmts, *before, *prior, *after), after_loads, tail_term, tail_yield, in_loop, wrap_elif_else=True))
                                cur = next_elif
                                continue
                            if cur.orelse: _collect(tuple(cur.orelse), before_order, before_all, (*outside_stmts, *before, *prior, *after), after_loads, tail_term, tail_yield, in_loop)
                            break
        _collect(self.executable_body, (), frozenset(), (), frozenset(), True, False, False)
        return tuple(scopes)
    def _dispatch_index_in(self, statements: tuple[ast.stmt, ...]) -> int | None:
        for idx, stmt in enumerate(statements):
            if (isinstance(stmt, ast.If) and (self.disjunctive_guarded_arms(stmt.test) or self.negated_test_literals(stmt.test))) or (isinstance(stmt, ast.Match) and self.axis.selects(stmt.subject)) or ((cond := _conditional_expr_assignment(stmt)) is not None and self.test_literals(cond[1].test)):
                return idx
        return None
    def _finalize_scope(self, scope: _DispatchScope, extraction: DispatchPolymorphismExtraction | None) -> DispatchPolymorphismExtraction | None:
        if extraction is None: return None
        if scope.wrap_return and extraction.kind == 'yield': extraction = replace(extraction, returning_yield=True)
        if scope.wrap_elif_else: extraction = replace(extraction, elif_else=True)
        return extraction
    def _extract_from_scope(self, scope: _DispatchScope) -> DispatchPolymorphismExtraction | None:
        if (dispatch_index := self._dispatch_index_in(scope.statements)) is None or self.selects_axis_within(scope.enclosing_outside_statements) or self.selects_axis_within((prefix := scope.statements[:dispatch_index])): return None
        param_set = frozenset(self.parameter_names)
        prefix_order = _merge_ordered(scope.enclosing_prefix_bound_order, _definitely_bound_names_in_order(prefix), exclude=param_set)
        prefix_def = frozenset(prefix_order)
        prefix_all = scope.enclosing_all_prefix_bound | LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names(prefix) - param_set
        if self.axis.root_name not in param_set and self.axis.root_name not in prefix_def: return None
        body = scope.statements[dispatch_index:]
        if self.has_yield:
            if not scope.allows_terminal and not scope.allows_yield_loop_tail: return None
            if scope.allows_terminal:
                for fn in (self._terminal_yield_branch_extraction, self._terminal_yield_sequential_guard_extraction):
                    if (ex := fn(body, prefix_order, prefix_def, prefix_all)) is not None: return self._finalize_scope(scope, ex)
            return self._finalize_scope(scope, self._terminal_yield_match_extraction(body, prefix_order, prefix_def, prefix_all, outside_loads=scope.enclosing_outside_loads, allow_return_empty=scope.allows_terminal, allow_continue_empty=scope.allows_yield_loop_tail))
        if scope.allows_terminal:
            for fn in (self._terminal_branch_extraction, self._terminal_match_extraction, self._terminal_sequential_guard_extraction):
                if (ex := fn(body, prefix_order, prefix_def, prefix_all)) is not None: return self._finalize_scope(scope, ex)
        outside_loads = scope.enclosing_outside_loads | (frozenset() if scope.allows_terminal else _free_loaded_names(prefix))
        for fn in (self._non_terminal_branch_extraction, self._non_terminal_match_extraction, self._non_terminal_conditional_expr_extraction):
            if (ex := fn(body, prefix_order, prefix_def, prefix_all, outside_loads, in_loop=scope.in_loop, at_function_tail=scope.allows_terminal, at_loop_tail=scope.allows_yield_loop_tail)) is not None:
                return self._finalize_scope(scope, ex)
        return None
    def selects_axis_within(self, statements: Iterable[ast.stmt]) -> bool:
        for stmt in statements:
            for child in walk_function_body_nodes([stmt]):
                match child:
                    case ast.If(test=test):
                        if any(isinstance(n, ast.Compare) and (self.test_literals(n) or self.negated_test_literals(n)) for n in ast.walk(test)): return True
                    case ast.Match(subject=subject):
                        if any(self.axis.selects(item) for item in (subject.elts if isinstance(subject, ast.Tuple) else (subject,))): return True
                    case ast.Compare() if self.test_literals(child) or self.negated_test_literals(child): return True
                    case ast.Subscript(value=ast.Dict(), slice=slice_node) if self.axis.selects(slice_node): return True
                    case ast.Call(func=ast.Attribute(value=ast.Dict(), attr='get'), args=[first_arg, *_]) if self.axis.selects(first_arg): return True
        return False
    @property
    def has_yield(self) -> bool: return any(isinstance(node, YIELD_EXPRESSION_NODES) for node in walk_function_body_nodes(self.node.body))
    @property
    def unsupported_signature(self) -> bool: return bool(self.node.args.vararg or self.node.args.kwarg or any(isinstance(node, SCOPE_DECLARATION_NODES) for node in walk_function_body_nodes(self.node.body)))
    @property
    def parameter_names(self) -> tuple[str, ...]: return tuple(p.arg for p in (*self.node.args.posonlyargs, *self.node.args.args, *self.node.args.kwonlyargs))
    @property
    def executable_body(self) -> tuple[ast.stmt, ...]: return tuple(statements_without_docstring(self.node.body))
    @cached_property
    def function_locals(self) -> frozenset[str]: return LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names(self.executable_body) - frozenset(self.parameter_names)
    def _captured_locals_for(self, arms: Iterable[DispatchPolymorphismArm], prefix_order: tuple[str, ...]) -> tuple[str, ...]:
        arm_list = tuple(arms)
        arm_loaded = frozenset[str]().union(*(_free_loaded_names(arm.statements) for arm in arm_list), *(arm.guard_loaded_names() for arm in arm_list))
        return tuple(name for name in prefix_order if name in arm_loaded)
    def _walk_if_chain(self, first: ast.If, prefix_def: frozenset[str], prefix_all: frozenset[str], *, check_body: Callable[[list[ast.stmt]], tuple[ast.stmt, ...] | None], allow_guards: bool=True) -> tuple[list[DispatchPolymorphismArm], tuple[ast.stmt, ...]] | None:
        arms: list[DispatchPolymorphismArm] = []
        current = first
        while True:
            parsed = self.disjunctive_guarded_arms(current.test) if allow_guards else (((lits, None),) if (lits := self.test_literals(current.test)) else ())
            stmts = check_body(current.body)
            if not parsed or stmts is None or any(g is not None and not self.preserves_bindings((ast.Expr(value=g),), prefix_def, prefix_all) for _, g in parsed): return None
            arms.extend(DispatchPolymorphismArm(lits, stmts, g) for lits, g in parsed)
            if len(current.orelse) == 1 and isinstance(current.orelse[0], ast.If) and self.disjunctive_guarded_arms(current.orelse[0].test):
                current = current.orelse[0]
                continue
            return (arms, tuple(current.orelse))
    def _walk_match_cases(self, match_node: ast.Match, *, forbid_default_with_tail: bool, check_body: Callable[[list[ast.stmt]], tuple[ast.stmt, ...] | None]) -> tuple[list[DispatchPolymorphismArm], tuple[ast.stmt, ...]] | None:
        arms: list[DispatchPolymorphismArm] = []
        default_body: tuple[ast.stmt, ...] = ()
        for idx, case in enumerate(match_node.cases):
            if match_guards(case): return None
            if isinstance(case.pattern, ast.MatchAs) and case.pattern.name is None:
                if idx != len(match_node.cases) - 1 or forbid_default_with_tail: return None
                default_body = tuple(case.body)
                continue
            lits = self.pattern_literals(case.pattern)
            stmts = check_body(case.body)
            if not lits or stmts is None: return None
            arms.append(DispatchPolymorphismArm(lits, stmts))
        return (arms, default_body)
    def _terminal_extraction(self, arms: Sequence[DispatchPolymorphismArm], fallback: tuple[ast.stmt, ...], body: tuple[ast.stmt, ...], prefix_order: tuple[str, ...], *, guarded: bool=False) -> DispatchPolymorphismExtraction:
        arm_tuple = tuple(arms)
        return DispatchPolymorphismExtraction(arms=arm_tuple, fallback_statements=fallback, replaced_statements=body, captured_locals=self._captured_locals_for(arm_tuple, prefix_order), kind='terminal', guarded=guarded)
    def _terminal_branch_extraction(self, body: tuple[ast.stmt, ...], prefix_order: tuple[str, ...], prefix_def: frozenset[str], prefix_all: frozenset[str]) -> DispatchPolymorphismExtraction | None:
        if not body or not isinstance(body[0], ast.If): return None
        if (walked := self._walk_if_chain(body[0], prefix_def, prefix_all, check_body=lambda b: self.case_statements(b, prefix_def, prefix_all))) is None: return None
        arms, chain_else = walked
        fallback = (*chain_else, *body[1:])
        if any(arm.is_guarded for arm in arms):
            return None if self.selects_axis_within(fallback) else self._terminal_extraction(arms, chain_else, (body[0],), prefix_order, guarded=True)
        return self._terminal_extraction(arms, fallback, body, prefix_order) if self.is_preservable_fallback(fallback, prefix_def, prefix_all) else None
    def _terminal_match_extraction(self, body: tuple[ast.stmt, ...], prefix_order: tuple[str, ...], prefix_def: frozenset[str], prefix_all: frozenset[str]) -> DispatchPolymorphismExtraction | None:
        if not body or not isinstance(body[0], ast.Match) or not self.axis.selects(body[0].subject): return None
        if (walked := self._walk_match_cases(body[0], forbid_default_with_tail=bool(body[1:]), check_body=lambda b: self.case_statements(b, prefix_def, prefix_all))) is None: return None
        arms, default_body = walked
        fallback = default_body or body[1:]
        return self._terminal_extraction(arms, fallback, body, prefix_order) if self.is_preservable_fallback(fallback, prefix_def, prefix_all) else None
    def _terminal_sequential_guard_extraction(self, body: tuple[ast.stmt, ...], prefix_order: tuple[str, ...], prefix_def: frozenset[str], prefix_all: frozenset[str]) -> DispatchPolymorphismExtraction | None:
        arms: list[DispatchPolymorphismArm] = []
        index = 0
        fallback: tuple[ast.stmt, ...] = ()
        consumed_negated_final = False
        while index < len(body) and isinstance((stmt := body[index]), ast.If) and not stmt.orelse:
            lits, guard = self.conjunctive_test_literals(stmt.test)
            if lits:
                if (guard is not None and not self.preserves_bindings((ast.Expr(value=guard),), prefix_def, prefix_all)) or (stmts := self.case_statements(stmt.body, prefix_def, prefix_all)) is None: return None
                arms.append(DispatchPolymorphismArm(lits, stmts, guard))
                index += 1
                continue
            if any(arm.is_guarded for arm in arms): break
            if (neg_lits := self.negated_test_literals(stmt.test)):
                neg_fb = tuple(stmt.body)
                if (tail := self.case_statements(list(body[index + 1:]), prefix_def, prefix_all)) is None or self.selects_axis_within(tail) or not self.is_preservable_fallback(neg_fb, prefix_def, prefix_all): return None
                arms.append(DispatchPolymorphismArm(neg_lits, tail))
                fallback, consumed_negated_final = neg_fb, True
                break
            break
        if not consumed_negated_final and arms and index < len(body) and not any(arm.is_guarded for arm in arms):
            remaining = body[index:]
            setup_end = 0
            while setup_end < len(remaining) and isinstance(remaining[setup_end], (ast.Assign, ast.AnnAssign)): setup_end += 1
            if setup_end < len(remaining) and isinstance((final_if := remaining[setup_end]), ast.If) and final_if.orelse:
                setup_stmts, tail_stmts = remaining[:setup_end], remaining[setup_end + 1:]
                if (final_lits := self.test_literals(final_if.test)) and not self.selects_axis_within(setup_stmts) and not _has_control_escape(setup_stmts) and self.terminal(final_if.orelse) and not (LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names(setup_stmts) & (_free_loaded_names(final_if.orelse) | _free_loaded_names((ast.Expr(value=final_if.test),)))) and self.is_preservable_fallback(tuple(final_if.orelse), prefix_def, prefix_all) and (combined := self.case_statements((*setup_stmts, *final_if.body, *tail_stmts), prefix_def, prefix_all)) is not None and not self.selects_axis_within(combined):
                    arms.append(DispatchPolymorphismArm(final_lits, combined))
                    fallback, consumed_negated_final = tuple(final_if.orelse), True
        if not consumed_negated_final:
            fallback = body[index:]
            if not arms: return None
            if any(arm.is_guarded for arm in arms):
                return None if self.selects_axis_within(fallback) else self._terminal_extraction(arms, (), body[:index], prefix_order, guarded=True)
            if not self.is_preservable_fallback(fallback, prefix_def, prefix_all): return None
        return self._terminal_extraction(arms, fallback, body, prefix_order)
    def _non_terminal_branch_extraction(self, body: tuple[ast.stmt, ...], prefix_order: tuple[str, ...], prefix_def: frozenset[str], prefix_all: frozenset[str], outside_loads: frozenset[str], *, in_loop: bool=False, at_function_tail: bool=False, at_loop_tail: bool=False) -> DispatchPolymorphismExtraction | None:
        if not body or not isinstance(body[0], ast.If): return None
        dispatch_stmt, post = body[0], body[1:]
        if not dispatch_stmt.orelse and post and (neg_lits := self.negated_test_literals(dispatch_stmt.test)) and self.terminal(dispatch_stmt.body) and not _has_control_escape(dispatch_stmt.body):
            return self._finalize_non_terminal_extraction((DispatchPolymorphismArm(neg_lits, post),), tuple(dispatch_stmt.body), body, (), prefix_order, prefix_def, prefix_all, outside_loads, in_loop=in_loop, at_function_tail=at_function_tail, at_loop_tail=at_loop_tail)
        if (walked := self._walk_if_chain(dispatch_stmt, prefix_def, prefix_all, check_body=lambda b: tuple(b) if b else None)) is None: return None
        return self._finalize_non_terminal_extraction(tuple(walked[0]), walked[1], (dispatch_stmt,), post, prefix_order, prefix_def, prefix_all, outside_loads, in_loop=in_loop, at_function_tail=at_function_tail, at_loop_tail=at_loop_tail)
    def _non_terminal_conditional_expr_extraction(self, body: tuple[ast.stmt, ...], prefix_order: tuple[str, ...], prefix_def: frozenset[str], prefix_all: frozenset[str], outside_loads: frozenset[str], *, in_loop: bool=False, at_function_tail: bool=False, at_loop_tail: bool=False) -> DispatchPolymorphismExtraction | None:
        if not body or (parsed := _conditional_expr_assignment(body[0])) is None: return None
        target_lhs, expr = parsed
        arms: list[DispatchPolymorphismArm] = []
        while isinstance(expr, ast.IfExp):
            arm_stmt = ast.Return(value=expr.body)
            if not (lits := self.test_literals(expr.test)) or any(isinstance(c, EFFECTFUL_EXPRESSION_NODES) for c in ast.walk(expr.body)) or not self.preserves_bindings((arm_stmt,), prefix_def, prefix_all) or self.selects_axis_within((arm_stmt,)): return None
            arms.append(DispatchPolymorphismArm(lits, (arm_stmt,)))
            expr = expr.orelse
        if any(isinstance(c, EFFECTFUL_EXPRESSION_NODES) for c in ast.walk(expr)) or self.selects_axis_within((ast.Expr(value=expr),)) or self.selects_axis_within(body[1:]): return None
        arm_tuple = tuple(arms)
        return DispatchPolymorphismExtraction(arms=arm_tuple, fallback_statements=(), replaced_statements=(body[0],), captured_locals=self._captured_locals_for(arm_tuple, prefix_order), kind='conditional_expr', target_lhs=target_lhs, fallback_source=ast.unparse(expr))
    def _non_terminal_match_extraction(self, body: tuple[ast.stmt, ...], prefix_order: tuple[str, ...], prefix_def: frozenset[str], prefix_all: frozenset[str], outside_loads: frozenset[str], *, in_loop: bool=False, at_function_tail: bool=False, at_loop_tail: bool=False) -> DispatchPolymorphismExtraction | None:
        if not body or not isinstance(body[0], ast.Match) or not self.axis.selects(body[0].subject): return None
        if (walked := self._walk_match_cases(body[0], forbid_default_with_tail=False, check_body=lambda b: tuple(b) if b else None)) is None or not walked[0]: return None
        return self._finalize_non_terminal_extraction(tuple(walked[0]), walked[1], (body[0],), body[1:], prefix_order, prefix_def, prefix_all, outside_loads, in_loop=in_loop, at_function_tail=at_function_tail, at_loop_tail=at_loop_tail)
    @staticmethod
    def _empty_generator_arm_statements() -> tuple[ast.stmt, ...]: return (ast.Expr(value=ast.YieldFrom(value=ast.Tuple(elts=[], ctx=ast.Load()))),)
    @classmethod
    def _normalized_generator_arm(cls, statements: Sequence[ast.stmt], *, allow_return_empty: bool=False, allow_continue_empty: bool=False) -> tuple[ast.stmt, ...] | None:
        if not statements: return None
        if allow_return_empty and len(statements) == 1 and isinstance(statements[0], ast.Return) and statements[0].value is None: return cls._empty_generator_arm_statements()
        if allow_continue_empty and len(statements) == 1 and isinstance(statements[0], ast.Continue): return cls._empty_generator_arm_statements()
        return tuple(statements) if cls._is_valid_generator_arm(statements, allow_bare_return=allow_return_empty) else None
    @staticmethod
    def _is_valid_generator_arm(statements: Sequence[ast.stmt], *, allow_bare_return: bool=True) -> bool:
        if not statements: return False
        has_yield = False
        for node in walk_function_body_nodes(list(statements)):
            if isinstance(node, YIELD_EXPRESSION_NODES): has_yield = True
            elif isinstance(node, LOOP_CONTROL_NODES) or (isinstance(node, ast.Return) and (not allow_bare_return or node.value is not None)): return False
        return True if has_yield else isinstance(statements[-1], ast.Raise)
    def _valid_yield_fallback(self, fallback: tuple[ast.stmt, ...], prefix_def: frozenset[str], prefix_all: frozenset[str]) -> bool:
        return not fallback or (not self.selects_axis_within(fallback) and self.preserves_bindings(fallback, prefix_def, prefix_all))
    def _terminal_yield_branch_extraction(self, body: tuple[ast.stmt, ...], prefix_order: tuple[str, ...], prefix_def: frozenset[str], prefix_all: frozenset[str]) -> DispatchPolymorphismExtraction | None:
        if len(body) != 1 or not isinstance(body[0], ast.If): return None
        if (walked := self._walk_if_chain(body[0], prefix_def, prefix_all, allow_guards=False, check_body=lambda b: tuple(b) if self._is_valid_generator_arm(b) and self.preserves_bindings(b, prefix_def, prefix_all) else None)) is None: return None
        arms, fallback = walked
        return DispatchPolymorphismExtraction(arms=tuple(arms), fallback_statements=fallback, replaced_statements=(body[0],), captured_locals=self._captured_locals_for(arms, prefix_order), kind='yield') if self._valid_yield_fallback(fallback, prefix_def, prefix_all) else None
    def _terminal_yield_sequential_guard_extraction(self, body: tuple[ast.stmt, ...], prefix_order: tuple[str, ...], prefix_def: frozenset[str], prefix_all: frozenset[str]) -> DispatchPolymorphismExtraction | None:
        arms: list[DispatchPolymorphismArm] = []
        index = 0
        fallback: tuple[ast.stmt, ...] = ()
        consumed_negated_final = False
        while index < len(body) and isinstance((stmt := body[index]), ast.If) and not stmt.orelse:
            if (lits := self.test_literals(stmt.test)):
                if (norm := self._normalized_generator_arm(stmt.body, allow_return_empty=True)) is None or not self.terminal(stmt.body) or not self.preserves_bindings(stmt.body, prefix_def, prefix_all): return None
                arms.append(DispatchPolymorphismArm(lits, norm))
                index += 1
                continue
            if (neg_lits := self.negated_test_literals(stmt.test)):
                tail, neg_fb = body[index + 1:], tuple(stmt.body)
                if not self.terminal(neg_fb) or (norm_tail := self._normalized_generator_arm(tail, allow_return_empty=True)) is None or self.selects_axis_within(tail) or self.selects_axis_within(neg_fb) or not self.preserves_bindings(tail, prefix_def, prefix_all) or not self.preserves_bindings(neg_fb, prefix_def, prefix_all): return None
                arms.append(DispatchPolymorphismArm(neg_lits, norm_tail))
                fallback, consumed_negated_final = neg_fb, True
                break
            break
        if not consumed_negated_final:
            fallback = body[index:]
            if not arms or not self._valid_yield_fallback(fallback, prefix_def, prefix_all): return None
        return DispatchPolymorphismExtraction(arms=tuple(arms), fallback_statements=fallback, replaced_statements=body, captured_locals=self._captured_locals_for(arms, prefix_order), kind='yield')
    def _terminal_yield_match_extraction(self, body: tuple[ast.stmt, ...], prefix_order: tuple[str, ...], prefix_def: frozenset[str], prefix_all: frozenset[str], *, outside_loads: frozenset[str]=frozenset(), allow_return_empty: bool=False, allow_continue_empty: bool=False) -> DispatchPolymorphismExtraction | None:
        if len(body) != 1 or not isinstance(body[0], ast.Match) or not self.axis.selects(body[0].subject): return None
        outer_names = frozenset(self.parameter_names) | prefix_all | outside_loads
        def _check(b: list[ast.stmt]) -> tuple[ast.stmt, ...] | None:
            norm = self._normalized_generator_arm(b, allow_return_empty=allow_return_empty, allow_continue_empty=allow_continue_empty)
            return norm if norm is not None and self.preserves_bindings(norm, prefix_def, prefix_all) and not (LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names(norm) & outer_names) else None
        if (walked := self._walk_match_cases(body[0], forbid_default_with_tail=False, check_body=_check)) is None or not walked[0] or not self._valid_yield_fallback(walked[1], prefix_def, prefix_all): return None
        return DispatchPolymorphismExtraction(arms=tuple(walked[0]), fallback_statements=walked[1], replaced_statements=(body[0],), captured_locals=self._captured_locals_for(walked[0], prefix_order), kind='yield')
    def _finalize_non_terminal_extraction(self, arms: tuple[DispatchPolymorphismArm, ...], fallback: tuple[ast.stmt, ...], replaced: tuple[ast.stmt, ...], post: tuple[ast.stmt, ...], prefix_order: tuple[str, ...], prefix_def: frozenset[str], prefix_all: frozenset[str], outside_loads: frozenset[str], *, in_loop: bool=False, at_function_tail: bool=False, at_loop_tail: bool=False) -> DispatchPolymorphismExtraction | None:
        if self.selects_axis_within(post) or not self._valid_yield_fallback(fallback, prefix_def, prefix_all) or not all(self.preserves_bindings(arm.statements, prefix_def, prefix_all) for arm in arms): return None
        post_loaded = _free_loaded_names(post) | outside_loads
        arm_bound = frozenset[str]().union(*(LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names(arm.statements) for arm in arms))
        escaped = (arm_bound & post_loaded) | (arm_bound & (frozenset(self.parameter_names) | prefix_all) if in_loop else frozenset())
        required_in_every_arm = escaped - (frozenset(self.parameter_names) | prefix_def)
        allow_tail_ret = at_function_tail and not post and not escaped
        allow_continue = at_loop_tail and not post and not required_in_every_arm
        allow_break = in_loop and not required_in_every_arm
        any_continue = any_break = False
        for arm in arms:
            valid, ac, ab = _analyze_arm_control_flow(arm.statements, allow_tail_return_none=allow_tail_ret, allow_loop_continue=allow_continue, allow_loop_break=allow_break)
            if not valid: return None
            any_continue |= ac
            any_break |= ab
        break_binding = require_fresh_declaration_name('_dispatch_break', frozenset(self.parameter_names) | self.function_locals, kind='local variable', alternatives=('__dispatch_break', '_dispatch_break_value', 'dispatched__dispatch_break')) if any_break else ''
        captured = self._captured_locals_for(arms, prefix_order)
        guarded = any(arm.is_guarded for arm in arms)
        def _rewrite(cont_ret: ast.Return, brk_ret: ast.Return) -> tuple[DispatchPolymorphismArm, ...]:
            return arms if not any_continue and not any_break else tuple(replace(arm, statements=_rewrite_loop_exits(arm.statements, continue_return=cont_ret, break_return=brk_ret)) for arm in arms)
        if not escaped:
            cont_ret = _return_expr_node('False') if break_binding else ast.Return(value=None)
            brk_ret = _return_expr_node('True') if break_binding else ast.Return(value=None)
            return DispatchPolymorphismExtraction(arms=_rewrite(cont_ret, brk_ret), fallback_statements=fallback, replaced_statements=replaced, captured_locals=captured, kind='void', break_binding=break_binding, guarded=guarded)
        for arm in arms:
            if any(isinstance(n, ast.Name) and isinstance(n.ctx, ast.Del) and n.id in escaped for n in walk_function_body_nodes(list(arm.statements))) or not required_in_every_arm <= frozenset(_definitely_bound_names_in_order(arm.statements)): return None
        assigned_names = tuple(dict.fromkeys((*(n for n in _definitely_bound_names_in_order(arms[0].statements) if n in escaped), *(n for n in prefix_order if n in escaped), *(n for n in self.parameter_names if n in escaped))))
        ret_expr = assigned_names[0] if len(assigned_names) == 1 else f"({', '.join(assigned_names)})"
        cont_ret = _return_expr_node(f'(False, {ret_expr})' if break_binding else ret_expr)
        brk_ret = _return_expr_node(f'(True, {ret_expr})' if break_binding else ret_expr)
        captured_with_escaped = tuple(n for n in prefix_order if n in captured or n in escaped)
        if fallback:
            if not self.terminal(fallback) and not required_in_every_arm <= frozenset(_definitely_bound_names_in_order(fallback)): return None
        elif required_in_every_arm: return None
        return DispatchPolymorphismExtraction(arms=_rewrite(cont_ret, brk_ret), fallback_statements=fallback, replaced_statements=replaced, captured_locals=captured_with_escaped, kind='assigning', break_binding=break_binding, guarded=guarded, assigned_names=assigned_names)
    def disjunctive_guarded_arms(self, test: ast.expr) -> tuple[tuple[tuple[ast.Constant, ...], ast.expr | None], ...]:
        lits, guard = self.conjunctive_test_literals(test)
        if lits: return ((lits, guard),)
        if not (isinstance(test, ast.BoolOp) and isinstance(test.op, ast.Or) and len(test.values) >= 2): return ()
        parsed: list[tuple[tuple[ast.Constant, ...], ast.expr | None]] = []
        seen: set[object] = set()
        for value in test.values:
            sub_lits, sub_guard = self.conjunctive_test_literals(value)
            if not sub_lits or any(lit.value in seen for lit in sub_lits): return ()
            seen.update(lit.value for lit in sub_lits)
            parsed.append((sub_lits, sub_guard))
        return tuple(parsed)
    def conjunctive_test_literals(self, test: ast.expr) -> tuple[tuple[ast.Constant, ...], ast.expr | None]:
        if (direct := self.test_literals(test)): return (direct, None)
        if not (isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And) and len(test.values) >= 2) or not (lits := self.test_literals(test.values[0])): return ((), None)
        rest = test.values[1:]
        if any(isinstance(c, EFFECTFUL_EXPRESSION_NODES) for t in rest for c in ast.walk(t)): return ((), None)
        guard = rest[0] if len(rest) == 1 else ast.BoolOp(op=ast.And(), values=list(rest))
        return ((), None) if self.selects_axis_within((ast.Expr(value=guard),)) else (lits, guard)
    def _compare_literals(self, test: ast.expr, eq_op: type[ast.cmpop], in_op: type[ast.cmpop]) -> tuple[ast.Constant, ...]:
        if not isinstance(test, ast.Compare) or len(test.ops) != 1: return ()
        op, comp = test.ops[0], test.comparators[0]
        for subj, cand, allow_coll in ((test.left, comp, True), (comp, test.left, False)):
            if not self.axis.selects(subj): continue
            if isinstance(op, eq_op) and isinstance(cand, ast.Constant) and self.is_literal(cand): return (cand,)
            if allow_coll and isinstance(op, in_op): return self.collection_literals(cand)
        return ()
    def test_literals(self, test: ast.expr) -> tuple[ast.Constant, ...]: return self._compare_literals(test, ast.Eq, ast.In)
    def negated_test_literals(self, test: ast.expr) -> tuple[ast.Constant, ...]: return self._compare_literals(test, ast.NotEq, ast.NotIn)
    def pattern_literals(self, pattern: ast.pattern) -> tuple[ast.Constant, ...]:
        if isinstance(pattern, ast.MatchValue) and isinstance(pattern.value, ast.Constant) and self.is_literal(pattern.value): return (pattern.value,)
        return tuple(lit for p in pattern.patterns for lit in self.pattern_literals(p)) if isinstance(pattern, ast.MatchOr) else ()
    @staticmethod
    def collection_literals(node: ast.expr) -> tuple[ast.Constant, ...]:
        return tuple(e for e in node.elts if isinstance(e, ast.Constant)) if isinstance(node, (ast.Tuple, ast.List, ast.Set)) and all(_DispatchExtractor.is_literal(e) for e in node.elts) else ()
    def case_statements(self, statements: list[ast.stmt], prefix_def: frozenset[str], prefix_all: frozenset[str]) -> tuple[ast.stmt, ...] | None:
        return tuple(statements) if self.terminal(statements) and self.preserves_bindings(statements, prefix_def, prefix_all) else None
    def preserves_bindings(self, statements: Iterable[ast.stmt], prefix_def: frozenset[str], prefix_all: frozenset[str]) -> bool:
        stmts = tuple(statements)
        bound_here = LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names(stmts)
        loaded = _free_loaded_names(stmts)
        return self.axis.root_name not in bound_here and not (loaded & (prefix_all - prefix_def)) and not (loaded & (self.function_locals - bound_here - prefix_def))
    @staticmethod
    def terminal(statements: Iterable[ast.stmt]) -> bool:
        if not (stmts := tuple(statements)): return False
        last = stmts[-1]
        return (_DispatchExtractor.terminal(last.body) and _DispatchExtractor.terminal(last.orelse)) if isinstance(last, ast.If) else isinstance(last, EXIT_STATEMENT_NODES)
    def is_preservable_fallback(self, statements: tuple[ast.stmt, ...], prefix_def: frozenset[str], prefix_all: frozenset[str]) -> bool:
        return self.terminal(statements) and self.preserves_bindings(statements, prefix_def, prefix_all) and not self.selects_axis_within(statements)
    @staticmethod
    def is_literal(node: ast.AST) -> bool: return isinstance(node, ast.Constant) and isinstance(node.value, (str, int, float)) and not isinstance(node.value, bool)

@dataclass(frozen=True)
class _DispatchHost:
    node: ast.FunctionDef
    owner: ast.ClassDef | None = None
    @classmethod
    def for_target(cls, target_digest: AstTargetDigest, node: AstTargetNode, module: ast.Module) -> _DispatchHost:
        NeedsInput.fail_if(target_digest.node_kind not in (AstTargetNodeKind.FUNCTION, AstTargetNodeKind.METHOD), f'dispatch_to_polymorphism rewrites functions and methods, not {target_digest.node_kind.value} target {target_digest.qualname!r}', NeededInput.SOURCE_CHANGE)
        NeedsInput.fail_if(not isinstance(node, ast.FunctionDef), f'dispatch_to_polymorphism requires a synchronous function target; {target_digest.qualname!r} is not one', NeededInput.SOURCE_CHANGE)
        if target_digest.node_kind is AstTargetNodeKind.FUNCTION: return cls(node)
        owners = tuple(s for s in module.body if isinstance(s, ast.ClassDef) and any(m is node for m in s.body))
        NeedsInput.fail_if(len(owners) != 1, f'method target {target_digest.qualname!r} is not declared directly on a top-level module class', NeededInput.SOURCE_CHANGE)
        ids = {c.id if isinstance(c, ast.Name) else c.attr if isinstance(c, ast.Attribute) else c.arg if isinstance(c, ast.arg) else (c.asname or c.name) if isinstance(c, ast.alias) else c.name for c in ast.walk(node) if isinstance(c, (ast.Name, ast.Attribute, ast.arg, ast.alias, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))}
        NeedsInput.fail_if(bool((mangled := sorted_tuple(i for i in ids if i.startswith('__') and not i.endswith('__')))), f'method target {target_digest.qualname!r} uses class-mangled names {mangled!r}, which change meaning outside the class body', NeededInput.SOURCE_CHANGE)
        return cls(node, owners[0])
    @property
    def insertion_anchor(self) -> ast.stmt: return self.owner if self.owner is not None else self.node
    @property
    def strategy_name_source(self) -> str: return f'{self.owner.name}_{self.node.name}' if self.owner is not None else self.node.name
    def rewrite_case_statements(self, statements: tuple[ast.stmt, ...], target_qualname: str) -> tuple[ast.stmt, ...]:
        if self.owner is None: return statements
        owner_name = self.owner.name
        positional = (*self.node.args.posonlyargs, *self.node.args.args)
        first_param = positional[0].arg if positional else None
        is_staticmethod = any(isinstance(d, ast.Name) and d.id == 'staticmethod' for d in self.node.decorator_list)
        rebound = LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names(tuple(self.node.body))
        bound_in_method = frozenset(_parameter_names_of_args(self.node.args)) | rebound
        owner_shadowed, super_shadowed, class_shadowed = owner_name in bound_in_method, 'super' in bound_in_method, '__class__' in bound_in_method
        first_rebound = first_param is not None and first_param in rebound
        def _walk(node: ast.AST, nested: int) -> ast.AST:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
                for fn, val in ast.iter_fields(node):
                    if isinstance(val, list): setattr(node, fn, [_walk(i, nested + 1) if isinstance(i, ast.AST) else i for i in val])
                    elif isinstance(val, ast.AST): setattr(node, fn, _walk(val, nested + 1))
                return node
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'super' and not node.args and not node.keywords and not super_shadowed:
                NeedsInput.fail_if(nested > 0 or is_staticmethod or first_param is None or owner_shadowed or first_rebound, f'method target {target_qualname!r} uses zero-arg super() in a scope that a module strategy leaf cannot lower safely', NeededInput.PROOF)
                return ast.copy_location(ast.Call(func=ast.Name(id='super', ctx=ast.Load()), args=[ast.Name(id=owner_name, ctx=ast.Load()), ast.Name(id=first_param, ctx=ast.Load())], keywords=[]), node)
            if isinstance(node, ast.Name) and node.id == '__class__' and not class_shadowed:
                NeedsInput.fail_if(nested > 0 or owner_shadowed, f'method target {target_qualname!r} uses __class__ in a scope that a module strategy leaf cannot lower safely', NeededInput.PROOF)
                return ast.copy_location(ast.Name(id=owner_name, ctx=node.ctx), node)
            for fn, val in ast.iter_fields(node):
                if isinstance(val, list): setattr(node, fn, [_walk(i, nested) if isinstance(i, ast.AST) else i for i in val])
                elif isinstance(val, ast.AST): setattr(node, fn, _walk(val, nested))
            return node
        return tuple(_walk(copy.deepcopy(stmt), 0) for stmt in statements)  # type: ignore[misc]

@dataclass(frozen=True, kw_only=True)
class DispatchPolymorphismSource:
    case_key_attribute: ClassVar[str] = 'case'
    method_name: ClassVar[str] = 'apply'
    support_import_sources: ClassVar[tuple[str, ...]] = ('from abc import ABC, abstractmethod\n', 'from typing import ClassVar\n', 'from metaclass_registry import AutoRegisterMeta\n')
    host: _DispatchHost
    axis: DispatchAxis
    extraction: DispatchPolymorphismExtraction
    existing_module_names: frozenset[str] = frozenset()
    @classmethod
    def from_host(cls, host: _DispatchHost, *, existing_module_names: frozenset[str]=frozenset()) -> DispatchPolymorphismSource | None:
        node = host.node
        executable_body = tuple(statements_without_docstring(node.body))
        root_names = frozenset(_parameter_names_of_args(node.args)) | LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names(executable_body)
        axes = dict.fromkeys(axis for expr in _DispatchExtractor.compared_expressions(node) if (axis := DispatchAxis.decoded(expr, root_names)) is not None)
        candidates = tuple((axis, extracted) for axis in axes if (extracted := _DispatchExtractor(node=node, axis=axis).extract()) is not None and len({ast.dump(ast.Module(body=list(arm.statements), type_ignores=[])) for arm in extracted.arms}) >= 2)
        return cls(host=host, axis=candidates[0][0], extraction=candidates[0][1], existing_module_names=existing_module_names) if len(candidates) == 1 else None
    @property
    def parameter_names(self) -> tuple[str, ...]: return tuple(p.arg for p in (*self.host.node.args.posonlyargs, *self.host.node.args.args, *self.host.node.args.kwonlyargs))
    @cached_property
    def base_name(self) -> str:
        if (default := dispatch_strategy_base_name(self.host.strategy_name_source)) not in self.existing_module_names: return default
        axis_parts = [self.axis.root_name, *self.axis.attribute_path, *((self.axis.mapping_key,) if self.axis.mapping_key is not None else ())]
        return require_fresh_declaration_name(dispatch_strategy_base_name(f"{self.host.strategy_name_source}_{'_'.join(axis_parts)}"), self.existing_module_names, kind='strategy base class')
    @cached_property
    def case_class_names(self) -> dict[DispatchPolymorphismCase, str]:
        raw = {case: case.class_name_for(self.base_name) for case in self.extraction.cases}
        counts = Counter(raw.values())
        return {case: case.disambiguated_class_name_for(self.base_name) if counts[name] > 1 else name for case, name in raw.items()}
    @cached_property
    def class_names(self) -> tuple[str, ...]: return (self.base_name, *(self.case_class_names[case] for case in self.extraction.cases))
    @property
    def call_parameter_names(self) -> tuple[str, ...]: return (*self.parameter_names, *self.extraction.captured_locals)
    @property
    def apply_signature(self) -> str: return f"def {self.method_name}({', '.join((self.generated_binding_name('_dispatch_strategy'), *self.call_parameter_names))})"
    @property
    def matches_signature(self) -> str: return f"def matches({', '.join((self.generated_binding_name('_dispatch_strategy'), *self.call_parameter_names))})"
    @property
    def apply_call_arguments(self) -> str: return ', '.join(self.call_parameter_names)
    def dispatch_call_lines(self) -> tuple[str, ...]:
        return self.extraction.dispatch_call_lines(case_type_binding=self.generated_binding_name('_dispatch_case_type'), base_name=self.base_name, axis_source=self.axis.source, method_name=self.method_name, call_arguments=self.apply_call_arguments)
    @cached_property
    def source_names(self) -> frozenset[str]: return frozenset(n.id for n in walk_function_body_nodes(self.host.node.body) if isinstance(n, ast.Name)) | frozenset(self.parameter_names)
    def generated_binding_name(self, preferred_name: str) -> str: return require_fresh_declaration_name(preferred_name, self.source_names, kind='local variable', alternatives=(f'_{preferred_name}', f'{preferred_name}_value', f'dispatched_{preferred_name}'))
    def support_binding_conflicts(self, module: ast.Module) -> tuple[str, ...]:
        required = {name: src for imp in self.support_import_sources for s in ast.parse(imp).body if isinstance(s, (ast.Import, ast.ImportFrom)) for name, src in ImportBoundNameProjection(s).name_sources()}
        conflicts: set[str] = set()
        for stmt in module.body:
            if isinstance(stmt, (ast.Import, ast.ImportFrom)):
                if any(a.name == '*' for a in stmt.names): conflicts.update(required)
                else: conflicts.update(name for name, src in dict(ImportBoundNameProjection(stmt).name_sources()).items() if name in required and src != required[name])
            else: conflicts.update(required.keys() & LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names((stmt,)))
        return sorted_tuple(conflicts)
    def family_source(self, *, self_reference_resolves: bool) -> str: return '\n\n\n'.join((self.base_source(self_reference_resolves=self_reference_resolves), *(self.case_source(case) for case in self.extraction.cases)))
    def base_source(self, *, self_reference_resolves: bool) -> str:
        ref = self.base_name if self_reference_resolves else f'"{self.base_name}"'
        return '\n'.join((f'class {self.base_name}(ABC, metaclass=AutoRegisterMeta):', f'    __registry__: ClassVar[dict[object, type[{ref}]]] = {{}}', f'    __registry_key__ = "{self.case_key_attribute}"', '    __skip_if_no_key__ = True', f'    {self.case_key_attribute}: ClassVar[object] = None', '', '    @abstractmethod', f'    {self.apply_signature}:', '        raise NotImplementedError', *self.extraction.extra_base_lines(matches_signature=self.matches_signature)))
    def case_source(self, dispatch_case: DispatchPolymorphismCase) -> str:
        arm_leaf = dispatch_case.arm.cases[0]
        header = (f'    {self.case_key_attribute} = {dispatch_case.literal_source}',)
        if dispatch_case != arm_leaf: return '\n'.join((f'class {self.case_class_names[dispatch_case]}({self.case_class_names[arm_leaf]}):', *header))
        rw = lambda stmts: self.host.rewrite_case_statements(stmts, self.host.strategy_name_source)
        return '\n'.join((f'class {self.case_class_names[dispatch_case]}({self.base_name}):', *header, *self.extraction.extra_case_lines(dispatch_case.arm, matches_signature=self.matches_signature, rewrite_statements=rw), '', f'    {self.apply_signature}:', *self.extraction.case_statement_lines(rw(dispatch_case.arm.statements))))

def _module_defers_annotations(module_node: ast.Module) -> bool:
    return any(isinstance(stmt, ast.ImportFrom) and stmt.module == '__future__' and any(alias.name == 'annotations' for alias in stmt.names) for stmt in module_node.body)

@dataclass(frozen=True, kw_only=True)
class DispatchToPolymorphismOperation(SourceReprovedOperation):
    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[NominalSourceEdit, ...]:
        target_id, target_digest, node = self.target_node_from_context(snapshot)
        return self.source_edits_for_target_node(snapshot, target_id, target_digest, node)
    def current_source_authority_claims(self, context: CodemodSelectorContext) -> tuple[AuthorityClaim, ...]:
        _, target_digest, node = self.target_node_from_context(context)
        source = self.required_source(context, target_digest, node)
        return (AuthorityClaim(claimed_symbol=source.base_name, authority_kind=SemanticAuthorityKind.CLASS_FAMILY, file_path=target_digest.file_path, qualname=source.base_name),)
    def current_source_architecture_guard_rules(self, context: CodemodSelectorContext) -> tuple[ArchitectureGuardRule, ...]:
        _, target_digest, node = self.target_node_from_context(context)
        source = self.required_source(context, target_digest, node)
        return (ArchitectureGuardRule(rule_id=f'{source.base_name}-declaration-owned-dispatch', constraints=(ForbiddenDispatchArchitectureGuardConstraint((source.axis.source,)),), scopes=(ArchitectureGuardTargetScope(file_path=context.source_index.file_by_id[target_digest.file_id].module_path_identity.declared_source_relative_path.as_posix(), target_qualname=target_digest.qualname),), reason='dispatch cases execute on the generated nominal leaves'),)
    def source_edits_for_target_node(self, context: CodemodSelectorContext, target_identifier: str, target_digest: AstTargetDigest, node: AstTargetNode) -> tuple[NominalSourceEdit, ...]:
        source = self.required_source(context, target_digest, node)
        _require_support_imports_preserve_dependency_boundary(context, target_digest.file_path, source.support_import_sources)
        NeedsInput.fail_if(bool((conflicts := source.support_binding_conflicts(context.module_nodes_by_file_path[target_digest.file_path]))), f'Dispatch support names already have incompatible bindings: {conflicts!r}', NeededInput.SOURCE_CHANGE)
        return (*self.import_mutations(context, target_digest.file_path, source), self.family_insertion_replacement(context, target_digest, source), self.function_body_replacement(target_digest, source, context.sources_by_file_path))
    @staticmethod
    def required_source(context: CodemodSelectorContext, target_digest: AstTargetDigest, node: AstTargetNode) -> DispatchPolymorphismSource:
        module_node = context.module_nodes_by_file_path[target_digest.file_path]
        host = _DispatchHost.for_target(target_digest, node, module_node)
        if (source := DispatchPolymorphismSource.from_host(host, existing_module_names=LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names(module_node.body))) is None:
            raise NeedsInput(f'Target {target_digest.qualname!r} is not a supported literal dispatch', NeededInput.OPERATION)
        for arm in source.extraction.arms:
            host.rewrite_case_statements(arm.statements, target_digest.qualname)
            if (guard_stmts := arm.guard_return_statements()): host.rewrite_case_statements(guard_stmts, target_digest.qualname)
        return source
    def import_mutations(self, context: CodemodSelectorContext, source_path: str, source: DispatchPolymorphismSource) -> tuple[ModuleImportMutation, ...]:
        return tuple(rep for imp in source.support_import_sources for rep in EnsureImportOperation(target=SourceRewriteTarget(file_path=source_path), import_source=imp, rationale=self.rationale_text('Import dispatch strategy support.')).source_edits(context))
    def family_insertion_replacement(self, context: CodemodSelectorContext, target_digest: AstTargetDigest, source: DispatchPolymorphismSource) -> SourceInsertion:
        module_node = context.module_nodes_by_file_path[target_digest.file_path]
        NeedsInput.fail_if(bool((conflicts := sorted_tuple(frozenset(source.class_names) & LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names(module_node.body)))), f'Dispatch class names already exist: {conflicts!r}', NeededInput.OWNER_PICK)
        NeedsInput.fail_if(len(frozenset(source.class_names)) != len(source.class_names), f'Dispatch literals derive duplicate class names: {source.class_names!r}', NeededInput.OWNER_PICK)
        insertion_line = NamedDeclarationSourceAuthority(source.host.insertion_anchor, context.sources_by_file_path[target_digest.file_path]).declaration_line_span.start_line
        declared_interpreter = DeclaredInterpreter.of(Path(target_digest.file_path))
        self_ref = declared_interpreter.lazy_annotations or _module_defers_annotations(module_node) or ModuleReferenceScope(module_node).resolves(source.base_name, insertion_line, annotation=True, interpreter=declared_interpreter)
        return SourceInsertion(file_path=target_digest.file_path, insertion_line=insertion_line, inserted_lines=SourceTargetEditor.source_lines(source.family_source(self_reference_resolves=self_ref) + '\n\n\n'), rationale=self.rationale_text(f'Insert dispatch strategy family {source.base_name!r}.'))
    def function_body_replacement(self, target_digest: AstTargetDigest, source: DispatchPolymorphismSource, source_by_path: Mapping[str, str]) -> SourceSpanReplacement:
        NeedsInput.fail_if(not (replaced := source.extraction.replaced_statements), 'dispatch function has no dispatch statements', NeededInput.OPERATION)
        body_start = replaced[0].lineno
        body_indent = SourceTargetEditor(source_by_path, target_digest).indentation_for_line(body_start)
        return SourceSpanReplacement(file_path=target_digest.file_path, span=SourceLineSpan(body_start, replaced[-1].end_lineno or replaced[-1].lineno), replacement_lines=tuple(f'{body_indent}{line}\n' for line in source.dispatch_call_lines()), rationale=self.rationale_text(f'Replace literal dispatch in {target_digest.qualname!r}.'))

class LiteralDispatchFindingRecipeSynthesizer(FindingRecipeSynthesizer, AutoRegisterConcept):
    non_convertible_needs: ClassVar[NeededInput] = NeededInput.OPERATION
    def evaluate_recipe_for_finding(self, finding: RefactorFinding, context: CodemodSelectorContext | None=None) -> FindingRecipeEvaluation:
        return self.rejected_evaluation('literal dispatch synthesis requires a source selector context', (NeededInput.PROOF,)) if context is None else self.rejected_evaluation("synthesizing a new module-local AutoRegisterMeta dispatch family for a single dispatch site would immediately violate `single_site_family`; place the behavior on the value's owning class family or share the family across multiple sites", (NeededInput.OWNER_PICK,))
    def action_keys_for_finding(self, finding: RefactorFinding) -> tuple[FindingRecipeActionKey, ...]:
        return () if (ev := finding.primary_evidence) is None or not finding.metrics.plan_dispatch_axis or not finding.metrics.plan_literal_cases else FindingRecipeActionKey.from_finding_file_subjects(finding, ((ev.file_path, ev.subject_symbol),))

LiteralDispatchLeadRecipeSynthesizer = declare_member('LiteralDispatchLeadRecipeSynthesizer', (LiteralDispatchFindingRecipeSynthesizer,), non_convertible_needs=NeededInput.SOURCE_CHANGE)

def _require_support_imports_preserve_dependency_boundary(context: CodemodSelectorContext, file_path: str, support_import_sources: Iterable[str]) -> None:
    if not (repo_roots := (graph := context.module_import_graph).repository_external_roots) or (module_name := graph.module_name_for_file_path(file_path)) is None: return
    target_roots = graph.transitive_external_roots(module_name)
    for import_source in support_import_sources:
        if not (introduced := graph.introduced_external_roots_for_import_source(importing_file_path=file_path, import_source=import_source)): continue
        NeedsInput.fail_if(not target_roots, f'dispatch strategy support `{import_source.strip()}` would introduce third-party dependency {introduced!r} into stdlib-only module `{module_name}`', NeededInput.SOURCE_CHANGE)
        NeedsInput.fail_if(bool((missing := tuple(r for r in introduced if r not in repo_roots))), f'dispatch strategy support `{import_source.strip()}` would introduce unimported third-party dependency {missing!r} into `{module_name}`', NeededInput.SOURCE_CHANGE)

def dispatch_strategy_base_name(function_name: str) -> str: return f'{suffix}DispatchCase' if (suffix := CLASS_NAME_ALGEBRA.pascal_identifier(function_name)) else 'DispatchCase'
