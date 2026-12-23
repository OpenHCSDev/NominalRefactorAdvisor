from __future__ import annotations
from abc import ABC
import ast
import builtins
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
import re
from typing import ClassVar
from nominal_refactor_advisor.ast_field_decoders import statement_start_line
from nominal_refactor_advisor.ast_projection import visit_children
from nominal_refactor_advisor.ast_tools import ParsedModule
from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot, FindingRecipeEvaluation, RefactorRecipe
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.codemod_source_edits import NominalSourceEdit, SourceInsertion, SourceInsertionLayer, SourceSpanEdit
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.refactors.class_overlap import OverlapClass
from nominal_refactor_advisor.refactors.collapse_mixin import _TopLevelBindingsCollector, _append_import_lines_edit, _bindings_for_parsed_module, _class_line_bounds, _declared_member_names
from nominal_refactor_advisor.refactors.collapse_protocol import _AllExportFinder
from nominal_refactor_advisor.refactors.finding_recipes import FindingRecipeSynthesizer
from nominal_refactor_advisor.refactors.horizontal_collapse import _TextSpanEdit, _active_targets_in_module, _coalesce_line_span_edits
from nominal_refactor_advisor.semantic_match import as_ast, name_id
from dataclasses import KW_ONLY

_ENUM_BASE_NAMES: frozenset[str] = frozenset({'Enum', 'IntEnum', 'StrEnum', 'Flag', 'IntFlag', 'ReprEnum'})
_BUILTIN_NAMES: frozenset[str] = frozenset(dir(builtins))
_CAMEL_TO_SNAKE_RE = re.compile('(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])')
_IDENTIFIER_RE = re.compile('^[A-Za-z_][A-Za-z0-9_]*$')
_INDENT = '    '
_DICT_WRAPPER_CALL_NAMES: frozenset[str] = frozenset({'MappingProxyType', 'dict'})
_CONTAINER_CALL_NAMES: frozenset[str] = frozenset({'frozenset', 'set', 'tuple'})
_MAPPING_TYPE_NAMES: frozenset[str] = frozenset({'dict', 'Mapping', 'MutableMapping', 'MappingProxyType'})

@dataclass(frozen=True, slots=True)
class _SwitchMode(ABC):
    label: str = ''
    _: KW_ONLY
    _fn_default_return_annotation: object = None
    _fn_fold_consecutive_returns: object = None
    _fn_render_consumer_statement: object = None
    _fn_accepts_assign_target: object = None
    _fn_raw_method_stem: object = None
    _fn_estimated_net_loc: object = None
    _fn_accepts_lead: object = None
    _fn_build_consumer_edits: object = None
    def accepts_assign_target(self, expected: str, candidate: str) -> bool:
        if self._fn_accepts_assign_target is not None: return self._fn_accepts_assign_target(expected, candidate)
        return True
    def default_return_annotation(self, fn_return_ann: str) -> str:
        if self._fn_default_return_annotation is not None: return self._fn_default_return_annotation(fn_return_ann)
        return ''
    def raw_method_stem(self, spec: _EnumSwitchSpec) -> str:
        if self._fn_raw_method_stem is not None: return self._fn_raw_method_stem(spec)
        return spec.enclosing_fn_name.lstrip('_')
    def estimated_net_loc(self, span: int) -> int:
        if self._fn_estimated_net_loc is not None: return self._fn_estimated_net_loc(span)
        return -max(span - 1, 2)
    def accepts_lead(self, spec: _EnumSwitchSpec, tree: ast.Module, valid_members: frozenset[str]) -> bool:
        if self._fn_accepts_lead is not None: return self._fn_accepts_lead(self, spec, tree, valid_members)
        return spec.end_line - spec.start_line + 1 >= 2
    def fold_consecutive_returns(self, *, has_orelse_default: bool, body: list[ast.stmt], start_idx: int, end_idx: int, subject: str, enum_local_name: str, valid_members: frozenset[str], arms: list[_EnumSwitchArm], default_expr: ast.expr | None, default_raise: ast.Raise | None) -> tuple[int, ast.expr | None, ast.Raise | None]:
        if self._fn_fold_consecutive_returns is not None: return self._fn_fold_consecutive_returns(has_orelse_default=has_orelse_default, body=body, start_idx=start_idx, end_idx=end_idx, subject=subject, enum_local_name=enum_local_name, valid_members=valid_members, arms=arms, default_expr=default_expr, default_raise=default_raise)
        return (end_idx, default_expr, default_raise)
    def render_consumer_statement(self, *, indent: str, subject_expr: str, assign_target: str, call_suffix: str) -> str:
        if self._fn_render_consumer_statement is not None: return self._fn_render_consumer_statement(indent=indent, subject_expr=subject_expr, assign_target=assign_target, call_suffix=call_suffix)
        return f'{indent}{assign_target} = {subject_expr}{call_suffix}\n'
    def build_consumer_edits(self, *, snapshot: CodemodSourceSnapshot, consumer_parsed: ParsedModule, consumer_tree: ast.Module, spec: _EnumSwitchSpec, valid_members: frozenset[str], method_name: str, captured_params: Sequence[str], rationale: str) -> list[NominalSourceEdit]:
        if self._fn_build_consumer_edits is not None: return self._fn_build_consumer_edits(self, snapshot=snapshot, consumer_parsed=consumer_parsed, consumer_tree=consumer_tree, spec=spec, valid_members=valid_members, method_name=method_name, captured_params=captured_params, rationale=rationale)
        suffix = f'.{method_name}' if not captured_params else f".{method_name}({', '.join(captured_params)})"
        return [SourceSpanEdit.from_replacement_lines(file_path=consumer_parsed.file_path, start_line=spec.start_line, end_line=spec.end_line, replacement_lines=(self.render_consumer_statement(indent=spec.indent, subject_expr=spec.subject_expr, assign_target=spec.assign_target, call_suffix=suffix),), rationale=rationale)]
    def __call__(self): return self

_ReturnSwitchMode = _SwitchMode(label='return', _fn_default_return_annotation=lambda fn_return_ann: fn_return_ann, _fn_fold_consecutive_returns=lambda *, has_orelse_default, body, start_idx, end_idx, subject, enum_local_name, valid_members, arms, default_expr, default_raise: (end_idx, default_expr, default_raise) if has_orelse_default else _fold_consecutive_early_returns(body=body, start_idx=start_idx, subject=subject, enum_local_name=enum_local_name, valid_members=valid_members, arms=arms), _fn_render_consumer_statement=lambda *, indent, subject_expr, assign_target, call_suffix: f'{indent}return {subject_expr}{call_suffix}\n')
_AssignSwitchMode = _SwitchMode(label='assign', _fn_accepts_assign_target=lambda expected, candidate: not expected or candidate == expected, _fn_raw_method_stem=lambda spec: spec.assign_target.lstrip('_').lower() if spec.assign_target else spec.enclosing_fn_name.lstrip('_'))
def __dicttableswitchmode_accepts_lead(self, spec: _EnumSwitchSpec, tree: ast.Module, valid_members: frozenset[str]) -> bool:
    reps, _ = _dict_table_usage_rewriter(tree, table_name=spec.dict_name, method_name='_', exhaustive=valid_members.issubset(frozenset(m for arm in spec.arms for m in arm.members)), decl_line=spec.start_line, decl_end_line=spec.end_line)
    return bool(reps)
def __dicttableswitchmode_build_consumer_edits(self, *, snapshot: CodemodSourceSnapshot, consumer_parsed: ParsedModule, consumer_tree: ast.Module, spec: _EnumSwitchSpec, valid_members: frozenset[str], method_name: str, captured_params: Sequence[str], rationale: str) -> list[NominalSourceEdit]:
    edits: list[NominalSourceEdit] = []
    exhaustive = valid_members.issubset(frozenset(m for arm in spec.arms for m in arm.members))
    total_rewrites, any_unrewritten = 0, False
    for parsed in snapshot.parsed_modules:
        if spec.dict_name not in parsed.source or (mod_tree := as_ast(parsed.module, ast.Module)) is None: continue
        if (is_owner := (parsed.file_path == consumer_parsed.file_path)): local_name = spec.dict_name
        else:
            b = _bindings_for_parsed_module(parsed, parsed.module_name, parsed.file_path)
            b.collect_module(mod_tree)
            if not (active := _active_targets_in_module(parsed=parsed, bindings=b, specs_by_name={spec.dict_name: spec.dict_name}, dropped_by_module={consumer_parsed.module_name: frozenset({spec.dict_name})})):
                continue
            local_name = next(iter(active))
        reps, unrew = _dict_table_usage_rewriter(mod_tree, table_name=local_name, method_name=method_name, exhaustive=exhaustive, decl_line=spec.start_line if is_owner else -1, decl_end_line=spec.end_line if is_owner else -1)
        any_unrewritten = any_unrewritten or bool(unrew)
        if reps:
            total_rewrites += len(reps)
            edits.extend(_coalesce_line_span_edits(parsed.file_path, parsed.source, reps, frozenset(), rationale))
    NeedsInput.fail_if(total_rewrites == 0, f'No direct `{spec.dict_name}[x]` lookup callers found to rewrite.', NeededInput.PROOF)
    if not any_unrewritten and spec.dict_name not in _AllExportFinder.in_module(consumer_tree).all_names:
        edits.append(SourceSpanEdit.from_replacement_lines(file_path=consumer_parsed.file_path, start_line=spec.start_line, end_line=spec.end_line, replacement_lines=(), rationale=rationale))
    return edits
_DictTableSwitchMode = _SwitchMode(label='dict_table', _fn_raw_method_stem=lambda spec: spec.dict_name.lstrip('_').lower() if spec.dict_name else spec.enclosing_fn_name.lstrip('_'), _fn_estimated_net_loc=lambda span: -max(span, 2), _fn_accepts_lead=__dicttableswitchmode_accepts_lead, _fn_build_consumer_edits=__dicttableswitchmode_build_consumer_edits)
_RETURN_SWITCH_MODE = _ReturnSwitchMode()
_ASSIGN_SWITCH_MODE = _AssignSwitchMode()
_DICT_TABLE_SWITCH_MODE = _DictTableSwitchMode()

def _unparse_trimmed(node: ast.AST) -> str: return ast.unparse(node).strip()

def _extract_literal_container_items(node: ast.AST) -> tuple[ast.expr, ...] | None:
    match node:
        case ast.Set(elts=elts) | ast.Tuple(elts=elts) | ast.List(elts=elts): return tuple(elts)
        case ast.Call(func=ast.Name(id=callee), args=[only_arg], keywords=[]) if callee in _CONTAINER_CALL_NAMES: return _extract_literal_container_items(only_arg)
    return None

def _enum_member_attr(node: ast.AST, enum_local_name: str, valid_members: frozenset[str]) -> str | None:
    match node:
        case ast.Attribute(value=ast.Name(id=owner), attr=member) if owner == enum_local_name and member in valid_members: return member
    return None

def _parse_enum_test_clause(node: ast.expr, enum_local_name: str, valid_members: frozenset[str]) -> tuple[str, tuple[str, ...], bool] | None:
    match node:
        case ast.Compare(left=left, ops=[ast.Is() | ast.Eq() | ast.IsNot() | ast.NotEq() as op], comparators=[right]):
            neg = isinstance(op, (ast.IsNot, ast.NotEq))
            if (rm := _enum_member_attr(right, enum_local_name, valid_members)) is not None: return (_unparse_trimmed(left), (rm,), neg)
            if (lm := _enum_member_attr(left, enum_local_name, valid_members)) is not None: return (_unparse_trimmed(right), (lm,), neg)
        case ast.Compare(left=left, ops=[ast.In() | ast.NotIn() as op], comparators=[right]):
            if not (items := _extract_literal_container_items(right)): return None
            members: list[str] = []
            for item in items:
                if (m := _enum_member_attr(item, enum_local_name, valid_members)) is None: return None
                if m not in members: members.append(m)
            return (_unparse_trimmed(left), tuple(members), isinstance(op, ast.NotIn))
        case ast.BoolOp(op=ast.Or(), values=values):
            subject: str | None = None
            members = []
            for value in values:
                if (sub := _parse_enum_test_clause(value, enum_local_name, valid_members)) is None or sub[2]: return None
                if subject is None: subject = sub[0]
                elif subject != sub[0]: return None
                for m in sub[1]:
                    if m not in members: members.append(m)
            if subject is not None and members: return (subject, tuple(members), False)
    return None

def _extract_match_pattern(pattern: ast.pattern, enum_local_name: str, valid_members: frozenset[str]) -> tuple[tuple[str, ...], bool] | None:
    match pattern:
        case ast.MatchAs(pattern=None, name=None): return ((), True)
        case ast.MatchValue(value=val):
            return ((m,), False) if (m := _enum_member_attr(val, enum_local_name, valid_members)) is not None else None
        case ast.MatchOr(patterns=subs):
            members: list[str] = []
            for sub in subs:
                if (res := _extract_match_pattern(sub, enum_local_name, valid_members)) is None or res[1]: return None
                for m in res[0]:
                    if m not in members: members.append(m)
            return (tuple(members), False) if members else None
    return None

def _extract_dict_literal(node: ast.AST) -> ast.Dict | None:
    match node:
        case ast.Dict(): return node
        case ast.Call(func=ast.Name(id=callee), args=[only_arg], keywords=[]) if callee in _DICT_WRAPPER_CALL_NAMES: return _extract_dict_literal(only_arg)
    return None

def _extract_mapping_value_annotation(annotation: ast.AST) -> str:
    match annotation:
        case ast.Subscript(value=ast.Name(id='ClassVar'), slice=slc): return _extract_mapping_value_annotation(slc)
        case ast.Subscript(value=ast.Name(id=base), slice=slc) if base in _MAPPING_TYPE_NAMES:
            if (pair := _extract_literal_container_items(slc)) is not None and len(pair) == 2: return _unparse_trimmed(pair[1])
    return ''

def _dict_table_decl(stmt: ast.stmt) -> tuple[ast.Dict, str, str] | None:
    match stmt:
        case ast.Assign(targets=[ast.Name(id=tname)], value=val) if (d := _extract_dict_literal(val)) is not None: return (d, tname, '')
        case ast.AnnAssign(target=ast.Name(id=tname), annotation=ann, value=val) if val is not None and (d := _extract_dict_literal(val)) is not None:
            return (d, tname, _extract_mapping_value_annotation(ann))
    return None

def _inline_value_stmt(stmt: ast.stmt) -> tuple[_SwitchMode, str, ast.expr] | None:
    match stmt:
        case ast.Return(value=val) if val is not None: return (_RETURN_SWITCH_MODE, '', val)
        case ast.Assign(targets=[ast.Name(id=tname)], value=val): return (_ASSIGN_SWITCH_MODE, tname, val)
        case ast.AnnAssign(target=ast.Name(id=tname), value=val) if val is not None: return (_ASSIGN_SWITCH_MODE, tname, val)
    return None

def _inline_dict_lookup(expr: ast.expr) -> tuple[ast.Dict, ast.expr, ast.expr | None] | None:
    match expr:
        case ast.Subscript(value=val, slice=slc) if (d := _extract_dict_literal(val)) is not None: return (d, slc, None)
        case ast.Call(func=ast.Attribute(value=val, attr='get'), args=args, keywords=[]) if len(args) in {1, 2} and (d := _extract_dict_literal(val)) is not None:
            return (d, args[0], args[1] if len(args) == 2 else None)
    return None

def _matches_inline_switch_expr(expr: ast.expr, enum_local_name: str, valid_members: frozenset[str]) -> bool:
    if isinstance(expr, ast.IfExp): return _parse_enum_test_clause(expr.test, enum_local_name, valid_members) is not None
    return True if _inline_dict_lookup(expr) is not None else isinstance(expr, (ast.Compare, ast.BoolOp)) and _parse_enum_test_clause(expr, enum_local_name, valid_members) is not None

def _arg_names(args: ast.arguments) -> set[str]:
    names = {a.arg for a in (*args.posonlyargs, *args.args, *args.kwonlyargs)}
    if args.vararg is not None: names.add(args.vararg.arg)
    if args.kwarg is not None: names.add(args.kwarg.arg)
    return names

_FORBIDDEN_ARM_NODES: dict[type[ast.AST], str] = {ast.Yield: 'arm contains `yield`', ast.YieldFrom: 'arm contains `yield from`', ast.Await: 'arm contains `await`', ast.Break: 'arm contains `break`', ast.Continue: 'arm contains `continue`', ast.Nonlocal: 'arm contains `nonlocal`', ast.Global: 'arm contains `global`'}

def _scan_arm_safety_and_deps(nodes: Iterable[ast.AST]) -> tuple[list[str], set[str], str]:
    loaded: list[str] = []
    loaded_seen: set[str] = set()
    stored: set[str] = set()
    forbidden = ''
    def _merge_sub(sub_node: ast.AST, bound: set[str]) -> None:
        nonlocal forbidden
        sl, _, sf = _scan_arm_safety_and_deps((sub_node,))
        if sf and not forbidden: forbidden = sf
        for name in sl:
            if name not in bound and name not in loaded_seen:
                loaded_seen.add(name); loaded.append(name)
    def _scan_comp(gens: Sequence[ast.comprehension], elts: Sequence[ast.AST]) -> None:
        bound: set[str] = set()
        for g in gens:
            _merge_sub(g.iter, bound)
            bound.update(_scan_arm_safety_and_deps((g.target,))[1])
            for c in g.ifs: _merge_sub(c, bound)
        for e in elts: _merge_sub(e, bound)
    def _visit(node: ast.AST) -> None:
        nonlocal forbidden
        if (reason := _FORBIDDEN_ARM_NODES.get(type(node))) is not None:
            if not forbidden: forbidden = reason
            return
        match node:
            case ast.Name(id=name, ctx=ast.Load()):
                if name not in loaded_seen: loaded_seen.add(name); loaded.append(name)
            case ast.Name(id=name): stored.add(name)
            case ast.Call(func=ast.Name(id='super')):
                if not forbidden: forbidden = 'arm calls `super()`'
                visit_children(node, _visit)
            case ast.ListComp(generators=gs, elt=e) | ast.SetComp(generators=gs, elt=e) | ast.GeneratorExp(generators=gs, elt=e): _scan_comp(gs, (e,))
            case ast.DictComp(generators=gs, key=k, value=v): _scan_comp(gs, (k, v))
            case ast.Lambda(args=args, body=body): _merge_sub(body, _arg_names(args))
            case _: visit_children(node, _visit)
    for root in nodes: _visit(root)
    return (loaded, stored, forbidden)

def _collect_bound_names_in_stmts(stmts: Iterable[ast.stmt]) -> set[str]:
    names: set[str] = set()
    def _visit(node: ast.AST) -> None:
        match node:
            case ast.FunctionDef(name=n) | ast.AsyncFunctionDef(name=n) | ast.ClassDef(name=n): names.add(n)
            case ast.Name(id=n, ctx=ctx) if not isinstance(ctx, ast.Load): names.add(n)
            case ast.ExceptHandler(name=n):
                if n: names.add(n)
                visit_children(node, _visit)
            case _: visit_children(node, _visit)
    for stmt in stmts: _visit(stmt)
    return names

def _locate_enclosing_scope(tree: ast.Module, target_line: int) -> tuple[list[ast.stmt], int, ast.FunctionDef | ast.AsyncFunctionDef | None] | None:
    def _scan(body: list[ast.stmt], cur_fn: ast.FunctionDef | ast.AsyncFunctionDef | None) -> tuple[list[ast.stmt], int, ast.FunctionDef | ast.AsyncFunctionDef | None] | None:
        for idx, stmt in enumerate(body):
            s_start = statement_start_line(stmt)
            if stmt.lineno == target_line or s_start == target_line: return (body, idx, cur_fn)
            if not (s_start <= target_line <= (stmt.end_lineno or stmt.lineno)): continue
            match stmt:
                case ast.FunctionDef() | ast.AsyncFunctionDef():
                    if (res := _scan(stmt.body, stmt)) is not None: return res
                case ast.ClassDef():
                    if (res := _scan(stmt.body, cur_fn)) is not None: return res
                case ast.If(body=b, orelse=o) | ast.For(body=b, orelse=o) | ast.AsyncFor(body=b, orelse=o) | ast.While(body=b, orelse=o):
                    if (res := _scan(b, cur_fn) or _scan(o, cur_fn)) is not None: return res
                case ast.With(body=b) | ast.AsyncWith(body=b):
                    if (res := _scan(b, cur_fn)) is not None: return res
                case ast.Try(body=b, handlers=hs, orelse=o, finalbody=f) | ast.TryStar(body=b, handlers=hs, orelse=o, finalbody=f):
                    for sub in (b, *(h.body for h in hs), o, f):
                        if (res := _scan(sub, cur_fn)) is not None: return res
                case ast.Match(cases=cases):
                    for c in cases:
                        if (res := _scan(c.body, cur_fn)) is not None: return res
        return None
    return _scan(tree.body, None)

def _collect_enum_members(class_node: ast.ClassDef) -> tuple[str, ...]:
    members: list[str] = []
    for stmt in class_node.body:
        match stmt:
            case ast.Assign(targets=[ast.Name(id=n)]) if not n.startswith('_'): members.append(n)
            case ast.AnnAssign(target=ast.Name(id=n), value=val) if val is not None and not n.startswith('_'): members.append(n)
    return tuple(members)

@dataclass(frozen=True)
class _EnumSwitchArm:
    members: tuple[str, ...]
    negated: bool
    value_expr: ast.expr | None
    raise_node: ast.Raise | None = None

@dataclass(frozen=True)
class _EnumSwitchSpec:
    mode: _SwitchMode
    subject_expr: str
    arms: tuple[_EnumSwitchArm, ...]
    default_expr: ast.expr | None
    default_raise: ast.Raise | None
    start_line: int
    end_line: int
    indent: str
    assign_target: str = ''
    dict_name: str = ''
    dict_value_ann: str = ''
    return_ann: str = ''
    is_whole_fn_body: bool = False
    enclosing_fn_name: str = ''
    fn_local_names: frozenset[str] = frozenset()
    fn_param_anns: Mapping[str, str] = None  # type: ignore[assignment]
    def all_body_nodes(self) -> tuple[ast.AST, ...]:
        nodes: list[ast.AST] = [n for arm in self.arms for n in (arm.value_expr, arm.raise_node) if n is not None]
        if self.default_expr is not None: nodes.append(self.default_expr)
        if self.default_raise is not None: nodes.append(self.default_raise)
        return tuple(nodes)
    def single_bool_predicate_condition(self, enum_name: str) -> str | None:
        if len(self.arms) != 1 or not isinstance(self.arms[0].value_expr, ast.Constant) or not isinstance(self.default_expr, ast.Constant): return None
        ab, db = self.arms[0].value_expr.value, self.default_expr.value
        return _render_enum_condition(enum_name, self.arms[0].members, self.arms[0].negated if ab else not self.arms[0].negated) if isinstance(ab, bool) and isinstance(db, bool) and (ab != db) else None

def _build_switch_spec(*, mode: _SwitchMode, subject_expr: str, arms: tuple[_EnumSwitchArm, ...], default_expr: ast.expr | None, default_raise: ast.Raise | None, start_line: int, end_line: int, indent: str, enclosing_fn: ast.FunctionDef | ast.AsyncFunctionDef | None, is_whole_fn_body: bool, assign_target: str='', dict_name: str='', dict_value_ann: str='', return_ann_override: str='') -> _EnumSwitchSpec:
    fn_ret_ann = _unparse_trimmed(enclosing_fn.returns) if enclosing_fn is not None and enclosing_fn.returns is not None else ''
    ret_ann = return_ann_override or (mode.default_return_annotation(fn_ret_ann) if is_whole_fn_body else '')
    fn_locals = frozenset(_arg_names(enclosing_fn.args) | _collect_bound_names_in_stmts(enclosing_fn.body)) if enclosing_fn is not None else frozenset()
    fn_param_anns = {a.arg: _unparse_trimmed(a.annotation) for a in (*enclosing_fn.args.posonlyargs, *enclosing_fn.args.args, *enclosing_fn.args.kwonlyargs) if a.annotation is not None} if enclosing_fn is not None else {}
    return _EnumSwitchSpec(mode=mode, subject_expr=subject_expr, arms=arms, default_expr=default_expr, default_raise=default_raise, start_line=start_line, end_line=end_line, indent=indent, assign_target=assign_target, dict_name=dict_name, dict_value_ann=dict_value_ann, return_ann=ret_ann, is_whole_fn_body=is_whole_fn_body, enclosing_fn_name=enclosing_fn.name if enclosing_fn is not None else '', fn_local_names=fn_locals, fn_param_anns=fn_param_anns)

def _dict_table_usage_rewriter(root: ast.AST, table_name: str, method_name: str, exhaustive: bool, decl_line: int, decl_end_line: int) -> tuple[list[_TextSpanEdit], list[int]]:
    replacements: list[_TextSpanEdit] = []
    unrewritten: list[int] = []
    handled: set[int] = set()
    def _record(node: ast.expr, subj: str) -> None:
        if node.end_lineno == node.lineno and node.end_col_offset is not None:
            replacements.append(_TextSpanEdit(lineno=node.lineno, col_offset=node.col_offset, end_col_offset=node.end_col_offset, replacement=f'{subj}.{method_name}'))
    def _visit(node: ast.AST) -> None:
        match node:
            case ast.Subscript(value=val, slice=slc, ctx=ast.Load()) if name_id(val) == table_name:
                handled.add(id(val)); _visit(slc); _record(node, _unparse_trimmed(slc)); return
            case ast.Call(func=ast.Attribute(value=val, attr='get'), args=[arg], keywords=[]) if exhaustive and name_id(val) == table_name:
                handled.add(id(val)); _visit(arg); _record(node, _unparse_trimmed(arg)); return
            case ast.Name(id=nm) if nm == table_name and id(node) not in handled and not (decl_line <= node.lineno <= decl_end_line):
                unrewritten.append(node.lineno); return
        visit_children(node, _visit)
    _visit(root)
    return (replacements, unrewritten)

def _is_enum_class(snapshot: CodemodSourceSnapshot, cls_obj: OverlapClass) -> bool:
    lineage: list[str] = [cls_obj.symbol]
    try: lineage.extend(sym for sym in snapshot.class_overlap_verdicts.linearized(cls_obj.symbol) if sym != cls_obj.symbol)
    except (ValueError, NeedsInput): lineage.extend(cls_obj.facts.resolved_base_symbols)
    return any(sym.rsplit('.', 1)[-1] in _ENUM_BASE_NAMES for sym in (*lineage, *cls_obj.facts.declared_base_names))

def _enum_local_name_in_module(enum_cls: OverlapClass, consumer_parsed: ParsedModule, consumer_bindings: _TopLevelBindingsCollector) -> str | None:
    if consumer_parsed.file_path == enum_cls.file_path: return enum_cls.facts.simple_name
    active = _active_targets_in_module(parsed=consumer_parsed, bindings=consumer_bindings, specs_by_name={enum_cls.facts.simple_name: enum_cls.facts.simple_name}, dropped_by_module={enum_cls.facts.module_name: frozenset({enum_cls.facts.simple_name})})
    return next(iter(active)) if active else None

def _line_indent(source_lines: Sequence[str], lineno: int) -> str: return (line := source_lines[lineno - 1])[:len(line) - len(line.lstrip(' '))]

def _extract_dict_arms(dict_node: ast.Dict, enum_local_name: str, valid_members: frozenset[str]) -> tuple[_EnumSwitchArm, ...] | None:
    if len(dict_node.keys) < 2: return None
    arms: list[_EnumSwitchArm] = []
    seen: set[str] = set()
    for key, val in zip(dict_node.keys, dict_node.values, strict=True):
        if key is None or (m := _enum_member_attr(key, enum_local_name, valid_members)) is None or m in seen: return None
        seen.add(m)
        arms.append(_EnumSwitchArm(members=(m,), negated=False, value_expr=val))
    return tuple(arms)

def _extract_single_arm_outcome(body: Sequence[ast.stmt], expected_mode: _SwitchMode | None, expected_assign_target: str) -> tuple[_SwitchMode | None, str, ast.expr | None, ast.Raise | None] | None:
    if len(body) != 1: return None
    if (iv := _inline_value_stmt(body[0])) is not None:
        mode, target, val_expr = iv
        return None if expected_mode is not None and expected_mode != mode else None if not mode.accepts_assign_target(expected_assign_target, target) else (mode, target, val_expr, None)
    return (expected_mode, expected_assign_target, None, body[0]) if isinstance(body[0], ast.Raise) else None

def _extract_inline_expr_switch(*, stmt: ast.stmt, mode: _SwitchMode, expr: ast.expr, assign_target: str, enum_local_name: str, valid_members: frozenset[str], indent: str, enclosing_fn: ast.FunctionDef | ast.AsyncFunctionDef | None, is_whole: bool) -> _EnumSwitchSpec | None:
    start_ln, end_ln = statement_start_line(stmt), stmt.end_lineno or stmt.lineno
    if isinstance(expr, ast.IfExp) and (parsed := _parse_enum_test_clause(expr.test, enum_local_name, valid_members)) is not None:
        return _build_switch_spec(mode=mode, subject_expr=parsed[0], arms=(_EnumSwitchArm(members=parsed[1], negated=parsed[2], value_expr=expr.body),), default_expr=expr.orelse, default_raise=None, start_line=start_ln, end_line=end_ln, indent=indent, enclosing_fn=enclosing_fn, is_whole_fn_body=is_whole, assign_target=assign_target)
    if (dl := _inline_dict_lookup(expr)) is not None and (arms := _extract_dict_arms(dl[0], enum_local_name, valid_members)) is not None:
        return _build_switch_spec(mode=mode, subject_expr=_unparse_trimmed(dl[1]), arms=arms, default_expr=dl[2], default_raise=None, start_line=start_ln, end_line=end_ln, indent=indent, enclosing_fn=enclosing_fn, is_whole_fn_body=is_whole, assign_target=assign_target)
    if isinstance(expr, (ast.Compare, ast.BoolOp)) and (parsed := _parse_enum_test_clause(expr, enum_local_name, valid_members)) is not None:
        return _build_switch_spec(mode=mode, subject_expr=parsed[0], arms=(_EnumSwitchArm(members=parsed[1], negated=parsed[2], value_expr=ast.Constant(value=True)),), default_expr=ast.Constant(value=False), default_raise=None, start_line=start_ln, end_line=end_ln, indent=indent, enclosing_fn=enclosing_fn, is_whole_fn_body=is_whole, assign_target=assign_target, return_ann_override='bool')
    return None

def _extract_switch_spec(consumer_parsed: ParsedModule, tree: ast.Module, switch_line: int, enum_local_name: str, valid_members: frozenset[str]) -> _EnumSwitchSpec:
    NeedsInput.fail_if((located := _locate_enclosing_scope(tree, switch_line)) is None, f'No statement found at {consumer_parsed.file_path}:{switch_line}.', NeededInput.OWNER_PICK)
    body, idx, enc_fn = located
    stmt = body[idx]
    indent = _line_indent(consumer_parsed.source.splitlines(), statement_start_line(stmt))
    is_whole_single = enc_fn is not None and body is enc_fn.body and idx == 0 and len(body) == 1
    if enc_fn is None and (dt := _dict_table_decl(stmt)) is not None:
        d_node, d_name, d_ann = dt
        NeedsInput.fail_if((arms := _extract_dict_arms(d_node, enum_local_name, valid_members)) is None, f'Dict `{d_name}` at line {switch_line} is not a pure `{enum_local_name}`-keyed literal map.', NeededInput.SOURCE_CHANGE)
        return _build_switch_spec(mode=_DICT_TABLE_SWITCH_MODE, subject_expr='', arms=arms, default_expr=None, default_raise=None, start_line=statement_start_line(stmt), end_line=stmt.end_lineno or stmt.lineno, indent=indent, enclosing_fn=None, is_whole_fn_body=False, dict_name=d_name, dict_value_ann=d_ann, return_ann_override=d_ann)
    if (iv := _inline_value_stmt(stmt)) is not None:
        if (spec := _extract_inline_expr_switch(stmt=stmt, mode=iv[0], expr=iv[2], assign_target=iv[1], enum_local_name=enum_local_name, valid_members=valid_members, indent=indent, enclosing_fn=enc_fn, is_whole=is_whole_single)) is not None:
            return spec
    if isinstance(stmt, ast.Match):
        mode: _SwitchMode | None = None
        assign_target, arms_list = '', []
        default_expr, default_raise = None, None
        for case in stmt.cases:
            NeedsInput.fail_if(case.guard is not None, f'`match` case at line {stmt.lineno} has a guard; cannot push mechanically.', NeededInput.PROOF)
            NeedsInput.fail_if((parsed := _extract_match_pattern(case.pattern, enum_local_name, valid_members)) is None, f'`match` case at line {stmt.lineno} does not match pure `{enum_local_name}` members.', NeededInput.SOURCE_CHANGE)
            NeedsInput.fail_if((outcome := _extract_single_arm_outcome(case.body, mode, assign_target)) is None, f'`match` case body at line {stmt.lineno} is not a single return/assignment/raise.', NeededInput.SOURCE_CHANGE)
            mode, assign_target, val_expr, raise_node = outcome
            if parsed[1]: default_expr, default_raise = val_expr, raise_node
            else: arms_list.append(_EnumSwitchArm(members=parsed[0], negated=False, value_expr=val_expr, raise_node=raise_node))
        NeedsInput.fail_if(not arms_list or mode is None, f'`match` at line {stmt.lineno} has no pushable value arms.', NeededInput.SOURCE_CHANGE)
        return _build_switch_spec(mode=mode, subject_expr=_unparse_trimmed(stmt.subject), arms=tuple(arms_list), default_expr=default_expr, default_raise=default_raise, start_line=statement_start_line(stmt), end_line=stmt.end_lineno or stmt.lineno, indent=indent, enclosing_fn=enc_fn, is_whole_fn_body=is_whole_single, assign_target=assign_target)
    if isinstance(stmt, ast.If):
        subject: str | None = None
        mode = None
        assign_target, arms_list = '', []
        default_expr, default_raise = None, None
        cur: ast.If | None = stmt
        has_orelse_default = False
        while cur is not None:
            NeedsInput.fail_if((parsed := _parse_enum_test_clause(cur.test, enum_local_name, valid_members)) is None, f'`if` condition at line {cur.lineno} is not a pure `{enum_local_name}` comparison.', NeededInput.SOURCE_CHANGE)
            if subject is None: subject = parsed[0]
            else: NeedsInput.fail_if(subject != parsed[0], f'`if`/`elif` chain mixes subjects `{subject}` and `{parsed[0]}`.', NeededInput.PROOF)
            NeedsInput.fail_if((outcome := _extract_single_arm_outcome(cur.body, mode, assign_target)) is None, f'`if` arm at line {cur.lineno} is not a single return/assignment/raise.', NeededInput.SOURCE_CHANGE)
            mode, assign_target, val_expr, raise_node = outcome
            arms_list.append(_EnumSwitchArm(members=parsed[1], negated=parsed[2], value_expr=val_expr, raise_node=raise_node))
            if not cur.orelse: cur = None
            elif len(cur.orelse) == 1 and isinstance(cur.orelse[0], ast.If): cur = cur.orelse[0]
            else:
                NeedsInput.fail_if((eo := _extract_single_arm_outcome(cur.orelse, mode, assign_target)) is None, f'`else` arm at line {cur.orelse[0].lineno} is not a single return/assignment/raise.', NeededInput.SOURCE_CHANGE)
                mode, assign_target, default_expr, default_raise = eo
                has_orelse_default, cur = True, None
        NeedsInput.fail_if(subject is None or not arms_list or mode is None, f'`if` chain at line {stmt.lineno} has no pushable value arms.', NeededInput.SOURCE_CHANGE)
        end_idx, default_expr, default_raise = mode.fold_consecutive_returns(has_orelse_default=has_orelse_default, body=body, start_idx=idx, end_idx=idx, subject=subject, enum_local_name=enum_local_name, valid_members=valid_members, arms=arms_list, default_expr=default_expr, default_raise=default_raise)
        covered = set().union(*(valid_members - set(a.members) if a.negated else set(a.members) for a in arms_list))
        NeedsInput.fail_if(default_expr is None and default_raise is None and not valid_members.issubset(covered), f'`if` switch on `{enum_local_name}` at line {stmt.lineno} neither covers all members nor has a default fallback.', NeededInput.PROOF)
        end_stmt = body[end_idx]
        is_whole = enc_fn is not None and body is enc_fn.body and idx == 0 and end_idx == len(body) - 1
        return _build_switch_spec(mode=mode, subject_expr=subject, arms=tuple(arms_list), default_expr=default_expr, default_raise=default_raise, start_line=statement_start_line(stmt), end_line=end_stmt.end_lineno or end_stmt.lineno, indent=indent, enclosing_fn=enc_fn, is_whole_fn_body=is_whole, assign_target=assign_target)
    raise NeedsInput(f'Statement at {consumer_parsed.file_path}:{switch_line} is not a supported `{enum_local_name}` switch or dict facade.', NeededInput.SOURCE_CHANGE)

def _fold_consecutive_early_returns(*, body: list[ast.stmt], start_idx: int, subject: str, enum_local_name: str, valid_members: frozenset[str], arms: list[_EnumSwitchArm]) -> tuple[int, ast.expr | None, ast.Raise | None]:
    end_idx, default_expr, default_raise = start_idx, None, None
    cursor = start_idx + 1
    while cursor < len(body):
        if isinstance((cur_stmt := body[cursor]), ast.If):
            if cur_stmt.orelse or (parsed := _parse_enum_test_clause(cur_stmt.test, enum_local_name, valid_members)) is None or parsed[0] != subject or (outcome := _extract_single_arm_outcome(cur_stmt.body, _RETURN_SWITCH_MODE, '')) is None:
                break
            arms.append(_EnumSwitchArm(members=parsed[1], negated=parsed[2], value_expr=outcome[2], raise_node=outcome[3]))
            end_idx = cursor; cursor += 1; continue
        if isinstance(cur_stmt, ast.Return) and cur_stmt.value is not None: default_expr, end_idx = cur_stmt.value, cursor
        elif isinstance(cur_stmt, ast.Raise): default_raise, end_idx = cur_stmt, cursor
        break
    return (end_idx, default_expr, default_raise)

def _derive_method_name(spec: _EnumSwitchSpec, enum_cls: OverlapClass, existing_members: frozenset[str], requested_name: str) -> str:
    if requested_name:
        NeedsInput.fail_if(not _IDENTIFIER_RE.match(requested_name), f'Invalid method name `{requested_name}`.', NeededInput.OWNER_PICK)
        NeedsInput.fail_if(requested_name in existing_members, f'`{enum_cls.qualname}` already declares `{requested_name}`.', NeededInput.OWNER_PICK)
        return requested_name
    enum_snake = _CAMEL_TO_SNAKE_RE.sub('_', enum_cls.facts.simple_name).lower()
    raw = spec.mode.raw_method_stem(spec)
    if raw.startswith(f'{enum_snake}_') and len(raw) > len(enum_snake) + 1: raw = raw[len(enum_snake) + 1:]
    elif raw.endswith(f'_{enum_snake}') and len(raw) > len(enum_snake) + 1: raw = raw[:-(len(enum_snake) + 1)]
    if '_for_' in raw and (prefix := raw.split('_for_', 1)[0]) and _IDENTIFIER_RE.match(prefix): raw = prefix
    if not raw or not _IDENTIFIER_RE.match(raw): raw = 'resolved_value'
    if raw not in existing_members: return raw
    for idx in range(2, 20):
        if (cand := f'{raw}_{idx}') not in existing_members: return cand
    raise NeedsInput(f'Cannot derive a non-colliding method name on `{enum_cls.qualname}`.', NeededInput.OWNER_PICK)

def _import_origin_module(target_name: str, nodes: Sequence[ast.Import | ast.ImportFrom]) -> str:
    for node in nodes:
        if isinstance(node, ast.Import):
            for a in node.names:
                if (a.asname or a.name.split('.', 1)[0]) == target_name: return a.name
        elif isinstance(node, ast.ImportFrom):
            for a in node.names:
                if (a.asname or a.name) == target_name: return node.module or ''
    return ''

def _imported_module_depends_on(snapshot: CodemodSourceSnapshot, source_mod: str, target_mod: str) -> bool:
    if source_mod == target_mod: return True
    if (edges := snapshot.module_import_graph.imported_modules_by_module) is None: return False
    visited, stack = set(), [source_mod]
    while stack:
        if (cur := stack.pop()) in visited: continue
        visited.add(cur)
        for dep in edges.get(cur, ()):
            if dep == target_mod: return True
            if dep not in visited: stack.append(dep)
    return False

def _render_enum_condition(enum_name: str, members: tuple[str, ...], negated: bool) -> str:
    return f"self {('is not' if negated else 'is')} {enum_name}.{members[0]}" if len(members) == 1 else f"self {('not in' if negated else 'in')} {{{', '.join(f'{enum_name}.{m}' for m in members)}}}"

def _rename_node_source(node: ast.AST, rename_map: Mapping[str, str], *, is_expr: bool) -> str:
    if not rename_map: return _unparse_trimmed(node)
    cloned: ast.AST = ast.parse(ast.unparse(node), mode='eval').body if is_expr else ast.parse(ast.unparse(node)).body[0]
    for sub in ast.walk(cloned):
        if isinstance(sub, ast.Name) and (rep := rename_map.get(sub.id)) is not None: sub.id = rep
    return _unparse_trimmed(cloned)

def _annotation_is_bound_in_enum_module(ann_text: str, *, same_file: bool, enum_bindings: _TopLevelBindingsCollector) -> bool:
    if not ann_text: return False
    if same_file: return True
    try: expr = ast.parse(ann_text, mode='eval').body
    except SyntaxError: return False
    return all(name in _BUILTIN_NAMES or name in enum_bindings.all_bound for name in _scan_arm_safety_and_deps((expr,))[0])

def _render_enum_method_lines(*, enum_cls: OverlapClass, spec: _EnumSwitchSpec, method_name: str, captured_params: Sequence[str], class_indent: str, same_file: bool, enum_bindings: _TopLevelBindingsCollector) -> tuple[str, ...]:
    enum_name, m_ind, b_ind = enum_cls.facts.simple_name, f'{class_indent}{_INDENT}', f'{class_indent}{_INDENT}{_INDENT}'
    ret_ann = spec.return_ann if _annotation_is_bound_in_enum_module(spec.return_ann, same_file=same_file, enum_bindings=enum_bindings) else ''
    ret_suffix = f' -> {ret_ann}' if ret_ann else ''
    used = set(captured_params) | {'self'}
    rename_map: dict[str, str] = {}
    for reserved, base in (('self', 'owner'), ('cls', 'owner_cls')):
        if reserved in captured_params:
            cand, idx = base, 2
            while cand in used: cand, idx = f'{base}_{idx}', idx + 1
            rename_map[reserved] = cand; used.add(cand)
    lines: list[str] = ['']
    if not captured_params:
        lines.extend((f'{m_ind}@property', f'{m_ind}def {method_name}(self){ret_suffix}:'))
    else:
        parts = ['self']
        for p in captured_params:
            raw_ann = spec.fn_param_anns.get(p, '')
            ann = raw_ann if _annotation_is_bound_in_enum_module(raw_ann, same_file=same_file, enum_bindings=enum_bindings) else ''
            parts.append(f'{rename_map.get(p, p)}: {ann}' if ann else rename_map.get(p, p))
        lines.append(f"{m_ind}def {method_name}({', '.join(parts)}){ret_suffix}:")
    if (bool_cond := spec.single_bool_predicate_condition(enum_name)) is not None:
        lines.append(f'{b_ind}return {bool_cond}')
        return tuple(f'{line}\n' for line in lines)
    for idx, arm in enumerate(spec.arms):
        lines.append(f"{b_ind}{('if' if idx == 0 else 'elif')} {_render_enum_condition(enum_name, arm.members, arm.negated)}:")
        if arm.raise_node is not None: lines.append(f'{b_ind}{_INDENT}{_rename_node_source(arm.raise_node, rename_map, is_expr=False)}')
        elif arm.value_expr is not None: lines.append(f'{b_ind}{_INDENT}return {_rename_node_source(arm.value_expr, rename_map, is_expr=True)}')
    if spec.default_raise is not None: lines.append(f'{b_ind}{_rename_node_source(spec.default_raise, rename_map, is_expr=False)}')
    elif spec.default_expr is not None: lines.append(f'{b_ind}return {_rename_node_source(spec.default_expr, rename_map, is_expr=True)}')
    else: lines.append(f'{b_ind}raise KeyError(self)')
    return tuple(f'{line}\n' for line in lines)

@dataclass(frozen=True, kw_only=True)
class PushEnumSwitchToOwnerOperation(RepositorySourceReprovedOperation):
    consumer_file_path: str
    switch_line: int
    method_name: str = ''
    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[NominalSourceEdit, ...]:
        if not _is_enum_class(snapshot, (enum_cls := OverlapClass.require(snapshot, self.target))): raise NeedsInput(f'`{enum_cls.qualname}` is not an `Enum` class.', NeededInput.OWNER_PICK)
        parsed_by_path = {m.file_path: m for m in snapshot.parsed_modules}
        enum_parsed = parsed_by_path[enum_cls.file_path]
        consumer_parsed = NeedsInput.require_some(parsed_by_path.get(self.consumer_file_path), f'Consumer file `{self.consumer_file_path}` is not in the active snapshot.', NeededInput.OWNER_PICK)
        enum_tree, consumer_tree = as_ast(enum_parsed.module, ast.Module), as_ast(consumer_parsed.module, ast.Module)
        NeedsInput.fail_if(enum_tree is None or consumer_tree is None, 'Could not parse module AST.', NeededInput.PROOF)
        enum_bindings = _bindings_for_parsed_module(enum_parsed, enum_parsed.module_name, enum_cls.file_path)
        enum_bindings.collect_module(enum_tree)
        consumer_bindings = _bindings_for_parsed_module(consumer_parsed, consumer_parsed.module_name, consumer_parsed.file_path)
        consumer_bindings.collect_module(consumer_tree)
        if (enum_local := _enum_local_name_in_module(enum_cls, consumer_parsed, consumer_bindings)) is None:
            raise NeedsInput(f'`{enum_cls.qualname}` is not directly bound in `{consumer_parsed.file_path}`.', NeededInput.PROOF)
        if len((valid_members := frozenset(_collect_enum_members(enum_cls.node)))) < 2: raise NeedsInput(f'`{enum_cls.qualname}` declares fewer than 2 enum members.', NeededInput.SOURCE_CHANGE)
        spec = _extract_switch_spec(consumer_parsed=consumer_parsed, tree=consumer_tree, switch_line=self.switch_line, enum_local_name=enum_local, valid_members=valid_members)
        if consumer_parsed.file_path == enum_cls.file_path and enum_cls.node.lineno <= spec.start_line <= (enum_cls.node.end_lineno or enum_cls.node.lineno):
            raise NeedsInput(f'Switch at line {spec.start_line} is already inside `{enum_cls.qualname}`.', NeededInput.SOURCE_CHANGE)
        method_name = _derive_method_name(spec, enum_cls, frozenset(_declared_member_names(enum_cls.node)) | valid_members, self.method_name)
        loaded_names, stored_names, forbidden_reason = _scan_arm_safety_and_deps(spec.all_body_nodes())
        NeedsInput.fail_if(forbidden_reason, f'Cannot push enum switch at line {spec.start_line}: {forbidden_reason}.', NeededInput.PROOF)
        captured_params: list[str] = []
        needed_imports: list[str] = []
        needed_import_seen: set[str] = set()
        same_file = consumer_parsed.file_path == enum_cls.file_path
        ignored = _BUILTIN_NAMES | {enum_local, enum_cls.facts.simple_name}
        for name in loaded_names:
            if name in ignored: continue
            if name in spec.fn_local_names:
                NeedsInput.fail_if(name in stored_names, f'Switch arm mutates enclosing local `{name}`; cannot push cleanly.', NeededInput.PROOF)
                if name not in captured_params: captured_params.append(name)
                continue
            if same_file or name in enum_bindings.all_bound: continue
            if (import_stmt := consumer_bindings.import_stmt_by_name.get(name)) is not None:
                if (orig_mod := _import_origin_module(name, consumer_bindings.import_nodes)) and _imported_module_depends_on(snapshot, orig_mod, enum_cls.facts.module_name):
                    raise NeedsInput(f'Pushing switch onto `{enum_cls.qualname}` would introduce an import cycle via `{orig_mod}`.', NeededInput.PROOF)
                if import_stmt not in needed_import_seen: needed_import_seen.add(import_stmt); needed_imports.append(import_stmt)
                continue
            raise NeedsInput(f'Switch arm references consumer-module symbol `{name}` not available in `{enum_cls.facts.module_name}`.', NeededInput.PROOF)
        rationale = self.rationale_text(f'Pushes external `{enum_cls.facts.simple_name}` switch at {consumer_parsed.file_path}:{spec.start_line} onto `{enum_cls.qualname}.{method_name}` (IMPL-2).')
        _, e_end = _class_line_bounds(enum_cls.node)
        method_lines = _render_enum_method_lines(enum_cls=enum_cls, spec=spec, method_name=method_name, captured_params=tuple(captured_params), class_indent=_line_indent(enum_parsed.source.splitlines(), enum_cls.node.lineno), same_file=same_file, enum_bindings=enum_bindings)
        edits: list[NominalSourceEdit] = [SourceInsertion(file_path=enum_cls.file_path, insertion_line=e_end + 1, inserted_lines=method_lines, layer=SourceInsertionLayer.CLASS_MEMBER, declared_member_names=(method_name,), rationale=rationale)]
        if needed_imports: edits.append(_append_import_lines_edit(enum_cls.file_path, enum_parsed.source, enum_tree, enum_bindings.import_nodes, tuple(needed_imports), frozenset(), rationale))
        edits.extend(spec.mode.build_consumer_edits(snapshot=snapshot, consumer_parsed=consumer_parsed, consumer_tree=consumer_tree, spec=spec, valid_members=valid_members, method_name=method_name, captured_params=tuple(captured_params), rationale=rationale))
        return tuple(edits)

def _find_enum_target_for_finding(snapshot: CodemodSourceSnapshot, finding: RefactorFinding) -> OverlapClass | None:
    auth = finding.authority_evidence
    for loc in (*((auth,) if auth is not None else ()), *finding.evidence):
        for sym, facts in snapshot.overlap_class_index.classes_by_symbol.items():
            if facts.file_path == loc.file_path and facts.line == loc.line:
                try: cls_obj = OverlapClass.for_symbol(snapshot, sym)
                except ValueError: continue
                if _is_enum_class(snapshot, cls_obj): return cls_obj
    return None

def _collect_switch_lines(root: ast.AST, enum_local_name: str, valid_members: frozenset[str], *, include_returns: bool, skip_range: tuple[int, int] | None=None) -> list[int]:
    lines: list[int] = []
    seen: set[int] = set()
    def _add(line: int) -> None:
        if not (skip_range is not None and skip_range[0] <= line <= skip_range[1]) and line not in seen:
            seen.add(line); lines.append(line)
    def _visit(node: ast.AST) -> None:
        match node:
            case ast.If():
                if _parse_enum_test_clause(node.test, enum_local_name, valid_members) is not None: _add(node.lineno); return
            case ast.Match():
                if any(_extract_match_pattern(c.pattern, enum_local_name, valid_members) is not None for c in node.cases): _add(node.lineno); return
            case ast.Return(value=val) if include_returns and val is not None:
                if _matches_inline_switch_expr(val, enum_local_name, valid_members): _add(node.lineno)
                return
        visit_children(node, _visit)
    _visit(root)
    return lines

def evaluate_enum_switch_finding(synthesizer: FindingRecipeSynthesizer, finding: RefactorFinding, context: CodemodSelectorContext) -> FindingRecipeEvaluation | None:
    if (enum_cls := _find_enum_target_for_finding((snapshot := context.execution_snapshot()), finding)) is None or len((valid_members := frozenset(_collect_enum_members(enum_cls.node)))) < 2: return None
    parsed_by_path = {m.file_path: m for m in snapshot.parsed_modules}
    enum_target = SourceRewriteTarget.for_symbol(enum_cls.file_path, enum_cls.qualname)
    candidate_sites: list[tuple[str, int]] = []
    seen_sites: set[tuple[str, int]] = set()
    proj_ev = finding.projection_evidence
    for loc in (*((proj_ev,) if proj_ev is not None else ()), *finding.evidence):
        if loc.file_path == enum_cls.file_path and loc.line == enum_cls.node.lineno or (parsed := parsed_by_path.get(loc.file_path)) is None or (mod_tree := as_ast(parsed.module, ast.Module)) is None: continue
        bindings = _bindings_for_parsed_module(parsed, parsed.module_name, parsed.file_path)
        bindings.collect_module(mod_tree)
        if (enum_local := _enum_local_name_in_module(enum_cls, parsed, bindings)) is None: continue
        if (key := (loc.file_path, loc.line)) not in seen_sites: seen_sites.add(key); candidate_sites.append(key)
        if (located := _locate_enclosing_scope(mod_tree, loc.line)) is not None:
            for sline in _collect_switch_lines(located[0][located[1]], enum_local, valid_members, include_returns=True):
                if (skey := (loc.file_path, sline)) not in seen_sites: seen_sites.add(skey); candidate_sites.append(skey)
    proved_ops: list[PushEnumSwitchToOwnerOperation] = []
    used_method_names: set[str] = set()
    covered: dict[str, list[tuple[int, int]]] = {}
    for c_file, s_line in sorted(candidate_sites):
        if any(lo <= s_line <= hi for lo, hi in covered.get(c_file, ())): continue
        try: PushEnumSwitchToOwnerOperation(target=enum_target, consumer_file_path=c_file, switch_line=s_line).source_edits_from_snapshot(snapshot)
        except NeedsInput: continue
        if (mod_tree := as_ast((parsed := parsed_by_path[c_file]).module, ast.Module)) is None: continue
        bindings = _bindings_for_parsed_module(parsed, parsed.module_name, parsed.file_path)
        bindings.collect_module(mod_tree)
        if (enum_local := _enum_local_name_in_module(enum_cls, parsed, bindings)) is None: continue
        spec = _extract_switch_spec(parsed, mod_tree, s_line, enum_local, valid_members)
        if any(not (spec.end_line < lo or spec.start_line > hi) for lo, hi in covered.get(c_file, ())): continue
        covered.setdefault(c_file, []).append((spec.start_line, spec.end_line))
        mname = _derive_method_name(spec, enum_cls, frozenset(_declared_member_names(enum_cls.node)) | valid_members | used_method_names, '')
        used_method_names.add(mname)
        proved_ops.append(PushEnumSwitchToOwnerOperation(target=enum_target, consumer_file_path=c_file, switch_line=s_line, method_name=mname))
    if not proved_ops: return None
    recipe = RefactorRecipe(recipe_id=f'{finding.stable_id}-{proved_ops[0].operation_key()}', reason=f'Pushes {len(proved_ops)} external `{enum_cls.facts.simple_name}` switch(es) directly onto `{enum_cls.qualname}` as polymorphic property/method owner(s) (IMPL-2).')
    try:
        for op in proved_ops: recipe = recipe.with_proved_operation(op, context)
    except (NeedsInput, ValueError): return None
    return synthesizer.executable_evaluation(recipe)

@dataclass(frozen=True)
class PushableEnumSwitchLead:
    start_line: int
    end_line: int
    switch_mode: _SwitchMode
    @property
    def estimated_net_loc(self): return self.switch_mode.estimated_net_loc(self.end_line - self.start_line + 1)

def discover_pushable_enum_switches_in_module(consumer_tree: ast.Module, consumer_source: str, consumer_file_path: str, enum_local_name: str, valid_members: frozenset[str], *, skip_line_range: tuple[int, int] | None=None) -> tuple[PushableEnumSwitchLead, ...]:
    cand_lines = set(_collect_switch_lines(consumer_tree, enum_local_name, valid_members, include_returns=False, skip_range=skip_line_range))
    for stmt in consumer_tree.body:
        if (dt := _dict_table_decl(stmt)) is not None and _extract_dict_arms(dt[0], enum_local_name, valid_members) is not None:
            ln = statement_start_line(stmt)
            if not (skip_line_range is not None and skip_line_range[0] <= ln <= skip_line_range[1]): cand_lines.add(ln)
    fake_parsed = ParsedModule(path=Path(consumer_file_path), module_name='', source=consumer_source, module=consumer_tree)
    covered: list[tuple[int, int]] = []
    leads: list[PushableEnumSwitchLead] = []
    for line in sorted(cand_lines):
        if any(lo <= line <= hi for lo, hi in covered): continue
        try: spec = _extract_switch_spec(consumer_parsed=fake_parsed, tree=consumer_tree, switch_line=line, enum_local_name=enum_local_name, valid_members=valid_members)
        except NeedsInput: continue
        if not spec.mode.accepts_lead(spec, consumer_tree, valid_members): continue
        covered.append((spec.start_line, spec.end_line))
        leads.append(PushableEnumSwitchLead(start_line=spec.start_line, end_line=spec.end_line, switch_mode=spec.mode))
    return tuple(leads)

def push_enum_switch_to_owner_operation(enum_file_path: str, enum_qualname: str, consumer_file_path: str, switch_line: int, *, method_name: str='', rationale: str='') -> PushEnumSwitchToOwnerOperation:
    return PushEnumSwitchToOwnerOperation(target=SourceRewriteTarget.for_symbol(enum_file_path, enum_qualname), consumer_file_path=consumer_file_path, switch_line=switch_line, method_name=method_name, rationale=rationale)

__all__ = ('PushEnumSwitchToOwnerOperation', 'PushableEnumSwitchLead', 'discover_pushable_enum_switches_in_module', 'evaluate_enum_switch_finding', 'push_enum_switch_to_owner_operation')
