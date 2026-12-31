"""Resolve the names in class bases and annotations to the scanned classes they mean."""
from __future__ import annotations
import ast
from functools import wraps
from weakref import WeakKeyDictionary
from collections import defaultdict
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import ClassVar
from nominal_refactor_advisor.ast_field_decoders import capture_names, variadic_parameters
from nominal_refactor_advisor.ast_projection import ExpressionReference
from nominal_refactor_advisor.ast_tools import ParsedModule, ParsedModuleFact
from nominal_refactor_advisor.module_node_index import ScopedImportBindings
from nominal_refactor_advisor.resident_store import sheddable_lru_cache
from nominal_refactor_advisor.semantic_match import as_ast

@dataclass(frozen=True)
class _InnerScopeBoundNameSuperset(ParsedModuleFact):
    """Conservative superset of every name bound inside any inner scope (class, function, lambda, or comprehension) without building a full ``ModuleNodeIndex`` or ``ModuleSyntaxIndex``."""
    names: frozenset[str]
    imported_names: frozenset[str] = frozenset()
    @classmethod
    def derive(cls, parsed_module: ParsedModule) -> _InnerScopeBoundNameSuperset:
        bound: set[str] = set()
        imported: set[str] = set()
        inner_scope_types = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
        leaf_types: frozenset[type[ast.AST]] = frozenset((ast.Constant, ast.Load, ast.Store, ast.Del, ast.alias, ast.Pass, ast.Break, ast.Continue, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow, ast.BitOr, ast.BitAnd, ast.BitXor, ast.LShift, ast.RShift, ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Is, ast.IsNot, ast.In, ast.NotIn, ast.And, ast.Or, ast.Not, ast.USub, ast.UAdd, ast.Invert))
        inner_roots: list[ast.AST] = []
        top_stack: list[ast.AST] = list(parsed_module.module.body)
        while top_stack:
            node = top_stack.pop()
            if (node_t := type(node)) in leaf_types or node_t is ast.Name: continue
            if isinstance(node, inner_scope_types):
                inner_roots.append(node)
                continue
            top_stack.extend(ast.iter_child_nodes(node))
        if not inner_roots: return cls(frozenset())
        stack: list[ast.AST] = []
        for root in inner_roots:
            if isinstance(root, (ast.FunctionDef, ast.AsyncFunctionDef)):
                args = root.args
                bound.update((arg.arg for arg in (*args.posonlyargs, *args.args, *args.kwonlyargs)))
                bound.update((variadic_parameter.arg for variadic_parameter in variadic_parameters(args)))
                stack.extend(root.body)
            elif isinstance(root, ast.ClassDef): stack.extend(root.body)
            elif isinstance(root, ast.Lambda):
                args = root.args
                bound.update((arg.arg for arg in (*args.posonlyargs, *args.args, *args.kwonlyargs)))
                bound.update((variadic_parameter.arg for variadic_parameter in variadic_parameters(args)))
                stack.append(root.body)
            else: stack.extend(ast.iter_child_nodes(root))
        name_type = ast.Name
        load_type = ast.Load
        arg_type = ast.arg
        func_class_types = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
        except_type = ast.ExceptHandler
        import_type = ast.Import
        import_from_type = ast.ImportFrom
        while stack:
            node = stack.pop()
            if (node_t := type(node)) is name_type:
                assert isinstance(node, ast.Name)
                if type(node.ctx) is not load_type: bound.add(node.id)
                continue
            if node_t is arg_type:
                assert isinstance(node, ast.arg)
                bound.add(node.arg)
            elif node_t in func_class_types:
                assert isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                bound.add(node.name)
            elif node_t is except_type:
                assert isinstance(node, ast.ExceptHandler)
                bound.update(capture_names(node))
            else:
                if node_t is import_type:
                    assert isinstance(node, ast.Import)
                    for alias in node.names:
                        local_name = alias.asname or alias.name.split('.', 1)[0]
                        bound.add(local_name)
                        imported.add(local_name)
                    continue
                if node_t is import_from_type:
                    assert isinstance(node, ast.ImportFrom)
                    for alias in node.names:
                        if alias.name != '*':
                            local_name = alias.asname or alias.name
                            bound.add(local_name)
                            imported.add(local_name)
                    continue
            if node_t in leaf_types: continue
            stack.extend(ast.iter_child_nodes(node))
        return cls(frozenset(bound), frozenset(imported))

def _expr_tuple(node: ast.expr) -> list[ast.expr]:
    match node:
        case ast.Tuple(elts=elts) | ast.List(elts=elts): return list(elts)
        case _: return [node]

def _const_ident(node: ast.expr | None) -> str:
    if isinstance(node, ast.Constant) and type(node.value) is str:
        return node.value if node.value.isidentifier() else ''
    return ''

_LAMBDA_METHOD_DECORATORS: frozenset[str] = frozenset({'property', 'cached_property', 'classmethod', 'staticmethod', 'abstractmethod'})
_PLACEHOLDER_EXPR_TEXTS: frozenset[str] = frozenset({'None', '...'})
_ANN_KW_KEYS: frozenset[str] = frozenset({'_ann', '_annotations'})

def _unwrap_single_lambda_decorator(expr: ast.expr) -> tuple[str, ast.expr] | None:
    match expr:
        case ast.Call(func=fn, args=[inner], keywords=[]):
            dec_name = _factory_callee_name(fn)
            if dec_name and dec_name in _LAMBDA_METHOD_DECORATORS:
                return (dec_name, inner)
    return None

def _final_tuple_subscript_elts(lam_body: ast.expr) -> list[ast.expr]:
    sub = as_ast(lam_body, ast.Subscript)
    if not sub:
        return []
    tup = as_ast(sub.value, ast.Tuple)
    if not tup or len(tup.elts) < 2:
        return []
    try:
        raw_idx = ast.literal_eval(sub.slice)
    except (ValueError, SyntaxError):
        return []
    if raw_idx is True or raw_idx is False:
        return []
    n_elts = len(tup.elts)
    if raw_idx not in range(-n_elts, n_elts):
        return []
    sel_idx = raw_idx if raw_idx >= 0 else n_elts + raw_idx
    return list(tup.elts) if sel_idx == n_elts - 1 else []

def _unpack_lambda_body_stmts(lam_body: ast.expr, is_abs_stub: bool, template: ast.stmt) -> list[ast.stmt]:
    if is_abs_stub:
        return [ast.copy_location(ast.Expr(value=ast.Constant(value=Ellipsis)), template)]
    seq_elts = _final_tuple_subscript_elts(lam_body)
    if not seq_elts:
        return [ast.copy_location(ast.Return(value=lam_body), template)]
    stmts: list[ast.stmt] = [ast.copy_location(ast.Expr(value=e), template) for e in seq_elts[:-1]]
    if ast.unparse(seq_elts[-1]) != 'None':
        stmts.append(ast.copy_location(ast.Return(value=seq_elts[-1]), template))
    return stmts

def _lambda_to_method_def(name: str, val: ast.expr, template: ast.stmt) -> ast.FunctionDef | None:
    dec_names: list[str] = []
    cur: ast.expr = val
    while unwrapped := _unwrap_single_lambda_decorator(cur):
        dec_names.append(unwrapped[0])
        cur = unwrapped[1]
    match cur:
        case ast.Lambda(args=lam_args, body=lam_body):
            is_abs_stub = 'abstractmethod' in dec_names and ast.unparse(lam_body) in _PLACEHOLDER_EXPR_TEXTS
            body_stmts = _unpack_lambda_body_stmts(lam_body, is_abs_stub, template)
            decs: list[ast.expr] = [ast.copy_location(ast.Name(id=d, ctx=ast.Load()), template) for d in dec_names]
            return ast.copy_location(ast.FunctionDef(name=name, args=lam_args, body=body_stmts, decorator_list=decs, returns=None, type_params=[]), template)
    return None

def _dict_literal_assigns(node: ast.expr, template: ast.stmt) -> list[ast.stmt]:
    stmts: list[ast.stmt] = []
    match node:
        case ast.Dict(keys=keys, values=values):
            for key, val in zip(keys, values):
                if name := _const_ident(key):
                    if (mdef := _lambda_to_method_def(name, val, template)) is not None: stmts.append(mdef)
                    else: stmts.append(ast.copy_location(ast.Assign(targets=[ast.Name(id=name, ctx=ast.Store())], value=val), template))
    return stmts

def _parse_annotation_expr(ann: ast.expr) -> ast.expr:
    if (attr_ann := as_ast(ann, ast.Attribute)) and attr_ann.attr == '__name__':
        return attr_ann.value
    match ann:
        case ast.Constant(value=str() as raw_ann):
            try:
                parsed = ast.parse(raw_ann, mode='eval').body
            except SyntaxError:
                return ann
            for sub in ast.walk(parsed):
                match sub:
                    case ast.expr() | ast.stmt():
                        ast.copy_location(sub, ann)
                        sub.end_col_offset = None
            return parsed
    return ann

_LITERAL_DEFAULT_TYPE_NAMES: dict[type, str] = {bool: 'bool', int: 'int', float: 'float', str: 'str', bytes: 'bytes'}

def _infer_literal_default_type(default: ast.expr) -> ast.expr:
    try:
        t_name = _LITERAL_DEFAULT_TYPE_NAMES.get(type(ast.literal_eval(default)), 'object')
    except (ValueError, SyntaxError):
        t_name = 'object'
    return ast.Name(id=t_name, ctx=ast.Load())

def _make_dataclass_field_stmts(node: ast.expr, template: ast.stmt) -> list[ast.stmt]:
    stmts: list[ast.stmt] = []
    match node:
        case ast.List(elts=elts) | ast.Tuple(elts=elts):
            for elt in elts:
                fname = _const_ident(elt)
                fann: ast.expr = ast.Name(id='object', ctx=ast.Load())
                fval: ast.expr | None = None
                if not fname:
                    match elt:
                        case ast.List(elts=parts) | ast.Tuple(elts=parts) if 1 <= len(parts) <= 3:
                            fname = _const_ident(parts[0])
                            if len(parts) >= 2:
                                fann = _parse_annotation_expr(parts[1])
                            if len(parts) == 3:
                                fval = parts[2]
                                if ast.unparse(parts[1]) in ('None', "''", '""'):
                                    fann = _infer_literal_default_type(fval)
                if fname:
                    stmts.append(ast.copy_location(ast.AnnAssign(target=ast.Name(id=fname, ctx=ast.Store()), annotation=fann, value=fval, simple=1), template))
    return stmts

def _factory_callee_name(func: ast.expr) -> str | None:
    match func:
        case ast.Name(id=name): return name
        case ast.Attribute(attr=name): return name
    return None

class SyntheticClassDef(ast.ClassDef):
    type_params: list[ast.type_param] = []

_REGISTER_KIND_MAP: dict[str, tuple[str, ...]] = {
    'classmethod': ('classmethod',),
    'staticmethod': ('staticmethod',),
    'property': ('property',),
    'cached_property': ('cached_property',),
    'abstractmethod': ('abstractmethod',),
    'abstractclassmethod': ('classmethod', 'abstractmethod'),
    'abstractproperty': ('property', 'abstractmethod'),
}
_DATACLASS_OPT_ORDER: tuple[str, ...] = ('frozen', 'kw_only', 'slots', 'eq', 'order')
_DECLARE_META_KEYS: frozenset[str] = frozenset({
    '_bases', '_fields', '_namespace', '_module', '_kwds', '_class_kw', '_ann', '_annotations',
    '_frozen', '_slots', '_kw_only', '_eq', '_order', '_repr', '_init', '_match_args',
    '_unsafe_hash', '_weakref_slot', '_kind', '_wrap', '_doc', '_declared_name', '_affix', '_abstract',
})


def _keyword_pairs(keywords: Sequence[ast.keyword]) -> list[tuple[str, ast.expr]]:
    return [(k_arg, kw.value) for kw in keywords if (k_arg := kw.arg)]


def _pair_value(pairs: Sequence[tuple[str, ast.expr]], target_keys: frozenset[str]) -> ast.expr | None:
    return next((v for k, v in pairs if k in target_keys), None)


def _emit_declare_body_pairs(
    body: list[ast.stmt],
    pairs: Sequence[tuple[str, ast.expr]],
    template: ast.stmt,
) -> None:
    ann_map: dict[str, ast.expr] = {}
    ann_node = _pair_value(pairs, _ANN_KW_KEYS)
    if isinstance(ann_node, ast.Dict):
        for ak, av in zip(ann_node.keys, ann_node.values):
            ak_nm = _const_ident(ak)
            if ak_nm and av:
                ann_map[ak_nm] = _parse_annotation_expr(av)
    already_declared = {
        t_nm.id
        for st in body
        if (aa := as_ast(st, ast.AnnAssign)) and (t_nm := as_ast(aa.target, ast.Name))
    }
    attr_pairs = [(mk, mv) for mk, mv in pairs if mk not in _DECLARE_META_KEYS and mk.isidentifier()]
    assigned_value_names = {
        mk for mk, mv in attr_pairs if not _lambda_to_method_def(mk, mv, template)
    }
    for ak_nm, parsed_ann in ann_map.items():
        if ak_nm not in assigned_value_names and ak_nm not in already_declared:
            body.append(
                ast.copy_location(
                    ast.AnnAssign(
                        target=ast.Name(id=ak_nm, ctx=ast.Store()),
                        annotation=parsed_ann,
                        value=None,
                        simple=1,
                    ),
                    template,
                )
            )
    for mk, mv in attr_pairs:
        mdef = _lambda_to_method_def(mk, mv, template)
        if mdef:
            body.append(mdef)
        elif mk in already_declared:
            for idx_st, prev_st in enumerate(body):
                if (aa_prev := as_ast(prev_st, ast.AnnAssign)):
                    if (t_prev := as_ast(aa_prev.target, ast.Name)) and t_prev.id == mk:
                        body[idx_st] = ast.copy_location(
                            ast.AnnAssign(target=aa_prev.target, annotation=aa_prev.annotation, value=mv, simple=1),
                            template,
                        )
                        break
        elif mk in ann_map:
            body.append(
                ast.copy_location(
                    ast.AnnAssign(
                        target=ast.Name(id=mk, ctx=ast.Store()),
                        annotation=ann_map[mk],
                        value=mv,
                        simple=1,
                    ),
                    template,
                )
            )
        else:
            body.append(
                ast.copy_location(
                    ast.Assign(targets=[ast.Name(id=mk, ctx=ast.Store())], value=mv),
                    template,
                )
            )


def _extract_class_keywords(pairs: Sequence[tuple[str, ast.expr]], template: ast.stmt) -> list[ast.keyword]:
    kws: list[ast.keyword] = []
    seen: set[str] = set()
    if (class_kw_node := as_ast(_pair_value(pairs, frozenset({'_class_kw'})), ast.Dict)):
        for k_n, v_n in zip(class_kw_node.keys, class_kw_node.values):
            k_nm = _const_ident(k_n)
            if k_nm and k_nm not in seen:
                seen.add(k_nm)
                kws.append(ast.copy_location(ast.keyword(arg=k_nm, value=v_n), template))
    return kws


def _build_dataclass_decorator_from_pairs(pairs: Sequence[tuple[str, ast.expr]], template: ast.stmt) -> ast.expr:
    found: dict[str, ast.expr] = {}
    for k, v in pairs:
        if k.startswith('_'):
            clean = k[1:]
            if clean in _DATACLASS_OPT_ORDER and clean not in found:
                found[clean] = v
    if 'frozen' not in found:
        found['frozen'] = ast.Constant(value=True)
    dc_kws = [ast.copy_location(ast.keyword(arg=opt, value=found[opt]), template) for opt in _DATACLASS_OPT_ORDER if opt in found]
    return ast.copy_location(ast.Call(func=ast.Name(id='dataclass', ctx=ast.Load()), args=[], keywords=dc_kws), template)


def _synthetic_dynamic_class_def(statement: ast.stmt) -> ast.ClassDef | None:
    """Index top-level `types.new_class`, `dataclasses.make_dataclass`, 3-arg `type()`, and `declare_*` dynamic class factories as synthetic `ast.ClassDef` nodes."""
    bound_name: str | None = None
    call: ast.Call | None = None
    match statement:
        case ast.Assign(targets=[ast.Name(id=lhs)], value=ast.Call() as c): bound_name, call = (lhs, c)
        case ast.AnnAssign(target=ast.Name(id=lhs), value=ast.Call() as c): bound_name, call = (lhs, c)
        case ast.Expr(value=ast.Call() as c): call = c
        case _: return None
    if (callee := _factory_callee_name(call.func)) is None: return None
    kw_by_name = {kw.arg: kw.value for kw in call.keywords if kw.arg is not None}
    cls_name: str | None = bound_name
    bases: list[ast.expr] = []
    body: list[ast.stmt] = []
    decorators: list[ast.expr] = []
    if callee == 'make_dataclass':
        if cls_name is None and call.args:
            match call.args[0]:
                case ast.Constant(value=str() as s) if s.isidentifier(): cls_name = s
        if not cls_name: return None
        if 'bases' in kw_by_name: bases = _expr_tuple(kw_by_name['bases'])
        if (fields_expr := (kw_by_name.get('fields') or (call.args[1] if len(call.args) >= 2 else None))) is not None: body.extend(_make_dataclass_field_stmts(fields_expr, statement))
        if 'namespace' in kw_by_name: body.extend(_dict_literal_assigns(kw_by_name['namespace'], statement))
        dc_opt_kws = [
            ast.copy_location(ast.keyword(arg=opt, value=kw_by_name[opt]), statement)
            for opt in ('init', 'repr', 'eq', 'order', 'unsafe_hash', 'frozen', 'match_args', 'kw_only', 'slots')
            if opt in kw_by_name
        ]
        decorators = [
            ast.copy_location(
                ast.Call(func=ast.Name(id='dataclass', ctx=ast.Load()), args=[], keywords=dc_opt_kws)
                if dc_opt_kws
                else ast.Name(id='dataclass', ctx=ast.Load()),
                statement,
            )
        ]
    elif callee == 'new_class':
        if cls_name is None and call.args:
            match call.args[0]:
                case ast.Constant(value=str() as s) if s.isidentifier(): cls_name = s
        if not cls_name: return None
        if (bases_expr := (kw_by_name.get('bases') or (call.args[1] if len(call.args) >= 2 else None))) is not None: bases = _expr_tuple(bases_expr)
        match (kw_by_name.get('exec_body') or (call.args[3] if len(call.args) >= 4 else None)):
            case ast.Lambda(body=ast.Call(func=ast.Attribute(attr='update'), args=[dict_expr])): body.extend(_dict_literal_assigns(dict_expr, statement))
    elif callee == 'type' and len(call.args) == 3 and (not call.keywords):
        match call.args[0]:
            case ast.Constant(value=str() as s) if s.isidentifier(): cls_name = cls_name or s
            case _: return None
        if not cls_name: return None
        bases = _expr_tuple(call.args[1])
        body.extend(_dict_literal_assigns(call.args[2], statement))
    elif callee.startswith('declare_'):
        kw_pairs = _keyword_pairs(call.keywords)
        arg_name = ''
        name_arg_idx = -1
        first_base: ast.expr | None = None
        if len(call.args) >= 2:
            match (call.args[0], call.args[1]):
                case [ast.Name() | ast.Attribute() | ast.Subscript() | ast.Tuple() | ast.List() as b0, ast.Constant(value=str() as s)] if s.isidentifier():
                    first_base, arg_name, name_arg_idx = (b0, s, 1)
                case [ast.Constant(value=str() as s), _] if s.isidentifier():
                    arg_name, name_arg_idx = (s, 0)
        elif len(call.args) == 1:
            arg_name = _const_ident(call.args[0])
            name_arg_idx = 0 if arg_name else -1
        if not (cls_name := (cls_name or arg_name)):
            return None
        default_bases: list[ast.expr] = []
        is_dc_decl = 'record' in callee or 'dataclass' in callee
        if first_base:
            default_bases = _expr_tuple(first_base)
        elif 'member' in callee and len(call.args) >= 2:
            if _const_ident(call.args[0]):
                default_bases = _expr_tuple(call.args[1])
        elif not is_dc_decl and not _pair_value(kw_pairs, frozenset({'_bases'})):
            return None
        fields_expr = _pair_value(kw_pairs, frozenset({'_fields'}))
        if not fields_expr and is_dc_decl:
            scan_start = name_arg_idx + 1 if name_arg_idx >= 0 else 1
            fields_expr = next((ca for ca in call.args[scan_start:] if as_ast(ca, ast.Tuple) or as_ast(ca, ast.List)), None)
        f_stmts = _make_dataclass_field_stmts(fields_expr, statement) if fields_expr else ()
        return _synthetic_from_dict_pairs(cls_name, kw_pairs, default_bases, f_stmts, is_dc_decl, statement)
    elif callee in ('StrEnum', 'IntEnum', 'Enum') and len(call.args) >= 2 and isinstance(call.args[0], ast.Constant) and isinstance(call.args[0].value, str) and call.args[0].value.isidentifier():
        cls_name = cls_name or call.args[0].value
        bases = [ast.copy_location(ast.Name(id=callee, ctx=ast.Load()), statement)]
        if isinstance(call.args[1], ast.Dict): body.extend(_dict_literal_assigns(call.args[1], statement))
    else: return None
    if not body: body = [ast.copy_location(ast.Pass(), statement)]
    return ast.copy_location(SyntheticClassDef(name=cls_name, bases=bases, keywords=[], body=body, decorator_list=decorators), statement)

def _synthetic_from_dict_pairs(
    cls_nm: str,
    pairs: Sequence[tuple[str, ast.expr]],
    default_bases: Sequence[ast.expr],
    field_stmts: Sequence[ast.stmt],
    is_dc: bool,
    template: ast.stmt,
) -> ast.ClassDef:
    bases_expr = _pair_value(pairs, frozenset({'_bases'}))
    bases = _expr_tuple(bases_expr) if bases_expr else list(default_bases)
    body: list[ast.stmt] = list(field_stmts)
    if (ns_expr := _pair_value(pairs, frozenset({'_namespace'}))):  
        body.extend(_dict_literal_assigns(ns_expr, template))
    _emit_declare_body_pairs(body, pairs, template)
    if not body:
        body = [ast.copy_location(ast.Pass(), template)]
    decs = [_build_dataclass_decorator_from_pairs(pairs, template)] if is_dc else []
    return ast.copy_location(
        SyntheticClassDef(name=cls_nm, bases=bases, keywords=_extract_class_keywords(pairs, template), body=body, decorator_list=decs),
        template,
    )


def _synthetic_register_decorator_classes(statement: ast.FunctionDef | ast.AsyncFunctionDef) -> tuple[ast.ClassDef, ...]:
    out: list[ast.ClassDef] = []
    reg_callees = frozenset({'register_member', 'register_record', 'register_dataclass_member'})
    for dec in statement.decorator_list:
        if not isinstance(dec, ast.Call):
            continue
        reg_callee = _factory_callee_name(dec.func) or ''
        if reg_callee not in reg_callees or len(dec.args) < 2:
            continue
        is_reg_rec = reg_callee == 'register_record'
        cls_nm = _const_ident(dec.args[0] if is_reg_rec else dec.args[1])
        if not cls_nm:
            continue
        pairs = _keyword_pairs(dec.keywords)
        fields_node = dec.args[1] if is_reg_rec else _pair_value(pairs, frozenset({'_fields'}))
        f_stmts = _make_dataclass_field_stmts(fields_node, statement) if fields_node else ()
        syn_cls = _synthetic_from_dict_pairs(
            cls_nm,
            pairs,
            () if is_reg_rec else (dec.args[0],),
            f_stmts,
            'record' in reg_callee or 'dataclass' in reg_callee,
            statement,
        )
        if len(dec.args) >= 3:
            meth_nm = _const_ident(dec.args[2])
            if meth_nm:
                wrap_node = _pair_value(pairs, frozenset({'_wrap'}))
                m_decs: list[ast.expr] = [wrap_node] if (wrap_node and ast.unparse(wrap_node) != 'None') else []
                kind_node = _pair_value(pairs, frozenset({'_kind'}))
                kind_name = kind_node.value if (isinstance(kind_node, ast.Constant) and type(kind_node.value) is str) else ''
                if kind_name in _REGISTER_KIND_MAP:
                    for dn in _REGISTER_KIND_MAP[kind_name]:
                        m_decs.append(ast.copy_location(ast.Name(id=dn, ctx=ast.Load()), statement))
                fn_cls = ast.AsyncFunctionDef if isinstance(statement, ast.AsyncFunctionDef) else ast.FunctionDef
                real_body = [b for b in syn_cls.body if not as_ast(b, ast.Pass)]
                m_body = _normalize_abstract_method_body(statement.body, m_decs, statement)
                real_body.append(ast.copy_location(fn_cls(name=meth_nm, args=statement.args, body=m_body, decorator_list=m_decs, returns=statement.returns, type_params=list(statement.type_params)), statement))
                syn_cls.body = real_body
        out.append(syn_cls)
    return tuple(out)


def _is_placeholder_stmt(st: ast.stmt) -> bool:
    if as_ast(st, ast.Pass):
        return True
    if (ret := as_ast(st, ast.Return)):
        return not ret.value or ast.unparse(ret.value) in _PLACEHOLDER_EXPR_TEXTS
    if (ex := as_ast(st, ast.Expr)):
        return ast.unparse(ex.value) in _PLACEHOLDER_EXPR_TEXTS
    return False


def _normalize_abstract_method_body(
    raw_body: Sequence[ast.stmt],
    decs: Sequence[ast.expr],
    template: ast.stmt,
) -> list[ast.stmt]:
    if not any(ast.unparse(d) == 'abstractmethod' for d in decs):
        return list(raw_body)
    body_list = list(raw_body)
    doc_prefix: list[ast.stmt] = []
    if body_list and (ex0 := as_ast(body_list[0], ast.Expr)):
        c0 = as_ast(ex0.value, ast.Constant)
        if c0 and _const_ident(c0) != '' or (c0 and ast.unparse(c0).startswith(("'", '"'))):
            doc_prefix = [body_list[0]]
            body_list = body_list[1:]
    if not body_list or (len(body_list) == 1 and _is_placeholder_stmt(body_list[0])):
        return [*doc_prefix, ast.copy_location(ast.Expr(value=ast.Constant(value=Ellipsis)), template)]
    return list(raw_body)


def _plural_name_list_elts(node: ast.expr) -> Sequence[ast.expr]:
    if (tup := as_ast(node, ast.Tuple)):
        return tup.elts
    if (lst := as_ast(node, ast.List)):
        return lst.elts
    return ()


def _synthetic_plural_marker_classes(
    call: ast.Call,
    callee: str,
    statement: ast.stmt,
) -> tuple[ast.ClassDef, ...]:
    if 'marker' not in callee or len(call.args) < 2:
        return ()
    elts = _plural_name_list_elts(call.args[1])
    if not elts:
        return ()
    pairs = _keyword_pairs(call.keywords)
    built = [
        _synthetic_from_dict_pairs(nm, pairs, (), (), False, statement)
        for e in elts
        if (nm := _const_ident(e))
    ]
    return tuple(built)


_SYNTH_DYNAMIC_CLASS_DEFS_CACHE: WeakKeyDictionary[ast.stmt, tuple[ast.ClassDef, ...]] = WeakKeyDictionary()


def _memoize_synth_dynamic_class_defs(
    fn: Callable[[ast.stmt], tuple[ast.ClassDef, ...]],
) -> Callable[[ast.stmt], tuple[ast.ClassDef, ...]]:
    @wraps(fn)
    def _cached(statement: ast.stmt) -> tuple[ast.ClassDef, ...]:
        hit = _SYNTH_DYNAMIC_CLASS_DEFS_CACHE.get(statement)
        if hit is not None:
            return hit
        computed = fn(statement)
        _SYNTH_DYNAMIC_CLASS_DEFS_CACHE[statement] = computed
        return computed

    return _cached


@_memoize_synth_dynamic_class_defs
def _synthetic_dynamic_class_defs(statement: ast.stmt) -> tuple[ast.ClassDef, ...]:
    """Index top-level dynamic class factories (`types.new_class`, `dataclasses.make_dataclass`, 3-arg `type()`, `declare_*`, `declare_members`, `@register_member`) as synthetic `ast.ClassDef` nodes."""
    if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)) and statement.decorator_list:
        reg_out = _synthetic_register_decorator_classes(statement)
        if reg_out:
            return reg_out
    call: ast.Call | None = None
    match statement:
        case ast.Assign(targets=[ast.Tuple() | ast.List()], value=ast.Call() as c):
            call = c
        case ast.Expr(value=ast.Call() as c):
            call = c
    callee = (_factory_callee_name(call.func) or '') if call else ''
    is_plural_declare = callee.startswith('declare_') and callee.endswith('s')
    if call and is_plural_declare:
        if len(call.args) >= 3 and isinstance(call.args[2], ast.Dict):
            spec_outer = call.args[2]
            default_base = tuple(_expr_tuple(call.args[0]))
            is_dc_multi = 'dataclass' in callee or 'record' in callee
            multi: list[ast.ClassDef] = []
            for k_n, v_n in zip(spec_outer.keys, spec_outer.values):
                k_nm = _const_ident(k_n)
                if not k_nm or v_n is None:
                    continue
                if isinstance(v_n, ast.Dict):
                    pairs = [(sk_s, sv) for sk, sv in zip(v_n.keys, v_n.values) if (sk_s := _const_ident(sk)) and sv]
                    f_expr_m = _pair_value(pairs, frozenset({'_fields'}))
                    f_stmts_m = _make_dataclass_field_stmts(f_expr_m, statement) if f_expr_m is not None else ()
                    multi.append(_synthetic_from_dict_pairs(k_nm, pairs, default_base, f_stmts_m, is_dc_multi, statement))
                elif 'record' in callee:
                    f_expr_r: ast.expr = v_n
                    pairs_r: list[tuple[str, ast.expr]] = []
                    if isinstance(v_n, ast.Tuple) and len(v_n.elts) == 2 and isinstance(v_n.elts[1], ast.Dict):
                        f_expr_r = v_n.elts[0]
                        pairs_r = [(sk_s, sv) for sk, sv in zip(v_n.elts[1].keys, v_n.elts[1].values) if (sk_s := _const_ident(sk)) and sv]
                    multi.append(_synthetic_from_dict_pairs(k_nm, pairs_r, default_base, _make_dataclass_field_stmts(f_expr_r, statement), True, statement))
            if multi:
                return tuple(multi)
        elif 'record' in callee and len(call.args) >= 2:
            if isinstance(call.args[1], ast.Dict):
                rec_outer = call.args[1]
                multi_rec: list[ast.ClassDef] = []
                for k_n, v_n in zip(rec_outer.keys, rec_outer.values):
                    k_nm = _const_ident(k_n)
                    if not k_nm:
                        continue
                    f_expr: ast.expr = v_n
                    pairs = []
                    if isinstance(v_n, ast.Tuple) and len(v_n.elts) == 2:
                        opt_cand = v_n.elts[1]
                        if isinstance(opt_cand, ast.Dict):
                            f_expr = v_n.elts[0]
                            pairs = [(sk_s, sv) for sk, sv in zip(opt_cand.keys, opt_cand.values) if (sk_s := _const_ident(sk)) and sv]
                    multi_rec.append(_synthetic_from_dict_pairs(k_nm, pairs, (), _make_dataclass_field_stmts(f_expr, statement), True, statement))
                if multi_rec:
                    return tuple(multi_rec)
        marker_out = _synthetic_plural_marker_classes(call, callee, statement)
        if marker_out:
            return marker_out
    synth = _synthetic_dynamic_class_def(statement)
    return (synth,) if synth else ()


def iter_class_definitions(statements: list[ast.stmt], *, parent_qualname: str | None=None) -> tuple[tuple[str, ast.ClassDef], ...]:
    classes: list[tuple[str, ast.ClassDef]] = []
    for statement in statements:
        if isinstance(statement, ast.ClassDef):
            qualname = statement.name if parent_qualname is None else f'{parent_qualname}.{statement.name}'
            classes.append((qualname, statement))
            classes.extend(iter_class_definitions(list(statement.body), parent_qualname=qualname))
        elif parent_qualname is None:
            for synth in _synthetic_dynamic_class_defs(statement): classes.append((synth.name, synth))
    return tuple(classes)

class _UniqueKnownSymbolSuffixIndex:
    """Resolve only requested suffixes from terminal-name candidate buckets."""
    __slots__ = ('_matches_by_suffix', '_symbols_by_terminal_name')
    def __init__(self, known_symbols: frozenset[str]) -> None:
        symbols_by_terminal_name: dict[str, list[str]] = defaultdict(list)
        for symbol in known_symbols: symbols_by_terminal_name[symbol.rsplit('.', 1)[-1]].append(symbol)
        self._symbols_by_terminal_name = {terminal_name: tuple(symbols) for terminal_name, symbols in symbols_by_terminal_name.items()}
        self._matches_by_suffix: dict[str, str | None] = {}
    @classmethod
    def from_terminal_buckets(cls, symbols_by_terminal_name: dict[str, tuple[str, ...]]) -> _UniqueKnownSymbolSuffixIndex:
        index = cls.__new__(cls)
        index._symbols_by_terminal_name = symbols_by_terminal_name
        index._matches_by_suffix = {}
        return index
    def get(self, suffix: str) -> str | None:
        if suffix in self._matches_by_suffix: return self._matches_by_suffix[suffix]
        qualified_suffix = f'.{suffix}'
        match: str | None = None
        for symbol in self._symbols_by_terminal_name.get(suffix.rsplit('.', 1)[-1], ()):
            if symbol != suffix and (not symbol.endswith(qualified_suffix)): continue
            if match is not None and match != symbol:
                match = None
                break
            match = symbol
        self._matches_by_suffix[suffix] = match
        return match
    def root_relative_match(self, qualified_name: str) -> str | None:
        """Resolve one imported name across a narrower analysis-root boundary."""
        matches = tuple((symbol for symbol in self._symbols_by_terminal_name.get(qualified_name.rsplit('.', 1)[-1], ()) if symbol == qualified_name or qualified_name.endswith(f'.{symbol}') or symbol.endswith(f'.{qualified_name}')))
        return matches[0] if len(matches) == 1 else None

@sheddable_lru_cache(maxsize=64)
def _unique_known_symbol_by_suffix(known_symbols: frozenset[str]) -> _UniqueKnownSymbolSuffixIndex:
    """Share a bounded lazy suffix resolver for one repository symbol set."""
    return _UniqueKnownSymbolSuffixIndex(known_symbols)

def referenced_bases(node: ast.ClassDef) -> Iterator[tuple[ast.expr, tuple[str, ...]]]:
    """Each base a name or attribute chain spells, with that chain; `Family[Key]` spells `Family`."""
    for base in node.bases:
        if (parts := ExpressionReference.decoded(ClassSymbolResolutionAuthority.reference_node(base)).attribute_chain) is not None: yield (base, parts)

def _terminal_reference_name(node: ast.AST) -> str | None: return None if (parts := ExpressionReference.decoded(ClassSymbolResolutionAuthority.reference_node(node)).attribute_chain) is None else parts[-1]

def followed_reexports(target: str, import_aliases_by_module_name: Mapping[str, Mapping[str, str]]) -> str:
    """The name `target` finally binds, through every module that re-binds it.

    A package whose `__init__` says `from .a import X as Y` binds `Y` to
    `pkg.a.X`, so `pkg.Y` names `pkg.a.X`, as Python resolves it. The longest
    dotted prefix a module re-binds is replaced by what it binds, and the walk
    repeats until no unused prefix re-binding applies or a name comes round again."""
    seen = {target}
    used_edges: set[tuple[str, str]] = set()
    while True:
        segments = target.split('.')
        matched_edge: tuple[str, str] | None = None
        followed = target
        for end in range(len(segments), 1, -1):
            module_name = '.'.join(segments[:end - 1])
            alias_name = segments[end - 1]
            if (edge := (module_name, alias_name)) in used_edges: continue
            if (rebound := import_aliases_by_module_name.get(module_name, {}).get(alias_name)) is not None:
                matched_edge = edge
                followed = '.'.join((rebound, *segments[end:]))
                break
        if matched_edge is None or followed in seen: return target
        used_edges.add(matched_edge)
        seen.add(followed)
        target = followed

@dataclass(frozen=True)
class ClassSymbolResolutionAuthority:
    """Resolve AST name chains to indexed class symbols under an explicit policy."""
    NOMINAL_FAMILY_NEUTRAL_BASE_NAMES: ClassVar[frozenset[str]] = frozenset({'ABC', 'Generic', 'Protocol', 'object'})
    parsed_module: ParsedModule
    import_aliases: dict[str, str]
    known_symbols: frozenset[str]
    unique_symbols_by_name: dict[str, str]
    allow_unique_unqualified: bool
    import_aliases_by_module_name: Mapping[str, Mapping[str, str]] = field(default_factory=dict)
    @property
    def has_inner_scope_imports(self) -> bool: return bool(self.parsed_module.fact(_InnerScopeBoundNameSuperset).imported_names)
    def symbol_for_node(self, node: ast.AST) -> str | None:
        reference = self.reference_node(node)
        if (parts := ExpressionReference.decoded(reference).attribute_chain) is None: return None
        if (outer_symbol := self._import_alias_symbol(parts)) is None: outer_symbol = candidate if (candidate := '.'.join((self.parsed_module.module_name, *parts))) in self.known_symbols else None
        if outer_symbol is None and self.allow_unique_unqualified: outer_symbol = None if len(parts) != 1 else self.unique_symbols_by_name.get(parts[0])
        if outer_symbol is None and parts[0] not in self.parsed_module.fact(_InnerScopeBoundNameSuperset).imported_names: return None
        if (scope := self._inner_binding_scope(reference, parts[0])) is not None:
            return None if (imported_name := self._scoped_imports.imported_names[scope].get(parts[0])) is None else self._imported_symbol(imported_name, parts[1:])
        return outer_symbol
    def imported_name_for_node(self, node: ast.AST) -> str | None:
        """The qualified name `node` spells through the import binding its root name, read in the scope whose variable that name is; `None` when no import binds it."""
        reference = self.reference_node(node)
        if (parts := ExpressionReference.decoded(reference).attribute_chain) is None: return None
        scope = self._inner_binding_scope(reference, parts[0])
        return None if (imported_name := (self.import_aliases.get(parts[0]) if scope is None else self._scoped_imports.imported_names[scope].get(parts[0]))) is None else '.'.join((imported_name, *parts[1:]))
    @property
    def _scoped_imports(self) -> ScopedImportBindings: return self.parsed_module.fact(ScopedImportBindings)
    def _inner_binding_scope(self, reference: ast.AST, name: str) -> ast.AST | None:
        """The class, function, lambda or comprehension whose own variable `name` at `reference` reads; `None` for the module's."""
        if ScopedImportBindings not in self.parsed_module._facts and name not in self.parsed_module.fact(_InnerScopeBoundNameSuperset).names or name not in (scoped := self._scoped_imports).inner_bound_names: return None
        root = reference
        while isinstance(root, ast.Attribute):
            root = root.value
        return scoped.node_index.binder_of(root, name)
    @staticmethod
    def reference_node(node: ast.AST) -> ast.AST: return node.value if isinstance(node, ast.Subscript) else node
    def _import_alias_symbol(self, parts: tuple[str, ...]) -> str | None:
        first, *rest = parts
        return None if (alias_target := self.import_aliases.get(first)) is None else self._imported_symbol(alias_target, tuple(rest))
    def _imported_symbol(self, imported_name: str, rest: tuple[str, ...]) -> str | None:
        candidate = '.'.join((imported_name, *rest)) if rest else imported_name
        if self.import_aliases_by_module_name: candidate = followed_reexports(candidate, self.import_aliases_by_module_name)
        return candidate if candidate in self.known_symbols else _unique_known_symbol_by_suffix(self.known_symbols).root_relative_match(candidate)
    @classmethod
    def declared_base_name(cls, node: ast.AST) -> str | None: return None if ExpressionReference.decoded((reference_node := cls.reference_node(node))).attribute_chain is None else ast.unparse(reference_node)
    @classmethod
    def establishes_nominal_family(cls, declared_base_name: str) -> bool:
        """Return whether a base declaration can own a domain class family."""
        return declared_base_name.rsplit('.', 1)[-1] not in cls.NOMINAL_FAMILY_NEUTRAL_BASE_NAMES
