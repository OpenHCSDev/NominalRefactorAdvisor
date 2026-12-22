"""Resolve the names in class bases and annotations to the scanned classes they mean."""
from __future__ import annotations
import ast
from collections import defaultdict
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from typing import ClassVar
from nominal_refactor_advisor.ast_field_decoders import capture_names, variadic_parameters
from nominal_refactor_advisor.ast_projection import ExpressionReference
from nominal_refactor_advisor.ast_tools import ParsedModule, ParsedModuleFact
from nominal_refactor_advisor.module_node_index import ScopedImportBindings
from nominal_refactor_advisor.resident_store import sheddable_lru_cache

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

def _lambda_to_method_def(name: str, val: ast.expr, template: ast.stmt) -> ast.FunctionDef | None:
    dec_name: str | None = None
    lam: ast.Lambda | None = None
    match val:
        case ast.Lambda() as fn: lam = fn
        case ast.Call(func=ast.Name(id='property' | 'classmethod' | 'staticmethod' as d), args=[ast.Lambda() as fn], keywords=[]): dec_name, lam = (d, fn)
        case _: return None
    return ast.copy_location(ast.FunctionDef(name=name, args=lam.args, body=[ast.copy_location(ast.Return(value=lam.body), template)], decorator_list=[ast.copy_location(ast.Name(id=dec_name, ctx=ast.Load()), template)] if dec_name else [], returns=None), template)

def _dict_literal_assigns(node: ast.expr, template: ast.stmt) -> list[ast.stmt]:
    stmts: list[ast.stmt] = []
    match node:
        case ast.Dict(keys=keys, values=values):
            for key, val in zip(keys, values):
                match key:
                    case ast.Constant(value=str() as name) if name.isidentifier():
                        if (mdef := _lambda_to_method_def(name, val, template)) is not None: stmts.append(mdef)
                        else: stmts.append(ast.copy_location(ast.Assign(targets=[ast.Name(id=name, ctx=ast.Store())], value=val), template))
    return stmts

def _parse_annotation_expr(ann: ast.expr) -> ast.expr:
    if isinstance(ann, ast.Constant) and isinstance(ann.value, str):
        try: return ast.parse(ann.value, mode='eval').body
        except SyntaxError: return ann
    return ann

def _make_dataclass_field_stmts(node: ast.expr, template: ast.stmt) -> list[ast.stmt]:
    stmts: list[ast.stmt] = []
    match node:
        case ast.List(elts=elts) | ast.Tuple(elts=elts):
            for elt in elts:
                fname: str | None = None
                fann: ast.expr = ast.Name(id='object', ctx=ast.Load())
                fval: ast.expr | None = None
                match elt:
                    case ast.Constant(value=str() as s) if s.isidentifier(): fname = s
                    case ast.Tuple(elts=[ast.Constant(value=str() as s), ann]) if s.isidentifier(): fname, fann = (s, _parse_annotation_expr(ann))
                    case ast.Tuple(elts=[ast.Constant(value=str() as s), ann, default]) if s.isidentifier(): fname, fann, fval = (s, _parse_annotation_expr(ann), default)
                if fname is not None: stmts.append(ast.copy_location(ast.AnnAssign(target=ast.Name(id=fname, ctx=ast.Store()), annotation=fann, value=fval, simple=1), template))
    return stmts

def _factory_callee_name(func: ast.expr) -> str | None:
    match func:
        case ast.Name(id=name): return name
        case ast.Attribute(attr=name): return name
    return None

class SyntheticClassDef(ast.ClassDef): pass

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
        decorators = [ast.copy_location(ast.Call(func=ast.Name(id='dataclass', ctx=ast.Load()), args=[], keywords=[ast.keyword(arg='kw_only', value=kw_by_name['kw_only'])]) if 'kw_only' in kw_by_name else ast.Name(id='dataclass', ctx=ast.Load()), statement)]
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
        arg_name: str | None = None
        first_base: ast.expr | None = None
        if len(call.args) >= 2:
            match (call.args[0], call.args[1]):
                case [ast.Name() | ast.Attribute() | ast.Subscript() as b0, ast.Constant(value=str() as s)] if s.isidentifier(): first_base, arg_name = (b0, s)
                case [ast.Constant(value=str() as s), _] if s.isidentifier(): arg_name = s
        elif len(call.args) == 1:
            match call.args[0]:
                case ast.Constant(value=str() as s) if s.isidentifier(): arg_name = s
        if not (cls_name := (cls_name or arg_name)): return None
        if '_bases' in kw_by_name: bases = _expr_tuple(kw_by_name['_bases'])
        elif 'bases' in kw_by_name: bases = _expr_tuple(kw_by_name['bases'])
        elif first_base is not None: bases = [first_base]
        elif 'member' in callee and len(call.args) >= 2 and isinstance(call.args[0], ast.Constant) and isinstance(call.args[0].value, str): bases = _expr_tuple(call.args[1])
        elif 'record' not in callee and 'dataclass' not in callee: return None
        if (fields_expr := (kw_by_name.get('fields') or kw_by_name.get('_fields'))) is None and ('record' in callee or 'dataclass' in callee) and (len(call.args) >= 2) and isinstance(call.args[0], ast.Constant) and isinstance(call.args[0].value, str):
            fields_expr = call.args[1]
        if fields_expr is not None: body.extend(_make_dataclass_field_stmts(fields_expr, statement))
        if 'namespace' in kw_by_name: body.extend(_dict_literal_assigns(kw_by_name['namespace'], statement))
        if '_annotations' in kw_by_name and isinstance(kw_by_name['_annotations'], ast.Dict):
            body.extend((ast.copy_location(ast.AnnAssign(target=ast.Name(id=k.value, ctx=ast.Store()), annotation=v, value=None, simple=1), statement) for k, v in zip(kw_by_name['_annotations'].keys, kw_by_name['_annotations'].values) if isinstance(k, ast.Constant) and isinstance(k.value, str) and k.value.isidentifier() and (v is not None)))
        skip_kw = frozenset({'_bases', 'bases', 'fields', '_fields', 'namespace', '_namespace', 'module', '_module', '_kwds', '_class_kw', '_annotations', '_ann', 'frozen', '_frozen', 'slots', '_slots', 'kw_only', '_kw_only', 'eq', '_eq', 'order', '_order', 'repr', '_repr', 'init', '_init', 'match_args', '_match_args', 'unsafe_hash', '_unsafe_hash', 'weakref_slot', '_weakref_slot', 'doc', '_doc', 'declared_name', '_declared_name', 'affix', '_affix', 'abstract', '_abstract'})
        for kw in call.keywords:
            if kw.arg is not None and kw.arg not in skip_kw and kw.arg.isidentifier():
                if (mdef := _lambda_to_method_def(kw.arg, kw.value, statement)) is not None: body.append(mdef)
                else: body.append(ast.copy_location(ast.Assign(targets=[ast.Name(id=kw.arg, ctx=ast.Store())], value=kw.value), statement))
        if 'record' in callee or 'dataclass' in callee:
            dc_kws = [ast.keyword(arg=opt, value=val) for opt in ('kw_only', 'frozen', 'slots') if (val := (kw_by_name.get(opt) or kw_by_name.get(f'_{opt}'))) is not None]
            decorators = [ast.copy_location(ast.Call(func=ast.Name(id='dataclass', ctx=ast.Load()), args=[], keywords=dc_kws) if dc_kws else ast.Name(id='dataclass', ctx=ast.Load()), statement)]
    elif callee in ('StrEnum', 'IntEnum', 'Enum') and len(call.args) >= 2 and isinstance(call.args[0], ast.Constant) and isinstance(call.args[0].value, str) and call.args[0].value.isidentifier():
        cls_name = cls_name or call.args[0].value
        bases = [ast.copy_location(ast.Name(id=callee, ctx=ast.Load()), statement)]
        if isinstance(call.args[1], ast.Dict): body.extend(_dict_literal_assigns(call.args[1], statement))
    else: return None
    if not body: body = [ast.copy_location(ast.Pass(), statement)]
    return ast.copy_location(SyntheticClassDef(name=cls_name, bases=bases, keywords=[], body=body, decorator_list=decorators), statement)

def _synthetic_dynamic_class_defs(statement: ast.stmt) -> tuple[ast.ClassDef, ...]:
    """Index top-level dynamic class factories (`types.new_class`, `dataclasses.make_dataclass`, 3-arg `type()`, `declare_*`, `declare_members`, `@register_member`) as synthetic `ast.ClassDef` nodes."""
    if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)) and statement.decorator_list:
        out: list[ast.ClassDef] = []
        for dec in statement.decorator_list:
            if not isinstance(dec, ast.Call) or (reg_callee := _factory_callee_name(dec.func)) not in {'register_member', 'register_record', 'register_dataclass_member'} or len(dec.args) < 2: continue
            if not (isinstance(dec.args[1], ast.Constant) and isinstance(dec.args[1].value, str) and dec.args[1].value.isidentifier()): continue
            kw_by_name = {kw.arg: kw.value for kw in dec.keywords if kw.arg is not None}
            bases = _expr_tuple(kw_by_name['_bases']) if '_bases' in kw_by_name else _expr_tuple(kw_by_name['bases']) if 'bases' in kw_by_name else [dec.args[0]]
            body: list[ast.stmt] = []
            if len(dec.args) >= 3 and isinstance(dec.args[2], ast.Constant) and isinstance(dec.args[2].value, str) and dec.args[2].value.isidentifier():
                body.append(ast.copy_location(ast.FunctionDef(name=dec.args[2].value, args=statement.args, body=[ast.copy_location(ast.Pass(), statement)], decorator_list=[]), statement))
            if (fields_expr := (kw_by_name.get('fields') or kw_by_name.get('_fields'))) is not None: body.extend(_make_dataclass_field_stmts(fields_expr, statement))
            for kw in dec.keywords:
                if kw.arg is not None and kw.arg not in {'_bases', 'bases', 'fields', '_fields', '_kwds', '_class_kw', '_ann', '_annotations', 'frozen', '_frozen', 'slots', '_slots', 'kw_only', '_kw_only'} and kw.arg.isidentifier():
                    body.append(mdef if (mdef := _lambda_to_method_def(kw.arg, kw.value, statement)) is not None else ast.copy_location(ast.Assign(targets=[ast.Name(id=kw.arg, ctx=ast.Store())], value=kw.value), statement))
            if not body: body = [ast.copy_location(ast.Pass(), statement)]
            decs: list[ast.expr] = [ast.copy_location(ast.Name(id='dataclass', ctx=ast.Load()), statement)] if ('record' in reg_callee or 'dataclass' in reg_callee) else []
            out.append(ast.copy_location(SyntheticClassDef(name=dec.args[1].value, bases=bases, keywords=[], body=body, decorator_list=decs), statement))
        if out: return tuple(out)
    call: ast.Call | None = None
    match statement:
        case ast.Assign(targets=[ast.Tuple() | ast.List()], value=ast.Call() as c): call = c
        case ast.Expr(value=ast.Call() as c): call = c
    if call is not None and (callee := _factory_callee_name(call.func)) is not None and callee.startswith('declare_') and callee.endswith('s'):
        if len(call.args) >= 3 and isinstance(call.args[2], ast.Dict):
            default_base = call.args[0]
            multi: list[ast.ClassDef] = []
            for k, v in zip(call.args[2].keys, call.args[2].values):
                if not (isinstance(k, ast.Constant) and isinstance(k.value, str) and k.value.isidentifier() and isinstance(v, ast.Dict)): continue
                spec = {sk.value: sv for sk, sv in zip(v.keys, v.values) if isinstance(sk, ast.Constant) and isinstance(sk.value, str) and sv is not None}
                bases = _expr_tuple(spec['_bases']) if '_bases' in spec else _expr_tuple(spec['bases']) if 'bases' in spec else [default_base]
                body = []
                for mk, mv in spec.items():
                    if mk in {'_bases', 'bases', '_class_kw', '_kwds', '_ann', '_annotations'} or not mk.isidentifier(): continue
                    body.append(mdef if (mdef := _lambda_to_method_def(mk, mv, statement)) is not None else ast.copy_location(ast.Assign(targets=[ast.Name(id=mk, ctx=ast.Store())], value=mv), statement))
                ann_dict = spec.get('_ann') or spec.get('_annotations')
                if isinstance(ann_dict, ast.Dict):
                    body.extend((ast.copy_location(ast.AnnAssign(target=ast.Name(id=ak.value, ctx=ast.Store()), annotation=av, value=None, simple=1), statement) for ak, av in zip(ann_dict.keys, ann_dict.values) if isinstance(ak, ast.Constant) and isinstance(ak.value, str) and ak.value.isidentifier() and av is not None))
                if not body: body = [ast.copy_location(ast.Pass(), statement)]
                multi.append(ast.copy_location(SyntheticClassDef(name=k.value, bases=bases, keywords=[], body=body, decorator_list=[]), statement))
            if multi: return tuple(multi)
        elif 'record' in callee and len(call.args) >= 2 and isinstance(call.args[1], ast.Dict):
            multi_rec: list[ast.ClassDef] = []
            for k, v in zip(call.args[1].keys, call.args[1].values):
                if not (isinstance(k, ast.Constant) and isinstance(k.value, str) and k.value.isidentifier()): continue
                fields_expr: ast.expr | None = v
                opts_dict: ast.Dict | None = None
                if isinstance(v, ast.Tuple) and len(v.elts) == 2 and isinstance(v.elts[1], ast.Dict):
                    fields_expr, opts_dict = (v.elts[0], v.elts[1])
                spec = {sk.value: sv for sk, sv in zip(opts_dict.keys, opts_dict.values) if isinstance(sk, ast.Constant) and isinstance(sk.value, str) and sv is not None} if opts_dict is not None else {}
                bases = _expr_tuple(spec['_bases']) if '_bases' in spec else _expr_tuple(spec['bases']) if 'bases' in spec else []
                body = list(_make_dataclass_field_stmts(fields_expr, statement)) if fields_expr is not None else []
                for mk, mv in spec.items():
                    if mk in {'_bases', 'bases', '_class_kw', '_kwds', '_ann', '_annotations', '_doc', '_kw_only', '_frozen', '_slots', 'kw_only', 'frozen', 'slots'} or not mk.isidentifier(): continue
                    body.append(mdef if (mdef := _lambda_to_method_def(mk, mv, statement)) is not None else ast.copy_location(ast.Assign(targets=[ast.Name(id=mk, ctx=ast.Store())], value=mv), statement))
                if not body: body = [ast.copy_location(ast.Pass(), statement)]
                dc_kws = [ast.keyword(arg=opt, value=val) for opt in ('kw_only', 'frozen', 'slots') if (val := (spec.get(opt) or spec.get(f'_{opt}'))) is not None]
                decs: list[ast.expr] = [ast.copy_location(ast.Call(func=ast.Name(id='dataclass', ctx=ast.Load()), args=[], keywords=dc_kws) if dc_kws else ast.Name(id='dataclass', ctx=ast.Load()), statement)]
                multi_rec.append(ast.copy_location(SyntheticClassDef(name=k.value, bases=bases, keywords=[], body=body, decorator_list=decs), statement))
            if multi_rec: return tuple(multi_rec)
    return (synth,) if (synth := _synthetic_dynamic_class_def(statement)) is not None else ()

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
