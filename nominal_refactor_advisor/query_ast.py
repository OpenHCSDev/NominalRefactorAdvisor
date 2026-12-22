from __future__ import annotations
import ast
import dataclasses
import hashlib
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from functools import partial
from nominal_refactor_advisor.ast_field_decoders import capture_names, declared_annotations, end_line_numbers, import_modules, optional_values, variadic_parameters
from nominal_refactor_advisor.ast_projection import ExpressionReference
from nominal_refactor_advisor.builtin_calls import BuiltinCall
from nominal_refactor_advisor.class_creation_store import CreatedClassStore, module_callees
from nominal_refactor_advisor.class_index import ModuleNominalBindingTimeline
from nominal_refactor_advisor.class_symbols import SyntheticClassDef, _synthetic_dynamic_class_def
from nominal_refactor_advisor.import_cycle_cuts import collect_module_lightweight_declarations
from nominal_refactor_advisor.python_module_identity import PythonImportNamespace
from nominal_refactor_advisor.query_ast_probes import _ConstantValueAdapter, _FirstUseIndex, _ModuleSyntaxProbe, _bare_name_id, _collect_bound_targets, _constant_str_values, _dotted_name, _is_property_decorator, _name_or_attr_tail
from nominal_refactor_advisor.query_collector import _ReferenceAndFieldCollector, first_docstring_line
from nominal_refactor_advisor.query_compilation import CompiledModuleSummary, ForeignSyntaxSkip, ModuleCompilationOutcome, ModuleSummary, PendingModuleSummary, SummaryInput
from nominal_refactor_advisor.query_records import AssignmentDecl, AsyncFunctionDecl, ClassDecl, ClassMemberTuple, DataclassFieldTuple, DefaultFactoryTuple, FamilyKeySpecTuple, FunctionDecl, ImportEdgeTuple, InstanceFieldTuple, QueryClassRecord, QueryModuleRecord, QuerySymbolRecord, TypeAliasDecl, _BUILTIN_NAMES, _ENUM_BASE_NAMES, _MEMBER_ROSTER_ATTR_NAMES, _STDLIB_ROOTS
from nominal_refactor_advisor.query_syntax import QuerySourceText
from nominal_refactor_advisor.semantic_match import is_classvar_annotation as _is_classvar_annotation
from nominal_refactor_advisor.source_geometry import SourceLineSegmentAuthority

_DEFAULT_FACTORY_KEYWORD: str = dataclasses.Field.default_factory.__name__  # type: ignore[misc,union-attr]
_CONSTANT_TYPE_NAMES: dict[type[object], str] = {type(None): 'None', bool: 'bool', int: 'int', float: 'float', str: 'str', bytes: 'bytes'}
_STMT_CONTAINER_FIELDS = frozenset({'body', 'orelse', 'finalbody', 'handlers', 'cases'})
_MAIN_COMPARE_TEXTS = frozenset(("__name__ == '__main__'", "'__main__' == __name__"))

def _node_end_line(node: ast.stmt) -> int: return ends[0] if (ends := end_line_numbers(node)) else node.lineno

def _expr_label(expr: ast.expr) -> str: return dotted if (dotted := _dotted_name(expr)) else ast.unparse(expr)

def _function_signature(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    prefix = 'async def ' if isinstance(node, ast.AsyncFunctionDef) else 'def '
    tparams = f"[{', '.join(ast.unparse(p) for p in node.type_params)}]" if node.type_params else ''
    ret_anns = declared_annotations(node)
    return f"{prefix}{node.name}{tparams}({ast.unparse(node.args)}){f' -> {ast.unparse(ret_anns[0])}' if ret_anns else ''}"

def _decorator_label(decorator: ast.expr) -> str:
    if isinstance(decorator, ast.Call): return f'{dotted}(...)' if (dotted := _dotted_name(decorator.func)) else ast.unparse(decorator)
    return _expr_label(decorator)

def _parse_dataclass_decorator(dec: ast.expr) -> tuple[bool, bool, bool, bool]:
    match dec:
        case ast.Name(id='dataclass') | ast.Attribute(attr='dataclass'): return (True, False, False, True)
        case ast.Call() if _name_or_attr_tail(dec.func) == 'dataclass':
            true_kw: set[str] = set()
            false_kw: set[str] = set()
            for kw in dec.keywords:
                if kw.arg and isinstance(kw.value, ast.Constant):
                    _ConstantValueAdapter.decode(kw.value.value).record_true_keyword(kw.arg, true_kw)
                    if kw.value.value is False: false_kw.add(kw.arg)
            return (True, 'frozen' in true_kw, 'kw_only' in true_kw, 'init' not in false_kw)
    return (False, False, False, True)

def _singledispatch_register_owner(decorator: ast.expr) -> str:
    node = decorator.func if isinstance(decorator, ast.Call) else decorator
    return _bare_name_id(node.value) if isinstance(node, ast.Attribute) and node.attr == 'register' else ''

def _is_initvar_annotation(annotation: ast.expr) -> bool:
    match annotation:
        case ast.Name(id='InitVar') | ast.Attribute(attr='InitVar'): return True
        case ast.Subscript(): return _name_or_attr_tail(annotation.value) == 'InitVar'
    return False

def _parse_field_default(value: ast.expr) -> tuple[str, tuple[ast.expr, ...]]:
    if isinstance(value, ast.Call) and _name_or_attr_tail(value.func) == 'field':
        parts = [f'{kw.arg}={ast.unparse(kw.value)}' for kw in value.keywords if kw.arg]
        rendered = ', '.join(parts) if parts else 'field(...)'
        factories = tuple(kw.value for kw in value.keywords if kw.arg == _DEFAULT_FACTORY_KEYWORD)
    else: rendered, factories = (ast.unparse(value), ())
    return (f'{rendered[:61]}...' if len(rendered) > 64 else rendered, factories)

def _extract_field_default(value: ast.expr) -> str: return _parse_field_default(value)[0]

def _extract_dataclass_fields(class_node: ast.ClassDef) -> tuple[tuple[DataclassFieldTuple, ...], tuple[DefaultFactoryTuple, ...], tuple[str, ...], tuple[str, ...]]:
    items: list[DataclassFieldTuple] = []; factories: list[DefaultFactoryTuple] = []; init_vars: list[str] = []; class_vars: list[str] = []
    for node in class_node.body:
        if not isinstance(node, ast.AnnAssign) or not (fn := _bare_name_id(node.target)): continue
        if _is_classvar_annotation(node.annotation): class_vars.append(fn)
        elif _is_initvar_annotation(node.annotation): init_vars.append(fn)
        else:
            summary, default_factories = _parse_field_default(node.value) if node.value is not None else ('', ())
            items.append((fn, ast.unparse(node.annotation), summary))
            factories.extend((fn, f.lineno, ExpressionReference.decoded(f).qualified_name or '') for f in default_factories)
    return (tuple(items), tuple(factories), tuple(init_vars), tuple(class_vars))

def _collect_class_members(body: Sequence[ast.stmt]) -> tuple[ClassMemberTuple, ...]:
    members: list[ClassMemberTuple] = []
    for stmt in body:
        match stmt:
            case ast.FunctionDef() | ast.AsyncFunctionDef():
                is_prop = any(_is_property_decorator(d) for d in stmt.decorator_list)
                is_abs = any(_name_or_attr_tail(d) == 'abstractmethod' for d in stmt.decorator_list)
                is_cls = any(_decorator_label(d) == 'classmethod' for d in stmt.decorator_list)
                is_static = any(_decorator_label(d) == 'staticmethod' for d in stmt.decorator_list)
                members.append((stmt.name, 'property' if is_prop else 'classmethod' if is_cls else 'staticmethod' if is_static else 'method', stmt.lineno, _function_signature(stmt), is_abs, True))
            case ast.AnnAssign():
                if not (attr_name := _bare_name_id(stmt.target)): continue
                kind = 'classvar' if _is_classvar_annotation(stmt.annotation) else 'field'
                sig = f'{attr_name}: {ast.unparse(stmt.annotation)}'
                for val in optional_values(stmt):
                    if (ds := _extract_field_default(val)): sig = f'{sig} = {ds}'
                members.append((attr_name, kind, stmt.lineno, sig, False, False))
            case ast.Assign():
                for target in stmt.targets:
                    if not (attr_name := _bare_name_id(target)): continue
                    val_src = _extract_field_default(stmt.value)
                    members.append((attr_name, 'attr', stmt.lineno, f'{attr_name} = {val_src}' if val_src else attr_name, False, False))
                    if attr_name == '__slots__':
                        members.extend((slot, 'slot', stmt.lineno, slot, False, False) for item in ast.walk(stmt.value) for slot in _constant_str_values(item))
    return tuple(members)

def _method_digests(body: Iterable[ast.AST]) -> tuple[tuple[str, str], ...]:
    digests: list[tuple[str, str]] = []
    for node in body:
        match node:
            case ast.FunctionDef() | ast.AsyncFunctionDef():
                stmts = node.body[1:] if ast.get_docstring(node) is not None else node.body
                digests.append((node.name, hashlib.sha256('\n'.join(ast.dump(n) for n in (*node.decorator_list, node.args, *stmts)).encode()).hexdigest()[:16]))
            case ast.AnnAssign():
                if (attr_name := _bare_name_id(node.target)):
                    parts = [ast.dump(node.annotation), *(ast.dump(v) for v in optional_values(node))]
                    digests.append((attr_name, hashlib.sha256('\n'.join(parts).encode()).hexdigest()[:16]))
            case ast.Assign():
                digest = hashlib.sha256(ast.dump(node.value).encode()).hexdigest()[:16]
                digests.extend((attr_name, digest) for target in node.targets if (attr_name := _bare_name_id(target)))
    return tuple(digests)

def _self_attr(node: ast.AST) -> str:
    return node.attr if isinstance(node, ast.Attribute) and _bare_name_id(node.value) == 'self' else ''

def _value_meaning(node: ast.AST) -> str:
    match node:
        case ast.Constant(): return _CONSTANT_TYPE_NAMES.get(type(node.value), '')
        case ast.List(): return 'list'
        case ast.Dict(): return 'dict'
        case ast.Set(): return 'set'
        case ast.Tuple(): return 'tuple'
        case ast.Call(): return ast.unparse(node.func)
    return ''

def _method_instance_fields(stmt: ast.stmt) -> list[InstanceFieldTuple]:
    if not isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)): return []
    if {ast.unparse(d).rsplit('.', 1)[-1] for d in stmt.decorator_list} & {'staticmethod', 'classmethod'}: return []
    writes: list[InstanceFieldTuple] = []
    seen: dict[str, int] = {}
    def _rec(attr: str, lineno: int, meaning: str) -> None:
        if (idx := seen.get(attr)) is not None:
            pa, pm, pl, pmean = writes[idx]
            if meaning and (not pmean or pmean == 'None'): writes[idx] = (pa, pm, pl, meaning)
            return
        seen[attr] = len(writes)
        writes.append((attr, stmt.name, lineno, meaning))
    pending = list(stmt.body)
    idx = 0
    while idx < len(pending):
        cur = pending[idx]; idx += 1
        match cur:
            case ast.AnnAssign():
                if (a := _self_attr(cur.target)): _rec(a, cur.lineno, ast.unparse(cur.annotation))
            case ast.Assign():
                m = _value_meaning(cur.value)
                for t in cur.targets:
                    if (a := _self_attr(t)): _rec(a, cur.lineno, m)
            case ast.AugAssign():
                if (a := _self_attr(cur.target)): _rec(a, cur.lineno, '')
            case ast.If() | ast.For() | ast.AsyncFor() | ast.While(): pending.extend(cur.body); pending.extend(cur.orelse)
            case ast.With() | ast.AsyncWith(): pending.extend(cur.body)
            case ast.Try() | ast.TryStar():
                pending.extend(cur.body)
                for h in cur.handlers: pending.extend(h.body)
                pending.extend(cur.orelse); pending.extend(cur.finalbody)
            case ast.Match():
                for c in cur.cases: pending.extend(c.body)
    return writes

def _extract_family_key_spec(class_node: ast.ClassDef) -> FamilyKeySpecTuple:
    kw_map = {kw.arg: kw.value for kw in class_node.keywords if kw.arg}
    affix = ''
    if (affix_node := kw_map.get('affix')) is not None:
        for raw in _constant_str_values(affix_node): affix = raw
    explicit_name = ''
    is_unnamed = False
    if (decl_node := kw_map.get('declared_name')) is not None and isinstance(decl_node, ast.Constant):
        if isinstance(decl_node.value, str): explicit_name = decl_node.value
        elif decl_node.value is None: is_unnamed = True
    if not explicit_name and not is_unnamed:
        for stmt in class_node.body:
            match stmt:
                case ast.Assign(targets=[t], value=val) if _bare_name_id(t) in _MEMBER_ROSTER_ATTR_NAMES:
                    for raw in _constant_str_values(val): explicit_name = raw
                case ast.AnnAssign(target=t) if _bare_name_id(t) in _MEMBER_ROSTER_ATTR_NAMES:
                    for val in optional_values(stmt):
                        for raw in _constant_str_values(val): explicit_name = raw
            if explicit_name: break
    return (affix, explicit_name, is_unnamed)

def _is_nominal_family_class(class_node: ast.ClassDef, raw_bases: tuple[str, ...]) -> bool:
    if any((t := b.rsplit('.', 1)[-1]).endswith('Family') or t == 'Case' for b in raw_bases): return True
    return not {kw.arg for kw in class_node.keywords if kw.arg}.isdisjoint({'affix', 'declared_name'}) or any(_dotted_name(kw.value).rsplit('.', 1)[-1] == 'AutoRegisterMeta' for kw in class_node.keywords)

def _resolve_expr_to_symbol(expr: ast.expr, import_bindings: Mapping[str, str], module_name: str, local_top_level: frozenset[str]) -> str:
    if not (dotted := _dotted_name(expr)): return ast.unparse(expr)
    head, sep, rest = dotted.partition('.')
    if head in import_bindings: return f'{import_bindings[head]}.{rest}' if sep else import_bindings[head]
    return f'{module_name}.{dotted}' if head in local_top_level else dotted

class _DeclarationFreeNames:
    def __init__(self) -> None:
        self._declarations: dict[ast.AST, tuple[str, ...]] = {}
        self._requested_functions: frozenset[ast.FunctionDef | ast.AsyncFunctionDef] = frozenset()
    def request_functions(self, nodes: Sequence[ast.FunctionDef | ast.AsyncFunctionDef]) -> None: self._requested_functions |= frozenset(nodes)
    def _collect_scope(self, root: ast.AST) -> tuple[set[str], set[str]]:
        bound: set[str] = set(); loaded: set[str] = set()
        def _add_args(args: ast.arguments) -> None:
            bound.update(a.arg for a in (*args.posonlyargs, *args.args, *args.kwonlyargs, *variadic_parameters(args)))
        def _nested(n: ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef) -> None:
            nonlocal bound, loaded
            bound.add(n.name)
            cb, cl = self._collect_scope(n)
            self._declarations[n] = tuple(sorted(cl - cb - _BUILTIN_NAMES))
            if len(bound) < len(cb): bound, cb = cb, bound
            bound.update(cb)
            if len(loaded) < len(cl): loaded, cl = cl, loaded
            loaded.update(cl)
        def _walk(node: ast.AST) -> None:
            match node:
                case ast.FunctionDef() | ast.AsyncFunctionDef():
                    if node is not root:
                        if node in self._requested_functions: _nested(node); return
                        bound.add(node.name)
                    _add_args(node.args)
                case ast.Lambda(): _add_args(node.args)
                case ast.ClassDef() if node is not root: _nested(node); return
                case ast.arg(): bound.add(node.arg)
                case ast.ExceptHandler(): bound.update(capture_names(node))
                case ast.comprehension(): _collect_bound_targets(node.target, bound)
                case ast.Import() | ast.ImportFrom(): bound.update(a.asname or a.name.split('.', 1)[0] for a in node.names)
                case ast.Name():
                    if isinstance(node.ctx, (ast.Store, ast.Del)): bound.add(node.id)
                    elif isinstance(node.ctx, ast.Load): loaded.add(node.id)
                    return
            for ch in ast.iter_child_nodes(node): _walk(ch)
        _walk(root)
        return (bound, loaded)
    def for_node(self, node: ast.AST) -> tuple[str, ...]:
        if node not in self._declarations:
            b, l = self._collect_scope(node)
            self._declarations[node] = tuple(sorted(l - b - _BUILTIN_NAMES))
        return self._declarations[node]

class _TopLevelImportStatementCollector:
    def __init__(self, identity: PythonImportNamespace, *, include_nested: bool=False) -> None:
        self._identity = identity
        self._include_nested = include_nested
        self.edges: list[ImportEdgeTuple] = []
        self.top_bindings: dict[str, str] = {}
        self.type_checking_imports: set[str] = set()
        self.symbol_local_imports: set[tuple[str, str]] = set()
        self._in_type_checking = False
    def record_import(self, stmt: ast.Import, *, top_level: bool, enclosing_symbol: str='') -> None:
        for alias in stmt.names:
            self.edges.append((alias.name, (), stmt.lineno, top_level))
            if top_level:
                if self._in_type_checking: self.type_checking_imports.add(alias.name)
                if alias.asname: self.top_bindings[alias.asname] = alias.name
                else: root = alias.name.split('.', 1)[0]; self.top_bindings[root] = root
            elif enclosing_symbol: self.symbol_local_imports.add((enclosing_symbol, alias.name))
    def record_import_from(self, stmt: ast.ImportFrom, *, top_level: bool, enclosing_symbol: str='') -> None:
        mods = import_modules(stmt)
        if not (resolved := self._identity.resolve_import_from_module(imported_module=mods[0] if mods else None, level=stmt.level)): return
        self.edges.append((resolved, tuple(a.name for a in stmt.names), stmt.lineno, top_level))
        if top_level:
            if self._in_type_checking: self.type_checking_imports.add(resolved)
            for a in stmt.names:
                if '*' not in a.name: self.top_bindings[a.asname or a.name] = f'{resolved}.{a.name}'
        elif enclosing_symbol:
            for a in stmt.names:
                self.symbol_local_imports.add((enclosing_symbol, resolved if '*' in a.name else f'{resolved}.{a.name}'))
    def _walk_nested(self, node: ast.AST, enclosing: str) -> None:
        match node:
            case ast.Import(): self.record_import(node, top_level=False, enclosing_symbol=enclosing); return
            case ast.ImportFrom(): self.record_import_from(node, top_level=False, enclosing_symbol=enclosing); return
            case ast.ClassDef() | ast.FunctionDef() | ast.AsyncFunctionDef():
                enclosing = enclosing or node.name
        for field_name, value in ast.iter_fields(node):
            if field_name in _STMT_CONTAINER_FIELDS:
                for child in value: self._walk_nested(child, enclosing)
    def walk_top_level(self, stmts: Sequence[ast.stmt]) -> None:
        for stmt in stmts:
            match stmt:
                case ast.Import(): self.record_import(stmt, top_level=True)
                case ast.ImportFrom(): self.record_import_from(stmt, top_level=True)
                case ast.If():
                    is_tc = (isinstance(stmt.test, ast.Name) and stmt.test.id == 'TYPE_CHECKING') or (isinstance(stmt.test, ast.Attribute) and stmt.test.attr == 'TYPE_CHECKING')
                    if is_tc:
                        prev = self._in_type_checking; self._in_type_checking = True
                        self.walk_top_level(stmt.body)
                        self._in_type_checking = prev
                    else: self.walk_top_level(stmt.body)
                    self.walk_top_level(stmt.orelse)
                case ast.Try():
                    self.walk_top_level(stmt.body)
                    for h in stmt.handlers: self.walk_top_level(h.body)
                    self.walk_top_level(stmt.orelse); self.walk_top_level(stmt.finalbody)
                case _ if self._include_nested: self._walk_nested(stmt, '')

def _collect_imports(tree: ast.Module, identity: PythonImportNamespace) -> tuple[tuple[ImportEdgeTuple, ...], dict[str, str], tuple[str, ...], tuple[tuple[str, str], ...]]:
    collector = _TopLevelImportStatementCollector(identity, include_nested=True)
    collector.walk_top_level(tree.body)
    return (tuple(collector.edges), collector.top_bindings, tuple(sorted(collector.type_checking_imports)), tuple(sorted(collector.symbol_local_imports)))

def _is_pure_declaration_stmt(node: ast.AST) -> bool:
    match node:
        case ast.ClassDef() | ast.FunctionDef() | ast.AsyncFunctionDef() | ast.TypeAlias() | ast.Pass(): return True
        case ast.AnnAssign(): return bool(_bare_name_id(node.target))
        case ast.Assign(): return bool(node.targets) and all(bool((nm := _bare_name_id(t))) and nm != '__all__' for t in node.targets)
        case ast.If(): return _is_pure_declaration_if(node)
    return False

def _is_pure_declaration_if(stmt: ast.If) -> bool:
    match stmt.test:
        case ast.Name(id='TYPE_CHECKING') | ast.Attribute(attr='TYPE_CHECKING'): return False
        case ast.Compare() if ast.unparse(stmt.test) in _MAIN_COMPARE_TEXTS: return False
    branch_stmts = (*stmt.body, *stmt.orelse)
    return bool(branch_stmts) and all(_is_pure_declaration_stmt(child) for child in branch_stmts)

def _flatten_top_level_decls(stmts: Sequence[ast.stmt], free_names: _DeclarationFreeNames, guard_free_names: tuple[str, ...]=()) -> list[tuple[ast.stmt, tuple[str, ...]]]:
    out: list[tuple[ast.stmt, tuple[str, ...]]] = []
    for stmt in stmts:
        if isinstance(stmt, ast.If) and _is_pure_declaration_if(stmt):
            ng = tuple(sorted({*guard_free_names, *free_names.for_node(stmt.test)}))
            out.extend(_flatten_top_level_decls(stmt.body, free_names, ng))
            out.extend(_flatten_top_level_decls(stmt.orelse, free_names, ng))
        else: out.append((stmt, guard_free_names))
    return out

def _collect_top_level_names(decls: Sequence[tuple[ast.stmt, tuple[str, ...]]]) -> frozenset[str]:
    names: set[str] = set()
    for stmt, _guard in decls:
        if isinstance(stmt, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)): names.add(stmt.name)
        elif isinstance(stmt, ast.AnnAssign) and (ident := _bare_name_id(stmt.target)): names.add(ident)
        elif isinstance(stmt, ast.TypeAlias) and (ident := _bare_name_id(stmt.name)): names.add(ident)
        elif isinstance(stmt, ast.Assign): names.update(ident for t in stmt.targets if (ident := _bare_name_id(t)))
        elif isinstance(stmt, ast.Expr) and (synth := _synthetic_dynamic_class_def(stmt)) is not None: names.add(synth.name)
    return frozenset(names)

def _collect_class_defs(stmts: Sequence[ast.stmt]) -> list[ast.ClassDef]:
    out: list[ast.ClassDef] = []
    for stmt in stmts:
        if isinstance(stmt, ast.ClassDef): out.append(stmt)
        elif (synth := _synthetic_dynamic_class_def(stmt)) is not None: out.append(synth)
    return out

def _collect_lexical_symbols(*, module_name: str, top_level_decls: Sequence[tuple[ast.stmt, tuple[str, ...]]], nested_functions: Sequence[object], free_names: _DeclarationFreeNames, source: str) -> list[QuerySymbolRecord]:
    segments = SourceLineSegmentAuthority(source)
    symbols: list[QuerySymbolRecord] = []
    seen: set[str] = set()
    handler_ordinals: dict[str, int] = defaultdict(int)
    def _append(stmt: ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef, qual: str, *, fnames: tuple[str, ...], decl_kind: str, call_sig: str, reg_owner: str='') -> None:
        symbols.append(QuerySymbolRecord(fqn=f'{module_name}.{qual}', owner_module=module_name, local_qualname=qual, line_span=(stmt.lineno, _node_end_line(stmt)), doc_summary=first_docstring_line(stmt), decorator_names=tuple(_decorator_label(d) for d in stmt.decorator_list), free_names=fnames, decl_kind=decl_kind, call_sig=call_sig, registered_owner=reg_owner, source_start_line=segments.decorated_node_start_line(stmt)))
    def _collect_cls(cls_stmt: ast.ClassDef, prefix: str, guard_fn: tuple[str, ...]=()) -> None:
        qual = f'{prefix}.{cls_stmt.name}' if prefix else cls_stmt.name
        if qual not in seen:
            seen.add(qual)
            bases_str = ', '.join(_expr_label(b) for b in cls_stmt.bases)
            cf = free_names.for_node(cls_stmt)
            if guard_fn: cf = tuple(sorted({*cf, *guard_fn}))
            _append(cls_stmt, qual, fnames=cf, decl_kind=ClassDecl.label, call_sig=f'class {cls_stmt.name}({bases_str})' if bases_str else f'class {cls_stmt.name}')
        for child_cls in _collect_class_defs(cls_stmt.body): _collect_cls(child_cls, qual)
    def _record_stmt(stmt: ast.stmt, guard_fn: tuple[str, ...], scope: tuple[str, ...]=()) -> None:
        fn_set = free_names.for_node(stmt)
        if guard_fn: fn_set = tuple(sorted({*fn_set, *guard_fn}))
        match stmt:
            case ast.ClassDef(): _collect_cls(stmt, '', guard_fn)
            case ast.FunctionDef() | ast.AsyncFunctionDef():
                reg_owner = next((o for d in stmt.decorator_list if (o := _singledispatch_register_owner(d))), '')
                qual = '.'.join((*scope, stmt.name))
                if reg_owner and stmt.name == '_':
                    so = '.'.join((*scope, reg_owner))
                    handler_ordinals[so] += 1
                    qual = f'{so}.__register_{handler_ordinals[so]}'
                if qual not in seen:
                    seen.add(qual)
                    _append(stmt, qual, fnames=fn_set, decl_kind=AsyncFunctionDecl.label if isinstance(stmt, ast.AsyncFunctionDef) else FunctionDecl.label, call_sig=_function_signature(stmt), reg_owner=reg_owner)
            case ast.AnnAssign():
                if (name := _bare_name_id(stmt.target)) and name not in seen:
                    seen.add(name)
                    symbols.append(QuerySymbolRecord.binding(owner_module=module_name, name=name, line_span=(stmt.lineno, _node_end_line(stmt)), free_names=fn_set, decl_kind=AssignmentDecl.label, call_sig=f'{name}: {ast.unparse(stmt.annotation)}'))
            case ast.TypeAlias():
                if (name := _bare_name_id(stmt.name)) and name not in seen:
                    seen.add(name)
                    vs = _extract_field_default(stmt.value)
                    symbols.append(QuerySymbolRecord.binding(owner_module=module_name, name=name, line_span=(stmt.lineno, _node_end_line(stmt)), free_names=fn_set, decl_kind=TypeAliasDecl.label, call_sig=f'type {name} = {vs}' if vs else f'type {name}'))
            case ast.Assign():
                for t in stmt.targets:
                    if (name := _bare_name_id(t)) and name not in seen:
                        seen.add(name)
                        vs = _extract_field_default(stmt.value)
                        symbols.append(QuerySymbolRecord.binding(owner_module=module_name, name=name, line_span=(stmt.lineno, _node_end_line(stmt)), free_names=fn_set, decl_kind=AssignmentDecl.label, call_sig=f'{name} = {vs}' if vs else name))
    for stmt, guard_fn in top_level_decls: _record_stmt(stmt, guard_fn)
    for decl in nested_functions: _record_stmt(decl.node, (), decl.scope)
    return symbols

def member_source_spans(tree: ast.Module, source: str) -> dict[int, tuple[int, int]]:
    segments = SourceLineSegmentAuthority(source)
    spans: dict[int, tuple[int, int]] = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)): spans[node.lineno] = (segments.decorated_node_start_line(node), _node_end_line(node))
        elif isinstance(node, (ast.Assign, ast.AnnAssign)): spans.setdefault(node.lineno, (node.lineno, _node_end_line(node)))
    return spans

class _RuntimeClassBases(_ModuleSyntaxProbe):
    def __init__(self, tree: ast.Module) -> None:
        super().__init__(tree)
        self._bases: list[ast.expr] = []
    @property
    def bases(self) -> list[ast.expr]:
        _ = self.collected
        return self._bases
    def visit_Call(self, node: ast.Call) -> None:
        self._bases.extend(BuiltinCall.decoded(node).created_class_bases)
        super().visit_Call(node)

class _ModuleSyntaxFacts(_FirstUseIndex, _RuntimeClassBases): """Original use positions and dynamic class bases share one syntax walk."""

def compile_summary_request(request: PendingModuleSummary) -> ModuleCompilationOutcome:
    try: inputs, source_text, syntax, tree = request.prepare()
    except SyntaxError as error: return ForeignSyntaxSkip(source_path=error.filename or request.display_source_path, lineno=error.lineno, reason=error.msg or 'invalid syntax')
    return CompiledModuleSummary(summary=_summarize_module(inputs, tree, source_text), syntax=syntax)

def _build_class_record(cls_node: ast.ClassDef, *, module_name: str, qual: str, top_bindings: Mapping[str, str], local_top_level: frozenset[str], free_names: tuple[str, ...], member_types: tuple[tuple[str, str, str], ...], include_full_dataclass_flags: bool=True, subclass_hook_computes: bool=False, method_digests: tuple[tuple[str, str], ...]=()) -> QueryClassRecord:
    _raw = tuple(_expr_label(b) for b in cls_node.bases)
    _res = tuple(_resolve_expr_to_symbol(b, top_bindings, module_name, local_top_level) for b in cls_node.bases)
    raw_bases, resolved_bases = (_raw, _res) if not cls_node.type_params or any(b in ('typing.Generic', 'Generic') for b in (*_res, *_raw)) else ((*_raw, 'typing.Generic'), (*_res, 'typing.Generic'))
    is_dc = is_frozen = kw_only = False
    init_enabled = True
    for dec in cls_node.decorator_list:
        dc, frz, kwo, init_flag = _parse_dataclass_decorator(dec)
        if dc:
            is_dc = True
            init_enabled = init_enabled and init_flag
            if include_full_dataclass_flags: is_frozen = is_frozen or frz; kw_only = kw_only or kwo
    members = _collect_class_members(cls_node.body)
    instance_fields = tuple(item for stmt in cls_node.body for item in _method_instance_fields(stmt))
    dc_fields, dc_factories, dc_init_vars, dc_class_vars = _extract_dataclass_fields(cls_node) if is_dc else ((), (), (), ())
    enum_vals = tuple((mn, raw) for st in cls_node.body if isinstance(st, ast.Assign) and len(st.targets) == 1 and (mn := _bare_name_id(st.targets[0])) and not mn.startswith('_') for raw in _constant_str_values(st.value)) if any(b.rsplit('.', 1)[-1] in _ENUM_BASE_NAMES for b in raw_bases) else ()
    return QueryClassRecord(fqn=f'{module_name}.{qual}', owner_module=module_name, local_qualname=qual, line_span=(cls_node.lineno, _node_end_line(cls_node)), doc_summary=first_docstring_line(cls_node), decorator_names=tuple(_decorator_label(d) for d in cls_node.decorator_list), free_names=free_names, short_name=cls_node.name, raw_bases=raw_bases, resolved_bases=resolved_bases, dataclass_flags=(is_dc, is_frozen, kw_only), is_nominal_family=_is_nominal_family_class(cls_node, raw_bases), is_abstract=any(m[4] for m in members) or any(b.rsplit('.', 1)[-1] == 'ABC' for b in raw_bases), members=members, dataclass_fields=dc_fields, dataclass_init_enabled=init_enabled, dataclass_init_vars=dc_init_vars, dataclass_class_vars=dc_class_vars, default_factories=dc_factories if include_full_dataclass_flags else (), family_key_spec=_extract_family_key_spec(cls_node), enum_member_values=enum_vals, member_types=member_types, subclass_hook_computes=subclass_hook_computes, method_digests=method_digests, instance_fields=instance_fields, is_dynamic_factory=isinstance(cls_node, SyntheticClassDef))

def _summarize_module(inputs: SummaryInput, tree: ast.Module, source_text: QuerySourceText) -> ModuleSummary:
    module_name = inputs.import_name
    import_edges, top_bindings, type_checking_imports, symbol_local_imports = _collect_imports(tree, inputs)
    _top_int: set[str] = set(); _all_int: set[str] = set(); _top_ext: set[str] = set(); _all_ext: set[str] = set()
    for target_mod, _names, _line, is_top in import_edges:
        if (root_pkg := target_mod.split('.', 1)[0]) in inputs.repo_roots:
            _all_int.add(target_mod)
            if is_top: _top_int.add(target_mod)
        elif root_pkg and root_pkg not in _STDLIB_ROOTS:
            _all_ext.add(root_pkg)
            if is_top: _top_ext.add(root_pkg)
    free_name_facts = _DeclarationFreeNames()
    top_level_decls = tuple(_flatten_top_level_decls(tree.body, free_name_facts))
    local_top_level = _collect_top_level_names(top_level_decls)
    local_class_names = frozenset(c.name for c in _collect_class_defs([s for s, _ in top_level_decls]))
    runtime_bases = _ModuleSyntaxFacts.of(tree)
    collector = _ReferenceAndFieldCollector(module_name=module_name, module_bindings=ModuleNominalBindingTimeline.from_syntax(tree, inputs), top_bindings=top_bindings, local_top_level=local_top_level, local_class_names=local_class_names, first_uses=runtime_bases)
    collector.precollect_module(tree)
    collector.visit(tree)
    free_name_facts.request_functions(tuple(d.node for d in collector.nested_functions))
    callees = module_callees(tree.body)
    classes: list[QueryClassRecord] = []
    def _collect_classes(stmts: Sequence[ast.stmt], prefix: str) -> None:
        for cls_node in _collect_class_defs(stmts):
            qual = f'{prefix}.{cls_node.name}' if prefix else cls_node.name
            cs = CreatedClassStore.of_module_callees(cls_node, callees)
            classes.append(_build_class_record(cls_node, module_name=module_name, qual=qual, top_bindings=top_bindings, local_top_level=local_top_level, free_names=free_name_facts.for_node(cls_node), member_types=collector.class_member_type_rows(f'{module_name}.{qual}'), subclass_hook_computes=cs.subclass_hook_bindings().computed or cs.instance_new_computes(), method_digests=_method_digests(cls_node.body)))
            _collect_classes(cls_node.body, qual)
    _collect_classes(tuple(s for s, _ in top_level_decls), '')
    symbols = _collect_lexical_symbols(module_name=module_name, top_level_decls=top_level_decls, nested_functions=collector.nested_functions, free_names=free_name_facts, source=source_text.text)
    lightweight = collect_module_lightweight_declarations(tree)
    return ModuleSummary(inputs=inputs, source_text=source_text, record_factory=partial(QueryModuleRecord, import_name=module_name, import_edges=import_edges, internal_imports=tuple(sorted(_top_int)), all_internal_imports=tuple(sorted(_all_int)), external_roots=tuple(sorted(_top_ext)), all_external_roots=tuple(sorted(_all_ext)), classes=tuple(classes), symbols=tuple(symbols), type_aliases=lightweight.type_aliases, marker_classes=lightweight.marker_classes, rosters=tuple(collector.rosters), func_return_types=collector.module_func_type_rows(), argv_builders=tuple(collector.argv_builders), namespace_dests=tuple(filter(None, collector.namespace_dests)), param_signatures=tuple(collector.param_signatures), call_args=tuple(collector.call_args), member_bindings=tuple(collector.member_bindings), signatures=tuple(collector.signatures), call_shapes=tuple(collector.call_shapes), class_calls=tuple(collector.class_calls), constructions=tuple(collector.constructions), receiver_constructions=tuple(collector.receiver_constructions), super_calls=tuple(collector.super_calls), runtime_class_bases=tuple(_resolve_expr_to_symbol(b, top_bindings, module_name, local_top_level) for b in runtime_bases.bases), docstrings=tuple(collector.docstrings), top_import_bindings=tuple(sorted(top_bindings.items())), type_checking_imports=type_checking_imports, symbol_local_imports=symbol_local_imports), references=tuple(collector.references), field_accesses=tuple(collector.field_accesses), call_sites=tuple(collector.call_sites))
