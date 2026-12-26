from __future__ import annotations
import ast
from collections import deque
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
import re
from nominal_refactor_advisor.ast_field_decoders import declared_annotations, end_column_offsets, end_line_numbers, kwarg_parameters, vararg_parameters
from nominal_refactor_advisor.class_index import CompactClassFamilyIndex, CompactIndexedClass
from nominal_refactor_advisor.refactors.dynamic_declaration_lowering import DynamicTargetLoweringOperation
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot, FindingRecipeEvaluation
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.codemod_source_edits import NominalSourceEdit, SourceFileDeletion, SourceSpanEdit
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.refactors.class_overlap import OverlapClass, source_rewrite_target
from nominal_refactor_advisor.refactors.collapse_mixin import _ScopedRefCollectorBase, _TopLevelBindingsCollector, _append_import_lines_edit, _base_simple_name, _class_line_bounds, _module_has_future_annotations, _open_extension_ancestor_refusal_reason, _registered_family_refusal_reason, _string_import_refusal_reason
from nominal_refactor_advisor.refactors.expression_pattern import _ATOM_EXPR_TYPES
from nominal_refactor_advisor.refactors.finding_recipes import FindingRecipeSynthesizer
from nominal_refactor_advisor.refactors.restated_bases import ClassHeaderSpanSourceAuthority
from nominal_refactor_advisor.semantic_match import as_ast, constant_str, iter_ast_nodes, name_id, self_attr_name as _self_attr_name, tuple_or_list_elts

_PROTOCOL_BASE_NAME = 'Protocol'
_PROTECTED_FILENAMES = frozenset({'__init__.py', '__main__.py'})
_CONTRACT_EXCLUDED_ATTRS = frozenset({'__slots__', '__doc__', '__all__', '__module__'})
_TEST_DIR_NAMES = frozenset({'tests', 'test'})
_PHANTOM_FALLBACK_TYPES = frozenset({'Any', 'object'})
_TYPING_MODULE_NAMES = frozenset({'typing', 'typing_extensions'})
_TYPEVAR_CONSTRUCTOR_NAMES = frozenset({'TypeVar', 'ParamSpec', 'TypeVarTuple'})
_NON_PHANTOM_BASE_NAMES = frozenset({'Enum', 'IntEnum', 'StrEnum', 'Flag', 'IntFlag', 'ReprEnum', 'TypedDict', 'NamedTuple', 'BaseException', 'Exception', 'RuntimeError', 'ValueError', 'TypeError', 'KeyError', 'LookupError', 'OSError', 'IOError', 'AttributeError', 'IndexError', 'NotImplementedError', 'Warning', 'UserWarning', 'DeprecationWarning'})
_ATOMIC_UNWRAP_EXPR_TYPES = (*_ATOM_EXPR_TYPES, ast.List, ast.Tuple, ast.Set, ast.Dict, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp, ast.JoinedStr)


def _is_test_path(file_path: str) -> bool:
    p = Path(file_path)
    return p.name.startswith('test_') or p.name.endswith('_test.py') or any(part in _TEST_DIR_NAMES for part in p.parts)


def _decorator_leaf_name(decorator: ast.expr) -> str:
    while isinstance(decorator, ast.Call): decorator = decorator.func
    return decorator.id if isinstance(decorator, ast.Name) else decorator.attr if isinstance(decorator, ast.Attribute) else ''


def _is_abstract_method(node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    return any(_decorator_leaf_name(dec) == 'abstractmethod' for dec in node.decorator_list)


def _is_protocol_class(cls: CompactIndexedClass, class_index: CompactClassFamilyIndex) -> bool:
    return any(base.rsplit('.', 1)[-1] == _PROTOCOL_BASE_NAME for base in cls.declared_base_names)


def _has_dataclass_decorator(class_node: ast.ClassDef) -> bool:
    return any(_decorator_leaf_name(dec) == 'dataclass' for dec in class_node.decorator_list)


def _import_matches_module(imported_module: str, target_module: str) -> bool:
    return imported_module == target_module or imported_module.endswith(f'.{target_module}')


def _line_byte_starts(source_lines_bytes: Sequence[bytes]) -> list[int]:
    starts, offset = [0], 0
    for line_b in source_lines_bytes:
        offset += len(line_b)
        starts.append(offset)
    return starts


def _import_from_remaining_line(imp: ast.ImportFrom, dropped_names: frozenset[str]) -> str:
    if not (remaining := [a for a in imp.names if a.name not in dropped_names]): return ''
    indent, mod_str = ' ' * imp.col_offset, f"{'.' * imp.level}{imp.module or ''}"
    rendered = [f'{a.name} as {a.asname}' if a.asname else a.name for a in remaining]
    single = f"{indent}from {mod_str} import {', '.join(rendered)}\n"
    if (imp.end_lineno or imp.lineno) > imp.lineno and len(rendered) > 3:
        return f"{indent}from {mod_str} import (\n{''.join(f'{indent}    {n},\n' for n in rendered)}{indent})\n"
    return single


def _is_thin_module_boilerplate(stmt: ast.stmt) -> bool:
    match stmt:
        case ast.Import() | ast.ImportFrom(): return True
        case ast.Expr(value=ast.Constant(value=str() as s)) if s: return True
        case ast.Assign(targets=[ast.Name(id='__all__')]) | ast.AnnAssign(target=ast.Name(id='__all__')): return True
        case ast.If(test=ast.Name(id='TYPE_CHECKING'), orelse=[]): return True
    return False


class _ContractBodyInspector:
    def __init__(self) -> None:
        self.required_methods: set[str] = set()
        self.required_attrs: set[str] = set()
        self.has_concrete_method = False
        self.has_concrete_state = False
    @classmethod
    def inspect(cls, class_node: ast.ClassDef) -> _ContractBodyInspector:
        ins = cls()
        for stmt in class_node.body:
            match stmt:
                case ast.FunctionDef() | ast.AsyncFunctionDef():
                    if stmt.name == '__init__': ins.has_concrete_state = True; continue
                    is_stub = all(isinstance(s, ast.Pass) or (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant) and (s.value.value is Ellipsis or type(s.value.value) is str)) for s in stmt.body)
                    if not (_is_abstract_method(stmt) or is_stub): ins.has_concrete_method = True
                    is_dunder = stmt.name.startswith('__') and stmt.name.endswith('__')
                    if any(_decorator_leaf_name(d) in {'property', 'cached_property'} for d in stmt.decorator_list):
                        if not is_dunder: ins.required_attrs.add(stmt.name)
                    elif stmt.name == '__call__' or not is_dunder: ins.required_methods.add(stmt.name)
                case ast.AnnAssign():
                    if (nm := name_id(stmt.target)) and nm not in _CONTRACT_EXCLUDED_ATTRS:
                        if stmt.value is not None: ins.has_concrete_state = True
                        if not (nm.startswith('__') and nm.endswith('__')): ins.required_attrs.add(nm)
                case ast.Assign():
                    for t in stmt.targets:
                        if (nm := name_id(t)) and nm not in _CONTRACT_EXCLUDED_ATTRS:
                            ins.has_concrete_state = True
                            if not (nm.startswith('__') and nm.endswith('__')): ins.required_attrs.add(nm)
        return ins


class _AnyReferenceFinder:
    def __init__(self, target_name: str, excluded_ids: frozenset[int]) -> None:
        self._target, self._excluded = target_name, excluded_ids
        self.found, self.first_lineno = False, 0
    def visit(self, root: ast.AST) -> None:
        stack = [root]
        while stack and not self.found:
            node = stack.pop()
            if id(node) in self._excluded: continue
            match node:
                case ast.Name(id=ident) if ident == self._target:
                    self.found, self.first_lineno = True, node.lineno
                case ast.Attribute(attr=attr) if attr == self._target:
                    self.found, self.first_lineno = True, node.lineno
                case ast.ImportFrom(names=names):
                    if any(a.name == self._target or a.asname == self._target for a in names):
                        self.found, self.first_lineno = True, node.lineno
                case _: stack.extend(reversed(tuple(ast.iter_child_nodes(node))))


class _AllExportFinder:
    def __init__(self) -> None:
        self._all_node: ast.Assign | ast.AnnAssign | None = None
        self.all_names: tuple[str, ...] = ()
    def visit(self, stmt: ast.AST) -> None:
        val: ast.expr | None = None
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and name_id(stmt.targets[0]) == '__all__' or isinstance(stmt, ast.AnnAssign) and name_id(stmt.target) == '__all__' and stmt.value is not None: val = stmt.value
        else: return
        self._all_node = stmt
        elts = val.elts if isinstance(val, (ast.List, ast.Tuple)) else ()
        self.all_names = tuple(e.value for e in elts) if elts and all(isinstance(e, ast.Constant) and type(e.value) is str and e.value for e in elts) else ()
    def excluded_ids(self) -> frozenset[int]: return frozenset() if self._all_node is None else frozenset((id(self._all_node),))
    def append_prune_edit(self, edits: list[NominalSourceEdit], file_path: str, deleted_names: frozenset[str], rationale: str) -> None:
        if self._all_node is None or not self.all_names: return
        kept = tuple(n for n in self.all_names if n not in deleted_names)
        if len(kept) == len(self.all_names): return
        s_ln, e_ln = self._all_node.lineno, self._all_node.end_lineno or self._all_node.lineno
        repl = (f"__all__ = ({', '.join(repr(n) for n in kept)}{',' if len(kept) == 1 else ''})\n",) if kept else ()
        edits.append(SourceSpanEdit.from_replacement_lines(file_path=file_path, start_line=s_ln, end_line=e_ln, replacement_lines=repl, rationale=rationale))
    @classmethod
    def in_module(cls, tree: ast.Module) -> _AllExportFinder:
        finder = cls()
        for stmt in tree.body: finder.visit(stmt)
        return finder


def _is_pure_abstract_contract_abc(contract: OverlapClass, inspector: _ContractBodyInspector, class_index: CompactClassFamilyIndex | None = None, *, allow_empty_marker: bool = False) -> bool:
    if not contract.facts.is_abstract or _has_dataclass_decorator(contract.node) or inspector.has_concrete_method or inspector.has_concrete_state: return False
    if class_index is not None:
        for sym in (contract.symbol, *class_index.ancestor_symbols(contract.symbol)):
            if (anc := class_index.classes_by_symbol.get(sym)) is None:
                if sym.rsplit('.', 1)[-1] in _NON_PHANTOM_BASE_NAMES: return False
            elif any(b.rsplit('.', 1)[-1].split('[', 1)[0] in _NON_PHANTOM_BASE_NAMES for b in anc.declared_base_names): return False
    return True if allow_empty_marker else bool(inspector.required_methods or inspector.required_attrs)


def _mro_member_sets_for_class(class_index: CompactClassFamilyIndex, symbol: str) -> tuple[frozenset[str], frozenset[str]]:
    members, methods = set(), set()
    for anc_sym in (symbol, *class_index.ancestor_symbols(symbol)):
        if (anc := class_index.classes_by_symbol.get(anc_sym)) is None: continue
        members.update(anc.method_names); methods.update(anc.method_names)
        members.update(d.name for d in anc.direct_member_declarations)
        members.update(d.name for d in anc.body_declarations)
        members.update(a for a, _ in anc.init_attribute_annotations)
        if (dc_fields := class_index.standard_dataclass_field_names(anc_sym)) is not None: members.update(dc_fields)
    return (frozenset(members), frozenset(methods))


class _StructuralSatisfierIndex:
    def __init__(self, class_index: CompactClassFamilyIndex) -> None:
        self._members_by_symbol: dict[str, tuple[frozenset[str], frozenset[str]]] = {}
        self._symbols_by_method: dict[str, set[str]] = {}
        for sym, cls in class_index.classes_by_symbol.items():
            if _is_test_path(cls.file_path) or _is_protocol_class(cls, class_index): continue
            all_members, callable_methods = _mro_member_sets_for_class(class_index, sym)
            if not callable_methods: continue
            self._members_by_symbol[sym] = (all_members, callable_methods)
            for m in callable_methods: self._symbols_by_method.setdefault(m, set()).add(sym)
    def satisfiers(self, contract_symbol: str, req_methods: frozenset[str], req_attrs: frozenset[str]) -> tuple[str, ...]:
        if not (req_all := req_methods | req_attrs) or not req_methods: return ()
        buckets = [self._symbols_by_method.get(m) for m in req_methods]
        if any(b is None for b in buckets): return ()
        non_empty = sorted((b for b in buckets if b is not None), key=len)
        cands = set(non_empty[0])
        for b in non_empty[1:]:
            cands.intersection_update(b)
            if not cands: return ()
        cands.discard(contract_symbol)
        return tuple(sorted(cands)) if not req_attrs else tuple(sorted(s for s in cands if req_all.issubset(self._members_by_symbol[s][0])))


def _structural_satisfiers(class_index: CompactClassFamilyIndex, contract_symbol: str, req_methods: frozenset[str], req_attrs: frozenset[str], *, satisfier_index: _StructuralSatisfierIndex | None = None) -> tuple[str, ...]:
    if not (req_all := req_methods | req_attrs): return ()
    if satisfier_index is not None and req_methods: return satisfier_index.satisfiers(contract_symbol, req_methods, req_attrs)
    return tuple(sorted(sym for sym, cls in class_index.classes_by_symbol.items() if sym != contract_symbol and not _is_test_path(cls.file_path) and not _is_protocol_class(cls, class_index) and (pair := _mro_member_sets_for_class(class_index, sym)) and req_all.issubset(pair[0]) and req_methods.issubset(pair[1])))


def _minimal_inheritance_roots(class_index: CompactClassFamilyIndex, symbols: Iterable[str]) -> tuple[str, ...]:
    sym_set = frozenset(symbols)
    return tuple(sym for sym in sorted(sym_set) if not any(anc in sym_set for anc in class_index.ancestor_symbols(sym)))


def _module_scoped_typevar_names(snapshot: CodemodSourceSnapshot, file_path: str) -> frozenset[str]:
    projections = snapshot.compact_class_projections
    if (target_proj := next((p for p in projections if p.file_path == file_path), None)) is None:
        tree_mod = snapshot.parsed_module_for_source_path(file_path).module
        return frozenset(tn for st in tree_mod.body if isinstance(st, ast.Assign) and len(st.targets) == 1 and (tn := name_id(st.targets[0])) and isinstance(st.value, ast.Call) and name_id(st.value.func) in _TYPEVAR_CONSTRUCTOR_NAMES)
    all_tvs = {'typing.AnyStr'} | {f'{p.module_name}.{tv}' for p in projections for tv in p.type_variable_names}
    in_scope = set(target_proj.type_variable_names)
    aliases_by_mod = {p.module_name: {**dict(p.type_checking_import_aliases), **dict(p.import_aliases)} for p in projections}
    for local_name, current in aliases_by_mod.get(target_proj.module_name, {}).items():
        seen: set[str] = set()
        while current not in seen:
            if current in all_tvs: in_scope.add(local_name); break
            seen.add(current)
            mod_name, dot, sym_name = current.rpartition('.')
            if not dot or not (current := aliases_by_mod.get(mod_name, {}).get(sym_name, '')): break
    return frozenset(in_scope)


def _subscript_typevar_items(base: ast.expr, typevar_names: frozenset[str]) -> tuple[str, ...]:
    if not typevar_names or (sub := as_ast(base, ast.Subscript)) is None: return ()
    starred_ids = {sid for st in iter_ast_nodes(sub.slice, ast.Starred) if (sid := name_id(st.value)) in typevar_names}
    return tuple(dict.fromkeys(f"{'*' if n.id in starred_ids else ''}{n.id}" for n in iter_ast_nodes(sub.slice, ast.Name) if n.id in typevar_names))


def _subscript_is_direct_typevar_passthrough(base: ast.expr, typevar_names: frozenset[str]) -> bool:
    if not typevar_names or (sub := as_ast(base, ast.Subscript)) is None: return False
    seen: set[str] = set()
    for elt in (tuple_or_list_elts(sub.slice) or (sub.slice,)):
        tv_id = name_id(elt.value) if isinstance(elt, ast.Starred) else name_id(elt)
        if tv_id is None or tv_id not in typevar_names or tv_id in seen: return False
        seen.add(tv_id)
    return True


def _module_import_adjacency(snapshot: CodemodSourceSnapshot, *, ignored_module: str = '', ignored_names: frozenset[str] = frozenset()) -> dict[str, frozenset[str]]:
    known = frozenset(m.module_name for m in snapshot.parsed_modules)
    def _match_known(cand: str) -> str:
        if cand in known: return cand
        dot = cand.find('.')
        while dot != -1:
            if (suf := cand[dot + 1:]) in known: return suf
            dot = cand.find('.', dot + 1)
        return ''
    adj: dict[str, frozenset[str]] = {}
    for parsed in snapshot.parsed_modules:
        edges: set[str] = set()
        parts = parsed.module_name.split('.')
        def _visit(node: ast.AST) -> None:
            match node:
                case ast.If() as n:
                    for st in (() if name_id(n.test) == 'TYPE_CHECKING' else n.body): _visit(st)
                    for st in n.orelse: _visit(st)
                case ast.Import() as n:
                    edges.update(m for a in n.names if (m := _match_known(a.name)))
                case ast.ImportFrom() as n:
                    base_mod = (n.module or '') if n.level == 0 else '.'.join([*(parts[:-n.level] if n.level <= len(parts) else []), *([n.module] if n.module else [])])
                    if (m := _match_known(base_mod)):
                        if ignored_module and ignored_names and _import_matches_module(base_mod, ignored_module) and all(a.name in ignored_names for a in n.names): return
                        edges.add(m)
                    edges.update(ms for a in n.names if base_mod and (ms := _match_known(f'{base_mod}.{a.name}')))
                case ast.FunctionDef() | ast.AsyncFunctionDef() | ast.ClassDef(): return
                case _:
                    for ch in ast.iter_child_nodes(node): _visit(ch)
        _visit(parsed.module)
        adj[parsed.module_name] = frozenset(edges)
    return adj


def _module_reaches(adjacency: dict[str, frozenset[str]], src: str, dst: str) -> bool:
    if src == dst: return True
    seen, queue = {src}, deque([src])
    while queue:
        for nb in adjacency.get(queue.popleft(), ()):
            if nb == dst: return True
            if nb not in seen: seen.add(nb); queue.append(nb)
    return False


def _type_param_names(params: Sequence[ast.type_param]) -> frozenset[str]:
    return frozenset(p.name for p in params if isinstance(p, (ast.TypeVar, ast.ParamSpec, ast.TypeVarTuple)))


def _collect_names_excluding(root: ast.AST, allowed: frozenset[str], excluded_ids: frozenset[int]) -> frozenset[str]:
    if not allowed: return frozenset()
    found, stack = set(), [root]
    while stack:
        cur = stack.pop()
        if excluded_ids and id(cur) in excluded_ids: continue
        if isinstance(cur, ast.Name) and cur.id in allowed: found.add(cur.id)
        stack.extend(ast.iter_child_nodes(cur))
    return frozenset(found)


def _apply_range_replacements_edits(file_path: str, source: str, replacements: Sequence[tuple[int, int, int, int, str]], rationale: str) -> tuple[SourceSpanEdit, ...]:
    if not replacements: return ()
    src_bytes = [line.encode('utf-8') for line in source.splitlines(keepends=True)]
    starts, full_bytes = _line_byte_starts(src_bytes), b''.join(src_bytes)
    windows: list[tuple[int, int, list[tuple[int, int, str]]]] = []
    for ln0, c0, ln1, c1, repl in sorted(replacements, key=lambda item: item[:4]):
        abs0, abs1 = starts[ln0 - 1] + c0, starts[ln1 - 1] + c1
        if windows and ln0 <= windows[-1][1]:
            ws, we, wi = windows[-1]
            windows[-1] = (ws, max(we, ln1), [*wi, (abs0, abs1, repl)])
        else: windows.append((ln0, ln1, [(abs0, abs1, repl)]))
    edits: list[SourceSpanEdit] = []
    for ws, we, wi in windows:
        base = starts[ws - 1]
        chunk = full_bytes[base:starts[we]]
        for abs0, abs1, repl in sorted(wi, key=lambda x: (x[0], x[1]), reverse=True):
            chunk = chunk[:abs0 - base] + repl.encode('utf-8') + chunk[abs1 - base:]
        edits.append(SourceSpanEdit.from_replacement_lines(file_path=file_path, start_line=ws, end_line=we, replacement_lines=tuple(chunk.decode('utf-8').splitlines(keepends=True)), rationale=rationale))
    return tuple(edits)


def _collect_all_range_replacements(source: str, collector: _ProtocolRefCollector, old_name: str, new_name: str) -> list[tuple[int, int, int, int, str]]:
    out = list(collector.range_replacements)
    out.extend((ln, c0, ln, c1, repl) for ln, c0, c1, repl in collector.span_replacements)
    if collector.string_annotation_lines:
        src_lines = source.splitlines(keepends=True)
        word_re = re.compile(f'\\b{re.escape(old_name)}\\b')
        for ln, col, end_col in collector.string_annotation_lines:
            seg = src_lines[ln - 1].encode('utf-8')[col:end_col].decode('utf-8')
            out.extend((ln, col + len(seg[:m.start()].encode('utf-8')), ln, col + len(seg[:m.end()].encode('utf-8')), new_name) for m in word_re.finditer(seg))
    return out


class _ProtocolRefCollector(_ScopedRefCollectorBase):
    def __init__(self, target_name: str, owner_name: str, excluded_ids: frozenset[int], *, allow_isinstance_rewrite: bool, in_owner_file: bool, owner_lineno: int, has_future_annotations: bool, source: str = '', unwrap_bare_cast: bool = False, collapse_subscript: bool = False, reject_subscript_refs: bool = False, typing_module_aliases: frozenset[str] = _TYPING_MODULE_NAMES, module_typevars: frozenset[str] = frozenset()) -> None:
        super().__init__(target_name, owner_name, excluded_ids, in_owner_file=in_owner_file, owner_lineno=owner_lineno, has_future_annotations=has_future_annotations)
        self._isinstance_allowed = allow_isinstance_rewrite
        self._source = source
        self._source_lines_bytes = tuple(line.encode('utf-8') for line in source.splitlines(keepends=True))
        self._unwrap_bare_cast = unwrap_bare_cast
        self._collapse_subscript = collapse_subscript
        self._reject_subscript_refs = reject_subscript_refs
        self._typing_module_aliases = typing_module_aliases
        self._module_typevars = module_typevars
        self._eager_annotation_depth = 0
        self._active_fn_stack: list[ast.FunctionDef | ast.AsyncFunctionDef] = []
        self._class_tvar_stack: list[frozenset[str]] = []
        self._collapsed_subscripts_by_fn: dict[int, list[ast.Subscript]] = {}
        self._word_re = re.compile(f'\\b{re.escape(target_name)}\\b')
        self.string_annotation_lines: list[tuple[int, int, int]] = []
        self.range_replacements: list[tuple[int, int, int, int, str]] = []
        self.uses_owner_name = False
    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        class_tvars = set(_type_param_names(node.type_params))
        if self._module_typevars:
            for base in node.bases:
                if _base_simple_name(base) != self._target:
                    class_tvars.update(n.id for n in iter_ast_nodes(base, ast.Name) if n.id in self._module_typevars)
        self._class_tvar_stack.append(frozenset(class_tvars))
        try: super().visit_ClassDef(node)
        finally: self._class_tvar_stack.pop()
    def _check_function_collapsed_tvars(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        if not (collapsed := self._collapsed_subscripts_by_fn.pop(id(node), ())) or not self._module_typevars or self.unsafe_ref: return
        collapsed_ids = frozenset(id(s) for s in collapsed)
        if not (dropped := {n.id for s in collapsed for n in iter_ast_nodes(s.slice, ast.Name) if n.id in self._module_typevars}): return
        surviving = set(_type_param_names(node.type_params)).union(*self._class_tvar_stack)
        for p in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs, *vararg_parameters(node.args), *kwarg_parameters(node.args)):
            for ann in declared_annotations(p): surviving.update(_collect_names_excluding(ann, self._module_typevars, collapsed_ids))
        if not (orphaned := frozenset(dropped - surviving)): return
        for stmt in node.body:
            if (body_orphans := _collect_names_excluding(stmt, orphaned, collapsed_ids)):
                self.unsafe_ref = True
                self.unsafe_reason = f"collapsing subscripted `{self._target}` to `{self._owner_name}` in `{node.name}` (line {node.lineno}) would leave TypeVar(s) {', '.join(sorted(body_orphans))} unbound in function body."
                return
        def _in_sub(nn: ast.Name) -> bool:
            ec = (ecs[0] if (ecs := end_column_offsets(nn)) else nn.col_offset)
            return any(s.lineno <= nn.lineno <= (se := (els[0] if (els := end_line_numbers(s)) else s.lineno)) and not (s.lineno == nn.lineno and nn.col_offset < s.col_offset) and not (se == nn.lineno and ec > (secs[0] if (secs := end_column_offsets(s)) else s.col_offset)) for s in collapsed)
        if not (ret_orphans := [nn for ra in declared_annotations(node) for nn in iter_ast_nodes(ra, ast.Name) if nn.id in orphaned and not _in_sub(nn)]): return
        if not self._unwrap_bare_cast:
            self.unsafe_ref = True
            self.unsafe_reason = f"collapsing subscripted `{self._target}` to non-generic `{self._owner_name}` in `{node.name}` (line {node.lineno}) would leave TypeVar(s) {', '.join(sorted({n.id for n in ret_orphans}))} unbound."
            return
        for nn in ret_orphans:
            elns, ecols = end_line_numbers(nn), end_column_offsets(nn)
            if not elns or not ecols:
                self.unsafe_ref, self.unsafe_reason = True, f'cannot rewrite unbound TypeVar `{nn.id}` in `{node.name}` return annotation.'
                return
            self.range_replacements.append((nn.lineno, nn.col_offset, elns[0], ecols[0], self._owner_name))
            self.uses_owner_name = True
    def _visit_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        self._active_fn_stack.append(node)
        try: super()._visit_function(node)
        finally: self._active_fn_stack.pop()
        self._check_function_collapsed_tvars(node)
    def _visit_eager_type_expr(self, node: ast.AST) -> None:
        self._eager_annotation_depth += 1
        try: self._visit_annotation(node)
        finally: self._eager_annotation_depth -= 1
    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if _base_simple_name(node.annotation) == 'TypeAlias':
            self.visit(node.target); self._visit_annotation(node.annotation)
            if node.value is not None: self._visit_eager_type_expr(node.value)
            return
        super().visit_AnnAssign(node)
    def visit_Assign(self, node: ast.Assign) -> None:
        for t in node.targets: self.visit(t)
        if self._deferred_scope_depth == 0 and len(node.targets) == 1 and name_id(node.targets[0]) is not None and isinstance(node.value, ast.BinOp) and isinstance(node.value.op, ast.BitOr):
            self._visit_eager_type_expr(node.value); return
        self.visit(node.value)
    def _try_unwrap_cast_call(self, node: ast.Call) -> bool:
        if len(node.args) != 2 or node.keywords or not self._source_lines_bytes or node.end_lineno is None or node.end_col_offset is None: return False
        a0, expr = node.args
        matches_t = name_id(a0) == self._target or (isinstance(a0, ast.Subscript) and name_id(a0.value) == self._target) or bool((t := constant_str(a0)) and ((s := t.strip()) == self._target or s.startswith(f'{self._target}[')))
        if not matches_t or not (self._unwrap_bare_cast or (self._in_owner_class_body and name_id(expr) == 'self') or (isinstance(expr, ast.Call) and name_id(expr.func) == self._owner_name)): return False
        if expr.end_lineno is None or expr.end_col_offset is None or expr.lineno < 1 or expr.end_lineno > len(self._source_lines_bytes): return False
        if expr.lineno == expr.end_lineno: expr_src = self._source_lines_bytes[expr.lineno - 1][expr.col_offset:expr.end_col_offset].decode('utf-8')
        else: expr_src = b''.join([self._source_lines_bytes[expr.lineno - 1][expr.col_offset:], *self._source_lines_bytes[expr.lineno:expr.end_lineno - 1], self._source_lines_bytes[expr.end_lineno - 1][:expr.end_col_offset]]).decode('utf-8')
        inner_finder = _AnyReferenceFinder(self._target, frozenset())
        inner_finder.visit(expr)
        if inner_finder.found:
            ic = _ProtocolRefCollector(self._target, self._owner_name, self._excluded, allow_isinstance_rewrite=self._isinstance_allowed, in_owner_file=self._in_owner_file, owner_lineno=self._owner_lineno, has_future_annotations=self._has_future_annotations, source=self._source, unwrap_bare_cast=self._unwrap_bare_cast, collapse_subscript=self._collapse_subscript, typing_module_aliases=self._typing_module_aliases)
            ic.visit(expr)
            if ic.unsafe_ref:
                self.unsafe_ref, self.unsafe_reason = True, ic.unsafe_reason
                return True
            starts, full_bytes = _line_byte_starts(self._source_lines_bytes), b''.join(self._source_lines_bytes)
            base_s, base_e = starts[expr.lineno - 1] + expr.col_offset, starts[(expr.end_lineno or expr.lineno) - 1] + (expr.end_col_offset or expr.col_offset)
            chunk = full_bytes[base_s:base_e]
            rel_edits = [(a0b - base_s, a1b - base_s, repl.encode('utf-8')) for ln0, c0, ln1, c1, repl in _collect_all_range_replacements(self._source, ic, self._target, self._owner_name) if (a0b := starts[ln0 - 1] + c0) >= base_s and (a1b := starts[ln1 - 1] + c1) <= base_e]
            for r0, r1, rb in sorted(rel_edits, key=lambda x: (x[0], x[1]), reverse=True): chunk = chunk[:r0] + rb + chunk[r1:]
            expr_src = chunk.decode('utf-8')
            if ic.uses_owner_name: self.uses_owner_name = True
        unwrapped = expr_src
        if '\n' in expr_src and expr.col_offset > node.col_offset:
            shift, ls = expr.col_offset - node.col_offset, expr_src.splitlines(keepends=True)
            unwrapped = ''.join([ls[0], *(ln if not ln.strip() else ln[min(shift, len(ln) - len(ln.lstrip(' '))):] for ln in ls[1:])])
        if not isinstance(expr, _ATOMIC_UNWRAP_EXPR_TYPES): unwrapped = f'({unwrapped})'
        self.range_replacements.append((node.lineno, node.col_offset, node.end_lineno, node.end_col_offset, unwrapped))
        return True
    def _visit_cast_call(self, node: ast.Call) -> None:
        if not self._try_unwrap_cast_call(node): super()._visit_cast_call(node)
    def visit_Call(self, node: ast.Call) -> None:
        if isinstance(node.func, ast.Attribute) and node.func.attr == 'cast' and (name_id(node.func.value) or '') in self._typing_module_aliases and len(node.args) >= 2:
            self._visit_cast_call(node); return
        super().visit_Call(node)
    def visit_Subscript(self, node: ast.Subscript) -> None:
        if self._reject_subscript_refs and name_id(node.value) == self._target:
            self.unsafe_ref, self.unsafe_reason = True, f'cannot rewrite subscripted `{self._target}[...]` to partially-specialized `{self._owner_name}` at line {node.lineno}: generic parameter arity differs.'
            return
        if self._annotation_depth > 0 and self._collapse_subscript and name_id(node.value) == self._target and node.end_lineno is not None and node.end_col_offset is not None:
            if not self._has_future_annotations and self._precedes_owner_at_import_time(node.lineno):
                self.unsafe_ref, self.unsafe_reason = True, f'import-time annotation referencing `{self._target}` at line {node.lineno} precedes `{self._owner_name}` (line {self._owner_lineno}).'
                return
            self.range_replacements.append((node.lineno, node.col_offset, node.end_lineno, node.end_col_offset, self._owner_name))
            if self._active_fn_stack: self._collapsed_subscripts_by_fn.setdefault(id(self._active_fn_stack[-1]), []).append(node)
            self.uses_owner_name = True
            return
        super().visit_Subscript(node)
    def visit_Name(self, node: ast.Name) -> None:
        if node.id == self._target and self._eager_annotation_depth > 0 and self._precedes_owner_at_import_time(node.lineno):
            self.unsafe_ref, self.unsafe_reason = True, f'import-time type alias referencing `{self._target}` at line {node.lineno} precedes `{self._owner_name}` (line {self._owner_lineno}).'
            return
        before = len(self.span_replacements)
        super().visit_Name(node)
        if len(self.span_replacements) > before: self.uses_owner_name = True
    def visit_Constant(self, node: ast.Constant) -> None:
        if self._annotation_depth <= 0 or type(node.value) is not str or not node.value or not self._word_re.search(node.value): return
        if node.end_lineno != node.lineno or node.end_col_offset is None:
            self.unsafe_ref, self.unsafe_reason = True, f'multiline string annotation referencing `{self._target}` at line {node.lineno} cannot be span-rewritten.'
            return
        self.string_annotation_lines.append((node.lineno, node.col_offset, node.end_col_offset))
        self.uses_owner_name = True
    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr == self._target:
            self.unsafe_ref, self.unsafe_reason = True, f'attribute reference `.{self._target}` at line {node.lineno} cannot be safely rewritten.'; return
        if name_id(node.value) == self._target:
            self.unsafe_ref, self.unsafe_reason = True, f'attribute access `{self._target}.{node.attr}` at line {node.lineno} cannot be safely rewritten.'; return
        self.generic_visit(node)


def _cascading_dead_helper_protocols(snapshot: CodemodSourceSnapshot, contract: OverlapClass) -> tuple[ast.ClassDef, ...]:
    contract_mod = as_ast(snapshot.parsed_module_for_source_path(contract.file_path).module, ast.Module)
    if contract_mod is None: return ()
    index = snapshot.overlap_class_index
    candidates: list[tuple[str, ast.ClassDef]] = []
    for node in contract_mod.body:
        if not isinstance(node, ast.ClassDef) or id(node) == id(contract.node): continue
        if (sym := index.symbol_for(file_path=contract.file_path, qualname=node.name)) is None or (facts := index.classes_by_symbol.get(sym)) is None or index.descendant_symbols(sym): continue
        if _is_protocol_class(facts, index) or (_is_pure_abstract_contract_abc((hoc := OverlapClass.for_symbol(snapshot, sym)), _ContractBodyInspector.inspect(node), index) and not _registered_family_refusal_reason(snapshot, hoc) and not _open_extension_ancestor_refusal_reason(snapshot, hoc)):
            candidates.append((node.name, node))
    if not candidates: return ()
    deleted_nodes: list[ast.ClassDef] = [contract.node]
    deleted_ids = {id(contract.node), *_AllExportFinder.in_module(contract_mod).excluded_ids()}
    cascaded: list[ast.ClassDef] = []
    changed = True
    while changed:
        changed, remaining = False, []
        for cls_name, cls_node in candidates:
            referenced_by_deleted = False
            for dnode in deleted_nodes:
                df = _AnyReferenceFinder(cls_name, frozenset())
                df.visit(dnode)
                if df.found: referenced_by_deleted = True; break
            if not referenced_by_deleted:
                remaining.append((cls_name, cls_node))
                continue
            excl = frozenset(deleted_ids | {id(cls_node)})
            ref = False
            for parsed in snapshot.parsed_modules:
                if cls_name not in parsed.source: continue
                f = _AnyReferenceFinder(cls_name, excl if parsed.file_path == contract.file_path else frozenset())
                f.visit(parsed.module)
                if f.found: ref = True; break
            if not ref: cascaded.append(cls_node); deleted_nodes.append(cls_node); deleted_ids.add(id(cls_node)); changed = True
            else: remaining.append((cls_name, cls_node))
        candidates = remaining
    return tuple(cascaded)


def _is_module_emptied_by_deletions(snapshot: CodemodSourceSnapshot, file_path: str, module_name: str, deleted_nodes: Sequence[ast.ClassDef], deleted_names: frozenset[str]) -> bool:
    if Path(file_path).name in _PROTECTED_FILENAMES: return False
    if (tree_mod := as_ast(snapshot.parsed_module_for_source_path(file_path).module, ast.Module)) is None: return False
    deleted_ids = frozenset(id(n) for n in deleted_nodes)
    if any(id(st) not in deleted_ids and not _is_thin_module_boilerplate(st) for st in tree_mod.body): return False
    for other in snapshot.parsed_modules:
        if other.file_path == file_path or module_name not in other.source: continue
        b = _TopLevelBindingsCollector(other.module_name); b.collect_module(other.module)
        for imp in b.import_nodes:
            if isinstance(imp, ast.Import) and any(_import_matches_module(a.name, module_name) for a in imp.names): return False
            if isinstance(imp, ast.ImportFrom) and _import_matches_module(b._resolve_import_from_module(imp), module_name) and any(a.name not in deleted_names for a in imp.names): return False
    return True


def _binds_same_owner_import(bindings: _TopLevelBindingsCollector, owner_mod: str, owner_name: str) -> bool:
    return any(_import_matches_module(bindings._resolve_import_from_module(imp), owner_mod) and any(a.name == owner_name and (a.asname or a.name) == owner_name for a in imp.names) for imp in bindings.import_nodes if isinstance(imp, ast.ImportFrom))


def _class_is_generic(node: ast.ClassDef, facts: CompactIndexedClass) -> bool:
    return bool(node.type_params) or any((leaf := b.rsplit('.', 1)[-1].split('[', 1)[0]) == 'Generic' or (leaf == _PROTOCOL_BASE_NAME and '[' in b) for b in facts.declared_base_names)


def _drop_owner_subclass_bases(snapshot: CodemodSourceSnapshot, contract: OverlapClass, owner: OverlapClass, rationale: str) -> tuple[list[NominalSourceEdit], dict[str, set[int]], dict[str, list[str]]]:
    index = snapshot.overlap_class_index
    owner_lineage = frozenset((owner.symbol, *index.descendant_symbols(owner.symbol)))
    edits: list[NominalSourceEdit] = []
    dropped_lines: dict[str, set[int]] = {}
    extra_imports: dict[str, list[str]] = {}
    contract_simple = contract.facts.simple_name
    contract_is_abc = contract.facts.is_abstract and not _is_protocol_class(contract.facts, index)
    direct_abs = tuple(st for st in contract.node.body if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)) and _is_abstract_method(st))
    for desc_sym in index.descendant_symbols(contract.symbol):
        if (df := index.classes_by_symbol.get(desc_sym)) is None or contract.symbol not in df.resolved_base_symbols: continue
        NeedsInput.fail_if(desc_sym not in owner_lineage, f'`{df.qualname}` explicitly inherits `{contract.qualname}` without inheriting `{owner.qualname}`; collapse cannot drop that base safely.', NeededInput.PROOF)
        sub = OverlapClass.for_symbol(snapshot, desc_sym)
        header = ClassHeaderSpanSourceAuthority(sub.node, snapshot.sources_by_file_path[sub.file_path])
        NeedsInput.fail_if(not header.can_rewrite, f'`{sub.qualname}` has an unrewritable class header.', NeededInput.OPERATION)
        surviving = [b for b in sub.node.bases if _base_simple_name(b) != contract_simple]
        dropped = [b for b in sub.node.bases if _base_simple_name(b) == contract_simple]
        new_bases = [header.item_source_in(header.source, b) for b in surviving]
        needed_imps: list[str] = []
        carried: tuple[ast.FunctionDef | ast.AsyncFunctionDef, ...] = ()
        if contract_is_abc:
            surv_anc_m = {m for a in index.ancestor_symbols(sub.symbol) if a != contract.symbol and contract.symbol not in index.ancestor_symbols(a) and (af := index.classes_by_symbol.get(a)) is not None for m in af.method_names}
            carried = tuple(fn for fn in direct_abs if fn.name not in (sub.facts.member_binding_names | surv_anc_m))
            NeedsInput.fail_if(carried and sub.file_path != contract.file_path, f"dropping abstract base `{contract.qualname}` from `{sub.qualname}` in another module would drop `@abstractmethod` declaration(s): {', '.join(fn.name for fn in carried)}.", NeededInput.PROOF)
            has_abc = any(_base_simple_name(b) == 'ABC' for b in surviving) or any(a != contract.symbol and contract.symbol not in index.ancestor_symbols(a) and (af := index.classes_by_symbol.get(a)) is not None and af.is_abstract for a in index.ancestor_symbols(sub.symbol))
            if (carried or any(isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)) and _is_abstract_method(st) for st in sub.node.body)) and not has_abc:
                new_bases.append('ABC'); needed_imps.append('from abc import ABC')
        if not _class_is_generic(sub.node, sub.facts):
            tv_names = _module_scoped_typevar_names(snapshot, sub.file_path)
            s_tvs = tuple(dict.fromkeys(tv for b in surviving for tv in _subscript_typevar_items(b, tv_names)))
            d_tvs = tuple(dict.fromkeys(tv for b in dropped for tv in _subscript_typevar_items(b, tv_names)))
            if any(tv not in s_tvs for tv in d_tvs):
                new_bases.append(f"Generic[{', '.join(dict.fromkeys((*s_tvs, *d_tvs)))}]"); needed_imps.append('from typing import Generic')
        edits.extend(header.source_edits(header.with_base_items(tuple(new_bases)), file_path=sub.file_path, rationale=rationale))
        if carried:
            sub_end_ln = els[0] if (els := end_line_numbers(sub.node)) else sub.node.lineno
            NeedsInput.fail_if(sub_end_ln == sub.node.lineno, f"cannot carry `@abstractmethod`(s) {', '.join(fn.name for fn in carried)} into single-line class `{sub.qualname}`.", NeededInput.OPERATION)
            c_lines = snapshot.sources_by_file_path[contract.file_path].splitlines(keepends=True)
            body_indent, word_re = ' ' * (sub.node.col_offset + 4), re.compile(f'\\b{re.escape(contract_simple)}\\b')
            blocks: list[str] = []
            for fn in carried:
                raw = c_lines[min((fn.lineno, *(d.lineno for d in fn.decorator_list))) - 1:(fels[0] if (fels := end_line_numbers(fn)) else fn.lineno)]
                min_i = min((len(ln) - len(ln.lstrip(' ')) for ln in raw if ln.strip()), default=0)
                blocks.append('\n')
                blocks.extend('\n' if not ln.strip() else f'{body_indent}{word_re.sub(sub.facts.simple_name, ln[min_i:])}' for ln in raw)
            tail = snapshot.sources_by_file_path[sub.file_path].splitlines(keepends=True)[sub_end_ln - 1]
            edits.append(SourceSpanEdit.from_replacement_lines(file_path=sub.file_path, start_line=sub_end_ln, end_line=sub_end_ln, replacement_lines=(tail if tail.endswith('\n') else f'{tail}\n', *blocks), rationale=rationale))
        for imp in needed_imps:
            if imp not in (fi := extra_imports.setdefault(sub.file_path, [])): fi.append(imp)
        dropped_lines.setdefault(sub.file_path, set()).add(sub.node.lineno)
    return (edits, dropped_lines, extra_imports)


@dataclass(frozen=True, kw_only=True)
class CollapseProtocolOperation(DynamicTargetLoweringOperation):
    replacement_file_path: str | None = None
    replacement_qualname: str | None = None
    phantom_fallback_type: str | None = None
    def _replacement_target(self) -> SourceRewriteTarget | None:
        if self.replacement_file_path is not None and self.replacement_qualname is not None:
            return SourceRewriteTarget(file_path=self.replacement_file_path, qualname=self.replacement_qualname)
        return None
    def dynamic_subclass_targets(self) -> tuple[SourceRewriteTarget, ...]:
        rep = self._replacement_target()
        return (rep,) if rep is not None else ()
    @classmethod
    def to_owner(cls, target: SourceRewriteTarget, replacement: SourceRewriteTarget, *, rationale: str = '') -> CollapseProtocolOperation:
        return cls(target=target, replacement_file_path=replacement.file_path, replacement_qualname=replacement.qualname, rationale=rationale)
    @classmethod
    def phantom(cls, target: SourceRewriteTarget, *, replacement: SourceRewriteTarget | None = None, fallback_type: str | None = None, rationale: str = '') -> CollapseProtocolOperation:
        return cls(target=target, replacement_file_path=replacement.file_path if replacement else None, replacement_qualname=replacement.qualname if replacement else None, phantom_fallback_type=fallback_type, rationale=rationale)
    def _plan_outcome(self, snapshot: CodemodSourceSnapshot) -> tuple[tuple[NominalSourceEdit, ...], tuple[SourceFileDeletion, ...]]:
        def derive() -> tuple[tuple[NominalSourceEdit, ...], tuple[SourceFileDeletion, ...]]:
            if (fallback := self.phantom_fallback_type) is not None and fallback not in _PHANTOM_FALLBACK_TYPES:
                raise NeedsInput(f'invalid phantom_fallback_type `{fallback}`; expected one of: Any, object.', NeededInput.OPERATION)
            contract = OverlapClass.require(snapshot, self.target)
            index = snapshot.overlap_class_index
            is_proto = _is_protocol_class(contract.facts, index)
            inspector = _ContractBodyInspector.inspect(contract.node)
            allow_empty = fallback is not None or bool(index.descendant_symbols(contract.symbol))
            NeedsInput.fail_if(not is_proto and not _is_pure_abstract_contract_abc(contract, inspector, index, allow_empty_marker=allow_empty), f'`{contract.qualname}` is neither a `Protocol` nor a pure-abstract contract `ABC`; use `collapse-mixin` for concrete-method bases.', NeededInput.PROOF)
            NeedsInput.fail_if((r := _registered_family_refusal_reason(snapshot, contract)), r, NeededInput.PROOF)
            NeedsInput.fail_if((r := _open_extension_ancestor_refusal_reason(snapshot, contract)), r, NeededInput.PROOF)
            parsed_by_path = {m.file_path: m for m in snapshot.parsed_modules}
            contract_parsed, contract_name = parsed_by_path[contract.file_path], contract.facts.simple_name
            NeedsInput.fail_if((r := _string_import_refusal_reason(snapshot, contract_parsed.module_name, contract_name)), r, NeededInput.PROOF)
            req_m, req_a = set(inspector.required_methods), set(inspector.required_attrs)
            for anc_sym in index.ancestor_symbols(contract.symbol):
                if (af := index.classes_by_symbol.get(anc_sym)) is not None and _is_protocol_class(af, index):
                    ai = _ContractBodyInspector.inspect(OverlapClass.for_symbol(snapshot, anc_sym).node)
                    req_m.update(ai.required_methods); req_a.update(ai.required_attrs)
            req_methods, req_attrs = frozenset(req_m), frozenset(req_a)
            owner: OverlapClass | None = None
            is_dead = False
            if (rep_target := self._replacement_target()) is not None:
                owner = OverlapClass.require(snapshot, rep_target)
                NeedsInput.fail_if(owner.symbol == contract.symbol, f'replacement owner for `{contract.qualname}` cannot be itself.', NeededInput.SOURCE_CHANGE)
                o_all, o_methods = _mro_member_sets_for_class(index, owner.symbol)
                missing = [*sorted(req_methods - o_methods), *sorted(req_attrs - o_all)]
                has_unscanned = any(len(a.declared_base_names) > len(a.resolved_base_symbols) or any(bs.rsplit('.', 1)[-1] not in {'object', 'ABC', 'Generic', _PROTOCOL_BASE_NAME} and bs not in index.classes_by_symbol for bs in a.resolved_base_symbols) for s in (owner.symbol, *index.ancestor_symbols(owner.symbol)) if (a := index.classes_by_symbol.get(s)) is not None)
                NeedsInput.fail_if(missing and not has_unscanned, f"`{owner.qualname}` does not declare required contract member(s): {', '.join(missing)}.", NeededInput.PROOF)
            else:
                excl_self = {id(contract.node)}
                if (cm := as_ast(contract_parsed.module, ast.Module)) is not None: excl_self.update(_AllExportFinder.in_module(cm).excluded_ids())
                has_ref = False
                for p in snapshot.parsed_modules:
                    if contract_name in p.source:
                        f = _AnyReferenceFinder(contract_name, frozenset(excl_self) if p.file_path == contract.file_path else frozenset())
                        f.visit(p.module)
                        if f.found: has_ref = True; break
                all_descs = tuple(index.descendant_symbols(contract.symbol))
                exp_descs = [ds for ds in all_descs if (dc := index.classes_by_symbol.get(ds)) is not None and not _is_test_path(dc.file_path)]
                if not has_ref and not all_descs: is_dead = True
                elif exp_descs:
                    roots = _minimal_inheritance_roots(index, exp_descs)
                    NeedsInput.fail_if(len(roots) != 1, f'`{contract.qualname}` has {len(roots)} distinct inheriting subclass root(s); supply explicit `replacement_file_path` / `replacement_qualname` if collapsing to a common owner.', NeededInput.PROOF)
                    rsym = roots[0]
                    has_concrete = any(not (_is_protocol_class(c, index) or _is_pure_abstract_contract_abc((oc := OverlapClass.for_symbol(snapshot, s)), _ContractBodyInspector.inspect(oc.node), index, allow_empty_marker=True)) for s in (rsym, *index.descendant_symbols(rsym)) if (c := index.classes_by_symbol.get(s)) is not None and not _is_test_path(c.file_path))
                    NeedsInput.fail_if(not has_concrete, f"`{contract.qualname}` only has abstract/Protocol descendant(s) ({', '.join(index.classes_by_symbol[s].qualname for s in exp_descs if s in index.classes_by_symbol)}) and zero concrete subclasses; collapse the leaf phantom descendant(s) first.", NeededInput.PROOF)
                    owner = OverlapClass.for_symbol(snapshot, rsym)
                else:
                    NeedsInput.fail_if(all_descs, f'`{contract.qualname}` is subclassed in test file(s); cannot delete without migrating subclasses.', NeededInput.PROOF)
                    if (len(req_methods | req_attrs) >= 1 and req_methods) or len(req_attrs) >= 2:
                        roots = _minimal_inheritance_roots(index, _structural_satisfiers(index, contract.symbol, req_methods, req_attrs))
                        if len(roots) == 1: owner = OverlapClass.for_symbol(snapshot, roots[0])
                        elif len(roots) > 1 or fallback is None:
                            raise NeedsInput(f'`{contract.qualname}` has {len(roots)} structural owner root(s) in scanned sources; collapse-protocol requires 0 references (dead) or exactly 1 covering owner.', NeededInput.PROOF)
                    elif fallback is None:
                        raise NeedsInput(f'`{contract.qualname}` has too few method requirements ({len(req_methods)} method(s), {len(req_attrs)} attr(s)) for automatic structural owner resolution; supply explicit `replacement_file_path` / `replacement_qualname`.', NeededInput.PROOF)
            cascaded = _cascading_dead_helper_protocols(snapshot, contract)
            deleted_nodes = (contract.node, *cascaded)
            deleted_names = frozenset(n.name for n in deleted_nodes)
            module_emptied = _is_module_emptied_by_deletions(snapshot, contract.file_path, contract_parsed.module_name, deleted_nodes, deleted_names)
            if is_dead:
                rat = self.rationale_text(f'Deletes dead unreferenced contract `{contract.qualname}`' + (f' and its emptied thin contract module `{contract_parsed.module_name}`.' if module_emptied else '.'))
                if module_emptied: return ((), (SourceFileDeletion(operation_type=type(self), file_path=contract.file_path, rationale=rat),))
                edits: list[NominalSourceEdit] = [SourceSpanEdit.from_replacement_lines(file_path=contract.file_path, start_line=s, end_line=e, replacement_lines=(), rationale=rat) for n in deleted_nodes for s, e in (_class_line_bounds(n),)]
                if (tm := as_ast(contract_parsed.module, ast.Module)) is not None: _AllExportFinder.in_module(tm).append_prune_edit(edits, contract.file_path, deleted_names, rat)
                return (tuple(edits), ())
            if owner is not None:
                if is_proto:
                    word_re = re.compile(f'\\b{re.escape(contract_name)}\\b')
                    def _ann_mentions(ann: ast.expr) -> bool:
                        return any((isinstance(c, ast.Name) and c.id == contract_name) or (isinstance(c, ast.Attribute) and c.attr == contract_name) or bool((t := constant_str(c)) and word_re.search(t)) for c in iter_ast_nodes(ann, ast.AST))
                    for sym in (owner.symbol, *index.ancestor_symbols(owner.symbol)):
                        if sym not in index.classes_by_symbol: continue
                        for st in OverlapClass.for_symbol(snapshot, sym).node.body:
                            if isinstance(st, ast.AnnAssign) and _ann_mentions(st.annotation) and (an := name_id(st.target)):
                                raise NeedsInput(f'`{owner.qualname}` wraps `{contract.qualname}` via `{an}`; collapsing `{contract.qualname}` into `{owner.qualname}` would make `{owner.qualname}.{an}` self-referential and break structural callers.', NeededInput.SOURCE_CHANGE)
                            if isinstance(st, ast.FunctionDef) and st.name == '__init__':
                                for p in (*st.args.posonlyargs, *st.args.args, *st.args.kwonlyargs, *vararg_parameters(st.args), *kwarg_parameters(st.args)):
                                    if any(_ann_mentions(a) for a in declared_annotations(p)):
                                        raise NeedsInput(f'`{owner.qualname}` wraps `{contract.qualname}` via `{p.arg}`; collapsing `{contract.qualname}` into `{owner.qualname}` would make `{owner.qualname}.{p.arg}` self-referential and break structural callers.', NeededInput.SOURCE_CHANGE)
                                for ist in st.body:
                                    if isinstance(ist, ast.AnnAssign) and _ann_mentions(ist.annotation) and (an := _self_attr_name(ist.target)):
                                        raise NeedsInput(f'`{owner.qualname}` wraps `{contract.qualname}` via `{an}`; collapsing `{contract.qualname}` into `{owner.qualname}` would make `{owner.qualname}.{an}` self-referential and break structural callers.', NeededInput.SOURCE_CHANGE)
                owner_parsed = parsed_by_path[owner.file_path]
                owner_lineage = frozenset((owner.symbol, *index.descendant_symbols(owner.symbol)))
                other_sats = [s for s in _structural_satisfiers(index, contract.symbol, req_methods, req_attrs) if s not in owner_lineage] if is_proto else []
                owner_tvs = _module_scoped_typevar_names(snapshot, owner.file_path)
                o_dropped = tuple(b for b in owner.node.bases if _base_simple_name(b) == contract_name)
                o_carried_tvs = tuple(dict.fromkeys(tv for b in owner.node.bases for tv in _subscript_typevar_items(b, owner_tvs)))
                reject_sub = bool(tuple(dict.fromkeys(tv for b in o_dropped for tv in _subscript_typevar_items(b, owner_tvs)))) and any(not _subscript_is_direct_typevar_passthrough(b, owner_tvs) for b in o_dropped)
                replacement_name = owner.facts.simple_name
                allow_isinstance = not _is_protocol_class(owner.facts, index) and not other_sats
                unwrap_cast, collapse_sub = False, not (_class_is_generic(owner.node, owner.facts) or bool(o_carried_tvs))
                adjacency = _module_import_adjacency(snapshot, ignored_module=contract_parsed.module_name, ignored_names=deleted_names)
                rat = self.rationale_text(f"Rewrites single-owner contract `{contract.qualname}` directly to `{owner.qualname}` and deletes `{contract.qualname}`{(f' plus emptied thin contract module `{contract_parsed.module_name}`.' if module_emptied else '.')}")
                edits, dropped_lines, extra_imports = _drop_owner_subclass_bases(snapshot, contract, owner, rat)
            else:
                replacement_name = fallback or 'Any'
                allow_isinstance, unwrap_cast, collapse_sub, reject_sub = False, True, True, False
                adjacency, owner_parsed = {}, None
                rat = self.rationale_text(f"Rewrites 0-subclass typing-only phantom `{contract.qualname}` to `{replacement_name}`, unwraps `cast({contract_name}, ...)`, and deletes `{contract.qualname}`{(f' plus emptied thin contract module `{contract_parsed.module_name}`.' if module_emptied else '.')}")
                edits, dropped_lines, extra_imports = [], {}, {}
            deleted_class_lines = frozenset(n.lineno for n in deleted_nodes)
            def _match_imp(node: ast.AST, b: _TopLevelBindingsCollector) -> ast.ImportFrom | None:
                return node if isinstance(node, ast.ImportFrom) and _import_matches_module(b._resolve_import_from_module(node), contract_parsed.module_name) and any(a.name in deleted_names for a in node.names) else None
            for parsed in snapshot.parsed_modules:
                if contract_name not in parsed.source or (module_emptied and parsed.file_path == contract.file_path): continue
                fp, syntax = parsed.file_path, parsed.syntax_index
                tree_mod = syntax.module
                bindings = _TopLevelBindingsCollector(parsed.module_name); bindings.collect_module(tree_mod)
                excl = {id(b) for ln in dropped_lines.get(fp, ()) for b in syntax.classes_by_line[ln].bases if _base_simple_name(b) == contract_name}
                if fp == contract.file_path:
                    excl.update(id(syntax.classes_by_line[ln]) for ln in deleted_class_lines)
                    excl.update(_AllExportFinder.in_module(tree_mod).excluded_ids())
                top_imps = [im for n in bindings.import_nodes if (im := _match_imp(n, bindings)) is not None]
                tc_blocks = [(st, bi) for st in tree_mod.body if isinstance(st, ast.If) and name_id(st.test) == 'TYPE_CHECKING' and not st.orelse and (bi := [im for s in st.body if (im := _match_imp(s, bindings)) is not None])]
                all_imps = [*top_imps, *(im for _, bi in tc_blocks for im in bi)]
                handled_ids = frozenset(id(im) for im in all_imps)
                local_ln = next((im.lineno for n in ast.walk(tree_mod) if id(n) not in handled_ids and (im := _match_imp(n, bindings)) is not None), 0)
                NeedsInput.fail_if(local_ln, f'`{contract_name}` is imported inside a local scope at `{fp}:{local_ln}`; cannot rewrite safely without missing references.', NeededInput.PROOF)
                if fp != contract.file_path and not all_imps: continue
                for im in all_imps: NeedsInput.fail_if(any(a.name == contract_name and a.asname for a in im.names), f'`{contract_name}` is imported with an alias in `{fp}`.', NeededInput.PROOF)
                has_future_ann = _module_has_future_annotations(tree_mod)
                typing_aliases = frozenset(_TYPING_MODULE_NAMES | {a.asname or a.name for im in bindings.import_nodes if isinstance(im, ast.Import) for a in im.names if a.name in _TYPING_MODULE_NAMES})
                collector = _ProtocolRefCollector(contract_name, replacement_name, frozenset(excl), allow_isinstance_rewrite=allow_isinstance, in_owner_file=(owner is not None and fp == owner.file_path), owner_lineno=(owner.node.lineno if owner is not None else 0), has_future_annotations=has_future_ann, source=parsed.source, unwrap_bare_cast=unwrap_cast, collapse_subscript=collapse_sub, reject_subscript_refs=reject_sub, typing_module_aliases=typing_aliases, module_typevars=_module_scoped_typevar_names(snapshot, fp))
                collector.visit(tree_mod)
                NeedsInput.fail_if(collector.unsafe_ref, collector.unsafe_reason or f'`{contract_name}` has non-rewritable reference in `{fp}`.', NeededInput.PROOF)
                all_ranges = _collect_all_range_replacements(parsed.source, collector, contract_name, replacement_name)
                rep_imp = ''
                if collector.uses_owner_name:
                    if owner is not None and owner_parsed is not None:
                        NeedsInput.fail_if(fp != owner.file_path and replacement_name in bindings.all_bound and not _binds_same_owner_import(bindings, owner_parsed.module_name, replacement_name), f'`{fp}` already binds `{replacement_name}` to another declaration; rewriting `{contract_name}` to `{replacement_name}` would shadow it.', NeededInput.PROOF)
                        if fp != owner.file_path and replacement_name not in bindings.all_bound:
                            NeedsInput.fail_if(_module_reaches(adjacency, owner_parsed.module_name, parsed.module_name), f'rewriting `{contract.qualname}` to `{owner.qualname}` in `{parsed.module_name}` would introduce an import cycle (`{owner_parsed.module_name}` already reaches `{parsed.module_name}`).', NeededInput.PROOF)
                            imp_mod = next((f'{im[:-len(contract_parsed.module_name)]}{owner_parsed.module_name}' for im in (bindings._resolve_import_from_module(i) for i in all_imps) if im.endswith(f'.{contract_parsed.module_name}') and not owner_parsed.module_name.startswith(im[:-len(contract_parsed.module_name)])), owner_parsed.module_name)
                            rep_imp = f'from {imp_mod} import {replacement_name}'
                    elif replacement_name == 'Any':
                        NeedsInput.fail_if('Any' in bindings.all_bound and not (_binds_same_owner_import(bindings, 'typing', 'Any') or _binds_same_owner_import(bindings, 'typing_extensions', 'Any')), f'`{fp}` already binds `Any` to a non-typing declaration; rewriting `{contract_name}` to `Any` would shadow it.', NeededInput.PROOF)
                        has_tc_any = has_future_ann and any(isinstance(s, ast.ImportFrom) and s.module in _TYPING_MODULE_NAMES and any((a.asname or a.name) == 'Any' for a in s.names) for st in tree_mod.body if isinstance(st, ast.If) and name_id(st.test) == 'TYPE_CHECKING' and not st.orelse for s in st.body)
                        if 'Any' not in bindings.all_bound and not has_tc_any: rep_imp = 'from typing import Any'
                    else:
                        NeedsInput.fail_if(replacement_name in bindings.local_defs, f'`{fp}` shadows builtin `{replacement_name}`; rewriting `{contract_name}` to `{replacement_name}` is unsafe.', NeededInput.PROOF)
                all_added = [*((rep_imp,) if rep_imp else ()), *(il for il in extra_imports.get(fp, ()) if il.rsplit(' ', 1)[-1] not in bindings.all_bound)]
                skip_lines: set[int] = set()
                inserted = False
                for im in top_imps:
                    s_ln, e_ln = im.lineno, im.end_lineno or im.lineno
                    skip_lines.update(range(s_ln, e_ln + 1))
                    rem = _import_from_remaining_line(im, deleted_names)
                    rl = [rem] if rem else []
                    if all_added and not inserted: rl.extend(f'{l}\n' for l in all_added); inserted = True
                    edits.append(SourceSpanEdit.from_replacement_lines(file_path=fp, start_line=s_ln, end_line=e_ln, replacement_lines=tuple(rl), rationale=rat))
                for if_blk, bi in tc_blocks:
                    by_id = {id(i): i for i in bi}
                    if all(id(st) in by_id and not _import_from_remaining_line(by_id[id(st)], deleted_names) for st in if_blk.body):
                        s_ln, e_ln = if_blk.lineno, if_blk.end_lineno or if_blk.lineno
                        skip_lines.update(range(s_ln, e_ln + 1))
                        edits.append(SourceSpanEdit.from_replacement_lines(file_path=fp, start_line=s_ln, end_line=e_ln, replacement_lines=(), rationale=rat))
                    else:
                        for im in bi:
                            s_ln, e_ln = im.lineno, im.end_lineno or im.lineno
                            skip_lines.update(range(s_ln, e_ln + 1))
                            rem = _import_from_remaining_line(im, deleted_names)
                            edits.append(SourceSpanEdit.from_replacement_lines(file_path=fp, start_line=s_ln, end_line=e_ln, replacement_lines=(rem,) if rem else (), rationale=rat))
                if all_added and not inserted: edits.append(_append_import_lines_edit(fp, parsed.source, tree_mod, bindings.import_nodes, tuple(all_added), frozenset(skip_lines), rat))
                if all_ranges: edits.extend(_apply_range_replacements_edits(fp, parsed.source, all_ranges, rat))
            if module_emptied:
                return (tuple(e for e in edits if contract.file_path not in e.affected_file_paths), (SourceFileDeletion(operation_type=type(self), file_path=contract.file_path, rationale=rat),))
            for n in deleted_nodes:
                s, e = _class_line_bounds(n)
                edits.append(SourceSpanEdit.from_replacement_lines(file_path=contract.file_path, start_line=s, end_line=e, replacement_lines=(), rationale=rat))
            if (ct := as_ast(contract_parsed.module, ast.Module)) is not None: _AllExportFinder.in_module(ct).append_prune_edit(edits, contract.file_path, deleted_names, rat)
            return (tuple(edits), ())
        return snapshot.retained_operation_derivation((self, CollapseProtocolOperation._plan_outcome), derive)
    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[NominalSourceEdit, ...]: return self._plan_outcome(snapshot)[0]
    def source_file_deletions(self, context: CodemodSelectorContext) -> tuple[SourceFileDeletion, ...]:
        return self.required_reproof(lambda: self._plan_outcome(self.lowered_execution_snapshot(context))[1])


def evaluate_collapse_protocol_finding(synthesizer: FindingRecipeSynthesizer, finding: RefactorFinding, context: CodemodSelectorContext) -> FindingRecipeEvaluation:
    if not finding.evidence: return synthesizer.rejected_evaluation('a redundant-protocol finding names the target contract class', (NeededInput.PROOF,))
    index = context.execution_snapshot().overlap_class_index
    proto_ev = finding.evidence[0]
    if (proto_sym := index.symbol_for(file_path=proto_ev.file_path, qualname=proto_ev.symbol)) is None or proto_sym not in index.classes_by_symbol:
        return synthesizer.rejected_evaluation(f'`{proto_ev.symbol}` is no longer present in the class index', (NeededInput.PROOF,))
    proto_cls = index.classes_by_symbol[proto_sym]
    if len(finding.evidence) >= 2:
        owner_ev = finding.evidence[1]
        if (owner_sym := index.symbol_for(file_path=owner_ev.file_path, qualname=owner_ev.symbol)) is None or owner_sym not in index.classes_by_symbol:
            return synthesizer.rejected_evaluation(f'replacement owner `{owner_ev.symbol}` is no longer present in the class index', (NeededInput.PROOF,))
        op = CollapseProtocolOperation.to_owner(target=source_rewrite_target(proto_cls), replacement=source_rewrite_target(index.classes_by_symbol[owner_sym]))
        reason = f'Rewrites single-owner protocol `{proto_ev.symbol}` directly to `{owner_ev.symbol}` and deletes `{proto_ev.symbol}`.'
    else:
        op = CollapseProtocolOperation(target=source_rewrite_target(proto_cls))
        reason = f'Deletes dead unreferenced protocol `{proto_ev.symbol}`.'
    return synthesizer.prove_operation_for_finding(finding, context, op, reason)


__all__ = ('CollapseProtocolOperation', 'evaluate_collapse_protocol_finding')
