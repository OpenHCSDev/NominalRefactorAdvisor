from __future__ import annotations
from nominal_refactor_advisor.class_families.declarative import declare_record
import ast
import textwrap
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TypeVar
from nominal_refactor_advisor.ast_field_decoders import declared_annotations, end_column_offsets, end_line_numbers, kwarg_parameters, optional_values, statement_start_line, vararg_parameters
from nominal_refactor_advisor.semantic_match import as_ast, is_ast, is_load_context, name_id
from nominal_refactor_advisor.ast_projection import CallKeywords, visit_children
from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.codemod_source_edits import NominalSourceEdit, SourceSpanEdit
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.refactors.collapse_mixin import _bindings_for_parsed_module, _class_line_bounds, _non_direct_import_refusal_reason, _string_import_refusal_reason
from nominal_refactor_advisor.refactors.collapse_protocol import _AllExportFinder, _import_from_remaining_line
from nominal_refactor_advisor.refactors.horizontal_collapse import _import_from_matches_module
from nominal_refactor_advisor.refactors.sibling_override_block import MethodBindingKind, _DECORATOR_BINDINGS
from nominal_refactor_advisor.registration_facets import _string_constant
from nominal_refactor_advisor.descriptor_algebra import AliasProperty

_T = TypeVar('_T')
_ENUM_BASE_NAMES: frozenset[str] = frozenset({'Enum', 'IntEnum', 'StrEnum', 'Flag', 'IntFlag'})
_ALLOWED_ROOT_BASES: frozenset[str] = frozenset({'ABC', 'Generic', 'EnumKeyedStrategyMixin', 'KeyedAutoRegistry', 'object'})
_ALLOWED_ROOT_METACLASSES: frozenset[str] = frozenset({'AutoRegisterMeta', 'ABCMeta'})
_FORBIDDEN_STATE_DUNDERS: frozenset[str] = frozenset({'__init__', '__new__', '__post_init__', '__setattr__', '__delattr__', '__getattr__'})
_REGISTRY_METADATA_ATTRS: frozenset[str] = frozenset({'__slots__', '__registry__', '__registry_key__', '__enum_member_attr__', '__skip_if_no_key__', '__allow_duplicate_keys__', '_registry'})
_ENUM_RESERVED_NAMES: frozenset[str] = frozenset({'name', 'value'})
_ABSTRACTMETHOD_NAMES: frozenset[str] = frozenset({'abstractmethod', 'abc.abstractmethod'})
_ABSTRACT_DECORATOR_LINES: frozenset[str] = frozenset({'@abstractmethod', '@abc.abstractmethod'})
_CLASSMETHOD_BINDING = _DECORATOR_BINDINGS['classmethod']
_STATICMETHOD_BINDING = _DECORATOR_BINDINGS['staticmethod']
_SELF_INTROSPECTION_ATTRS: frozenset[str] = frozenset({'__class__', '__dict__'})

_CharSpanEdit = declare_record('_CharSpanEdit', [('start', 'int'), ('end', 'int'), ('replacement', 'str')])
_ClassRecord = declare_record('_ClassRecord', [('cls_node', 'ast.ClassDef'), ('owner_qualname', 'str'), ('enclosing_qualname', 'str'), ('first_line', 'int'), ('indent_prefix', 'str')], namespace={'simple_name': AliasProperty[str]('cls_node.name'), 'last_line': property(lambda self: ends[0] if (ends := end_line_numbers(self.cls_node)) else self.cls_node.lineno)})
_LookupMethodSpec = declare_record('_LookupMethodSpec', [('param_name', 'str'), ('attr_suffix', 'str', '')], namespace={'matches_keyword': lambda self, kw: not self.param_name or kw == self.param_name})

def _as_fn(node: ast.AST) -> ast.FunctionDef | ast.AsyncFunctionDef | None:
    return node if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) else None

def _has_exact_pos_args(call: ast.Call, count: int) -> bool: return len(call.args) == count and not call.keywords

def _line_offsets(source: str) -> list[int]:
    offsets = [0]
    for line in source.splitlines(keepends=True): offsets.append(offsets[-1] + len(line))
    return offsets

def _ast_span_offsets(node: ast.expr | ast.stmt, line_offsets: Sequence[int], source: str) -> tuple[int, int] | None:
    end_lines, end_cols = end_line_numbers(node), end_column_offsets(node)
    if not end_lines or not end_cols or (s_idx := node.lineno - 1) < 0 or (e_idx := end_lines[0] - 1) >= len(line_offsets) - 1: return None
    return (line_offsets[s_idx] + len(source[line_offsets[s_idx]:line_offsets[s_idx + 1]].encode('utf-8')[:node.col_offset].decode('utf-8')), line_offsets[e_idx] + len(source[line_offsets[e_idx]:line_offsets[e_idx + 1]].encode('utf-8')[:end_cols[0]].decode('utf-8')))

def _apply_char_edits(source: str, edits: Sequence[_CharSpanEdit]) -> str:
    if not edits: return source
    ordered = sorted(edits, key=lambda i: (i.start, i.end))
    for prev, curr in zip(ordered, ordered[1:]):
        if prev.end > curr.start: raise ValueError('overlapping shadow-enum source rewrite spans')
    out: list[str] = []
    cursor = 0
    for edit in ordered:
        out.extend((source[cursor:edit.start], edit.replacement))
        cursor = edit.end
    out.append(source[cursor:])
    return ''.join(out)

def _node_dotted_tail(node: ast.expr) -> str | None:
    if isinstance(node, ast.Name): return node.id
    if isinstance(node, ast.Attribute): return node.attr
    if isinstance(node, ast.Subscript): return _node_dotted_tail(node.value)
    return None

def _node_qual_chain(node: ast.expr) -> tuple[str, ...] | None:
    parts: list[str] = []
    cur: ast.expr | None = node
    while cur is not None:
        if isinstance(cur, ast.Name):
            parts.append(cur.id)
            break
        if isinstance(cur, ast.Attribute):
            parts.append(cur.attr)
            cur = cur.value
            continue
        return None
    parts.reverse()
    return tuple(parts)

def _is_docstring_stmt(stmt: ast.stmt) -> str | None:
    return _string_constant(stmt.value) if isinstance(stmt, ast.Expr) else None

def _statements_without_docstring(body: Sequence[ast.stmt]) -> tuple[ast.stmt, ...]:
    return () if not body else tuple(body[1:]) if _is_docstring_stmt(body[0]) is not None else tuple(body)

def _is_placeholder_body(body: Sequence[ast.stmt]) -> bool:
    if not (stmts := _statements_without_docstring(body)): return True
    if len(stmts) != 1: return False
    first = stmts[0]
    return isinstance(first, (ast.Pass, ast.Raise)) or (isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and first.value.value is Ellipsis)

def _method_binding_kind(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> MethodBindingKind | None:
    return next((_DECORATOR_BINDINGS[tail] for dec in fn.decorator_list if (tail := _node_dotted_tail(dec)) in _DECORATOR_BINDINGS), None)

def _is_abstract_method_def(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    return any((chain := _node_qual_chain(dec)) is not None and '.'.join(chain) in _ABSTRACTMETHOD_NAMES for dec in fn.decorator_list)

def _single_target_assign_pair(stmt: ast.stmt) -> tuple[str, ast.expr] | None:
    if isinstance(stmt, ast.Assign): return (name, stmt.value) if len(stmt.targets) == 1 and (name := name_id(stmt.targets[0])) is not None else None
    if isinstance(stmt, ast.AnnAssign) and stmt.value is not None and (name := name_id(stmt.target)) is not None: return (name, stmt.value)
    return None

def _enum_member_names_ordered(cls_node: ast.ClassDef) -> tuple[str, ...]:
    return tuple(dict.fromkeys(pair[0] for stmt in cls_node.body if (pair := _single_target_assign_pair(stmt)) is not None and not pair[0].startswith('_')))

def _enum_ref_from_expr(expr: ast.expr, enum_lookup_by_ref: Mapping[str, str]) -> tuple[str, str] | None:
    if (chain := _node_qual_chain(expr)) is None or len(chain) < 2: return None
    if len(chain) >= 3 and chain[-1] == 'value': chain = chain[:-1]
    return None if (eq := enum_lookup_by_ref.get('.'.join(chain[:-1]))) is None else (eq, chain[-1])

def extract_enum_key_bindings_from_class_node(cls_node: ast.ClassDef, enum_lookup_by_ref: Mapping[str, str]) -> tuple[tuple[str, str, str], ...]:
    return tuple((pair[0], res[0], res[1]) for stmt in cls_node.body if (pair := _single_target_assign_pair(stmt)) is not None and (res := _enum_ref_from_expr(pair[1], enum_lookup_by_ref)) is not None)

def _collect_module_classes(tree: ast.Module, source_lines: Sequence[str]) -> dict[str, _ClassRecord]:
    records: dict[str, _ClassRecord] = {}
    def _walk(body: Sequence[ast.stmt], prefix: str) -> None:
        for stmt in body:
            if not isinstance(stmt, ast.ClassDef): continue
            qual = f'{prefix}.{stmt.name}' if prefix else stmt.name
            start_line = _class_line_bounds(stmt)[0]
            raw = source_lines[start_line - 1]
            records[qual] = _ClassRecord(cls_node=stmt, owner_qualname=qual, enclosing_qualname=prefix, first_line=start_line, indent_prefix=raw[:len(raw) - len(raw.lstrip(' '))])
            _walk(stmt.body, qual)
    _walk(tree.body, '')
    return records

def _is_param_or_param_value(expr: ast.expr, param_name: str) -> bool:
    return (chain := _node_qual_chain(expr)) is not None and (chain == (param_name,) or chain == (param_name, 'value'))

def _module_all_exported_names(tree: ast.Module) -> frozenset[str]:
    names: set[str] = set(_AllExportFinder.in_module(tree).all_names)
    for stmt in tree.body:
        if (pair := _single_target_assign_pair(stmt)) is not None and pair[0] == '__all__' and isinstance(pair[1], ast.Call):
            for arg in pair[1].args:
                if (ident := name_id(arg)) is not None: names.add(ident)
                elif (lit := _string_constant(arg)) is not None: names.add(lit)
    return frozenset(names)

def _extract_attr_of_name(expr: ast.expr) -> tuple[str, str] | None:
    return (recv, expr.attr) if isinstance(expr, ast.Attribute) and (recv := name_id(expr.value)) is not None else None

def _is_registry_lookup_expr(expr: ast.expr, *, param_name: str, base_name: str, aux_map_names: frozenset[str], aux_class_map_names: frozenset[str]=frozenset()) -> bool:
    if isinstance(expr, ast.Call):
        if expr.keywords: return False
        if (fa := _extract_attr_of_name(expr.func)) is not None and len(expr.args) == 1:
            return fa[0] in ('cls', base_name) and fa[1] == 'for_enum_member' and name_id(expr.args[0]) == param_name
        if isinstance(expr.func, ast.Subscript) and not expr.args:
            if (ra := _extract_attr_of_name(expr.func.value)) is not None and ra[0] in ('cls', base_name) and ra[1] == '__registry__':
                return _is_param_or_param_value(expr.func.slice, param_name)
            if name_id(expr.func.value) in aux_class_map_names: return _is_param_or_param_value(expr.func.slice, param_name)
        return False
    return isinstance(expr, ast.Subscript) and name_id(expr.value) in aux_map_names and _is_param_or_param_value(expr.slice, param_name)

def _detect_lookup_method(fn: ast.FunctionDef | ast.AsyncFunctionDef, *, base_name: str, enum_names: frozenset[str], aux_map_names: frozenset[str], aux_class_map_names: frozenset[str]=frozenset()) -> tuple[str, _LookupMethodSpec] | None:
    if isinstance(fn, ast.AsyncFunctionDef) or (binding := _method_binding_kind(fn)) is None: return None
    args = fn.args
    if args.kwonlyargs or args.vararg or args.kwarg or len((pos := args.posonlyargs + args.args)) != (2 if binding is _CLASSMETHOD_BINDING else 1): return None
    param = pos[-1]
    if any(('.'.join(c) if (c := _node_qual_chain(ann)) else None) not in enum_names for ann in declared_annotations(param)): return None
    body = _statements_without_docstring(fn.body)
    if len(body) == 1 and isinstance(body[0], ast.Return) and body[0].value is not None and _is_registry_lookup_expr(body[0].value, param_name=param.arg, base_name=base_name, aux_map_names=aux_map_names, aux_class_map_names=aux_class_map_names):
        return (fn.name, _LookupMethodSpec(param_name=param.arg))
    if len(body) == 3 and (ap := _single_target_assign_pair(body[0])) is not None:
        var_name, call = ap
        if isinstance(call, ast.Call) and _has_exact_pos_args(call, 1) and isinstance(call.func, ast.Attribute) and call.func.attr == 'get' and (ra := _extract_attr_of_name(call.func.value)) is not None and ra[0] in ('cls', base_name) and ra[1] == '__registry__' and _is_param_or_param_value(call.args[0], param.arg) and isinstance(body[1], ast.If) and not body[1].orelse and len(body[1].body) == 1 and isinstance(body[1].body[0], ast.Raise) and isinstance((cmp := body[1].test), ast.Compare) and len(cmp.ops) == 1 and len(cmp.comparators) == 1 and name_id(cmp.left) == var_name and isinstance(cmp.ops[0], ast.Is) and isinstance(cmp.comparators[0], ast.Constant) and cmp.comparators[0].value is None and isinstance(body[2], ast.Return) and isinstance(body[2].value, ast.Call) and _has_exact_pos_args(body[2].value, 0) and name_id(body[2].value.func) == var_name:
            return (fn.name, _LookupMethodSpec(param_name=param.arg))
    return None

def _detect_projected_lookup_method(fn: ast.FunctionDef | ast.AsyncFunctionDef, *, base_name: str, known_lookup_names: frozenset[str]) -> tuple[str, _LookupMethodSpec] | None:
    if isinstance(fn, ast.AsyncFunctionDef) or (binding := _method_binding_kind(fn)) is None: return None
    args = fn.args
    if args.kwonlyargs or args.vararg or args.kwarg or len((pos := args.posonlyargs + args.args)) != (2 if binding is _CLASSMETHOD_BINDING else 1): return None
    param = pos[-1]
    body = _statements_without_docstring(fn.body)
    if len(body) != 1 or not isinstance(body[0], ast.Return) or not isinstance(body[0].value, ast.Call) or not _has_exact_pos_args(body[0].value, 1): return None
    fa = _extract_attr_of_name(body[0].value.func)
    if fa is None or fa[0] not in ('cls', base_name) or fa[1] not in known_lookup_names: return None
    if (chain := _node_qual_chain(body[0].value.args[0])) is None or len(chain) < 2 or chain[0] != param.arg: return None
    return (fn.name, _LookupMethodSpec(param_name=param.arg, attr_suffix='.' + '.'.join(chain[1:])))

def _is_aux_registry_map_stmt(stmt: ast.stmt, *, base_name: str, hierarchy_names: frozenset[str], enum_lookup_by_ref: Mapping[str, str], enum_qualname: str, enum_members: tuple[str, ...]) -> tuple[str, bool] | None:
    if (pair := _single_target_assign_pair(stmt)) is None: return None
    var_name, inner = pair
    dict_expr = inner.args[0] if isinstance(inner, ast.Call) and _has_exact_pos_args(inner, 1) and name_id(inner.func) == 'MappingProxyType' else inner
    if isinstance(dict_expr, ast.DictComp):
        if len(dict_expr.generators) == 1 and isinstance((ic := dict_expr.generators[0].iter), ast.Call) and _has_exact_pos_args(ic, 0) and isinstance(ic.func, ast.Attribute) and ic.func.attr in {'items', 'values'} and _extract_attr_of_name(ic.func.value) == (base_name, '__registry__'):
            return (var_name, not isinstance(dict_expr.value, ast.Call))
        return None
    if isinstance(dict_expr, ast.Dict) and dict_expr.keys:
        member_set = frozenset(enum_members)
        seen_call = seen_bare = False
        for k, v in zip(dict_expr.keys, dict_expr.values, strict=True):
            if k is None or (res := _enum_ref_from_expr(k, enum_lookup_by_ref)) is None or res[0] != enum_qualname or res[1] not in member_set: return None
            if isinstance(v, ast.Call) and _has_exact_pos_args(v, 0) and name_id(v.func) in hierarchy_names: seen_call = True
            elif isinstance(v, ast.Name) and v.id in hierarchy_names: seen_bare = True
            else: return None
        return (var_name, False) if seen_call and not seen_bare else (var_name, True) if seen_bare and not seen_call else None
    return None

def _is_aux_map_exhaustiveness_guard(stmt: ast.stmt, *, aux_map_names: frozenset[str], enum_names: frozenset[str]) -> bool:
    if not isinstance(stmt, ast.If) or stmt.orelse or not stmt.body or not isinstance(stmt.body[-1], ast.Raise) or not isinstance((cmp := stmt.test), ast.Compare) or len(cmp.ops) != 1 or len(cmp.comparators) != 1 or not isinstance(cmp.ops[0], ast.NotEq):
        return False
    sides = [c.args[0] if isinstance(c, ast.Call) and _has_exact_pos_args(c, 1) and name_id(c.func) == 'set' else None for c in (cmp.left, cmp.comparators[0])]
    if None in sides: return False
    chains = [_node_qual_chain(s) for s in sides]  # type: ignore[arg-type]
    if None in chains: return False
    ls, rs = '.'.join(chains[0]), '.'.join(chains[1])  # type: ignore[arg-type]
    return (ls in aux_map_names and rs in enum_names) or (rs in aux_map_names and ls in enum_names)

def _scan_method_safety(stmts: Sequence[ast.stmt], *, self_name: str, key_attr: str, forbidden_names: frozenset[str]) -> tuple[str | None, set[str], list[ast.Attribute]]:
    reason: str | None = None
    self_attr_reads: set[str] = set()
    key_attr_nodes: list[ast.Attribute] = []
    def _visit(node: ast.AST) -> None:
        nonlocal reason
        if reason is not None: return
        match node:
            case ast.Call():
                fid = name_id(node.func)
                if fid == 'super': reason = 'calls `super()`'
                elif fid == 'type' and _has_exact_pos_args(node, 1) and name_id(node.args[0]) == self_name: reason = f'introspects `type({self_name})`'
                else: visit_children(node, _visit)
            case ast.Attribute() if self_name and name_id(node.value) == self_name:
                if node.attr in _SELF_INTROSPECTION_ATTRS: reason = f'introspects `{self_name}.{node.attr}`'
                elif not is_load_context(node.ctx): reason = f'mutates `{self_name}.{node.attr}`'
                elif node.attr == key_attr: key_attr_nodes.append(node)
                else: self_attr_reads.add(node.attr)
            case ast.Name() if node.id in forbidden_names:
                reason = f'references deleted strategy symbol `{node.id}`'
            case _: visit_children(node, _visit)
    for s in stmts: _visit(s)
    return (reason, self_attr_reads, key_attr_nodes)

def _rewrite_self_key_spans(raw_block: str, block_start: int, stmts: Sequence[ast.stmt], *, self_name: str, key_attr: str, full_source: str, line_offsets: Sequence[int]) -> str:
    if not self_name: return raw_block
    _, _, key_nodes = _scan_method_safety(stmts, self_name=self_name, key_attr=key_attr, forbidden_names=frozenset())
    edits = [_CharSpanEdit(span[0] - block_start, span[1] - block_start, self_name) for n in key_nodes if (span := _ast_span_offsets(n, line_offsets, full_source)) is not None and 0 <= span[0] - block_start < span[1] - block_start <= len(raw_block)]
    return _apply_char_edits(raw_block, edits) if edits else raw_block

def _signature_colon_index(def_line: str) -> int:
    depth = 0
    for idx, ch in enumerate(def_line):
        if ch in '([{': depth += 1
        elif ch in ')]}': depth = max(0, depth - 1)
        elif ch == ':' and depth == 0: return idx
    return len(def_line) - 1

def _extract_method_body_source(fn_node: ast.FunctionDef | ast.AsyncFunctionDef, *, key_attr: str, full_source: str, source_lines: Sequence[str], line_offsets: Sequence[int]) -> str:
    if not (stmts := _statements_without_docstring(fn_node.body)) or not (end_lines := end_line_numbers(stmts[-1])): return 'return'
    start_line = statement_start_line(stmts[0])
    raw_block = ''.join(source_lines[start_line - 1:end_lines[0]])
    pos_args = fn_node.args.posonlyargs + fn_node.args.args
    self_name = '' if _method_binding_kind(fn_node) is _STATICMETHOD_BINDING else pos_args[0].arg if pos_args else 'self'
    raw_block = _rewrite_self_key_spans(raw_block, line_offsets[start_line - 1], stmts, self_name=self_name, key_attr=key_attr, full_source=full_source, line_offsets=line_offsets)
    if start_line == fn_node.lineno: raw_block = raw_block[_signature_colon_index(raw_block) + 1:].lstrip()
    return textwrap.dedent(raw_block).rstrip('\n')

def _extract_helper_header_source(fn_node: ast.FunctionDef | ast.AsyncFunctionDef, helper_name: str, source_lines: Sequence[str]) -> str:
    if (first_body_line := statement_start_line(fn_node.body[0])) == fn_node.lineno:
        raw_lines = [source_lines[fn_node.lineno - 1][:_signature_colon_index(source_lines[fn_node.lineno - 1]) + 1] + '\n']
    else: raw_lines = list(source_lines[fn_node.lineno - 1:first_body_line - 1])
    header = textwrap.dedent(''.join(raw_lines)).rstrip('\n')
    prefix = 'async def ' if isinstance(fn_node, ast.AsyncFunctionDef) else 'def '
    return f'{prefix}{helper_name}{header[len(prefix) + len(fn_node.name):]}' if header.startswith(f'{prefix}{fn_node.name}') else header.replace(f'def {fn_node.name}', f'def {helper_name}', 1)

def _fn_has_direct_yield(fn_node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    stack: list[ast.AST] = list(fn_node.body)
    while stack:
        cur = stack.pop()
        if isinstance(cur, (ast.Yield, ast.YieldFrom)): return True
        if not isinstance(cur, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)): stack.extend(ast.iter_child_nodes(cur))
    return False

def _allocate_unique_name(base_name: str, taken: set[str]) -> str:
    candidate, suffix = base_name, 2
    while candidate in taken:
        candidate = f'{base_name}_{suffix}'
        suffix += 1
    taken.add(candidate)
    return candidate

def _signature_shape(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> tuple[object, ...]:
    a = fn.args
    return (isinstance(fn, ast.AsyncFunctionDef), _method_binding_kind(fn), tuple(x.arg for x in a.posonlyargs[1:]), tuple(x.arg for x in (a.args[1:] if not a.posonlyargs else a.args)), a.vararg.arg if a.vararg else None, tuple(x.arg for x in a.kwonlyargs), a.kwarg.arg if a.kwarg else None)

def _check_and_rewrite_caller_refs(tree: ast.Module, *, file_path: str, source: str, line_offsets: Sequence[int], base_local_names: frozenset[str], deleted_local_names: frozenset[str], aux_map_names: frozenset[str], aux_class_map_names: frozenset[str], lookup_methods: Mapping[str, _LookupMethodSpec], enum_replacement_name: str, ignored_line_ranges: tuple[tuple[int, int], ...]) -> tuple[list[_CharSpanEdit], bool]:
    edits: list[_CharSpanEdit] = []
    needs_enum_import = False
    handled_ids: set[int] = set()
    parent_stack: list[ast.AST] = []
    forbidden = deleted_local_names | aux_map_names | aux_class_map_names
    def _fail(node: ast.AST, detail: str) -> None:
        raise ValueError(f'{file_path}:{getattr(node, "lineno", 0)}: {detail}')
    def _record_rewrite(outer: ast.expr, inner_arg: ast.expr, *, attr_suffix: str='') -> None:
        outer_span, arg_span = _ast_span_offsets(outer, line_offsets, source), _ast_span_offsets(inner_arg, line_offsets, source)
        if outer_span is None or arg_span is None: _fail(outer, 'could not compute source span for strategy lookup rewrite')
        arg_text = source[arg_span[0]:arg_span[1]]  # type: ignore[index]
        needs_p = bool(attr_suffix) or (bool(parent_stack) and isinstance(parent_stack[-1], (ast.Attribute, ast.BinOp, ast.Call, ast.Subscript, ast.UnaryOp)))
        wrapped = arg_text if not needs_p or isinstance(inner_arg, (ast.Attribute, ast.Call, ast.Constant, ast.Dict, ast.DictComp, ast.List, ast.Name, ast.Set, ast.Subscript, ast.Tuple)) else f'({arg_text})'
        edits.append(_CharSpanEdit(outer_span[0], outer_span[1], f'{wrapped}{attr_suffix}'))  # type: ignore[index]
    def _visit_ann(ann: ast.expr) -> None:
        nonlocal needs_enum_import
        if isinstance(ann, ast.Name):
            if ann.id in base_local_names:
                if (span := _ast_span_offsets(ann, line_offsets, source)) is None: _fail(ann, f'could not rewrite annotation `{ann.id}`')
                edits.append(_CharSpanEdit(span[0], span[1], enum_replacement_name))  # type: ignore[index]
                needs_enum_import = True
                handled_ids.add(id(ann))
            elif ann.id in deleted_local_names: _fail(ann, f'type annotation references deleted leaf `{ann.id}`')
    def _visit(node: ast.AST) -> None:
        if id(node) in handled_ids: return
        if isinstance(node, (ast.stmt, ast.expr)) and any(s <= node.lineno <= e for s, e in ignored_line_ranges): return
        parent_stack.append(node)
        try:
            match node:
                case ast.Import() | ast.ImportFrom(): return
                case ast.Call():
                    if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name) and node.func.value.id in base_local_names and (spec := lookup_methods.get(node.func.attr)) is not None:
                        arg = node.args[0] if len(node.args) == 1 and not node.keywords else (kws.named[0].value if not node.args and not (kws := CallKeywords.of(node.keywords)).splats and len(kws.named) == 1 and spec.matches_keyword(kws.named[0].name) else None)
                        if arg is None: _fail(node, f'unsupported arguments to `{node.func.value.id}.{node.func.attr}(...)`')
                        _record_rewrite(node, arg, attr_suffix=spec.attr_suffix)  # type: ignore[arg-type]
                        handled_ids.update((id(node.func), id(node.func.value)))
                        _visit(arg)  # type: ignore[arg-type]
                        return
                    if not node.args and not node.keywords and isinstance((sub := node.func), ast.Subscript):
                        if isinstance(sub.value, ast.Attribute) and sub.value.attr == '__registry__' and isinstance(sub.value.value, ast.Name) and sub.value.value.id in base_local_names:
                            _record_rewrite(node, sub.slice)
                            handled_ids.update((id(sub), id(sub.value), id(sub.value.value)))
                            _visit(sub.slice)
                            return
                        if isinstance(sub.value, ast.Name) and sub.value.id in aux_class_map_names:
                            _record_rewrite(node, sub.slice)
                            handled_ids.update((id(sub), id(sub.value)))
                            _visit(sub.slice)
                            return
                    visit_children(node, _visit)
                case ast.Subscript() if isinstance(node.value, ast.Name) and node.value.id in aux_map_names:
                    _record_rewrite(node, node.slice)
                    handled_ids.add(id(node.value))
                    _visit(node.slice)
                case ast.AnnAssign():
                    _visit_ann(node.annotation)
                    _visit(node.target)
                    if node.value is not None: _visit(node.value)
                case ast.FunctionDef() | ast.AsyncFunctionDef():
                    for arg in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs, *vararg_parameters(node.args), *kwarg_parameters(node.args)):
                        for ann in declared_annotations(arg): _visit_ann(ann)
                    for ret_ann in declared_annotations(node): _visit_ann(ret_ann)
                    visit_children(node, _visit)
                case ast.Name() if node.id in forbidden:
                    _fail(node, f'unsupported reference to deleted strategy symbol `{node.id}`')
                case _: visit_children(node, _visit)
        finally: parent_stack.pop()
    _visit(tree)
    return (edits, needs_enum_import)

def _class_body_existing_names(cls_node: ast.ClassDef) -> set[str]:
    names: set[str] = set()
    for stmt in cls_node.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)): names.add(stmt.name)
        elif isinstance(stmt, ast.Assign): names.update(ident for tgt in stmt.targets if (ident := name_id(tgt)) is not None)
        elif isinstance(stmt, ast.AnnAssign) and (ident := name_id(stmt.target)) is not None: names.add(ident)
    return names

def _methods_of(cls_node: ast.ClassDef) -> dict[str, ast.FunctionDef | ast.AsyncFunctionDef]:
    return {fn.name: fn for stmt in cls_node.body if (fn := _as_fn(stmt)) is not None}

def _bfs_hierarchy(start: _ClassRecord, records_by_name: Mapping[str, _ClassRecord], lookup: Callable[[_ClassRecord], _T | None]) -> _T | None:
    visited: set[str] = set()
    queue = [start]
    while queue:
        if (cur := queue.pop(0)).owner_qualname in visited: continue
        visited.add(cur.owner_qualname)
        if (hit := lookup(cur)) is not None: return hit
        queue.extend(records_by_name[t] for b in cur.cls_node.bases if (t := _node_dotted_tail(b)) in records_by_name)
    return None

def _build_folded_methods(*, base_record: _ClassRecord, enum_record: _ClassRecord, key_attribute: str, intermediate_records: tuple[_ClassRecord, ...], leaf_records: tuple[tuple[_ClassRecord, str], ...], enum_members: tuple[str, ...], lookup_method_names: frozenset[str], forbidden_names: frozenset[str], source: str, source_lines: Sequence[str], line_offsets: Sequence[int]) -> str:
    enum_existing = _class_body_existing_names(enum_record.cls_node) | _ENUM_RESERVED_NAMES
    method_indent = f'{enum_record.indent_prefix}    '
    all_records = (base_record, *intermediate_records, *(rec for rec, _ in leaf_records))
    base_methods = _methods_of(base_record.cls_node)
    inter_methods_list = [_methods_of(rec.cls_node) for rec in intermediate_records]
    leaf_order_by_member = {member: rec for rec, member in leaf_records}
    ordered_names: list[str] = []
    for method_map in (base_methods, *inter_methods_list, *(_methods_of(rec.cls_node) for rec, _ in leaf_records)):
        for name in method_map:
            if name in lookup_method_names: continue
            if name.startswith('__') and name.endswith('__'): raise ValueError(f'cannot fold dunder method `{name}` onto Enum `{enum_record.owner_qualname}`')
            if name not in ordered_names: ordered_names.append(name)
    if not ordered_names: raise ValueError(f'shadow-enum strategy `{base_record.owner_qualname}` defines no behavior methods to fold')
    for name in ordered_names:
        if name in enum_existing: raise ValueError(f'method `{name}` collides with existing member on Enum `{enum_record.owner_qualname}`')
    reg_key_attr = next((lit for s in base_record.cls_node.body if (p := _single_target_assign_pair(s)) is not None and p[0] == '__registry_key__' and (lit := _string_constant(p[1])) is not None), None)
    allowed_attrs = _REGISTRY_METADATA_ATTRS | {key_attribute} | ({reg_key_attr} if reg_key_attr else set())
    extra_attr_order: list[str] = []
    extra_attr_values: dict[str, dict[str, ast.expr]] = defaultdict(dict)
    extra_attr_ann: dict[str, str] = {}
    for cls_rec in all_records:
        for stmt in cls_rec.cls_node.body:
            if _as_fn(stmt) is not None or isinstance(stmt, ast.Pass) or _is_docstring_stmt(stmt) is not None: continue
            if isinstance(stmt, ast.Assign):
                if (pair := _single_target_assign_pair(stmt)) is None: raise ValueError(f'`{cls_rec.owner_qualname}` has unsupported class-body statement at line {stmt.lineno}')
                attr_name, val_expr = pair
                if attr_name in allowed_attrs or _extract_attr_of_name(val_expr) == (key_attribute, 'value'): continue
                if attr_name not in extra_attr_values: extra_attr_order.append(attr_name)
                extra_attr_values[attr_name][cls_rec.simple_name] = val_expr
            elif isinstance(stmt, ast.AnnAssign):
                if (attr_name_opt := name_id(stmt.target)) is None: raise ValueError(f'`{cls_rec.owner_qualname}` has unsupported class-body statement at line {stmt.lineno}')
                if attr_name_opt in allowed_attrs: continue
                if isinstance(stmt.annotation, ast.Subscript) and name_id(stmt.annotation.value) == 'ClassVar' and attr_name_opt not in extra_attr_ann:
                    extra_attr_ann[attr_name_opt] = ast.unparse(stmt.annotation.slice)
                if stmt.value is None or _extract_attr_of_name(stmt.value) == (key_attribute, 'value'): continue
                if attr_name_opt not in extra_attr_values: extra_attr_order.append(attr_name_opt)
                extra_attr_values[attr_name_opt][cls_rec.simple_name] = stmt.value
            else: raise ValueError(f'`{cls_rec.owner_qualname}` has unsupported class-body statement at line {stmt.lineno}')
    for attr_name in extra_attr_order:
        if attr_name in enum_existing or attr_name in ordered_names: raise ValueError(f'class attribute `{attr_name}` collides with existing member on Enum `{enum_record.owner_qualname}`')
        for cls_name_key, val_expr in extra_attr_values[attr_name].items():
            if isinstance(val_expr, ast.Name) and val_expr.id in forbidden_names: raise ValueError(f'`{cls_name_key}.{attr_name}` references deleted strategy symbol `{val_expr.id}`')
    ordered_name_set = frozenset(ordered_names) | frozenset(extra_attr_order) | ({reg_key_attr} if reg_key_attr else frozenset())
    reg_key_read = False
    for cls_rec in all_records:
        for name, fn in _methods_of(cls_rec.cls_node).items():
            if name in lookup_method_names or (_is_abstract_method_def(fn) and _is_placeholder_body(fn.body)): continue
            pos_args = fn.args.posonlyargs + fn.args.args
            self_name = '' if _method_binding_kind(fn) is _STATICMETHOD_BINDING else pos_args[0].arg if pos_args else 'self'
            reason, self_reads, _ = _scan_method_safety(fn.body, self_name=self_name, key_attr=key_attribute, forbidden_names=forbidden_names)
            if reason is not None: raise ValueError(f'`{cls_rec.owner_qualname}.{name}` {reason}')
            if reg_key_attr is not None and reg_key_attr in self_reads: reg_key_read = True
            if (unknown_attrs := sorted(self_reads - ordered_name_set)): raise ValueError(f"`{cls_rec.owner_qualname}.{name}` reads unowned attribute(s): {', '.join(unknown_attrs)}")
    records_by_name = {rec.simple_name: rec for rec in all_records}
    blocks: list[str] = []
    ordered_members_all = [m for m in enum_members if m in leaf_order_by_member]
    enum_ref = enum_record.owner_qualname
    used_member_names = set(enum_existing) | set(ordered_names) | set(extra_attr_order) | ({reg_key_attr} if reg_key_attr else set())
    if reg_key_read and reg_key_attr is not None and reg_key_attr not in enum_existing:
        blocks.append(textwrap.indent(f'@property\ndef {reg_key_attr}(self):\n    return self.value', method_indent))
    def _expr_src(expr_node: ast.expr) -> str:
        return source[span[0]:span[1]] if (span := _ast_span_offsets(expr_node, line_offsets, source)) is not None else ast.unparse(expr_node)
    for attr_name in extra_attr_order:
        by_cls = extra_attr_values[attr_name]
        expr_by_member = {m: _bfs_hierarchy(leaf_order_by_member[m], records_by_name, lambda c, b=by_cls: b.get(c.simple_name)) for m in ordered_members_all}
        if not (concrete_exprs := [e for e in expr_by_member.values() if e is not None]): continue
        ret_ann = f' -> {extra_attr_ann[attr_name]}' if attr_name in extra_attr_ann else ''
        unique_dumps = {ast.dump(e, include_attributes=False) for e in concrete_exprs}
        if len(unique_dumps) == 1 and len(concrete_exprs) == len(ordered_members_all):
            blocks.append(textwrap.indent(f'@property\ndef {attr_name}(self){ret_ann}:\n    return {_expr_src(concrete_exprs[0])}', method_indent))
            continue
        base_def = _bfs_hierarchy(base_record, records_by_name, lambda c, b=by_cls: b.get(c.simple_name))
        has_default = base_def is not None and len(ordered_members_all) < len(enum_members)
        all_covered = len(concrete_exprs) == len(enum_members)
        pure = all(not any(isinstance(n, (ast.Call, ast.DictComp, ast.Await, ast.GeneratorExp, ast.Lambda, ast.ListComp, ast.NamedExpr, ast.SetComp, ast.Yield, ast.YieldFrom)) for n in ast.walk(e)) for e in (*concrete_exprs, *((base_def,) if has_default and base_def else ())))
        pfx, call_sfx = ('', '') if pure else ('lambda: ', '()')
        entries = [f'        {enum_ref}.{m}: {pfx}{_expr_src(me)},' for m in ordered_members_all if (me := expr_by_member[m]) is not None]
        prop_lines = ['@property', f'def {attr_name}(self){ret_ann}:']
        if all_covered:
            prop_lines.extend(['    return {', *entries, f'    }}[self]{call_sfx}'])
        elif has_default and base_def is not None:
            prop_lines.extend(['    return {', *entries, f'    }}.get(self, {pfx}{_expr_src(base_def)}){call_sfx}'])
        elif pure:
            prop_lines.extend(['    values = {', *entries, '    }', '    if self not in values:', '        raise NotImplementedError(f"Unsupported {type(self).__name__}: {self!r}")', '    return values[self]'])
        else:
            prop_lines.extend(['    factory = {', *entries, '    }.get(self)', '    if factory is None:', '        raise NotImplementedError(f"Unsupported {type(self).__name__}: {self!r}")', '    return factory()'])
        blocks.append(textwrap.indent('\n'.join(prop_lines), method_indent))
    for method_name in ordered_names:
        def _concrete_m(c: _ClassRecord, mn: str=method_name) -> ast.FunctionDef | ast.AsyncFunctionDef | None:
            fn = _methods_of(c.cls_node).get(mn)
            return fn if fn is not None and not (_is_abstract_method_def(fn) and _is_placeholder_body(fn.body)) else None
        impl_by_member = {m: _bfs_hierarchy(leaf_order_by_member[m], records_by_name, _concrete_m) for m in ordered_members_all}
        if not (concrete_impls := [fn for fn in impl_by_member.values() if fn is not None]): continue
        if len({id(fn) for fn in concrete_impls}) == 1 and (len(concrete_impls) == len(ordered_members_all) or _method_binding_kind(concrete_impls[0]) is _STATICMETHOD_BINDING):
            sole_fn = concrete_impls[0]
            start_l = statement_start_line(sole_fn)
            if not (end_lines := end_line_numbers(sole_fn)): raise ValueError(f'missing end line for `{method_name}`')
            raw_method = ''.join(source_lines[start_l - 1:end_lines[0]])
            pos_args = sole_fn.args.posonlyargs + sole_fn.args.args
            self_name = '' if _method_binding_kind(sole_fn) is _STATICMETHOD_BINDING else pos_args[0].arg if pos_args else ''
            raw_method = textwrap.dedent(_rewrite_self_key_spans(raw_method, line_offsets[start_l - 1], sole_fn.body, self_name=self_name, key_attr=key_attribute, full_source=source, line_offsets=line_offsets)).rstrip('\n')
            blocks.append(textwrap.indent(raw_method, method_indent))
            continue
        sig_fn = base_methods.get(method_name) or next((im[method_name] for im in inter_methods_list if method_name in im), None) or concrete_impls[0]
        if _method_binding_kind(sig_fn) is not None: raise ValueError(f'dispatched method `{method_name}` must be an instance method or property')
        expected_shape = _signature_shape(sig_fn)
        if any(_signature_shape(fn) != expected_shape for fn in concrete_impls): raise ValueError(f'leaf implementations of `{method_name}` have incompatible signatures')
        dec_start, first_body_line = statement_start_line(sig_fn), statement_start_line(sig_fn.body[0])
        raw_lines = list(source_lines[dec_start - 1:sig_fn.lineno]) if first_body_line == sig_fn.lineno else list(source_lines[dec_start - 1:first_body_line - 1])
        if first_body_line == sig_fn.lineno: raw_lines[-1] = raw_lines[-1][:_signature_colon_index(raw_lines[-1]) + 1] + '\n'
        header = textwrap.dedent(''.join(ln for ln in raw_lines if ln.strip() not in _ABSTRACT_DECORATOR_LINES)).rstrip('\n')
        doc = _is_docstring_stmt(sig_fn.body[0]) if sig_fn.body else None
        is_async = isinstance(sig_fn, ast.AsyncFunctionDef)
        returns_none = bool((rets := declared_annotations(sig_fn)) and isinstance(rets[0], ast.Constant) and rets[0].value is None)
        args = sig_fn.args
        all_pos = [*args.posonlyargs, *args.args]
        forward_args = ', '.join((all_pos[0].arg if all_pos else 'self', *(a.arg for a in all_pos[1:]), *(f'*{a.arg}' for a in vararg_parameters(args)), *(f'{a.arg}={a.arg}' for a in args.kwonlyargs), *(f'**{a.arg}' for a in kwarg_parameters(args))))
        param_names = frozenset(a.arg for a in (*all_pos, *args.kwonlyargs, *vararg_parameters(args), *kwarg_parameters(args)))
        grouped_arms: list[tuple[list[str], ast.FunctionDef | ast.AsyncFunctionDef]] = []
        key_to_idx: dict[str, int] = {}
        for m in ordered_members_all:
            if (mfn := impl_by_member[m]) is None: continue
            bk = ast.dump(ast.Module(body=list(_statements_without_docstring(mfn.body)), type_ignores=[]), include_attributes=False)
            if (idx := key_to_idx.get(bk)) is not None: grouped_arms[idx][0].append(m)
            else:
                key_to_idx[bk] = len(grouped_arms)
                grouped_arms.append(([m], mfn))
        base_default_fn = _bfs_hierarchy(base_record, records_by_name, _concrete_m)
        has_default = base_default_fn is not None and len(ordered_members_all) < len(enum_members)
        has_yield = any(_fn_has_direct_yield(fn) for fn in (*(af for _, af in grouped_arms), *((base_default_fn,) if has_default and base_default_fn else ())))
        helper_by_member: dict[str, str] = {}
        for arm_members, arm_fn in grouped_arms:
            hname = _allocate_unique_name(f"_{method_name.lstrip('_')}_{arm_members[0].lower()}", used_member_names)
            blocks.append(textwrap.indent(f"{_extract_helper_header_source(sig_fn, hname, source_lines)}\n{textwrap.indent(_extract_method_body_source(arm_fn, key_attr=key_attribute, full_source=source, source_lines=source_lines, line_offsets=line_offsets), '    ')}", method_indent))
            for m in arm_members: helper_by_member[m] = hname
        default_helper_name = ''
        if has_default and base_default_fn is not None:
            default_helper_name = _allocate_unique_name(f"_{method_name.lstrip('_')}_default", used_member_names)
            blocks.append(textwrap.indent(f"{_extract_helper_header_source(sig_fn, default_helper_name, source_lines)}\n{textwrap.indent(_extract_method_body_source(base_default_fn, key_attr=key_attribute, full_source=source, source_lines=source_lines, line_offsets=line_offsets), '    ')}", method_indent))
        def _invoke(expr: str) -> list[str]:
            if is_async and has_yield:
                iv = _allocate_unique_name('_item', set(param_names))
                return [f'    async for {iv} in {expr}:', f'        yield {iv}']
            return [f'    yield from {expr}'] if has_yield else [f'    await {expr}'] if is_async and returns_none else [f'    return await {expr}'] if is_async else [f'    {expr}'] if returns_none else [f'    return {expr}']
        body_lines = [f'    """{doc}"""'] if doc is not None else []
        dict_entries = [f'        {enum_ref}.{m}: {enum_ref}.{helper_by_member[m]},' for m in ordered_members_all if m in helper_by_member]
        if len(helper_by_member) == len(enum_members):
            body_lines.extend(_invoke('{\n' + '\n'.join(dict_entries) + f'\n    }}[self]({forward_args})'))
        elif default_helper_name:
            body_lines.extend(_invoke('{\n' + '\n'.join(dict_entries) + f'\n    }}.get(self, {enum_ref}.{default_helper_name})({forward_args})'))
        else:
            hv = _allocate_unique_name('_handler', set(param_names))
            body_lines.extend([f'    {hv} = {{', *dict_entries, '    }.get(self)', f'    if {hv} is None:', '        raise NotImplementedError(f"Unsupported {type(self).__name__}: {self!r}")', *_invoke(f'{hv}({forward_args})')])
        blocks.append(textwrap.indent(f'{header}\n' + '\n'.join(body_lines), method_indent))
    return '\n\n'.join(blocks)

@dataclass(frozen=True, kw_only=True)
class CollapseShadowEnumStrategyOperation(RepositorySourceReprovedOperation):
    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[NominalSourceEdit, ...]:
        source_path = self.required_source_path(snapshot, self.operation_key())
        NeedsInput.fail_if(not (qualname := self.target.qualname) or '.' in qualname, f'collapse-shadow-enum-strategy requires a top-level strategy base class name in {source_path!r}', NeededInput.OPERATION)
        source_parsed = snapshot.parsed_module_for_source_path(source_path)
        source = snapshot.sources_by_file_path[source_path]
        source_lines = source.splitlines(keepends=True)
        line_offsets = _line_offsets(source)
        if (base_record := (classes := _collect_module_classes(source_parsed.module, source_lines)).get(qualname)) is None: raise ValueError(f'class `{qualname}` not found in {source_path!r}')
        if base_record.enclosing_qualname: raise ValueError(f'shadow-enum strategy `{qualname}` must be a top-level class')
        if base_record.cls_node.decorator_list: raise ValueError(f'shadow-enum strategy `{qualname}` has class decorators; refusing auto-collapse')
        for b in base_record.cls_node.bases:
            if _node_dotted_tail(b) not in _ALLOWED_ROOT_BASES: raise ValueError(f'shadow-enum strategy `{qualname}` inherits unsupported base `{ast.unparse(b)}`')
        for kw in base_record.cls_node.keywords:
            if not (kw.arg == 'metaclass' and _node_dotted_tail(kw.value) in _ALLOWED_ROOT_METACLASSES): raise ValueError(f'shadow-enum strategy `{qualname}` has unsupported class keyword `{kw.arg}`')
        hierarchy_names: set[str] = {base_record.simple_name}
        hierarchy_records: list[_ClassRecord] = [base_record]
        changed = True
        while changed:
            changed = False
            for rec in classes.values():
                if not (rec.enclosing_qualname or rec.simple_name in hierarchy_names) and any(_node_dotted_tail(b) in hierarchy_names for b in rec.cls_node.bases):
                    for b in rec.cls_node.bases:
                        if (tail := _node_dotted_tail(b)) not in hierarchy_names and tail not in _ALLOWED_ROOT_BASES: raise ValueError(f'subclass `{rec.owner_qualname}` inherits external base `{ast.unparse(b)}`')
                    if rec.cls_node.decorator_list: raise ValueError(f'subclass `{rec.owner_qualname}` has class decorators; refusing auto-collapse')
                    hierarchy_names.add(rec.simple_name)
                    hierarchy_records.append(rec)
                    changed = True
        if len(hierarchy_records) < 3: raise ValueError(f'`{qualname}` has fewer than 2 same-file subclasses ({len(hierarchy_records) - 1})')
        for other_path in snapshot.source_file_paths:
            if other_path == source_path or not any(name in snapshot.sources_by_file_path[other_path] for name in hierarchy_names): continue
            for other_cls in (n for n in ast.walk(snapshot.parsed_module_for_source_path(other_path).module) if isinstance(n, ast.ClassDef)):
                if any(_node_dotted_tail(b) in hierarchy_names for b in other_cls.bases): raise ValueError(f'subclass `{other_cls.name}` lives in another module {other_path!r}')
        has_subclass = {t for rec in hierarchy_records for b in rec.cls_node.bases if (t := _node_dotted_tail(b)) in hierarchy_names}
        intermediates = tuple(r for r in hierarchy_records if r.simple_name != base_record.simple_name and r.simple_name in has_subclass)
        if len((leaves := tuple(r for r in hierarchy_records if r.simple_name != base_record.simple_name and r.simple_name not in has_subclass))) < 2:
            raise ValueError(f'`{qualname}` has fewer than 2 concrete leaves ({len(leaves)})')
        for rec in hierarchy_records:
            for stmt in rec.cls_node.body:
                if (fn_node := _as_fn(stmt)) is not None:
                    if fn_node.name in _FORBIDDEN_STATE_DUNDERS: raise ValueError(f'`{rec.owner_qualname}` defines stateful method `{fn_node.name}`')
                elif (pair := _single_target_assign_pair(stmt)) is not None and pair[0] == '__slots__' and not (isinstance(pair[1], (ast.Tuple, ast.List)) and not pair[1].elts):
                    raise ValueError(f'`{rec.owner_qualname}` declares non-empty `__slots__`')
        enum_records: dict[str, tuple[_ClassRecord, tuple[str, ...]]] = {}
        enum_lookup_by_ref: dict[str, str] = {}
        for rec in classes.values():
            if not any(_node_dotted_tail(b) in _ENUM_BASE_NAMES for b in rec.cls_node.bases) or len((members := _enum_member_names_ordered(rec.cls_node))) < 2: continue
            enum_records[rec.owner_qualname] = (rec, members)
            enum_lookup_by_ref[rec.owner_qualname] = rec.owner_qualname
            if not rec.enclosing_qualname: enum_lookup_by_ref[rec.simple_name] = rec.owner_qualname
        bindings_by_key: dict[tuple[str, str], list[tuple[_ClassRecord, str]]] = defaultdict(list)
        for leaf in leaves:
            for attr_name, enum_q, member_name in extract_enum_key_bindings_from_class_node(leaf.cls_node, enum_lookup_by_ref):
                if member_name in enum_records[enum_q][1]: bindings_by_key[attr_name, enum_q].append((leaf, member_name))
        matched = next(((k, pairs) for k, pairs in bindings_by_key.items() if len(pairs) == len(leaves) and len({m for _, m in pairs}) == len(leaves) and (len(leaves) == len(enum_records[k[1]][1]) or (len(enum_records[k[1]][1]) >= 3 and len(leaves) == len(enum_records[k[1]][1]) - 1))), None)
        if matched is None: raise ValueError(f'`{qualname}` leaves do not map 1:1 onto a same-file Enum')
        (key_attribute, enum_qualname), matched_leaves = matched
        enum_record, enum_members = enum_records[enum_qualname]
        enum_ref_names = frozenset({enum_record.owner_qualname, enum_record.simple_name})
        if (exported_deleted := sorted(_module_all_exported_names(source_parsed.module) & hierarchy_names)): raise ValueError(f"cannot collapse `{qualname}`: {', '.join(exported_deleted)} exported in `__all__`")
        source_module = source_parsed.module_name
        for deleted_name in sorted(hierarchy_names):
            if (sr := _string_import_refusal_reason(snapshot, source_module, deleted_name)): raise ValueError(sr)
        if (non_direct := _non_direct_import_refusal_reason(snapshot, {source_module: frozenset(hierarchy_names)}, {name: source_path for name in hierarchy_names})): raise ValueError(non_direct)
        aux_map_names: set[str] = set()
        aux_class_map_names: set[str] = set()
        aux_deleted_spans: list[tuple[int, int]] = []
        for stmt in source_parsed.module.body:
            if (det := _is_aux_registry_map_stmt(stmt, base_name=base_record.simple_name, hierarchy_names=frozenset(hierarchy_names), enum_lookup_by_ref=enum_lookup_by_ref, enum_qualname=enum_qualname, enum_members=enum_members)) is not None and (end_lines := end_line_numbers(stmt)):
                (aux_class_map_names if det[1] else aux_map_names).add(det[0])
                aux_deleted_spans.append((statement_start_line(stmt), end_lines[0]))
        if (all_aux := frozenset(aux_map_names | aux_class_map_names)):
            aux_deleted_spans.extend((statement_start_line(s), el[0]) for s in source_parsed.module.body if _is_aux_map_exhaustiveness_guard(s, aux_map_names=all_aux, enum_names=enum_ref_names) and (el := end_line_numbers(s)))
        lookup_methods: dict[str, _LookupMethodSpec] = {'for_enum_member': _LookupMethodSpec(param_name='')} if any(_node_dotted_tail(b) == 'EnumKeyedStrategyMixin' for b in base_record.cls_node.bases) else {}
        base_fns = tuple(fn for s in base_record.cls_node.body if (fn := _as_fn(s)) is not None)
        for fn in base_fns:
            if (det := _detect_lookup_method(fn, base_name=base_record.simple_name, enum_names=enum_ref_names, aux_map_names=frozenset(aux_map_names), aux_class_map_names=frozenset(aux_class_map_names))) is not None: lookup_methods[det[0]] = det[1]
        for fn in base_fns:
            if fn.name not in lookup_methods and (proj := _detect_projected_lookup_method(fn, base_name=base_record.simple_name, known_lookup_names=frozenset(lookup_methods))) is not None: lookup_methods[proj[0]] = proj[1]
        folded_methods_source = _build_folded_methods(base_record=base_record, enum_record=enum_record, key_attribute=key_attribute, intermediate_records=intermediates, leaf_records=tuple(matched_leaves), enum_members=enum_members, lookup_method_names=frozenset(lookup_methods), forbidden_names=frozenset(hierarchy_names) | all_aux, source=source, source_lines=source_lines, line_offsets=line_offsets)
        deleted_spans = tuple(sorted([*((rec.first_line, rec.last_line) for rec in hierarchy_records), *aux_deleted_spans]))
        source_char_edits, _ = _check_and_rewrite_caller_refs(source_parsed.module, file_path=source_path, source=source, line_offsets=line_offsets, base_local_names=frozenset({base_record.simple_name}), deleted_local_names=frozenset(hierarchy_names) | all_aux, aux_map_names=frozenset(aux_map_names), aux_class_map_names=frozenset(aux_class_map_names), lookup_methods=lookup_methods, enum_replacement_name=enum_record.owner_qualname, ignored_line_ranges=deleted_spans)
        other_file_replacements: dict[str, str] = {}
        needles = tuple(hierarchy_names | all_aux)
        for other_path in snapshot.source_file_paths:
            if other_path == source_path or not any(n in (other_source := snapshot.sources_by_file_path[other_path]) for n in needles): continue
            other_parsed = snapshot.parsed_module_for_source_path(other_path)
            other_bindings = _bindings_for_parsed_module(other_parsed.module, other_parsed.module_name, other_parsed.file_path)
            other_offsets = _line_offsets(other_source)
            other_exported = _module_all_exported_names(other_parsed.module)
            base_local, deleted_local, other_aux, other_aux_cls = set(), set(), set(), set()
            import_char_edits: list[_CharSpanEdit] = []
            enum_imported_as: str | None = None
            for stmt in other_parsed.module.body:
                if not isinstance(stmt, ast.ImportFrom) or not _import_from_matches_module(other_bindings, stmt, source_module): continue
                removed: set[str] = set()
                for alias in stmt.names:
                    bound = alias.asname or alias.name
                    if alias.name == enum_record.simple_name and not enum_record.enclosing_qualname: enum_imported_as = bound
                    target_bucket = base_local if alias.name == base_record.simple_name else other_aux if alias.name in aux_map_names else other_aux_cls if alias.name in aux_class_map_names else None
                    if target_bucket is not None:
                        if bound in other_exported: raise ValueError(f'{other_path}:{stmt.lineno}: re-exports `{bound}` in `__all__`')
                        target_bucket.add(bound)
                        deleted_local.add(bound)
                        removed.add(alias.name)
                    elif alias.name in hierarchy_names: raise ValueError(f'{other_path}:{stmt.lineno}: imports deleted strategy symbol `{alias.name}`')
                if removed and (imp_ends := end_line_numbers(stmt)):
                    import_char_edits.append(_CharSpanEdit(other_offsets[statement_start_line(stmt) - 1], other_offsets[imp_ends[0]], _import_from_remaining_line(stmt, frozenset(removed))))
            if not deleted_local: continue
            if enum_record.enclosing_qualname: raise ValueError(f'{other_path}: cross-module caller of nested-Enum strategy `{base_record.simple_name}` (nested Enum `{enum_record.owner_qualname}`)')
            o_edits, needs_enum = _check_and_rewrite_caller_refs(other_parsed.module, file_path=other_path, source=other_source, line_offsets=other_offsets, base_local_names=frozenset(base_local), deleted_local_names=frozenset(deleted_local), aux_map_names=frozenset(other_aux), aux_class_map_names=frozenset(other_aux_cls), lookup_methods=lookup_methods, enum_replacement_name=enum_imported_as or enum_record.simple_name, ignored_line_ranges=())
            if needs_enum and enum_imported_as is None: raise ValueError(f'{other_path}: annotation rewrite needs `{enum_record.simple_name}` imported from `{source_module}`')
            if (all_other_edits := (*import_char_edits, *o_edits)): other_file_replacements[other_path] = _apply_char_edits(other_source, all_other_edits)
        char_edits = [*source_char_edits, _CharSpanEdit(line_offsets[enum_record.last_line], line_offsets[enum_record.last_line], f'\n{folded_methods_source}\n')]
        for start_line, end_line in deleted_spans:
            idx, blanks = end_line, 0
            while idx < len(source_lines) and blanks < 2 and not source_lines[idx].strip():
                idx += 1
                blanks += 1
            char_edits.append(_CharSpanEdit(line_offsets[start_line - 1], line_offsets[idx], ''))
        updated_source = _apply_char_edits(source, char_edits)
        rationale = self.rationale_text(f'Fold shadow-enum strategy `{base_record.owner_qualname}` ({1 + len(intermediates) + len(matched_leaves)} classes) onto Enum `{enum_record.owner_qualname}`.')
        edits: list[NominalSourceEdit] = [SourceSpanEdit.from_replacement_lines(file_path=source_path, start_line=1, end_line=len(source_lines), replacement_lines=tuple(updated_source.splitlines(keepends=True)), rationale=rationale)]
        edits.extend(SourceSpanEdit.from_replacement_lines(file_path=op, start_line=1, end_line=len(snapshot.sources_by_file_path[op].splitlines(keepends=True)), replacement_lines=tuple(uo.splitlines(keepends=True)), rationale=f'Rewrite callers of collapsed shadow-enum strategy `{base_record.owner_qualname}`.') for op, uo in sorted(other_file_replacements.items()))
        return tuple(edits)

def collapse_shadow_enum_strategy_operation(file_path: str, class_name: str, *, rationale: str='') -> CollapseShadowEnumStrategyOperation:
    return CollapseShadowEnumStrategyOperation(target=SourceRewriteTarget(file_path=file_path, qualname=class_name), rationale=rationale)

__all__ = ('CollapseShadowEnumStrategyOperation', 'collapse_shadow_enum_strategy_operation', 'extract_enum_key_bindings_from_class_node')
