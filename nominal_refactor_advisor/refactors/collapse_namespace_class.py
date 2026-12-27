from __future__ import annotations
import ast
import builtins
import re
import textwrap
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from nominal_refactor_advisor.ast_field_decoders import statement_start_line
from nominal_refactor_advisor.ast_tools import ParsedModule
from nominal_refactor_advisor.refactors.dynamic_declaration_lowering import DynamicTargetLoweringOperation
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_source_edits import NominalSourceEdit, SourceSpanEdit
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.refactors.class_overlap import OverlapClass
from nominal_refactor_advisor.refactors.collapse_mixin import (
    _bindings_for_parsed_module,
    _class_line_bounds,
    _non_direct_import_refusal_reason,
    _string_import_refusal_reason,
    _wrap_overlong_single_line,
    _wrap_overlong_span_edits,
)
from nominal_refactor_advisor.refactors.collapse_protocol import _AllExportFinder, _import_from_remaining_line
from nominal_refactor_advisor.refactors.horizontal_collapse import _TextSpanEdit, _coalesce_line_span_edits, _import_from_matches_module
from nominal_refactor_advisor.refactors.sibling_override_block import MethodBindingKind, _DECORATOR_BINDINGS
from nominal_refactor_advisor.registration_facets import _string_constant
from nominal_refactor_advisor.ast_projection import visit_children
from nominal_refactor_advisor.semantic_match import is_load_context, is_store_context, name_id

_BUILTIN_NAMES: frozenset[str] = frozenset(dir(builtins))
_DISALLOWED_METHOD_DECORATORS: frozenset[str] = frozenset({'property', 'cached_property', 'abstractmethod', 'abstractclassmethod', 'abstractstaticmethod'})
_PASSTHROUGH_METHOD_DECORATORS: frozenset[str] = frozenset({'cache', 'lru_cache'})
_CAMEL_BOUNDARY_1 = re.compile('(.)([A-Z][a-z]+)')
_CAMEL_BOUNDARY_2 = re.compile('([a-z0-9])([A-Z])')
_TRAILING_COMMA_RE = re.compile('[ \\t]*,[ \\t]*')
_SOLO_POSONLY_SLASH_RE = re.compile('[ \\t\\r\\n]*/[ \\t]*(?:,[ \\t]*)?\\n?')

def _camel_to_snake(name: str) -> str:
    return f"{('_' if name.startswith('_') else '')}{_CAMEL_BOUNDARY_2.sub('\\1_\\2', _CAMEL_BOUNDARY_1.sub('\\1_\\2', name.lstrip('_'))).lower()}"

def _prefixed_member_name(prefix: str, member_name: str) -> str:
    clean_prefix = prefix.strip('_')
    return f"_{clean_prefix}_{member_name.lstrip('_')}" if member_name.startswith('_') else f'{clean_prefix}_{member_name}'

def _simple_attr(node: ast.AST) -> tuple[str, str] | None:
    return (base, node.attr) if isinstance(node, ast.Attribute) and (base := name_id(node.value)) else None

def _zero_arg_call(node: ast.AST) -> tuple[str, tuple[str, str] | None]:
    if not isinstance(node, ast.Call) or node.args or node.keywords: return ('', None)
    return (callee, None) if (callee := name_id(node.func)) else ('', _simple_attr(node.func))

def _decorator_terminal(dec: ast.expr) -> tuple[str, str]:
    target = dec.func if isinstance(dec, ast.Call) else dec
    if (bare := name_id(target)) is not None: return (bare, bare)
    if isinstance(target, ast.Attribute): return (target.attr, f'{base}.{target.attr}' if (base := name_id(target.value)) else target.attr)
    return ('', '')

def _classvar_info(ann: ast.expr) -> tuple[bool, ast.expr | None]:
    if (bare := name_id(ann)) is not None: return (bare == 'ClassVar', None)
    return (ann.attr == 'ClassVar', None) if isinstance(ann, ast.Attribute) else (True, ann.slice) if isinstance(ann, ast.Subscript) and _decorator_terminal(ann.value)[0] == 'ClassVar' else (False, None)

def top_level_class_defs_by_line(tree: ast.Module) -> dict[int, ast.ClassDef]:
    return {stmt.lineno: stmt for stmt in tree.body if isinstance(stmt, ast.ClassDef)}

@dataclass(frozen=True, slots=True)
class NamespaceMemberSpec:
    name: str
    stmt: ast.stmt
    receiver_param: str = ''
    strip_decorator_lines: tuple[int, ...] = ()
    func_node: ast.FunctionDef | ast.AsyncFunctionDef | None = None
    value_expr: ast.expr | None = None
    ann_node: ast.expr | None = None
    classvar_slice: ast.expr | None = None
@dataclass(frozen=True, slots=True)
class NamespaceClassInspection:
    ok: bool
    reason: str
    is_dataclass: bool
    members: tuple[NamespaceMemberSpec, ...]
    method_count: int
    constant_count: int

def _all_fn_args(args: ast.arguments) -> tuple[ast.arg, ...]:
    return (*args.posonlyargs, *args.args, *args.kwonlyargs, *((args.vararg,) if args.vararg else ()), *((args.kwarg,) if args.kwarg else ()))

def _validate_attr_rewrite(node: ast.Attribute, label: str, own: frozenset[str], replacement: str, span_edits: list[_TextSpanEdit], *, verb: str='reads non-own attribute') -> str:
    if not is_load_context(node.ctx): return f'mutates `{label}.{node.attr}` at line {node.lineno}'
    if node.attr not in own: return f'{verb} `{label}.{node.attr}` at line {node.lineno}'
    if node.end_lineno != node.lineno: return f'multi-line `{label}.{node.attr}` span at line {node.lineno}'
    span_edits.append(_TextSpanEdit.for_node(node, replacement))
    return ''

def _scan_constant_rhs(root: ast.AST, *, class_name: str, own: frozenset[str], name_map: Mapping[str, str]) -> tuple[str, list[_TextSpanEdit]]:
    span_edits: list[_TextSpanEdit] = []
    refusal = ''
    def _visit(node: ast.AST) -> None:
        nonlocal refusal
        if refusal: return
        match node:
            case ast.Attribute() if (name_id(node.value) or '') == class_name:
                if node.attr not in own or not is_load_context(node.ctx): refusal = f'unsupported `{class_name}.{node.attr}` in constant at line {node.lineno}'
                elif node.end_lineno != node.lineno: refusal = f'multi-line `{class_name}.{node.attr}` at line {node.lineno}'
                else: span_edits.append(_TextSpanEdit.for_node(node, name_map[node.attr]))
            case ast.Name():
                if node.id == class_name: refusal = f'uses `{class_name}` as a value in constant at line {node.lineno}'
                elif node.id in own and name_map[node.id] != node.id: span_edits.append(_TextSpanEdit.for_node(node, name_map[node.id]))
            case _: visit_children(node, _visit)
    _visit(root)
    return (refusal, span_edits)

def _scan_method_parts(fn_node: ast.FunctionDef | ast.AsyncFunctionDef, strip_lines: frozenset[int], *, receiver_param: str, class_name: str, own: frozenset[str], name_map: Mapping[str, str]) -> tuple[str, list[_TextSpanEdit]]:
    span_edits: list[_TextSpanEdit] = []
    refusal = ''
    def _visit(node: ast.AST) -> None:
        nonlocal refusal
        if refusal: return
        match node:
            case ast.FunctionDef() | ast.AsyncFunctionDef():
                if receiver_param and receiver_param in {a.arg for a in _all_fn_args(node.args)}:
                    refusal = f'nested function `{node.name}` rebinds `{receiver_param}`'
                    return
                visit_children(node, _visit)
            case ast.Call() if name_id(node.func) == 'super':
                refusal = f'calls `super()` at line {node.lineno}'
            case ast.Attribute():
                base = name_id(node.value) or ''
                if receiver_param and base == receiver_param:
                    refusal = _validate_attr_rewrite(node, receiver_param, own, name_map.get(node.attr, ''), span_edits)
                elif base == class_name:
                    refusal = _validate_attr_rewrite(node, class_name, own, name_map.get(node.attr, ''), span_edits)
                elif _zero_arg_call(node.value)[0] == class_name:
                    refusal = _validate_attr_rewrite(node, f'{class_name}()', own, name_map.get(node.attr, ''), span_edits)
                else: visit_children(node, _visit)
            case ast.Name():
                if receiver_param and node.id == receiver_param: refusal = f'uses `{receiver_param}` as a value at line {node.lineno}'
                elif node.id == class_name: refusal = f'uses `{class_name}` as a runtime value at line {node.lineno}'
            case _: visit_children(node, _visit)
    for dec in fn_node.decorator_list:
        if dec.lineno not in strip_lines: _visit(dec)
    for arg in _all_fn_args(fn_node.args):
        if arg.annotation is not None: _visit(arg.annotation)
    if fn_node.returns is not None: _visit(fn_node.returns)
    for default in (*fn_node.args.defaults, *(d for d in fn_node.args.kw_defaults if d is not None)):
        rhs_ref, rhs_edits = _scan_constant_rhs(default, class_name=class_name, own=own, name_map=name_map)
        if rhs_ref: return (rhs_ref, span_edits)
        span_edits.extend(rhs_edits)
    for item in fn_node.body:
        _visit(item)
        if refusal: break
    return (refusal, span_edits)

def inspect_namespace_class_node(cls_node: ast.ClassDef) -> NamespaceClassInspection:
    if cls_node.keywords: return NamespaceClassInspection(False, 'has class keywords/metaclass', False, (), 0, 0)
    if any((name_id(b) or '') not in {'object', 'ABC'} for b in cls_node.bases):
        return NamespaceClassInspection(False, 'inherits non-marker base class', False, (), 0, 0)
    is_dataclass = False
    for dec in cls_node.decorator_list:
        term, dotted = _decorator_terminal(dec)
        if term == 'dataclass' and dotted in {'dataclass', 'dataclasses.dataclass'}: is_dataclass = True
        else: return NamespaceClassInspection(False, f"has non-dataclass decorator `@{dotted or '?'}`", False, (), 0, 0)
    members: list[NamespaceMemberSpec] = []
    seen_names: set[str] = set()
    method_count = constant_count = 0
    for stmt in cls_node.body:
        match stmt:
            case ast.Pass(): continue
            case ast.Expr(value=val):
                if _string_constant(val) is None: return NamespaceClassInspection(False, f'executes non-docstring statement at line {stmt.lineno}', is_dataclass, (), 0, 0)
            case ast.FunctionDef() | ast.AsyncFunctionDef():
                if stmt.name.startswith('__') and stmt.name.endswith('__'): return NamespaceClassInspection(False, f'declares dunder method `{stmt.name}`', is_dataclass, (), 0, 0)
                if stmt.name in seen_names: return NamespaceClassInspection(False, f'declares `{stmt.name}` more than once', is_dataclass, (), 0, 0)
                seen_names.add(stmt.name)
                method_binding = MethodBindingKind()
                strip_lines: list[int] = []
                for dec in stmt.decorator_list:
                    term, _ = _decorator_terminal(dec)
                    if term in _DISALLOWED_METHOD_DECORATORS: return NamespaceClassInspection(False, f'method `{stmt.name}` uses `@{term}`', is_dataclass, (), 0, 0)
                    if (binding := _DECORATOR_BINDINGS.get(term)) is not None:
                        method_binding = binding
                        strip_lines.extend(range(dec.lineno, (dec.end_lineno or dec.lineno) + 1))
                    elif term not in _PASSTHROUGH_METHOD_DECORATORS:
                        return NamespaceClassInspection(False, f"method `{stmt.name}` uses unsupported decorator `@{term or '?'}`", is_dataclass, (), 0, 0)
                pos_names = tuple(a.arg for a in (*stmt.args.posonlyargs, *stmt.args.args))
                if bool(method_binding.receiver_from_params(('__recv__',))) and not pos_names:
                    return NamespaceClassInspection(False, f'method `{stmt.name}` has no leading receiver parameter', is_dataclass, (), 0, 0)
                method_count += 1
                members.append(NamespaceMemberSpec(name=stmt.name, stmt=stmt, receiver_param=method_binding.receiver_from_params(pos_names), strip_decorator_lines=tuple(strip_lines), func_node=stmt))
            case ast.Assign(targets=targets, value=val):
                if len(targets) != 1 or not (target_name := (name_id(targets[0]) or '')):
                    return NamespaceClassInspection(False, f'unsupported assignment at line {stmt.lineno}', is_dataclass, (), 0, 0)
                if target_name == '__slots__':
                    if not (isinstance(val, (ast.Tuple, ast.List)) and not val.elts): return NamespaceClassInspection(False, 'declares non-empty `__slots__` (instance state)', is_dataclass, (), 0, 0)
                    continue
                if target_name.startswith('__') and target_name.endswith('__'): return NamespaceClassInspection(False, f'declares dunder attribute `{target_name}`', is_dataclass, (), 0, 0)
                if target_name in seen_names: return NamespaceClassInspection(False, f'declares `{target_name}` more than once', is_dataclass, (), 0, 0)
                seen_names.add(target_name)
                constant_count += 1
                members.append(NamespaceMemberSpec(name=target_name, stmt=stmt, value_expr=val))
            case ast.AnnAssign(target=target, annotation=ann, value=val):
                if not (target_name := (name_id(target) or '')): return NamespaceClassInspection(False, f'non-simple annotated target at line {stmt.lineno}', is_dataclass, (), 0, 0)
                if target_name.startswith('__') and target_name.endswith('__'): return NamespaceClassInspection(False, f'declares dunder attribute `{target_name}`', is_dataclass, (), 0, 0)
                is_cv, cv_slice = _classvar_info(ann)
                if is_dataclass and not is_cv: return NamespaceClassInspection(False, f'declares dataclass instance field `{target_name}`', is_dataclass, (), 0, 0)
                if val is None: return NamespaceClassInspection(False, f'declares uninitialized attribute `{target_name}`', is_dataclass, (), 0, 0)
                if target_name in seen_names: return NamespaceClassInspection(False, f'declares `{target_name}` more than once', is_dataclass, (), 0, 0)
                seen_names.add(target_name)
                constant_count += 1
                members.append(NamespaceMemberSpec(name=target_name, stmt=stmt, value_expr=val, ann_node=ann, classvar_slice=cv_slice))
            case _: return NamespaceClassInspection(False, f'unsupported class-body statement at line {stmt.lineno}', is_dataclass, (), 0, 0)
    if method_count == 0: return NamespaceClassInspection(False, 'declares 0 methods (pure constant container)', is_dataclass, (), 0, 0)
    own_names = frozenset(m.name for m in members)
    id_map = {n: n for n in own_names}
    for m in members:
        if m.func_node is not None:
            refusal, _ = _scan_method_parts(m.func_node, frozenset(m.strip_decorator_lines), receiver_param=m.receiver_param, class_name=cls_node.name, own=own_names, name_map=id_map)
        elif m.value_expr is not None:
            refusal, _ = _scan_constant_rhs(m.value_expr, class_name=cls_node.name, own=own_names, name_map=id_map)
        else: refusal = ''
        if refusal: return NamespaceClassInspection(False, f'in `{m.name}`: {refusal}', is_dataclass, (), 0, 0)
    return NamespaceClassInspection(True, '', is_dataclass, tuple(members), method_count, constant_count)

def _module_name_inventory(root: ast.AST, excluded_node_ids: frozenset[int]) -> set[str]:
    names: set[str] = set()
    def _visit(node: ast.AST) -> None:
        if id(node) in excluded_node_ids: return
        match node:
            case ast.Name(): names.add(node.id)
            case ast.FunctionDef() | ast.AsyncFunctionDef():
                names.add(node.name)
                names.update(a.arg for a in _all_fn_args(node.args))
                visit_children(node, _visit)
            case ast.ClassDef():
                names.add(node.name)
                visit_children(node, _visit)
            case ast.Import(): names.update(a.asname or a.name.split('.', 1)[0] for a in node.names)
            case ast.ImportFrom(): names.update(a.asname or a.name for a in node.names)
            case _: visit_children(node, _visit)
    _visit(root)
    return names

def _scan_external_refs(tree: ast.Module, *, local_names: frozenset[str], mod_aliases: frozenset[str], class_name: str, own: frozenset[str], name_map: Mapping[str, str], excluded_node_ids: frozenset[int]) -> tuple[str, list[_TextSpanEdit], set[str]]:
    span_edits: list[_TextSpanEdit] = []
    used_via_local: set[str] = set()
    unsafe_reason = ''
    def _check_str_ann(ann: ast.expr) -> None:
        nonlocal unsafe_reason
        if isinstance(ann, ast.Constant) and (text := _string_constant(ann)) is not None:
            for nm in local_names:
                if re.search(f'\\b{re.escape(nm)}\\b', text):
                    unsafe_reason = f'references `{nm}` inside string annotation at line {ann.lineno}'
                    return
    def _visit(node: ast.AST) -> None:
        nonlocal unsafe_reason
        if id(node) in excluded_node_ids or unsafe_reason: return
        match node:
            case ast.Import() | ast.ImportFrom(): return
            case ast.Assign(targets=[ast.Name(id='__all__')]): return
            case ast.Attribute():
                base_id = name_id(node.value) or ''
                callee_name, callee_attr = _zero_arg_call(node.value)
                if base_id in local_names or callee_name in local_names:
                    label = base_id if base_id in local_names else f'{callee_name}()'
                    if not (unsafe_reason := _validate_attr_rewrite(node, label, own, name_map.get(node.attr, ''), span_edits, verb='accesses non-member')): used_via_local.add(node.attr)
                    return
                mod_pair = callee_attr if callee_attr and callee_attr[0] in mod_aliases and callee_attr[1] == class_name else pair if (pair := _simple_attr(node.value)) and pair[0] in mod_aliases and pair[1] == class_name else None
                if mod_pair is not None:
                    label = f'{mod_pair[0]}.{mod_pair[1]}()' if callee_attr else f'{mod_pair[0]}.{mod_pair[1]}'
                    unsafe_reason = _validate_attr_rewrite(node, label, own, f'{mod_pair[0]}.{name_map.get(node.attr, "")}', span_edits, verb='unsafe')
                    return
                if base_id in mod_aliases and node.attr == class_name:
                    unsafe_reason = f'uses `{base_id}.{class_name}` as a runtime/type value at line {node.lineno}'
                    return
                visit_children(node, _visit)
            case ast.Name() if node.id in local_names:
                unsafe_reason = f'uses `{node.id}` as a runtime/type value or standalone instantiation at line {node.lineno}'
            case ast.AnnAssign():
                _check_str_ann(node.annotation)
                visit_children(node, _visit)
            case ast.arg():
                if node.annotation is not None: _check_str_ann(node.annotation)
                visit_children(node, _visit)
            case _: visit_children(node, _visit)
    _visit(tree)
    return (unsafe_reason, span_edits, used_via_local)

def _method_local_names(fn_node: ast.FunctionDef | ast.AsyncFunctionDef, receiver_param: str) -> set[str]:
    names: set[str] = {a.arg for idx, a in enumerate(_all_fn_args(fn_node.args)) if not (receiver_param and idx == 0 and a.arg == receiver_param)}
    for node in ast.walk(ast.Module(body=fn_node.body, type_ignores=[])):
        match node:
            case ast.Name(id=ident, ctx=ctx) if is_store_context(ctx): names.add(ident)
            case ast.FunctionDef() | ast.AsyncFunctionDef():
                names.add(node.name)
                names.update(a.arg for a in _all_fn_args(node.args))
            case ast.ClassDef(): names.add(node.name)
            case ast.ExceptHandler(name=nm) if nm: names.add(nm)
    return names

def _apply_line_spans(src_lines: Sequence[str], start_ln: int, end_ln: int, strip_set: frozenset[int], by_line: Mapping[int, list[_TextSpanEdit]]) -> list[str]:
    out: list[str] = []
    for ln in range(start_ln, end_ln + 1):
        if ln in strip_set: continue
        text = src_lines[ln - 1]
        for item in sorted(by_line.get(ln, ()), key=lambda x: (x.col_offset, x.end_col_offset), reverse=True):
            text = f'{text[:item.col_offset]}{item.replacement}{text[item.end_col_offset:]}'
        out.append(text)
    return out

def _rewrite_import_from_replacing_class(imp_from: ast.ImportFrom, *, class_name: str, replacement_names: Sequence[str]) -> str:
    remaining_aliases: list[str] = []
    existing_local: set[str] = set()
    for alias in imp_from.names:
        if alias.name == class_name: continue
        remaining_aliases.append(f'{alias.name} as {alias.asname}' if alias.asname else alias.name)
        existing_local.add(alias.asname or alias.name)
    for name in sorted(dict.fromkeys(replacement_names)):
        if name not in existing_local:
            remaining_aliases.append(name)
            existing_local.add(name)
    if not remaining_aliases: return ''
    mod_part = f"{'.' * imp_from.level}{imp_from.module or ''}"
    return single if len((single := f"from {mod_part} import {', '.join(remaining_aliases)}\n")) <= 98 else f"from {mod_part} import (\n{''.join(f'    {item},\n' for item in remaining_aliases)})\n"

def _module_uses_name_outside_lines(tree: ast.Module, name: str, skip_lines: frozenset[int]) -> bool:
    found = False
    def _visit(node: ast.AST) -> None:
        nonlocal found
        if found or isinstance(node, (ast.Import, ast.ImportFrom)): return
        if isinstance(node, ast.Name) and node.lineno not in skip_lines and node.id == name: found = True
        else: visit_children(node, _visit)
    _visit(tree)
    return found

@dataclass(frozen=True, slots=True)
class ModuleNamespaceBindings:
    local_names: frozenset[str]
    module_aliases: frozenset[str]
    matching_imports: tuple[ast.ImportFrom, ...]
    refusal: str = ''

def collect_module_namespace_class_bindings(tree: ast.Module, *, module_name: str, file_path: str, source_module: str, class_name: str) -> ModuleNamespaceBindings:
    bindings = _bindings_for_parsed_module(tree, module_name, file_path)
    bindings.collect_module(tree)
    top_ids = frozenset(id(imp) for imp in bindings.import_nodes)
    local_names: set[str] = set()
    mod_aliases: set[str] = set()
    matching_imports: list[ast.ImportFrom] = []
    for imp in bindings.import_nodes:
        if isinstance(imp, ast.ImportFrom):
            if _import_from_matches_module(bindings, imp, source_module):
                for alias in imp.names:
                    if alias.name.startswith('*'): return ModuleNamespaceBindings(frozenset(), frozenset(), (), f'wildcard import from `{source_module}` in `{file_path}`')
                    if alias.name == class_name:
                        local_names.add(alias.asname or alias.name)
                        matching_imports.append(imp)
        elif isinstance(imp, ast.Import):
            for alias in imp.names:
                if alias.name == source_module or alias.name.endswith(f'.{source_module}'):
                    if alias.asname: mod_aliases.add(alias.asname)
                    elif '.' not in alias.name: mod_aliases.add(alias.name)
                    else: return ModuleNamespaceBindings(frozenset(), frozenset(), (), f'dotted module import `import {alias.name}` in `{file_path}` cannot be safely rewritten for `{class_name}`')
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and id(node) not in top_ids and _import_from_matches_module(bindings, node, source_module) and any(a.name == class_name or a.name.startswith('*') for a in node.names):
            return ModuleNamespaceBindings(frozenset(), frozenset(), (), f'local import of `{class_name}` from `{source_module}` at `{file_path}:{node.lineno}`')
    if local_names and (reexported := sorted(local_names & frozenset(_AllExportFinder.in_module(tree).all_names))):
        return ModuleNamespaceBindings(frozenset(), frozenset(), (), f'caller `{file_path}` re-exports `{reexported[0]}` in `__all__`')
    return ModuleNamespaceBindings(frozenset(local_names), frozenset(mod_aliases), tuple(matching_imports))

@dataclass(frozen=True, kw_only=True)
class CollapseNamespaceClassOperation(DynamicTargetLoweringOperation):
    prefix: str | None = None
    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[NominalSourceEdit, ...]:
        source_path = self.required_source_path(snapshot, self.operation_key())
        NeedsInput.fail_if(not (qualname := self.target.qualname) or '.' in qualname, 'collapse-namespace-class requires a top-level class name', NeededInput.OPERATION)
        cls_obj = OverlapClass.require(snapshot, self.target)
        cls_node = cls_obj.node
        parsed_source = snapshot.parsed_module_for_source_path(source_path)
        source_module = parsed_source.module_name
        if (descendants := snapshot.compact_class_index.descendant_symbols(cls_obj.facts.symbol)):
            raise NeedsInput(f"`{qualname}` has {len(descendants)} subclass(es) ({', '.join(sorted(descendants)[:3])}); not a namespace bag.", NeededInput.PROOF)
        if not (inspection := inspect_namespace_class_node(cls_node)).ok: raise NeedsInput(f'`{qualname}` is not a stateless namespace class: {inspection.reason}.', NeededInput.PROOF)
        NeedsInput.fail_if((non_direct := _non_direct_import_refusal_reason(snapshot, {source_module: frozenset({qualname})}, {qualname: source_path})), non_direct, NeededInput.PROOF)
        NeedsInput.fail_if((string_imp := _string_import_refusal_reason(snapshot, source_module, qualname)), string_imp, NeededInput.PROOF)
        own_names = frozenset(m.name for m in inspection.members)
        cls_start_line, cls_end_line = _class_line_bounds(cls_node)
        source_leaf = source_module.rsplit('.', 1)[-1]
        referencing_modules: list[tuple[ParsedModule, frozenset[str], frozenset[str], tuple[ast.ImportFrom, ...]]] = [(parsed_source, frozenset({qualname}), frozenset(), ())]
        for mod in snapshot.parsed_modules:
            if mod.file_path == source_path or (qualname not in (src := mod.source) and source_leaf not in src and 'import *' not in src): continue
            if (mb := collect_module_namespace_class_bindings(mod.module, module_name=mod.module_name, file_path=mod.file_path, source_module=source_module, class_name=qualname)).refusal:
                raise NeedsInput(f'{mb.refusal}.', NeededInput.PROOF)
            if mb.local_names or mb.module_aliases: referencing_modules.append((mod, mb.local_names, mb.module_aliases, mb.matching_imports))
        blocked_names: set[str] = set(_BUILTIN_NAMES) | (_module_name_inventory(parsed_source.module, frozenset({id(cls_node)})) - {qualname})
        for member in inspection.members:
            if member.func_node is not None: blocked_names.update(_method_local_names(member.func_node, member.receiver_param))
        id_map = {n: n for n in own_names}
        for mod, local_set, mod_alias_set, _ in referencing_modules:
            unsafe, _, used_local = _scan_external_refs(mod.module, local_names=local_set, mod_aliases=mod_alias_set, class_name=qualname, own=own_names, name_map=id_map, excluded_node_ids=frozenset({id(cls_node)}) if mod.file_path == source_path else frozenset())
            if unsafe: raise NeedsInput(f'cannot collapse `{qualname}`: `{mod.file_path}` {unsafe}.', NeededInput.PROOF)
            if mod.file_path != source_path and used_local: blocked_names.update(_module_name_inventory(mod.module, frozenset()) - local_set)
        auto_prefix = (self.prefix or _camel_to_snake(qualname)).strip('_')
        name_map: dict[str, str] = {}
        assigned_targets: set[str] = set()
        for member in inspection.members:
            candidate = _prefixed_member_name(auto_prefix, member.name) if self.prefix or member.name in blocked_names or member.name in assigned_targets else member.name
            NeedsInput.fail_if(candidate in blocked_names or candidate in assigned_targets, f'cannot collapse `{qualname}`: target top-level name `{candidate}` collides with an existing binding.', NeededInput.PROOF)
            name_map[member.name] = candidate
            assigned_targets.add(candidate)
        src_text = parsed_source.source
        src_lines = src_text.splitlines(keepends=True)
        line_offsets = [0]
        for line in src_lines: line_offsets.append(line_offsets[-1] + len(line))
        rendered_blocks: list[str] = []
        for member in inspection.members:
            new_name = name_map[member.name]
            start_line, end_line = statement_start_line(member.stmt), member.stmt.end_lineno or statement_start_line(member.stmt)
            strip_set = frozenset(member.strip_decorator_lines)
            if (fn_node := member.func_node) is not None:
                refusal, span_edits = _scan_method_parts(fn_node, strip_set, receiver_param=member.receiver_param, class_name=qualname, own=own_names, name_map=name_map)
                NeedsInput.fail_if(refusal, f'cannot un-nest `{member.name}`: {refusal}', NeededInput.PROOF)
            else:
                refusal, span_edits = _scan_constant_rhs(member.value_expr, class_name=qualname, own=own_names, name_map=name_map) if member.value_expr is not None else ('', [])
                NeedsInput.fail_if(refusal, f'cannot un-nest constant `{member.name}`: {refusal}', NeededInput.PROOF)
                if member.classvar_slice is not None and (ann := member.ann_node) is not None and ann.end_lineno == ann.lineno and ann.end_col_offset and (slice_src := ast.get_source_segment(src_text, member.classvar_slice)):
                    span_edits.append(_TextSpanEdit.for_node(ann, slice_src))
            by_line: dict[int, list[_TextSpanEdit]] = defaultdict(list)
            for edit in span_edits: by_line[edit.lineno].append(edit)
            if fn_node is not None and member.receiver_param:
                def_line = fn_node.lineno
                prefix_lines = _apply_line_spans(src_lines, start_line, def_line - 1, strip_set, by_line)
                def_block = ''.join(src_lines[def_line - 1:end_line])
                def_start_off = line_offsets[def_line - 1]
                posonly = fn_node.args.posonlyargs
                first_arg = (*posonly, *fn_node.args.args)[0]
                if (a_end_ln := first_arg.end_lineno) is None or (a_end_col := first_arg.end_col_offset) is None:
                    raise NeedsInput(f'cannot locate parameter span for `{fn_node.name}` receiver `{first_arg.arg}`', NeededInput.PROOF)
                rel_start = line_offsets[first_arg.lineno - 1] + first_arg.col_offset - def_start_off
                cursor = line_offsets[a_end_ln - 1] + a_end_col - def_start_off
                if (cm := _TRAILING_COMMA_RE.match(def_block, cursor)) is not None:
                    cursor = cm.end()
                    if (nl := def_block.rfind('\n', 0, rel_start)) != -1 and not def_block[nl + 1:rel_start].strip() and def_block.startswith('\n', cursor):
                        rel_start, cursor = nl + 1, cursor + 1
                if len(posonly) == 1 and (sm := _SOLO_POSONLY_SLASH_RE.match(def_block, cursor)) is not None: cursor = sm.end()
                char_edits = [(rel_start, cursor, ''), *((line_offsets[e.lineno - 1] + e.col_offset - def_start_off, line_offsets[e.lineno - 1] + e.end_col_offset - def_start_off, e.replacement) for e in span_edits if def_line <= e.lineno <= end_line)]
                for rs, re_off, repl in sorted(char_edits, key=lambda x: (x[0], x[1]), reverse=True): def_block = f'{def_block[:rs]}{repl}{def_block[re_off:]}'
                raw_block = ''.join(prefix_lines) + def_block
            else:
                raw_block = ''.join(_apply_line_spans(src_lines, start_line, end_line, strip_set, by_line))
            dedented = textwrap.dedent(raw_block)
            if new_name != member.name:
                dedented = re.sub(f'^((?:async\\s+)?def\\s+){re.escape(member.name)}(\\s*\\()', f'\\g<1>{new_name}\\g<2>', dedented, count=1, flags=re.MULTILINE) if fn_node is not None else re.sub(f'^({re.escape(member.name)})(\\s*[:=])', f'{new_name}\\g<2>', dedented, count=1, flags=re.MULTILINE)
            if dedented and not dedented.endswith('\n'): dedented += '\n'
            wrapped_dedented = ''.join(_wrap_overlong_single_line(ln) for ln in dedented.splitlines(keepends=True))
            try:
                ast.parse(wrapped_dedented)
                dedented = wrapped_dedented
            except SyntaxError:
                try: ast.parse(dedented)
                except SyntaxError as exc: raise NeedsInput(f'un-nested `{member.name}` failed syntax check: {exc}', NeededInput.PROOF) from exc
            rendered_blocks.append(dedented.rstrip('\n') + '\n')
        unnested_text = '\n\n'.join(b.rstrip('\n') for b in rendered_blocks) + '\n'
        rationale = self.rationale or f'Collapse stateless namespace class `{qualname}` into module-level functions.'
        class_skip_lines = frozenset(range(cls_start_line, cls_end_line + 1))
        edits: list[SourceSpanEdit] = [
            SourceSpanEdit.from_replacement_lines(
                file_path=source_path,
                start_line=cls_start_line,
                end_line=cls_end_line,
                replacement_lines=tuple(unnested_text.splitlines(keepends=True)),
                rationale=rationale,
            )
        ]
        _, src_spans, _ = _scan_external_refs(parsed_source.module, local_names=frozenset({qualname}), mod_aliases=frozenset(), class_name=qualname, own=own_names, name_map=name_map, excluded_node_ids=frozenset({id(cls_node)}))
        edits.extend(_coalesce_line_span_edits(source_path, src_text, src_spans, class_skip_lines, rationale))
        public_new_names = tuple(name_map[m.name] for m in inspection.members if not name_map[m.name].startswith('_'))
        all_finder = _AllExportFinder.in_module(parsed_source.module)
        if (all_node := all_finder._all_node) is not None and qualname in all_finder.all_names:
            dedup_exports = tuple(dict.fromkeys(item for entry in all_finder.all_names for item in (public_new_names if entry == qualname else (entry,))))
            repl_all: tuple[str, ...] = () if not dedup_exports else (line,) if len((line := f"__all__ = [{', '.join(repr(i) for i in dedup_exports)}]\n")) <= 98 else (f"__all__ = [\n{''.join(f'    {i!r},\n' for i in dedup_exports)}]\n",)
            edits.append(SourceSpanEdit.from_replacement_lines(file_path=source_path, start_line=all_node.lineno, end_line=all_node.end_lineno or all_node.lineno, replacement_lines=repl_all, rationale=rationale))
        source_bindings = _bindings_for_parsed_module(parsed_source, source_module, source_path)
        source_bindings.collect_module(parsed_source.module)
        prune_set = frozenset([*(['dataclass'] if inspection.is_dataclass and not _module_uses_name_outside_lines(parsed_source.module, 'dataclass', class_skip_lines) else []), *(['ABC'] if any((name_id(b) or '') == 'ABC' for b in cls_node.bases) and not _module_uses_name_outside_lines(parsed_source.module, 'ABC', class_skip_lines) else []), *(['ClassVar'] if any(m.classvar_slice for m in inspection.members) and not _module_uses_name_outside_lines(parsed_source.module, 'ClassVar', class_skip_lines) else [])])
        if prune_set:
            for imp in source_bindings.import_nodes:
                if isinstance(imp, ast.ImportFrom) and (drop_here := frozenset(a.name for a in imp.names if a.name in prune_set and not a.asname)):
                    rem = _import_from_remaining_line(imp, drop_here)
                    edits.append(SourceSpanEdit.from_replacement_lines(file_path=source_path, start_line=imp.lineno, end_line=imp.end_lineno or imp.lineno, replacement_lines=(rem,) if rem else (), rationale=rationale))
        for mod, local_set, mod_alias_set, matching_imports in referencing_modules[1:]:
            unsafe, mod_spans, used_local = _scan_external_refs(mod.module, local_names=local_set, mod_aliases=mod_alias_set, class_name=qualname, own=own_names, name_map=name_map, excluded_node_ids=frozenset())
            if unsafe: raise NeedsInput(f'cannot collapse `{qualname}`: `{mod.file_path}` {unsafe}.', NeededInput.PROOF)
            import_skip_lines: set[int] = set()
            needed_targets = tuple(sorted(name_map[m] for m in used_local))
            for idx, imp_from in enumerate(matching_imports):
                s_ln, e_ln = imp_from.lineno, imp_from.end_lineno or imp_from.lineno
                import_skip_lines.update(range(s_ln, e_ln + 1))
                repl = _rewrite_import_from_replacing_class(imp_from, class_name=qualname, replacement_names=needed_targets if idx == 0 else ())
                edits.append(SourceSpanEdit.from_replacement_lines(file_path=mod.file_path, start_line=s_ln, end_line=e_ln, replacement_lines=tuple(repl.splitlines(keepends=True)) if repl else (), rationale=rationale))
            edits.extend(_wrap_overlong_span_edits(_coalesce_line_span_edits(mod.file_path, mod.source, mod_spans, frozenset(import_skip_lines), rationale)))
        return _wrap_overlong_span_edits(edits)

def namespace_class_refs_are_safe(tree: ast.Module, source: str, *, class_name: str, local_names: frozenset[str], module_aliases: frozenset[str], own_member_names: frozenset[str], excluded_node_ids: frozenset[int]=frozenset()) -> bool:
    return not _scan_external_refs(tree, local_names=local_names, mod_aliases=module_aliases, class_name=class_name, own=own_member_names, name_map={n: n for n in own_member_names}, excluded_node_ids=excluded_node_ids)[0]

__all__ = ('CollapseNamespaceClassOperation', 'ModuleNamespaceBindings', 'NamespaceClassInspection', 'NamespaceMemberSpec', 'collect_module_namespace_class_bindings', 'inspect_namespace_class_node', 'namespace_class_refs_are_safe', 'top_level_class_defs_by_line')
