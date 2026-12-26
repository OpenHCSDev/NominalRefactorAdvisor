from __future__ import annotations
def _dq(text: str) -> str:
    return '"' + text.replace('\\', '\\\\').replace('"', '\\"') + '"'
from nominal_refactor_advisor.ast_projection import iter_ast_preorder, StatementValues, single_name_targets
import ast
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property
from typing import cast
from nominal_refactor_advisor.ast_tools import ParsedModule
from nominal_refactor_advisor.collection_algebra import sorted_tuple
from nominal_refactor_advisor.export_tools import PYTHON_PUBLIC_EXPORT_ASSIGNMENT
from nominal_refactor_advisor.lexical_bindings import LEXICAL_SCOPE_BINDING_AUTHORITY
from nominal_refactor_advisor.resident_store import SingletonValue
from nominal_refactor_advisor.descriptor_algebra import AliasProperty
from nominal_refactor_advisor.taxonomy import AttributedStrEnum
from functools import partial

class CompactPublicNameExposure(AttributedStrEnum):
    PUBLIC = ('public', True)
    PRIVATE = ('private', False)
    UNRESOLVED = ('unresolved', True)
    _blocks_closed_boundary: bool
    blocks_closed_boundary = AliasProperty('_blocks_closed_boundary')
    @property
    def proves_public_exposure(self) -> bool: return self is type(self).PUBLIC
    @property
    def introduces_uncertainty(self) -> bool: return self is type(self).UNRESOLVED

@dataclass(frozen=True, kw_only=True)
class CompactModulePublicExportContract(ABC):
    _fn_exposure_for: object = None
    _fn_blocked_relocations: object = None
    def exposure_for(self, name: str) -> CompactPublicNameExposure: return self._fn_exposure_for(name)
    def blocked_relocations(self, moved_names: tuple[str, ...]) -> tuple[str, ...]: return self._fn_blocked_relocations(moved_names)
@dataclass(frozen=True, slots=True)
class CompactImplicitPublicExportContract(CompactModulePublicExportContract, SingletonValue):
    def exposure_for(self, name): return CompactPublicNameExposure.PRIVATE if name.startswith('_') else CompactPublicNameExposure.PUBLIC
    def blocked_relocations(self, moved_names): return ()
@dataclass(frozen=True)
class CompactExplicitPublicExportContract(CompactModulePublicExportContract):
    exported_names: tuple[str, ...]
    @classmethod
    def from_declaration(cls, declaration): return None if (names := declaration.exported_names) is None else cls(names)
    def exposure_for(self, name): return CompactPublicNameExposure.PUBLIC if name in self.exported_names else CompactPublicNameExposure.PRIVATE
    def blocked_relocations(self, moved_names): return () if '__all__' in moved_names and frozenset(self.exported_names) <= frozenset(moved_names) else tuple((name for name in moved_names if name in self.exported_names))
def _unresolved_export_exposure(name: str) -> CompactPublicNameExposure: return CompactPublicNameExposure.UNRESOLVED
def _unresolved_blocked_relocations(moved_names: tuple[str, ...]) -> tuple[str, ...]: return moved_names
CompactUnresolvedPublicExportContract = partial(CompactModulePublicExportContract, _fn_exposure_for=_unresolved_export_exposure, _fn_blocked_relocations=_unresolved_blocked_relocations)

def _module_scope_name_reference_collector_fn(_target: ast.AST, name: str) -> list[ast.Name]:
    references: list[ast.Name] = []
    stack: list[ast.AST] = [_target]
    while stack:
        match (cur := stack.pop()):
            case ast.FunctionDef() | ast.AsyncFunctionDef() | ast.ClassDef() | ast.Lambda(): continue
            case ast.Name(id=ident) if ident == name: references.append(cur)
        if (children := list(ast.iter_child_nodes(cur))): stack.extend(reversed(children))
    return references

@dataclass(frozen=True)
class PublicExportNameReference:
    literal: ast.Constant
    @property
    def name(self) -> str: return cast(str, self.literal.value)
    def __post_init__(self) -> None:
        if not isinstance(self.literal.value, str): raise ValueError('Public export reference must contain a string')
    def renamed_source(self, literal_source: str, new_name: str) -> str:
        if literal_source.count(self.name) != 1: raise ValueError('Public export reference cannot be reconstructed')
        return literal_source.replace(self.name, new_name, 1)
def _collect_public_names_bindings(module: ast.Module) -> tuple[set[str], set[str], dict[str, int], dict[str, str]]:
    direct_helpers: set[str] = set()
    module_helpers: set[str] = set()
    binding_counts: dict[str, int] = {}
    direct_objs: dict[str, str] = {}
    simple_aliases: dict[str, str] = {}
    for stmt in module.body:
        for bn in LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names((stmt,)): binding_counts[bn] = binding_counts.get(bn, 0) + 1
        match stmt:
            case ast.FunctionDef() | ast.AsyncFunctionDef() | ast.ClassDef(): direct_objs[stmt.name] = stmt.name
            case ast.Import(): module_helpers.update(a.asname or a.name for a in stmt.names if a.name == 'python_introspect')
            case ast.ImportFrom():
                is_intro = stmt.module == 'python_introspect' and stmt.level == 0
                for a in stmt.names:
                    bound = a.asname or a.name
                    if is_intro and a.name == 'public_names_from_objects': direct_helpers.add(bound)
                    elif bound == a.name and a.name != '*': direct_objs[a.name] = a.name
            case ast.Assign():
                if len((tgts := single_name_targets(stmt))) == 1 and isinstance(stmt.value, ast.Name): simple_aliases[tgts[0].id] = stmt.value.id
            case ast.AnnAssign():
                if len((tgts := single_name_targets(stmt))) == 1 and isinstance(stmt.value, ast.Name): simple_aliases[tgts[0].id] = stmt.value.id
    obj_map: dict[str, str] = {n: r for n, r in direct_objs.items() if binding_counts.get(n) == 1}
    for alias in simple_aliases:
        if binding_counts.get(alias) != 1: continue
        cur, seen = alias, set()
        while cur in simple_aliases and cur not in seen and binding_counts.get(cur) == 1:
            seen.add(cur); cur = simple_aliases[cur]
        if cur in obj_map: obj_map[alias] = obj_map[cur]
    return (direct_helpers, module_helpers, binding_counts, obj_map)

def _string_constant_ref(expr: ast.expr) -> PublicExportNameReference | None:
    return PublicExportNameReference(expr) if isinstance(expr, ast.Constant) and isinstance(expr.value, str) else None

def _decode_string_sequence(node: ast.AST) -> tuple[bool, list[PublicExportNameReference]] | None:
    if not isinstance(node, (ast.List, ast.Tuple)): return None
    refs: list[PublicExportNameReference] = []
    for elt in node.elts:
        if (ref := _string_constant_ref(elt)) is None: return None
        refs.append(ref)
    return (isinstance(node, ast.Tuple), refs)

def _resolve_public_names_from_objects_call(module: ast.Module, value: ast.expr) -> tuple[tuple[str, ...], tuple[PublicExportNameReference, ...]] | None:
    if not isinstance(value, ast.Call): return None
    direct_helpers, module_helpers, counts, obj_map = _collect_public_names_bindings(module)
    match value.func:
        case ast.Name(id=nid) if nid in direct_helpers and counts.get(nid) == 1: pass
        case ast.Attribute(value=ast.Name(id=mid), attr='public_names_from_objects') if mid in module_helpers and counts.get(mid) == 1: pass
        case _: return None
    exported: list[str] = []
    literal_refs: list[PublicExportNameReference] = []
    for arg in value.args:
        if (ref := _string_constant_ref(arg)) is not None:
            exported.append(ref.name); literal_refs.append(ref)
        elif isinstance(arg, ast.Name) and (resolved := obj_map.get(arg.id)) is not None:
            exported.append(resolved)
        else: return None
    for kw in value.keywords:
        if kw.arg != 'extra_names' or (seq := _decode_string_sequence(kw.value)) is None: return None
        for ref in seq[1]:
            exported.append(ref.name); literal_refs.append(ref)
    return (sorted_tuple(exported), tuple(literal_refs))

def format_export_string_sequence(names: tuple[str, ...], *, is_tuple: bool, multiline: bool, indent: str='', double_quotes: bool=False) -> str:
    open_ch, close_ch = ('(', ')') if is_tuple else ('[', ']')
    if not names: return f'{open_ch}{close_ch}'
    render_name = _dq if double_quotes else repr
    if multiline:
        item_indent = f'{indent}    '
        return f"{open_ch}\n{'\n'.join((f'{item_indent}{render_name(name)},' for name in names))}\n{indent}{close_ch}"
    return f'({render_name(names[0])},)' if is_tuple and len(names) == 1 else f"{open_ch}{', '.join((render_name(name) for name in names))}{close_ch}"

def _pruned_export_value_renderer(module: ast.Module, removed_names: frozenset[str], statement: ast.Assign | ast.AnnAssign, value: ast.expr, *, multiline: bool) -> tuple[str, frozenset[str]] | None:
    prefix = f'{PYTHON_PUBLIC_EXPORT_ASSIGNMENT}: {ast.unparse(statement.annotation)} = ' if isinstance(statement, ast.AnnAssign) else f'{PYTHON_PUBLIC_EXPORT_ASSIGNMENT} = '
    if (seq := _decode_string_sequence(value)) is not None:
        return (f'{prefix}{format_export_string_sequence(tuple(ref.name for ref in seq[1] if ref.name not in removed_names), is_tuple=seq[0], multiline=multiline)}', frozenset())
    if not isinstance(value, ast.Call): return None
    _, _, _, obj_map = _collect_public_names_bindings(module)
    kept_args: list[str] = []
    pruned_ids: set[str] = set()
    for arg in value.args:
        if isinstance(arg, ast.Name) and (obj_map.get(arg.id, arg.id) in removed_names or arg.id in removed_names): pruned_ids.add(arg.id)
        elif (ref := _string_constant_ref(arg)) is not None and ref.name in removed_names: continue
        else: kept_args.append(ast.unparse(arg))
    kept_extra: list[str] = []
    has_extra_kw, extra_is_tuple = False, True
    for kw in value.keywords:
        if kw.arg != 'extra_names' or (kw_seq := _decode_string_sequence(kw.value)) is None: return None
        has_extra_kw, extra_is_tuple = True, kw_seq[0]
        kept_extra.extend(ref.name for ref in kw_seq[1] if ref.name not in removed_names)
    if not kept_args and not kept_extra: return (f'{prefix}[]', frozenset(pruned_ids))
    callee_src = ast.unparse(value.func)
    items = [*kept_args, *([f"extra_names={format_export_string_sequence(tuple(kept_extra), is_tuple=extra_is_tuple, multiline=False)}"] if has_extra_kw and kept_extra else [])]
    return (f'{prefix}{(f"{callee_src}(\n{'\n'.join(f'    {item},' for item in items)}\n)" if multiline else f"{callee_src}({', '.join(items)})")}', frozenset(pruned_ids))

@dataclass(frozen=True)
class ModulePublicExportSourceAuthority:
    statement: ast.Assign | ast.AnnAssign
    target: ast.Name
    value: ast.expr
    _call_exported_names: tuple[str, ...] | None = None
    _call_literal_references: tuple[PublicExportNameReference, ...] | None = None
    def pruned_assignment_source(self, module: ast.Module, removed_names: frozenset[str]) -> tuple[str, frozenset[str]] | None:
        return None if self.exported_names is None else _pruned_export_value_renderer(module, removed_names, self.statement, self.value, multiline=self.statement.end_lineno is not None and self.statement.end_lineno > self.statement.lineno)
    @cached_property
    def literal_references(self) -> tuple[PublicExportNameReference, ...] | None:
        if self._call_literal_references is not None: return self._call_literal_references
        if not isinstance(self.value, ast.List | ast.Tuple): return None
        references = []
        for element in self.value.elts:
            if not isinstance(element, ast.Constant): return None
            try: references.append(PublicExportNameReference(element))
            except ValueError: return None
        return tuple(references)
    @cached_property
    def exported_names(self) -> tuple[str, ...] | None: return self._call_exported_names if self._call_exported_names is not None else None if (references := self.literal_references) is None else sorted_tuple({reference.name for reference in references})
    @staticmethod
    def export_targets(statement: ast.Assign | ast.AnnAssign) -> tuple[ast.Name, ...]: return tuple((target for target in single_name_targets(statement) if target.id == PYTHON_PUBLIC_EXPORT_ASSIGNMENT))
    @classmethod
    def from_module(cls, module: ast.Module) -> ModulePublicExportSourceAuthority | None:
        if len((declarations := tuple((cls(statement, target, supplied.value) for (target, statement), supplied in StatementValues.keyed((((target, statement), statement) for statement in module.body if isinstance(statement, ast.Assign | ast.AnnAssign) for target in cls.export_targets(statement))).supplied)))) != 1 or tuple(_module_scope_name_reference_collector_fn(module, PYTHON_PUBLIC_EXPORT_ASSIGNMENT)) != ((declaration := declarations[0]).target,):
            return None
        if (resolved_call := _resolve_public_names_from_objects_call(module, declaration.value)) is None: return declaration
        call_exported_names, call_literal_refs = resolved_call
        return cls(statement=declaration.statement, target=declaration.target, value=declaration.value, _call_exported_names=call_exported_names, _call_literal_references=call_literal_refs)
    def name_references(self, name: str) -> tuple[PublicExportNameReference, ...]: return () if (references := self.literal_references) is None else tuple((reference for reference in references if reference.name == name))

def module_public_export_contract(parsed_module: ParsedModule) -> CompactModulePublicExportContract:
    return CompactImplicitPublicExportContract() if PYTHON_PUBLIC_EXPORT_ASSIGNMENT not in LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names((module := parsed_module.module).body) else CompactUnresolvedPublicExportContract() if (declaration := ModulePublicExportSourceAuthority.from_module(module)) is None else CompactExplicitPublicExportContract.from_declaration(declaration) or CompactUnresolvedPublicExportContract()
@dataclass(frozen=True)
class LazyExportTableEntry:
    value_node: ast.expr
    names: tuple[str, ...]
    is_tuple: bool

def _lazy_export_entry_removal_offsets(source: str, key_start: int, val_end: int) -> tuple[int, int]:
    if not source[(line_start := (source.rfind('\n', 0, key_start) + 1)):key_start].strip():
        nl = source.find('\n', val_end)
        if not (after_comma := (stripped_tail[1:] if (stripped_tail := (source[val_end:] if nl == -1 else source[val_end:nl]).lstrip()).startswith(',') else stripped_tail)).strip() or after_comma.lstrip().startswith('#'):
            return (line_start, len(source) if nl == -1 else nl + 1)
    idx = val_end
    while idx < len(source) and source[idx] in ' \t':
        idx += 1
    if idx < len(source) and source[idx] == ',':
        idx += 1
        while idx < len(source) and source[idx] in ' \t':
            idx += 1
        return (key_start, idx)
    back = key_start - 1
    while back >= 0 and source[back] in ' \t':
        back -= 1
    return (back, val_end) if back >= 0 and source[back] == ',' else (key_start, val_end)

def _line_indent_at(source: str, offset: int) -> tuple[str, bool]:
    if not (prefix := source[(line_start := (source.rfind('\n', 0, offset) + 1)):offset]).strip(): return (prefix, True)
    full_line_end = source.find('\n', line_start)
    return ((line_text := (source[line_start:] if full_line_end == -1 else source[line_start:full_line_end]))[:len(line_text) - len(line_text.lstrip(' \t'))], False)

@dataclass(frozen=True)
class LazyExportTableRewrite(ABC):
    source_key: ast.expr
    source_entry: LazyExportTableEntry
    remaining_source_names: tuple[str, ...]
    relocated_names: tuple[str, ...]
    _state: tuple[object, ...] = ()
    _fn_span_replacements: object = None
    def span_replacements(self, source: str, *, destination_module_name: str, node_offsets: Callable[[ast.AST], tuple[int, int]]) -> tuple[tuple[int, int, str], ...]: return self._fn_span_replacements(self, source, destination_module_name=destination_module_name, node_offsets=node_offsets)

def _lazyexporttableinsertdestinationrewrite_span_replacements(self, source: str, *, destination_module_name: str, node_offsets: Callable[[ast.AST], tuple[int, int]]) -> tuple[tuple[int, int, str], ...]:
    key_start, _ = node_offsets(self.source_key)
    val_start, val_end = node_offsets(self.source_entry.value_node)
    src_multiline = '\n' in source[val_start:val_end]
    double_quotes = key_start < len(source) and source[key_start] == '"'
    line_indent, key_on_own_line = _line_indent_at(source, key_start)
    dest_key_src = (_dq if double_quotes else repr)(destination_module_name)
    dest_val_src = format_export_string_sequence(self.relocated_names, is_tuple=self.source_entry.is_tuple, multiline=src_multiline, indent=line_indent, double_quotes=double_quotes)
    return ((key_start, val_end, f'{dest_key_src}: {dest_val_src}'),) if not self.remaining_source_names else ((val_start, val_end, f"{format_export_string_sequence(self.remaining_source_names, is_tuple=self.source_entry.is_tuple, multiline=src_multiline, indent=line_indent, double_quotes=double_quotes)}{(f',\n{line_indent}' if key_on_own_line else ', ')}{dest_key_src}: {dest_val_src}"),)
LazyExportTableInsertDestinationRewrite = partial(LazyExportTableRewrite, _fn_span_replacements=_lazyexporttableinsertdestinationrewrite_span_replacements)
def _lazyexporttablemergedestinationrewrite_span_replacements(self, source: str, *, destination_module_name: str, node_offsets: Callable[[ast.AST], tuple[int, int]]) -> tuple[tuple[int, int, str], ...]:
    key_start, _ = node_offsets(self.source_key)
    val_start, val_end = node_offsets(self.source_entry.value_node)
    src_multiline = '\n' in source[val_start:val_end]
    double_quotes = key_start < len(source) and source[key_start] == '"'
    line_indent, _ = _line_indent_at(source, key_start)
    if self.remaining_source_names:
        source_replacement = (val_start, val_end, format_export_string_sequence(self.remaining_source_names, is_tuple=self.source_entry.is_tuple, multiline=src_multiline, indent=line_indent, double_quotes=double_quotes))
    else:
        rm_start, rm_end = _lazy_export_entry_removal_offsets(source, key_start, val_end)
        source_replacement = (rm_start, rm_end, '')
    dest_val_start, dest_val_end = node_offsets(self._state[0].value_node)
    dest_slice = source[dest_val_start:dest_val_end]
    dest_indent, _ = _line_indent_at(source, dest_val_start)
    return (source_replacement, (dest_val_start, dest_val_end, format_export_string_sequence(tuple(dict.fromkeys((*self._state[0].names, *self.relocated_names))), is_tuple=self._state[0].is_tuple, multiline='\n' in dest_slice, indent=dest_indent, double_quotes='"' in dest_slice if '"' in dest_slice or "'" in dest_slice else double_quotes)))
def LazyExportTableMergeDestinationRewrite(source_key, source_entry, remaining_source_names, relocated_names, destination_entry: LazyExportTableEntry) -> LazyExportTableRewrite: return LazyExportTableRewrite(source_key=source_key, source_entry=source_entry, remaining_source_names=remaining_source_names, relocated_names=relocated_names, _state=(destination_entry,), _fn_span_replacements=_lazyexporttablemergedestinationrewrite_span_replacements)
def _decode_static_string_sequence(expr: ast.expr) -> LazyExportTableEntry | None:
    return None if (seq := _decode_string_sequence(expr)) is None else LazyExportTableEntry(value_node=expr, names=tuple(ref.name for ref in seq[1]), is_tuple=seq[0])

def lazy_export_table_rewrites(module: ast.Module, *, source_module_name: str, destination_module_name: str, moved_names: frozenset[str]) -> tuple[LazyExportTableRewrite, ...]:
    if not moved_names or source_module_name == destination_module_name: return ()
    dicts = [arg for node in iter_ast_preorder(module) if isinstance(node, ast.Call) and ((isinstance(node.func, ast.Name) and node.func.id == 'lazy_exports') or (isinstance(node.func, ast.Attribute) and node.func.attr == 'lazy_exports')) for arg in (*node.args, *(kw.value for kw in node.keywords)) if isinstance(arg, ast.Dict)]
    rewrites: list[LazyExportTableRewrite] = []
    for mapping in dicts:
        entries_by_module: dict[str, tuple[ast.expr, LazyExportTableEntry]] = {key_ref.name: (key_node, entry) for key_node, val_node in zip(mapping.keys, mapping.values, strict=True) if key_node is not None if (key_ref := _string_constant_ref(key_node)) is not None if (entry := _decode_static_string_sequence(val_node)) is not None}
        if (source_pair := entries_by_module.get(source_module_name)) is None: continue
        src_key, src_entry = source_pair
        if not (relocated := tuple((name for name in src_entry.names if name in moved_names))): continue
        remaining = tuple((name for name in src_entry.names if name not in moved_names))
        if (dest_pair := entries_by_module.get(destination_module_name)) is not None:
            rewrites.append(LazyExportTableMergeDestinationRewrite(source_key=src_key, source_entry=src_entry, remaining_source_names=remaining, relocated_names=relocated, destination_entry=dest_pair[1]))
        else: rewrites.append(LazyExportTableInsertDestinationRewrite(source_key=src_key, source_entry=src_entry, remaining_source_names=remaining, relocated_names=relocated))
    return tuple(rewrites)
