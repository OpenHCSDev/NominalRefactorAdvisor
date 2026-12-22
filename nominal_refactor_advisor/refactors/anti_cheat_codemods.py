from __future__ import annotations
import ast
import re
from collections.abc import Sequence
from dataclasses import dataclass
from nominal_refactor_advisor.ast_field_decoders import capture_names, declared_annotations, exception_types, optional_values, variadic_parameters
from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot, FindingRecipeEvaluation, RefactorRecipe
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.codemod_source_edits import NominalSourceEdit, SourceSpanEdit
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.refactors.class_overlap import OverlapClass, source_rewrite_target
from nominal_refactor_advisor.refactors.collapse_mixin import reindent_source_lines
from nominal_refactor_advisor.refactors.collapse_protocol import _ATOMIC_UNWRAP_EXPR_TYPES, _AllExportFinder, _apply_range_replacements_edits, _import_from_remaining_line, _import_matches_module, _line_byte_starts, _mro_member_sets_for_class
from nominal_refactor_advisor.refactors.converter_chain import extract_pure_attr_chain
from nominal_refactor_advisor.refactors.finding_recipes import FindingRecipeSynthesizer
from nominal_refactor_advisor.semantic_match import as_ast, is_load_context, name_id

def _annotation_simple_name(node: ast.expr) -> str | None: return node.id if isinstance(node, ast.Name) else node.attr if isinstance(node, ast.Attribute) else _annotation_simple_name(node.value) if isinstance(node, ast.Subscript) else None
def _annotation_receiver_name(expr: ast.expr) -> str:
    match expr:
        case ast.Name(): return expr.id
        case ast.Attribute(): return expr.attr
        case ast.Subscript(): return _annotation_receiver_name(expr.value)
        case ast.Constant(value=str() as raw):
            return leaf if (leaf := raw.strip().split('[', 1)[0].strip().rsplit('.', 1)[-1]).isidentifier() else ''
    return ''

def _node_line_bounds(node: ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef) -> tuple[int, int]:
    return (min(node.lineno, node.decorator_list[0].lineno) if node.decorator_list else node.lineno, node.end_lineno or node.lineno)

def _declared_member_names(node: ast.ClassDef) -> frozenset[str]:
    names: set[str] = set()
    for stmt in node.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)): names.add(stmt.name)
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name): names.add(stmt.target.id)
        elif isinstance(stmt, ast.Assign): names.update(t.id for t in stmt.targets if isinstance(t, ast.Name))
    return frozenset(names)

def _extract_wrapper_fields(wrapper_node: ast.ClassDef) -> list[tuple[str, str | None, str | None]]:
    fields: list[tuple[str, str | None, str | None]] = [(stmt.target.id, _annotation_simple_name(stmt.annotation), ast.unparse(stmt.annotation)) for stmt in wrapper_node.body if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and _annotation_simple_name(stmt.annotation) != 'ClassVar']
    if fields: return fields
    for stmt in wrapper_node.body:
        if isinstance(stmt, ast.FunctionDef) and stmt.name == '__init__':
            param_types = {arg.arg: (_annotation_simple_name(arg.annotation), ast.unparse(arg.annotation)) if arg.annotation is not None else (None, None) for arg in (*stmt.args.args[1:], *stmt.args.kwonlyargs)}
            for body_stmt in stmt.body:
                if isinstance(body_stmt, ast.Assign) and len(body_stmt.targets) == 1 and isinstance((t := body_stmt.targets[0]), ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id == 'self' and isinstance(body_stmt.value, ast.Name):
                    fields.append((t.attr, *param_types.get(body_stmt.value.id, (None, None))))
    return fields

def _rewrite_method_for_owner(method: ast.FunctionDef | ast.AsyncFunctionDef, method_source: str, owner_field: str, extra_args: tuple[tuple[str, str | None], ...], owner_indent: str) -> list[str]:
    text = re.sub(rf'\bself\.{re.escape(owner_field)}\b', 'self', method_source)
    for arg_name, arg_ann in extra_args:
        text = re.sub(rf'\bself\.{re.escape(arg_name)}\b', arg_name, text)
        param_decl = f'{arg_name}: {arg_ann}' if arg_ann else arg_name
        text = re.sub(r'(def\s+' + re.escape(method.name) + r'\s*\(\s*self)(\s*,|\s*\))', lambda m: f'{m.group(1)}, {param_decl}{m.group(2)}' if m.group(2).strip() == ',' else f'{m.group(1)}, {param_decl})', text, count=1)
    return reindent_source_lines(text.splitlines(keepends=True), owner_indent)

def _append_methods_to_class_edit(owner_node: ast.ClassDef, owner_file_path: str, owner_source: str, folded_lines: list[str], rationale: str) -> SourceSpanEdit:
    src_lines = owner_source.splitlines(keepends=True)
    last_stmt = owner_node.body[-1]
    if len(owner_node.body) == 1 and isinstance(last_stmt, ast.Pass):
        return SourceSpanEdit.from_replacement_lines(file_path=owner_file_path, start_line=last_stmt.lineno, end_line=last_stmt.lineno, replacement_lines=tuple(folded_lines), rationale=rationale)
    owner_end = owner_node.end_lineno or owner_node.lineno
    tail_line = src_lines[owner_end - 1]
    if not tail_line.endswith('\n'): tail_line = f'{tail_line}\n'
    return SourceSpanEdit.from_replacement_lines(file_path=owner_file_path, start_line=owner_end, end_line=owner_end, replacement_lines=(tail_line, '\n', *folded_lines), rationale=rationale)

@dataclass(frozen=True, kw_only=True)
class InlineDelegatingWrapperOperation(RepositorySourceReprovedOperation):
    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[NominalSourceEdit, ...]:
        wrapper = OverlapClass.require(snapshot, self.target)
        index = snapshot.overlap_class_index
        NeedsInput.fail_if(bool(index.descendant_symbols(wrapper.symbol)), f'`{wrapper.qualname}` has subclasses and cannot be mechanically inlined.', NeededInput.PROOF)
        if not (fields := _extract_wrapper_fields(wrapper.node)) or len(fields) > 2: raise NeedsInput(f'`{wrapper.qualname}` declares {len(fields)} field(s); expected 1 (facade) or 2 (bound wrapper).', NeededInput.PROOF)
        owner_candidates: list[tuple[str, str]] = []
        extra_field: tuple[str, str | None] | None = None
        for fname, ftype, raw_ann in fields:
            if ftype and index.symbols_by_simple_name.get(ftype): owner_candidates.append((fname, ftype))
            else: extra_field = (fname, raw_ann)
        NeedsInput.fail_if(len(owner_candidates) != 1, f'`{wrapper.qualname}` does not have a single unambiguous repo owner field.', NeededInput.PROOF)
        owner_field, owner_type_name = owner_candidates[0]
        if len((owner_syms := index.symbols_by_simple_name.get(owner_type_name, ()))) != 1: raise NeedsInput(f'owner type `{owner_type_name}` resolves to {len(owner_syms)} classes.', NeededInput.PROOF)
        if (owner := OverlapClass.for_symbol(snapshot, owner_syms[0])).file_path != wrapper.file_path:
            raise NeedsInput(f'wrapper `{wrapper.qualname}` and owner `{owner.qualname}` are in different files.', NeededInput.PROOF)
        if not (methods := [stmt for stmt in wrapper.node.body if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and not _is_dunder_name(stmt.name)]):
            raise NeedsInput(f'`{wrapper.qualname}` has no non-dunder methods to fold onto `{owner.qualname}`.', NeededInput.PROOF)
        owner_members = _declared_member_names(owner.node)
        if (collisions := [m.name for m in methods if m.name in owner_members]): raise NeedsInput(f"`{owner.qualname}` already defines {', '.join(collisions)}.", NeededInput.PROOF)
        method_names = frozenset(m.name for m in methods)
        wrapper_file_path, wrapper_name, expected_ctor_args = wrapper.file_path, wrapper.facts.simple_name, len(fields)
        replacements_by_line: dict[tuple[str, int], list[tuple[int, int, str]]] = {}
        for parsed in snapshot.parsed_modules:
            if wrapper_name not in parsed.source or not isinstance((tree := parsed.module), ast.Module): continue
            file_path = parsed.file_path
            parents: dict[ast.AST, ast.AST] = {child: parent for parent in ast.walk(tree) for child in ast.iter_child_nodes(parent)}
            for node in ast.walk(tree):
                if isinstance(node, ast.ClassDef) and file_path == wrapper_file_path and node.name == wrapper_name: continue
                if isinstance(node, ast.ImportFrom):
                    NeedsInput.fail_if(any(a.name == wrapper_name or a.asname == wrapper_name for a in node.names), f'`{wrapper_name}` is imported in `{file_path}`; reconcile cross-module callers manually.', NeededInput.PROOF)
                    continue
                NeedsInput.fail_if(isinstance(node, ast.Constant) and node.value == wrapper_name, f'`{wrapper_name}` appears as a string/export literal in `{file_path}`.', NeededInput.PROOF)
                if not (isinstance(node, ast.Name) and node.id == wrapper_name): continue
                if not (isinstance((ctor_call := parents.get(node)), ast.Call) and ctor_call.func is node):
                    raise NeedsInput(f'`{wrapper_name}` is referenced outside a direct constructor call at `{file_path}:{node.lineno}`.', NeededInput.PROOF)
                NeedsInput.fail_if(bool(ctor_call.keywords) or len(ctor_call.args) != expected_ctor_args, f'`{wrapper_name}(...)` call at `{file_path}:{ctor_call.lineno}` uses keywords or unexpected arity.', NeededInput.PROOF)
                if not (isinstance((attr_node := parents.get(ctor_call)), ast.Attribute) and attr_node.value is ctor_call and attr_node.attr in method_names):
                    raise NeedsInput(f'`{wrapper_name}(...)` instance at `{file_path}:{ctor_call.lineno}` is stored or passed rather than immediately invoked.', NeededInput.PROOF)
                if not (isinstance((outer_call := parents.get(attr_node)), ast.Call) and outer_call.func is attr_node):
                    raise NeedsInput(f'`{wrapper_name}(...).{attr_node.attr}` at `{file_path}:{attr_node.lineno}` is not immediately called.', NeededInput.PROOF)
                NeedsInput.fail_if(outer_call.lineno != outer_call.end_lineno, f'multi-line `{wrapper_name}(...).{attr_node.attr}(...)` call at `{file_path}:{outer_call.lineno}` requires manual inline.', NeededInput.PROOF)
                if (end_col := outer_call.end_col_offset) is None: raise NeedsInput(f'missing column span for `{wrapper_name}` call at `{file_path}:{outer_call.lineno}`.', NeededInput.PROOF)
                call_args = [ast.unparse(a) for a in outer_call.args]
                call_kws = [f'{kw.arg}={ast.unparse(kw.value)}' if kw.arg else f'**{ast.unparse(kw.value)}' for kw in outer_call.keywords]
                all_args = [ast.unparse(ctor_call.args[1]), *call_args, *call_kws] if expected_ctor_args == 2 else [*call_args, *call_kws]
                replacements_by_line.setdefault((file_path, outer_call.lineno), []).append((outer_call.col_offset, end_col, f"{ast.unparse(ctor_call.args[0])}.{attr_node.attr}({', '.join(all_args)})"))
        wrapper_lines = snapshot.sources_by_file_path[wrapper.file_path].splitlines(keepends=True)
        owner_indent = ' ' * (owner.node.col_offset + 4)
        folded_lines: list[str] = []
        for idx, method in enumerate(methods):
            if idx > 0: folded_lines.append('\n')
            m_start, m_end = _node_line_bounds(method)
            folded_lines.extend(_rewrite_method_for_owner(method, ''.join(wrapper_lines[m_start - 1:m_end]), owner_field, (extra_field,) if extra_field is not None else (), owner_indent))
        rationale = self.rationale_text(f'Folds delegating wrapper `{wrapper.qualname}` onto sole owner `{owner.qualname}` and deletes `{wrapper.qualname}`.')
        w_start, w_end = _node_line_bounds(wrapper.node)
        edits: list[NominalSourceEdit] = [
            _append_methods_to_class_edit(owner.node, owner.file_path, snapshot.sources_by_file_path[owner.file_path], folded_lines, rationale),
            SourceSpanEdit.from_replacement_lines(file_path=wrapper.file_path, start_line=w_start, end_line=w_end, replacement_lines=(), rationale=rationale),
        ]
        for (file_path, lineno), spans in sorted(replacements_by_line.items()):
            new_line = snapshot.sources_by_file_path[file_path].splitlines(keepends=True)[lineno - 1]
            for start_col, end_col, repl in sorted(spans, reverse=True): new_line = new_line[:start_col] + repl + new_line[end_col:]
            edits.append(SourceSpanEdit.from_replacement_lines(file_path=file_path, start_line=lineno, end_line=lineno, replacement_lines=(new_line,), rationale=rationale))
        return tuple(edits)

def _apply_ranges_to_byte_span(full_bytes: bytes, starts: Sequence[int], span_start: int, span_end: int, ranges: Sequence[tuple[int, int, int, int, str]]) -> str:
    chunk = full_bytes[span_start:span_end]
    rel_edits = [(abs0 - span_start, abs1 - span_start, repl.encode('utf-8')) for ln0, c0, ln1, c1, repl in ranges if (abs0 := starts[ln0 - 1] + c0) >= span_start and (abs1 := starts[ln1 - 1] + c1) <= span_end]
    for rel0, rel1, repl_b in sorted(rel_edits, key=lambda item: (item[0], item[1]), reverse=True): chunk = chunk[:rel0] + repl_b + chunk[rel1:]
    return chunk.decode('utf-8')

def _find_arg_separator_comma(full_bytes: bytes, start_byte: int, limit_byte: int) -> int:
    idx = start_byte
    while idx < limit_byte:
        if (byte := full_bytes[idx]) == ord('#'):
            if (nl := full_bytes.find(b'\n', idx, limit_byte)) == -1: return -1
            idx = nl + 1
            continue
        if byte == ord(','): return idx
        idx += 1
    return -1

def _skip_inline_spaces_after_comma(full_bytes: bytes, pos: int, limit: int) -> int:
    cursor = pos
    while cursor < limit and full_bytes[cursor] in (ord(' '), ord('\t')): cursor += 1
    return pos if cursor < limit and full_bytes[cursor] in (ord('\n'), ord('\r'), ord('#')) else cursor

def _first_positional_arg(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> ast.arg | None: return fn.args.posonlyargs[0] if fn.args.posonlyargs else fn.args.args[0] if fn.args.args else None
def _all_parameter_names(args: ast.arguments) -> set[str]: return {arg.arg for arg in (*args.posonlyargs, *args.args, *args.kwonlyargs, *variadic_parameters(args))}
def _is_dunder_name(name: str) -> bool: return name.startswith('__') and name.endswith('__')

def _target_names(target: ast.AST) -> set[str]:
    names: set[str] = set()
    def _walk(node: ast.AST) -> None:
        match node:
            case ast.Name(): names.add(node.id)
            case ast.Tuple() | ast.List():
                for elt in node.elts: _walk(elt)
            case ast.Starred(): _walk(node.value)
    _walk(target)
    return names

def _local_scope_bindings(stmts: Sequence[ast.stmt]) -> set[str]:
    bound: set[str] = set()
    excluded: set[str] = set()
    def _walk(node: ast.AST) -> None:
        match node:
            case ast.Global() | ast.Nonlocal(): excluded.update(node.names)
            case ast.FunctionDef() | ast.AsyncFunctionDef() | ast.ClassDef(): bound.add(node.name)
            case ast.Lambda(): return
            case ast.NamedExpr():
                bound.add(node.target.id)
                _walk(node.value)
            case ast.Assign():
                for t in node.targets: bound.update(_target_names(t))
                _walk(node.value)
            case ast.AnnAssign():
                bound.update(_target_names(node.target))
                for val in optional_values(node): _walk(val)
            case ast.AugAssign():
                bound.update(_target_names(node.target))
                _walk(node.value)
            case ast.Delete():
                for t in node.targets: bound.update(_target_names(t))
            case ast.For() | ast.AsyncFor():
                bound.update(_target_names(node.target))
                for child in ast.iter_child_nodes(node): _walk(child)
            case ast.With() | ast.AsyncWith():
                for item in node.items:
                    if item.optional_vars is not None: bound.update(_target_names(item.optional_vars))
                for child in ast.iter_child_nodes(node): _walk(child)
            case ast.ExceptHandler() | ast.MatchAs() | ast.MatchMapping():
                bound.update(capture_names(node))
                for child in ast.iter_child_nodes(node): _walk(child)
            case ast.MatchStar(): bound.update(capture_names(node))
            case ast.Import(): bound.update(alias.asname or alias.name.split('.', 1)[0] for alias in node.names)
            case ast.ImportFrom(): bound.update(alias.asname or alias.name for alias in node.names if alias.name != '*')
            case _:
                for child in ast.iter_child_nodes(node): _walk(child)
    for stmt in stmts: _walk(stmt)
    return bound - excluded

def _inspect_free_function_module(tree: ast.Module, *, module_name: str='', is_package_init: bool=False, owner_module: str='', wanted_names: frozenset[str]=frozenset()):
    depth = 0
    top_funcs: list[ast.FunctionDef | ast.AsyncFunctionDef] = []
    top_bound_names: set[str] = set()
    from_imports_to_prune: list[ast.ImportFrom] = []
    direct_aliases: dict[str, str] = {}
    module_aliases: dict[str, str] = {}
    single_alias_module_imports: dict[str, ast.Import | ast.ImportFrom] = {}
    dotted_chains: set[tuple[str, ...]] = set()
    refusal = ''
    def _resolve_import_from(node: ast.ImportFrom) -> str:
        base = node.module or ''
        if node.level == 0: return base
        parts = module_name.split('.')
        parent_parts = parts[:max(len(parts) - (node.level - 1 if is_package_init else node.level), 0)]
        return '.'.join((*parent_parts, base)) if base else '.'.join(parent_parts)
    def _visit_nested(node: ast.AST) -> None:
        nonlocal depth
        depth += 1
        for child in ast.iter_child_nodes(node):
            _visit(child)
            if refusal: break
        depth -= 1
    def _visit(node: ast.AST) -> None:
        nonlocal refusal
        match node:
            case ast.Assign():
                if depth == 0:
                    for target in node.targets: top_bound_names.update(_target_names(target))
                for child in ast.iter_child_nodes(node): _visit(child)
            case ast.AnnAssign():
                if depth == 0: top_bound_names.update(_target_names(node.target))
                for child in ast.iter_child_nodes(node): _visit(child)
            case ast.FunctionDef() | ast.AsyncFunctionDef():
                if depth == 0:
                    top_funcs.append(node)
                    top_bound_names.add(node.name)
                _visit_nested(node)
            case ast.ClassDef():
                if depth == 0: top_bound_names.add(node.name)
                _visit_nested(node)
            case ast.If() | ast.For() | ast.AsyncFor() | ast.While() | ast.With() | ast.AsyncWith() | ast.Try() | ast.TryStar() | ast.ExceptHandler() | ast.Match(): _visit_nested(node)
            case ast.Import() if owner_module:
                for alias in node.names:
                    if not _import_matches_module(alias.name, owner_module): continue
                    if depth > 0:
                        refusal = f'non-top-level import of `{alias.name}` at line {node.lineno} cannot be rewritten safely.'
                        return
                    if alias.asname:
                        module_aliases[alias.asname] = owner_module
                        if len(node.names) == 1: single_alias_module_imports[alias.asname] = node
                    elif len((parts := tuple(alias.name.split('.')))) == 1:
                        module_aliases[parts[0]] = owner_module
                        if len(node.names) == 1: single_alias_module_imports[parts[0]] = node
                    else: dotted_chains.add(parts)
            case ast.ImportFrom() if owner_module:
                resolved = _resolve_import_from(node)
                if _import_matches_module(resolved, owner_module):
                    if any(alias.name == '*' for alias in node.names):
                        refusal = f'wildcard import from `{resolved}` at line {node.lineno} blocks proving callers of moved functions.'
                        return
                    if not (matched_wanted := [alias for alias in node.names if alias.name in wanted_names]): return
                    if depth > 0:
                        refusal = f"non-top-level import of `{', '.join(a.name for a in matched_wanted)}` at line {node.lineno} cannot be rewritten safely."
                        return
                    from_imports_to_prune.append(node)
                    for alias in matched_wanted: direct_aliases[alias.asname or alias.name] = alias.name
                    return
                if not resolved: return
                for alias in node.names:
                    if alias.name == '*' or not _import_matches_module((sub_mod := f'{resolved}.{alias.name}'), owner_module): continue
                    if depth > 0:
                        refusal = f'non-top-level module import of `{sub_mod}` at line {node.lineno} cannot be rewritten safely.'
                        return
                    bound = alias.asname or alias.name
                    module_aliases[bound] = owner_module
                    if len(node.names) == 1: single_alias_module_imports[bound] = node
            case _:
                for child in ast.iter_child_nodes(node):
                    _visit(child)
                    if refusal: return
    for stmt in tree.body:
        _visit(stmt)
        if refusal: break
    return (top_funcs, refusal, direct_aliases, module_aliases, dotted_chains, top_bound_names, from_imports_to_prune, single_alias_module_imports)

class _MovedFunctionScopeRewriter:
    def __init__(self, *, file_path: str, source: str, direct_aliases: dict[str, str], module_aliases: dict[str, str], dotted_chains: frozenset[tuple[str, ...]], first_params_by_method: dict[str, str], excluded_func_ids: frozenset[int]=frozenset(), rename_param: str='', check_strings: frozenset[str]=frozenset(), owner_qualname: str='', owner_end_lineno: int=0) -> None:
        self._file_path = file_path
        src_lines_bytes = tuple(line.encode('utf-8') for line in source.splitlines(keepends=True))
        self._starts = _line_byte_starts(src_lines_bytes)
        self._full_bytes = b''.join(src_lines_bytes)
        self._direct_aliases = direct_aliases
        self._module_aliases = module_aliases
        self._dotted_chains = dotted_chains
        self._first_params_by_method = first_params_by_method
        self._excluded_func_ids = excluded_func_ids
        self._rename_param = rename_param
        self._check_strings = check_strings
        self._owner_qualname = owner_qualname
        self._owner_root = owner_qualname.split('.', 1)[0] if owner_qualname else ''
        self._owner_end_lineno = owner_end_lineno
        self._deferred_depth = 0
        self._scope_stack: list[set[str]] = []
        self._active_range_stack: list[list[tuple[int, int, int, int, str]]] = [[]]
        self.module_alias_other_refs: set[str] = set()
        self.rewritten_module_aliases: set[str] = set()
        self.refusal = ''
    def replacements(self) -> list[tuple[int, int, int, int, str]]: return list(self._active_range_stack[0])
    def _is_shadowed(self, name: str) -> bool: return any(name in scope for scope in self._scope_stack)
    def _matching_module_alias(self, expr: ast.expr) -> str:
        if not (chain := extract_pure_attr_chain(expr)) or self._is_shadowed((root := chain[0])): return ''
        return root if len(chain) == 1 and root in self._module_aliases else '.'.join(chain) if chain in self._dotted_chains else ''
    def _resolve_moved_call_method(self, func_expr: ast.expr) -> tuple[str, str]:
        if (direct_name := name_id(func_expr)) is not None: return (self._direct_aliases[direct_name], '') if direct_name in self._direct_aliases and not self._is_shadowed(direct_name) else ('', '')
        if len((chain := extract_pure_attr_chain(func_expr))) < 2 or (attr_name := chain[-1]) not in self._first_params_by_method or self._is_shadowed((prefix := chain[:-1])[0]): return ('', '')
        return (attr_name, prefix[0]) if len(prefix) == 1 and prefix[0] in self._module_aliases else (attr_name, '.'.join(prefix)) if prefix in self._dotted_chains else ('', '')
    def _visit_call(self, node: ast.Call) -> None:
        method_name, mod_alias = self._resolve_moved_call_method(node.func)
        if not method_name:
            for child in ast.iter_child_nodes(node): self.visit(child)
            return
        if not node.args: self.refusal = f'`{method_name}(...)` call at `{self._file_path}:{node.lineno}` does not pass the owner positionally.'; return
        if isinstance((arg0 := node.args[0]), ast.Starred): self.refusal = f'`{method_name}(*...)` call at `{self._file_path}:{node.lineno}` uses starred positional arguments.'; return
        expected_first = self._first_params_by_method[method_name]
        if any(kw.arg == expected_first for kw in node.keywords): self.refusal = f'`{method_name}(...)` call at `{self._file_path}:{node.lineno}` passes `{expected_first}=` by keyword.'; return
        if (call_end_ln := node.end_lineno) is None or (call_end_col := node.end_col_offset) is None: self.refusal = f'missing column span for `{method_name}` call at `{self._file_path}:{node.lineno}`.'; return
        if (arg0_end_ln := arg0.end_lineno) is None or (arg0_end_col := arg0.end_col_offset) is None: self.refusal = f'missing receiver span for `{method_name}` call at `{self._file_path}:{node.lineno}`.'; return
        self._active_range_stack.append([])
        for child in (*node.args, *(kw.value for kw in node.keywords)):
            self.visit(child)
            if self.refusal:
                self._active_range_stack.pop()
                return
        inner_ranges = self._active_range_stack.pop()
        arg0_end_byte = self._starts[arg0_end_ln - 1] + arg0_end_col
        recv_src = _apply_ranges_to_byte_span(self._full_bytes, self._starts, self._starts[arg0.lineno - 1] + arg0.col_offset, arg0_end_byte, inner_ranges)
        if not isinstance(arg0, _ATOMIC_UNWRAP_EXPR_TYPES) or recv_src.isdecimal(): recv_src = f'({recv_src})'
        rest_src = ''
        if len(node.args) > 1 or node.keywords:
            first_rest: ast.expr | ast.keyword = node.args[1] if len(node.args) > 1 else node.keywords[0]
            if (comma_idx := _find_arg_separator_comma(self._full_bytes, arg0_end_byte, self._starts[first_rest.lineno - 1] + first_rest.col_offset)) < 0:
                self.refusal = f'could not locate argument separator in `{method_name}(...)` call at `{self._file_path}:{node.lineno}`.'
                return
            call_end_byte = self._starts[call_end_ln - 1] + call_end_col
            rest_src = _apply_ranges_to_byte_span(self._full_bytes, self._starts, _skip_inline_spaces_after_comma(self._full_bytes, comma_idx + 1, call_end_byte - 1), call_end_byte - 1, inner_ranges)
        if mod_alias: self.rewritten_module_aliases.add(mod_alias)
        self._active_range_stack[-1].append((node.lineno, node.col_offset, call_end_ln, call_end_col, f'{recv_src}.{method_name}({rest_src})'))
    def _visit_comprehension(self, generators: Sequence[ast.comprehension], *body_exprs: ast.expr) -> None:
        if not generators:
            for expr in body_exprs: self.visit(expr)
            return
        self.visit(generators[0].iter)
        if self.refusal: return
        comp_scope: set[str] = set()
        self._scope_stack.append(comp_scope)
        for idx, gen in enumerate(generators):
            if idx > 0:
                self.visit(gen.iter)
                if self.refusal: break
            comp_scope.update(_target_names(gen.target))
            for cond in gen.ifs:
                self.visit(cond)
                if self.refusal: break
            if self.refusal: break
        if not self.refusal:
            for expr in body_exprs:
                self.visit(expr)
                if self.refusal: break
        self._scope_stack.pop()
    def visit(self, node: ast.AST) -> None:
        if self.refusal: return
        match node:
            case ast.Constant():
                if type(node.value) is str and node.value in self._check_strings: self.refusal = f'free function `{node.value}` is exported or referenced as a string literal at `{self._file_path}:{node.lineno}`.'
            case ast.Nonlocal() if self._rename_param:
                if self._rename_param in node.names: self.refusal = f'nested `nonlocal {self._rename_param}` at `{self._file_path}:{node.lineno}` blocks renaming parameter `{self._rename_param}` to `self`.'
                elif self._rename_param != 'self' and 'self' in node.names: self.refusal = f'nested `nonlocal self` at `{self._file_path}:{node.lineno}` collides with promoted receiver `self`.'
            case ast.Name():
                if self._rename_param:
                    if node.id == self._rename_param and not self._is_shadowed(self._rename_param):
                        if not is_load_context(node.ctx): self.refusal = f'owner parameter `{self._rename_param}` is rebound at `{self._file_path}:{node.lineno}`.'
                        elif self._rename_param != 'self' and self._is_shadowed('self'): self.refusal = f'owner parameter `{self._rename_param}` is captured inside a nested scope shadowing `self` at `{self._file_path}:{node.lineno}`.'
                        elif (end_ln := node.end_lineno) is None or (end_col := node.end_col_offset) is None: self.refusal = f'missing source span for `{node.id}` at `{self._file_path}:{node.lineno}`.'
                        else: self._active_range_stack[-1].append((node.lineno, node.col_offset, end_ln, end_col, 'self'))
                        return
                    if self._rename_param != 'self' and node.id == 'self' and not self._is_shadowed('self'):
                        self.refusal = f'identifier `self` is already used at `{self._file_path}:{node.lineno}`.'
                        return
                if node.id in self._direct_aliases and not self._is_shadowed(node.id):
                    if self._owner_qualname and not self._is_shadowed(self._owner_root) and is_load_context(node.ctx) and (self._deferred_depth > 0 or node.lineno > self._owner_end_lineno) and (end_ln := node.end_lineno) is not None and (end_col := node.end_col_offset) is not None:
                        self._active_range_stack[-1].append((node.lineno, node.col_offset, end_ln, end_col, f'{self._owner_qualname}.{self._direct_aliases[node.id]}'))
                    else: self.refusal = f'`{node.id}` is used as a first-class value at `{self._file_path}:{node.lineno}`.'
                elif node.id in self._module_aliases and not self._is_shadowed(node.id): self.module_alias_other_refs.add(node.id)
            case ast.Attribute():
                if node.attr in self._first_params_by_method and self._matching_module_alias(node.value): self.refusal = f'`{node.attr}` is accessed as a first-class attribute at `{self._file_path}:{node.lineno}`.'
                else: self.visit(node.value)
            case ast.Call(): self._visit_call(node)
            case ast.FunctionDef() | ast.AsyncFunctionDef():
                if id(node) in self._excluded_func_ids: return
                for child in (*node.decorator_list, *node.args.defaults, *(d for d in node.args.kw_defaults if d is not None)): self.visit(child)
                for arg in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs, *variadic_parameters(node.args)):
                    for ann in declared_annotations(arg): self.visit(ann)
                for ret_ann in declared_annotations(node): self.visit(ret_ann)
                if self.refusal: return
                self._scope_stack.append(_all_parameter_names(node.args) | _local_scope_bindings(node.body))
                self._deferred_depth += 1
                for stmt in node.body:
                    self.visit(stmt)
                    if self.refusal: break
                self._deferred_depth -= 1
                self._scope_stack.pop()
            case ast.Lambda():
                for child in (*node.args.defaults, *(d for d in node.args.kw_defaults if d is not None)): self.visit(child)
                self._scope_stack.append(_all_parameter_names(node.args))
                self._deferred_depth += 1
                self.visit(node.body)
                self._deferred_depth -= 1
                self._scope_stack.pop()
            case ast.ClassDef():
                for child in (*node.decorator_list, *node.bases, *(kw.value for kw in node.keywords)): self.visit(child)
                if self.refusal: return
                class_bindings = _local_scope_bindings(node.body)
                for stmt in node.body:
                    if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)): self.visit(stmt)
                    else:
                        self._scope_stack.append(class_bindings)
                        self.visit(stmt)
                        self._scope_stack.pop()
                    if self.refusal: return
            case ast.ListComp() | ast.SetComp() | ast.GeneratorExp(): self._visit_comprehension(node.generators, node.elt)
            case ast.DictComp(): self._visit_comprehension(node.generators, node.key, node.value)
            case ast.ExceptHandler():
                for exc_type in exception_types(node): self.visit(exc_type)
                if self.refusal: return
                if (bound := capture_names(node)): self._scope_stack.append(set(bound))
                for stmt in node.body:
                    self.visit(stmt)
                    if self.refusal: break
                if bound: self._scope_stack.pop()
            case _:
                for child in ast.iter_child_nodes(node):
                    self.visit(child)
                    if self.refusal: return
    @classmethod
    def scan_module(cls, tree: ast.Module, **kwargs) -> _MovedFunctionScopeRewriter:
        rewriter = cls(**kwargs)
        rewriter.visit(tree)
        return rewriter
    def rewrite_moved_function_lines(self, fn: ast.FunctionDef | ast.AsyncFunctionDef, first_arg: ast.arg, owner_indent: str) -> list[str]:
        NeedsInput.fail_if(first_arg.arg != 'self' and 'self' in _all_parameter_names(fn.args) - {first_arg.arg}, f'`{fn.name}` already has a parameter named `self`.', NeededInput.PROOF)
        NeedsInput.fail_if((arg_end_ln := first_arg.end_lineno) is None or (arg_end_col := first_arg.end_col_offset) is None, f'missing source span for first parameter of `{fn.name}`.', NeededInput.PROOF)
        self._active_range_stack[0].append((first_arg.lineno, first_arg.col_offset, arg_end_ln, arg_end_col, 'self'))
        for child in (*fn.args.defaults, *(d for d in fn.args.kw_defaults if d is not None)): self.visit(child)
        NeedsInput.fail_if(bool(self.refusal), self.refusal, NeededInput.PROOF)
        self._deferred_depth += 1
        for stmt in fn.body:
            self.visit(stmt)
            if self.refusal:
                self._deferred_depth -= 1
                raise NeedsInput(self.refusal, NeededInput.PROOF)
        self._deferred_depth -= 1
        f_start, f_end = _node_line_bounds(fn)
        return reindent_source_lines(_apply_ranges_to_byte_span(self._full_bytes, self._starts, self._starts[f_start - 1], self._starts[f_end], self._active_range_stack[0]).splitlines(keepends=True), owner_indent)

@dataclass(frozen=True, kw_only=True)
class MoveFreeFunctionsToOwnerOperation(RepositorySourceReprovedOperation):
    function_names: tuple[str, ...] = ()
    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[NominalSourceEdit, ...]:
        owner = OverlapClass.require(snapshot, self.target)
        if (owner_pm := {pm.file_path: pm for pm in snapshot.parsed_modules}.get(owner.file_path)) is None: raise NeedsInput(f'source module `{owner.file_path}` is not loaded in snapshot.', NeededInput.PROOF)
        NeedsInput.fail_if((owner_tree := as_ast(owner_pm.module, ast.Module)) is None, f'source module `{owner.file_path}` has no parsed AST module.', NeededInput.PROOF)
        top_funcs = _inspect_free_function_module(owner_tree, module_name=owner_pm.module_name, is_package_init=owner.file_path.endswith('__init__.py'))[0]
        if self.function_names:
            wanted_set = frozenset(self.function_names)
            NeedsInput.fail_if(len((funcs := [fn for fn in top_funcs if fn.name in wanted_set])) != len(wanted_set) or not funcs, f'free-function cluster is not co-located with owner `{owner.qualname}` in `{owner.file_path}`.', NeededInput.PROOF)
        else:
            funcs = [fn for fn in top_funcs if not (fn.decorator_list or _is_dunder_name(fn.name) or (first_arg := _first_positional_arg(fn)) is None or not (first_anns := declared_annotations(first_arg))) and _annotation_receiver_name(first_anns[0]) == owner.facts.simple_name]
            NeedsInput.fail_if(not funcs, f'no undecorated top-level functions taking `{owner.facts.simple_name}` as parameter 1 found in `{owner.file_path}`.', NeededInput.PROOF)
        wanted = frozenset(fn.name for fn in funcs)
        if (exported := sorted(wanted & frozenset(_AllExportFinder.in_module(owner_tree).all_names))):
            raise NeedsInput(f'free function `{exported[0]}` is exported in `__all__` of `{owner.file_path}`.', NeededInput.PROOF)
        first_args_by_name: dict[str, ast.arg] = {}
        first_params_by_method: dict[str, str] = {}
        for fn in funcs:
            NeedsInput.fail_if(bool(fn.decorator_list), f'decorated free function `{fn.name}` cannot be moved onto `{owner.qualname}`.', NeededInput.PROOF)
            if (first_arg := _first_positional_arg(fn)) is None: raise NeedsInput(f'`{fn.name}` has no positional owner parameter.', NeededInput.PROOF)
            NeedsInput.fail_if(len(fn.args.defaults) >= len(fn.args.posonlyargs) + len(fn.args.args), f'`{fn.name}` has a default value on its first parameter `{first_arg.arg}`.', NeededInput.PROOF)
            first_args_by_name[fn.name] = first_arg
            first_params_by_method[fn.name] = first_arg.arg
        index = snapshot.overlap_class_index
        mro_members = set(_mro_member_sets_for_class(index, owner.symbol)[0]) | _declared_member_names(owner.node)
        subclass_members: set[str] = set()
        for desc_sym in index.descendant_symbols(owner.symbol):
            if (desc := index.classes_by_symbol.get(desc_sym)) is None: continue
            subclass_members.update(desc.method_names, (d.name for d in desc.direct_member_declarations), (d.name for d in desc.body_declarations), index.standard_dataclass_field_names(desc_sym) or ())
        if (mro_collisions := [fn.name for fn in funcs if fn.name in mro_members]): raise NeedsInput(f"`{owner.qualname}` (or an ancestor in its MRO) already defines {', '.join(mro_collisions)}.", NeededInput.PROOF)
        if (sub_collisions := [fn.name for fn in funcs if fn.name in subclass_members]): raise NeedsInput(f"a subclass of `{owner.qualname}` already defines {', '.join(sub_collisions)}.", NeededInput.PROOF)
        direct_in_owner = {name: name for name in wanted}
        owner_indent = ' ' * (owner.node.col_offset + 4)
        owner_end_lineno = owner.node.end_lineno or owner.node.lineno
        folded_lines: list[str] = []
        for idx, fn in enumerate(funcs):
            if idx > 0: folded_lines.append('\n')
            first_arg = first_args_by_name[fn.name]
            folded_lines.extend(_MovedFunctionScopeRewriter(file_path=owner.file_path, source=owner_pm.source, direct_aliases=direct_in_owner, module_aliases={}, dotted_chains=frozenset(), first_params_by_method=first_params_by_method, rename_param=first_arg.arg, check_strings=wanted, owner_qualname=owner.qualname, owner_end_lineno=owner_end_lineno).rewrite_moved_function_lines(fn, first_arg, owner_indent))
        owner_outer = _MovedFunctionScopeRewriter.scan_module(owner_tree, file_path=owner.file_path, source=owner_pm.source, direct_aliases=direct_in_owner, module_aliases={}, dotted_chains=frozenset(), first_params_by_method=first_params_by_method, excluded_func_ids=frozenset(id(fn) for fn in funcs), check_strings=wanted, owner_qualname=owner.qualname, owner_end_lineno=owner_end_lineno)
        NeedsInput.fail_if(bool(owner_outer.refusal), owner_outer.refusal, NeededInput.PROOF)
        rationale = self.rationale_text(f'Moves {len(funcs)} receiver-typed free functions onto owner `{owner.qualname}`.')
        cross_module_edits: list[NominalSourceEdit] = []
        for other_pm in snapshot.parsed_modules:
            if other_pm.file_path == owner.file_path or (other_tree := as_ast(other_pm.module, ast.Module)) is None: continue
            _, other_refusal, other_direct, other_mod_aliases, other_dotted, other_top_bound, other_prune, other_single_mod = _inspect_free_function_module(other_tree, module_name=other_pm.module_name, is_package_init=other_pm.file_path.endswith('__init__.py'), owner_module=owner_pm.module_name, wanted_names=wanted)
            NeedsInput.fail_if(bool(other_refusal), f'`{other_pm.file_path}`: {other_refusal}', NeededInput.PROOF)
            if not (other_direct or other_mod_aliases or other_dotted): continue
            other_all = _AllExportFinder.in_module(other_tree)
            if (reexported := sorted(frozenset(other_direct) & frozenset(other_all.all_names))): raise NeedsInput(f'`{reexported[0]}` is re-exported in `__all__` of `{other_pm.file_path}`.', NeededInput.PROOF)
            if (shadowed_top := sorted((frozenset(other_direct) | frozenset(other_mod_aliases)) & other_top_bound)): raise NeedsInput(f'`{shadowed_top[0]}` is redefined at top level in `{other_pm.file_path}`.', NeededInput.PROOF)
            other_rewriter = _MovedFunctionScopeRewriter.scan_module(other_tree, file_path=other_pm.file_path, source=other_pm.source, direct_aliases=other_direct, module_aliases=other_mod_aliases, dotted_chains=frozenset(other_dotted), first_params_by_method=first_params_by_method, check_strings=wanted | frozenset(other_direct))
            NeedsInput.fail_if(bool(other_rewriter.refusal), other_rewriter.refusal, NeededInput.PROOF)
            cross_module_edits.extend(_apply_range_replacements_edits(other_pm.file_path, other_pm.source, other_rewriter.replacements(), rationale))
            for imp in other_prune:
                remaining = _import_from_remaining_line(imp, wanted)
                cross_module_edits.append(SourceSpanEdit.from_replacement_lines(file_path=other_pm.file_path, start_line=imp.lineno, end_line=imp.end_lineno or imp.lineno, replacement_lines=(remaining,) if remaining else (), rationale=rationale))
            other_src_lines = other_pm.source.splitlines(keepends=True)
            for alias_name, mod_imp in other_single_mod.items():
                if alias_name not in other_rewriter.rewritten_module_aliases or alias_name in other_rewriter.module_alias_other_refs or alias_name in other_all.all_names: continue
                imp_start, imp_end = mod_imp.lineno, mod_imp.end_lineno or mod_imp.lineno
                if 'noqa' not in ''.join(other_src_lines[imp_start - 1:imp_end]):
                    cross_module_edits.append(SourceSpanEdit.from_replacement_lines(file_path=other_pm.file_path, start_line=imp_start, end_line=imp_end, replacement_lines=(), rationale=rationale))
        owner_outer_ranges = owner_outer.replacements()
        edits: list[NominalSourceEdit] = []
        if len(owner.node.body) == 1 and isinstance(owner.node.body[0], ast.Pass):
            edits.append(_append_methods_to_class_edit(owner.node, owner.file_path, owner_pm.source, folded_lines, rationale))
        else:
            tail_bytes = [line.encode('utf-8') for line in owner_pm.source.splitlines(keepends=True)][owner_end_lineno - 1]
            owner_outer_ranges.append((owner_end_lineno, len(tail_bytes), owner_end_lineno, len(tail_bytes), f"{('\n' if tail_bytes.endswith(b'\n') else '\n\n')}{''.join(folded_lines)}"))
        edits.extend(_apply_range_replacements_edits(owner.file_path, owner_pm.source, owner_outer_ranges, rationale))
        edits.extend(SourceSpanEdit.from_replacement_lines(file_path=owner.file_path, start_line=s, end_line=e, replacement_lines=(), rationale=rationale) for s, e in (_node_line_bounds(fn) for fn in funcs))
        edits.extend(cross_module_edits)
        return tuple(edits)

def evaluate_inline_delegating_wrapper_finding(synthesizer: FindingRecipeSynthesizer, finding: RefactorFinding, context: CodemodSelectorContext) -> FindingRecipeEvaluation:
    if not finding.evidence: return synthesizer.rejected_evaluation('delegating wrapper finding must name the wrapper class', (NeededInput.PROOF,))
    wrapper_ev = finding.evidence[0]
    index = context.execution_snapshot().overlap_class_index
    if (wrapper_sym := index.symbol_for(file_path=wrapper_ev.file_path, qualname=wrapper_ev.symbol)) is None or wrapper_sym not in index.classes_by_symbol:
        return synthesizer.rejected_evaluation(f'`{wrapper_ev.symbol}` is no longer present in the class index', (NeededInput.PROOF,))
    operation = InlineDelegatingWrapperOperation(target=source_rewrite_target(index.classes_by_symbol[wrapper_sym]))
    try: recipe = RefactorRecipe(recipe_id=f'{finding.stable_id}-{operation.operation_key()}', reason=f'Folds single-owner delegating wrapper `{wrapper_ev.symbol}` onto its sole owner class and deletes `{wrapper_ev.symbol}`.').with_proved_operation(operation, context)
    except (NeedsInput, ValueError) as error: return synthesizer.stopped_evaluation(error)
    return synthesizer.executable_evaluation(recipe)

def evaluate_move_free_functions_finding(synthesizer: FindingRecipeSynthesizer, finding: RefactorFinding, context: CodemodSelectorContext) -> FindingRecipeEvaluation:
    if not finding.evidence: return synthesizer.rejected_evaluation('free-function cluster finding must name the free functions', (NeededInput.PROOF,))
    snapshot = context.execution_snapshot()
    index = snapshot.overlap_class_index
    file_path = finding.evidence[0].file_path
    func_names = tuple(ev.symbol.rsplit('.', 1)[-1] for ev in finding.evidence if ev.file_path == file_path)
    if (pm := {pm.file_path: pm for pm in snapshot.parsed_modules}.get(file_path)) is None: return synthesizer.rejected_evaluation(f'`{file_path}` is not loaded in snapshot', (NeededInput.PROOF,))
    if (pm_tree := as_ast(pm.module, ast.Module)) is None: return synthesizer.rejected_evaluation(f'`{file_path}` has no parsed AST module', (NeededInput.PROOF,))
    top_funcs = _inspect_free_function_module(pm_tree, module_name=pm.module_name, is_package_init=file_path.endswith('__init__.py'))[0]
    func_name_set = frozenset(func_names)
    owner_type_name = next((name for fn in top_funcs if fn.name in func_name_set and (first_arg := _first_positional_arg(fn)) is not None and (first_anns := declared_annotations(first_arg)) and (name := _annotation_receiver_name(first_anns[0]))), '')
    if not owner_type_name: return synthesizer.rejected_evaluation('could not determine typed owner class from first parameter', (NeededInput.PROOF,))
    if (owner_sym := index.symbol_for(file_path=file_path, qualname=owner_type_name)) is None or owner_sym not in index.classes_by_symbol:
        if len((owner_syms := index.symbols_by_simple_name.get(owner_type_name, ()))) != 1 or owner_syms[0] not in index.classes_by_symbol:
            return synthesizer.rejected_evaluation(f'owner type `{owner_type_name}` does not uniquely resolve in the class index', (NeededInput.PROOF,))
        owner_sym = owner_syms[0]
    promote_all = finding.pattern_id is PatternId.FREE_FUNCTION_RECEIVER_CLUSTER
    operation = MoveFreeFunctionsToOwnerOperation(target=source_rewrite_target(index.classes_by_symbol[owner_sym]), function_names=() if promote_all else func_names)
    label = f'Moves receiver-typed free-function cluster onto `{owner_type_name}`.' if promote_all else f'Moves {len(func_names)} private-attribute free functions onto `{owner_type_name}`.'
    try: recipe = RefactorRecipe(recipe_id=f'{finding.stable_id}-{operation.operation_key()}', reason=label).with_proved_operation(operation, context)
    except (NeedsInput, ValueError) as error: return synthesizer.stopped_evaluation(error)
    return synthesizer.executable_evaluation(recipe)

__all__ = ('InlineDelegatingWrapperOperation', 'MoveFreeFunctionsToOwnerOperation', 'evaluate_inline_delegating_wrapper_finding', 'evaluate_move_free_functions_finding')
