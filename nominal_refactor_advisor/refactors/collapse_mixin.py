from __future__ import annotations
import textwrap
import ast
import builtins
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
import io
from pathlib import Path
import re
import tokenize
from types import MappingProxyType
from nominal_refactor_advisor.ast_field_decoders import end_column_offsets, end_line_numbers, statement_start_line, variadic_parameters
from nominal_refactor_advisor.ast_projection import CallKeywords, visit_children
from nominal_refactor_advisor.ast_tools import ParsedModule
from nominal_refactor_advisor.class_index import CompactIndexedClass
from nominal_refactor_advisor.refactors.dynamic_declaration_lowering import DynamicTargetLoweringOperation
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot, FindingRecipeEvaluation
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.codemod_source_edits import NominalSourceEdit, SourceInsertion, SourceSpanEdit
from nominal_refactor_advisor.class_overlap import InconsistentDeclaredC3, c3_merge as _c3_merge
from nominal_refactor_advisor.foreign_family import FunctionDefinition, ast_within
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.python_module_identity import PythonModulePathIdentity
from nominal_refactor_advisor.refactors.class_overlap import OverlapClass, source_rewrite_target
from nominal_refactor_advisor.refactors.finding_recipes import FindingRecipeSynthesizer
from nominal_refactor_advisor.refactors.module_move_redirects import _SourceModuleObjectReads
from nominal_refactor_advisor.refactors.restated_bases import ClassHeaderSpanSourceAuthority, obsolete_import_edits
from nominal_refactor_advisor.refactors.sibling_overrides import _autoregister_skips_unkeyed_intermediate
from nominal_refactor_advisor.semantic_match import as_ast, base_simple_name as _base_simple_name, constant_bool, is_classvar_annotation, is_load_context, is_write_context, iter_ast_nodes, name_id

_TRIVIAL_BASES = frozenset({'object'})
_ABC_LINEAGE_TAILS = frozenset({'ABC', 'ABCMeta'})
_BUILTIN_EXCEPTION_NAMES: frozenset[str] = frozenset(
    n for n, o in vars(builtins).items() if isinstance(o, type) and issubclass(o, BaseException)
)
_DATACLASS_GENERATED_DUNDERS = frozenset({'__init__', '__repr__', '__eq__', '__hash__', '__setattr__', '__delattr__', '__match_args__'})
_DATACLASS_DEFAULTS: Mapping[str, bool] = {'init': True, 'repr': True, 'eq': True, 'order': False, 'unsafe_hash': False, 'frozen': False, 'match_args': True, 'kw_only': False, 'slots': False, 'weakref_slot': False}
_TRANSFERABLE_CLASS_DECORATORS = frozenset({'total_ordering'})
_STANDARD_OVERRIDABLE_MEMBER_DECORATORS = frozenset({'abstractmethod', 'cached_property', 'classmethod', 'deleter', 'final', 'overload', 'override', 'property', 'setter', 'staticmethod'})
_SEMANTIC_BOUNDARY_MEMBER_DECORATORS = frozenset({'ClassFact', 'class_fact'})
_DECLARED_FAMILY_BASE_NAMES = frozenset({'DeclaredFamily', 'FamilyMember'})
_REGISTERING_FAMILY_BASE_NAMES = frozenset({'DeclaredFamily', 'FamilyMember', 'DeclaredChoice', 'TitledChoice', 'AutoRegisterMeta', 'KeyedAutoRegistry', 'AutoRegistry'})
_STDLIB_INERT_INIT_SUBCLASS_BASES = frozenset({'builtins.object', 'abc.ABC', 'typing.Generic', 'typing.Protocol', 'enum.Enum', 'enum.IntEnum', 'enum.StrEnum', 'enum.Flag', 'enum.IntFlag', 'enum.ReprEnum'})
_OPEN_EXTENSION_CLASS_KEYWORDS = frozenset({'open_extension', 'extensible'})
_ENTRY_POINT_GROUP_ATTR = 'entry_point_group'
_KNOWN_EMPTY_BASE_NAMES = frozenset({'object', 'ABC', 'Generic', 'Protocol'})
_KNOWN_EMPTY_EXTERNAL_SYMBOLS = frozenset({'builtins.object', 'abc.ABC', 'typing.Generic', 'typing.Protocol', 'typing_extensions.Protocol'})
_COMPATIBLE_KWARGS_PARAM_ANNOTATIONS = frozenset({'Any', 'typing.Any', 'object', 'builtins.object'})
_UNTYPED_KWARGS_ANNOTATIONS = frozenset({'Any', 'typing.Any'})


def _ast_leaf_name(node: ast.AST) -> str:
    return node.id if isinstance(node, ast.Name) else node.attr if isinstance(node, ast.Attribute) else ''


def _decorator_leaf_name(decorator: ast.expr) -> str:
    return _ast_leaf_name(decorator.func if isinstance(decorator, ast.Call) else decorator)


def _is_dataclass_decorator(decorator: ast.expr) -> bool:
    return _decorator_leaf_name(decorator) == 'dataclass'


def _dataclass_restricts_instance_writes(decorator: ast.expr) -> bool:
    return isinstance(decorator, ast.Call) and any(kw.arg in ('frozen', 'slots') and isinstance(kw.value, ast.Constant) and kw.value.value is True for kw in decorator.keywords)


def _has_self_attribute_mutation(node: ast.ClassDef) -> bool:
    return any(isinstance(a.value, ast.Name) and a.value.id == 'self' and is_write_context(a.ctx) for a in iter_ast_nodes(node, ast.Attribute))


def _is_string_expr_stmt(stmt: ast.stmt) -> bool:
    return isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str)


def _is_docstring_or_pass(stmt: ast.stmt, index: int) -> bool:
    return isinstance(stmt, ast.Pass) or (index == 0 and _is_string_expr_stmt(stmt))


def _is_empty_slots_stmt(stmt: ast.stmt) -> bool:
    match stmt:
        case ast.Assign(targets=[ast.Name(id='__slots__')], value=ast.Tuple(elts=[]) | ast.List(elts=[])): return True
        case ast.AnnAssign(target=ast.Name(id='__slots__'), value=ast.Tuple(elts=[]) | ast.List(elts=[])): return True
    return False


def _statement_name(stmt: ast.stmt) -> str:
    match stmt:
        case ast.FunctionDef(name=n) | ast.AsyncFunctionDef(name=n) | ast.ClassDef(name=n): return n
        case ast.AnnAssign(target=ast.Name(id=n)): return n
        case ast.Assign(targets=[ast.Name(id=n)]): return n
    return ''


def _declared_member_names(node: ast.ClassDef) -> frozenset[str]:
    names: set[str] = set()
    for stmt in node.body:
        if (nm := _statement_name(stmt)): names.add(nm)
        elif isinstance(stmt, ast.Assign): names.update(t.id for t in stmt.targets if isinstance(t, ast.Name))
    return frozenset(names)


def _class_line_bounds(node: ast.ClassDef) -> tuple[int, int]:
    return (min(node.lineno, node.decorator_list[0].lineno) if node.decorator_list else node.lineno, node.end_lineno or node.lineno)


def _module_has_future_annotations(tree: ast.Module) -> bool:
    return any(isinstance(st, ast.ImportFrom) and st.module == '__future__' and any(a.name == 'annotations' for a in st.names) for st in tree.body)


def _subscript_args(node: ast.AST) -> tuple[ast.expr, ...]:
    if not isinstance(node, ast.Subscript): return ()
    return tuple(node.slice.elts) if isinstance(node.slice, ast.Tuple) else (node.slice,)


def _type_param_name(tp: ast.AST) -> str:
    return tp.name if isinstance(tp, (ast.TypeVar, ast.ParamSpec, ast.TypeVarTuple)) else ''


def _is_none_const(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and node.value is None


def _is_abstractmethod_stmt(stmt: ast.stmt) -> bool:
    return isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and any(_decorator_leaf_name(d) == 'abstractmethod' for d in stmt.decorator_list)


def _dataclass_field_name(stmt: ast.stmt) -> str:
    if not isinstance(stmt, ast.AnnAssign): return ''
    if _ast_leaf_name(stmt.annotation.value if isinstance(stmt.annotation, ast.Subscript) else stmt.annotation) == 'ClassVar': return ''
    return stmt.target.id if isinstance(stmt.target, ast.Name) else ''


def _has_annassign_fields(node: ast.ClassDef, *, excluded_names: frozenset[str] = frozenset()) -> bool:
    return any((fn := _dataclass_field_name(st)) and fn not in excluded_names for st in node.body)


def _class_declared_member_names_from_facts(facts: CompactIndexedClass) -> frozenset[str]:
    names = {d.name for d in facts.direct_member_declarations} | set(facts.method_names)
    if facts.dataclass_declaration.generates_construction: names.update(_DATACLASS_GENERATED_DUNDERS)
    return frozenset(names)


def _declares_open_extension_attr(cls_facts: CompactIndexedClass) -> bool:
    return any(d.name == _ENTRY_POINT_GROUP_ATTR for d in cls_facts.direct_member_declarations) or any(kw in _OPEN_EXTENSION_CLASS_KEYWORDS for kw in cls_facts.class_keyword_names)


def reindent_source_lines(lines: list[str], target_indent: str) -> list[str]:
    if not (non_empty := [ln for ln in lines if ln.strip()]): return []
    if (base_indent := len(non_empty[0]) - len(non_empty[0].lstrip(' '))) == len(target_indent):
        return [ln if ln.endswith('\n') else f'{ln}\n' for ln in lines]
    text = ''.join(ln if ln.endswith('\n') else f'{ln}\n' for ln in lines)
    protected: set[int] = set()
    fstring_opens: list[int] = []
    try:
        for tok in tokenize.generate_tokens(io.StringIO(text).readline):
            if tok.type == tokenize.STRING and tok.end[0] > tok.start[0]: protected.update(range(tok.start[0], tok.end[0]))
            elif tok.type == tokenize.FSTRING_START: fstring_opens.append(tok.start[0])
            elif tok.type == tokenize.FSTRING_END and fstring_opens and tok.end[0] > (ol := fstring_opens.pop()): protected.update(range(ol, tok.end[0]))
    except (tokenize.TokenError, IndentationError): pass
    out: list[str] = []
    for idx, line in enumerate(lines):
        norm = line if line.endswith('\n') else f'{line}\n'
        if idx in protected: out.append(norm)
        elif not norm.strip(): out.append('\n')
        else: out.append(f"{target_indent}{norm[min(base_indent, len(norm) - len(norm.lstrip(' '))):]}")
    return out


class _TopLevelBindingsCollector(ast.NodeVisitor):
    def __init__(self, module_name: str) -> None:
        self._module_name = module_name
        self.import_stmt_by_name: dict[str, str] = {}
        self.imported_modules: set[str] = set()
        self.local_defs: set[str] = set()
        self.all_bound: set[str] = set()
        self.import_nodes: list[ast.Import | ast.ImportFrom] = []
        self._probe_name = ''
        self._probe_module = ''
        self._top_import_ids: frozenset[int] = frozenset()
        self._conflict_found = False

    def has_conflicting_local_binding(self, tree: ast.Module, target_name: str, target_module: str) -> bool:
        self._probe_name = target_name
        self._probe_module = target_module
        self._top_import_ids = frozenset(id(n) for n in self.import_nodes)
        self._conflict_found = False
        self.visit(tree)
        return self._conflict_found

    def _check_named_def(self, node: ast.AST, def_name: str) -> None:
        if def_name == self._probe_name and self._probe_name not in self.all_bound:
            self._conflict_found = True
            return
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if node.id == self._probe_name and not is_load_context(node.ctx):
            if self._probe_name not in self.all_bound:
                self._conflict_found = True
                return
        self.generic_visit(node)

    def visit_arg(self, node: ast.arg) -> None:
        if node.arg == self._probe_name:
            self._conflict_found = True
            return
        self.generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._check_named_def(node, node.name)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._check_named_def(node, node.name)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._check_named_def(node, node.name)

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
        if node.name == self._probe_name:
            self._conflict_found = True
            return
        self.generic_visit(node)

    def visit_MatchAs(self, node: ast.MatchAs) -> None:
        if node.name == self._probe_name:
            self._conflict_found = True
            return
        self.generic_visit(node)

    def visit_MatchStar(self, node: ast.MatchStar) -> None:
        if node.name == self._probe_name:
            self._conflict_found = True
            return
        self.generic_visit(node)

    def visit_MatchMapping(self, node: ast.MatchMapping) -> None:
        if node.rest == self._probe_name:
            self._conflict_found = True
            return
        self.generic_visit(node)

    def visit_Import(self, node: ast.Import) -> None:
        if any((a.asname or a.name.split('.', 1)[0]) == self._probe_name for a in node.names):
            self._conflict_found = True

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if id(node) in self._top_import_ids:
            return
        if any((a.asname or a.name) == self._probe_name for a in node.names):
            res_imp = self._resolve_import_from_module(node)
            mod_matches = res_imp == self._probe_module or res_imp.endswith(f'.{self._probe_module}')
            direct_alias = all(a.name == self._probe_name for a in node.names if (a.asname or a.name) == self._probe_name)
            if not (mod_matches and direct_alias):
                self._conflict_found = True
    def _resolve_import_from_module(self, node: ast.ImportFrom) -> str:
        base = node.module or ''
        if node.level == 0: return base
        parts = self._module_name.split('.')
        parent = parts[:max(len(parts) - node.level, 0)]
        return '.'.join((*parent, base)) if base else '.'.join(parent)
    def collect_module(self, tree: ast.Module) -> None:
        for stmt in tree.body:
            match stmt:
                case ast.Import():
                    self.import_nodes.append(stmt)
                    for a in stmt.names:
                        b = a.asname or a.name.split('.')[0]
                        self.all_bound.add(b); self.imported_modules.add(a.name)
                        self.import_stmt_by_name[b] = f'import {a.name} as {a.asname}' if a.asname else f'import {a.name}'
                case ast.ImportFrom():
                    self.import_nodes.append(stmt)
                    if (res := self._resolve_import_from_module(stmt)): self.imported_modules.add(res)
                    for a in stmt.names:
                        if a.name == '*': continue
                        b = a.asname or a.name
                        self.all_bound.add(b)
                        if res: self.import_stmt_by_name[b] = f'from {res} import {a.name} as {a.asname}' if a.asname else f'from {res} import {a.name}'
                case ast.FunctionDef(name=n) | ast.AsyncFunctionDef(name=n) | ast.ClassDef(name=n):
                    self.local_defs.add(n); self.all_bound.add(n)
                case ast.Assign():
                    for t in stmt.targets:
                        if (tn := name_id(t)) is not None: self.local_defs.add(tn); self.all_bound.add(tn)
                case ast.AnnAssign():
                    if (tn := name_id(stmt.target)) is not None: self.local_defs.add(tn); self.all_bound.add(tn)


def _bindings_for_parsed_module(parsed: object, module_name: str, file_path: str) -> _TopLevelBindingsCollector:
    return _TopLevelBindingsCollector(f'{module_name}.__init__' if file_path.endswith(('/__init__.py', '\\__init__.py')) else module_name)


def _import_insertion_line(tree: ast.Module, import_nodes: list[ast.Import | ast.ImportFrom], skip_lines: frozenset[int]) -> int:
    header_end = 0
    for idx, stmt in enumerate(tree.body):
        if idx == 0 and _is_string_expr_stmt(stmt):
            header_end = stmt.end_lineno or stmt.lineno
            continue
        if isinstance(stmt, (ast.Import, ast.ImportFrom)):
            if not any(ln in skip_lines for ln in range(stmt.lineno, (stmt.end_lineno or stmt.lineno) + 1)):
                header_end = stmt.end_lineno or stmt.lineno
            continue
        break
    return header_end


def _coalesce_import_lines(new_lines: Sequence[str]) -> tuple[str, ...]:
    from_groups: dict[str, list[str]] = {}
    order: list[tuple[bool, str]] = []
    for raw in new_lines:
        stripped = raw.strip()
        if stripped.startswith('from ') and ' import ' in stripped and ' as ' not in stripped and '(' not in stripped:
            mod_part, names_part = stripped[5:].split(' import ', 1)
            mod_key = mod_part.strip()
            if mod_key not in from_groups:
                from_groups[mod_key] = []
                order.append((True, mod_key))
            for nm in (n.strip() for n in names_part.split(',') if n.strip()):
                if nm not in from_groups[mod_key]: from_groups[mod_key].append(nm)
        elif (False, stripped) not in order:
            order.append((False, stripped))
    return tuple(f"from {key} import {', '.join(from_groups[key])}" if is_from else key for is_from, key in order)


def _append_import_lines_edit(file_path: str, source: str, tree: ast.Module, import_nodes: list[ast.Import | ast.ImportFrom], new_lines: tuple[str, ...], skip_lines: frozenset[int], rationale: str) -> SourceInsertion:
    src_lines = source.splitlines(keepends=True)
    ins = _import_insertion_line(tree, import_nodes, skip_lines)
    lead = ('\n',) if ins > 0 and not src_lines[ins - 1].endswith('\n') else ()
    merged = _coalesce_import_lines(new_lines)
    return SourceInsertion(file_path=file_path, insertion_line=ins + 1, inserted_lines=(*lead, *(f'{l}\n' for l in merged)), rationale=rationale)


def _merge_or_append_import_lines_edits(
    file_path: str,
    source: str,
    tree: ast.Module,
    import_nodes: list[ast.Import | ast.ImportFrom],
    new_lines: tuple[str, ...],
    skip_lines: frozenset[int],
    rationale: str,
) -> tuple[NominalSourceEdit, ...]:
    """Merge single-line `from mod import A` into an existing single-line `from mod import B` (0 net LOC) when possible."""
    merged = _coalesce_import_lines(new_lines)
    if not merged:
        return ()
    src_lines = source.splitlines(keepends=True)
    existing_by_mod: dict[str, tuple[int, str, list[str]]] = {}
    for im in import_nodes:
        if (
            isinstance(im, ast.ImportFrom)
            and im.level == 0
            and im.module
            and im.lineno == (im.end_lineno or im.lineno)
            and im.lineno not in skip_lines
            and all(a.name != '*' and a.asname is None for a in im.names)
        ):
            raw_ln = src_lines[im.lineno - 1]
            if '(' not in raw_ln and '#' not in raw_ln and ';' not in raw_ln and im.module not in existing_by_mod:
                existing_by_mod[im.module] = (im.lineno, raw_ln[: len(raw_ln) - len(raw_ln.lstrip(' '))], [a.name for a in im.names])
    out_edits: list[NominalSourceEdit] = []
    remaining: list[str] = []
    for line in merged:
        s = line.strip()
        if s.startswith('from ') and ' import ' in s and ' as ' not in s and '(' not in s:
            mod_p, names_p = s[5:].split(' import ', 1)
            mod_k = mod_p.strip()
            if (hit := existing_by_mod.get(mod_k)) is not None:
                ln_no, indent_s, ex_names = hit
                add_names = [n.strip() for n in names_p.split(',') if n.strip() and n.strip() not in ex_names]
                if add_names:
                    comb = [*ex_names, *add_names]
                    out_edits.append(SourceSpanEdit.from_replacement_lines(file_path=file_path, start_line=ln_no, end_line=ln_no, replacement_lines=(f"{indent_s}from {mod_k} import {', '.join(comb)}\n",), rationale=rationale))
                continue
        remaining.append(line)
    if remaining:
        out_edits.append(_append_import_lines_edit(file_path, source, tree, import_nodes, tuple(remaining), skip_lines, rationale))
    return tuple(out_edits)


def _apply_span_replacements_to_lines(src_lines: Sequence[str], replacements: Sequence[tuple[int, int, int, str]], old_name: str) -> dict[int, str]:
    if not replacements: return {}
    by_line: dict[int, list[tuple[int, int, str]]] = {}
    for ln, c0, c1, repl in replacements: by_line.setdefault(ln, []).append((c0, c1, repl))
    out: dict[int, str] = {}
    for ln in sorted(by_line):
        orig = updated = src_lines[ln - 1]
        for c0, c1, repl in sorted(by_line[ln], reverse=True):
            span = updated[c0:c1]
            if span == old_name or span.replace(' ', '') == f'{old_name}.{repl}' or (span.startswith(f'{old_name}[') and span.endswith(']')):
                updated = f'{updated[:c0]}{repl}{updated[c1:]}'
        if updated != orig: out[ln] = updated
    return out


def _lineage_symbols(verdicts, symbol: str, fallback_bases: Sequence[str]) -> list[str]:
    try: return [s for s in verdicts.linearized(symbol) if s != symbol]
    except (ValueError, NeedsInput):
        seen, out, queue = {symbol}, [], list(fallback_bases)
        while queue:
            if (cur := queue.pop(0)) in seen: continue
            seen.add(cur); out.append(cur)
            if (anc := verdicts.ancestor(cur)) is not None: queue.extend(anc.resolved_base_symbols)
        return out


def _class_body_assignments(stmts: Iterable[ast.stmt]) -> tuple[set[str], dict[str, ast.AST]]:
    names, values = set(), {}
    for st in stmts:
        if isinstance(st, ast.Assign):
            for t in st.targets:
                if (nm := name_id(t)) is not None: names.add(nm); values[nm] = st.value
        elif isinstance(st, ast.AnnAssign) and (nm := name_id(st.target)) is not None:
            names.add(nm)
            if st.value is not None: values[nm] = st.value
    return (names, values)


def init_subclass_is_validation_only(fn: ast.FunctionDef) -> bool:
    def _stmt_ok(st: ast.stmt) -> bool:
        match st:
            case ast.Pass() | ast.Raise() | ast.Assert() | ast.Return(value=None): return True
            case ast.Expr(value=ast.Constant(value=str())): return True
            case ast.Expr(value=ast.Call(func=ast.Attribute(value=ast.Call(func=ast.Name(id='super')), attr='__init_subclass__'))): return True
            case ast.If(body=b, orelse=o) | ast.For(body=b, orelse=o): return all(_stmt_ok(s) for s in (*b, *o))
            case ast.Assign(targets=ts) if all(isinstance(t, ast.Name) for t in ts): return True
            case ast.AnnAssign(target=ast.Name()): return True
            case _: return False
    if not all(_stmt_ok(st) for st in fn.body): return False
    return not any(isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in ('append', 'add', 'extend', 'update', 'setdefault', 'register', 'insert', '__setitem__') for n in ast.walk(fn))


def init_subclass_is_non_enumerating(fn: ast.FunctionDef, *, allow_cls_key_table: bool = True) -> bool:
    if init_subclass_is_validation_only(fn): return True
    cls_param = fn.args.args[0].arg if fn.args.args else 'cls'
    opt_in_kws: set[str] = set()
    for kw_arg, kw_def in zip(fn.args.kwonlyargs, fn.args.kw_defaults):
        if isinstance(kw_def, ast.Constant) and (kw_def.value is False or kw_def.value is None):
            opt_in_kws.add(kw_arg.arg)
    cls_dict_locals: set[str] = set()
    checked_nodes: list[ast.AST] = []
    def _stmt_ok(st: ast.stmt) -> bool:
        match st:
            case ast.Pass() | ast.Raise() | ast.Assert() | ast.Return(value=None):
                checked_nodes.append(st); return True
            case ast.Expr(value=ast.Constant(value=str())): return True
            case ast.Expr(value=ast.Call(func=ast.Attribute(value=ast.Call(func=ast.Name(id='super')), attr='__init_subclass__'))): return True
            case ast.If(test=ast.Name(id=kw_id), orelse=[]) if kw_id in opt_in_kws:
                return True
            case ast.If(body=b, orelse=o) | ast.For(body=b, orelse=o):
                if isinstance(st, ast.If): checked_nodes.append(st.test)
                else: checked_nodes.append(st.iter)
                return all(_stmt_ok(s) for s in (*b, *o))
            case ast.Assign(targets=[ast.Subscript(slice=ast.Name(id=key_id))]) if allow_cls_key_table and key_id == cls_param:
                checked_nodes.append(st); return True
            case ast.Assign(targets=[ast.Subscript(value=ast.Name(id=d_id))]) if d_id in cls_dict_locals:
                checked_nodes.append(st); return True
            case ast.Assign(targets=[ast.Attribute(value=ast.Name(id=obj_id))]) if obj_id == cls_param:
                checked_nodes.append(st); return True
            case ast.AnnAssign(target=ast.Attribute(value=ast.Name(id=obj_id))) if obj_id == cls_param:
                checked_nodes.append(st); return True
            case ast.Assign(targets=[ast.Name(id=var_id)], value=ast.Subscript(slice=ast.Name(id=key_id))) if key_id == cls_param:
                cls_dict_locals.add(var_id); checked_nodes.append(st); return True
            case ast.Assign(targets=ts) if all(isinstance(t, ast.Name) for t in ts):
                checked_nodes.append(st); return True
            case ast.AnnAssign(target=ast.Name()):
                checked_nodes.append(st); return True
            case ast.Expr(value=ast.Call(func=ast.Name(id='setattr'), args=[ast.Name(id=obj_id), *_])) if obj_id == cls_param:
                checked_nodes.append(st); return True
            case ast.AugAssign() if not any(isinstance(n, ast.Name) and n.id == cls_param for n in ast.walk(st)):
                checked_nodes.append(st); return True
            case _: return False
    if not all(_stmt_ok(st) for st in fn.body): return False
    return not any(isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in ('append', 'add', 'extend', 'update', 'setdefault', 'register', 'insert') for root in checked_nodes for n in ast.walk(root))


def _ancestor_init_subclass_is_non_enumerating(snapshot: CodemodSourceSnapshot, sym: str, *, allow_cls_key_table: bool = True) -> bool:
    if sym not in snapshot.overlap_class_index.classes_by_symbol: return False
    try: anc_cls = OverlapClass.for_symbol(snapshot, sym)
    except ValueError: return False
    fn = next((st for st in anc_cls.node.body if isinstance(st, ast.FunctionDef) and st.name == '__init_subclass__'), None)
    return fn is not None and init_subclass_is_non_enumerating(fn, allow_cls_key_table=allow_cls_key_table)


def _has_inherited_unimplemented_abstract(snapshot: CodemodSourceSnapshot, mixin: OverlapClass) -> bool:
    try:
        mro = snapshot.class_overlap_verdicts.linearized(mixin.symbol)
    except (ValueError, NeedsInput):
        return False
    seen_concrete: set[str] = set()
    by_sym = snapshot.overlap_class_index.classes_by_symbol
    for sym in mro:
        if sym not in by_sym:
            continue
        ac = OverlapClass.for_symbol(snapshot, sym)
        for st in ac.node.body:
            if isinstance(st, ast.FunctionDef):
                is_abs = any((isinstance(d, ast.Name) and d.id == 'abstractmethod') or (isinstance(d, ast.Attribute) and d.attr == 'abstractmethod') for d in st.decorator_list)
                if is_abs:
                    if st.name not in seen_concrete:
                        return True
                else:
                    seen_concrete.add(st.name)
            elif isinstance(st, ast.Assign) and isinstance(st.value, ast.Call) and ((isinstance(st.value.func, ast.Name) and st.value.func.id == 'abstractmethod') or (isinstance(st.value.func, ast.Attribute) and st.value.func.attr == 'abstractmethod')):
                for tgt in st.targets:
                    if isinstance(tgt, ast.Name) and tgt.id not in seen_concrete:
                        return True
    return False


def _registered_family_refusal_reason(snapshot: CodemodSourceSnapshot, mixin: OverlapClass, *, allow_declared_family: bool = False, allow_value_family: bool = False, allow_autoregister: bool = False) -> str:
    assigned_names, assigned_values = _class_body_assignments(mixin.node.body)
    is_unreg = mixin.facts.is_abstract or ('declared_name' in assigned_values and _is_none_const(assigned_values['declared_name'])) or any(kw.arg == 'declared_name' and _is_none_const(kw.value) for kw in mixin.node.keywords) or _has_inherited_unimplemented_abstract(snapshot, mixin)
    allow_df = allow_declared_family or is_unreg
    reg_bases = (_REGISTERING_FAMILY_BASE_NAMES - _DECLARED_FAMILY_BASE_NAMES) if allow_df else _REGISTERING_FAMILY_BASE_NAMES
    if allow_value_family:
        reg_bases = reg_bases - frozenset({'ValueFamily'})
    if allow_autoregister:
        reg_bases = reg_bases - frozenset({'AutoRegisterMeta', 'KeyedAutoRegistry', 'AutoRegistry'})
    if (mixin.facts.declares_autoregister_meta and not allow_autoregister) or ('__registry__' in assigned_names and not allow_autoregister) or (not allow_declared_family and any(kw.arg == 'affix' for kw in mixin.node.keywords)) or any(b.rsplit('.', 1)[-1] in reg_bases for b in mixin.facts.declared_base_names):
        return f'`{mixin.qualname}` declares a family / registry root and cannot be collapsed.'
    verdicts = snapshot.class_overlap_verdicts
    anc_syms = _lineage_symbols(verdicts, mixin.symbol, mixin.facts.resolved_base_symbols)
    order = (mixin.symbol, *anc_syms)
    cand_names = [*anc_syms, *mixin.facts.declared_base_names]
    autoreg_label = ''
    df_authority_syms: set[str] = set()
    has_df_anc = False
    if allow_df:
        has_df_anc = any(s.rsplit('.', 1)[-1] in _DECLARED_FAMILY_BASE_NAMES for s in (*anc_syms, *mixin.facts.declared_base_names))
        for sym in (mixin.symbol, *anc_syms):
            if sym.rsplit('.', 1)[-1] in _DECLARED_FAMILY_BASE_NAMES or ((anc := verdicts.ancestor(sym)) is not None and any(b.rsplit('.', 1)[-1] in _DECLARED_FAMILY_BASE_NAMES for b in (*anc.declared_base_names, *anc.resolved_base_symbols))):
                df_authority_syms.add(sym)
                has_df_anc = True
    for sym in anc_syms:
        if (anc := verdicts.ancestor(sym)) is None: continue
        if allow_df and anc.simple_name in _DECLARED_FAMILY_BASE_NAMES: continue
        is_df_inter = allow_df and (has_df_anc or sym in df_authority_syms) and not anc.declares_autoregister_meta and not any(b.rsplit('.', 1)[-1] in reg_bases for b in anc.declared_base_names)
        if '__init_subclass__' in anc.method_names and sym not in _STDLIB_INERT_INIT_SUBCLASS_BASES:
            if not (is_df_inter or _ancestor_init_subclass_is_non_enumerating(snapshot, sym) or (anc.simple_name in reg_bases and is_unreg) or ((anc.is_registration_authority or anc.declares_autoregister_meta) and _autoregister_skips_unkeyed_intermediate(snapshot, mixin, order))):
                return f'`{mixin.qualname}` inherits custom `__init_subclass__` from `{sym}`; collapsing it would alter subclass registration hooks.'
        if not autoreg_label and not is_df_inter and not _ancestor_init_subclass_is_non_enumerating(snapshot, sym) and (anc.is_registration_authority or anc.declares_autoregister_meta): autoreg_label = anc.simple_name
        cand_names.extend(anc.declared_base_names)
    if is_unreg: return ''
    for nm in cand_names:
        leaf = nm.rsplit('.', 1)[-1]
        if leaf == 'AutoRegisterMeta':
            if not allow_autoregister:
                autoreg_label = autoreg_label or leaf
        elif leaf in reg_bases: return f'`{mixin.qualname}` is a concrete registered `{leaf}` member (no `declared_name=None` opt-out); collapsing it would delete a registered family member.'
    if not allow_autoregister and (autoreg_label or (mixin.facts.is_registration_authority and not (allow_df and df_authority_syms and not mixin.facts.declares_autoregister_meta))) and not _autoregister_skips_unkeyed_intermediate(snapshot, mixin, order):
        return f"`{mixin.qualname}` is a concrete registered {(f'`{autoreg_label}` ' if autoreg_label else '')}member (no `declared_name=None` opt-out); collapsing it would delete a registered family member."
    return ''


def _open_extension_ancestor_refusal_reason(snapshot: CodemodSourceSnapshot, target: OverlapClass) -> str:
    verdicts = snapshot.class_overlap_verdicts
    for sym in (target.symbol, *_lineage_symbols(verdicts, target.symbol, target.facts.resolved_base_symbols)):
        if (cf := snapshot.overlap_class_index.classes_by_symbol.get(sym) or verdicts.ancestor(sym)) is not None and _declares_open_extension_attr(cf):
            return f'`{target.qualname}` participates in open-extension / entry-point hierarchy `{cf.simple_name}` (declares `{_ENTRY_POINT_GROUP_ATTR}` or open-extension keyword) and cannot be collapsed on single-repository subclass counts alone.'
    return ''


_IDENT_TOKEN_RE = re.compile(r'[A-Za-z_]\w*')
_MODULE_TOKEN_SET_CACHE: dict[tuple[str, str], frozenset[str]] = {}
_MODULE_TOKEN_SET_CACHE_LIMIT = 4096


def _snapshot_modules_by_token(snapshot: CodemodSourceSnapshot) -> Mapping[str, tuple[ParsedModule, ...]]:
    def _build() -> dict[str, tuple[ParsedModule, ...]]:
        by_tok: dict[str, list[ParsedModule]] = {}
        for parsed in snapshot.parsed_modules:
            ck = (parsed.file_path, parsed.source_signature)
            toks = _MODULE_TOKEN_SET_CACHE.get(ck)
            if toks is None:
                toks = frozenset(_IDENT_TOKEN_RE.findall(parsed.source))
                if len(_MODULE_TOKEN_SET_CACHE) >= _MODULE_TOKEN_SET_CACHE_LIMIT:
                    _MODULE_TOKEN_SET_CACHE.clear()
                _MODULE_TOKEN_SET_CACHE[ck] = toks
            for tok in toks:
                if (bucket := by_tok.get(tok)) is not None:
                    bucket.append(parsed)
                else:
                    by_tok[tok] = [parsed]
        return {k: tuple(v) for k, v in by_tok.items()}
    return snapshot.retained_operation_derivation(('snapshot_modules_by_token',), _build)


_STRING_IMPORT_MODULE_CACHE: dict[tuple[str, str], tuple[tuple[int, str], ...]] = {}
_STRING_IMPORT_MODULE_CACHE_LIMIT = 4096


def _string_import_refusal_reason(snapshot: CodemodSourceSnapshot, target_module: str, target_name: str) -> str:
    cands = _snapshot_modules_by_token(snapshot).get(target_name, ())
    if not cands:
        return ''
    mod_pat = f'(?:[A-Za-z_][A-Za-z0-9_]*\\.)*{re.escape(target_module)}'
    imp_re = re.compile(f'\\bfrom\\s+{mod_pat}\\s+import\\b[^\\n;]*\\b{re.escape(target_name)}\\b')
    entry_re = re.compile(f'\\b{mod_pat}:{re.escape(target_name)}\\b')
    for parsed in cands:
        src = parsed.source
        if target_module not in src:
            continue
        if imp_re.search(src) is None and entry_re.search(src) is None:
            continue
        ck = (parsed.file_path, parsed.source_signature)
        str_lits = _STRING_IMPORT_MODULE_CACHE.get(ck)
        if str_lits is None:
            str_lits = tuple(
                (node.lineno, node.value)
                for node in iter_ast_nodes(parsed.module, ast.Constant)
                if isinstance(node.value, str) and (('from ' in node.value and 'import' in node.value) or ':' in node.value)
            )
            if len(_STRING_IMPORT_MODULE_CACHE) >= _STRING_IMPORT_MODULE_CACHE_LIMIT:
                _STRING_IMPORT_MODULE_CACHE.clear()
            _STRING_IMPORT_MODULE_CACHE[ck] = str_lits
        for ln, text in str_lits:
            if target_name in text and target_module in text and (imp_re.search(text) or entry_re.search(text)):
                return f'`{target_name}` is dynamically imported via string literal in `{parsed.file_path}:{ln}` and cannot be safely deleted.'
    return ''


_NON_DIRECT_MOD_CACHE: dict[tuple[str, str], tuple[frozenset[str], Mapping[str, tuple[tuple[int, str, bool], ...]]]] = {}
_NON_DIRECT_MOD_CACHE_LIMIT = 4096


def _module_non_direct_imports(p: ParsedModule) -> tuple[frozenset[str], Mapping[str, tuple[tuple[int, str, bool], ...]]]:
    ck = (p.file_path, p.source_signature)
    cached = _NON_DIRECT_MOD_CACHE.get(ck)
    if cached is not None:
        return cached
    if (tm := as_ast(p.module, ast.Module)) is None:
        entry: tuple[frozenset[str], Mapping[str, tuple[tuple[int, str, bool], ...]]] = (frozenset(), {})
    else:
        b = _bindings_for_parsed_module(p, p.module_name, p.file_path)
        b.collect_module(tm)
        t_ids = {id(n) for n in b.import_nodes}
        by_nm: dict[str, list[tuple[int, str, bool]]] = {}
        for im in iter_ast_nodes(tm, ast.ImportFrom):
            res = b._resolve_import_from_module(im)
            if not res:
                continue
            is_top = id(im) in t_ids
            for a in im.names:
                by_nm.setdefault(a.name, []).append((im.lineno, res, is_top))
        entry = (frozenset(b.local_defs), {k: tuple(v) for k, v in by_nm.items()})
    if len(_NON_DIRECT_MOD_CACHE) >= _NON_DIRECT_MOD_CACHE_LIMIT:
        _NON_DIRECT_MOD_CACHE.clear()
    _NON_DIRECT_MOD_CACHE[ck] = entry
    return entry


def _non_direct_import_refusal_reason(snapshot: CodemodSourceSnapshot, dropped_by_module: dict[str, frozenset[str]], defining_files_by_name: dict[str, str], *, allowed_reexport_modules: frozenset[str] = frozenset(), allow_local_direct_imports: bool = False) -> str:
    if not (all_dropped := frozenset().union(*dropped_by_module.values())): return ''
    def _build_meta():
        parsed_by_mod = {p.module_name: p for p in snapshot.parsed_modules}
        cls_defs_by_name: dict[str, list[tuple[str, str]]] = {}
        for cf in snapshot.overlap_class_index.classes_by_symbol.values():
            cls_defs_by_name.setdefault(cf.simple_name, []).append((cf.file_path, cf.module_name))
        return (parsed_by_mod, cls_defs_by_name)
    parsed_by_mod, cls_defs_by_name = snapshot.retained_operation_derivation(('collapse_mixin_non_direct_meta',), _build_meta)
    by_tok = _snapshot_modules_by_token(snapshot)
    def _mod_match(r: str, t: str) -> bool: return r == t or r.endswith(f'.{t}') or t.endswith(f'.{r}')
    src_mod_by_name = {n: m for m, ns in dropped_by_module.items() for n in ns}
    distinct_defs: dict[str, set[str]] = {n: {m for fp, m in cls_defs_by_name.get(n, ()) if fp != defining_files_by_name.get(n, '')} for n in all_dropped}
    relevant: list[tuple[str, list[tuple[ParsedModule, int, str, bool]]]] = []
    for nm in all_dropped:
        entries: list[tuple[ParsedModule, int, str, bool]] = []
        for p in by_tok.get(nm, ()):
            if 'import' not in p.source:
                continue
            _, by_nm = _module_non_direct_imports(p)
            if (hits := by_nm.get(nm)):
                for ln, res, is_top in hits:
                    entries.append((p, ln, res, is_top))
        if entries:
            relevant.append((nm, entries))
    if not relevant: return ''
    reexport_mods = {n: {m} for n, m in src_mod_by_name.items()}
    changed = True
    while changed:
        changed = False
        for nm, entries in relevant:
            srcs = reexport_mods[nm]
            for p, _ln, res, _is_top in entries:
                if p.module_name not in srcs and any(_mod_match(res, s) for s in srcs):
                    srcs.add(p.module_name); changed = True
    for nm, entries in relevant:
        sm = src_mod_by_name[nm]
        ddefs = distinct_defs[nm]
        rmods = reexport_mods[nm]
        def_fp = defining_files_by_name.get(nm, '')
        for p, ln, res, is_top in entries:
            rp = parsed_by_mod.get(res)
            rp_local = _module_non_direct_imports(rp)[0] if (rp is not None and rp.file_path != def_fp) else frozenset()
            direct_scope_ok = is_top or allow_local_direct_imports
            if (direct_scope_ok and (res == sm or res.endswith(f'.{sm}'))) or any(_mod_match(res, dm) for dm in ddefs) or (rp is not None and rp.file_path != def_fp and nm in rp_local):
                continue
            if direct_scope_ok and allowed_reexport_modules and any(res == arm or res.endswith(f'.{arm}') for arm in allowed_reexport_modules):
                continue
            if any(_mod_match(res, s) for s in rmods):
                return f'`{p.file_path}:{ln}` locally imports `{nm}` from `{res}`; promote or migrate local imports before deleting `{nm}`.' if not is_top else f'`{p.file_path}:{ln}` imports `{nm}` via re-export / prefixed module `{res}` (owner: `{sm}`); deleting `{nm}` would leave `{p.file_path}` broken.'
            if rp is None:
                spkg, rpkg = (sm.split('.', 1)[0] if '.' in sm else ''), (res.split('.', 1)[0] if '.' in res else '')
                sleaf = sm.rsplit('.', 1)[-1]
                if (spkg and rpkg and spkg == rpkg) or (sleaf and sleaf != '__init__' and sleaf == res.rsplit('.', 1)[-1]):
                    return f'`{p.file_path}:{ln}` imports `{nm}` from cross-repo / aliased module `{res}` (owner: `{sm}`); deleting `{nm}` would break `{p.file_path}`.'
    return ''


def _collect_cross_file_imports(mixin_node: ast.ClassDef, mixin_module_name: str, mixin_bindings: _TopLevelBindingsCollector, owner_module_name: str, owner_bindings: _TopLevelBindingsCollector, mixin_name: str, owner_name: str, *, include_decorators: bool = False, carried_keywords: tuple[ast.keyword, ...] | None = None, carried_bases: tuple[ast.expr, ...] | None = None, carried_body: tuple[ast.stmt, ...] | None = None) -> tuple[str, ...]:
    loaded, bound_local = set(), set()
    roots: list[ast.AST] = [*(mixin_node.decorator_list if include_decorators else ()), *(mixin_node.bases if carried_bases is None else carried_bases), *(kw.value for kw in (tuple(k for k in mixin_node.keywords if k.arg == 'metaclass') if carried_keywords is None else carried_keywords)), *(mixin_node.body if carried_body is None else carried_body)]
    for root in roots:
        for node in ast.walk(root):
            match node:
                case ast.Name(): (loaded if is_load_context(node.ctx) else bound_local).add(node.id)
                case ast.arg(): bound_local.add(node.arg)
                case ast.FunctionDef() | ast.AsyncFunctionDef(): bound_local.add(node.name)
    resolved_mod = next((res for imp in owner_bindings.import_nodes if isinstance(imp, ast.ImportFrom) and any(a.name == mixin_name for a in imp.names) and ((res := owner_bindings._resolve_import_from_module(imp)) == mixin_module_name or res.endswith(f'.{mixin_module_name}'))), mixin_module_name)
    out: list[str] = []
    for nm in sorted(loaded - bound_local - owner_bindings.all_bound - {mixin_name, owner_name}):
        if nm in mixin_bindings.import_stmt_by_name:
            if (sl := mixin_bindings.import_stmt_by_name[nm]) not in out: out.append(sl)
        elif nm in mixin_bindings.local_defs:
            NeedsInput.fail_if(owner_module_name in mixin_bindings.imported_modules, f'cross-file mixin `{mixin_name}` uses local symbol `{nm}` from `{mixin_module_name}` which already imports `{owner_module_name}`.', NeededInput.PROOF)
            if (sl := f'from {resolved_mod} import {nm}') not in out: out.append(sl)
    return tuple(out)


def _wrap_overlong_single_line(line: str, *, limit: int = 190) -> str:
    stripped = line.rstrip('\r\n')
    if len(stripped) <= limit or '#' in stripped:
        return line
    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(stripped).readline))
    except (tokenize.TokenError, IndentationError):
        return line
    bracket_stack: list[tuple[int, int, list[int]]] = []
    best_span: tuple[int, int, list[int]] | None = None
    for tok in tokens:
        col = tok.start[1]
        et = tok.exact_type
        if et in (tokenize.LPAR, tokenize.LSQB, tokenize.LBRACE):
            bracket_stack.append((et, col, []))
        elif et == tokenize.COMMA and bracket_stack:
            bracket_stack[-1][2].append(col)
        elif et in (tokenize.RPAR, tokenize.RSQB, tokenize.RBRACE) and bracket_stack:
            open_et, open_col, commas = bracket_stack.pop()
            if open_et == tokenize.LPAR and et == tokenize.RPAR and commas:
                if best_span is None or (col - open_col) > (best_span[1] - best_span[0]):
                    best_span = (open_col, col, commas)
    if best_span is None:
        return line
    open_col, close_col, commas = best_span
    bounds = [open_col, *commas, close_col]
    items = [seg for a, b in zip(bounds, bounds[1:]) if (seg := stripped[a + 1:b].strip())]
    if len(items) < 2:
        return line
    nl = line[len(stripped):] or '\n'
    indent = stripped[:len(stripped) - len(stripped.lstrip())]
    inner_indent = f'{indent}    '
    head = stripped[:open_col + 1]
    tail = stripped[close_col:]
    cand = f'{head}{nl}' + ''.join(f'{inner_indent}{item},{nl}' for item in items) + f'{indent}{tail}{nl}'
    ded = textwrap.dedent(cand)
    probe = f'{ded}def _p(): pass\n' if ded.lstrip().startswith('@') else (f'{ded}    pass\n' if ded.rstrip().endswith(':') else ded)
    try:
        import textwrap as _tw  # local safety if not top-imported
        ast.parse(probe)
    except SyntaxError:
        return line
    return cand


def _wrap_overlong_span_edits(
    edits: Sequence[SourceSpanEdit],
    *,
    limit: int = 190,
) -> tuple[SourceSpanEdit, ...]:
    out: list[SourceSpanEdit] = []
    for edit in edits:
        if any(len(ln.rstrip('\r\n')) > limit for ln in edit.replacement_lines):
            wrapped_lines: list[str] = []
            for ln in edit.replacement_lines:
                wrapped_lines.extend(_wrap_overlong_single_line(ln, limit=limit).splitlines(keepends=True))
            out.append(
                SourceSpanEdit.from_replacement_lines(
                    file_path=edit.file_path,
                    start_line=edit.start_line,
                    end_line=edit.end_line,
                    replacement_lines=tuple(wrapped_lines),
                    rationale=edit.rationale,
                )
            )
        else:
            out.append(edit)
    return tuple(out)


def _is_sole_suite_stmt(im: ast.ImportFrom, parent_by_child: Mapping[int, ast.AST]) -> bool:
    return any(
        getattr(parent, attr, None) == [im]
        for parent in (parent_by_child.get(id(im)),)
        if parent
        for attr in ('body', 'orelse', 'finalbody')
    )


def _prefixed_target_module(from_resolved: str, primary_source_module: str, target_module: str) -> str:
    if not from_resolved.endswith(f'.{primary_source_module}'):
        return target_module
    pfx = from_resolved[: -(len(primary_source_module) + 1)]
    if not pfx or target_module.startswith(f'{pfx}.'):
        return target_module
    return f'{pfx}.{target_module}'


def _imports_target_directly(
    bindings: _TopLevelBindingsCollector,
    raw_im: ast.Import | ast.ImportFrom,
    target_module: str,
    new_name: str,
) -> bool:
    im_top = as_ast(raw_im, ast.ImportFrom)
    if not im_top:
        return False
    res_top = bindings._resolve_import_from_module(im_top)
    if not (res_top == target_module or res_top.endswith(f'.{target_module}')):
        return False
    return any((a.asname or a.name) == new_name and a.name == new_name for a in im_top.names)


def _redirect_consumer_from_imports(
    *,
    file_path: str,
    parsed_source: str,
    tree: ast.Module,
    bindings: _TopLevelBindingsCollector,
    valid_source_modules: Sequence[str],
    primary_source_module: str,
    old_name: str,
    target_module: str,
    new_name: str,
    uses_new_name: bool,
    same_defining_file: bool,
    rationale: str,
) -> tuple[tuple[NominalSourceEdit, ...], bool]:
    matching = [
        im
        for im in iter_ast_nodes(tree, ast.ImportFrom)
        if any(
            (res := bindings._resolve_import_from_module(im)) == vm or res.endswith(f'.{vm}')
            for vm in valid_source_modules
        )
        and any(a.name == old_name for a in im.names)
    ]
    if not matching:
        return ((), False)
    for im in matching:
        NeedsInput.fail_if(
            any(a.name == old_name and a.asname and a.asname != old_name for a in im.names),
            f'`{old_name}` is imported with an alias in `{file_path}`.',
            NeededInput.PROOF,
        )
    already_has_top_new = False
    if new_name in bindings.all_bound:
        if any(_imports_target_directly(bindings, raw_im, target_module, new_name) for raw_im in bindings.import_nodes):
            already_has_top_new = True
        elif uses_new_name:
            raise NeedsInput(
                f'`{file_path}` already binds `{new_name}` to a different symbol; cannot redirect `{old_name}` -> `{new_name}`.',
                NeededInput.PROOF,
            )
    if uses_new_name and bindings.has_conflicting_local_binding(tree, new_name, target_module):
        raise NeedsInput(
            f'`{file_path}` locally binds `{new_name}` to a conflicting symbol; cannot redirect `{old_name}` -> `{new_name}`.',
            NeededInput.PROOF,
        )
    top_import_ids = {id(n) for n in bindings.import_nodes}
    parent_by_child = {id(child): parent for parent in ast.walk(tree) for child in ast.iter_child_nodes(parent)}
    need_new_import = uses_new_name and not already_has_top_new
    ins_top_done = False
    added_top_target_edge = False
    skip_lns: set[int] = set()
    out_edits: list[NominalSourceEdit] = []
    for im in matching:
        s_ln, e_ln = im.lineno, im.end_lineno or im.lineno
        indent = ' ' * im.col_offset
        is_top_im = id(im) in top_import_ids
        mod_spec = f"{'.' * im.level}{im.module or ''}"
        fr = bindings._resolve_import_from_module(im)
        same_mod_as_target = same_defining_file and (fr == target_module or fr.endswith(f'.{target_module}'))
        res_tmod = _prefixed_target_module(fr, primary_source_module, target_module)
        need_here = need_new_import and (not ins_top_done if is_top_im else True)
        if same_mod_as_target and need_here:
            seen_new = any((a.asname or a.name) == new_name and a.name == new_name for a in im.names if a.name != old_name)
            rebuilt: list[ast.alias] = []
            for a in im.names:
                if a.name != old_name:
                    rebuilt.append(a)
                elif not seen_new:
                    rebuilt.append(ast.alias(name=new_name, asname=None))
                    seen_new = True
            rl = _format_from_import_lines(indent, mod_spec, rebuilt)
            if is_top_im:
                ins_top_done = True
        else:
            rem = [a for a in im.names if a.name != old_name]
            rl = _format_from_import_lines(indent, mod_spec, rem)
            if need_here:
                rl.append(f'{indent}from {res_tmod} import {new_name}\n')
                if is_top_im:
                    ins_top_done = True
                if not same_mod_as_target and is_top_im:
                    added_top_target_edge = True
        if not rl and not is_top_im:
            if _is_sole_suite_stmt(im, parent_by_child):
                rl = [f'{indent}pass\n']
        if is_top_im:
            skip_lns.update(range(s_ln, e_ln + 1))
        out_edits.append(
            SourceSpanEdit.from_replacement_lines(
                file_path=file_path,
                start_line=s_ln,
                end_line=e_ln,
                replacement_lines=tuple(rl),
                rationale=rationale,
            )
        )
    if need_new_import and not ins_top_done:
        if any(id(im) in top_import_ids for im in matching):
            fr0 = bindings._resolve_import_from_module(matching[0])
            res_tmod0 = _prefixed_target_module(fr0, primary_source_module, target_module)
            out_edits.append(
                _append_import_lines_edit(
                    file_path,
                    parsed_source,
                    tree,
                    bindings.import_nodes,
                    (f'from {res_tmod0} import {new_name}',),
                    frozenset(skip_lns),
                    rationale,
                )
            )
            if not same_defining_file:
                added_top_target_edge = True
    return (tuple(out_edits), added_top_target_edge)


def _format_from_import_lines(
    indent: str,
    mod_spec: str,
    aliases: Sequence[ast.alias],
    *,
    max_len: int = 118,
) -> list[str]:
    if not aliases:
        return []
    items = [f'{a.name} as {a.asname}' if a.asname else a.name for a in aliases]
    single = f"{indent}from {mod_spec} import {', '.join(items)}\n"
    if len(single) - 1 <= max_len:
        return [single]
    return [
        f'{indent}from {mod_spec} import (\n',
        *(f'{indent}    {item},\n' for item in items),
        f'{indent})\n',
    ]


def _apply_cross_file_import_edits(edits: list[NominalSourceEdit], mixin_module_name: str, owner_file_path: str, owner_source: str, owner_mod: ast.Module, owner_bindings: _TopLevelBindingsCollector, mixin_name: str, imports_to_add: tuple[str, ...], rationale: str) -> None:
    matching = [im for im in owner_bindings.import_nodes if isinstance(im, ast.ImportFrom) and ((res := owner_bindings._resolve_import_from_module(im)) == mixin_module_name or res.endswith(f'.{mixin_module_name}')) and any(a.name == mixin_name for a in im.names)]
    dropped_lines = frozenset(ln for im in matching for ln in range(im.lineno, (im.end_lineno or im.lineno) + 1))
    replace_in_place = bool(imports_to_add and matching) and _import_insertion_line(owner_mod, owner_bindings.import_nodes, dropped_lines) <= 0
    inserted = False
    for im in matching:
        NeedsInput.fail_if(any(a.name == mixin_name and a.asname and a.asname != mixin_name for a in im.names), f'`{mixin_name}` is imported with an alias in `{owner_file_path}`.', NeededInput.PROOF)
        rem = [a for a in im.names if a.name != mixin_name]
        rl = _format_from_import_lines(' ' * im.col_offset, f"{'.' * im.level}{im.module or ''}", rem)
        if replace_in_place and not inserted:
            rl.extend(f'{l}\n' for l in imports_to_add); inserted = True
        edits.append(SourceSpanEdit.from_replacement_lines(file_path=owner_file_path, start_line=im.lineno, end_line=im.end_lineno or im.lineno, replacement_lines=tuple(rl), rationale=rationale))
    if imports_to_add and not inserted:
        edits.append(_append_import_lines_edit(owner_file_path, owner_source, owner_mod, owner_bindings.import_nodes, imports_to_add, dropped_lines, rationale))


class _ScopedRefCollectorBase:
    _isinstance_allowed: bool = True
    def __init__(self, target_name: str, owner_name: str, excluded_ids: frozenset[int], *, in_owner_file: bool, owner_lineno: int, has_future_annotations: bool, owner_end_lineno: int = 0, owner_node_id: int = 0) -> None:
        self._target, self._owner_name, self._excluded = target_name, owner_name, excluded_ids
        self._in_owner_file, self._owner_lineno, self._owner_end_lineno, self._owner_node_id = in_owner_file, owner_lineno, owner_end_lineno or owner_lineno, owner_node_id
        self._has_future_annotations = has_future_annotations
        self._annotation_depth = self._isinstance_type_depth = self._deferred_scope_depth = self._nested_class_depth = self._comprehension_scope_depth = 0
        self._in_owner_class_body = self._in_annotated_metadata = self.unsafe_ref = False
        self.span_replacements: list[tuple[int, int, int, str]] = []
        self.unsafe_reason = ''
    def _precedes_owner_at_import_time(self, lineno: int) -> bool: return self._in_owner_file and self._deferred_scope_depth == 0 and lineno <= self._owner_end_lineno
    def _in_owner_class_body_eval(self) -> bool: return self._in_owner_class_body and self._deferred_scope_depth == 0
    def _is_deferred_annotation(self) -> bool: return self._annotation_depth > 0 and self._has_future_annotations
    def _visit_annotation(self, node: ast.AST) -> None:
        self._annotation_depth += 1
        try: self.visit(node)
        finally: self._annotation_depth -= 1
    def _visit_deferred_body(self, stmts: Sequence[ast.AST]) -> None:
        self._deferred_scope_depth += 1
        try:
            for st in stmts: self.visit(st)
        finally: self._deferred_scope_depth -= 1
    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        for x in (*node.decorator_list, *node.bases, *node.keywords): self.visit(x)
        for tp in node.type_params: self._visit_annotation(tp)
        if self._in_owner_file and id(node) == self._owner_node_id:
            prev, self._in_owner_class_body = self._in_owner_class_body, True
            try:
                for st in node.body: self.visit(st)
            finally: self._in_owner_class_body = prev
        elif self._in_owner_class_body:
            self._nested_class_depth += 1
            try:
                for st in node.body: self.visit(st)
            finally: self._nested_class_depth -= 1
        else:
            for st in node.body: self.visit(st)
    def _visit_comprehension_scope(self, generators: Sequence[ast.comprehension], inner: Sequence[ast.AST]) -> None:
        if generators: self.visit(generators[0].iter)
        self._comprehension_scope_depth += 1
        try:
            for i, g in enumerate(generators):
                if i > 0: self.visit(g.iter)
                self.visit(g.target)
                for c in g.ifs: self.visit(c)
            for it in inner: self.visit(it)
        finally: self._comprehension_scope_depth -= 1
    def _visit_elt_comp(self, node: ast.ListComp | ast.SetComp | ast.GeneratorExp) -> None: self._visit_comprehension_scope(node.generators, (node.elt,))
    visit_ListComp = visit_SetComp = visit_GeneratorExp = _visit_elt_comp
    def visit_DictComp(self, node: ast.DictComp) -> None: self._visit_comprehension_scope(node.generators, (node.key, node.value))
    def _visit_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        for dec in node.decorator_list: self.visit(dec)
        for tp in node.type_params: self._visit_annotation(tp)
        args = node.args
        for ann in (*(a.annotation for a in (*args.posonlyargs, *args.args, *args.kwonlyargs, *(x for x in (args.vararg, args.kwarg) if x is not None))), node.returns):
            if ann is not None: self._visit_annotation(ann)
        for d in (*args.defaults, *(x for x in args.kw_defaults if x is not None)): self.visit(d)
        self._visit_deferred_body(node.body)
    def visit_FunctionDef(self, node: ast.FunctionDef) -> None: self._visit_function(node)
    def visit_Lambda(self, node: ast.Lambda) -> None:
        for d in (*node.args.defaults, *(x for x in node.args.kw_defaults if x is not None)): self.visit(d)
        self._visit_deferred_body((node.body,))
    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        self.visit(node.target); self._visit_annotation(node.annotation)
        if node.value is not None: self.visit(node.value)
    def visit_TypeAlias(self, node: ast.TypeAlias) -> None:
        self.visit(node.name)
        for tp in node.type_params: self._visit_annotation(tp)
        self._visit_annotation(node.value)
    def generic_visit(self, node: ast.AST) -> None:
        for child in ast.iter_child_nodes(node): self.visit(child)
    def visit_Assign(self, node: ast.Assign) -> None: self.generic_visit(node)
    def visit_Attribute(self, node: ast.Attribute) -> None: self.generic_visit(node)
    def visit_Constant(self, node: ast.Constant) -> None: pass
    def visit(self, node: ast.AST) -> None:
        if self.unsafe_ref or id(node) in self._excluded: return
        match node:
            case ast.ClassDef(): self.visit_ClassDef(node)
            case ast.FunctionDef() | ast.AsyncFunctionDef(): self._visit_function(node)
            case ast.Lambda(): self.visit_Lambda(node)
            case ast.ListComp() | ast.SetComp() | ast.GeneratorExp(): self._visit_elt_comp(node)
            case ast.DictComp(): self.visit_DictComp(node)
            case ast.AnnAssign(): self.visit_AnnAssign(node)
            case ast.Assign(): self.visit_Assign(node)
            case ast.TypeAlias(): self.visit_TypeAlias(node)
            case ast.Call(): self.visit_Call(node)
            case ast.Subscript(): self.visit_Subscript(node)
            case ast.Attribute(): self.visit_Attribute(node)
            case ast.Name(): self.visit_Name(node)
            case ast.Constant(): self.visit_Constant(node)
            case _: self.generic_visit(node)
    def _visit_cast_call(self, node: ast.Call) -> None:
        self.visit(node.func); self._visit_annotation(node.args[0])
        for x in (*node.args[1:], *node.keywords): self.visit(x)
    def visit_Call(self, node: ast.Call) -> None:
        tf = name_id(node.func) or (name_id(node.func.value) if isinstance(node.func, ast.Subscript) else None)
        if tf == self._target:
            self.unsafe_ref, self.unsafe_reason = True, f'`{self._target}` is directly instantiated at line {node.lineno}; a concrete instantiated class cannot be collapsed into its subclass.'
            return
        if tf in ('isinstance', 'issubclass') and len(node.args) >= 2:
            self.visit(node.func); self.visit(node.args[0])
            self._isinstance_type_depth += 1
            try: self.visit(node.args[1])
            finally: self._isinstance_type_depth -= 1
            for x in (*node.args[2:], *node.keywords): self.visit(x)
            return
        if tf == 'cast' and len(node.args) >= 2:
            self._visit_cast_call(node); return
        if tf == 'TypeVar' and node.args:
            self.visit(node.func); self.visit(node.args[0])
            for a in node.args[1:]: self._visit_annotation(a)
            for kw in node.keywords:
                if kw.arg == 'bound': self._visit_annotation(kw.value)
                else: self.visit(kw.value)
            return
        if tf == 'super' and node.args and name_id(node.args[0]) == self._target:
            self.unsafe_ref, self.unsafe_reason = True, f'explicit `super({self._target}, ...)` call changes MRO search start.'
            return
        self.generic_visit(node)
    def visit_Subscript(self, node: ast.Subscript) -> None:
        if _base_simple_name(node.value) == 'Annotated':
            self.visit(node.value)
            if (sa := _subscript_args(node)):
                self.visit(sa[0])
                saved = (self._annotation_depth, self._in_annotated_metadata)
                self._annotation_depth, self._in_annotated_metadata = 0, True
                try:
                    for m in sa[1:]: self.visit(m)
                finally: self._annotation_depth, self._in_annotated_metadata = saved
            return
        self.generic_visit(node)
    def visit_Name(self, node: ast.Name) -> None:
        if node.id != self._target: return
        if not is_load_context(node.ctx): self.unsafe_ref = True; return
        if self._in_annotated_metadata:
            self.unsafe_ref, self.unsafe_reason = True, f'`{self._target}` is used as runtime `Annotated[...]` metadata at line {node.lineno} and cannot be collapsed.'
            return
        if self._annotation_depth > 0:
            if not self._has_future_annotations and self._precedes_owner_at_import_time(node.lineno):
                self.unsafe_ref, self.unsafe_reason = True, f'import-time annotation referencing `{self._target}` at line {node.lineno} precedes `{self._owner_name}` (line {self._owner_lineno}).'
                return
            self.span_replacements.append((node.lineno, node.col_offset, node.col_offset + len(node.id), self._owner_name))
            return
        if self._isinstance_type_depth > 0:
            if not self._isinstance_allowed:
                self.unsafe_ref, self.unsafe_reason = True, f'runtime `isinstance`/`issubclass` check against `{self._target}` at line {node.lineno} cannot be safely rewritten to `{self._owner_name}`.'
                return
            if self._precedes_owner_at_import_time(node.lineno):
                self.unsafe_ref, self.unsafe_reason = True, f'import-time type check referencing `{self._target}` at line {node.lineno} precedes `{self._owner_name}` (line {self._owner_lineno}).'
                return
            self.span_replacements.append((node.lineno, node.col_offset, node.col_offset + len(node.id), self._owner_name))
            return
        self.unsafe_ref, self.unsafe_reason = True, f'`{self._target}` is referenced as a runtime value at line {node.lineno}; collapsing it into `{self._owner_name}` would change runtime class identity or break import-time evaluation.'


class _MixinNameRefCollector(_ScopedRefCollectorBase):
    def __init__(self, target_name: str, owner_name: str, excluded_ids: frozenset[int], *, owner_members: frozenset[str], mixin_members: frozenset[str], promoted_base: str, can_use_promoted_base: bool, in_owner_file: bool, owner_lineno: int, has_future_annotations: bool, owner_end_lineno: int = 0, owner_node_id: int = 0, hoisted_mixin_members: frozenset[str] = frozenset(), owner_is_generic: bool = True, owner_fixed_type_args: tuple[str, ...] = (), owner_type_params: tuple[str, ...] = (), owner_defaulted_type_params: frozenset[str] = frozenset(), mixin_type_params: tuple[str, ...] = (), body_type_param_subs: Mapping[str, str] = MappingProxyType({}), owner_preserves_mixin_construction: bool = False, mixin_classmethod_names: frozenset[str] = frozenset()) -> None:
        super().__init__(target_name, owner_name, excluded_ids, in_owner_file=in_owner_file, owner_lineno=owner_lineno, has_future_annotations=has_future_annotations, owner_end_lineno=owner_end_lineno, owner_node_id=owner_node_id)
        self._owner_members, self._mixin_members, self._hoisted_mixin_members = owner_members, mixin_members, hoisted_mixin_members
        self._promoted_base, self._can_use_promoted_base = promoted_base, can_use_promoted_base
        self._owner_is_generic, self._owner_fixed_type_args = owner_is_generic, owner_fixed_type_args
        self._owner_type_params, self._owner_defaulted_type_params = owner_type_params, owner_defaulted_type_params
        self._mixin_type_params, self._body_type_param_subs = mixin_type_params, body_type_param_subs
        self._owner_preserves_mixin_construction = owner_preserves_mixin_construction
        self._mixin_classmethod_names = mixin_classmethod_names
    def _fail(self, reason: str) -> None:
        self.unsafe_ref, self.unsafe_reason = True, reason
    def _projected_generic_subscript(self, caller_args: tuple[str, ...], lineno: int) -> str | None:
        eff_args = tuple(_apply_type_param_substitutions([a], dict(self._body_type_param_subs))[0] for a in caller_args) if self._body_type_param_subs else caller_args
        args_csv = ', '.join(caller_args)
        if not self._owner_fixed_type_args:
            if not self._owner_is_generic: return self._owner_name
            if self._mixin_type_params == self._owner_type_params: return f'{self._owner_name}[{args_csv}]'
            self._fail(f"`{self._target}[{args_csv}]` at line {lineno} cannot be mapped to `{self._owner_name}` type parameter(s) ({', '.join(self._owner_type_params)})."); return None
        if len(caller_args) != len(self._owner_fixed_type_args):
            self._fail(f"`{self._target}[{args_csv}]` at line {lineno} has {len(caller_args)} type argument(s), while `{self._owner_name}` specializes `{self._target}` with {len(self._owner_fixed_type_args)} (`[{', '.join(self._owner_fixed_type_args)}]`)."); return None
        if not self._owner_is_generic:
            if eff_args != self._owner_fixed_type_args:
                self._fail(f"`{self._target}[{args_csv}]` at line {lineno} differs from `{self._owner_name}`'s specialization `[{', '.join(self._owner_fixed_type_args)}]`; collapsing into non-generic `{self._owner_name}` would break generic type arguments."); return None
            return self._owner_name
        if not self._owner_type_params:
            self._fail(f'`{self._target}[{args_csv}]` at line {lineno} cannot be projected onto generic `{self._owner_name}` without explicit owner type parameters.'); return None
        owner_pset, bound_eff, bound_raw = frozenset(self._owner_type_params), {}, {}
        for ba, ra, ea in zip(self._owner_fixed_type_args, caller_args, eff_args, strict=True):
            if ba not in owner_pset: continue
            if (prev := bound_eff.get(ba)) is not None and prev != ea:
                self._fail(f'`{self._target}[{args_csv}]` at line {lineno} binds `{self._owner_name}` type parameter `{ba}` to conflicting arguments `{prev}` and `{ea}`.'); return None
            bound_eff[ba], bound_raw[ba] = ea, ra
        for ba, ea in zip(self._owner_fixed_type_args, eff_args, strict=True):
            if ba not in owner_pset and ea != (_apply_type_param_substitutions([ba], bound_eff)[0] if bound_eff else ba):
                self._fail(f"`{self._target}[{args_csv}]` at line {lineno} differs from `{self._owner_name}`'s specialization `[{', '.join(self._owner_fixed_type_args)}]`; collapsing into `{self._owner_name}` would break generic type arguments."); return None
        proj, skipped_def = [], False
        for param in self._owner_type_params:
            if (rb := bound_raw.get(param)) is not None:
                if skipped_def: self._fail(f'`{self._target}[{args_csv}]` at line {lineno} leaves an earlier defaulted `{self._owner_name}` type parameter unbound before `{param}`.'); return None
                proj.append(rb)
            elif param in self._owner_defaulted_type_params: skipped_def = True
            else: self._fail(f'`{self._target}[{args_csv}]` at line {lineno} does not bind required `{self._owner_name}` type parameter `{param}`.'); return None
        return f"{self._owner_name}[{', '.join(proj)}]" if proj else self._owner_name
    def visit_Subscript(self, node: ast.Subscript) -> None:
        if self._annotation_depth > 0 and name_id(node.value) == self._target and (not self._owner_is_generic or bool(self._owner_fixed_type_args) or (bool(self._mixin_type_params) and self._owner_type_params != self._mixin_type_params)):
            if any(name_id(c) == self._target for c in ast.walk(node.slice)):
                self._fail(f'nested generic subscript referencing `{self._target}` at line {node.lineno} cannot be safely rewritten into `{self._owner_name}`.'); return
            if (repl := self._projected_generic_subscript(tuple(ast.unparse(a) for a in _subscript_args(node)), node.lineno)) is None: return
            if node.end_lineno != node.lineno or node.end_col_offset is None:
                self._fail(f'multiline generic subscript `{self._target}[...]` at line {node.lineno} cannot be safely rewritten into `{self._owner_name}`.'); return
            if not self._has_future_annotations and self._precedes_owner_at_import_time(node.lineno):
                self._fail(f'import-time annotation referencing `{self._target}` at line {node.lineno} precedes `{self._owner_name}` (line {self._owner_lineno}).'); return
            self.span_replacements.append((node.lineno, node.col_offset, node.end_col_offset, repl))
            return
        super().visit_Subscript(node)
    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr == self._target: self._fail(f'attribute reference `.{self._target}` at line {node.lineno} cannot be safely rewritten.'); return
        if name_id(node.value) == self._target:
            can_inh_owner = (
                self._owner_preserves_mixin_construction
                and node.attr not in self._owner_members
                and node.attr not in ('__name__', '__qualname__', '__bases__', '__mro__', '__subclasses__', '__dict__', '__module__', 'declared_name')
            )
            if self._mixin_members and node.attr not in self._mixin_members and not can_inh_owner:
                self._fail(f'`{self._target}.{node.attr}` accesses an inherited member on `{self._target}` (which declares own members); rewriting to `{self._promoted_base or self._owner_name}` would change `cls` and drop or alter fields.'); return
            if not self._in_owner_file and self._annotation_depth == 0 and node.attr not in self._mixin_members and not can_inh_owner:
                self._fail(f'`{self._target}.{node.attr}` is accessed as a runtime class attribute from an external module at line {node.lineno}; collapsing `{self._target}` into `{self._owner_name}` would change runtime class identity or callers.'); return
            if self._promoted_base and self._can_use_promoted_base and node.attr not in self._mixin_members:
                self.span_replacements.append((node.value.lineno, node.value.col_offset, node.value.col_offset + len(self._target), self._promoted_base)); return
            if not self._owner_preserves_mixin_construction and node.attr in self._mixin_classmethod_names:
                self._fail(f'`{self._target}.{node.attr}` invokes a classmethod on `{self._target}` while `{self._owner_name}` alters construction signature; rewriting to `{self._owner_name}.{node.attr}` would bind `cls={self._owner_name}`.'); return
            if node.attr in self._owner_members:
                self._fail(f'`{self._target}.{node.attr}` targets a member overridden by `{self._owner_name}` and cannot be rewritten to `{self._owner_name}.{node.attr}`.'); return
            if not self._is_deferred_annotation():
                if self._in_owner_class_body_eval():
                    if node.attr in self._hoisted_mixin_members and is_load_context(node.ctx) and self._nested_class_depth == 0 and self._comprehension_scope_depth == 0 and node.lineno == node.end_lineno and node.end_col_offset:
                        self.span_replacements.append((node.lineno, node.col_offset, node.end_col_offset, node.attr)); return
                    self._fail(f'class-body attribute access `{self._target}.{node.attr}` at line {node.lineno} inside `{self._owner_name}` cannot be safely rewritten before `{self._owner_name}` is bound.'); return
                if self._precedes_owner_at_import_time(node.lineno):
                    self._fail(f'import-time attribute access `{self._target}.{node.attr}` at line {node.lineno} precedes `{self._owner_name}` (line {self._owner_lineno}).'); return
            self.span_replacements.append((node.value.lineno, node.value.col_offset, node.value.col_offset + len(self._target), self._owner_name))
            return
        self.generic_visit(node)


def _apply_type_param_substitutions(lines: list[str], substitutions: dict[str, str]) -> list[str]:
    if not substitutions or not lines: return lines
    pat = re.compile('\\b(' + '|'.join(re.escape(k) for k in sorted(substitutions, key=len, reverse=True)) + ')\\b')
    return [pat.sub(lambda m: substitutions[m.group(1)], line) for line in lines]


def _super_calls_in_stmts(roots: Sequence[ast.AST]) -> tuple[bool, set[str]]:
    has_super, attrs = False, set()
    stack: list[ast.AST] = list(roots)
    while stack:
        node = stack.pop()
        if isinstance(node, ast.ClassDef): continue
        if isinstance(node, ast.Call) and name_id(node.func) == 'super': has_super = True
        elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Call) and name_id(node.value.func) == 'super':
            has_super = True; attrs.add(node.attr)
        stack.extend(ast.iter_child_nodes(node))
    return (has_super, attrs)


def _reconcile_mixin_decorators(mixin: OverlapClass, mixin_source: str, owner: OverlapClass, owner_member_names: frozenset[str]) -> tuple[tuple[str, ...], bool, bool | None]:
    if not mixin.node.decorator_list: return ((), False, None)
    owner_texts = {ast.unparse(d) for d in owner.node.decorator_list}
    owner_leaves = {_decorator_leaf_name(d) for d in owner.node.decorator_list}
    mixin_dc, extra_xfer = [], []
    for dec in mixin.node.decorator_list:
        if _is_dataclass_decorator(dec): mixin_dc.append(dec)
        elif ast.unparse(dec) not in owner_texts:
            if (leaf := _decorator_leaf_name(dec)) in _TRANSFERABLE_CLASS_DECORATORS:
                if leaf not in owner_leaves: extra_xfer.append(dec)
            else: raise NeedsInput(f'`{mixin.qualname}` carries class decorator `@{ast.unparse(dec)}` that is not present on `{owner.qualname}`.', NeededInput.PROOF)
    src_lines, indent = mixin_source.splitlines(keepends=True), ' ' * owner.node.col_offset
    def _dec_lines(decs: list[ast.expr]) -> tuple[str, ...]:
        return tuple(ln for d in decs for ln in reindent_source_lines(src_lines[d.lineno - 1:d.end_lineno or d.lineno], indent))
    extra_lines = _dec_lines(extra_xfer)
    if not mixin_dc: return (extra_lines, False, None)
    def _parse_dc_opts(d: ast.expr) -> dict[str, bool] | None:
        if _decorator_leaf_name(d) != 'dataclass': return None
        if not isinstance(d, ast.Call): return dict(_DATACLASS_DEFAULTS)
        if d.args or (ks := CallKeywords.of(d.keywords)).splats: return None
        opts = dict(_DATACLASS_DEFAULTS)
        for kw in ks.named:
            if kw.name not in opts or (fl := constant_bool(kw.value)) is None: return None
            opts[kw.name] = fl
        return opts
    if (owner_dc := [d for d in owner.node.decorator_list if _is_dataclass_decorator(d)]):
        owner_dc_texts, owner_opts = {ast.unparse(d) for d in owner_dc}, _parse_dc_opts(owner_dc[-1])
        mixin_has_fields = any(isinstance(st, ast.AnnAssign) and not (_ast_leaf_name(st.annotation) == 'KW_ONLY' or (isinstance(st.annotation, ast.Subscript) and _ast_leaf_name(st.annotation.value) == 'ClassVar')) for st in mixin.node.body)
        force_kw_only: bool | None = None
        for dec in mixin_dc:
            if ast.unparse(dec) in owner_dc_texts: continue
            m_opts = _parse_dc_opts(dec)
            NeedsInput.fail_if(owner_opts is None or m_opts is None, f'`{mixin.qualname}` uses `@{ast.unparse(dec)}` while `{owner.qualname}` uses incompatible dataclass decorator(s); align dataclass options before collapsing.', NeededInput.PROOF)
            bad = [k for k in ('frozen', 'eq', 'order', 'repr', 'init', 'match_args', 'unsafe_hash', 'weakref_slot') if m_opts[k] != owner_opts[k]]
            if (m_opts['slots'] and not owner_opts['slots']) or (owner_opts['slots'] and not m_opts['slots'] and _has_self_attribute_mutation(mixin.node)): bad.append('slots')
            if m_opts['kw_only'] != owner_opts['kw_only'] and mixin_has_fields:
                force_kw_only = bool(m_opts['kw_only'])
            NeedsInput.fail_if(bad, f"`{mixin.qualname}` uses `@{ast.unparse(dec)}` while `{owner.qualname}` uses incompatible dataclass option(s) ({', '.join(bad)}); align dataclass options before collapsing.", NeededInput.PROOF)
        return (extra_lines, False, force_kw_only)
    NeedsInput.fail_if(_has_annassign_fields(owner.node), f'`{mixin.qualname}` is a dataclass while `{owner.qualname}` declares undecorated annotated attributes; transferring `@dataclass` would turn them into dataclass fields.', NeededInput.PROOF)
    NeedsInput.fail_if((conf := sorted(owner_member_names & _DATACLASS_GENERATED_DUNDERS)), f"`{mixin.qualname}` is a dataclass while `{owner.qualname}` defines {', '.join(conf)}; verify dataclass interaction before collapsing.", NeededInput.PROOF)
    NeedsInput.fail_if(any(_dataclass_restricts_instance_writes(d) for d in mixin_dc) and _has_self_attribute_mutation(owner.node), f'`{mixin.qualname}` uses frozen/slots dataclass semantics while `{owner.qualname}` mutates attributes on `self`.', NeededInput.PROOF)
    return ((*extra_lines, *_dec_lines(mixin_dc)), True, None)


def _is_classmethod_wrapper(expr: ast.expr | None) -> bool:
    if not expr:
        return False
    call = as_ast(expr, ast.Call)
    return bool(call and _ast_leaf_name(call.func) == 'classmethod')


def _declared_classmethod_names(node: ast.ClassDef) -> frozenset[str]:
    names: set[str] = set()
    for st in node.body:
        fn_st = as_ast(st, ast.FunctionDef) or as_ast(st, ast.AsyncFunctionDef)
        if fn_st and any(_decorator_leaf_name(d) == 'classmethod' for d in fn_st.decorator_list):
            names.add(fn_st.name)
            continue
        asgn = as_ast(st, ast.Assign)
        if asgn and _is_classmethod_wrapper(asgn.value):
            for tgt in asgn.targets:
                if (nm_t := as_ast(tgt, ast.Name)):
                    names.add(nm_t.id)
            continue
        ann_asgn = as_ast(st, ast.AnnAssign)
        if ann_asgn and _is_classmethod_wrapper(ann_asgn.value):
            if (nm_a := as_ast(ann_asgn.target, ast.Name)):
                names.add(nm_a.id)
    return frozenset(names)


def _class_body_stmt_shares_line(cls_node: ast.ClassDef, body: Sequence[ast.stmt], idx: int) -> bool:
    st = body[idx]
    s_ln = statement_start_line(st)
    e_ln = st.end_lineno or st.lineno
    hdr_end = max(
        (cls_node.lineno, *(h.end_lineno or h.lineno for h in (*cls_node.decorator_list, *cls_node.bases, *(kw.value for kw in cls_node.keywords))))
    )
    if s_ln <= hdr_end:
        return True
    if idx > 0 and (body[idx - 1].end_lineno or body[idx - 1].lineno) >= s_ln:
        return True
    if idx + 1 < len(body) and statement_start_line(body[idx + 1]) <= e_ln:
        return True
    return False


def _slice_exact_stmt_lines(
    st: ast.stmt,
    orig_src_lines: Sequence[str],
    target_indent: str,
    span_replacements: Sequence[tuple[int, int, int, str]] = (),
) -> list[str]:
    s_ln = statement_start_line(st)
    e_ln = st.end_lineno or st.lineno
    ecs = end_column_offsets(st)
    NeedsInput.fail_if(not ecs, f'statement at line {s_ln} lacks end_col_offset needed to split shared line.', NeededInput.PROOF)
    end_col = ecs[0]
    start_col = st.col_offset
    if s_ln == e_ln:
        raw_b = orig_src_lines[s_ln - 1].encode('utf-8')
        in_stmt = [
            (c0 - start_col, c1 - start_col, repl)
            for ln, c0, c1, repl in span_replacements
            if ln == s_ln and start_col <= c0 and c1 <= end_col
        ]
        seg_b = raw_b[start_col:end_col]
        for sc0, sc1, repl in sorted(in_stmt, key=lambda x: x[0], reverse=True):
            seg_b = seg_b[:sc0] + repl.encode('utf-8') + seg_b[sc1:]
        return [f'{target_indent}{seg_b.decode("utf-8").strip()}\n']
    seg_lines: list[str] = []
    for ln in range(s_ln, e_ln + 1):
        raw_b = orig_src_lines[ln - 1].encode('utf-8')
        lo = start_col if ln == s_ln else 0
        hi = end_col if ln == e_ln else len(raw_b)
        in_ln = [
            (c0 - lo, c1 - lo, repl)
            for r_ln, c0, c1, repl in span_replacements
            if r_ln == ln and lo <= c0 and c1 <= hi
        ]
        part_b = raw_b[lo:hi]
        for sc0, sc1, repl in sorted(in_ln, key=lambda x: x[0], reverse=True):
            part_b = part_b[:sc0] + repl.encode('utf-8') + part_b[sc1:]
        txt = part_b.decode('utf-8')
        if ln == s_ln:
            txt = f"{' ' * start_col}{txt.lstrip()}"
        if not txt.endswith('\n'):
            txt = f'{txt}\n'
        seg_lines.append(txt)
    return reindent_source_lines(seg_lines, target_indent)


def _following_attr_doc(body: Sequence[ast.stmt], idx: int) -> ast.stmt | None:
    return body[idx + 1] if isinstance(body[idx], (ast.AnnAssign, ast.Assign)) and idx + 1 < len(body) and _is_string_expr_stmt(body[idx + 1]) else None


def _unannotated_class_assign_names(cls_node: ast.ClassDef) -> frozenset[str]:
    annotated: set[str] = set()
    assigned: set[str] = set()
    for st in cls_node.body:
        if (ann_st := as_ast(st, ast.AnnAssign)) and (nm_a := name_id(ann_st.target)):
            annotated.add(nm_a)
        elif assign_st := as_ast(st, ast.Assign):
            for tgt in assign_st.targets:
                if nm_t := name_id(tgt):
                    assigned.add(nm_t)
    return frozenset(assigned - annotated)


def _preserved_owner_classvar_ann(st: ast.stmt, nm: str, owner_unannotated_assigns: frozenset[str]) -> ast.AnnAssign | None:
    if nm not in owner_unannotated_assigns:
        return None
    ann_st = as_ast(st, ast.AnnAssign)
    if ann_st and is_classvar_annotation(ann_st.annotation):
        return ann_st
    return None


def _kept_mixin_body_statements(mixin_node: ast.ClassDef, owner_members: frozenset[str], inherited_concrete: frozenset[str], *, owner_unannotated_assigns: frozenset[str] = frozenset()) -> tuple[ast.stmt, ...]:
    kept: list[ast.stmt] = []
    skip: set[int] = set()
    body = mixin_node.body
    for i, st in enumerate(body):
        if i in skip:
            continue
        if _is_docstring_or_pass(st, i) or _is_empty_slots_stmt(st):
            continue
        if (nm := _statement_name(st)):
            if nm in owner_members:
                if _following_attr_doc(body, i): skip.add(i + 1)
                if ann_st := _preserved_owner_classvar_ann(st, nm, owner_unannotated_assigns):
                    kept.append(ast.AnnAssign(target=ann_st.target, annotation=ann_st.annotation, simple=1))
                continue
            if nm in inherited_concrete and _is_abstractmethod_stmt(st): continue
        kept.append(st)
    return tuple(kept)


def _mark_dataclass_field_kw_only(st: ast.AnnAssign, reind: list[str], kw_only: bool) -> list[str]:
    if _ast_leaf_name(st.annotation) == 'KW_ONLY' or is_classvar_annotation(st.annotation): return reind
    kw_lit = 'True' if kw_only else 'False'
    if isinstance(st.value, ast.Call) and _ast_leaf_name(st.value.func) == 'field':
        if any(kw.arg == 'kw_only' for kw in st.value.keywords): return reind
        joined = ''.join(reind)
        idx = joined.find('field(')
        if idx >= 0: return [joined[:idx + 6] + f'kw_only={kw_lit}, ' + joined[idx + 6:]]
        return reind
    if len(reind) != 1: raise NeedsInput(f'multiline dataclass field `{ast.unparse(st.target)}` cannot be rewritten with `kw_only={kw_lit}`.', NeededInput.PROOF)
    line = reind[0].rstrip('\r\n')
    indent = ' ' * (len(line) - len(line.lstrip(' ')))
    ann_src = ast.unparse(st.annotation)
    if st.value is None: return [f'{indent}{ast.unparse(st.target)}: {ann_src} = field(kw_only={kw_lit})\n']
    return [f'{indent}{ast.unparse(st.target)}: {ann_src} = field(default={ast.unparse(st.value)}, kw_only={kw_lit})\n']


def _extract_mixin_member_lines(mixin_node: ast.ClassDef, mixin_source: str, owner_members: frozenset[str], owner_indent: str, *, inherited_concrete: frozenset[str], self_ref_reps: Sequence[tuple[int, int, int, str]], mixin_name: str, hoisted_owner_fields: Mapping[str, list[str]], type_param_subs: dict[str, str], force_field_kw_only: bool | None = None, owner_unannotated_assigns: frozenset[str] = frozenset()) -> tuple[list[str], list[str]]:
    orig_src_lines = mixin_source.splitlines(keepends=True)
    src_lines = list(orig_src_lines)
    if self_ref_reps and mixin_name:
        for ln, upd in _apply_span_replacements_to_lines(src_lines, self_ref_reps, mixin_name).items(): src_lines[ln - 1] = upd
    field_blocks, other_blocks, skip, body = [], [], set(), mixin_node.body
    prev_end = mixin_node.lineno
    for i, st in enumerate(body):
        st_end = st.end_lineno or st.lineno
        if i in skip: prev_end = max(prev_end, st_end); continue
        min_c, prev_end = prev_end + 1, max(prev_end, st_end)
        if _is_docstring_or_pass(st, i) or _is_empty_slots_stmt(st): continue
        attr_doc = _following_attr_doc(body, i)
        if (nm := _statement_name(st)):
            if nm in hoisted_owner_fields and isinstance(st, (ast.AnnAssign, ast.Assign)):
                field_blocks.append(list(hoisted_owner_fields[nm]))
                if attr_doc: skip.add(i + 1)
                continue
            if nm in owner_members:
                if attr_doc: skip.add(i + 1)
                if ann_st := _preserved_owner_classvar_ann(st, nm, owner_unannotated_assigns):
                    ann_line = f'{owner_indent}{nm}: {ast.unparse(ann_st.annotation)}\n'
                    if type_param_subs:
                        ann_line = _apply_type_param_substitutions([ann_line], type_param_subs)[0]
                    field_blocks.append([ann_line])
                continue
            if nm in inherited_concrete and _is_abstractmethod_stmt(st): continue
        if _class_body_stmt_shares_line(mixin_node, body, i):
            reind = _slice_exact_stmt_lines(st, orig_src_lines, owner_indent, self_ref_reps)
            if attr_doc:
                doc_lines = _slice_exact_stmt_lines(attr_doc, orig_src_lines, owner_indent, self_ref_reps)
                prev_end = max(prev_end, attr_doc.end_lineno or attr_doc.lineno)
                skip.add(i + 1)
            else:
                doc_lines = []
        else:
            s_ln = statement_start_line(st)
            if min_c < s_ln <= len(src_lines):
                st_indent = len(src_lines[s_ln - 1]) - len(src_lines[s_ln - 1].lstrip(' '))
                while s_ln - 1 >= min_c:
                    cand = src_lines[s_ln - 2]
                    if not cand.lstrip(' ').startswith('#') or len(cand) - len(cand.lstrip(' ')) != st_indent:
                        break
                    s_ln -= 1
            e_ln = st_end
            if attr_doc:
                e_ln = attr_doc.end_lineno or attr_doc.lineno
                prev_end = max(prev_end, e_ln); skip.add(i + 1)
            reind = reindent_source_lines(src_lines[s_ln - 1:e_ln], owner_indent)
            doc_lines = []
        if not reind: continue
        if type_param_subs: reind = _apply_type_param_substitutions(reind, type_param_subs)
        if force_field_kw_only is not None and isinstance(st, ast.AnnAssign): reind = _mark_dataclass_field_kw_only(st, reind, force_field_kw_only)
        if doc_lines: reind = [*reind, *doc_lines]
        (field_blocks if isinstance(st, (ast.AnnAssign, ast.Assign)) else other_blocks).append(reind)
    fields_out = [ln for b in field_blocks for ln in b]
    other_out: list[str] = []
    for idx, b in enumerate(other_blocks):
        if idx > 0: other_out.append('\n')
        other_out.extend(b)
    return (fields_out, other_out)


def _plan_cooperative_super_inlines(
    mixin: OverlapClass,
    mixin_source: str,
    owner: OverlapClass,
    owner_source: str,
    *,
    type_param_subs: dict[str, str],
    self_ref_reps: Sequence[tuple[int, int, int, str]],
    mixin_name: str,
    hierarchy_members: frozenset[str] = frozenset(),
) -> tuple[tuple[tuple[int, int, tuple[str, ...]], ...], tuple[ast.stmt, ...], list[str], frozenset[str]]:
    mixin_methods = {st.name: st for st in mixin.node.body if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef))}
    if not mixin_methods:
        return ((), (), [], frozenset())
    owner_lines, mixin_lines = owner_source.splitlines(keepends=True), mixin_source.splitlines(keepends=True)
    if self_ref_reps and mixin_name:
        for ln, upd in _apply_span_replacements_to_lines(mixin_lines, self_ref_reps, mixin_name).items():
            mixin_lines[ln - 1] = upd

    def _exact_src(lines: Sequence[str], node: ast.expr) -> str:
        elns, ecols = end_line_numbers(node), end_column_offsets(node)
        if not elns or not ecols:
            return ast.unparse(node)
        if node.lineno == elns[0]:
            return lines[node.lineno - 1].encode('utf-8')[node.col_offset : ecols[0]].decode('utf-8')
        return ''.join(
            [
                lines[node.lineno - 1].encode('utf-8')[node.col_offset :].decode('utf-8'),
                *lines[node.lineno : elns[0] - 1],
                lines[elns[0] - 1].encode('utf-8')[: ecols[0]].decode('utf-8'),
            ]
        )

    inline_spans: list[tuple[int, int, tuple[str, ...]]] = []
    inlined_stmts: list[ast.stmt] = []
    helper_other_lines: list[str] = []
    intercepted_names: set[str] = set()
    used_helpers: set[str] = set(hierarchy_members) | _declared_member_names(owner.node) | _declared_member_names(mixin.node)

    def _try_stmt_inline(
        owner_fn: ast.FunctionDef | ast.AsyncFunctionDef,
        mixin_fn: ast.FunctionDef | ast.AsyncFunctionDef,
        refusal: str,
    ) -> tuple[tuple[int, int, tuple[str, ...]], list[ast.stmt]]:
        is_async = isinstance(owner_fn, ast.AsyncFunctionDef)
        NeedsInput.fail_if(is_async != isinstance(mixin_fn, ast.AsyncFunctionDef) or bool(mixin_fn.decorator_list), refusal, NeededInput.PROOF)
        super_cnt, st_stack = 0, list(owner_fn.body)
        while st_stack:
            if isinstance((cur := st_stack.pop()), (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if isinstance(cur, ast.Call) and name_id(cur.func) == 'super':
                super_cnt += 1
            st_stack.extend(ast.iter_child_nodes(cur))
        NeedsInput.fail_if(super_cnt != 1, refusal, NeededInput.PROOF)
        matched_stmt = matched_call = None
        match_kind = ''
        assign_target_src = ''
        for b_st in owner_fn.body:
            if isinstance(b_st, ast.Expr):
                t = b_st.value.value if (is_async and isinstance(b_st.value, ast.Await)) else b_st.value
                mk = 'expr'
            elif isinstance(b_st, ast.Return) and b_st.value is not None:
                t = b_st.value.value if (is_async and isinstance(b_st.value, ast.Await)) else b_st.value
                mk = 'return'
            elif isinstance(b_st, ast.Assign) and len(b_st.targets) == 1 and isinstance(b_st.targets[0], ast.Name):
                t = b_st.value.value if (is_async and isinstance(b_st.value, ast.Await)) else b_st.value
                mk = 'assign'
            else:
                continue
            if (
                isinstance(t, ast.Call)
                and isinstance(t.func, ast.Attribute)
                and t.func.attr == owner_fn.name
                and isinstance(t.func.value, ast.Call)
                and name_id(t.func.value.func) == 'super'
                and not t.func.value.args
                and not t.func.value.keywords
            ):
                matched_stmt, matched_call, match_kind = b_st, t, mk
                if mk == 'assign' and isinstance(b_st, ast.Assign) and isinstance(b_st.targets[0], ast.Name):
                    assign_target_src = b_st.targets[0].id
                break
        NeedsInput.fail_if(matched_stmt is None or matched_call is None, refusal, NeededInput.PROOF)
        assert matched_stmt is not None and matched_call is not None
        body_stmts = [st for i, st in enumerate(mixin_fn.body) if not _is_docstring_or_pass(st, i)]
        trailing_ret = (
            body_stmts[-1]
            if (match_kind in ('return', 'assign') and body_stmts and isinstance(body_stmts[-1], ast.Return) and body_stmts[-1].value is not None)
            else None
        )
        if match_kind in ('return', 'assign'):
            NeedsInput.fail_if(trailing_ret is None, refusal, NeededInput.PROOF)
        mixin_written: set[str] = set()
        m_stack: list[ast.AST] = list(body_stmts)
        while m_stack:
            if isinstance((cur := m_stack.pop()), (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                mixin_written.add(cur.name)
                continue
            if isinstance(cur, ast.Return):
                NeedsInput.fail_if(cur is not trailing_ret, refusal, NeededInput.PROOF)
            else:
                NeedsInput.fail_if(isinstance(cur, (ast.Yield, ast.YieldFrom, ast.Nonlocal, ast.Global)), refusal, NeededInput.PROOF)
            if isinstance(cur, ast.Name) and is_write_context(cur.ctx):
                mixin_written.add(cur.id)
            m_stack.extend(ast.iter_child_nodes(cur))
        args = mixin_fn.args
        all_pos = [*args.posonlyargs, *args.args]
        NeedsInput.fail_if(
            bool(variadic_parameters(args))
            or not all_pos
            or any(isinstance(a, ast.Starred) for a in matched_call.args)
            or (kw_s := CallKeywords.of(matched_call.keywords)).splats
            or len(matched_call.args) > len(all_pos) - 1,
            refusal,
            NeededInput.PROOF,
        )
        params_pos, posonly_names = all_pos[1:], {a.arg for a in args.posonlyargs[1:]}
        defaults = {p.arg: d for p, d in zip(params_pos[-len(args.defaults) :], args.defaults)} if args.defaults else {}
        defaults.update({p.arg: d for p, d in zip(args.kwonlyargs, args.kw_defaults) if d is not None})
        all_params = [*params_pos, *args.kwonlyargs]
        bound: dict[str, tuple[ast.expr, str]] = {p.arg: (a, _exact_src(owner_lines, a)) for p, a in zip(params_pos, matched_call.args)}
        kw_allowed = {p.arg for p in all_params if p.arg not in posonly_names}
        for kw in kw_s.named:
            NeedsInput.fail_if(kw.name not in kw_allowed or kw.name in bound, refusal, NeededInput.PROOF)
            bound[kw.name] = (kw.value, _exact_src(owner_lines, kw.value))
        for p in all_params:
            if p.arg not in bound:
                d_node = NeedsInput.require_some(defaults.get(p.arg), refusal, NeededInput.PROOF)
                bound[p.arg] = (d_node, _exact_src(mixin_lines, d_node))
        mixin_self = all_pos[0].arg
        owner_pos = [*owner_fn.args.posonlyargs, *owner_fn.args.args]
        owner_self = owner_pos[0].arg if owner_pos else 'self'
        owner_all = {
            a.arg
            for a in (*owner_fn.args.posonlyargs, *owner_fn.args.args, *owner_fn.args.kwonlyargs, *variadic_parameters(owner_fn.args))
        }
        o_stack: list[ast.AST] = list(owner_fn.body)
        while o_stack:
            if isinstance((cur := o_stack.pop()), (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                owner_all.add(cur.name)
                continue
            if isinstance(cur, ast.Name):
                owner_all.add(cur.id)
            o_stack.extend(ast.iter_child_nodes(cur))
        NeedsInput.fail_if(bool(mixin_written & owner_all), refusal, NeededInput.PROOF)
        read_counts: dict[str, int] = {}
        r_stack: list[ast.AST] = list(body_stmts)
        while r_stack:
            if isinstance((cur := r_stack.pop()), (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if isinstance(cur, ast.Name) and cur.id in bound and is_load_context(cur.ctx):
                read_counts[cur.id] = read_counts.get(cur.id, 0) + 1
            r_stack.extend(ast.iter_child_nodes(cur))
        stmt_indent, temp_lines, name_subst, taken = (
            ' ' * matched_stmt.col_offset,
            [],
            ({mixin_self: owner_self} if mixin_self != owner_self else {}),
            owner_all | mixin_written,
        )
        for pname, (pexpr, ptext) in bound.items():
            if ptext == pname:
                continue
            if (
                isinstance(pexpr, (ast.Name, ast.Constant))
                or (isinstance(pexpr, ast.Attribute) and isinstance(pexpr.value, ast.Name))
                or read_counts.get(pname, 0) <= 1
            ):
                name_subst[pname] = ptext
            else:
                NeedsInput.fail_if((tmp := f'_{mixin.facts.simple_name.lower()}_{pname}') in taken, refusal, NeededInput.PROOF)
                taken.add(tmp)
                temp_lines.append(f'{stmt_indent}{tmp} = {ptext}\n')
                name_subst[pname] = tmp
        spliced = list(temp_lines)
        if body_stmts:
            bs_ln = statement_start_line(body_stmts[0])
            block = list(mixin_lines[bs_ln - 1 : body_stmts[-1].end_lineno or body_stmts[-1].lineno])
            if name_subst:
                by_ln: dict[int, list[tuple[int, int, str]]] = {}
                ns_stack: list[ast.AST] = list(body_stmts)
                while ns_stack:
                    if isinstance((cur := ns_stack.pop()), (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                        continue
                    if isinstance(cur, ast.Name) and cur.id in name_subst:
                        if is_load_context(cur.ctx) and (ec := end_column_offsets(cur)):
                            by_ln.setdefault(cur.lineno, []).append((cur.col_offset, ec[0], name_subst[cur.id]))
                        continue
                    ns_stack.extend(ast.iter_child_nodes(cur))
                for ln, reps in by_ln.items():
                    raw_b = block[ln - bs_ln].encode('utf-8')
                    for c0, c1, txt in sorted(reps, key=lambda x: x[0], reverse=True):
                        raw_b = raw_b[:c0] + txt.encode('utf-8') + raw_b[c1:]
                    block[ln - bs_ln] = raw_b.decode('utf-8')
            if bs_ln == mixin_fn.lineno and block:
                raw_first = block[0].encode('utf-8')[body_stmts[0].col_offset :].decode('utf-8')
                block[0] = raw_first if raw_first.endswith('\n') else f'{raw_first}\n'
            if match_kind == 'assign' and trailing_ret is not None:
                ret_idx = trailing_ret.lineno - bs_ln
                ret_line = block[ret_idx]
                ret_pos = ret_line.find('return ')
                NeedsInput.fail_if(ret_pos < 0, refusal, NeededInput.PROOF)
                block[ret_idx] = ret_line[:ret_pos] + f'{assign_target_src} = ' + ret_line[ret_pos + 7 :]
            spliced.extend(_apply_type_param_substitutions(reindent_source_lines(block, stmt_indent), type_param_subs))
        elif len(owner_fn.body) == 1:
            spliced.append(f'{stmt_indent}pass\n')
        if matched_stmt.lineno == owner_fn.lineno:
            o_hdr = owner_lines[owner_fn.lineno - 1].encode('utf-8')[: matched_stmt.col_offset].decode('utf-8').rstrip() + '\n'
            o_body_indent = ' ' * (owner_fn.col_offset + 4)
            spliced = [o_hdr, *reindent_source_lines(spliced, o_body_indent)]
        return ((statement_start_line(matched_stmt), matched_stmt.end_lineno or matched_stmt.lineno, tuple(spliced)), body_stmts)

    for owner_fn in owner.node.body:
        if not isinstance(owner_fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        has_super, super_attrs = _super_calls_in_stmts(owner_fn.body)
        if not has_super:
            continue
        if other_chained := sorted((super_attrs - {owner_fn.name}) & set(mixin_methods)):
            raise NeedsInput(
                f'`{owner.qualname}.{owner_fn.name}` calls `super().{other_chained[0]}` provided by `{mixin.qualname}`; collapsing `{mixin.qualname}` would drop that method.',
                NeededInput.PROOF,
            )
        if owner_fn.name not in mixin_methods:
            continue
        mixin_fn = mixin_methods[owner_fn.name]
        refusal = f'`{owner.qualname}.{owner_fn.name}` cooperatively calls `super()` into `{mixin.qualname}.{owner_fn.name}`; collapsing `{mixin.qualname}` would drop `{mixin.qualname}.{owner_fn.name}` from the `super()` chain.'
        try:
            sp, bs = _try_stmt_inline(owner_fn, mixin_fn, refusal)
            inline_spans.append(sp)
            inlined_stmts.extend(bs)
            intercepted_names.add(owner_fn.name)
            continue
        except NeedsInput:
            pass

        # Fallback: lower mixin_fn onto Owner as a private helper method `_{mixin}_{fn}` and redirect `super().{fn}` -> `{self}._{mixin}_{fn}`
        is_async = isinstance(owner_fn, ast.AsyncFunctionDef)
        NeedsInput.fail_if(is_async != isinstance(mixin_fn, ast.AsyncFunctionDef), refusal, NeededInput.PROOF)
        m_decs = [_decorator_leaf_name(d) for d in mixin_fn.decorator_list]
        o_decs = [_decorator_leaf_name(d) for d in owner_fn.decorator_list]
        NeedsInput.fail_if(
            any(d not in ('override', 'abstractmethod', 'classmethod') for d in m_decs)
            or ('classmethod' in m_decs) != ('classmethod' in o_decs)
            or ('abstractmethod' in m_decs and all(_is_docstring_or_pass(s, idx_s) or isinstance(s, ast.Raise) for idx_s, s in enumerate(mixin_fn.body))),
            refusal,
            NeededInput.PROOF,
        )
        owner_pos = [*owner_fn.args.posonlyargs, *owner_fn.args.args]
        mixin_pos_args = [*mixin_fn.args.posonlyargs, *mixin_fn.args.args]
        NeedsInput.fail_if(not owner_pos or not mixin_pos_args, refusal, NeededInput.PROOF)
        owner_self = owner_pos[0].arg

        # Collect every `super()` inside owner_fn (excluding nested class/def) and require all to be zero-arg `super().{owner_fn.name}`
        ofn_parents: dict[int, ast.AST] = {}
        st_stack = list(owner_fn.body)
        super_attr_nodes: list[ast.Attribute] = []
        bad_super = False
        while st_stack:
            cur = st_stack.pop()
            if isinstance(cur, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for ch in ast.iter_child_nodes(cur):
                ofn_parents[id(ch)] = cur
                st_stack.append(ch)
        st_stack2 = list(owner_fn.body)
        while st_stack2:
            cur = st_stack2.pop()
            if isinstance(cur, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if isinstance(cur, ast.Call) and name_id(cur.func) == 'super':
                par_c = ofn_parents.get(id(cur))
                if (
                    not cur.args
                    and not cur.keywords
                    and isinstance(par_c, ast.Attribute)
                    and par_c.value is cur
                    and par_c.attr == owner_fn.name
                    and par_c.end_lineno == par_c.lineno
                    and par_c.end_col_offset is not None
                ):
                    super_attr_nodes.append(par_c)
                else:
                    bad_super = True
                    break
            st_stack2.extend(ast.iter_child_nodes(cur))
        NeedsInput.fail_if(bad_super or not super_attr_nodes, refusal, NeededInput.PROOF)

        base_helper = f'_{mixin.facts.simple_name.lower()}_{owner_fn.name.lstrip("_")}'
        helper_nm = base_helper if base_helper not in used_helpers else f'{base_helper}_base'
        NeedsInput.fail_if(helper_nm in used_helpers, refusal, NeededInput.PROOF)
        used_helpers.add(helper_nm)

        # Rewrite super().{fn} -> {owner_self}.{helper_nm} on affected lines in owner_fn
        by_ln_s: dict[int, list[tuple[int, int, str]]] = {}
        for attr_n in super_attr_nodes:
            assert attr_n.end_col_offset is not None
            by_ln_s.setdefault(attr_n.lineno, []).append((attr_n.col_offset, attr_n.end_col_offset, f'{owner_self}.{helper_nm}'))
        for ln_s, reps_s in sorted(by_ln_s.items()):
            raw_ol = owner_lines[ln_s - 1].encode('utf-8')
            for c0, c1, txt in sorted(reps_s, key=lambda x: x[0], reverse=True):
                raw_ol = raw_ol[:c0] + txt.encode('utf-8') + raw_ol[c1:]
            inline_spans.append((ln_s, ln_s, (raw_ol.decode('utf-8'),)))

        # Format renamed mixin_fn helper method lines for Owner
        fn_s_ln = mixin_fn.lineno
        fn_e_ln = mixin_fn.end_lineno or mixin_fn.lineno
        raw_fn_block = list(mixin_lines[fn_s_ln - 1 : fn_e_ln])
        # Replace method name on the `def` / `async def` header line
        def_pat = re.compile(rf'^(\s*(?:async\s+)?def\s+){re.escape(mixin_fn.name)}(\s*[\(\[])')
        NeedsInput.fail_if(not raw_fn_block or not def_pat.match(raw_fn_block[0]), refusal, NeededInput.PROOF)
        raw_fn_block[0] = def_pat.sub(rf'\g<1>{helper_nm}\2', raw_fn_block[0], count=1)
        owner_member_indent = ' ' * (owner.node.col_offset + 4)
        reind_fn = _apply_type_param_substitutions(reindent_source_lines(raw_fn_block, owner_member_indent), type_param_subs)
        if 'classmethod' in m_decs:
            reind_fn = [f'{owner_member_indent}@classmethod\n', *reind_fn]
        if helper_other_lines:
            helper_other_lines.append('\n')
        helper_other_lines.extend(reind_fn)
        inlined_stmts.append(mixin_fn)
        intercepted_names.add(owner_fn.name)

    return (tuple(inline_spans), tuple(inlined_stmts), helper_other_lines, frozenset(intercepted_names))


def _resolve_symbol_following_aliases(snapshot: CodemodSourceSnapshot, qualified_name: str) -> str:
    index, verdicts = snapshot.overlap_class_index, snapshot.class_overlap_verdicts
    parsed_by_mod = {p.module_name: p for p in snapshot.parsed_modules}
    current, seen = qualified_name, set()
    for _ in range(8):
        if not current or current in seen: break
        seen.add(current)
        if current in index.classes_by_symbol: return current
        if (direct := index.class_for(current) or verdicts.ancestor(current)) is not None: return direct.symbol
        if '.' not in current: break
        mod_name, attr_name = current.rsplit('.', 1)
        parsed = parsed_by_mod.get(mod_name) or next((c for cm, c in parsed_by_mod.items() if cm.endswith(f'.{mod_name}') or mod_name.endswith(f'.{cm}')), None)
        if parsed is None or (tm := as_ast(parsed.module, ast.Module)) is None: break
        bindings = _bindings_for_parsed_module(parsed, parsed.module_name, parsed.file_path)
        next_target = ''
        for st in tm.body:
            match st:
                case ast.Assign(targets=ts, value=ast.Name(id=rhs)) if any(name_id(t) == attr_name for t in ts):
                    next_target = f'{parsed.module_name}.{rhs}'; break
                case ast.AnnAssign(target=t, value=ast.Name(id=rhs)) if name_id(t) == attr_name:
                    next_target = f'{parsed.module_name}.{rhs}'; break
                case ast.ImportFrom() as im:
                    if (al := next((a for a in im.names if (a.asname or a.name) == attr_name and a.name != '*'), None)) is not None and (rm := bindings._resolve_import_from_module(im)):
                        next_target = f'{rm}.{al.name}'; break
        if not next_target: break
        current = next_target
    return current


def _direct_base_symbols_best_effort(snapshot: CodemodSourceSnapshot, symbol: str) -> tuple[str, ...]:
    verdicts = snapshot.class_overlap_verdicts
    try: listed = verdicts.bases(symbol)
    except (ValueError, NeedsInput): listed = ()
    if listed: return tuple(s for s in listed if s and s != 'builtins.object')
    if (cf := snapshot.overlap_class_index.classes_by_symbol.get(symbol) or verdicts.ancestor(symbol)) is None: return ()
    raw = [*('.'.join(r.resolved_parts) for r in cf.base_references), *cf.resolved_base_symbols]
    excl = _KNOWN_EMPTY_BASE_NAMES | {c.rsplit('.', 1)[-1] for c in raw if c}
    raw.extend(db for db in cf.declared_base_names if (bl := db.rsplit('.', 1)[-1]) and bl not in excl)
    return tuple(dict.fromkeys(res for c in raw if c and c != 'builtins.object' and (res := _resolve_symbol_following_aliases(snapshot, c)) and res != 'builtins.object'))


def _ancestor_closure_for_symbols(snapshot: CodemodSourceSnapshot, symbols: Iterable[str]) -> frozenset[str]:
    verdicts, closure = snapshot.class_overlap_verdicts, set()
    for sym in symbols:
        if sym in closure: continue
        closure.add(sym)
        try: closure.update(verdicts.linearized(sym))
        except (ValueError, NeedsInput):
            queue = [sym]
            while queue:
                for bsym in _direct_base_symbols_best_effort(snapshot, queue.pop(0)):
                    if bsym not in closure: closure.add(bsym); queue.append(bsym)
    return frozenset(closure)



def _dc_field_positional_kind(st: ast.stmt) -> str:
    """Return 'pos_def', 'pos_req', or 'non_pos' for a dataclass AnnAssign statement."""
    if not isinstance(st, ast.AnnAssign) or not _dataclass_field_name(st):
        return 'non_pos'
    val = st.value
    if val is None:
        return 'pos_req'
    if isinstance(val, ast.Call):
        fn = val.func
        leaf = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else '')
        if leaf == 'field':
            kws = {k.arg: k.value for k in val.keywords if k.arg is not None}
            if ('init' in kws and isinstance(kws['init'], ast.Constant) and kws['init'].value is False) or (
                'kw_only' in kws and isinstance(kws['kw_only'], ast.Constant) and kws['kw_only'].value is True
            ):
                return 'non_pos'
            if 'default' in kws or 'default_factory' in kws:
                return 'pos_def'
            return 'pos_req'
    return 'pos_def'


def _partial_c3_mro(snapshot: CodemodSourceSnapshot, symbol: str, overrides: Mapping[str, tuple[str, ...]], memo: dict[str, tuple[str, ...] | None] | None = None, visiting: set[str] | None = None) -> tuple[str, ...] | None:
    if memo is None: memo = {}
    if visiting is None: visiting = set()
    if symbol in memo: return memo[symbol]
    if symbol in visiting: return None
    visiting.add(symbol)
    try:
        bases = tuple(b for b in (overrides[symbol] if symbol in overrides else _direct_base_symbols_best_effort(snapshot, symbol)) if b and b != 'builtins.object')
        if not bases: memo[symbol] = (symbol,); return (symbol,)
        if len(set(bases)) != len(bases): memo[symbol] = None; return None
        pseqs: list[list[str]] = []
        for b in bases:
            if (bm := _partial_c3_mro(snapshot, b, overrides, memo, visiting)) is None: memo[symbol] = None; return None
            pseqs.append(list(bm))
        pseqs.append(list(bases))
        merged = _c3_merge(pseqs)
        memo[symbol] = (symbol, *merged) if merged is not None else None
        return memo[symbol]
    finally: visiting.discard(symbol)


def _c3_lineage_is_consistent(snapshot: CodemodSourceSnapshot, owner: OverlapClass, rebuilt_base_symbols: Sequence[str]) -> tuple[bool, str]:
    bases = tuple(s for s in rebuilt_base_symbols if s and s != 'builtins.object')
    if len(bases) > 1:
        if len(set(bases)) != len(bases): return (False, owner.qualname)
        memo: dict[str, tuple[str, ...] | None] = {}
        pseqs = []
        for s in bases:
            if (m := _partial_c3_mro(snapshot, s, {}, memo, set())) is None: return (False, owner.qualname)
            pseqs.append(list(m))
        pseqs.append(list(bases))
        if _c3_merge(pseqs) is None: return (False, owner.qualname)
    verdicts, index = snapshot.class_overlap_verdicts, snapshot.overlap_class_index
    try: implicit_owner = verdicts.bases(owner.symbol)[len(owner.node.bases):]
    except (ValueError, NeedsInput): implicit_owner = ()
    overrides = {owner.symbol: tuple(s for s in (*rebuilt_base_symbols, *implicit_owner) if s and s != 'builtins.object')}
    pmemo: dict[str, tuple[str, ...] | None] = {}
    for sym in (owner.symbol, *sorted(index.descendant_symbols(owner.symbol))):
        label = cf.qualname if (cf := index.classes_by_symbol.get(sym)) is not None else sym
        try: verdicts.linearized_with(sym, overrides); continue
        except (InconsistentDeclaredC3, ValueError): return (False, label)
        except NeedsInput: pass
        try: verdicts.linearized(sym)
        except InconsistentDeclaredC3: return (False, label)
        except (ValueError, NeedsInput):
            if _partial_c3_mro(snapshot, sym, overrides, pmemo, set()) is None: return (False, label)
        else: return (False, label)
    return (True, '')



def _class_uses_abcmeta(snapshot: CodemodSourceSnapshot, cls_obj: OverlapClass) -> bool:
    kws = CallKeywords.of(cls_obj.node.keywords)
    if 'metaclass' in kws.by_name and _ast_leaf_name(kws.by_name['metaclass']) == 'ABCMeta':
        return True
    index = snapshot.overlap_class_index
    verdicts = snapshot.class_overlap_verdicts
    for sym in (cls_obj.symbol, *_ancestor_closure_for_symbols(snapshot, (cls_obj.symbol,))):
        if sym.rsplit('.', 1)[-1] in _ABC_LINEAGE_TAILS:
            return True
        if oc := _optional_overlap_class(snapshot, sym):
            okws = CallKeywords.of(oc.node.keywords)
            if 'metaclass' in okws.by_name and _ast_leaf_name(okws.by_name['metaclass']) == 'ABCMeta':
                return True
            if any(_base_simple_name(b) in _ABC_LINEAGE_TAILS for b in oc.node.bases):
                return True
        elif (af := index.classes_by_symbol.get(sym) or verdicts.ancestor(sym)) is not None:
            if any(b.rsplit('.', 1)[-1] in _ABC_LINEAGE_TAILS for b in af.declared_base_names):
                return True
    return False


def _intervening_mro_refusal(snapshot: CodemodSourceSnapshot, mixin: OverlapClass, owner: OverlapClass, *, mixin_pos: int, owner_base_syms: dict[int, str], kept_stmts: Sequence[ast.stmt], extra_super_stmts: Sequence[ast.stmt], intercepted_super_methods: frozenset[str] = frozenset()) -> str:
    index, verdicts = snapshot.overlap_class_index, snapshot.class_overlap_verdicts
    def _decl_names(st: ast.stmt) -> tuple[str, ...]:
        return (nm,) if (nm := _statement_name(st)) else tuple(t.id for t in st.targets if isinstance(t, ast.Name)) if isinstance(st, ast.Assign) else ()
    folded_members = frozenset(n for st in kept_stmts for n in _decl_names(st))
    folded_abs = frozenset(n for st in kept_stmts if _is_abstractmethod_stmt(st) for n in _decl_names(st))
    mixin_declared = _declared_member_names(mixin.node)
    has_super, super_attrs = _super_calls_in_stmts((*kept_stmts, *extra_super_stmts))
    def _is_unres(sym: str | None) -> bool:
        return sym is None or (sym not in _KNOWN_EMPTY_EXTERNAL_SYMBOLS and index.classes_by_symbol.get(sym) is None and verdicts.ancestor(sym) is None)
    if folded_abs:
        if not _class_uses_abcmeta(snapshot, mixin) and _class_uses_abcmeta(snapshot, owner):
            return (
                f"`{mixin.qualname}` declares `@abstractmethod` member(s) {', '.join(sorted(folded_abs))} "
                f"without `ABCMeta`, while `{owner.qualname}` uses `ABCMeta`; folding them would activate "
                f"`__abstractmethods__` at runtime."
            )
        for i, b in enumerate(owner.node.bases):
            if i != mixin_pos and (bs := _base_simple_name(b)) not in _KNOWN_EMPTY_BASE_NAMES and _is_unres((sym := owner_base_syms.get(i))):
                return f"`{owner.qualname}` inherits unresolved base `{sym or bs or ast.unparse(b)}`; folding `@abstractmethod` stub(s) {', '.join(sorted(folded_abs))} from `{mixin.qualname}` into `{owner.qualname}` could shadow concrete implementations supplied by `{sym or bs or ast.unparse(b)}`."
    if mixin_pos > 0 and (folded_members or has_super):
        for i in range(mixin_pos):
            if (bs := _base_simple_name(owner.node.bases[i])) not in _KNOWN_EMPTY_BASE_NAMES and _is_unres((sym := owner_base_syms.get(i))):
                return f"`{owner.qualname}` lists unresolved base `{sym or bs or ast.unparse(owner.node.bases[i])}` to the left of `{mixin.qualname}`; folding `{mixin.qualname}`'s members into `{owner.qualname}` moves them ahead of `{sym or bs or ast.unparse(owner.node.bases[i])}` in MRO."
    intervening, seen_i, owner_lin_ok, unlin_descs = [], set(), False, []
    for sym in (owner.symbol, *sorted(index.descendant_symbols(owner.symbol))):
        try: bmro = verdicts.linearized(sym)
        except (ValueError, NeedsInput):
            if sym != owner.symbol: unlin_descs.append(sym)
            continue
        if sym == owner.symbol: owner_lin_ok = True
        if owner.symbol in bmro and mixin.symbol in bmro and (mi := bmro.index(mixin.symbol)) > (oi := bmro.index(owner.symbol)) + 1:
            for a in bmro[oi + 1:mi]:
                if a not in seen_i: seen_i.add(a); intervening.append(a)
    mixin_ancs: frozenset[str] | None = None
    if not owner_lin_ok and mixin_pos > 0:
        mixin_ancs = _ancestor_closure_for_symbols(snapshot, (mixin.symbol,))
        for a in _ancestor_closure_for_symbols(snapshot, tuple(s for i in range(mixin_pos) if (s := owner_base_syms.get(i)) is not None)):
            if a != owner.symbol and a not in mixin_ancs and a not in seen_i: seen_i.add(a); intervening.append(a)
    if unlin_descs:
        mixin_ancs = mixin_ancs or _ancestor_closure_for_symbols(snapshot, (mixin.symbol,))
        ofam = {owner.symbol, *index.descendant_symbols(owner.symbol)}
        for ds in unlin_descs:
            db = _direct_base_symbols_best_effort(snapshot, ds)
            if (oi := next((i for i, b in enumerate(db) if b in ofam or owner.symbol in _ancestor_closure_for_symbols(snapshot, (b,))), -1)) <= 0: continue
            for a in _ancestor_closure_for_symbols(snapshot, db[:oi]):
                if a != owner.symbol and a not in mixin_ancs and a not in seen_i: seen_i.add(a); intervening.append(a)
    for anc_sym in intervening:
        if anc_sym in _KNOWN_EMPTY_EXTERNAL_SYMBOLS: continue
        if (af := index.classes_by_symbol.get(anc_sym) or verdicts.ancestor(anc_sym)) is None:
            if folded_members or has_super: return f"unresolved ancestor `{anc_sym}` sits between `{owner.qualname}` and `{mixin.qualname}` in MRO; folding `{mixin.qualname}` could shadow `{anc_sym}`'s members or invert cooperative `super()` dispatch."
            continue
        anc_members = _class_declared_member_names_from_facts(af)
        if intercepted_super_methods and (int_hit := sorted(intercepted_super_methods & anc_members)):
            return f"intervening MRO ancestor `{af.qualname}` defines `{int_hit[0]}` between `{owner.qualname}` and `{mixin.qualname}`; lowering cooperative `super().{int_hit[0]}` would bypass `{af.qualname}.{int_hit[0]}`."
        if (shadowed := sorted(folded_members & anc_members)):
            return f"folding `{mixin.qualname}`'s {', '.join(shadowed)} into `{owner.qualname}` moves them ahead of left-hand MRO ancestor `{af.qualname}`, inverting precedence and shadowing `{af.qualname}`."
        if anc_sym in index.classes_by_symbol and mixin_declared and (anc_cls := _optional_overlap_class(snapshot, anc_sym)) is not None:
            for fn in ast_within(anc_cls.node.body, FunctionDefinition):
                fh, fa = _super_calls_in_stmts(fn.body)
                if not fh: continue
                if fn.name in mixin_declared: return f'left-hand MRO ancestor `{af.qualname}.{fn.name}` cooperatively calls `super()` into `{mixin.qualname}`; collapsing `{mixin.qualname}` into `{owner.qualname}` breaks that `super()` chain.'
                if (ch := sorted(fa & mixin_declared)): return f'left-hand MRO ancestor `{af.qualname}.{fn.name}` calls `super().{ch[0]}` provided by `{mixin.qualname}`; collapsing `{mixin.qualname}` into `{owner.qualname}` breaks that `super()` chain.'
        if (inter := sorted(super_attrs & anc_members)):
            return f'folded `super().{inter[0]}` in `{mixin.qualname}` would dispatch to left-hand MRO ancestor `{af.qualname}` after collapsing into `{owner.qualname}`.'
    return ''


def _optional_overlap_class(snapshot: CodemodSourceSnapshot, symbol: str) -> OverlapClass | None:
    try: return OverlapClass.for_symbol(snapshot, symbol)
    except ValueError: return None


def _super_kwargs_typing_refusal(snapshot: CodemodSourceSnapshot, mixin: OverlapClass, owner: OverlapClass, *, rebuilt_base_symbols: Sequence[str], kept_stmts: Sequence[ast.stmt], inlined_super_stmts: Sequence[ast.stmt]) -> str:
    verdicts = snapshot.class_overlap_verdicts
    try: implicit_owner = verdicts.bases(owner.symbol)[len(owner.node.bases):]
    except (ValueError, NeedsInput): implicit_owner = ()
    owner_ov = tuple(s for s in (*rebuilt_base_symbols, *implicit_owner) if s and s != 'builtins.object')
    overrides = {owner.symbol: owner_ov}
    try: post_mro = verdicts.linearized_with(owner.symbol, overrides)
    except (InconsistentDeclaredC3, ValueError, NeedsInput): post_mro = _partial_c3_mro(snapshot, owner.symbol, overrides, {}, set()) or (owner.symbol, *owner_ov)
    if not (post_tail := post_mro[1:]): return ''
    def _ann_txt(arg: ast.arg) -> str: return r.split(':', 1)[1].strip() if ':' in (r := ast.unparse(arg)) else ''
    def _first_owner(mro_tail: Sequence[str], mname: str) -> tuple[str, OverlapClass, ast.FunctionDef | ast.AsyncFunctionDef] | None:
        for asym in mro_tail:
            if asym == 'builtins.object': break
            if (ac := _optional_overlap_class(snapshot, asym)) is None: continue
            if (fn := next((st for st in reversed(ac.node.body) if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)) and st.name == mname), None)) is not None:
                return (asym, ac, fn)
        return None
    pre_cache: dict[str, tuple[str, ...]] = {}
    def _check(fn: ast.FunctionDef | ast.AsyncFunctionDef, stmts: Sequence[ast.stmt], origin: str) -> str:
        if (kp := fn.args.kwarg) is None or not (kann := _ann_txt(kp)) or kann in _UNTYPED_KWARGS_ANNOTATIONS: return ''
        calls: list[tuple[str, int, frozenset[str], tuple[str, ...]]] = []
        def _v(n: ast.AST) -> None:
            if isinstance(n, (ast.Lambda, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)): return
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and isinstance(n.func.value, ast.Call) and name_id(n.func.value.func) == 'super':
                ki = CallKeywords.of(n.keywords)
                if (unp := tuple(u for sp in ki.splats if (u := name_id(sp.value)) is not None)):
                    pos_c = next((i for i, a in enumerate(n.args) if isinstance(a, ast.Starred)), len(n.args))
                    calls.append((n.func.attr, pos_c, frozenset(ki.names), unp))
            visit_children(n, _v)
        for s in stmts: _v(s)
        if not calls: return ''
        if origin not in pre_cache:
            try: pre_cache[origin] = verdicts.linearized(origin)
            except (InconsistentDeclaredC3, ValueError, NeedsInput): pre_cache[origin] = _partial_c3_mro(snapshot, origin, {}, {}, set()) or (origin,)
        pre_tail = pre_cache[origin][1:]
        for mname, pos_c, exp_kw, unp in calls:
            if kp.arg not in unp or (po := _first_owner(post_tail, mname)) is None: continue
            psym, pcls, pfn = po
            if (pro := _first_owner(pre_tail, mname)) is not None and pro[0] == psym: continue
            posonly, reg = list(pfn.args.posonlyargs), list(pfn.args.args)
            if not any(_ast_leaf_name(d) == 'staticmethod' for d in pfn.decorator_list):
                if posonly: posonly = posonly[1:]
                elif reg: reg = reg[1:]
            for param in (*reg[max(0, pos_c - len(posonly)):], *pfn.args.kwonlyargs):
                if param.arg not in exp_kw and (pann := _ann_txt(param)) and pann not in _COMPATIBLE_KWARGS_PARAM_ANNOTATIONS and pann != kann:
                    return f'collapsing `{mixin.qualname}` into `{owner.qualname}` redirects `super().{mname}(**{kp.arg})` (`dict[str, {kann}]`) directly to `{pcls.qualname}.{mname}({param.arg}: {pann})`, which is incompatible with `**{kp.arg}: {kann}`.'
        return ''
    for st in kept_stmts:
        if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)) and (r := _check(st, st.body, mixin.symbol)): return r
    for st in owner.node.body:
        if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)) and ((r := _check(st, st.body, owner.symbol)) or (inlined_super_stmts and (r := _check(st, inlined_super_stmts, owner.symbol)))): return r
    return ''


def _append_folded_member_edits(edits: list[NominalSourceEdit], owner: OverlapClass, owner_source: str, field_lines: list[str], other_lines: list[str], rationale: str, owner_updated_lines: dict[int, str] | None = None, *, hoisted_owner_stmts: Sequence[ast.stmt] = ()) -> None:
    if not field_lines and not other_lines: return
    src_lines, hoisted_ids, pending = owner_source.splitlines(keepends=True), {id(s) for s in hoisted_owner_stmts}, list(other_lines)
    def _line(ln: int) -> str: return owner_updated_lines.pop(ln) if owner_updated_lines is not None and ln in owner_updated_lines else src_lines[ln - 1]
    def _drop(s: int, e: int) -> None:
        if owner_updated_lines is not None:
            for ln in range(s, e + 1): owner_updated_lines.pop(ln, None)
    body = owner.node.body
    if len(body) == 1 and isinstance(body[0], ast.Pass):
        comb = [*field_lines, *(['\n'] if field_lines and pending else []), *pending]
        edits.append(SourceSpanEdit.from_replacement_lines(file_path=owner.file_path, start_line=body[0].lineno, end_line=body[0].lineno, replacement_lines=tuple(comb), rationale=rationale))
        return
    owner_end, has_doc, first_non_doc = owner.node.end_lineno or owner.node.lineno, _is_string_expr_stmt(body[0]), None
    if field_lines:
        if has_doc and len(body) == 1:
            de = body[0].end_lineno or body[0].lineno
            dt = _line(de)
            edits.append(SourceSpanEdit.from_replacement_lines(file_path=owner.file_path, start_line=de, end_line=de, replacement_lines=(dt if dt.endswith('\n') else f'{dt}\n', '\n', *field_lines, *(['\n', *pending] if pending else [])), rationale=rationale))
            return
        first_non_doc = body[1] if has_doc else body[0]
        ins_ln = statement_start_line(first_non_doc)
        NeedsInput.fail_if(ins_ln <= owner.node.lineno, f'`{owner.qualname}` places body statements on the `class` header line; expand `{owner.qualname}` onto multiple lines before folding fields.', NeededInput.PROOF)
        if id(first_non_doc) in hoisted_ids:
            fe = first_non_doc.end_lineno or first_non_doc.lineno
            _drop(ins_ln, fe)
            repl = (*field_lines, '\n', *pending) if pending and fe == owner_end else tuple(field_lines)
            if pending and fe == owner_end: pending = []
            edits.append(SourceSpanEdit.from_replacement_lines(file_path=owner.file_path, start_line=ins_ln, end_line=fe, replacement_lines=repl, rationale=rationale))
        elif pending and ins_ln == owner_end:
            a = _line(ins_ln)
            edits.append(SourceSpanEdit.from_replacement_lines(file_path=owner.file_path, start_line=ins_ln, end_line=ins_ln, replacement_lines=(*field_lines, a if a.endswith('\n') else f'{a}\n', '\n', *pending), rationale=rationale))
            pending = []
        else:
            edits.append(SourceSpanEdit.from_replacement_lines(file_path=owner.file_path, start_line=ins_ln, end_line=ins_ln, replacement_lines=(*field_lines, _line(ins_ln)), rationale=rationale))
    for hs in hoisted_owner_stmts:
        if hs is first_non_doc: continue
        h_s, h_e = statement_start_line(hs), hs.end_lineno or hs.lineno
        _drop(h_s, h_e)
        rl = ('\n', *pending) if pending and h_e == owner_end else ()
        if pending and h_e == owner_end: pending = []
        edits.append(SourceSpanEdit.from_replacement_lines(file_path=owner.file_path, start_line=h_s, end_line=h_e, replacement_lines=rl, rationale=rationale))
    if pending:
        tl = _line(owner_end)
        edits.append(SourceSpanEdit.from_replacement_lines(file_path=owner.file_path, start_line=owner_end, end_line=owner_end, replacement_lines=(tl if tl.endswith('\n') else f'{tl}\n', '\n', *pending), rationale=rationale))


def _generic_base_param_names(node: ast.ClassDef) -> tuple[str, ...]:
    for b in node.bases:
        if _base_simple_name(b) == 'Generic': return tuple(nm for a in _subscript_args(b) if (nm := name_id(a)) is not None)
    return ()


def _declared_type_param_names(node: ast.ClassDef) -> tuple[str, ...]:
    return tuple(nm for tp in node.type_params if (nm := _type_param_name(tp))) or _generic_base_param_names(node)


_TYPEVAR_FACTORY_CALLEES: frozenset[str] = frozenset({'TypeVar', 'ParamSpec', 'TypeVarTuple'})


def _is_typevar_factory_call(val: ast.expr | None) -> bool:
    if not val:
        return False
    call = as_ast(val, ast.Call)
    return bool(call and _ast_leaf_name(call.func) in _TYPEVAR_FACTORY_CALLEES)


def _module_declared_typevar_names(tree: ast.Module) -> set[str]:
    found: set[str] = set()
    for st in tree.body:
        if (ass := as_ast(st, ast.Assign)) and _is_typevar_factory_call(ass.value):
            for tgt in ass.targets:
                if nm := name_id(tgt):
                    found.add(nm)
        elif (ann := as_ast(st, ast.AnnAssign)) and _is_typevar_factory_call(ann.value):
            if nm := name_id(ann.target):
                found.add(nm)
    return found


def _scope_typevar_names(snapshot: CodemodSourceSnapshot, file_path: str, owner_node: ast.ClassDef) -> frozenset[str]:
    names: set[str] = set(_declared_type_param_names(owner_node)) | set(_generic_base_param_names(owner_node))
    if file_path not in snapshot.module_nodes_by_file_path:
        return frozenset(names)
    tree = snapshot.module_nodes_by_file_path[file_path]
    names |= _module_declared_typevar_names(tree)
    mods_by_name = {m.module_name: m for m in snapshot.parsed_modules}
    cur_parsed = snapshot.parsed_module_for_source_path(file_path)
    for st in tree.body:
        if not (imp := as_ast(st, ast.ImportFrom)):
            continue
        resolved_mod = _TopLevelBindingsCollector(cur_parsed.module_name)._resolve_import_from_module(imp)
        if not resolved_mod or resolved_mod not in mods_by_name:
            continue
        target_tree = as_ast(mods_by_name[resolved_mod].module, ast.Module)
        if not target_tree:
            continue
        remote_tvs = _module_declared_typevar_names(target_tree)
        for alias in imp.names:
            if alias.name in remote_tvs:
                names.add(alias.asname or alias.name)
    return frozenset(names)


def _collect_surviving_generic_params(snapshot: CodemodSourceSnapshot, owner: OverlapClass, mixin_Simple: str, dropped_sub_args: Sequence[ast.expr]) -> tuple[str, ...]:
    if not dropped_sub_args:
        return ()
    scope_tvs = _scope_typevar_names(snapshot, owner.file_path, owner.node)
    if not scope_tvs:
        return ()
    already_bound: set[str] = set(_declared_type_param_names(owner.node))
    for b in owner.node.bases:
        b_simple = _base_simple_name(b)
        if b_simple == mixin_Simple or b_simple != 'Generic':
            continue
        if sub := as_ast(b, ast.Subscript):
            for arg in _subscript_args(sub):
                star = as_ast(arg, ast.Starred)
                if nm := name_id(star.value if star else arg):
                    already_bound.add(nm)
    ordered: list[str] = []
    seen: set[str] = set()
    starred_inner_ids: set[int] = set()

    def _is_promotable_tv(nm: str | None) -> bool:
        if not nm or nm not in scope_tvs:
            return False
        return nm not in already_bound and nm not in seen

    for arg in dropped_sub_args:
        for node in iter_ast_nodes(arg, ast.AST):
            if star := as_ast(node, ast.Starred):
                nm = name_id(star.value)
                if nm and _is_promotable_tv(nm):
                    seen.add(nm)
                    ordered.append(f'*{nm}')
                starred_inner_ids.add(id(star.value))
            elif id(node) not in starred_inner_ids:
                if (nm_node := as_ast(node, ast.Name)) and is_load_context(nm_node.ctx):
                    if _is_promotable_tv(nm_node.id):
                        seen.add(nm_node.id)
                        ordered.append(nm_node.id)
    return tuple(ordered)


@dataclass(frozen=True, kw_only=True)
class CollapseSingleConsumerMixinOperation(DynamicTargetLoweringOperation):
    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[NominalSourceEdit, ...]:
        try: mixin = OverlapClass.require(snapshot, self.target)
        except ValueError as exc: raise NeedsInput(f'`{self.target.qualname or self.target.target_id}` is not a rewritable `class` statement ({exc}); collapse-mixin requires a `class` statement.', NeededInput.OPERATION) from exc
        NeedsInput.fail_if((r := _registered_family_refusal_reason(snapshot, mixin)), r, NeededInput.SOURCE_CHANGE)
        NeedsInput.fail_if((r := _open_extension_ancestor_refusal_reason(snapshot, mixin)), r, NeededInput.PROOF)
        parsed_by_path = {m.file_path: m for m in snapshot.parsed_modules}
        mixin_parsed, mixin_simple = parsed_by_path[mixin.file_path], mixin.facts.simple_name
        NeedsInput.fail_if((r := _string_import_refusal_reason(snapshot, mixin_parsed.module_name, mixin_simple)), r, NeededInput.PROOF)
        reexport_hub_mods: set[str] = set()
        for p_re in _snapshot_modules_by_token(snapshot).get(mixin_simple, ()):
            if p_re.file_path == mixin.file_path or Path(p_re.file_path).name == '__init__.py':
                continue
            tm_re = as_ast(p_re.module, ast.Module)
            if tm_re is None or any(isinstance(st_a, (ast.Assign, ast.AugAssign, ast.AnnAssign)) and any(isinstance(t_a, ast.Name) and t_a.id == '__all__' for t_a in (st_a.targets if isinstance(st_a, ast.Assign) else [st_a.target])) and any(isinstance(c_a, ast.Constant) and c_a.value == mixin_simple for c_a in ast.walk(st_a)) for st_a in tm_re.body):
                continue
            b_re = _bindings_for_parsed_module(p_re, p_re.module_name, p_re.file_path)
            b_re.collect_module(tm_re)
            if any(
                isinstance(im_re, ast.ImportFrom)
                and ((res_re := b_re._resolve_import_from_module(im_re)) == mixin_parsed.module_name or res_re.endswith(f'.{mixin_parsed.module_name}'))
                and any(a_re.name == mixin_simple and (a_re.asname in (None, mixin_simple)) for a_re in im_re.names)
                for im_re in b_re.import_nodes
            ):
                reexport_hub_mods.add(p_re.module_name)
        allowed_reexports = frozenset(reexport_hub_mods)
        NeedsInput.fail_if((r := _non_direct_import_refusal_reason(snapshot, {mixin_parsed.module_name: frozenset({mixin_simple})}, {mixin_simple: mixin.file_path}, allowed_reexport_modules=allowed_reexports, allow_local_direct_imports=True)), r, NeededInput.PROOF)
        short_mod = mixin_parsed.module_name.rsplit('.', 1)[-1]
        mention_idx = snapshot.retained_operation_derivation(
            ('collapse_mixin_token_index',),
            lambda: tuple((p, p.source) for p in snapshot.parsed_modules),
        )
        for p, p_src in mention_idx:
            if p.module_name != mixin_parsed.module_name and short_mod in p_src and mixin_simple in p_src:
                try: _SourceModuleObjectReads.of(p, PythonModulePathIdentity.from_retained_name(Path(p.file_path), p.module_name), source_module_name=mixin_parsed.module_name, moved_names=frozenset({mixin_simple}), file_path=p.file_path, selector_context=snapshot)
                except ValueError as exc: raise NeedsInput(f'module `{mixin_parsed.module_name}` escapes as a module object ({exc}); collapsing `{mixin_simple}` could break runtime MRO or member enumeration.', NeededInput.PROOF) from exc
        index, verdicts = snapshot.overlap_class_index, snapshot.class_overlap_verdicts
        direct_subs = [dc for ds in index.descendant_symbols(mixin.symbol) if (dc := index.classes_by_symbol.get(ds)) is not None and mixin.symbol in dc.resolved_base_symbols]
        NeedsInput.fail_if(len(direct_subs) != 1, f'`{mixin.qualname}` has {len(direct_subs)} direct subclass(es); collapse-mixin requires exactly 1 direct owner.', NeededInput.SOURCE_CHANGE)
        try: owner = OverlapClass.for_symbol(snapshot, direct_subs[0].symbol)
        except ValueError as exc: raise NeedsInput(f'sole consumer `{direct_subs[0].symbol}` is not a rewritable `class` statement ({exc}); collapse-mixin requires a `class` statement consumer.', NeededInput.OPERATION) from exc
        mixin_members, owner_members = _declared_member_names(mixin.node), _declared_member_names(owner.node)
        NeedsInput.fail_if('__init_subclass__' in mixin_members, f'`{mixin.qualname}` defines `__init_subclass__`; collapsing it into `{owner.qualname}` would drop `__init_subclass__` execution and class-header keyword handling for `{owner.qualname}` itself.', NeededInput.PROOF)
        for st in ast_within(mixin.node.body, FunctionDefinition):
            for dec in st.decorator_list:
                if not (leaf := _decorator_leaf_name(dec)): continue
                NeedsInput.fail_if(leaf in _SEMANTIC_BOUNDARY_MEMBER_DECORATORS, f'`{mixin.qualname}.{st.name}` declares `@{leaf}`; `{mixin.qualname}` is a distinct `{leaf}` owner/producer boundary and cannot be collapsed into `{owner.qualname}`.', NeededInput.PROOF)
                NeedsInput.fail_if(st.name in owner_members and leaf not in _STANDARD_OVERRIDABLE_MEMBER_DECORATORS, f'`{mixin.qualname}.{st.name}` carries non-standard decorator `@{leaf}` while `{owner.qualname}` also defines `{st.name}`; collapsing `{mixin.qualname}` would silently drop cumulative/descriptor behavior.', NeededInput.PROOF)
        owner_has_slots = '__slots__' in owner_members or any(_is_dataclass_decorator(d) and isinstance(d, ast.Call) and any(kw.arg == 'slots' and isinstance(kw.value, ast.Constant) and kw.value.value is True for kw in d.keywords) for d in owner.node.decorator_list)
        NeedsInput.fail_if(owner_has_slots and any(_statement_name(st) == '__slots__' and not _is_empty_slots_stmt(st) for st in mixin.node.body), f'`{mixin.qualname}` declares non-empty `__slots__` while `{owner.qualname}` already declares slots; reconcile `__slots__` before collapsing.', NeededInput.PROOF)
        owner_source, mixin_source = snapshot.sources_by_file_path[owner.file_path], snapshot.sources_by_file_path[mixin.file_path]
        owner_header = ClassHeaderSpanSourceAuthority(owner.node, owner_source)
        NeedsInput.fail_if(not owner_header.can_rewrite, f'`{owner.qualname}` has an unrewritable class header.', NeededInput.OPERATION)
        dropped_bases = tuple(b for b in owner.node.bases if _base_simple_name(b) == mixin_simple)
        NeedsInput.fail_if(not dropped_bases, f'`{owner.qualname}` does not directly list `{mixin_simple}` in its bases; collapse intermediate single-consumer mixins first.', NeededInput.SOURCE_CHANGE)
        mixin_tparams = _declared_type_param_names(mixin.node)
        dropped_sub_args = _subscript_args(dropped_bases[0])
        if mixin_tparams:
            if len(dropped_sub_args) == len(mixin_tparams):
                type_param_subs = {p: ast.unparse(a) for p, a in zip(mixin_tparams, dropped_sub_args, strict=True) if ast.unparse(a) != p}
            else:
                owner_tp_set = frozenset(_declared_type_param_names(owner.node)) | frozenset(_generic_base_param_names(owner.node))
                if (unbound := [p for p in mixin_tparams if p not in owner_tp_set]):
                    raise NeedsInput(f"`{mixin.node.name}` declares type parameter(s) {', '.join(unbound)} not bound on `{owner.node.name}`.", NeededInput.PROOF)
                type_param_subs = {}
        else: type_param_subs = {}
        def _base_sym_map(cls_obj: OverlapClass) -> dict[int, str]:
            brefs = cls_obj.facts.base_references
            if cls_obj.facts.base_references_are_complete and len(brefs) == len(cls_obj.node.bases):
                return {i: _resolve_symbol_following_aliases(snapshot, qn) for i, r in enumerate(brefs) if (qn := '.'.join(r.resolved_parts))}
            try: rsyms = verdicts.bases(cls_obj.symbol)[:len(cls_obj.node.bases)]
            except (ValueError, NeedsInput): rsyms = cls_obj.facts.resolved_base_symbols
            mp, used = {}, set()
            for i, b in enumerate(cls_obj.node.bases):
                if (sp := _base_simple_name(b)):
                    for ri, sym in enumerate(rsyms):
                        if ri not in used and sym.rsplit('.', 1)[-1] == sp: mp[i] = _resolve_symbol_following_aliases(snapshot, sym); used.add(ri); break
            return mp
        owner_base_syms, mixin_base_syms = _base_sym_map(owner), _base_sym_map(mixin)
        mixin_pos = next(i for i, b in enumerate(owner.node.bases) if _base_simple_name(b) == mixin_simple)
        rem_owner_syms = tuple(s for i, b in enumerate(owner.node.bases) if _base_simple_name(b) != mixin_simple and (s := owner_base_syms.get(i)) is not None)
        rem_ancs = _ancestor_closure_for_symbols(snapshot, rem_owner_syms)
        existing_bnames, owner_spec_gen = frozenset(_base_simple_name(b) for b in owner.node.bases), bool(dropped_sub_args)
        surviving_gen_params = _collect_surviving_generic_params(snapshot, owner, mixin_simple, dropped_sub_args) if owner_spec_gen else ()
        promoted_entries: list[tuple[str, str | None]] = []
        promoted_nodes: list[ast.expr] = []
        promoted_generic = False
        for i, b in enumerate(mixin.node.bases):
            nm = _base_simple_name(b)
            rs = mixin_base_syms.get(i)
            if not nm or nm in _TRIVIAL_BASES:
                continue
            if nm in existing_bnames or (rs is not None and rs in rem_ancs):
                continue
            if nm == 'Generic' and owner_spec_gen:
                if surviving_gen_params and not owner.node.type_params:
                    g_txt = f"Generic[{', '.join(surviving_gen_params)}]"
                    promoted_entries.append((g_txt, 'typing.Generic'))
                    promoted_nodes.append(ast.parse(g_txt, mode='eval').body)
                    promoted_generic = True
                continue
            b_txt = _apply_type_param_substitutions([ast.unparse(b)], type_param_subs)[0] if type_param_subs else ast.unparse(b)
            promoted_entries.append((b_txt, rs))
            promoted_nodes.append(b)
            if nm == 'Generic': promoted_generic = True
        if surviving_gen_params and not promoted_generic:
            if 'Generic' not in existing_bnames and not owner.node.type_params:
                g_txt = f"Generic[{', '.join(surviving_gen_params)}]"
                promoted_entries.append((g_txt, 'typing.Generic'))
                promoted_nodes.append(ast.parse(g_txt, mode='eval').body)
                promoted_generic = True
        rebuilt_bases: list[str] = []
        rebuilt_syms: list[str] = []
        inserted_p = False
        for i, b in enumerate(owner.node.bases):
            if _base_simple_name(b) == mixin_simple:
                if not inserted_p:
                    for src_t, prom_sym in promoted_entries:
                        rebuilt_bases.append(src_t)
                        if prom_sym and prom_sym != 'builtins.object': rebuilt_syms.append(prom_sym)
                    inserted_p = True
            else:
                rebuilt_bases.append(owner_header.item_source_in(owner_header.source, b))
                own_sym = owner_base_syms.get(i)
                if own_sym and own_sym != 'builtins.object': rebuilt_syms.append(own_sym)
        right_syms = tuple(s for i in range(mixin_pos + 1, len(owner.node.bases)) if (s := owner_base_syms.get(i)) is not None)
        def _is_unres_ext(s: str) -> bool: return s not in _KNOWN_EMPTY_EXTERNAL_SYMBOLS and s not in index.classes_by_symbol and verdicts.ancestor(s) is None
        if promoted_entries and right_syms and (r_pkgs := frozenset(a.split('.', 1)[0] for a in _ancestor_closure_for_symbols(snapshot, right_syms) if '.' in a and _is_unres_ext(a))):
            for src_t, sym in promoted_entries:
                if sym is None or ('.' in sym and _is_unres_ext(sym) and sym.split('.', 1)[0] in r_pkgs):
                    raise NeedsInput(f"promoting unresolved external base `{sym or src_t}` from `{mixin.qualname}` ahead of `{owner.qualname}`'s remaining bases cannot be proved C3-consistent.", NeededInput.PROOF)
        c3_ok, c3_broken = _c3_lineage_is_consistent(snapshot, owner, rebuilt_syms)
        NeedsInput.fail_if(not c3_ok, f"collapsing `{mixin.qualname}` into `{owner.qualname}` produces an inconsistent C3 MRO for `{c3_broken}` (bases: {', '.join(rebuilt_bases)}).", NeededInput.PROOF)
        xfer_dec_lines, xfer_dc, force_field_kw_only = _reconcile_mixin_decorators(mixin, mixin_source, owner, owner_members)
        owner_parsed = parsed_by_path[owner.file_path]
        owner_mod = as_ast(owner_parsed.module, ast.Module)
        owner_has_future = owner_mod is not None and _module_has_future_annotations(owner_mod)
        owner_is_gen = bool(owner.node.type_params) or 'typing.Generic' in rem_ancs or any(_base_simple_name(b) == 'Generic' for b in owner.node.bases) or any(s == 'typing.Generic' or t == 'Generic' or t.startswith('Generic[') for t, s in promoted_entries)
        owner_fixed_args = tuple(ast.unparse(a) for a in dropped_sub_args)
        owner_def_tps = frozenset(nm for tp in owner.node.type_params if (nm := _type_param_name(tp)) and any(fn == 'default_value' and fv is not None for fn, fv in ast.iter_fields(tp)))
        owner_tps, owner_def_tps = (decl, owner_def_tps) if (decl := _declared_type_param_names(owner.node)) else (prom, frozenset()) if not owner_spec_gen and (prom := _generic_base_param_names(mixin.node)) else ((), frozenset())
        inherited_concrete = frozenset(m for a in rem_ancs if (af := index.classes_by_symbol.get(a) or verdicts.ancestor(a)) is not None for m in af.method_names if m not in af.abstract_method_names)
        owner_unann = _unannotated_class_assign_names(owner.node)
        kept_stmts = _kept_mixin_body_statements(mixin.node, owner_members, inherited_concrete, owner_unannotated_assigns=owner_unann)
        hoisted_vals = frozenset(_class_body_assignments(kept_stmts)[1])
        nontriv_mb = [b for b in mixin.node.bases if (nm := _base_simple_name(b)) and nm not in _TRIVIAL_BASES]
        promoted_base = ast.unparse(cand) if len(nontriv_mb) == 1 and isinstance((cand := nontriv_mb[0].value if isinstance(nontriv_mb[0], ast.Subscript) else nontriv_mb[0]), (ast.Name, ast.Attribute)) else ''
        owner_preserves_ctor = (
            '__init__' not in owner_members
            and '__new__' not in owner_members
            and not any((fnm := _dataclass_field_name(st)) and fnm not in mixin_members for st in owner.node.body)
        )
        mixin_cm_names: set[str] = set(_declared_classmethod_names(mixin.node))
        for m_anc in _ancestor_closure_for_symbols(snapshot, (mixin.symbol,)):
            if (m_anc_oc := _optional_overlap_class(snapshot, m_anc)):
                mixin_cm_names.update(_declared_classmethod_names(m_anc_oc.node))
        def _mk_collector(**kw) -> _MixinNameRefCollector:
            return _MixinNameRefCollector(mixin_simple, owner.facts.simple_name, owner_members=owner_members, mixin_members=mixin_members, promoted_base=promoted_base, hoisted_mixin_members=hoisted_vals, owner_is_generic=owner_is_gen, owner_fixed_type_args=owner_fixed_args, owner_type_params=owner_tps, owner_defaulted_type_params=owner_def_tps, mixin_type_params=mixin_tparams, owner_preserves_mixin_construction=owner_preserves_ctor, mixin_classmethod_names=frozenset(mixin_cm_names), **kw)
        self_ref_reps: tuple[tuple[int, int, int, str], ...] = ()
        coop_cand_stmts = tuple(
            st for st in mixin.node.body
            if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)) and st.name in owner_members
        )
        if mixin_simple in mixin_source and (kept_stmts or coop_cand_stmts):
            sc = _mk_collector(excluded_ids=frozenset(), can_use_promoted_base=bool(promoted_base), in_owner_file=True, owner_lineno=(mixin.node.end_lineno or mixin.node.lineno) + 1, has_future_annotations=owner_has_future, body_type_param_subs=type_param_subs)
            for st in (*kept_stmts, *coop_cand_stmts): sc.visit(st)
            NeedsInput.fail_if(sc.unsafe_ref, sc.unsafe_reason or f'`{mixin_simple}` has non-rewritable self-reference inside its folded body.', NeededInput.SOURCE_CHANGE)
            self_ref_reps = tuple(sc.span_replacements)
        hier_members: set[str] = set(owner_members) | set(mixin_members)
        for hsym in (*_ancestor_closure_for_symbols(snapshot, (owner.symbol,)), *index.descendant_symbols(owner.symbol)):
            if (hf := index.classes_by_symbol.get(hsym) or verdicts.ancestor(hsym)) is not None:
                hier_members.update(_class_declared_member_names_from_facts(hf))
        rationale = self.rationale_text(f'Folds single-consumer mixin `{mixin.qualname}` back into its sole concrete owner `{owner.qualname}` and deletes `{mixin.qualname}` (no pass-through facade).')
        coop_spans, inlined_super, coop_helper_lines, coop_intercepted = _plan_cooperative_super_inlines(mixin, mixin_source, owner, owner_source, type_param_subs=type_param_subs, self_ref_reps=self_ref_reps, mixin_name=mixin_simple, hierarchy_members=frozenset(hier_members))
        NeedsInput.fail_if((r := _intervening_mro_refusal(snapshot, mixin, owner, mixin_pos=mixin_pos, owner_base_syms=owner_base_syms, kept_stmts=kept_stmts, extra_super_stmts=inlined_super, intercepted_super_methods=coop_intercepted)), r, NeededInput.PROOF)
        NeedsInput.fail_if((r := _super_kwargs_typing_refusal(snapshot, mixin, owner, rebuilt_base_symbols=rebuilt_syms, kept_stmts=kept_stmts, inlined_super_stmts=inlined_super)), r, NeededInput.PROOF)
        is_dc_hier = xfer_dc or owner.facts.dataclass_declaration.generates_construction or any((d := index.classes_by_symbol.get(s)) is not None and d.dataclass_declaration.generates_construction for s in index.descendant_symbols(owner.symbol))
        hoisted_fields: dict[str, list[str]] = {}
        hoisted_stmts: list[ast.stmt] = []
        if is_dc_hier and mixin.facts.dataclass_declaration.generates_construction and (mf_names := frozenset(n for st in mixin.node.body if (n := _dataclass_field_name(st)))):
            o_lines, seen_kw = owner_source.splitlines(keepends=True), False
            for i, st in enumerate(owner.node.body):
                if isinstance(st, ast.AnnAssign) and _ast_leaf_name(st.annotation) == 'KW_ONLY': seen_kw = True; continue
                if not (nm := _dataclass_field_name(st)) or nm not in mf_names: continue
                NeedsInput.fail_if(seen_kw, f'`{owner.qualname}` overrides `{mixin.qualname}` dataclass field `{nm}` after `KW_ONLY`; reconcile field order before collapsing.', NeededInput.PROOF)
                NeedsInput.fail_if(_class_body_stmt_shares_line(owner.node, owner.node.body, i), f'`{owner.qualname}` overrides `{mixin.qualname}` field `{nm}` on a shared single/semicolon line; split lines before collapsing.', NeededInput.PROOF)
                s_ln, e_ln = statement_start_line(st), st.end_lineno or st.lineno
                hoisted_stmts.append(st)
                if (ad := _following_attr_doc(owner.node.body, i)) is not None: e_ln = ad.end_lineno or ad.lineno; hoisted_stmts.append(ad)
                hoisted_fields[nm] = list(o_lines[s_ln - 1:e_ln])
            if hoisted_stmts and not force_field_kw_only and not (owner.option('kw_only') == 'True'):
                hoisted_has_def = any(_dc_field_positional_kind(hst) == 'pos_def' for hst in hoisted_stmts)
                rem_has_non_def = any(st not in hoisted_stmts and _dc_field_positional_kind(st) == 'pos_req' for st in owner.node.body)
                NeedsInput.fail_if(hoisted_has_def and rem_has_non_def, f'hoisting defaulted field override on `{owner.qualname}` ahead of non-defaulted field would raise TypeError in `@dataclass`.', NeededInput.PROOF)
        field_lines, other_lines = _extract_mixin_member_lines(mixin.node, mixin_source, owner_members, ' ' * (owner.node.col_offset + 4), inherited_concrete=inherited_concrete, self_ref_reps=self_ref_reps, mixin_name=mixin_simple, hoisted_owner_fields=hoisted_fields, type_param_subs=type_param_subs, force_field_kw_only=force_field_kw_only, owner_unannotated_assigns=owner_unann)
        if coop_helper_lines:
            other_lines = [*other_lines, *(['\n'] if other_lines else []), *coop_helper_lines]
        if field_lines and is_dc_hier and not force_field_kw_only and not (owner.option('kw_only') == 'True'):
            mixin_has_def_dc = any(_dc_field_positional_kind(st) == 'pos_def' for st in kept_stmts)
            if mixin_has_def_dc:
                for sym_chk in (owner.symbol, *index.descendant_symbols(owner.symbol)):
                    if sym_chk in index.classes_by_symbol and (oc_chk := _optional_overlap_class(snapshot, sym_chk)) is not None:
                        if not (oc_chk.option('kw_only') == 'True') and any(_dc_field_positional_kind(cst) == 'pos_req' and cst not in hoisted_stmts for cst in oc_chk.node.body):
                            raise NeedsInput(f'folding defaulted field from `{mixin.qualname}` ahead of non-defaulted field on `{oc_chk.qualname}` would raise TypeError in `@dataclass`.', NeededInput.PROOF)
        NeedsInput.fail_if((owner.facts.dataclass_declaration.generates_construction or xfer_dc) and not mixin.facts.dataclass_declaration.generates_construction and _has_annassign_fields(mixin.node, excluded_names=owner_members), f'`{mixin.qualname}` is not a dataclass while `{owner.qualname}` is a dataclass; inlining annotated attributes would turn them into dataclass fields.', NeededInput.PROOF)
        if field_lines and is_dc_hier:
            for asym in _ancestor_closure_for_symbols(snapshot, tuple(s for i in range(mixin_pos) if (s := owner_base_syms.get(i)) is not None)):
                if (af := index.classes_by_symbol.get(asym)) is not None and af.dataclass_declaration.generates_construction and (_has_annassign_fields(ac.node) if (ac := _optional_overlap_class(snapshot, asym)) is not None else bool(af.own_dataclass_field_names)):
                    raise NeedsInput(f"`{owner.qualname}` inherits dataclass base `{af.qualname}` before `{mixin.qualname}`; inlining `{mixin.qualname}`'s fields would reorder `dataclasses.fields()` relative to `{af.qualname}`.", NeededInput.PROOF)
        mixin_kws, owner_kws = CallKeywords.of(mixin.node.keywords), CallKeywords.of(owner.node.keywords)
        NeedsInput.fail_if(mixin_kws.splats, f'`{mixin.qualname}` unpacks `**` class-header keywords; expand them explicitly before collapsing.', NeededInput.PROOF)
        if 'metaclass' in mixin_kws.by_name and 'metaclass' in owner_kws.by_name:
            mm, om = ast.unparse(mixin_kws.by_name['metaclass']), ast.unparse(owner_kws.by_name['metaclass'])
            NeedsInput.fail_if(om != mm, f'`{mixin.qualname}` declares `metaclass={mm}` while `{owner.qualname}` declares `metaclass={om}`; reconcile metaclasses before collapsing.', NeededInput.PROOF)
        carried_kws = tuple(k.node for k in mixin_kws.named if not (k.name == 'declared_name' and _is_none_const(k.value)) and k.name not in owner_kws.by_name)
        merged_kws = (*(owner_header.item_source_in(owner_header.source, k) for k in owner.node.keywords), *(ClassHeaderSpanSourceAuthority.item_source_in(mixin_source, k) for k in carried_kws))
        edits: list[NominalSourceEdit] = []
        hdr_lines = owner_header.with_items(tuple(rebuilt_bases), merged_kws) if merged_kws else owner_header.with_base_items(tuple(rebuilt_bases))
        if xfer_dec_lines:
            if owner.node.decorator_list:
                fdl = owner.node.decorator_list[0].lineno
                edits.append(SourceSpanEdit.from_replacement_lines(file_path=owner.file_path, start_line=fdl, end_line=fdl, replacement_lines=(*xfer_dec_lines, owner_source.splitlines(keepends=True)[fdl - 1]), rationale=rationale))
            else: hdr_lines = (*xfer_dec_lines, *hdr_lines)
        inline_pass_folded = len(owner.node.body) == 1 and isinstance(owner.node.body[0], ast.Pass) and owner.node.body[0].lineno <= owner_header.end_line and bool(field_lines or other_lines)
        if not inline_pass_folded:
            edits.extend(owner_header.source_edits(hdr_lines, file_path=owner.file_path, rationale=rationale))
        owner_name, pb_root, owner_end = owner.facts.simple_name, promoted_base.split('.', 1)[0], owner.node.end_lineno or owner.node.lineno
        ext_edits: list[NominalSourceEdit] = []
        owner_updated_lines: dict[int, str] = {}
        for parsed, parsed_src in mention_idx:
            if mixin_simple not in parsed_src: continue
            fp, syntax = parsed.file_path, parsed.syntax_index
            tree = syntax.module
            excl, owner_nid, in_def = set(), 0, fp in (mixin.file_path, owner.file_path)
            if in_def:
                if fp == mixin.file_path: excl.add(id(syntax.classes_by_line[mixin.node.lineno]))
                if fp == owner.file_path:
                    co = syntax.classes_by_line[owner.node.lineno]
                    excl.update(id(b) for b in co.bases); owner_nid = id(co)
            def _collect_bindings(p=parsed, t=tree, f=fp):
                b = _bindings_for_parsed_module(p, p.module_name, f)
                b.collect_module(t)
                return b
            bindings = snapshot.retained_operation_derivation(('factory_module_bindings', fp), _collect_bindings)
            is_owner_file = fp == owner.file_path
            col = _mk_collector(excluded_ids=frozenset(excl), can_use_promoted_base=bool(promoted_base) and (in_def or pb_root in bindings.all_bound), in_owner_file=is_owner_file, owner_lineno=owner.node.lineno, has_future_annotations=_module_has_future_annotations(tree), owner_end_lineno=owner_end if is_owner_file else 0, owner_node_id=owner_nid)
            col.visit(tree)
            NeedsInput.fail_if(col.unsafe_ref, col.unsafe_reason or f'`{mixin_simple}` has non-rewritable external reference in `{fp}`.', NeededInput.SOURCE_CHANGE)
            uses_owner = any(repl == owner_name for *_, repl in col.span_replacements)
            if in_def:
                if col.span_replacements:
                    if is_owner_file: owner_updated_lines = _apply_span_replacements_to_lines(parsed.source.splitlines(keepends=True), col.span_replacements, mixin_simple)
                    else: ext_edits.extend(SourceSpanEdit.from_replacement_lines(file_path=fp, start_line=ln, end_line=ln, replacement_lines=(u,), rationale=rationale) for ln, u in _apply_span_replacements_to_lines(parsed.source.splitlines(keepends=True), col.span_replacements, mixin_simple).items())
                    if uses_owner and fp == mixin.file_path and mixin.file_path != owner.file_path and owner_name not in bindings.all_bound:
                        ext_edits.append(_append_import_lines_edit(fp, parsed.source, tree, bindings.import_nodes, (f'from {owner_parsed.module_name} import {owner_name}',), frozenset(), rationale))
                continue
            valid_src_mods = (mixin_parsed.module_name, *sorted(allowed_reexports))
            imp_edits, _ = _redirect_consumer_from_imports(
                file_path=fp,
                parsed_source=parsed.source,
                tree=tree,
                bindings=bindings,
                valid_source_modules=valid_src_mods,
                primary_source_module=mixin_parsed.module_name,
                old_name=mixin_simple,
                target_module=owner_parsed.module_name,
                new_name=owner_name,
                uses_new_name=uses_owner,
                same_defining_file=owner.file_path == mixin.file_path,
                rationale=rationale,
            )
            if not imp_edits: continue
            ext_edits.extend(imp_edits)
            if col.span_replacements:
                ext_edits.extend(SourceSpanEdit.from_replacement_lines(file_path=fp, start_line=ln, end_line=ln, replacement_lines=(u,), rationale=rationale) for ln, u in _apply_span_replacements_to_lines(parsed.source.splitlines(keepends=True), col.span_replacements, mixin_simple).items())
        rem_other = other_lines
        for s_s, s_e, s_lines in coop_spans:
            NeedsInput.fail_if(any(ln in owner_updated_lines for ln in range(s_s, s_e + 1)), f'`{owner.qualname}` references `{mixin.qualname}` on the same line as a cooperative `super()` call; rewrite that reference before collapsing.', NeededInput.PROOF)
            rl = (*s_lines, '\n', *rem_other) if rem_other and s_e == owner_end else s_lines
            if rem_other and s_e == owner_end: rem_other = []
            edits.append(SourceSpanEdit.from_replacement_lines(file_path=owner.file_path, start_line=s_s, end_line=s_e, replacement_lines=rl, rationale=rationale))
        if inline_pass_folded:
            comb = [*field_lines, *(['\n'] if field_lines and rem_other else []), *rem_other]
            edits.append(SourceSpanEdit.from_replacement_lines(file_path=owner.file_path, start_line=owner_header.start_line, end_line=owner_header.end_line, replacement_lines=(*hdr_lines, *comb), rationale=rationale))
        else:
            _append_folded_member_edits(edits, owner, owner_source, field_lines, rem_other, rationale, owner_updated_lines=owner_updated_lines, hoisted_owner_stmts=tuple(hoisted_stmts))
        edits.extend(SourceSpanEdit.from_replacement_lines(file_path=owner.file_path, start_line=ln, end_line=ln, replacement_lines=(u,), rationale=rationale) for ln, u in sorted(owner_updated_lines.items()))
        raw_s, raw_e = _class_line_bounds(mixin.node)
        ms_lines = mixin_source.splitlines(keepends=True)
        prev_nb = next((i for i in range(raw_s - 1, 0, -1) if ms_lines[i - 1].strip()), None)
        next_nb = next((i for i in range(raw_e + 1, len(ms_lines) + 1) if ms_lines[i - 1].strip()), None)
        if next_nb is None: del_s, del_e = (prev_nb + 1 if prev_nb is not None else 1), len(ms_lines)
        elif prev_nb is None: del_s, del_e = 1, next_nb - 1
        elif (excess := (raw_s - 1 - prev_nb) + (next_nb - 1 - raw_e) - 2) <= 0: del_s, del_e = raw_s, raw_e
        else:
            eat_a = min(next_nb - 1 - raw_e, excess)
            del_s, del_e = raw_s - min(raw_s - 1 - prev_nb, excess - eat_a), raw_e + eat_a
        edits.append(SourceSpanEdit.from_replacement_lines(file_path=mixin.file_path, start_line=del_s, end_line=del_e, replacement_lines=(), rationale=rationale))
        if owner.file_path != mixin.file_path:
            if as_ast(mixin_parsed.module, ast.Module) is not None and owner_mod is not None:
                mb, ob = _TopLevelBindingsCollector(mixin_parsed.module_name), _TopLevelBindingsCollector(owner_parsed.module_name)
                mb.collect_module(mixin_parsed.module); ob.collect_module(owner_parsed.module)
                imps = _collect_cross_file_imports(mixin_node=mixin.node, mixin_module_name=mixin_parsed.module_name, mixin_bindings=mb, owner_module_name=owner_parsed.module_name, owner_bindings=ob, mixin_name=mixin_simple, owner_name=owner_name, include_decorators=bool(xfer_dec_lines), carried_keywords=carried_kws, carried_bases=tuple(promoted_nodes), carried_body=(*kept_stmts, *inlined_super))
                if force_field_kw_only is not None and field_lines and 'field' not in ob.all_bound and 'from dataclasses import field' not in imps: imps = (*imps, 'from dataclasses import field')
                _apply_cross_file_import_edits(edits=edits, mixin_module_name=mixin_parsed.module_name, owner_file_path=owner.file_path, owner_source=owner_source, owner_mod=owner_mod, owner_bindings=ob, mixin_name=mixin_simple, imports_to_add=imps, rationale=rationale)
            else: edits.extend(obsolete_import_edits(snapshot, owner.file_path, dropped_bases, rationale))
        elif owner_mod is not None:
            needs_local_field = force_field_kw_only is not None and bool(field_lines)
            extra_local_imps: list[str] = []
            if needs_local_field or promoted_generic:
                ob = _TopLevelBindingsCollector(owner_parsed.module_name); ob.collect_module(owner_mod)
                if needs_local_field and 'field' not in ob.all_bound:
                    extra_local_imps.append('from dataclasses import field')
                if promoted_generic and 'Generic' not in ob.all_bound:
                    extra_local_imps.append('from typing import Generic')
            if extra_local_imps:
                edits.append(_append_import_lines_edit(owner.file_path, owner_source, owner_mod, ob.import_nodes, tuple(extra_local_imps), frozenset(), rationale))
        edits.extend(ext_edits)
        return tuple(edits)


def evaluate_collapse_mixin_finding(synthesizer: FindingRecipeSynthesizer, finding: RefactorFinding, context: CodemodSelectorContext) -> FindingRecipeEvaluation:
    if len(finding.evidence) < 2: return synthesizer.rejected_evaluation('a single-consumer mixin finding names the mixin and its sole concrete owner', (NeededInput.PROOF,))
    index = context.execution_snapshot().overlap_class_index
    mixin_ev, owner_ev = finding.evidence[0], finding.evidence[1]
    if (mixin_sym := index.symbol_for(file_path=mixin_ev.file_path, qualname=mixin_ev.symbol)) is None or mixin_sym not in index.classes_by_symbol:
        return synthesizer.rejected_evaluation(f'`{mixin_ev.symbol}` is no longer present in the class index', (NeededInput.PROOF,))
    op = CollapseSingleConsumerMixinOperation(target=source_rewrite_target(index.classes_by_symbol[mixin_sym]))
    return synthesizer.prove_operation_for_finding(finding, context, op, f'Folds single-consumer mixin `{mixin_ev.symbol}` back into its sole concrete owner `{owner_ev.symbol}` and deletes `{mixin_ev.symbol}`.')


__all__ = ('CollapseSingleConsumerMixinOperation', 'evaluate_collapse_mixin_finding')
