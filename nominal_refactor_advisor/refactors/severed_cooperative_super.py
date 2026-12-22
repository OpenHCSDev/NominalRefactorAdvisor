from __future__ import annotations
from nominal_refactor_advisor.class_families.declarative import declare_record
import ast
from collections.abc import Sequence
from dataclasses import dataclass
from typing import ClassVar
from nominal_refactor_advisor.ast_projection import ExpressionReference
from nominal_refactor_advisor.codemod_payload import CodemodPayloadRecord
from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_selection_context import ResolvedClassTarget
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.codemod_source_edits import NominalSourceEdit, SourceInsertion, SourceTargetEditor, SourceTextGeometry, SourceTextSpanReplacement
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.semantic_match import as_ast
FunctionNode = ast.FunctionDef | ast.AsyncFunctionDef
SeveredCooperativeSuperSpec = declare_record('SeveredCooperativeSuperSpec', [('file_path', 'str'), ('line', 'int'), ('subclass_qualname', 'str'), ('method_name', 'str'), ('mixin_qualname', 'str')], _bases=(CodemodPayloadRecord,))
SeveredCooperativeSuperSite = declare_record('SeveredCooperativeSuperSite', [('spec', 'SeveredCooperativeSuperSpec'), ('mixin_file_path', 'str'), ('mixin_method_line', 'int')])

def _strip_leading_docstring(body: Sequence[ast.stmt]) -> tuple[ast.stmt, ...]:
    if body:
        match body[0]:
            case ast.Expr(value=ast.Constant(value=str())): return tuple(body[1:])
    return tuple(body)
_EMPTY_CONTAINER_CALL_NAMES = frozenset({'set', 'frozenset', 'tuple', 'list', 'dict'})
_FALSY_DEFAULT_CONSTANTS = frozenset({False, 0, 0.0, '', b''})

def _default_return_expr_probe(_root):
    is_none = False
    is_falsy_default = False
    _in_empty_call = False
    def _generic_visit(node: ast.AST) -> None: return
    def _visit(_node):
        nonlocal _in_empty_call, is_falsy_default, is_none
        match _node:
            case ast.Constant() as node:
                if _in_empty_call: return
                if (val := node.value) is None: is_none = True
                elif val in _FALSY_DEFAULT_CONSTANTS: is_falsy_default = True
            case ast.Tuple() as node:
                if not _in_empty_call: is_falsy_default = not node.elts
            case ast.List() as node:
                if not _in_empty_call: is_falsy_default = not node.elts
            case ast.Dict() as node:
                if not _in_empty_call: is_falsy_default = not node.keys
            case ast.Call() as node:
                if _in_empty_call: return
                if not node.args and (not node.keywords):
                    _in_empty_call = True
                    _visit(node.func)
                    _in_empty_call = False
            case ast.Name() as node:
                if _in_empty_call: is_falsy_default = node.id in _EMPTY_CONTAINER_CALL_NAMES
            case _: _generic_visit(_node)
    _visit(_root)
    return (is_none, is_falsy_default)

def _ellipsis_expr_probe(node: ast.AST): return False if (node := as_ast(node, ast.Constant)) is None else node.value is Ellipsis

def _classify_method_body_default(func: FunctionNode) -> tuple[bool, bool, bool]:
    non_delete, all_noop, saw_raise, saw_falsy = 0, True, False, False
    for stmt in _strip_leading_docstring(func.body):
        if isinstance(stmt, ast.Delete): continue
        non_delete += 1
        if isinstance(stmt, ast.Pass): continue
        if isinstance(stmt, ast.Expr):
            if not _ellipsis_expr_probe(stmt.value): all_noop = False
        elif isinstance(stmt, ast.Return):
            if stmt.value is not None:
                is_none, is_falsy = _default_return_expr_probe(stmt.value)
                if not is_none:
                    all_noop = False
                    if is_falsy: saw_falsy = True
        elif isinstance(stmt, ast.Raise): all_noop, saw_raise = False, True
        else: all_noop = False
    return (True, False, False) if non_delete == 0 else (all_noop, non_delete == 1 and saw_raise, non_delete == 1 and saw_falsy)

def _body_non_nested_nodes(func: FunctionNode) -> list[ast.AST]:
    found: list[ast.AST] = []
    def _visit(node: ast.AST) -> None:
        found.append(node)
        for child in ast.iter_child_nodes(node):
            match child:
                case ast.FunctionDef() | ast.AsyncFunctionDef() | ast.ClassDef(): continue
                case _: _visit(child)
    for stmt in func.body: _visit(stmt)
    return found

def _is_abstract_method(func: FunctionNode) -> bool:
    for dec in func.decorator_list:
        if (chain := ExpressionReference.decoded(dec).attribute_chain) and chain[-1] == 'abstractmethod': return True
    return False

def _is_super_call_to(node: ast.AST, method_name: str) -> bool:
    match node:
        case ast.Call(func=ast.Attribute(value=ast.Call(func=ast.Name(id='super')), attr=attr_name)) if attr_name == method_name: return True
    return False

def _is_direct_mixin_call(node: ast.AST, mixin_names: frozenset[str], method_name: str) -> bool:
    match node:
        case ast.Call(func=ast.Attribute(value=ast.Name(id=owner_name), attr=attr_name)) if owner_name in mixin_names and attr_name == method_name: return True
    return False

def _receiver_name(func: FunctionNode) -> str: return '' if not (all_pos := (*func.args.posonlyargs, *func.args.args)) else all_pos[0].arg

def _called_own_helpers(func: FunctionNode) -> frozenset[str]:
    if not (receiver := _receiver_name(func)): return frozenset()
    called: set[str] = set()
    for node in _body_non_nested_nodes(func):
        match node:
            case ast.Attribute(value=ast.Name(id=recv), attr=helper_name, ctx=ast.Load()) if recv == receiver and helper_name != func.name: called.add(helper_name)
    return frozenset(called)

def _method_calls_super_or_mixin(methods: dict[str, FunctionNode], start_method: str, target_method_name: str, mixin_names: frozenset[str]) -> bool:
    visited: set[str] = set()
    stack: list[str] = [start_method]
    while stack:
        if (current := stack.pop()) in visited: continue
        visited.add(current)
        if (func := methods.get(current)) is None: continue
        for node in _body_non_nested_nodes(func):
            if _is_super_call_to(node, target_method_name) or _is_direct_mixin_call(node, mixin_names, target_method_name): return True
        stack.extend((helper for helper in _called_own_helpers(func) if helper in methods and helper not in visited))
    return False

def _has_void_only_returns(func: FunctionNode) -> bool:
    for node in _body_non_nested_nodes(func):
        match node:
            case ast.Return(value=ast.expr()): return False
            case ast.Yield() | ast.YieldFrom(): return False
    return True

def _is_annotated_none_return(func: FunctionNode) -> bool:
    match func.returns:
        case ast.Constant(value=None): return True
    return False

def _render_forwarded_super_call(subclass_method: FunctionNode, mixin_method: FunctionNode) -> str | None:
    if isinstance(subclass_method, ast.AsyncFunctionDef) != isinstance(mixin_method, ast.AsyncFunctionDef): return None
    sub_pos = (*subclass_method.args.posonlyargs, *subclass_method.args.args)
    mix_pos = (*mixin_method.args.posonlyargs, *mixin_method.args.args)
    if not sub_pos or not mix_pos or len(sub_pos) != len(mix_pos) or ((sub_kwonly := [a.arg for a in subclass_method.args.kwonlyargs]) != [a.arg for a in mixin_method.args.kwonlyargs]) or (bool(subclass_method.args.vararg) != bool(mixin_method.args.vararg)) or (bool(subclass_method.args.kwarg) != bool(mixin_method.args.kwarg)):
        return None
    parts: list[str] = [a.arg for a in sub_pos[1:]]
    match subclass_method.args:
        case ast.arguments(vararg=ast.arg(arg=vararg_name)): parts.append(f'*{vararg_name}')
    parts.extend((f'{kw}={kw}' for kw in sub_kwonly))
    match subclass_method.args:
        case ast.arguments(kwarg=ast.arg(arg=kwarg_name)): parts.append(f'**{kwarg_name}')
    return f"super().{subclass_method.name}({', '.join(parts)})"

def _find_method_on_class(class_node: ast.ClassDef, method_name: str) -> FunctionNode | None:
    for stmt in class_node.body:
        match stmt:
            case ast.FunctionDef(name=name) | ast.AsyncFunctionDef(name=name) if name == method_name: return stmt
    return None

@dataclass(frozen=True, kw_only=True)
class RestoreCooperativeSuperOperation(RepositorySourceReprovedOperation):
    operation_key_value: ClassVar[str] = 'restore_cooperative_super'
    target: SourceRewriteTarget
    site: SeveredCooperativeSuperSpec
    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[NominalSourceEdit, ...]:
        mixin_target = ResolvedClassTarget.from_rewrite_target(snapshot, self.target)
        subclass_target = ResolvedClassTarget.from_rewrite_target(snapshot, SourceRewriteTarget(file_path=self.site.file_path, qualname=self.site.subclass_qualname))
        mixin_method = _find_method_on_class(mixin_target.node, self.site.method_name)
        subclass_method = _find_method_on_class(subclass_target.node, self.site.method_name)
        NeedsInput.fail_if(mixin_method is None or subclass_method is None, f'method `{self.site.method_name}` could not be resolved on `{self.site.subclass_qualname}` and `{self.site.mixin_qualname}`', NeededInput.PROOF)
        class_index = snapshot.required_class_family_index
        sub_sym = class_index.symbol_for(file_path=subclass_target.file_path, qualname=subclass_target.qualname)
        mixin_sym = class_index.symbol_for(file_path=mixin_target.file_path, qualname=mixin_target.qualname)
        NeedsInput.fail_if(sub_sym is None or mixin_sym is None, f'class index could not resolve `{self.site.subclass_qualname}` or `{self.site.mixin_qualname}`', NeededInput.PROOF)
        NeedsInput.fail_if(mixin_sym not in (sub_ancestors := class_index.ancestor_symbols(sub_sym)), f'`{self.site.subclass_qualname}` no longer inherits `{self.site.mixin_qualname}`', NeededInput.PROOF)
        has_terminal_base = any(((anc_cls := class_index.class_for(anc_sym)) is not None and _find_method_on_class(anc_cls.node, self.site.method_name) is not None for anc_sym in sub_ancestors[sub_ancestors.index(mixin_sym) + 1:]))
        NeedsInput.fail_if(not has_terminal_base, f'no scanned base after `{self.site.mixin_qualname}` declares `{self.site.method_name}`; cannot prove `super().{self.site.method_name}()` terminates', NeededInput.PROOF)
        geometry, file_path, mixin_qualname, rationale = (SourceTextGeometry(snapshot.sources_by_file_path[subclass_target.file_path]), subclass_target.file_path, self.site.mixin_qualname, self.rationale_text(f'Restore cooperative `super().{self.site.method_name}()` in `{self.site.subclass_qualname}` so `{self.site.mixin_qualname}` stays in C3 MRO.'))
        method_name = mixin_method.name
        if len((body_stmts := _strip_leading_docstring(mixin_method.body))) == 1:
            match body_stmts[0]:
                case ast.Return(value=ast.Tuple(elts=elts)) if elts and any((isinstance(elt, ast.Starred) and _is_super_call_to(elt.value, method_name) for elt in elts)):
                    if (_call_src := _render_forwarded_super_call(subclass_method, mixin_method)) is None:
                        raise NeedsInput(f'override `{subclass_method.name}` signature does not cleanly match cooperative mixin `{mixin_qualname}.{mixin_method.name}`', NeededInput.SOURCE_CHANGE)
                    if len((_body_stmts_2 := _strip_leading_docstring(subclass_method.body))) != 1:
                        raise NeedsInput(f'override `{subclass_method.name}` has multiple statements; splice `*{_call_src}` in source', NeededInput.SOURCE_CHANGE)
                    match _body_stmts_2[0]:
                        case ast.Return(value=ast.Tuple(elts=_elts) as tuple_node):
                            start, end = geometry.required_node_offsets(tuple_node)
                            star_item = f"*{('await ' if isinstance(subclass_method, ast.AsyncFunctionDef) else '')}{_call_src}"
                            if not _elts: replacement = f'({star_item},)'
                            else:
                                elt_sources = [geometry.source[geometry.required_node_offsets(_elt)[0]:geometry.required_node_offsets(_elt)[1]] for _elt in _elts]
                                replacement = f"({star_item}, {', '.join(elt_sources)})"
                            ast.parse(replacement, mode='eval')
                            return (geometry.nominal_edit(file_path=file_path, replacements=(SourceTextSpanReplacement.from_offsets(start_offset=start, end_offset=end, replacement_source=replacement),), rationale=rationale),)
                    raise NeedsInput(f'override `{subclass_method.name}` does not return a literal tuple; compose with `{mixin_qualname}.{mixin_method.name}` in source', NeededInput.SOURCE_CHANGE)
        if _is_annotated_none_return(mixin_method) and _has_void_only_returns(mixin_method) and any((isinstance(stmt, ast.Expr) and (_is_super_call_to(stmt.value, method_name) or (isinstance(stmt.value, ast.Await) and _is_super_call_to(stmt.value.value, method_name))) for stmt in body_stmts)):
            if not _has_void_only_returns(subclass_method):
                raise NeedsInput(f'override `{subclass_method.name}` returns a value and cannot mechanically prepend void cooperative `super()` from `{mixin_qualname}`', NeededInput.SOURCE_CHANGE)
            if (call_src := _render_forwarded_super_call(subclass_method, mixin_method)) is None:
                raise NeedsInput(f'override `{subclass_method.name}` signature does not cleanly match cooperative mixin `{mixin_qualname}.{mixin_method.name}`', NeededInput.SOURCE_CHANGE)
            if any((isinstance(node, ast.Return) for node in _body_non_nested_nodes(subclass_method))):
                raise NeedsInput(f'override `{subclass_method.name}` has explicit return paths; add `{call_src}` in source', NeededInput.SOURCE_CHANGE)
            if not (_body_stmts := _strip_leading_docstring(subclass_method.body)): raise NeedsInput(f'override `{subclass_method.name}` has an empty body', NeededInput.SOURCE_CHANGE)
            insert_line = _body_stmts[0].lineno
            return (SourceInsertion(file_path=file_path, insertion_line=insert_line, inserted_lines=SourceTargetEditor.source_lines(f"{geometry.line_indent(geometry.line_anchor_offset(insert_line))}{('await ' if isinstance(subclass_method, ast.AsyncFunctionDef) else '')}{call_src}\n"), rationale=rationale),)
        raise NeedsInput(f'cooperative mixin `{mixin_qualname}.{subclass_method.name}` wraps or guards `super().{subclass_method.name}`; restore MRO chaining or move the subclass specialization to a hook in source', NeededInput.SOURCE_CHANGE)
__all__ = ('RestoreCooperativeSuperOperation', 'SeveredCooperativeSuperFindingRecipeSynthesizer', 'SeveredCooperativeSuperSite', 'SeveredCooperativeSuperSpec')
