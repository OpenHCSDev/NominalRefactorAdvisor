from __future__ import annotations
from nominal_refactor_advisor.class_symbols import _parse_annotation_expr
import ast
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from nominal_refactor_advisor.ast_field_decoders import declared_annotations, import_modules, optional_values
from nominal_refactor_advisor.ast_projection import ExpressionReference
from nominal_refactor_advisor.class_index import ModuleNominalBindingTimeline
from nominal_refactor_advisor.lexical_bindings import LEXICAL_SCOPE_BINDING_AUTHORITY
from nominal_refactor_advisor.lexical_scopes import FunctionBindingProjection
from nominal_refactor_advisor.python_module_identity import PythonImportNamespace
from nominal_refactor_advisor.query_ast_probes import _ARGPARSE_DECL_CALL_NAMES, _FirstUseIndex, _PASSTHROUGH_ITER_FUNCS, _answered_from, _bare_name_id, _collect_bound_targets, _compact_expr_label, _constant_str_values, _dotted_name, _is_enumerate_call, _is_items_call, _is_property_decorator, _leading_positional_args, _name_or_attr_tail, _statement_blocks, argparse_dest
from nominal_refactor_advisor.query_records import ArgvBuilderTuple, CallArgTuple, CallShapeTuple, CallSiteTuple, ClassCallTuple, ConstructionTuple, DeclareAccess, FamilyRosterTuple, FieldAccessTuple, MemberBindingTuple, MemberTypeTuple, ParamSignatureTuple, ReadAccess, ReceiverConstructionTuple, ReferenceSiteTuple, SELF_TYPE_SENTINEL, SignatureTuple, SuperCallTuple, WriteAccess, _CLI_RUNNER_TOKENS, _CONTAINER_ELEMENT_WRAPPERS, _FAMILY_ITER_METHOD_NAMES, _MAPPING_VALUE_MARK, _MAPPING_VALUE_VIEWS, _MAPPING_VALUE_WRAPPERS, _MAX_ROSTER_LITERAL_ITEMS, _MEMBER_ROSTER_ATTR_NAMES, _NON_CLASS_TYPE_NAMES, _SIGNATURE_KEEPING_DECORATORS, _TYPE_WRAPPER_NAMES, _is_receiver_param_name, _looks_like_class_identifier, extract_cli_flags, extract_cli_scripts, has_cli_runner_token, iterated_type, mapping_value_type

_ATTR_CALL_ACCESS_MODES = {'getattr': ReadAccess.label, 'hasattr': ReadAccess.label, 'setattr': WriteAccess.label, 'object.__setattr__': WriteAccess.label}
_SET_ROSTER_CALLS = frozenset({'frozenset', 'set'})
_KEY_LAMBDA_CALLS = frozenset({'sorted', 'min', 'max'})
_FIRST_LAMBDA_CALLS = frozenset({'map', 'filter'})

@dataclass(frozen=True)
class _ConstructionUse:
    constructed: str
    scope: str
    block: Sequence[ast.stmt]
    position: int
    target: ast.expr
    def resolve(self, first_uses: _FirstUseIndex) -> ConstructionTuple:
        member, literal, handed_on = first_uses.for_suffix(self.block, self.position, self.target)
        return (self.constructed, self.scope, self.block[self.position].lineno, first_uses.label(self.target), member, literal, handed_on)

def first_docstring_line(node: ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    return doc.splitlines()[0].strip() if (doc := ast.get_docstring(node, clean=True)) else ''

def _decorator_tails(node: ast.FunctionDef | ast.AsyncFunctionDef) -> frozenset[str]:
    return frozenset(_name_or_attr_tail(dec) for dec in node.decorator_list)

def precollect_class_body(collector: _ReferenceAndFieldCollector, member_types: dict[str, tuple[str, str]], body: Sequence[ast.stmt]) -> None:
    for stmt in body:
        match stmt:
            case ast.AnnAssign():
                if not (field_name := _bare_name_id(stmt.target)): continue
                val_t, elem_t = collector._type_from_annotation(stmt.annotation), collector._elem_type_from_annotation(stmt.annotation)
                if val_t or elem_t: member_types[field_name] = (val_t, elem_t)
            case ast.FunctionDef() | ast.AsyncFunctionDef():
                collector._class_method_declarations.setdefault(collector._current_class_fqn(), {})[stmt.name] = stmt
                for ret_ann in declared_annotations(stmt):
                    val_t, elem_t = collector._raw_type_from_annotation(ret_ann), collector._elem_type_from_annotation(ret_ann)
                    if val_t or elem_t: member_types[stmt.name] = (val_t, elem_t)

def _bind_target_var_or_self_field(collector: _ReferenceAndFieldCollector, target: ast.expr, inferred_type: str, elem_type: str='', expr_chain: str='') -> None:
    if (ident := _bare_name_id(target)):
        collector._bind_var_type(ident, inferred_type, elem_type, expr_chain)
        return
    if not any((inferred_type, elem_type, expr_chain)) or not isinstance(target, ast.Attribute): return
    owner, attr = (target.value, target.attr)
    value_key = f'@T:{inferred_type}' if inferred_type else expr_chain
    if _bare_name_id(owner) == 'self':
        if not (cur_cls := collector._current_class_fqn()): return
        if inferred_type or elem_type:
            member_map = collector._class_member_types.setdefault(cur_cls, {})
            existing = member_map.get(attr, ('', ''))
            member_map[attr] = (existing[0] or inferred_type, existing[1] or elem_type)
        elif value_key: collector.member_bindings.append((f'@T:{cur_cls}', attr, value_key))
    elif value_key:
        owner_type, owner_chain = collector._receiver_type_and_chain(owner)
        if (target_key := (f'@T:{owner_type}' if owner_type else owner_chain)): collector.member_bindings.append((target_key, attr, value_key))

@dataclass(frozen=True)
class _NestedFunctionDeclaration:
    scope: tuple[str, ...]
    node: ast.FunctionDef | ast.AsyncFunctionDef

class _ReferenceAndFieldCollector:
    @classmethod
    def for_external(cls, namespace: PythonImportNamespace, top_bindings: Mapping[str, str], local_names: frozenset[str], tree: ast.Module) -> _ReferenceAndFieldCollector:
        return cls(module_name=namespace.import_name, module_bindings=ModuleNominalBindingTimeline.from_syntax(tree, namespace), top_bindings=top_bindings, local_top_level=local_names, local_class_names=local_names, first_uses=_FirstUseIndex.of(tree))
    def __init__(self, *, module_name: str, module_bindings: ModuleNominalBindingTimeline, top_bindings: Mapping[str, str], local_top_level: frozenset[str], local_class_names: frozenset[str]=frozenset(), first_uses: _FirstUseIndex) -> None:
        self._first_uses = first_uses
        self._module_name = module_name
        self._module_bindings = module_bindings
        self._module_snapshot = module_bindings.final_snapshot
        self._top_bindings = top_bindings
        self._local_top_level = local_top_level
        self._local_class_names = local_class_names
        self._scope_stack: list[str] = []
        self._class_stack: list[str] = []
        self._receiver_stack: list[str] = []
        self._class_receiver_stack: list[str] = []
        self._local_imports: dict[str, str] = {}
        self._local_bound_stack: list[frozenset[str]] = []
        self._class_scope_bindings: dict[str, FunctionBindingProjection] = {}
        self._var_type_stack: list[dict[str, str]] = [{}]
        self._var_elem_type_stack: list[dict[str, str]] = [{}]
        self._var_chain_stack: list[dict[str, str]] = [{}]
        self._class_member_types: dict[str, dict[str, tuple[str, str]]] = {}
        self._class_method_declarations: dict[str, dict[str, ast.FunctionDef | ast.AsyncFunctionDef]] = {}
        self._local_return_types: dict[str, tuple[str, str]] = {}
        self._lambda_arg_hints: dict[int, tuple[str, str]] = {}
        self._covered_ref_node_ids: set[int] = set()
        self._covered_roster_ids: set[int] = set()
        self._covered_argv_ids: set[int] = set()
        self._docstring_const_ids: set[int] = set()
        self._argparse_decl_depth = self._joined_str_depth = self._loop_depth = self._next_call_id = 0
        self.references: list[ReferenceSiteTuple] = []
        self.field_accesses: list[FieldAccessTuple] = []
        self.call_sites: list[CallSiteTuple] = []
        self.rosters: list[FamilyRosterTuple] = []
        self.argv_builders: list[ArgvBuilderTuple] = []
        self.namespace_dests: list[str] = []
        self.module_func_types: dict[str, tuple[str, str]] = {}
        self.param_signatures: list[ParamSignatureTuple] = []
        self.call_args: list[CallArgTuple] = []
        self.member_bindings: list[MemberBindingTuple] = []
        self.signatures: list[SignatureTuple] = []
        self.call_shapes: list[CallShapeTuple] = []
        self.class_calls: list[ClassCallTuple] = []
        self.constructions: list[ConstructionTuple] = []
        self._construction_uses: list[_ConstructionUse] = []
        self.receiver_constructions: list[ReceiverConstructionTuple] = []
        self.super_calls: list[SuperCallTuple] = []
        self.docstrings: list[tuple[str, str]] = []
        self.nested_functions: list[_NestedFunctionDeclaration] = []
    def generic_visit(self, node: ast.AST) -> None:
        for child in ast.iter_child_nodes(node): self.visit(child)
    def visit(self, node: ast.AST) -> None:
        match node:
            case ast.Module(): self.visit_Module(node)
            case ast.ClassDef(): self.visit_ClassDef(node)
            case ast.FunctionDef() | ast.AsyncFunctionDef(): self._visit_function(node)
            case ast.Lambda(): self.visit_Lambda(node)
            case ast.Call(): self.visit_Call(node)
            case ast.Attribute(): self.visit_Attribute(node)
            case ast.Name(): self.visit_Name(node)
            case ast.Assign(): self.visit_Assign(node)
            case ast.AnnAssign(): self.visit_AnnAssign(node)
            case ast.AugAssign(): self.generic_visit(node); self._record_class_writes((node.target,), line=node.lineno)
            case ast.NamedExpr(): self.visit_NamedExpr(node)
            case ast.For() | ast.AsyncFor(): self._visit_for(node)
            case ast.While(): self.visit_While(node)
            case ast.If(): self.visit_If(node)
            case ast.With(): self._visit_with(node, '__enter__')
            case ast.AsyncWith(): self._visit_with(node, '__aenter__')
            case ast.ListComp() | ast.SetComp() | ast.GeneratorExp(): self._visit_comprehension(node.generators, (node.elt,))
            case ast.DictComp(): self._visit_comprehension(node.generators, (node.key, node.value))
            case ast.Dict(): self._record_roster(node, lineno=node.lineno, container_kind='dict', key_nodes=node.keys); self.generic_visit(node)
            case ast.Set(): self._record_roster(node, lineno=node.lineno, container_kind='set', key_nodes=node.elts); self.generic_visit(node)
            case ast.Tuple(): self._record_roster(node, lineno=node.lineno, container_kind='tuple', key_nodes=node.elts); self._record_argv_sequence(node, kind='tuple_argv'); self.generic_visit(node)
            case ast.List(): self._record_roster(node, lineno=node.lineno, container_kind='list', key_nodes=node.elts); self._record_argv_sequence(node, kind='list_argv'); self.generic_visit(node)
            case ast.JoinedStr(): self.visit_JoinedStr(node)
            case ast.Constant(): self.visit_Constant(node)
            case ast.Import(): self.visit_Import(node)
            case ast.ImportFrom(): self.visit_ImportFrom(node)
            case _: self.generic_visit(node)
    def visit_Module(self, node: ast.Module) -> None:
        for position, statement in enumerate(node.body):
            self._module_snapshot = self._module_bindings.snapshots[position]
            self.visit(statement)
        self.constructions.extend(use.resolve(self._first_uses) for use in self._construction_uses)
        self._construction_uses.clear()
    def _mark_leading_docstring(self, body: Sequence[ast.stmt]) -> None:
        if body and isinstance(body[0], ast.Expr) and _constant_str_values(body[0].value): self._docstring_const_ids.add(id(body[0].value))
    def precollect_module(self, tree: ast.Module) -> None:
        self._mark_leading_docstring(tree.body)
        for item in tree.body:
            match item:
                case ast.FunctionDef() | ast.AsyncFunctionDef():
                    for ann in declared_annotations(item):
                        vt, et = self._type_from_annotation(ann), self._elem_type_from_annotation(ann)
                        if vt or et: self._local_return_types[item.name] = self.module_func_types[item.name] = (vt, et)
                case ast.AnnAssign():
                    if (ident := _bare_name_id(item.target)):
                        vt, et = self._type_from_annotation(item.annotation), self._elem_type_from_annotation(item.annotation)
                        if vt or et: self.module_func_types[ident] = (vt, et)
    def class_member_type_rows(self, cls_fqn: str) -> tuple[MemberTypeTuple, ...]: return () if not (mm := self._class_member_types.get(cls_fqn)) else tuple((n, vt, et) for n, (vt, et) in sorted(mm.items()) if vt or et)
    def module_func_type_rows(self) -> tuple[MemberTypeTuple, ...]: return tuple((n, vt, et) for n, (vt, et) in sorted(self.module_func_types.items()) if vt or et)
    def _scope(self) -> str: return self._module_name if not self._scope_stack else f"{self._module_name}.{'.'.join(self._scope_stack)}"
    def _current_class_fqn(self) -> str: return '' if not self._class_stack else f"{self._module_name}.{'.'.join(self._class_stack)}"
    def _raw_union_type(self, members: Sequence[ast.expr]) -> str: return next(iter(ts)) if len((ts := {self._raw_type_from_annotation(m) for m in members if ast.unparse(m) != 'None'})) == 1 else ''
    def _local_method_value_types(self, cls_fqn: str, attr: str) -> tuple[str, str]:
        node = self._class_method_declarations[cls_fqn][attr]
        value_types = ('', '')
        invocation_types = self._class_member_types.get(cls_fqn, {}).get(attr, ('', ''))
        for dec in reversed(node.decorator_list):
            if _is_property_decorator(dec): value_types = invocation_types
            elif _name_or_attr_tail(dec) not in _SIGNATURE_KEEPING_DECORATORS:
                applied = ast.Call(func=dec, args=[], keywords=[])
                value_types = (self._infer_expr_type(applied), self._raw_elem_type(applied))
                invocation_types = self._class_member_types.get(value_types[0], {}).get('__call__', ('', ''))
        return value_types
    @staticmethod
    def _bind_self_type(type_name: str, cls_fqn: str) -> str: return cls_fqn if type_name == SELF_TYPE_SENTINEL else type_name
    def _lookup_local_class_member_val(self, cls_fqn: str, attr: str) -> str:
        val = self._local_method_value_types(cls_fqn, attr)[0] if attr in self._class_method_declarations.get(cls_fqn, {}) else self._class_member_types.get(cls_fqn, {}).get(attr, ('', ''))[0]
        return self._lookup_local_class_member_call_val((val := self._bind_self_type(val, cls_fqn)), '__get__') or val
    def _lookup_local_class_member_call_val(self, cls_fqn: str, attr: str) -> str: return self._bind_self_type(self._class_member_types.get(cls_fqn, {}).get(attr, ('', ''))[0], cls_fqn)
    def _resolve_head(self, name: str) -> str:
        if name in self._local_imports: return self._local_imports[name]
        if any(name in frame for frame in self._local_bound_stack): return ''
        return binding.qualified_name if (binding := (self._module_bindings.final_snapshot if self._local_bound_stack else self._module_snapshot).binding_for(name)) is not None else f'{self._module_name}.{name}' if name in self._local_top_level else ''
    def _resolve_type_symbol(self, dotted: str) -> str:
        if not dotted or (tail := dotted.rsplit('.', 1)[-1]) in _NON_CLASS_TYPE_NAMES: return ''
        head, sep, rest = dotted.partition('.')
        if head in self._local_imports: return f'{self._local_imports[head]}.{rest}' if sep else self._local_imports[head]
        if head in self._top_bindings: return f'{self._top_bindings[head]}.{rest}' if sep else self._top_bindings[head]
        return f'{self._module_name}.{dotted}' if head in self._local_top_level else dotted if _looks_like_class_identifier(tail) else ''
    def _parse_string_ann(self, text: str) -> ast.expr | None:
        if not (stripped := text.strip()) or len(stripped) > 160: return None
        try: return ast.parse(stripped, mode='eval').body
        except SyntaxError: return None
    def _raw_type_from_annotation(self, ann: ast.expr) -> str:
        match ann:
            case ast.Constant():
                res = ''
                for raw in _constant_str_values(ann):
                    res = self._raw_type_from_annotation(parsed) if (parsed := self._parse_string_ann(raw)) is not None else ''
                return res
            case ast.Name(): return SELF_TYPE_SENTINEL if ann.id == SELF_TYPE_SENTINEL else self._resolve_type_symbol(ann.id)
            case ast.Attribute(): return SELF_TYPE_SENTINEL if (dotted := _dotted_name(ann)).rsplit('.', 1)[-1] == SELF_TYPE_SENTINEL else self._resolve_type_symbol(dotted)
            case ast.BinOp(op=ast.BitOr()): return self._raw_union_type((ann.left, ann.right))
            case ast.Subscript():
                if (bt := _dotted_name(ann.value).rsplit('.', 1)[-1]) in _TYPE_WRAPPER_NAMES:
                    if bt == 'Annotated' and isinstance(ann.slice, (ast.Tuple, ast.List, ast.Set)) and ann.slice.elts: return self._raw_type_from_annotation(ann.slice.elts[0])
                    return self._raw_type_from_annotation(ann.slice)
                if bt == 'Union': return self._raw_union_type(tuple(ann.slice.elts) if isinstance(ann.slice, (ast.Tuple, ast.List, ast.Set)) else ())
                return '' if bt in _CONTAINER_ELEMENT_WRAPPERS else self._raw_type_from_annotation(ann.value)
            case _: return ''
    def _type_from_annotation(self, ann: ast.expr) -> str: return self._bind_self_type(self._raw_type_from_annotation(ann), self._current_class_fqn())
    def _elem_type_from_annotation(self, ann: ast.expr) -> str:
        match ann:
            case ast.Constant():
                res = ''
                for raw in _constant_str_values(ann):
                    res = self._elem_type_from_annotation(parsed) if (parsed := self._parse_string_ann(raw)) is not None else ''
                return res
            case ast.BinOp(op=ast.BitOr()): return self._elem_type_from_annotation(ann.left) or self._elem_type_from_annotation(ann.right)
            case ast.Subscript():
                if (bt := _dotted_name(ann.value).rsplit('.', 1)[-1]) in _TYPE_WRAPPER_NAMES: return self._elem_type_from_annotation(ann.slice)
                if bt in _CONTAINER_ELEMENT_WRAPPERS:
                    elts = tuple(ann.slice.elts) if isinstance(ann.slice, (ast.Tuple, ast.List, ast.Set)) else ()
                    return '' if len(elts) > 1 and ast.unparse(elts[1]) != '...' else self._type_from_annotation(elts[0] if elts else ann.slice)
                if bt in _MAPPING_VALUE_WRAPPERS:
                    elts = tuple(ann.slice.elts) if isinstance(ann.slice, (ast.Tuple, ast.List, ast.Set)) else ()
                    if (vt := (self._type_from_annotation(elts[1]) if len(elts) == 2 else '')): return f'{_MAPPING_VALUE_MARK}{vt}'
        return ''
    def _push_type_frame(self, var_types: dict[str, str] | None=None, elem_types: dict[str, str] | None=None, var_chains: dict[str, str] | None=None) -> None:
        self._var_type_stack.append(dict(var_types) if var_types else {})
        self._var_elem_type_stack.append(dict(elem_types) if elem_types else {})
        self._var_chain_stack.append(dict(var_chains) if var_chains else {})
    def _pop_type_frame(self) -> None:
        self._var_type_stack.pop(); self._var_elem_type_stack.pop(); self._var_chain_stack.pop()
    def _binding_frame(self, name: str) -> int: return next((p for p in range(len(self._var_type_stack) - 1, -1, -1) if name in self._var_type_stack[p] or name in self._var_chain_stack[p]), -1)
    def _lookup_var_type(self, name: str) -> str: return self._var_type_stack[p].get(name, '') if (p := self._binding_frame(name)) >= 0 else ''
    def _lookup_var_elem_type(self, name: str) -> str:
        if (p := self._binding_frame(name)) >= 0: return self._var_elem_type_stack[p].get(name, '')
        return next((f[name] for f in reversed(self._var_elem_type_stack) if f.get(name)), '')
    def _lookup_var_chain(self, name: str) -> str: return self._var_chain_stack[p].get(name, '') if (p := self._binding_frame(name)) >= 0 else ''
    def _bind_var_type(self, name: str, resolved_type: str, elem_type: str='', expr_chain: str='') -> None:
        self._local_imports.pop(name, None)
        self._var_type_stack[-1][name] = resolved_type
        for frame, value in ((self._var_chain_stack[-1], '' if resolved_type else expr_chain), (self._var_elem_type_stack[-1], elem_type)):
            frame.pop(name, None)
            if value: frame[name] = value
    def _infer_expr_type(self, expr: ast.expr) -> str:
        match expr:
            case ast.Name():
                if (bound := self._lookup_var_type(expr.id)): return bound
                if (bool(self._receiver_stack) and self._receiver_stack[-1] == expr.id): return self._current_class_fqn()
                return resolved if (resolved := self._resolve_head(expr.id)) and (expr.id in self._local_class_names or _looks_like_class_identifier(expr.id)) else ''
            case ast.Attribute():
                if _bare_name_id(expr.value) == 'self': return self._lookup_local_class_member_val(cc, expr.attr) if (cc := self._current_class_fqn()) else ''
                if (dotted := _dotted_name(expr)) and _looks_like_class_identifier(expr.attr) and (resolved := self._resolve_type_symbol(dotted)): return resolved
                return self._lookup_local_class_member_val(it, expr.attr) if (it := self._infer_expr_type(expr.value)) else ''
            case ast.Call():
                match expr.func:
                    case ast.Name(id='cls' | 'super'): return self._current_class_fqn()
                    case ast.Name(id='type'): return self._infer_expr_type(expr.args[0]) if len(expr.args) == 1 else ''
                    case ast.Name(id=fn): return self._resolve_type_symbol(fn) if fn in self._local_class_names or _looks_like_class_identifier(fn) else self._local_return_types.get(fn, ('', ''))[0]
                    case ast.Attribute(value=val, attr=attr):
                        if attr == '__new__' and expr.args and (alloc := self._infer_expr_type(expr.args[0])): return alloc
                        if (ot := self._infer_expr_type(val)): return self._lookup_local_class_member_call_val(ot, attr)
                        return self._resolve_type_symbol(d) if _looks_like_class_identifier(attr) and (d := _dotted_name(expr.func)) else ''
                    case ast.Call(): return self._infer_expr_type(expr.func)
            case ast.Subscript() if not isinstance(expr.slice, ast.Slice):
                return mapping_value_type(self._lookup_var_elem_type(ident) if (ident := _bare_name_id(expr.value)) else self._raw_elem_type(expr.value))
            case ast.IfExp():
                bt, et = self._infer_expr_type(expr.body), self._infer_expr_type(expr.orelse)
                return bt if (bt and not et) or bt == et else et if (et and not bt) else ''
        return ''
    def _raw_elem_type(self, container: ast.expr) -> str:
        match container:
            case ast.Name(): return self._lookup_var_elem_type(container.id)
            case ast.Attribute(): return self._bind_self_type(self._local_method_value_types(ot, container.attr)[1] if container.attr in self._class_method_declarations.get(ot, {}) else self._class_member_types.get(ot, {}).get(container.attr, ('', ''))[1], ot) if (ot := self._infer_expr_type(container.value)) else ''
            case ast.Call():
                if (cn := _bare_name_id(container.func)) in _PASSTHROUGH_ITER_FUNCS and container.args: return self._infer_iter_elem_type(container.args[0])
                if cn in self._local_return_types: return self._local_return_types[cn][1]
                if isinstance(container.func, ast.Attribute):
                    owner, attr = container.func.value, container.func.attr
                    if (ot := self._infer_expr_type(owner)) and (elem := self._bind_self_type(self._class_member_types.get(ot, {}).get(attr, ('', ''))[1], ot)): return elem
                    if attr in _FAMILY_ITER_METHOD_NAMES: return self._family_element_type(ot, container)
                    if attr in _MAPPING_VALUE_VIEWS: return mapping_value_type(self._raw_elem_type(owner))
            case ast.Tuple(elts=elts) | ast.List(elts=elts) | ast.Set(elts=elts) if elts:
                inferred = [t for e in elts if (t := self._infer_expr_type(e))]
                return inferred[0] if inferred and len(set(inferred)) == 1 else ''
            case ast.GeneratorExp(generators=gens, elt=elt) | ast.ListComp(generators=gens, elt=elt) | ast.SetComp(generators=gens, elt=elt):
                for gen in gens: self._push_type_frame(); self._bind_loop_target(gen.target, gen.iter)
                res = self._infer_expr_type(elt)
                for _ in gens: self._pop_type_frame()
                return res
        return ''
    def _family_element_type(self, family: str, call: ast.Call) -> str: return next((c for a in call.args if (c := self._infer_expr_type(a))), family)
    def _infer_iter_elem_type(self, iter_expr: ast.expr) -> str: return iterated_type(self._raw_elem_type(iter_expr))
    def _infer_expr_chain(self, expr: ast.expr) -> str:
        match expr:
            case ast.Name():
                if (bc := self._lookup_var_chain(expr.id)): return bc
                if expr.id in self._local_return_types: return ''
                return f'@F:{r}' if (r := self._resolve_head(expr.id)) and not _looks_like_class_identifier(expr.id) else ''
            case ast.Attribute():
                if (ot := self._infer_expr_type(expr.value)): return f'@T:{ot}|.{expr.attr}'
                return f'{oc}|.{expr.attr}' if (oc := self._infer_expr_chain(expr.value)) else ''
            case ast.Call():
                if (cn := _bare_name_id(expr.func)) == 'type' and len(expr.args) == 1: return self._infer_expr_chain(expr.args[0])
                if cn in _PASSTHROUGH_ITER_FUNCS and expr.args: return self._infer_expr_chain(expr.args[0])
                if cn: return f'@F:{r}' if (r := self._resolve_head(cn)) else ''
                if isinstance(expr.func, ast.Attribute):
                    owner, attr = expr.func.value, expr.func.attr
                    if (ot := self._infer_expr_type(owner)): return f'@E:{self._family_element_type(ot, expr)}' if attr in _FAMILY_ITER_METHOD_NAMES else f'@T:{ot}|.{attr}()'
                    if (oc := self._infer_expr_chain(owner)): return f'{oc}|values' if attr in _MAPPING_VALUE_VIEWS else f'{oc}|.{attr}()'
                    if (dotted := _dotted_name(expr.func)):
                        head, sep, rest = dotted.partition('.')
                        if (r := self._resolve_head(head)): return f'@F:{r}.{rest}' if sep else f'@F:{r}'
                    return ''
                return self._infer_expr_chain(expr.func) if isinstance(expr.func, ast.Call) else ''
            case ast.Subscript(): return f'{oc}|[]' if (oc := self._infer_expr_chain(expr.value)) else ''
            case ast.IfExp(): return self._infer_expr_chain(expr.body) or self._infer_expr_chain(expr.orelse)
        return ''
    def _receiver_type_and_chain(self, expr: ast.expr) -> tuple[str, str]: return (lt, '') if (lt := self._infer_expr_type(expr)) else ('', self._infer_expr_chain(expr))
    def _infer_iter_elem_type_or_chain(self, iter_expr: ast.expr) -> tuple[str, str]:
        if (et := self._infer_iter_elem_type(iter_expr)): return (et, '')
        return ('', '') if not (ch := self._infer_expr_chain(iter_expr)) else (ch[3:], '') if ch.startswith('@E:') else ('', f'{ch}|*')
    def _hint_lambda_arg(self, maybe_lambda: ast.expr, iter_expr: ast.expr) -> None:
        if not isinstance(maybe_lambda, ast.Lambda): return
        et, ec = self._infer_iter_elem_type_or_chain(iter_expr)
        if et or ec: self._lambda_arg_hints[id(maybe_lambda)] = (et, ec)
    def _extract_roster_key(self, node: ast.expr) -> tuple[str, ...]:
        match node:
            case ast.Constant(): return tuple(_constant_str_values(node))
            case ast.Attribute() if node.attr in _MEMBER_ROSTER_ATTR_NAMES and (d := _dotted_name(node.value)): return (f'@member:{self._resolve_type_symbol(d) or d}',)
        return ()
    def _record_roster(self, node: ast.AST, *, lineno: int, container_kind: str, key_nodes: Sequence[ast.expr | None]) -> None:
        if id(node) in self._covered_roster_ids or len(key_nodes) < 2 or len(key_nodes) > _MAX_ROSTER_LITERAL_ITEMS: return
        keys: list[str] = []
        seen: set[str] = set()
        for item in key_nodes:
            if not item: return
            if not (extracted := self._extract_roster_key(item)):
                if container_kind != 'dict': return
                continue
            if (kv := extracted[0]) not in seen: seen.add(kv); keys.append(kv)
        if len(keys) >= 2:
            self._covered_roster_ids.add(id(node))
            self.rosters.append((lineno, self._scope(), container_kind, tuple(keys)))
    def _mark_covered_dotted(self, node: ast.expr) -> None: self._covered_ref_node_ids.update(id(d) for d in ast.walk(node))
    def _add_ref(self, target: str, *, line: int, role: str, expr: str) -> None: self.references.append((target, line, self._scope(), role, expr))
    def _add_field(self, field_name: str, *, line: int, mode: str, owner_hint: str, receiver_type: str='', receiver_chain: str='') -> None: self.field_accesses.append((field_name, line, self._scope(), mode, owner_hint, self._loop_depth, receiver_type, receiver_chain))
    def _add_call(self, callee_leaf: str, callee_dotted: str, *, line: int, expr: str) -> None: self.call_sites.append((callee_leaf, callee_dotted, line, self._scope(), self._loop_depth, expr))
    def _bind_loop_target(self, target: ast.expr, iter_expr: ast.expr) -> None:
        bound: set[str] = set()
        _collect_bound_targets(target, bound)
        for name in bound: self._bind_var_type(name, '')
        et, ec = self._infer_iter_elem_type_or_chain(iter_expr)
        if not et and not ec: return
        if (ident := _bare_name_id(target)): self._bind_var_type(ident, et, '', ec); return
        if (_is_enumerate_call(iter_expr) or _is_items_call(iter_expr)) and isinstance(target, (ast.Tuple, ast.List, ast.Set)) and len(target.elts) == 2 and (vi := _bare_name_id(target.elts[1])):
            self._bind_var_type(vi, et, '', ec)
    def _visit_comprehension(self, generators: Sequence[ast.comprehension], value_nodes: Sequence[ast.expr]) -> None:
        for gen in generators:
            self.visit(gen.iter)
            self._loop_depth += 1
            comp_bound: set[str] = set()
            _collect_bound_targets(gen.target, comp_bound)
            self._local_bound_stack.append(frozenset(comp_bound))
            self._push_type_frame()
            self._bind_loop_target(gen.target, gen.iter)
            self.visit(gen.target)
            for cond in gen.ifs: self.visit(cond)
        for vn in value_nodes: self.visit(vn)
        for _ in generators: self._local_bound_stack.pop(); self._pop_type_frame()
        self._loop_depth -= len(generators)
    def _visit_for(self, node: ast.For | ast.AsyncFor) -> None:
        self.visit(node.iter)
        self._loop_depth += 1
        self._push_type_frame()
        self._bind_loop_target(node.target, node.iter)
        self.visit(node.target)
        self._mark_leading_docstring(node.body)
        for stmt in node.body: self.visit(stmt)
        self._pop_type_frame()
        for stmt in node.orelse: self.visit(stmt)
        self._loop_depth -= 1
    def visit_While(self, node: ast.While) -> None:
        self._loop_depth += 1
        self.visit(node.test)
        self._mark_leading_docstring(node.body)
        for stmt in node.body: self.visit(stmt)
        for stmt in node.orelse: self.visit(stmt)
        self._loop_depth -= 1
    def visit_If(self, node: ast.If) -> None:
        self.visit(node.test)
        narrow: tuple[str, str] | None = None
        if isinstance(node.test, ast.Call) and _bare_name_id(node.test.func) == 'isinstance' and len(node.test.args) == 2 and (vn := _bare_name_id(node.test.args[0])) and (nt := self._type_from_annotation(node.test.args[1])):
            narrow = (vn, nt)
        if narrow is not None:
            self._push_type_frame(var_types={narrow[0]: narrow[1]})
            for stmt in node.body: self.visit(stmt)
            self._pop_type_frame()
        else:
            for stmt in node.body: self.visit(stmt)
        for stmt in node.orelse: self.visit(stmt)
    def _visit_with(self, node: ast.With | ast.AsyncWith, enter_method: str) -> None:
        for item in node.items:
            self.visit(item.context_expr)
            if item.optional_vars is None: continue
            it, ic = self._receiver_type_and_chain(ast.Call(func=ast.Attribute(value=item.context_expr, attr=enter_method, ctx=ast.Load()), args=[], keywords=[]))
            bound: set[str] = set()
            _collect_bound_targets(item.optional_vars, bound)
            for name in bound: self._bind_var_type(name, '')
            _bind_target_var_or_self_field(self, item.optional_vars, it, expr_chain=ic)
            self.visit(item.optional_vars)
        for stmt in node.body: self.visit(stmt)
    def _record_class_writes(self, targets: Sequence[ast.expr], *, line: int) -> None:
        scope = self._scope()
        if (bindings := self._class_scope_bindings.get(scope)) is None: return
        for fn in sorted(LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names(targets) & bindings.local_names):
            self._add_field(fn, line=line, mode=WriteAccess.label, owner_hint=self._class_stack[-1], receiver_type=scope)
    def visit_Assign(self, node: ast.Assign) -> None:
        self.visit(node.value)
        it, ic = self._receiver_type_and_chain(node.value)
        ie = self._infer_iter_elem_type(node.value)
        for target in node.targets:
            _bind_target_var_or_self_field(self, target, it, ie, ic)
            if not self._scope_stack and (it or ie) and (ident := _bare_name_id(target)) and ident not in self.module_func_types: self.module_func_types[ident] = (it, ie)
            self.visit(target)
        self._record_class_writes(node.targets, line=node.lineno)
    def visit_annotation_expr(self, annotation: ast.expr) -> None:
        parsed_top = _parse_annotation_expr(annotation)
        if parsed_top is not annotation:
            self.visit(parsed_top)
            return
        self.visit(annotation)
        for sub in ast.walk(annotation):
            match sub:
                case ast.Constant():
                    parsed = _parse_annotation_expr(sub)
                    if parsed is not sub:
                        self.visit(parsed)

    def visit_synthetic_class_annotations(self, syn: ast.ClassDef) -> None:
        for b in syn.bases:
            self.visit_annotation_expr(b)
        for kw in syn.keywords:
            self.visit(kw.value)
        for item in syn.body:
            match item:
                case ast.AnnAssign(annotation=ann):
                    self.visit_annotation_expr(ann)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        at, et, ic = self._type_from_annotation(node.annotation), self._elem_type_from_annotation(node.annotation), ''
        for val_expr in optional_values(node):
            self.visit(val_expr)
            if not at: at, ic = self._receiver_type_and_chain(val_expr)
            if not et: et = self._infer_iter_elem_type(val_expr)
        _bind_target_var_or_self_field(self, node.target, at, et, ic)
        self.visit_annotation_expr(node.annotation); self.visit(node.target)
    def visit_NamedExpr(self, node: ast.NamedExpr) -> None:
        self.visit(node.value)
        it, ic = self._receiver_type_and_chain(node.value)
        if it or ic: self._bind_var_type(node.target.id, it, '', ic)
        self.visit(node.target)
    def _compact_argv_preview(self, text: str) -> str: return c if len((c := ' '.join(text.split()))) <= 116 else f'{c[:113]}...'
    @staticmethod
    def _argv_sequence_qualifies(*, elt_count: int, flag_count: int, has_refs: bool, has_runner: bool) -> bool: return True if flag_count >= 2 or (has_runner and has_refs) else False if flag_count == 0 else True if elt_count >= 3 else has_refs or has_runner
    @staticmethod
    def _fstring_cmd_qualifies(*, flag_count: int, has_refs: bool, has_scripts: bool, has_runner: bool, has_part_refs: bool) -> bool: return True if flag_count >= 2 or (flag_count > 0 and (has_refs or has_runner)) else has_scripts and (has_runner or has_part_refs)
    def _record_argv_sequence(self, node: ast.Tuple | ast.List, *, kind: str) -> None:
        if self._argparse_decl_depth > 0 or id(node) in self._covered_argv_ids or len(node.elts) < 2 or len(node.elts) > 64: return
        flags: list[str] = []; refs: list[str] = []; preview_tokens: list[str] = []
        has_runner = prev_was_dash_m = False
        for idx, elt in enumerate(node.elts):
            if (const_strs := _constant_str_values(elt)):
                raw = const_strs[0]
                preview_tokens.append(raw)
                flags.extend(extract_cli_flags(raw)); refs.extend(extract_cli_scripts(raw))
                if prev_was_dash_m and raw and not raw.startswith('-'): refs.append(f'-m {raw}')
                prev_was_dash_m = raw == '-m'
                if idx == 0 and (raw.rsplit('/', 1)[-1] in _CLI_RUNNER_TOKENS or has_cli_runner_token(raw)): has_runner = True
                continue
            prev_was_dash_m = False
            label = _compact_expr_label(elt, max_len=32)
            preview_tokens.append('{' + label + '}')
            if idx == 0 and label in ('sys.executable', 'executable'): has_runner = True
            refs.extend(k for k in self._extract_roster_key(elt) if k.startswith('@member:'))
        unique_flags, unique_refs = tuple(sorted(set(flags))), tuple(dict.fromkeys(refs))
        if not self._argv_sequence_qualifies(elt_count=len(node.elts), flag_count=len(unique_flags), has_refs=bool(unique_refs), has_runner=has_runner): return
        self._covered_argv_ids.add(id(node))
        self.argv_builders.append((node.lineno, self._scope(), kind, unique_flags, unique_refs, self._compact_argv_preview(' '.join(preview_tokens))))
    def visit_JoinedStr(self, node: ast.JoinedStr) -> None:
        if self._argparse_decl_depth == 0 and self._joined_str_depth == 0:
            literal_parts: list[str] = []; preview_parts: list[str] = []; part_refs: list[str] = []
            for part in node.values:
                if isinstance(part, ast.Constant):
                    for raw in _constant_str_values(part): literal_parts.append(raw); preview_parts.append(raw)
                elif isinstance(part, ast.FormattedValue):
                    preview_parts.append('{' + _compact_expr_label(part.value, max_len=36) + '}')
                    part_refs.extend(k for k in self._extract_roster_key(part.value) if k.startswith('@member:'))
            literal_text = ' '.join(literal_parts)
            flags, scripts = extract_cli_flags(literal_text), extract_cli_scripts(literal_text)
            refs = tuple(dict.fromkeys((*scripts, *part_refs)))
            if self._fstring_cmd_qualifies(flag_count=len(flags), has_refs=bool(refs), has_scripts=bool(scripts), has_runner=has_cli_runner_token(literal_text), has_part_refs=bool(part_refs)):
                self.argv_builders.append((node.lineno, self._scope(), 'fstring_cmd', flags, refs, self._compact_argv_preview(''.join(preview_parts))))
        self._joined_str_depth += 1
        self.generic_visit(node)
        self._joined_str_depth -= 1
    def visit_Constant(self, node: ast.Constant) -> None:
        if self._argparse_decl_depth > 0 or self._joined_str_depth > 0 or id(node) in self._docstring_const_ids: return
        for raw in _constant_str_values(node):
            if 12 <= len(raw) <= 2000 and len((flags := extract_cli_flags(raw))) >= 2 and ((scripts := extract_cli_scripts(raw)) or has_cli_runner_token(raw)):
                self.argv_builders.append((node.lineno, self._scope(), 'str_cmd', flags, scripts, self._compact_argv_preview(raw)))
    def visit_Import(self, node: ast.Import) -> None:
        if self._scope_stack:
            for a in node.names:
                self._local_imports[a.asname or a.name.split('.', 1)[0]] = a.name if a.asname else a.name.split('.', 1)[0]
    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if self._scope_stack:
            for mod in import_modules(node):
                for a in node.names:
                    if '*' not in a.name: self._local_imports[a.asname or a.name] = f'{mod}.{a.name}'
    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        for dec in node.decorator_list: self.visit(dec)
        for base in node.bases:
            if (dotted := _dotted_name(base)):
                head, sep, rest = dotted.partition('.')
                if (resolved := self._resolve_head(head)):
                    self._add_ref(f'{resolved}.{rest}' if sep else resolved, line=base.lineno, role='base', expr=dotted)
                    self._mark_covered_dotted(base)
            self.visit(base)
        for kw in node.keywords: self.visit(kw.value)
        saved_depth, saved_local_imports = self._loop_depth, dict(self._local_imports)
        self._loop_depth = 0
        self._scope_stack.append(node.name); self._class_stack.append(node.name)
        self._receiver_stack.append(''); self._class_receiver_stack.append('')
        cur_cls_fqn = self._current_class_fqn()
        self._class_scope_bindings[self._scope()] = FunctionBindingProjection.from_nodes(node.body, node=node)
        precollect_class_body(self, self._class_member_types.setdefault(cur_cls_fqn, {}), node.body)
        self._mark_leading_docstring(node.body)
        for item in node.body:
            if isinstance(item, ast.AnnAssign) and (fn := _bare_name_id(item.target)):
                self._add_field(fn, line=item.lineno, mode=DeclareAccess.label, owner_hint=node.name, receiver_type=cur_cls_fqn)
                self.visit_annotation_expr(item.annotation)
                for val in optional_values(item): self.visit(val)
            else:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and any(_is_property_decorator(d) for d in item.decorator_list):
                    self._add_field(item.name, line=item.lineno, mode=DeclareAccess.label, owner_hint=node.name, receiver_type=cur_cls_fqn)
                self.visit(item)
        del self._class_scope_bindings[self._scope()]
        self._class_receiver_stack.pop(); self._receiver_stack.pop(); self._class_stack.pop(); self._scope_stack.pop()
        self._local_imports, self._loop_depth = saved_local_imports, saved_depth
    def _in_class_body(self) -> bool: return bool(self._class_stack) and self._scope_stack[-1:] == self._class_stack[-1:]
    def _record_class_relative_call(self, node: ast.Call) -> None:
        if not (enclosing := self._current_class_fqn()): return
        if (callee := (ExpressionReference.decoded(node.func).identifier or '')) and self._class_receiver_stack[-1:] == [callee]:
            self.receiver_constructions.append((self._scope(), node.lineno, enclosing))
        if isinstance(node.func, ast.Attribute) and ExpressionReference.decoded(node.func.value).called_name == super.__name__:
            self.super_calls.append((self._scope(), node.lineno, enclosing, node.func.attr))
    def _visit_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        if self._local_bound_stack: self.nested_functions.append(_NestedFunctionDeclaration(tuple(self._scope_stack), node))
        for dec in node.decorator_list: self.visit(dec)
        for default in node.args.defaults: self.visit(default)
        for kw_default in node.args.kw_defaults:
            if kw_default: self.visit(kw_default)
        param_types: dict[str, str] = {}; param_elem_types: dict[str, str] = {}
        for arg in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs):
            for ann in declared_annotations(arg):
                self.visit(ann)
                if (tn := self._type_from_annotation(ann)): param_types[arg.arg] = tn
                if (en := self._elem_type_from_annotation(ann)): param_elem_types[arg.arg] = en
        if node.args.vararg is not None:
            for ann in declared_annotations(node.args.vararg):
                self.visit(ann)
                if (tn := self._type_from_annotation(ann)): param_elem_types[node.args.vararg.arg] = tn
        if node.args.kwarg is not None:
            for ann in declared_annotations(node.args.kwarg):
                self.visit(ann)
                if (tn := self._type_from_annotation(ann)): param_elem_types[node.args.kwarg.arg] = f'{_MAPPING_VALUE_MARK}{tn}'
        for ann in declared_annotations(node):
            self.visit(ann)
            rt, re_ = self._type_from_annotation(ann), self._elem_type_from_annotation(ann)
            if rt or re_: self._local_return_types[node.name] = (rt, re_)
        param_chains = self._record_untyped_params(node)
        if (decorators := _decorator_tails(node)) <= _SIGNATURE_KEEPING_DECORATORS:
            implicit = int(self._in_class_body() and 'staticmethod' not in decorators)
            explicit = (*node.args.posonlyargs, *node.args.args)[implicit:]
            leading = explicit[0] if explicit else None
            af, fb = _answered_from(node.body, leading.arg) if leading and implicit else ('', '')
            self.signatures.append((f'{self._scope()}.{node.name}', tuple(a.arg for a in (*node.args.args, *node.args.kwonlyargs)), bool(node.args.kwarg), leading.arg if leading else '', ast.unparse(leading.annotation) if leading and leading.annotation else '', af, fb))
        saved_depth, saved_local_imports = self._loop_depth, dict(self._local_imports)
        local_names = FunctionBindingProjection.from_nodes(node.body, LEXICAL_SCOPE_BINDING_AUTHORITY.argument_names(node), node=node).local_names
        self._loop_depth = 0
        positional = (*node.args.posonlyargs, *node.args.args)
        bound = self._in_class_body() and (node.name == '__new__' or 'staticmethod' not in decorators)
        self._receiver_stack.append(positional[0].arg if bound and positional else '')
        self._class_receiver_stack.append(positional[0].arg if bound and positional and (node.name == '__new__' or 'classmethod' in decorators) else '')
        self._scope_stack.append(node.name)
        if (doc := first_docstring_line(node)): self.docstrings.append((self._scope(), doc))
        self._local_bound_stack.append(local_names)
        self._push_type_frame(var_types=param_types, elem_types=param_elem_types, var_chains=param_chains)
        self._mark_leading_docstring(node.body)
        for stmt in node.body: self.visit(stmt)
        for block in _statement_blocks(node.body):
            for pos, st in enumerate(block):
                if isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.value, ast.Call) and (constructed := self._infer_expr_type(st.value)) and constructed.rsplit('.', 1)[-1] == _name_or_attr_tail(st.value.func):
                    self._first_uses.include_target(st.targets[0])
                    self._construction_uses.append(_ConstructionUse(constructed, self._scope(), block, pos, st.targets[0]))
        self._pop_type_frame(); self._local_bound_stack.pop(); self._scope_stack.pop(); self._receiver_stack.pop(); self._class_receiver_stack.pop()
        self._local_imports, self._loop_depth = saved_local_imports, saved_depth
    def _record_untyped_params(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> dict[str, str]:
        func_fqn = f'{self._scope()}.{node.name}'
        positional = tuple(a.arg for a in (*node.args.posonlyargs, *node.args.args))
        if (chains := {a.arg: f'@P:{func_fqn}#{a.arg}' for a in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs) if not tuple(declared_annotations(a)) and not _is_receiver_param_name(a.arg)}):
            decorators = _decorator_tails(node)
            in_class = self._in_class_body()
            self.param_signatures.append((func_fqn, positional, int(in_class and 'staticmethod' not in decorators), int(in_class and 'classmethod' in decorators), tuple(chains)))
        return chains
    def _record_call_args(self, node: ast.Call) -> None:
        owner_key, member, is_class_receiver = self._callee_key_with_receiver(node.func)
        if not owner_key: return
        keywords = tuple(kw.arg for kw in node.keywords if kw.arg)
        positional = _leading_positional_args(node)
        if owner_key.startswith('@F:') and not member:
            self.class_calls.append((owner_key, keywords, len(positional), len(positional) != len(node.args) or len(keywords) != len(node.keywords), is_class_receiver, node.lineno, self._scope()))
        if keywords or positional: self.call_shapes.append((owner_key, member, keywords, node.lineno, self._scope(), ast.unparse(positional[0]) if positional else ''))
        slots = [(str(pos), arg) for pos, arg in enumerate(positional)] + [(f'kw={kw.arg}', kw.value) for kw in node.keywords if kw.arg]
        call_id = self._next_call_id
        self._next_call_id += 1
        for slot, arg in slots:
            at, ac = self._receiver_type_and_chain(arg)
            if (ak := (f'@T:{at}' if at else ac)): self.call_args.append((owner_key, member, slot, ak, call_id))
    def _callee_key_with_receiver(self, func: ast.expr) -> tuple[str, str, bool]:
        match func:
            case ast.Name():
                if self._class_receiver_stack[-1:] == [func.id] and (enc := self._current_class_fqn()): return (f'@F:{enc}', '', True)
                return (f'@F:{r}' if (r := self._resolve_head(func.id)) else '', '', False)
            case ast.Attribute():
                if ast.unparse(func).startswith('super().'): return (f'@S:{enc}', func.attr, False) if (enc := self._current_class_fqn()) else ('', '', False)
                if (cf := self._class_named(_bare_name_id(func.value) or '')): return (f'@C:{cf}', func.attr, False)
                ot, oc = self._receiver_type_and_chain(func.value)
                return (f'@T:{ot}' if ot else oc, func.attr, False)
        return ('', '', False)
    def _class_named(self, name: str) -> str: return self._resolve_head(name) if name in self._local_class_names or _looks_like_class_identifier(name) else ''
    def visit_Lambda(self, node: ast.Lambda) -> None:
        for default in node.args.defaults: self.visit(default)
        for kw_default in node.args.kw_defaults:
            if kw_default: self.visit(kw_default)
        hint = self._lambda_arg_hints.pop(id(node), ('', ''))
        lambda_params = LEXICAL_SCOPE_BINDING_AUTHORITY.argument_names(node)
        var_types: dict[str, str] = dict.fromkeys(lambda_params, '')
        var_chains: dict[str, str] = {}
        if (pos_args := (*node.args.posonlyargs, *node.args.args)) and (hint[0] or hint[1]):
            if hint[0]: var_types[pos_args[0].arg] = hint[0]
            elif hint[1]: var_chains[pos_args[0].arg] = hint[1]
        self._local_bound_stack.append(lambda_params)
        self._push_type_frame(var_types=var_types, var_chains=var_chains)
        self.visit(node.body)
        self._pop_type_frame(); self._local_bound_stack.pop()
    def _handle_special_call(self, call_name: str, call_node: ast.Call) -> bool:
        if call_name in ('isinstance', 'issubclass'):
            if len(call_node.args) >= 2: self._record_type_test(call_node.args[1], call_node.lineno); return True
            return False
        if (access_mode := _ATTR_CALL_ACCESS_MODES.get(call_name)) is not None:
            if len(call_node.args) < 2: return False
            for attr_name in _constant_str_values(call_node.args[1]):
                if attr_name:
                    rt, rc = self._receiver_type_and_chain(call_node.args[0])
                    self._add_field(attr_name, line=call_node.lineno, mode=access_mode, owner_hint=_compact_expr_label(call_node.args[0]), receiver_type=rt, receiver_chain=rc)
            return True
        if call_name in _SET_ROSTER_CALLS:
            if len(call_node.args) == 1 and isinstance((a0 := call_node.args[0]), (ast.Tuple, ast.List, ast.Set)):
                self._record_roster(call_node, lineno=call_node.lineno, container_kind=call_name, key_nodes=tuple(a0.elts))
                self._covered_roster_ids.add(id(a0))
                return True
            return False
        if call_name in _KEY_LAMBDA_CALLS and call_node.args:
            for kw in call_node.keywords:
                if kw.arg == 'key': self._hint_lambda_arg(kw.value, call_node.args[0])
        elif call_name in _FIRST_LAMBDA_CALLS and len(call_node.args) >= 2:
            self._hint_lambda_arg(call_node.args[0], call_node.args[1])
        return False
    def visit_Call(self, node: ast.Call) -> None:
        line = node.lineno
        match node.func:
            case ast.Name(id=fn_name):
                self._add_call(fn_name, fn_name, line=line, expr=f'{fn_name}(...)')
                if not self._handle_special_call(fn_name, node) and (resolved := self._resolve_head(fn_name)):
                    self._add_ref(resolved, line=line, role='call', expr=f'{fn_name}(...)')
                    self._mark_covered_dotted(node.func)
            case ast.Attribute(value=val, attr=attr):
                callee_dotted = f'{_compact_expr_label(val)}.{attr}'
                self._add_call(attr, callee_dotted, line=line, expr=f'{callee_dotted}(...)')
                if (dotted := _dotted_name(node.func)):
                    self._handle_special_call(dotted, node)
                    head, sep, rest = dotted.partition('.')
                    if (resolved := self._resolve_head(head)):
                        self._add_ref(f'{resolved}.{rest}' if sep else resolved, line=line, role='call', expr=f'{dotted}(...)')
                        self._mark_covered_dotted(node.func)
        self._record_call_args(node)
        self._record_class_relative_call(node)
        callee = _name_or_attr_tail(node.func)
        is_argparse = callee in _ARGPARSE_DECL_CALL_NAMES
        if callee == 'add_argument': self.namespace_dests.append(argparse_dest(node))
        if is_argparse: self._argparse_decl_depth += 1
        self.generic_visit(node)
        if is_argparse: self._argparse_decl_depth -= 1
    def _record_type_test(self, arg: ast.expr, line: int) -> None:
        match arg:
            case ast.Name():
                if (r := self._resolve_head(arg.id)): self._add_ref(r, line=line, role='type_test', expr=arg.id); self._mark_covered_dotted(arg)
            case ast.Attribute():
                if (d := _dotted_name(arg)):
                    h, s, rest = d.partition('.')
                    if (r := self._resolve_head(h)): self._add_ref(f'{r}.{rest}' if s else r, line=line, role='type_test', expr=d); self._mark_covered_dotted(arg)
            case ast.BinOp(op=ast.BitOr()): self._record_type_test(arg.left, line); self._record_type_test(arg.right, line)
    def visit_Attribute(self, node: ast.Attribute) -> None:
        rt, rc = self._receiver_type_and_chain(node.value)
        self._add_field(node.attr, line=node.lineno, mode=(WriteAccess if isinstance(node.ctx, (ast.Store, ast.Del)) else ReadAccess).label, owner_hint=_compact_expr_label(node.value), receiver_type=rt, receiver_chain=rc)
        if id(node) not in self._covered_ref_node_ids and isinstance(node.value, (ast.Name, ast.Attribute)) and (do := _dotted_name(node.value)):
            h, s, rest = do.partition('.')
            if (r := self._resolve_head(h)) and not _is_receiver_param_name(h):
                self._add_ref(f'{r}.{rest}.{node.attr}' if s else f'{r}.{node.attr}', line=node.lineno, role='reference', expr=f'{do}.{node.attr}')
                self._mark_covered_dotted(node)
        self.generic_visit(node)
    def visit_Name(self, node: ast.Name) -> None:
        if id(node) not in self._covered_ref_node_ids and isinstance(node.ctx, ast.Load) and not _is_receiver_param_name(node.id) and (r := self._resolve_head(node.id)):
            self._add_ref(r, line=node.lineno, role='reference', expr=node.id)
