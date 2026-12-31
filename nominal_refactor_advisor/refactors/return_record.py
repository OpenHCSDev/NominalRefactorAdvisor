from __future__ import annotations
import ast
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from nominal_refactor_advisor.ast_field_decoders import (
    capture_names,
    declared_annotations,
    optional_values,
    variadic_parameters,
)
from nominal_refactor_advisor.codemod_import_scopes import ModuleImportScope
from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_source_edits import (
    PhysicalSourceEdit,
    SourceTextGeometry,
    SourceTextSpanReplacement,
)
from nominal_refactor_advisor.fresh_names import require_fresh_declaration_name
from nominal_refactor_advisor.name_algebra import CLASS_NAME_ALGEBRA
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.semantic_match import (
    as_ast,
    iter_ast_nodes,
    is_ast,
    is_load_context,
    is_write_context,
    name_id,
)

_NESTED_SCOPE_NODE_TYPES: tuple[type[ast.AST], ...] = (
    ast.FunctionDef,
    ast.AsyncFunctionDef,
    ast.ClassDef,
    ast.Lambda,
)


def _call_target_name(node: ast.AST) -> str | None:
    if (named := name_id(node)) is not None:
        return named
    attr = as_ast(node, ast.Attribute)
    return attr.attr if attr is not None else None


def _tuple_elements(node: ast.AST) -> tuple[ast.expr, ...] | None:
    tup = as_ast(node, ast.Tuple)
    return tuple(tup.elts) if tup is not None else None


def _walk_same_scope(node: ast.AST) -> Iterable[ast.AST]:
    stack: list[ast.AST] = list(ast.iter_child_nodes(node))
    while stack:
        current = stack.pop()
        yield current
        if not any(is_ast(current, scope_type) for scope_type in _NESTED_SCOPE_NODE_TYPES):
            stack.extend(ast.iter_child_nodes(current))


def _collect_function_returns(fn_node: ast.FunctionDef | ast.AsyncFunctionDef) -> tuple[ast.Return, ...]:
    found: list[ast.Return] = [
        ret for child in _walk_same_scope(fn_node) if (ret := as_ast(child, ast.Return)) is not None
    ]
    return tuple(sorted(found, key=lambda ret: ret.lineno))


def _tuple_return_annotations(node: ast.AST) -> tuple[str, ...] | None:
    sub = as_ast(node, ast.Subscript)
    if sub is None:
        return None
    base_name = _call_target_name(sub.value)
    if base_name is None or base_name.casefold() != tuple.__name__:
        return None
    elts = _tuple_elements(sub.slice)
    return (ast.unparse(sub.slice),) if elts is None else tuple(ast.unparse(elt) for elt in elts)


def _as_func_def(node: ast.AST) -> ast.FunctionDef | ast.AsyncFunctionDef | None:
    fn = as_ast(node, ast.FunctionDef)
    return fn if fn is not None else as_ast(node, ast.AsyncFunctionDef)


def _collect_func_defs(
    node: ast.AST,
    prefix: str,
    out: list[tuple[str, ast.FunctionDef | ast.AsyncFunctionDef, ast.ClassDef | None, bool]],
    enclosing_cls: ast.ClassDef | None,
    *,
    in_function: bool = False,
) -> None:
    if as_ast(node, ast.Module) is not None:
        for child in _walk_same_scope(node):
            _collect_func_defs(child, prefix, out, enclosing_cls, in_function=False)
        return
    if (cls_node := as_ast(node, ast.ClassDef)) is not None:
        next_prefix = f"{prefix}.{cls_node.name}" if prefix else cls_node.name
        for child in _walk_same_scope(cls_node):
            _collect_func_defs(child, next_prefix, out, cls_node, in_function=in_function)
        return
    if (fn_node := _as_func_def(node)) is not None:
        next_prefix = f"{prefix}.{fn_node.name}" if prefix else fn_node.name
        out.append((next_prefix, fn_node, enclosing_cls, in_function))
        for child in _walk_same_scope(fn_node):
            _collect_func_defs(child, next_prefix, out, None, in_function=True)


def _is_zero_arg_undecorated_function(fn_node: ast.FunctionDef) -> bool:
    args = fn_node.args
    declared_params = (*args.posonlyargs, *args.args, *args.kwonlyargs, *variadic_parameters(args))
    return not declared_params and not fn_node.decorator_list


def _resolve_delegated_builder(
    fn_node: ast.FunctionDef | ast.AsyncFunctionDef,
    returns: tuple[ast.Return, ...],
) -> tuple[ast.FunctionDef, ...]:
    if len(returns) != 1 or not (ret_values := optional_values(returns[0])):
        return ()
    if (ret_call := as_ast(ret_values[0], ast.Call)) is None:
        return ()
    local_zero_arg_builders: dict[str, ast.FunctionDef] = {}
    name_load_counts: dict[str, int] = defaultdict(int)
    for child in _walk_same_scope(fn_node):
        if (inner_fn := as_ast(child, ast.FunctionDef)) is not None and _is_zero_arg_undecorated_function(inner_fn):
            local_zero_arg_builders[inner_fn.name] = inner_fn
        elif (name_node := as_ast(child, ast.Name)) is not None and is_load_context(name_node.ctx):
            name_load_counts[name_node.id] += 1
    call_arg_exprs = (*ret_call.args, *(kw.value for kw in ret_call.keywords))
    matched_builders = tuple(
        local_zero_arg_builders[arg_name]
        for arg_expr in call_arg_exprs
        if (arg_name := name_id(arg_expr)) and arg_name in local_zero_arg_builders and name_load_counts[arg_name] == 1
    )
    return matched_builders if len(matched_builders) == 1 else ()


def _import_insert_offset(module: ast.Module, geometry: SourceTextGeometry) -> int:
    last_import_end = 0
    saw_import = False
    for stmt in module.body:
        if is_ast(stmt, ast.Import) or is_ast(stmt, ast.ImportFrom):
            _start, last_import_end = geometry.required_node_offsets(stmt)
            saw_import = True
        elif saw_import:
            break
    return last_import_end


def _as_matching_call(node: ast.AST, target_fn_name: str) -> ast.Call | None:
    call = as_ast(node, ast.Call)
    return call if call is not None and _call_target_name(call.func) == target_fn_name else None


def _unpack_call_assign(stmt: ast.AST, target_fn_name: str) -> tuple[ast.Assign, tuple[ast.expr, ...], ast.Call] | None:
    assign = as_ast(stmt, ast.Assign)
    if assign is None or len(assign.targets) != 1:
        return None
    call = _as_matching_call(assign.value, target_fn_name)
    elts = _tuple_elements(assign.targets[0])
    return (assign, elts, call) if call is not None and elts is not None else None


def _collect_caller_unpacks(scope_node: ast.AST, target_fn_name: str) -> list[tuple[ast.Assign, tuple[ast.expr, ...], ast.Call]]:
    unpacks: list[tuple[ast.Assign, tuple[ast.expr, ...], ast.Call]] = [
        hit for child in _walk_same_scope(scope_node) if (hit := _unpack_call_assign(child, target_fn_name)) is not None
    ]
    return sorted(unpacks, key=lambda item: item[0].lineno)


def _names_loaded_in_nested_scopes(scope_node: ast.AST) -> set[str]:
    nested_loads: set[str] = set()
    for child in _walk_same_scope(scope_node):
        if any(is_ast(child, scope_type) for scope_type in _NESTED_SCOPE_NODE_TYPES):
            for name_node in iter_ast_nodes(child, ast.Name):
                if is_load_context(name_node.ctx):
                    nested_loads.add(name_node.id)
    return nested_loads


def _collect_caller_index_subscripts(
    scope_node: ast.AST,
    target_fn_name: str,
    arity: int,
) -> list[tuple[ast.Subscript, ast.Call, int]]:
    found: list[tuple[ast.Subscript, ast.Call, int]] = []
    for child in _walk_same_scope(scope_node):
        sub = as_ast(child, ast.Subscript)
        if sub is None:
            continue
        call = _as_matching_call(sub.value, target_fn_name)
        idx_text = ast.unparse(sub.slice).strip()
        if call is not None and idx_text.isdigit():
            idx = int(idx_text)
            if idx < arity:
                found.append((sub, call, idx))
    return sorted(found, key=lambda item: item[0].lineno)


def _anchor_start_offset(
    anchor_node: ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef,
    geometry: SourceTextGeometry,
) -> int:
    start, _ = geometry.required_node_offsets(anchor_node)
    if anchor_node.decorator_list:
        dec_start, _ = geometry.required_node_offsets(anchor_node.decorator_list[0])
        return min(start, dec_start, geometry.line_offsets[anchor_node.decorator_list[0].lineno - 1])
    return start


def _rewrite_caller_scope(
    *,
    scope_node: ast.FunctionDef | ast.AsyncFunctionDef,
    target_fn_name: str,
    enforce_all_calls: bool,
    field_names: tuple[str, ...],
    desired_stem: str,
    geometry: SourceTextGeometry,
    file_path: str,
) -> list[SourceTextSpanReplacement]:
    unpacks = _collect_caller_unpacks(scope_node, target_fn_name)
    index_subs = _collect_caller_index_subscripts(scope_node, target_fn_name, len(field_names))
    handled_call_ids = {id(call_node) for _stmt, _elts, call_node in unpacks} | {
        id(call_node) for _sub, call_node, _idx in index_subs
    }
    if enforce_all_calls:
        for child in _walk_same_scope(scope_node):
            call = _as_matching_call(child, target_fn_name)
            if call is not None and id(call) not in handled_call_ids:
                raise NeedsInput(
                    f"{file_path}:{call.lineno} calls `{target_fn_name}(...)` without tuple-unpacking into {len(field_names)} bindings",
                    NeededInput.PROOF,
                )
    sub_replacements: list[SourceTextSpanReplacement] = []
    for sub_node, call_node, field_idx in index_subs:
        sub_start, sub_end = geometry.required_node_offsets(sub_node)
        c_start, c_end = geometry.required_node_offsets(call_node)
        sub_replacements.append(
            SourceTextSpanReplacement.from_offsets(
                start_offset=sub_start,
                end_offset=sub_end,
                replacement_source=f"{geometry.source[c_start:c_end]}.{field_names[field_idx]}",
            )
        )
    if not unpacks:
        return sub_replacements
    stores: dict[str, list[int]] = defaultdict(list)
    loads: list[ast.Name] = []
    all_names: set[str] = {
        arg.arg
        for arg in (
            *scope_node.args.posonlyargs,
            *scope_node.args.args,
            *scope_node.args.kwonlyargs,
            *variadic_parameters(scope_node.args),
        )
    }
    for child in _walk_same_scope(scope_node):
        if (name_node := as_ast(child, ast.Name)) is not None:
            if is_write_context(name_node.ctx):
                all_names.add(name_node.id)
                stores[name_node.id].append(name_node.lineno)
            elif is_load_context(name_node.ctx):
                all_names.add(name_node.id)
                loads.append(name_node)
        elif (handler := as_ast(child, ast.ExceptHandler)) is not None:
            for exc_name in capture_names(handler):
                all_names.add(exc_name)
                stores[exc_name].append(handler.lineno)
    nested_loads = _names_loaded_in_nested_scopes(scope_node)
    replacements: list[SourceTextSpanReplacement] = list(sub_replacements)
    occupied = set(all_names)
    for assign_stmt, unpacked_elts, call_node in unpacks:
        if len(unpacked_elts) != len(field_names):
            raise NeedsInput(
                f"{file_path}:{assign_stmt.lineno} unpacks {len(unpacked_elts)} target(s) from `{target_fn_name}(...)`, expected {len(field_names)}",
                NeededInput.SOURCE_CHANGE,
            )
        record_var = require_fresh_declaration_name(
            desired_stem,
            occupied,
            kind="return record binding",
            alternatives=(f"packed_{desired_stem}", f"{desired_stem}_record"),
        )
        occupied.add(record_var)
        assign_start, assign_end = geometry.required_node_offsets(assign_stmt)
        call_start, call_end = geometry.required_node_offsets(call_node)
        indent = " " * assign_stmt.col_offset
        projected_fields: dict[str, str] = {}
        retained_lines: list[str] = [f"{record_var} = {geometry.source[call_start:call_end]}"]
        for elt, field_name in zip(unpacked_elts, field_names, strict=True):
            if local_name := name_id(elt):
                if local_name != "_":
                    if len(stores.get(local_name, ())) > 1 or local_name in nested_loads:
                        retained_lines.append(f"{indent}{local_name} = {record_var}.{field_name}")
                    else:
                        projected_fields[local_name] = field_name
            else:
                retained_lines.append(f"{indent}{ast.unparse(elt)} = {record_var}.{field_name}")
        replacements.append(
            SourceTextSpanReplacement.from_offsets(
                start_offset=assign_start,
                end_offset=assign_end,
                replacement_source="\n".join(retained_lines),
            )
        )
        for load_node in loads:
            if not (proj_field := projected_fields.get(load_node.id)):
                continue
            l_start, l_end = geometry.required_node_offsets(load_node)
            if l_start <= assign_end:
                continue
            replacements.append(
                SourceTextSpanReplacement.from_offsets(
                    start_offset=l_start,
                    end_offset=l_end,
                    replacement_source=f"{record_var}.{proj_field}",
                )
            )
    return replacements


def _annotation_is_nullable(annotation_text: str) -> bool:
    return (
        True
        if (normalized := annotation_text.strip()) == "None"
        or normalized.startswith(("Optional[", "typing.Optional["))
        else len([part.strip() for part in normalized.split("|") if part.strip() == "None"]) >= 1
        and "|" in normalized
    )


@dataclass(frozen=True, kw_only=True)
class IntroduceReturnRecordOperation(RepositorySourceReprovedOperation):
    record_name: str
    field_names: tuple[str, ...]
    binding_name: str = ""

    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[PhysicalSourceEdit, ...]:
        source_path = self.required_source_path(snapshot, self.operation_key())
        NeedsInput.fail_if(
            not self.record_name.isidentifier(),
            f"record_name {self.record_name!r} must be a valid Python identifier",
            NeededInput.SOURCE_CHANGE,
        )
        NeedsInput.fail_if(
            len(self.field_names) < 2 or len(set(self.field_names)) != len(self.field_names),
            "field_names must contain at least 2 distinct valid Python identifiers",
            NeededInput.SOURCE_CHANGE,
        )
        for field in self.field_names:
            NeedsInput.fail_if(
                not field.isidentifier(),
                f"field name {field!r} must be a valid Python identifier",
                NeededInput.SOURCE_CHANGE,
            )
        desired_stem, field_names = (
            self.binding_name.strip()
            or "_".join(CLASS_NAME_ALGEBRA.ordered_tokens(self.record_name))
            or "result",
            self.field_names,
        )
        if (_module := snapshot.module_nodes_by_file_path.get(source_path)) is None:
            raise NeedsInput(f"Target file {source_path!r} is not indexed", NeededInput.SOURCE_CHANGE)
        defs: list[tuple[str, ast.FunctionDef | ast.AsyncFunctionDef, ast.ClassDef | None, bool]] = []
        _collect_func_defs(_module, "", defs, None)
        exact_matches = [(fn, cls_node) for qual, fn, cls_node, _nested in defs if qual == self.target.qualname]
        matches = (
            exact_matches
            if exact_matches
            else [(fn, cls_node) for _qual, fn, cls_node, nested in defs if not nested and fn.name == self.target.qualname]
        )
        if len(matches) != 1:
            raise NeedsInput(
                f"Expected one target function {self.target.qualname!r} in {source_path!r}, found {len(matches)}",
                NeededInput.SOURCE_CHANGE,
            )
        fn_node, enclosing_cls = matches[0]
        if not (outer_returns := _collect_function_returns(fn_node)):
            raise NeedsInput(
                f"{source_path}:{fn_node.lineno} `{fn_node.name}` has no return statements",
                NeededInput.SOURCE_CHANGE,
            )
        delegated_builders = _resolve_delegated_builder(fn_node, outer_returns)
        carrier_fn: ast.FunctionDef | ast.AsyncFunctionDef = delegated_builders[0] if delegated_builders else fn_node
        returns = _collect_function_returns(carrier_fn) if delegated_builders else outer_returns
        if not returns:
            raise NeedsInput(
                f"{source_path}:{carrier_fn.lineno} `{carrier_fn.name}` has no return statements",
                NeededInput.SOURCE_CHANGE,
            )
        target_geom = SourceTextGeometry(snapshot.sources_by_file_path[source_path])
        target_module = snapshot.module_nodes_by_file_path[source_path]
        replacements_by_file: dict[str, list[SourceTextSpanReplacement]] = defaultdict(list)
        for ret in returns:
            if (
                elts := (_tuple_elements(ret_values[0]) if (ret_values := optional_values(ret)) else None)
            ) is None or len(elts) != len(field_names):
                raise NeedsInput(
                    f"{source_path}:{ret.lineno} return statement does not return a {len(field_names)}-tuple",
                    NeededInput.SOURCE_CHANGE,
                )
            r_start, r_end = target_geom.required_node_offsets(ret_values[0])
            args_rendered = ", ".join(
                f"{fname}={ast.unparse(elt)}" for fname, elt in zip(field_names, elts, strict=True)
            )
            replacements_by_file[source_path].append(
                SourceTextSpanReplacement.from_offsets(
                    start_offset=r_start,
                    end_offset=r_end,
                    replacement_source=f"{self.record_name}({args_rendered})",
                )
            )
        resolved_ann_types: tuple[str, ...] | None = None
        for annotated_fn in (fn_node, *delegated_builders):
            for ret_ann in declared_annotations(annotated_fn):
                parsed_anns = _tuple_return_annotations(ret_ann)
                if resolved_ann_types is None and parsed_anns is not None:
                    if len(parsed_anns) == len(field_names):
                        resolved_ann_types = parsed_anns
                a_start, a_end = target_geom.required_node_offsets(ret_ann)
                replacements_by_file[source_path].append(
                    SourceTextSpanReplacement.from_offsets(
                        start_offset=a_start,
                        end_offset=a_end,
                        replacement_source=self.record_name,
                    )
                )
        ann_types: tuple[str, ...] = resolved_ann_types or tuple("object" for _ in field_names)
        anchor_start = _anchor_start_offset(enclosing_cls if enclosing_cls is not None else fn_node, target_geom)
        field_lines = "\n".join(f"    {fname}: {ftype}" for fname, ftype in zip(field_names, ann_types, strict=True))
        needs_dc_import = "dataclass" not in ModuleImportScope.RUNTIME.bindings(target_module)
        imp_offset = _import_insert_offset(target_module, target_geom) if needs_dc_import else -1
        record_decl = f"@dataclass(frozen=True)\nclass {self.record_name}:\n{field_lines}\n\n\n"
        if needs_dc_import and imp_offset == anchor_start:
            record_decl = f"from dataclasses import dataclass\n\n\n{record_decl}"
        elif needs_dc_import:
            replacements_by_file[source_path].append(
                SourceTextSpanReplacement.from_offsets(
                    start_offset=imp_offset,
                    end_offset=imp_offset,
                    replacement_source=f"{('\n' if imp_offset > 0 else '')}from dataclasses import dataclass{('' if imp_offset > 0 else '\n')}",
                )
            )
        replacements_by_file[source_path].append(
            SourceTextSpanReplacement.from_offsets(
                start_offset=anchor_start,
                end_offset=anchor_start,
                replacement_source=record_decl,
            )
        )
        all_defs_by_file: dict[str, list[tuple[str, ast.FunctionDef | ast.AsyncFunctionDef, ast.ClassDef | None, bool]]] = {}
        same_name_def_count = 0
        for file_path, module in snapshot.module_nodes_by_file_path.items():
            file_defs: list[tuple[str, ast.FunctionDef | ast.AsyncFunctionDef, ast.ClassDef | None, bool]] = []
            _collect_func_defs(module, "", file_defs, None)
            all_defs_by_file[file_path] = file_defs
            same_name_def_count += sum(1 for _q, candidate_fn, _c, _n in file_defs if candidate_fn.name == fn_node.name)
        enforce_all_calls = enclosing_cls is None or same_name_def_count == 1
        for file_path, caller_defs in all_defs_by_file.items():
            caller_geom = SourceTextGeometry(snapshot.sources_by_file_path[file_path])
            for _qual, caller_fn, _cls, _nested in caller_defs:
                if not (
                    file_path == source_path and (caller_fn is fn_node or caller_fn is carrier_fn)
                ) and (
                    edits := _rewrite_caller_scope(
                        scope_node=caller_fn,
                        target_fn_name=fn_node.name,
                        enforce_all_calls=enforce_all_calls,
                        field_names=field_names,
                        desired_stem=desired_stem,
                        geometry=caller_geom,
                        file_path=file_path,
                    )
                ):
                    replacements_by_file[file_path].extend(edits)
        nullable_fields = tuple(
            fname for fname, ftype in zip(field_names, ann_types, strict=True) if _annotation_is_nullable(ftype)
        )
        default_rationale = f"Introduce frozen return record `{self.record_name}` for `{fn_node.name}`."
        if nullable_fields:
            joined_null = ", ".join(f"`{name}`" for name in nullable_fields)
            default_rationale = (
                f"{default_rationale} Note: `{self.record_name}` is an initial flat-record migration step, "
                f"not a whole clean-family completion — nullable field(s) {joined_null} may surface consumer "
                f"foreign_absence probes until optional behavior is owned by capability mixins or nominal state subclasses."
            )
        rationale = self.rationale or default_rationale
        out_edits: list[PhysicalSourceEdit] = []
        for file_path, reps in sorted(replacements_by_file.items()):
            if not reps:
                continue
            ordered = tuple(sorted(reps, key=lambda r: (r.start_offset, r.end_offset)))
            out_edits.extend(
                SourceTextGeometry(snapshot.sources_by_file_path[file_path]).physical_edits(
                    file_path=file_path,
                    replacements=ordered,
                    rationale=rationale,
                )
            )
        return tuple(out_edits)
