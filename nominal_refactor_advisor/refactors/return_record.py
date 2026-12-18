"""Introduce a frozen dataclass return record and migrate tuple-unpacking callers."""

from __future__ import annotations

import ast
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from functools import singledispatch

from nominal_refactor_advisor.ast_field_decoders import (
    capture_names,
    declared_annotations,
    optional_values,
    variadic_parameters,
)
from nominal_refactor_advisor.codemod_import_scopes import ModuleImportScope
from nominal_refactor_advisor.codemod_payload import (
    EmptyDefaultStringPayloadValueCodec,
    RequiredStringPayloadValueCodec,
    StringArrayPayloadValueCodec,
    codemod_payload_field,
)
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


@singledispatch
def _is_store_ctx(_ctx: ast.expr_context) -> bool:
    return False


@_is_store_ctx.register(ast.Store)
@_is_store_ctx.register(ast.Del)
def _is_store_ctx_mut(_ctx: ast.expr_context) -> bool:
    return True


@singledispatch
def _is_load_ctx(_ctx: ast.expr_context) -> bool:
    return False


@_is_load_ctx.register(ast.Load)
def _is_load_ctx_load(_ctx: ast.expr_context) -> bool:
    return True


@singledispatch
def _is_nested_scope(_node: ast.AST) -> bool:
    return False


@_is_nested_scope.register(ast.FunctionDef)
@_is_nested_scope.register(ast.AsyncFunctionDef)
@_is_nested_scope.register(ast.ClassDef)
@_is_nested_scope.register(ast.Lambda)
def _is_nested_scope_yes(_node: ast.AST) -> bool:
    return True


@singledispatch
def _name_id(_node: ast.AST) -> str | None:
    return None


@_name_id.register(ast.Name)
def _name_id_ident(node: ast.Name) -> str | None:
    return node.id


@singledispatch
def _call_target_name(_node: ast.AST) -> str | None:
    return None


@_call_target_name.register(ast.Name)
def _call_target_name_ident(node: ast.Name) -> str | None:
    return node.id


@_call_target_name.register(ast.Attribute)
def _call_target_name_attr(node: ast.Attribute) -> str | None:
    return node.attr


@singledispatch
def _tuple_elements(_node: ast.AST) -> tuple[ast.expr, ...] | None:
    return None


@_tuple_elements.register(ast.Tuple)
def _tuple_elements_tuple(node: ast.Tuple) -> tuple[ast.expr, ...] | None:
    return tuple(node.elts)


@singledispatch
def _extract_return_node(_node: ast.AST, _out: list[ast.Return]) -> None:
    return


@_extract_return_node.register(ast.Return)
def _extract_return_node_ret(node: ast.Return, out: list[ast.Return]) -> None:
    out.append(node)


def _walk_same_scope(node: ast.AST) -> Iterable[ast.AST]:
    stack: list[ast.AST] = list(ast.iter_child_nodes(node))
    while stack:
        current = stack.pop()
        yield current
        if not _is_nested_scope(current):
            stack.extend(ast.iter_child_nodes(current))


def _collect_function_returns(
    fn_node: ast.FunctionDef | ast.AsyncFunctionDef,
) -> tuple[ast.Return, ...]:
    found: list[ast.Return] = []
    for child in _walk_same_scope(fn_node):
        _extract_return_node(child, found)
    return tuple(sorted(found, key=lambda ret: ret.lineno))


@singledispatch
def _tuple_return_annotations(_node: ast.AST) -> tuple[str, ...] | None:
    return None


@_tuple_return_annotations.register(ast.Subscript)
def _tuple_return_annotations_sub(node: ast.Subscript) -> tuple[str, ...] | None:
    base_name = _call_target_name(node.value)
    if base_name is None or base_name.casefold() != tuple.__name__:
        return None
    elts = _tuple_elements(node.slice)
    if elts is None:
        return (ast.unparse(node.slice),)
    return tuple(ast.unparse(elt) for elt in elts)


@singledispatch
def _collect_func_defs(
    _node: ast.AST,
    _prefix: str,
    _out: list[tuple[str, ast.FunctionDef | ast.AsyncFunctionDef, ast.ClassDef | None]],
    _enclosing_cls: ast.ClassDef | None,
) -> None:
    return


@_collect_func_defs.register(ast.Module)
def _collect_func_defs_mod(
    node: ast.Module,
    prefix: str,
    out: list[tuple[str, ast.FunctionDef | ast.AsyncFunctionDef, ast.ClassDef | None]],
    enclosing_cls: ast.ClassDef | None,
) -> None:
    for stmt in node.body:
        _collect_func_defs(stmt, prefix, out, enclosing_cls)


@_collect_func_defs.register(ast.ClassDef)
def _collect_func_defs_cls(
    node: ast.ClassDef,
    prefix: str,
    out: list[tuple[str, ast.FunctionDef | ast.AsyncFunctionDef, ast.ClassDef | None]],
    enclosing_cls: ast.ClassDef | None,
) -> None:
    del enclosing_cls
    next_prefix = f"{prefix}.{node.name}" if prefix else node.name
    for stmt in node.body:
        _collect_func_defs(stmt, next_prefix, out, node)


@_collect_func_defs.register(ast.FunctionDef)
@_collect_func_defs.register(ast.AsyncFunctionDef)
def _collect_func_defs_fn(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
    prefix: str,
    out: list[tuple[str, ast.FunctionDef | ast.AsyncFunctionDef, ast.ClassDef | None]],
    enclosing_cls: ast.ClassDef | None,
) -> None:
    qual = f"{prefix}.{node.name}" if prefix else node.name
    out.append((qual, node, enclosing_cls))


@singledispatch
def _is_import_stmt(_stmt: ast.AST) -> bool:
    return False


@_is_import_stmt.register(ast.Import)
@_is_import_stmt.register(ast.ImportFrom)
def _is_import_stmt_yes(_stmt: ast.AST) -> bool:
    return True


def _import_insert_offset(module: ast.Module, geometry: SourceTextGeometry) -> int:
    last_import: ast.stmt | None = None
    for stmt in module.body:
        if _is_import_stmt(stmt):
            last_import = stmt
        elif last_import is not None:
            break
    if last_import is None:
        return 0
    _start, end = geometry.required_node_offsets(last_import)
    return end


@singledispatch
def _collect_name_events(
    _node: ast.AST,
    _stores: dict[str, list[int]],
    _loads: list[ast.Name],
    _all_names: set[str],
) -> None:
    return


@_collect_name_events.register(ast.Name)
def _collect_name_events_name(
    node: ast.Name,
    stores: dict[str, list[int]],
    loads: list[ast.Name],
    all_names: set[str],
) -> None:
    all_names.add(node.id)
    if _is_store_ctx(node.ctx):
        stores[node.id].append(node.lineno)
    elif _is_load_ctx(node.ctx):
        loads.append(node)


@_collect_name_events.register(ast.ExceptHandler)
def _collect_name_events_except(
    node: ast.ExceptHandler,
    stores: dict[str, list[int]],
    _loads: list[ast.Name],
    all_names: set[str],
) -> None:
    for exc_name in capture_names(node):
        all_names.add(exc_name)
        stores[exc_name].append(node.lineno)


def _param_names(args: ast.arguments) -> set[str]:
    return {
        arg.arg
        for arg in (
            *args.posonlyargs,
            *args.args,
            *args.kwonlyargs,
            *variadic_parameters(args),
        )
    }


@singledispatch
def _as_matching_call(_node: ast.AST, _target_fn_name: str) -> ast.Call | None:
    return None


@_as_matching_call.register(ast.Call)
def _as_matching_call_call(node: ast.Call, target_fn_name: str) -> ast.Call | None:
    if _call_target_name(node.func) == target_fn_name:
        return node
    return None


@singledispatch
def _unpack_call_assign(
    _stmt: ast.AST,
    _target_fn_name: str,
) -> tuple[ast.Assign, tuple[str, ...], ast.Call] | None:
    return None


@_unpack_call_assign.register(ast.Assign)
def _unpack_call_assign_stmt(
    stmt: ast.Assign,
    target_fn_name: str,
) -> tuple[ast.Assign, tuple[str, ...], ast.Call] | None:
    if len(stmt.targets) != 1:
        return None
    call = _as_matching_call(stmt.value, target_fn_name)
    if call is None:
        return None
    elts = _tuple_elements(stmt.targets[0])
    if elts is None:
        return None
    names: list[str] = []
    for elt in elts:
        ident = _name_id(elt)
        if ident is None:
            return None
        names.append(ident)
    return (stmt, tuple(names), call)


def _collect_caller_unpacks(
    scope_node: ast.AST,
    target_fn_name: str,
) -> list[tuple[ast.Assign, tuple[str, ...], ast.Call]]:
    unpacks: list[tuple[ast.Assign, tuple[str, ...], ast.Call]] = []
    for child in _walk_same_scope(scope_node):
        hit = _unpack_call_assign(child, target_fn_name)
        if hit is not None:
            unpacks.append(hit)
    return sorted(unpacks, key=lambda item: item[0].lineno)


def _anchor_start_offset(
    anchor_node: ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef,
    geometry: SourceTextGeometry,
) -> int:
    start, _ = geometry.required_node_offsets(anchor_node)
    if anchor_node.decorator_list:
        dec_start, _ = geometry.required_node_offsets(anchor_node.decorator_list[0])
        line_idx = anchor_node.decorator_list[0].lineno - 1
        return min(start, dec_start, geometry.line_offsets[line_idx])
    return start


def _rewrite_caller_scope(
    *,
    scope_node: ast.FunctionDef | ast.AsyncFunctionDef,
    target_fn_name: str,
    field_names: tuple[str, ...],
    desired_stem: str,
    geometry: SourceTextGeometry,
    file_path: str,
) -> list[SourceTextSpanReplacement]:
    unpacks = _collect_caller_unpacks(scope_node, target_fn_name)
    if not unpacks:
        return []

    stores: dict[str, list[int]] = defaultdict(list)
    loads: list[ast.Name] = []
    all_names: set[str] = _param_names(scope_node.args)
    for child in _walk_same_scope(scope_node):
        _collect_name_events(child, stores, loads, all_names)

    replacements: list[SourceTextSpanReplacement] = []
    occupied = set(all_names)

    for assign_stmt, unpacked_names, call_node in unpacks:
        if len(unpacked_names) != len(field_names):
            raise NeedsInput(
                f"{file_path}:{assign_stmt.lineno} unpacks {len(unpacked_names)} target(s) "
                f"from `{target_fn_name}(...)`, expected {len(field_names)}",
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
        call_src = geometry.source[call_start:call_end]
        indent = " " * assign_stmt.col_offset

        projected_fields: dict[str, str] = {}
        retained_lines: list[str] = [f"{record_var} = {call_src}"]

        for local_name, field_name in zip(unpacked_names, field_names, strict=True):
            if local_name == "_":
                continue
            if len(stores.get(local_name, ())) > 1:
                retained_lines.append(f"{indent}{local_name} = {record_var}.{field_name}")
            else:
                projected_fields[local_name] = field_name

        replacements.append(
            SourceTextSpanReplacement.from_offsets(
                start_offset=assign_start,
                end_offset=assign_end,
                replacement_source="\n".join(retained_lines),
            )
        )
        for load_node in loads:
            field_name = projected_fields.get(load_node.id)
            if field_name is None:
                continue
            l_start, l_end = geometry.required_node_offsets(load_node)
            if l_start <= assign_end:
                continue
            replacements.append(
                SourceTextSpanReplacement.from_offsets(
                    start_offset=l_start,
                    end_offset=l_end,
                    replacement_source=f"{record_var}.{field_name}",
                )
            )
    return replacements


def _annotation_is_nullable(annotation_text: str) -> bool:
    """Return True when a field type annotation admits ``None``."""

    normalized = annotation_text.strip()
    if normalized == "None":
        return True
    if normalized.startswith(("Optional[", "typing.Optional[")):
        return True
    parts = [part.strip() for part in normalized.split("|")]
    return len(parts) > 1 and "None" in parts


def _nullable_field_names(
    field_names: tuple[str, ...],
    ann_types: tuple[str, ...],
) -> tuple[str, ...]:
    """Return field names whose inferred or declared annotations are nullable."""

    return tuple(
        fname
        for fname, ftype in zip(field_names, ann_types, strict=True)
        if _annotation_is_nullable(ftype)
    )


def _flat_nullable_record_diagnostic(
    record_name: str,
    nullable_fields: tuple[str, ...],
) -> str:
    """Planner/codemod note for flat nullable return records (not a clean-family completion)."""

    joined = ", ".join(f"`{name}`" for name in nullable_fields)
    return (
        f"Note: `{record_name}` is an initial flat-record migration step, not a whole "
        f"clean-family completion — nullable field(s) {joined} may surface consumer "
        f"foreign_absence probes until optional behavior is owned by capability mixins "
        f"or nominal state subclasses."
    )


@dataclass(frozen=True, kw_only=True)
class IntroduceReturnRecordOperation(RepositorySourceReprovedOperation):
    """Replace a tuple-returning function with a frozen dataclass return record and migrate unpack callers."""

    record_name: str = codemod_payload_field(RequiredStringPayloadValueCodec())
    field_names: tuple[str, ...] = codemod_payload_field(StringArrayPayloadValueCodec())
    binding_name: str = codemod_payload_field(
        EmptyDefaultStringPayloadValueCodec(),
        default="",
    )

    def _validate_inputs(self) -> tuple[str, tuple[str, ...]]:
        if not self.record_name.isidentifier():
            raise NeedsInput(
                f"record_name {self.record_name!r} must be a valid Python identifier",
                NeededInput.SOURCE_CHANGE,
            )
        if len(self.field_names) < 2 or len(set(self.field_names)) != len(self.field_names):
            raise NeedsInput(
                "field_names must contain at least 2 distinct valid Python identifiers",
                NeededInput.SOURCE_CHANGE,
            )
        for field in self.field_names:
            if not field.isidentifier():
                raise NeedsInput(
                    f"field name {field!r} must be a valid Python identifier",
                    NeededInput.SOURCE_CHANGE,
                )
        stem = (
            self.binding_name.strip()
            or "_".join(CLASS_NAME_ALGEBRA.ordered_tokens(self.record_name))
            or "result"
        )
        return stem, self.field_names

    def _target_function(
        self,
        snapshot: CodemodSourceSnapshot,
    ) -> tuple[ast.FunctionDef | ast.AsyncFunctionDef, ast.ClassDef | None]:
        module = snapshot.module_nodes_by_file_path.get(self.target.file_path)
        if module is None:
            raise NeedsInput(
                f"Target file {self.target.file_path!r} is not indexed",
                NeededInput.SOURCE_CHANGE,
            )
        defs: list[tuple[str, ast.FunctionDef | ast.AsyncFunctionDef, ast.ClassDef | None]] = []
        _collect_func_defs(module, "", defs, None)
        matches = [
            (fn, cls_node)
            for qual, fn, cls_node in defs
            if qual == self.target.qualname or fn.name == self.target.qualname
        ]
        if len(matches) != 1:
            raise NeedsInput(
                f"Expected one target function {self.target.qualname!r} in {self.target.file_path!r}, found {len(matches)}",
                NeededInput.SOURCE_CHANGE,
            )
        return matches[0]

    def source_edits_from_snapshot(
        self,
        snapshot: CodemodSourceSnapshot,
    ) -> tuple[PhysicalSourceEdit, ...]:
        desired_stem, field_names = self._validate_inputs()
        fn_node, enclosing_cls = self._target_function(snapshot)
        returns = _collect_function_returns(fn_node)
        if not returns:
            raise NeedsInput(
                f"{self.target.file_path}:{fn_node.lineno} `{fn_node.name}` has no return statements",
                NeededInput.SOURCE_CHANGE,
            )

        target_source = snapshot.sources_by_file_path[self.target.file_path]
        target_geom = SourceTextGeometry(target_source)
        target_module = snapshot.module_nodes_by_file_path[self.target.file_path]
        replacements_by_file: dict[str, list[SourceTextSpanReplacement]] = defaultdict(list)

        for ret in returns:
            ret_values = optional_values(ret)
            elts = _tuple_elements(ret_values[0]) if ret_values else None
            if elts is None or len(elts) != len(field_names):
                raise NeedsInput(
                    f"{self.target.file_path}:{ret.lineno} return statement does not return a "
                    f"{len(field_names)}-tuple",
                    NeededInput.SOURCE_CHANGE,
                )
            r_start, r_end = target_geom.required_node_offsets(ret_values[0])
            args_rendered = ", ".join(
                f"{fname}={ast.unparse(elt)}"
                for fname, elt in zip(field_names, elts, strict=True)
            )
            replacements_by_file[self.target.file_path].append(
                SourceTextSpanReplacement.from_offsets(
                    start_offset=r_start,
                    end_offset=r_end,
                    replacement_source=f"{self.record_name}({args_rendered})",
                )
            )

        ann_types: tuple[str, ...] = tuple("object" for _ in field_names)
        for ret_ann in declared_annotations(fn_node):
            parsed_anns = _tuple_return_annotations(ret_ann)
            if parsed_anns is not None and len(parsed_anns) == len(field_names):
                ann_types = parsed_anns
            a_start, a_end = target_geom.required_node_offsets(ret_ann)
            replacements_by_file[self.target.file_path].append(
                SourceTextSpanReplacement.from_offsets(
                    start_offset=a_start,
                    end_offset=a_end,
                    replacement_source=self.record_name,
                )
            )

        anchor_node: ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef = (
            enclosing_cls if enclosing_cls is not None else fn_node
        )
        anchor_start = _anchor_start_offset(anchor_node, target_geom)
        field_lines = "\n".join(
            f"    {fname}: {ftype}"
            for fname, ftype in zip(field_names, ann_types, strict=True)
        )
        needs_dc_import = "dataclass" not in ModuleImportScope.RUNTIME.bindings(target_module)
        imp_offset = _import_insert_offset(target_module, target_geom) if needs_dc_import else -1
        record_decl = f"@dataclass(frozen=True)\nclass {self.record_name}:\n{field_lines}\n\n\n"
        if needs_dc_import and imp_offset == anchor_start:
            record_decl = f"from dataclasses import dataclass\n\n\n{record_decl}"
        elif needs_dc_import:
            prefix = "\n" if imp_offset > 0 else ""
            suffix = "" if imp_offset > 0 else "\n"
            replacements_by_file[self.target.file_path].append(
                SourceTextSpanReplacement.from_offsets(
                    start_offset=imp_offset,
                    end_offset=imp_offset,
                    replacement_source=f"{prefix}from dataclasses import dataclass{suffix}",
                )
            )
        replacements_by_file[self.target.file_path].append(
            SourceTextSpanReplacement.from_offsets(
                start_offset=anchor_start,
                end_offset=anchor_start,
                replacement_source=record_decl,
            )
        )

        for file_path, module in snapshot.module_nodes_by_file_path.items():
            caller_geom = SourceTextGeometry(snapshot.sources_by_file_path[file_path])
            caller_defs: list[
                tuple[str, ast.FunctionDef | ast.AsyncFunctionDef, ast.ClassDef | None]
            ] = []
            _collect_func_defs(module, "", caller_defs, None)
            for _qual, caller_fn, _cls in caller_defs:
                if file_path == self.target.file_path and caller_fn is fn_node:
                    continue
                edits = _rewrite_caller_scope(
                    scope_node=caller_fn,
                    target_fn_name=fn_node.name,
                    field_names=field_names,
                    desired_stem=desired_stem,
                    geometry=caller_geom,
                    file_path=file_path,
                )
                if edits:
                    replacements_by_file[file_path].extend(edits)

        nullable_fields = _nullable_field_names(field_names, ann_types)
        default_rationale = (
            f"Introduce frozen return record `{self.record_name}` for `{fn_node.name}`."
        )
        if nullable_fields:
            default_rationale = (
                f"{default_rationale} "
                f"{_flat_nullable_record_diagnostic(self.record_name, nullable_fields)}"
            )
        rationale = self.rationale or default_rationale
        out_edits: list[PhysicalSourceEdit] = []
        for file_path, reps in sorted(replacements_by_file.items()):
            if not reps:
                continue
            ordered = tuple(sorted(reps, key=lambda r: (r.start_offset, r.end_offset)))
            geom = SourceTextGeometry(snapshot.sources_by_file_path[file_path])
            out_edits.extend(
                geom.physical_edits(
                    file_path=file_path,
                    replacements=ordered,
                    rationale=rationale,
                )
            )
        return tuple(out_edits)
