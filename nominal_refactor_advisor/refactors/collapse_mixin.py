"""Collapse a single-consumer mixin back into its sole concrete owner class.

Proves from the repository class index that the target mixin has exact count == 1 concrete
subclass, folds every non-overridden member of the mixin directly into the sole concrete
owner's body, removes the mixin from the owner's base list (preserving any non-trivial bases
inherited through the mixin), and deletes the now-dead single-consumer mixin class.
Never replaces a mixin with a 1-caller pass-through facade.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import (
    CodemodSourceSnapshot,
    FindingRecipeEvaluation,
    RefactorRecipe,
)
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.refactors.class_overlap import source_rewrite_target
from nominal_refactor_advisor.refactors.finding_recipes import FindingRecipeSynthesizer
from nominal_refactor_advisor.codemod_source_edits import (
    NominalSourceEdit,
    SourceSpanEdit,
)
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.refactors.class_overlap import OverlapClass
from nominal_refactor_advisor.refactors.restated_bases import (
    ClassHeaderSpanSourceAuthority,
    obsolete_import_edits,
)

_TRIVIAL_BASES = frozenset({"object", "ABC"})
_DATACLASS_GENERATED_DUNDERS = frozenset(
    {
        "__init__",
        "__repr__",
        "__eq__",
        "__hash__",
        "__setattr__",
        "__delattr__",
        "__match_args__",
    }
)


def _is_dataclass_decorator(decorator: ast.expr) -> bool:
    match decorator:
        case (
            ast.Name(id="dataclass")
            | ast.Attribute(attr="dataclass")
            | ast.Call(func=ast.Name(id="dataclass") | ast.Attribute(attr="dataclass"))
        ):
            return True
    return False


def _dataclass_restricts_instance_writes(decorator: ast.expr) -> bool:
    match decorator:
        case ast.Call(keywords=keywords):
            return any(
                kw.arg in ("frozen", "slots")
                and isinstance(kw.value, ast.Constant)
                and kw.value.value is True
                for kw in keywords
            )
    return False


class _SelfAttrWriteFinder(ast.NodeVisitor):
    """Detect writes or deletes on `self.<attr>` inside a class body."""

    def __init__(self) -> None:
        self.writes_self_attr = False

    def visit_Attribute(self, node: ast.Attribute) -> None:
        match node:
            case ast.Attribute(value=ast.Name(id="self"), ctx=ast.Store() | ast.Del()):
                self.writes_self_attr = True
                return
        self.generic_visit(node)


def _has_self_attribute_mutation(node: ast.ClassDef) -> bool:
    finder = _SelfAttrWriteFinder()
    for stmt in node.body:
        finder.visit(stmt)
        if finder.writes_self_attr:
            return True
    return False


def _sole_unsubscripted_mixin_base(mixin_node: ast.ClassDef) -> str:
    nontrivial = [
        base
        for base in mixin_node.bases
        if (name := _base_simple_name(base)) and name not in _TRIVIAL_BASES
    ]
    if len(nontrivial) != 1:
        return ""
    match nontrivial[0]:
        case ast.Subscript(value=inner):
            candidate: ast.expr = inner
        case other:
            candidate = other
    match candidate:
        case ast.Name() | ast.Attribute():
            return ast.unparse(candidate)
    return ""


def _decorator_source_lines(
    decorators: list[ast.expr],
    source: str,
    target_indent: str,
) -> tuple[str, ...]:
    src_lines = source.splitlines(keepends=True)
    rendered: list[str] = []
    for decorator in decorators:
        start_line = decorator.lineno
        end_line = decorator.end_lineno or decorator.lineno
        rendered.extend(_reindent_lines(src_lines[start_line - 1 : end_line], target_indent))
    return tuple(rendered)


def _reconcile_mixin_decorators(
    mixin: OverlapClass,
    mixin_source: str,
    owner: OverlapClass,
    owner_member_names: frozenset[str],
) -> tuple[str, ...]:
    """Verify class decorators on `mixin` and return any `@dataclass` decorator lines to transfer."""
    if not mixin.node.decorator_list:
        return ()
    owner_decorator_texts = {ast.unparse(dec) for dec in owner.node.decorator_list}
    mixin_dc_decorators: list[ast.expr] = []
    for dec in mixin.node.decorator_list:
        if _is_dataclass_decorator(dec):
            mixin_dc_decorators.append(dec)
        elif ast.unparse(dec) not in owner_decorator_texts:
            raise NeedsInput(
                f"`{mixin.qualname}` carries class decorator `@{ast.unparse(dec)}` "
                f"that is not present on `{owner.qualname}`.",
                NeededInput.PROOF,
            )
    if not mixin_dc_decorators:
        return ()
    owner_dc_decorators = [dec for dec in owner.node.decorator_list if _is_dataclass_decorator(dec)]
    if owner_dc_decorators:
        owner_dc_texts = {ast.unparse(dec) for dec in owner_dc_decorators}
        for dec in mixin_dc_decorators:
            if ast.unparse(dec) not in owner_dc_texts:
                raise NeedsInput(
                    f"`{mixin.qualname}` uses `@{ast.unparse(dec)}` while `{owner.qualname}` "
                    f"uses incompatible dataclass decorator(s); align dataclass options before collapsing.",
                    NeededInput.PROOF,
                )
        return ()
    if _has_annassign_fields(owner.node):
        raise NeedsInput(
            f"`{mixin.qualname}` is a dataclass while `{owner.qualname}` declares undecorated "
            "annotated attributes; transferring `@dataclass` would turn them into dataclass fields.",
            NeededInput.PROOF,
        )
    conflicting = sorted(owner_member_names & _DATACLASS_GENERATED_DUNDERS)
    if conflicting:
        raise NeedsInput(
            f"`{mixin.qualname}` is a dataclass while `{owner.qualname}` defines "
            f"{', '.join(conflicting)}; verify dataclass interaction before collapsing.",
            NeededInput.PROOF,
        )
    if any(_dataclass_restricts_instance_writes(dec) for dec in mixin_dc_decorators) and (
        _has_self_attribute_mutation(owner.node)
    ):
        raise NeedsInput(
            f"`{mixin.qualname}` uses frozen/slots dataclass semantics while `{owner.qualname}` "
            "mutates attributes on `self`.",
            NeededInput.PROOF,
        )
    owner_class_indent = " " * owner.node.col_offset
    return _decorator_source_lines(mixin_dc_decorators, mixin_source, owner_class_indent)


def _base_simple_name(base: ast.expr) -> str:
    current: ast.expr = base
    if isinstance(current, ast.Subscript):
        current = current.value
    if isinstance(current, ast.Name):
        return current.id
    if isinstance(current, ast.Attribute):
        return current.attr
    return ""


def _declared_member_names(node: ast.ClassDef) -> frozenset[str]:
    names: set[str] = set()
    for stmt in node.body:
        name = _statement_name(stmt)
        if name:
            names.add(name)
        elif isinstance(stmt, ast.Assign):
            for target in stmt.targets:
                if isinstance(target, ast.Name):
                    names.add(target.id)
    return frozenset(names)


def _is_string_expr_stmt(stmt: ast.stmt) -> bool:
    if not isinstance(stmt, ast.Expr):
        return False
    val = stmt.value
    return isinstance(val, ast.Constant) and isinstance(val.value, str)


def _is_docstring_or_pass(stmt: ast.stmt, index: int) -> bool:
    return isinstance(stmt, ast.Pass) or (index == 0 and _is_string_expr_stmt(stmt))


def _single_assign_target_name(stmt: ast.Assign) -> str:
    if len(stmt.targets) != 1:
        return ""
    target = stmt.targets[0]
    return target.id if isinstance(target, ast.Name) else ""


def _statement_name(stmt: ast.stmt) -> str:
    if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return stmt.name
    if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
        return stmt.target.id
    if isinstance(stmt, ast.Assign):
        return _single_assign_target_name(stmt)
    return ""


def _reindent_lines(lines: list[str], target_indent: str) -> list[str]:
    non_empty = [line for line in lines if line.strip()]
    if not non_empty:
        return []
    min_indent = min(len(line) - len(line.lstrip(" ")) for line in non_empty)
    result: list[str] = []
    for line in lines:
        if line.strip():
            body = line[min_indent:]
            result.append(body if body.endswith("\n") else f"{body}\n")
        else:
            result.append("\n")
    return [f"{target_indent}{line}" if line.strip() else "\n" for line in result]


def _extract_mixin_member_lines(
    mixin_node: ast.ClassDef,
    mixin_source: str,
    owner_member_names: frozenset[str],
    owner_indent: str,
) -> list[str]:
    src_lines = mixin_source.splitlines(keepends=True)
    blocks: list[list[str]] = []
    for idx, stmt in enumerate(mixin_node.body):
        if _is_docstring_or_pass(stmt, idx):
            continue
        name = _statement_name(stmt)
        if name and name in owner_member_names:
            continue
        start_line = stmt.lineno
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and stmt.decorator_list:
            start_line = min(start_line, stmt.decorator_list[0].lineno)
        end_line = stmt.end_lineno or stmt.lineno
        reindented = _reindent_lines(src_lines[start_line - 1 : end_line], owner_indent)
        if reindented:
            blocks.append(reindented)
    result: list[str] = []
    for block_idx, block in enumerate(blocks):
        if block_idx > 0:
            result.append("\n")
        result.extend(block)
    return result


def _class_line_bounds(node: ast.ClassDef) -> tuple[int, int]:
    start_line = node.lineno
    if node.decorator_list:
        start_line = min(start_line, node.decorator_list[0].lineno)
    end_line = node.end_lineno or node.lineno
    return start_line, end_line


class _CollapseAstProbe(ast.NodeVisitor):
    """Single-dispatch AST probe avoiding type()/isinstance() checks."""

    def __init__(self) -> None:
        self._is_load = False
        self._name_id: str | None = None
        self._subscript_name_id: str | None = None
        self._module: ast.Module | None = None
        self._import_from: ast.ImportFrom | None = None

    def is_load_ctx(self, node: ast.AST) -> bool:
        self._is_load = False
        self.visit(node)
        return self._is_load

    def name_id(self, node: ast.AST) -> str | None:
        self._name_id = None
        self.visit(node)
        return self._name_id

    def direct_call_target_name(self, node: ast.AST) -> str | None:
        """Name of `Foo(...)` or `Foo[T](...)`; None for attribute/other callables."""
        self._name_id = None
        self._subscript_name_id = None
        self.visit(node)
        return self._name_id or self._subscript_name_id

    def as_module(self, node: ast.AST) -> ast.Module | None:
        self._module = None
        self.visit(node)
        return self._module

    def as_import_from(self, node: ast.AST) -> ast.ImportFrom | None:
        self._import_from = None
        self.visit(node)
        return self._import_from

    def visit_Load(self, node: ast.Load) -> None:
        self._is_load = True

    def visit_Name(self, node: ast.Name) -> None:
        self._name_id = node.id

    def visit_Subscript(self, node: ast.Subscript) -> None:
        self._subscript_name_id = _CollapseAstProbe().name_id(node.value)

    def visit_Module(self, node: ast.Module) -> None:
        self._module = node

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        self._import_from = node

    def generic_visit(self, node: ast.AST) -> None:
        return


class _MixinFreeNameCollector(ast.NodeVisitor):
    """Collect loaded identifier names referenced by a mixin class (body + bases)."""

    def __init__(self) -> None:
        self.loaded: set[str] = set()
        self.bound_local: set[str] = set()

    def visit_Name(self, node: ast.Name) -> None:
        if _CollapseAstProbe().is_load_ctx(node.ctx):
            self.loaded.add(node.id)
        else:
            self.bound_local.add(node.id)

    def visit_arg(self, node: ast.arg) -> None:
        self.bound_local.add(node.arg)
        self.generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self.bound_local.add(node.name)
        self.generic_visit(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self.bound_local.add(node.name)
        self.generic_visit(node)


class _TopLevelBindingsCollector(ast.NodeVisitor):
    """Collect top-level imports and definitions in a module."""

    def __init__(self, module_name: str) -> None:
        self._module_name = module_name
        self.import_stmt_by_name: dict[str, str] = {}
        self.imported_modules: set[str] = set()
        self.local_defs: set[str] = set()
        self.all_bound: set[str] = set()
        self.import_nodes: list[ast.Import | ast.ImportFrom] = []

    def _resolve_import_from_module(self, node: ast.ImportFrom) -> str:
        base = node.module or ""
        if node.level == 0:
            return base
        parts = self._module_name.split(".")
        parent_parts = parts[: max(len(parts) - node.level, 0)]
        if base:
            return ".".join((*parent_parts, base))
        return ".".join(parent_parts)

    def collect_module(self, tree: ast.Module) -> None:
        for stmt in tree.body:
            self.visit(stmt)

    def visit_Import(self, node: ast.Import) -> None:
        self.import_nodes.append(node)
        for alias in node.names:
            bound = alias.asname or alias.name.split(".")[0]
            self.all_bound.add(bound)
            self.imported_modules.add(alias.name)
            line = f"import {alias.name} as {alias.asname}" if alias.asname else f"import {alias.name}"
            self.import_stmt_by_name[bound] = line

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        self.import_nodes.append(node)
        resolved = self._resolve_import_from_module(node)
        if resolved:
            self.imported_modules.add(resolved)
        for alias in node.names:
            if alias.name == "*":
                continue
            bound = alias.asname or alias.name
            self.all_bound.add(bound)
            if resolved:
                line = (
                    f"from {resolved} import {alias.name} as {alias.asname}"
                    if alias.asname
                    else f"from {resolved} import {alias.name}"
                )
                self.import_stmt_by_name[bound] = line

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self.local_defs.add(node.name)
        self.all_bound.add(node.name)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self.local_defs.add(node.name)
        self.all_bound.add(node.name)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self.local_defs.add(node.name)
        self.all_bound.add(node.name)

    def visit_Assign(self, node: ast.Assign) -> None:
        for target in node.targets:
            target_name = _CollapseAstProbe().name_id(target)
            if target_name is not None:
                self.local_defs.add(target_name)
                self.all_bound.add(target_name)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        target_name = _CollapseAstProbe().name_id(node.target)
        if target_name is not None:
            self.local_defs.add(target_name)
            self.all_bound.add(target_name)

    def generic_visit(self, node: ast.AST) -> None:
        return


class _SubscriptArgsProbe(ast.NodeVisitor):
    """Extract subscript argument expressions from `Base[A, B]` (or empty tuple)."""

    def __init__(self) -> None:
        self.args: tuple[ast.expr, ...] = ()

    def visit_Subscript(self, node: ast.Subscript) -> None:
        tuple_probe = _TupleEltsProbe()
        tuple_probe.visit(node.slice)
        self.args = tuple_probe.elts if tuple_probe.is_tuple else (node.slice,)

    def generic_visit(self, node: ast.AST) -> None:
        return

    @classmethod
    def of(cls, node: ast.AST) -> tuple[ast.expr, ...]:
        probe = cls()
        probe.visit(node)
        return probe.args


class _TupleEltsProbe(ast.NodeVisitor):
    """Extract elements from an `ast.Tuple` without an `isinstance` check."""

    def __init__(self) -> None:
        self.is_tuple = False
        self.elts: tuple[ast.expr, ...] = ()

    def visit_Tuple(self, node: ast.Tuple) -> None:
        self.is_tuple = True
        self.elts = tuple(node.elts)

    def generic_visit(self, node: ast.AST) -> None:
        return


def _module_has_future_annotations(tree: ast.Module) -> bool:
    for stmt in tree.body:
        imp_from = _CollapseAstProbe().as_import_from(stmt)
        if imp_from is not None and imp_from.module == "__future__":
            if any(alias.name == "annotations" for alias in imp_from.names):
                return True
    return False


class _MixinNameRefCollector(ast.NodeVisitor):
    """Find all references to `target_name` outside excluded AST subtrees.

    Permits safe rewrites in type annotations, `isinstance`/`issubclass` type
    arguments, and non-overridden `Mixin.attr` accesses (provided no import-time
    forward reference precedes `owner_lineno` in `owner_file_path`). Refuses
    direct calls, `super(Mixin, ...)`, and runtime value bindings/arguments.
    """

    def __init__(
        self,
        target_name: str,
        owner_name: str,
        excluded_ids: frozenset[int],
        *,
        owner_members: frozenset[str],
        mixin_members: frozenset[str],
        promoted_base: str,
        can_use_promoted_base: bool,
        in_owner_file: bool,
        owner_lineno: int,
        has_future_annotations: bool,
    ) -> None:
        self._target = target_name
        self._owner_name = owner_name
        self._excluded = excluded_ids
        self._owner_members = owner_members
        self._mixin_members = mixin_members
        self._promoted_base = promoted_base
        self._can_use_promoted_base = can_use_promoted_base
        self._in_owner_file = in_owner_file
        self._owner_lineno = owner_lineno
        self._has_future_annotations = has_future_annotations
        self._annotation_depth = 0
        self._isinstance_type_depth = 0
        self._deferred_scope_depth = 0
        self.span_replacements: list[tuple[int, int, int, str]] = []
        self.unsafe_ref = False
        self.unsafe_reason = ""

    def _precedes_owner_at_import_time(self, lineno: int) -> bool:
        if not self._in_owner_file or self._deferred_scope_depth > 0:
            return False
        return lineno < self._owner_lineno

    def _visit_annotation(self, node: ast.AST) -> None:
        self._annotation_depth += 1
        try:
            self.visit(node)
        finally:
            self._annotation_depth -= 1

    def _visit_optional_annotations(self, nodes: Iterable[ast.AST | None]) -> None:
        for node in nodes:
            if node is not None:
                self._visit_annotation(node)

    def _visit_deferred_body(self, stmts: Sequence[ast.AST]) -> None:
        self._deferred_scope_depth += 1
        try:
            for stmt in stmts:
                self.visit(stmt)
        finally:
            self._deferred_scope_depth -= 1

    def _visit_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        for dec in node.decorator_list:
            self.visit(dec)
        for tp in node.type_params:
            self._visit_annotation(tp)
        args = node.args
        all_args = [
            *args.posonlyargs,
            *args.args,
            *args.kwonlyargs,
            *(a for a in (args.vararg, args.kwarg) if a is not None),
        ]
        self._visit_optional_annotations((*(a.annotation for a in all_args), node.returns))
        for default in (*args.defaults, *(d for d in args.kw_defaults if d is not None)):
            self.visit(default)
        self._visit_deferred_body(node.body)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_function(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_function(node)

    def visit_Lambda(self, node: ast.Lambda) -> None:
        args = node.args
        for default in (*args.defaults, *(d for d in args.kw_defaults if d is not None)):
            self.visit(default)
        self._visit_deferred_body((node.body,))

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        self.visit(node.target)
        self._visit_annotation(node.annotation)
        if node.value is not None:
            self.visit(node.value)

    def visit_TypeAlias(self, node: ast.TypeAlias) -> None:
        self.visit(node.name)
        for tp in node.type_params:
            self._visit_annotation(tp)
        self._visit_annotation(node.value)

    def visit(self, node: ast.AST) -> None:
        if id(node) in self._excluded:
            return
        super().visit(node)

    def _visit_type_check_call(self, node: ast.Call) -> None:
        self.visit(node.func)
        self.visit(node.args[0])
        self._isinstance_type_depth += 1
        try:
            self.visit(node.args[1])
        finally:
            self._isinstance_type_depth -= 1
        for extra in node.args[2:]:
            self.visit(extra)
        for kw in node.keywords:
            self.visit(kw)

    def _visit_cast_call(self, node: ast.Call) -> None:
        self.visit(node.func)
        self._visit_annotation(node.args[0])
        for extra in node.args[1:]:
            self.visit(extra)
        for kw in node.keywords:
            self.visit(kw)

    def _is_explicit_super_on_target(self, node: ast.Call) -> bool:
        if not node.args:
            return False
        return _CollapseAstProbe().name_id(node.args[0]) == self._target

    def visit_Call(self, node: ast.Call) -> None:
        target_func = _CollapseAstProbe().direct_call_target_name(node.func)
        if target_func == self._target:
            self.unsafe_ref = True
            self.unsafe_reason = (
                f"`{self._target}` is directly instantiated at line {node.lineno}; "
                "a concrete instantiated class cannot be collapsed into its subclass."
            )
            return
        if target_func is not None:
            special_handlers = {
                "isinstance": self._visit_type_check_call,
                "issubclass": self._visit_type_check_call,
                "cast": self._visit_cast_call,
            }
            if target_func in special_handlers and len(node.args) >= 2:
                special_handlers[target_func](node)
                return
            if target_func == "super" and self._is_explicit_super_on_target(node):
                self.unsafe_ref = True
                self.unsafe_reason = (
                    f"explicit `super({self._target}, ...)` call changes MRO search start."
                )
                return
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if node.id != self._target:
            return
        if not _CollapseAstProbe().is_load_ctx(node.ctx):
            self.unsafe_ref = True
            return
        if self._annotation_depth > 0:
            if not self._has_future_annotations and self._precedes_owner_at_import_time(node.lineno):
                self.unsafe_ref = True
                self.unsafe_reason = (
                    f"import-time annotation referencing `{self._target}` at line {node.lineno} "
                    f"precedes `{self._owner_name}` (line {self._owner_lineno})."
                )
                return
            self.span_replacements.append(
                (node.lineno, node.col_offset, node.col_offset + len(node.id), self._owner_name)
            )
            return
        if self._isinstance_type_depth > 0:
            if self._precedes_owner_at_import_time(node.lineno):
                self.unsafe_ref = True
                self.unsafe_reason = (
                    f"import-time type check referencing `{self._target}` at line {node.lineno} "
                    f"precedes `{self._owner_name}` (line {self._owner_lineno})."
                )
                return
            self.span_replacements.append(
                (node.lineno, node.col_offset, node.col_offset + len(node.id), self._owner_name)
            )
            return
        self.unsafe_ref = True
        self.unsafe_reason = (
            f"`{self._target}` is referenced as a runtime value at line {node.lineno}; "
            f"collapsing it into `{self._owner_name}` would change runtime class identity "
            "or break import-time evaluation."
        )

    def _can_rewrite_to_promoted_base(self, attr_name: str) -> bool:
        if not (self._promoted_base and self._can_use_promoted_base):
            return False
        return attr_name not in self._mixin_members

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr == self._target:
            self.unsafe_ref = True
            self.unsafe_reason = (
                f"attribute reference `.{self._target}` at line {node.lineno} "
                "cannot be safely rewritten."
            )
            return
        if _CollapseAstProbe().name_id(node.value) == self._target:
            if self._can_rewrite_to_promoted_base(node.attr):
                self.span_replacements.append(
                    (
                        node.value.lineno,
                        node.value.col_offset,
                        node.value.col_offset + len(self._target),
                        self._promoted_base,
                    )
                )
                return
            if node.attr in self._owner_members:
                self.unsafe_ref = True
                self.unsafe_reason = (
                    f"`{self._target}.{node.attr}` targets a member overridden by "
                    f"`{self._owner_name}` and cannot be rewritten to "
                    f"`{self._owner_name}.{node.attr}`."
                )
                return
            if self._precedes_owner_at_import_time(node.lineno):
                self.unsafe_ref = True
                self.unsafe_reason = (
                    f"import-time attribute access `{self._target}.{node.attr}` at line {node.lineno} "
                    f"precedes `{self._owner_name}` (line {self._owner_lineno})."
                )
                return
            self.span_replacements.append(
                (
                    node.value.lineno,
                    node.value.col_offset,
                    node.value.col_offset + len(self._target),
                    self._owner_name,
                )
            )
            return
        self.generic_visit(node)


def _import_insertion_line(
    tree: ast.Module,
    import_nodes: list[ast.Import | ast.ImportFrom],
    skip_lines: frozenset[int],
) -> int:
    """Return 1-indexed line after which new top-level imports can be safely inserted."""
    candidates = [
        node.end_lineno or node.lineno
        for node in import_nodes
        if not any(ln in skip_lines for ln in range(node.lineno, (node.end_lineno or node.lineno) + 1))
    ]
    if candidates:
        return max(candidates)
    if tree.body and _is_string_expr_stmt(tree.body[0]):
        return tree.body[0].end_lineno or tree.body[0].lineno
    return 0


def _append_import_lines_edit(
    file_path: str,
    source: str,
    tree: ast.Module,
    import_nodes: list[ast.Import | ast.ImportFrom],
    new_lines: tuple[str, ...],
    skip_lines: frozenset[int],
    rationale: str,
) -> SourceSpanEdit:
    src_lines = source.splitlines(keepends=True)
    insert_after = _import_insertion_line(tree, import_nodes, skip_lines)
    formatted = tuple(f"{line}\n" for line in new_lines)
    if insert_after <= 0:
        target_line = 1
        while target_line in skip_lines and target_line < len(src_lines):
            target_line += 1
        anchor = src_lines[target_line - 1] if src_lines else ""
        return SourceSpanEdit.from_replacement_lines(
            file_path=file_path,
            start_line=target_line,
            end_line=target_line,
            replacement_lines=(*formatted, anchor) if anchor else formatted,
            rationale=rationale,
        )
    anchor_line = src_lines[insert_after - 1]
    if not anchor_line.endswith("\n"):
        anchor_line = f"{anchor_line}\n"
    return SourceSpanEdit.from_replacement_lines(
        file_path=file_path,
        start_line=insert_after,
        end_line=insert_after,
        replacement_lines=(anchor_line, *formatted),
        rationale=rationale,
    )


def _rewrite_name_spans_edits(
    file_path: str,
    source: str,
    replacements: list[tuple[int, int, int, str]],
    old_name: str,
    rationale: str,
) -> tuple[SourceSpanEdit, ...]:
    """Rewrite exact `(lineno, col_offset, end_col_offset, replacement)` spans."""
    if not replacements:
        return ()
    src_lines = source.splitlines(keepends=True)
    by_line: dict[int, list[tuple[int, int, str]]] = {}
    for lineno, col, end_col, replacement in replacements:
        by_line.setdefault(lineno, []).append((col, end_col, replacement))
    edits: list[SourceSpanEdit] = []
    for lineno in sorted(by_line):
        line_text = src_lines[lineno - 1]
        updated = line_text
        for col, end_col, replacement in sorted(by_line[lineno], reverse=True):
            if updated[col:end_col] == old_name:
                updated = f"{updated[:col]}{replacement}{updated[end_col:]}"
        if updated != line_text:
            edits.append(
                SourceSpanEdit.from_replacement_lines(
                    file_path=file_path,
                    start_line=lineno,
                    end_line=lineno,
                    replacement_lines=(updated,),
                    rationale=rationale,
                )
            )
    return tuple(edits)


def _reconcile_cross_file_imports(
    mixin_node: ast.ClassDef,
    mixin_module_name: str,
    mixin_bindings: _TopLevelBindingsCollector,
    owner_file_path: str,
    owner_module_name: str,
    owner_source: str,
    owner_tree: ast.Module,
    owner_bindings: _TopLevelBindingsCollector,
    mixin_name: str,
    owner_name: str,
    dropped_import_lines: frozenset[int],
    rationale: str,
    *,
    include_decorators: bool = False,
) -> list[SourceSpanEdit]:
    """Copy imports needed by `mixin_node` into `owner_file_path`."""
    collector = _MixinFreeNameCollector()
    if include_decorators:
        for decorator in mixin_node.decorator_list:
            collector.visit(decorator)
    for base in mixin_node.bases:
        collector.visit(base)
    for stmt in mixin_node.body:
        collector.visit(stmt)
    needed_names = sorted(
        collector.loaded - collector.bound_local - owner_bindings.all_bound - {mixin_name, owner_name}
    )
    imports_to_add: list[str] = []
    for name in needed_names:
        if name in mixin_bindings.import_stmt_by_name:
            stmt_line = mixin_bindings.import_stmt_by_name[name]
            if stmt_line not in imports_to_add:
                imports_to_add.append(stmt_line)
        elif name in mixin_bindings.local_defs:
            if owner_module_name in mixin_bindings.imported_modules:
                raise NeedsInput(
                    f"cross-file mixin `{mixin_name}` uses local symbol `{name}` from "
                    f"`{mixin_module_name}` which already imports `{owner_module_name}`.",
                    NeededInput.PROOF,
                )
            stmt_line = f"from {mixin_module_name} import {name}"
            if stmt_line not in imports_to_add:
                imports_to_add.append(stmt_line)
    edits: list[SourceSpanEdit] = []
    if not imports_to_add:
        return edits
    edits.append(
        _append_import_lines_edit(
            owner_file_path,
            owner_source,
            owner_tree,
            owner_bindings.import_nodes,
            tuple(imports_to_add),
            dropped_import_lines,
            rationale,
        )
    )
    return edits


def _rewrite_external_mixin_references(
    snapshot: CodemodSourceSnapshot,
    mixin_file_path: str,
    mixin_module_name: str,
    mixin_name: str,
    mixin_node: ast.ClassDef,
    owner_file_path: str,
    owner_module_name: str,
    owner_name: str,
    owner_node: ast.ClassDef,
    rationale: str,
) -> tuple[SourceSpanEdit, ...]:
    """Rewrite safe external references from `mixin_name` to `owner_name` across the repo."""
    owner_members = _declared_member_names(owner_node)
    mixin_members = _declared_member_names(mixin_node)
    promoted_base = _sole_unsubscripted_mixin_base(mixin_node)
    promoted_base_root = promoted_base.split(".", 1)[0]
    edits: list[SourceSpanEdit] = []
    for parsed in snapshot.parsed_modules:
        if mixin_name not in parsed.source:
            continue
        file_path = parsed.file_path
        tree = parsed.module
        tree_mod = _CollapseAstProbe().as_module(tree)
        if tree_mod is None:
            continue
        excluded: set[int] = set()
        if file_path == mixin_file_path:
            excluded.add(id(mixin_node))
        if file_path == owner_file_path:
            for base in owner_node.bases:
                excluded.add(id(base))
        in_defining_files = file_path in (mixin_file_path, owner_file_path)
        bindings = _TopLevelBindingsCollector(parsed.module_name)
        bindings.collect_module(tree)
        can_use_promoted_base = bool(promoted_base) and (
            in_defining_files or promoted_base_root in bindings.all_bound
        )
        collector = _MixinNameRefCollector(
            mixin_name,
            owner_name,
            frozenset(excluded),
            owner_members=owner_members,
            mixin_members=mixin_members,
            promoted_base=promoted_base,
            can_use_promoted_base=can_use_promoted_base,
            in_owner_file=(file_path == owner_file_path),
            owner_lineno=owner_node.lineno,
            has_future_annotations=_module_has_future_annotations(tree_mod),
        )
        collector.visit(tree_mod)
        if collector.unsafe_ref:
            detail = (
                collector.unsafe_reason
                or f"`{mixin_name}` has non-rewritable external reference in `{file_path}`."
            )
            raise NeedsInput(detail, NeededInput.PROOF)
        uses_owner_name = any(repl == owner_name for *_span, repl in collector.span_replacements)
        if in_defining_files:
            if collector.span_replacements:
                edits.extend(
                    _rewrite_name_spans_edits(
                        file_path,
                        parsed.source,
                        collector.span_replacements,
                        mixin_name,
                        rationale,
                    )
                )
                if uses_owner_name and file_path == mixin_file_path:
                    if mixin_file_path != owner_file_path and owner_name not in bindings.all_bound:
                        edits.append(
                            _append_import_lines_edit(
                                file_path,
                                parsed.source,
                                tree,
                                bindings.import_nodes,
                                (f"from {owner_module_name} import {owner_name}",),
                                frozenset(),
                                rationale,
                            )
                        )
            continue

        # Third-party module: check ImportFrom statements importing mixin_name
        matching_imports = [
            imp_from
            for imp in bindings.import_nodes
            if (imp_from := _CollapseAstProbe().as_import_from(imp)) is not None
            and bindings._resolve_import_from_module(imp_from) == mixin_module_name
            and any(alias.name == mixin_name for alias in imp_from.names)
        ]
        if not matching_imports:
            continue
        # Rewrite matching ImportFrom(s) and Name references
        skip_lines: set[int] = set()
        for imp in matching_imports:
            if any(alias.name == mixin_name and alias.asname for alias in imp.names):
                raise NeedsInput(
                    f"`{mixin_name}` is imported with an alias in `{file_path}`.",
                    NeededInput.PROOF,
                )
            start_ln = imp.lineno
            end_ln = imp.end_lineno or imp.lineno
            skip_lines.update(range(start_ln, end_ln + 1))
            remaining = [alias for alias in imp.names if alias.name != mixin_name]
            if not remaining:
                edits.append(
                    SourceSpanEdit.from_replacement_lines(
                        file_path=file_path,
                        start_line=start_ln,
                        end_line=end_ln,
                        replacement_lines=(),
                        rationale=rationale,
                    )
                )
            else:
                mod_str = f"{'.' * imp.level}{imp.module or ''}"
                names_str = ", ".join(
                    f"{a.name} as {a.asname}" if a.asname else a.name for a in remaining
                )
                edits.append(
                    SourceSpanEdit.from_replacement_lines(
                        file_path=file_path,
                        start_line=start_ln,
                        end_line=end_ln,
                        replacement_lines=(f"from {mod_str} import {names_str}\n",),
                        rationale=rationale,
                    )
                )
        if uses_owner_name and owner_name not in bindings.all_bound:
            edits.append(
                _append_import_lines_edit(
                    file_path,
                    parsed.source,
                    tree,
                    bindings.import_nodes,
                    (f"from {owner_module_name} import {owner_name}",),
                    frozenset(skip_lines),
                    rationale,
                )
            )
        if collector.span_replacements:
            edits.extend(
                _rewrite_name_spans_edits(
                    file_path,
                    parsed.source,
                    collector.span_replacements,
                    mixin_name,
                    rationale,
                )
            )
    return tuple(edits)


_REGISTERING_FAMILY_BASE_NAMES: frozenset[str] = frozenset(
    {
        "DeclaredFamily",
        "DeclaredChoice",
        "TitledChoice",
        "AutoRegisterMeta",
    }
)


class _NoneConstantProbe(ast.NodeVisitor):
    """True when visited node is the literal `None` constant."""

    def __init__(self) -> None:
        self.is_none = False

    def visit_Constant(self, node: ast.Constant) -> None:
        self.is_none = node.value is None

    def generic_visit(self, node: ast.AST) -> None:
        return

    @classmethod
    def matches(cls, node: ast.AST) -> bool:
        probe = cls()
        probe.visit(node)
        return probe.is_none


class _ClassBodyDeclaredNameNoneProbe(ast.NodeVisitor):
    """Collect top-level attribute assignments in a class body."""

    def __init__(self) -> None:
        self.assigned_values: dict[str, ast.AST] = {}
        self.assigned_names: set[str] = set()

    def visit_Assign(self, node: ast.Assign) -> None:
        for target in node.targets:
            name = _CollapseAstProbe().name_id(target)
            if name is not None:
                self.assigned_names.add(name)
                self.assigned_values[name] = node.value

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        name = _CollapseAstProbe().name_id(node.target)
        if name is not None:
            self.assigned_names.add(name)
            if node.value is not None:
                self.assigned_values[name] = node.value

    def generic_visit(self, node: ast.AST) -> None:
        return

    def declares_family_root(self, mixin: OverlapClass) -> bool:
        if mixin.facts.declares_autoregister_meta or "__registry__" in self.assigned_names:
            return True
        return any(kw.arg == "affix" for kw in mixin.node.keywords)

    def is_unregistered_member(self, mixin: OverlapClass) -> bool:
        if mixin.facts.is_abstract:
            return True
        if "declared_name" in self.assigned_values and _NoneConstantProbe.matches(
            self.assigned_values["declared_name"]
        ):
            return True
        return any(
            kw.arg == "declared_name" and _NoneConstantProbe.matches(kw.value)
            for kw in mixin.node.keywords
        )


def _registered_family_refusal_reason(
    snapshot: CodemodSourceSnapshot,
    mixin: OverlapClass,
) -> str:
    """Return a refusal reason if collapsing `mixin` would delete a registered family member/root."""
    body_probe = _ClassBodyDeclaredNameNoneProbe()
    for stmt in mixin.node.body:
        body_probe.visit(stmt)
    if body_probe.declares_family_root(mixin):
        return (
            f"`{mixin.qualname}` declares a family / registry root and cannot be collapsed."
        )
    if body_probe.is_unregistered_member(mixin):
        return ""

    verdicts = snapshot.class_overlap_verdicts
    ancestor_symbols: list[str] = []
    try:
        ancestor_symbols.extend(
            sym for sym in verdicts.linearized(mixin.symbol) if sym != mixin.symbol
        )
    except (ValueError, NeedsInput):
        seen: set[str] = {mixin.symbol}
        queue: list[str] = list(mixin.facts.resolved_base_symbols)
        while queue:
            cur = queue.pop(0)
            if cur in seen:
                continue
            seen.add(cur)
            ancestor_symbols.append(cur)
            anc_cls = verdicts.ancestor(cur)
            if anc_cls is not None:
                queue.extend(anc_cls.resolved_base_symbols)

    candidate_names: list[str] = list(ancestor_symbols)
    candidate_names.extend(mixin.facts.declared_base_names)
    for anc_sym in ancestor_symbols:
        anc_cls = verdicts.ancestor(anc_sym)
        if anc_cls is not None:
            if anc_cls.is_registration_authority or anc_cls.declares_autoregister_meta:
                return (
                    f"`{mixin.qualname}` is a concrete registered `{anc_cls.simple_name}` "
                    "member (no `declared_name=None` opt-out); collapsing it would delete "
                    "a registered family member."
                )
            candidate_names.extend(anc_cls.declared_base_names)
    for name in candidate_names:
        leaf = name.rsplit(".", 1)[-1]
        if leaf in _REGISTERING_FAMILY_BASE_NAMES:
            return (
                f"`{mixin.qualname}` is a concrete registered `{leaf}` member "
                "(no `declared_name=None` opt-out); collapsing it would delete "
                "a registered family member."
            )
    if mixin.facts.is_registration_authority:
        return (
            f"`{mixin.qualname}` is a concrete registered family member "
            "(no `declared_name=None` opt-out); collapsing it would delete "
            "a registered family member."
        )
    return ""


def _ancestor_closure_for_symbols(
    snapshot: CodemodSourceSnapshot,
    symbols: Iterable[str],
) -> frozenset[str]:
    """All symbols in `symbols` plus every resolved scanned/external ancestor."""
    verdicts = snapshot.class_overlap_verdicts
    closure: set[str] = set()
    for sym in symbols:
        if sym in closure:
            continue
        closure.add(sym)
        try:
            closure.update(verdicts.linearized(sym))
        except (ValueError, NeedsInput):
            queue: list[str] = [sym]
            while queue:
                cur = queue.pop(0)
                anc_cls = verdicts.ancestor(cur)
                if anc_cls is None:
                    continue
                for base_sym in anc_cls.resolved_base_symbols:
                    if base_sym not in closure:
                        closure.add(base_sym)
                        queue.append(base_sym)
    return frozenset(closure)


def _c3_merge(sequences: list[list[str]]) -> tuple[str, ...] | None:
    """Python's C3 linearization merge; returns None if bases have no consistent MRO."""
    result: list[str] = []
    active = [list(seq) for seq in sequences if seq]
    while active:
        candidate: str | None = None
        for seq in active:
            head = seq[0]
            if not any(head in other[1:] for other in active):
                candidate = head
                break
        if candidate is None:
            return None
        result.append(candidate)
        next_active: list[list[str]] = []
        for seq in active:
            if seq[0] == candidate:
                rest = seq[1:]
                if rest:
                    next_active.append(rest)
            else:
                next_active.append(seq)
        active = next_active
    return tuple(result)


def _c3_bases_are_consistent(
    snapshot: CodemodSourceSnapshot,
    base_symbols: Sequence[str],
) -> bool:
    """True when `base_symbols` admit a valid C3 linearization under known parent MROs."""
    if len(base_symbols) <= 1:
        return True
    verdicts = snapshot.class_overlap_verdicts
    parent_seqs: list[list[str]] = []
    for sym in base_symbols:
        try:
            lin = list(verdicts.linearized(sym))
        except (ValueError, NeedsInput):
            lin = [sym]
        parent_seqs.append(lin if lin else [sym])
    parent_seqs.append(list(base_symbols))
    return _c3_merge(parent_seqs) is not None


def _base_symbol_map(
    resolved_base_symbols: Sequence[str],
    bases: Sequence[ast.expr],
) -> dict[int, str]:
    """Map each index of `node.bases` to its resolved symbol when available."""
    mapping: dict[int, str] = {}
    used: set[int] = set()
    for idx, base in enumerate(bases):
        simple = _base_simple_name(base)
        if not simple:
            continue
        for r_idx, sym in enumerate(resolved_base_symbols):
            if r_idx in used:
                continue
            if sym.rsplit(".", 1)[-1] == simple:
                mapping[idx] = sym
                used.add(r_idx)
                break
    return mapping


def _dataclass_annassign_conflict(mixin: OverlapClass, owner: OverlapClass) -> bool:
    involves_dataclass = (
        mixin.facts.dataclass_declaration.generates_construction
        or owner.facts.dataclass_declaration.generates_construction
    )
    if not involves_dataclass:
        return False
    return _has_annassign_fields(mixin.node) and _has_annassign_fields(owner.node)


def _skip_promoted_base_name(name: str, existing_base_names: frozenset[str]) -> bool:
    if not name:
        return True
    return name in _TRIVIAL_BASES or name in existing_base_names


class _TypeParamNameProbe(ast.NodeVisitor):
    """Extract declared name from an `ast.TypeVar`, `ast.ParamSpec`, or `ast.TypeVarTuple`."""

    def __init__(self) -> None:
        self.name = ""

    def visit_TypeVar(self, node: ast.TypeVar) -> None:
        self.name = node.name

    def visit_ParamSpec(self, node: ast.ParamSpec) -> None:
        self.name = node.name

    def visit_TypeVarTuple(self, node: ast.TypeVarTuple) -> None:
        self.name = node.name

    def generic_visit(self, node: ast.AST) -> None:
        return

    @classmethod
    def of(cls, node: ast.type_param) -> str:
        probe = cls()
        probe.visit(node)
        return probe.name


def _type_param_substitutions(
    mixin_node: ast.ClassDef,
    owner_node: ast.ClassDef,
    dropped_base: ast.expr,
) -> dict[str, str]:
    """Map PEP 695 type parameters on `mixin_node` to `owner_node`'s subscripted arguments."""
    mixin_params = tuple(name for tp in mixin_node.type_params if (name := _TypeParamNameProbe.of(tp)))
    if not mixin_params:
        return {}
    owner_params = frozenset(name for tp in owner_node.type_params if (name := _TypeParamNameProbe.of(tp)))
    sub_args = _SubscriptArgsProbe.of(dropped_base)
    if len(sub_args) == len(mixin_params):
        return {
            param: ast.unparse(arg)
            for param, arg in zip(mixin_params, sub_args, strict=True)
            if ast.unparse(arg) != param
        }
    unbound = [p for p in mixin_params if p not in owner_params]
    if unbound:
        raise NeedsInput(
            f"`{mixin_node.name}` declares type parameter(s) {', '.join(unbound)} not bound "
            f"on `{owner_node.name}`.",
            NeededInput.PROOF,
        )
    return {}


def _apply_type_param_substitutions(
    lines: list[str],
    substitutions: dict[str, str],
) -> list[str]:
    if not substitutions or not lines:
        return lines
    pattern = re.compile(
        r"\b(" + "|".join(re.escape(k) for k in sorted(substitutions, key=len, reverse=True)) + r")\b"
    )
    return [pattern.sub(lambda m: substitutions[m.group(1)], line) for line in lines]


def _has_annassign_fields(node: ast.ClassDef) -> bool:
    return any(isinstance(stmt, ast.AnnAssign) for stmt in node.body)


@dataclass(frozen=True, kw_only=True)
class CollapseSingleConsumerMixinOperation(RepositorySourceReprovedOperation):
    """Fold a single-consumer mixin back into its sole direct owner and delete the mixin."""

    def source_edits_from_snapshot(
        self, snapshot: CodemodSourceSnapshot
    ) -> tuple[NominalSourceEdit, ...]:
        mixin = OverlapClass.require(snapshot, self.target)
        registration_reason = _registered_family_refusal_reason(snapshot, mixin)
        if registration_reason:
            raise NeedsInput(registration_reason, NeededInput.PROOF)
        index = snapshot.overlap_class_index
        direct_subclasses = [
            desc_cls
            for desc_sym in index.descendant_symbols(mixin.symbol)
            if (desc_cls := index.classes_by_symbol.get(desc_sym)) is not None
            and mixin.symbol in desc_cls.resolved_base_symbols
        ]
        if len(direct_subclasses) != 1:
            raise NeedsInput(
                f"`{mixin.qualname}` has {len(direct_subclasses)} direct subclass(es); "
                "collapse-mixin requires exactly 1 direct owner.",
                NeededInput.SOURCE_CHANGE,
            )
        owner = OverlapClass.for_symbol(snapshot, direct_subclasses[0].symbol)

        if _dataclass_annassign_conflict(mixin, owner):
            raise NeedsInput(
                f"both `{mixin.qualname}` and `{owner.qualname}` declare annotated fields; "
                "check dataclass field ordering before collapsing.",
                NeededInput.PROOF,
            )
        owner_member_names = _declared_member_names(owner.node)

        owner_source = snapshot.sources_by_file_path[owner.file_path]
        mixin_source = snapshot.sources_by_file_path[mixin.file_path]
        owner_header = ClassHeaderSpanSourceAuthority(owner.node, owner_source)
        if not owner_header.can_rewrite:
            raise NeedsInput(
                f"`{owner.qualname}` has an unrewritable class header.",
                NeededInput.OPERATION,
            )

        mixin_simple = mixin.facts.simple_name
        dropped_bases = tuple(
            base for base in owner.node.bases if _base_simple_name(base) == mixin_simple
        )
        if not dropped_bases:
            raise NeedsInput(
                f"`{owner.qualname}` does not directly list `{mixin_simple}` in its bases; "
                "collapse intermediate single-consumer mixins first.",
                NeededInput.SOURCE_CHANGE,
            )
        type_param_subs = _type_param_substitutions(mixin.node, owner.node, dropped_bases[0])

        owner_base_syms = _base_symbol_map(owner.facts.resolved_base_symbols, owner.node.bases)
        mixin_base_syms = _base_symbol_map(mixin.facts.resolved_base_symbols, mixin.node.bases)
        remaining_owner_syms = tuple(
            sym
            for idx, base in enumerate(owner.node.bases)
            if _base_simple_name(base) != mixin_simple
            and (sym := owner_base_syms.get(idx)) is not None
        )
        remaining_ancestors = _ancestor_closure_for_symbols(snapshot, remaining_owner_syms)

        existing_base_names = frozenset(_base_simple_name(base) for base in owner.node.bases)
        promoted_entries: list[tuple[str, str | None]] = []
        for idx, base in enumerate(mixin.node.bases):
            name = _base_simple_name(base)
            if _skip_promoted_base_name(name, existing_base_names):
                continue
            resolved_sym = mixin_base_syms.get(idx)
            if resolved_sym is not None and resolved_sym in remaining_ancestors:
                continue
            promoted_entries.append((ast.unparse(base), resolved_sym))

        rebuilt_bases: list[str] = []
        rebuilt_base_symbols: list[str] = []
        inserted_promoted = False
        for idx, base in enumerate(owner.node.bases):
            if _base_simple_name(base) == mixin_simple:
                if not inserted_promoted:
                    for src_text, sym in promoted_entries:
                        rebuilt_bases.append(src_text)
                        if sym is not None:
                            rebuilt_base_symbols.append(sym)
                    inserted_promoted = True
            else:
                rebuilt_bases.append(owner_header.item_source_in(owner_header.source, base))
                if (sym := owner_base_syms.get(idx)) is not None:
                    rebuilt_base_symbols.append(sym)
        new_base_items = tuple(rebuilt_bases)

        if not _c3_bases_are_consistent(snapshot, rebuilt_base_symbols):
            raise NeedsInput(
                f"collapsing `{mixin.qualname}` into `{owner.qualname}` produces an inconsistent "
                f"C3 MRO for bases ({', '.join(new_base_items)}).",
                NeededInput.PROOF,
            )

        transferred_decorator_lines = _reconcile_mixin_decorators(
            mixin,
            mixin_source,
            owner,
            owner_member_names,
        )

        owner_body_indent = " " * (owner.node.col_offset + 4)
        folded_lines = _apply_type_param_substitutions(
            _extract_mixin_member_lines(
                mixin.node,
                mixin_source,
                owner_member_names,
                owner_body_indent,
            ),
            type_param_subs,
        )

        rationale = self.rationale_text(
            f"Folds single-consumer mixin `{mixin.qualname}` back into its sole concrete "
            f"owner `{owner.qualname}` and deletes `{mixin.qualname}` (no pass-through facade)."
        )

        edits: list[NominalSourceEdit] = []
        owner_header_lines = owner_header.with_base_items(new_base_items)
        if transferred_decorator_lines:
            if owner.node.decorator_list:
                first_dec_line = owner.node.decorator_list[0].lineno
                owner_src_lines = owner_source.splitlines(keepends=True)
                edits.append(
                    SourceSpanEdit.from_replacement_lines(
                        file_path=owner.file_path,
                        start_line=first_dec_line,
                        end_line=first_dec_line,
                        replacement_lines=(
                            *transferred_decorator_lines,
                            owner_src_lines[first_dec_line - 1],
                        ),
                        rationale=rationale,
                    )
                )
            else:
                owner_header_lines = (*transferred_decorator_lines, *owner_header_lines)
        edits.extend(
            owner_header.source_edits(
                owner_header_lines,
                file_path=owner.file_path,
                rationale=rationale,
            )
        )

        if folded_lines:
            owner_src_lines = owner_source.splitlines(keepends=True)
            last_stmt = owner.node.body[-1]
            if len(owner.node.body) == 1 and isinstance(last_stmt, ast.Pass):
                edits.append(
                    SourceSpanEdit.from_replacement_lines(
                        file_path=owner.file_path,
                        start_line=last_stmt.lineno,
                        end_line=last_stmt.lineno,
                        replacement_lines=tuple(folded_lines),
                        rationale=rationale,
                    )
                )
            else:
                owner_end_line = owner.node.end_lineno or owner.node.lineno
                tail_line = owner_src_lines[owner_end_line - 1]
                if not tail_line.endswith("\n"):
                    tail_line = f"{tail_line}\n"
                edits.append(
                    SourceSpanEdit.from_replacement_lines(
                        file_path=owner.file_path,
                        start_line=owner_end_line,
                        end_line=owner_end_line,
                        replacement_lines=(tail_line, "\n", *folded_lines),
                        rationale=rationale,
                    )
                )

        del_start, del_end = _class_line_bounds(mixin.node)
        edits.append(
            SourceSpanEdit.from_replacement_lines(
                file_path=mixin.file_path,
                start_line=del_start,
                end_line=del_end,
                replacement_lines=(),
                rationale=rationale,
            )
        )

        parsed_by_path = {m.file_path: m for m in snapshot.parsed_modules}
        mixin_parsed = parsed_by_path[mixin.file_path]
        owner_parsed = parsed_by_path[owner.file_path]

        if owner.file_path != mixin.file_path:
            obsolete_edits = obsolete_import_edits(
                snapshot,
                owner.file_path,
                dropped_bases,
                rationale,
            )
            edits.extend(obsolete_edits)
            mixin_mod = _CollapseAstProbe().as_module(mixin_parsed.module)
            owner_mod = _CollapseAstProbe().as_module(owner_parsed.module)
            if mixin_mod is not None and owner_mod is not None:
                mixin_bindings = _TopLevelBindingsCollector(mixin_parsed.module_name)
                mixin_bindings.collect_module(mixin_parsed.module)
                owner_bindings = _TopLevelBindingsCollector(owner_parsed.module_name)
                owner_bindings.collect_module(owner_parsed.module)
                dropped_import_lines = frozenset(
                    ln
                    for imp in owner_bindings.import_nodes
                    if (imp_from := _CollapseAstProbe().as_import_from(imp)) is not None
                    and any(alias.name == mixin_simple for alias in imp_from.names)
                    for ln in range(imp_from.lineno, (imp_from.end_lineno or imp_from.lineno) + 1)
                )
                edits.extend(
                    _reconcile_cross_file_imports(
                        mixin_node=mixin.node,
                        mixin_module_name=mixin_parsed.module_name,
                        mixin_bindings=mixin_bindings,
                        owner_file_path=owner.file_path,
                        owner_module_name=owner_parsed.module_name,
                        owner_source=owner_source,
                        owner_tree=owner_mod,
                        owner_bindings=owner_bindings,
                        mixin_name=mixin_simple,
                        owner_name=owner.facts.simple_name,
                        dropped_import_lines=dropped_import_lines,
                        rationale=rationale,
                        include_decorators=bool(transferred_decorator_lines),
                    )
                )

        edits.extend(
            _rewrite_external_mixin_references(
                snapshot=snapshot,
                mixin_file_path=mixin.file_path,
                mixin_module_name=mixin_parsed.module_name,
                mixin_name=mixin_simple,
                mixin_node=mixin.node,
                owner_file_path=owner.file_path,
                owner_module_name=owner_parsed.module_name,
                owner_name=owner.facts.simple_name,
                owner_node=owner.node,
                rationale=rationale,
            )
        )
        return tuple(edits)


def evaluate_collapse_mixin_finding(
    synthesizer: FindingRecipeSynthesizer,
    finding: RefactorFinding,
    context: CodemodSelectorContext,
) -> FindingRecipeEvaluation:
    """Synthesize an executable collapse-mixin recipe for a P141 finding."""
    if len(finding.evidence) < 2:
        return synthesizer.rejected_evaluation(
            "a single-consumer mixin finding names the mixin and its sole concrete owner",
            (NeededInput.PROOF,),
        )
    snapshot = context.execution_snapshot()
    index = snapshot.overlap_class_index
    mixin_ev, owner_ev = finding.evidence[0], finding.evidence[1]
    mixin_sym = index.symbol_for(file_path=mixin_ev.file_path, qualname=mixin_ev.symbol)
    if mixin_sym is None or mixin_sym not in index.classes_by_symbol:
        return synthesizer.rejected_evaluation(
            f"`{mixin_ev.symbol}` is no longer present in the class index",
            (NeededInput.PROOF,),
        )
    mixin_cls = index.classes_by_symbol[mixin_sym]
    operation = CollapseSingleConsumerMixinOperation(
        target=source_rewrite_target(mixin_cls),
    )
    try:
        recipe = RefactorRecipe(
            recipe_id=f"{finding.stable_id}-{operation.operation_key()}",
            reason=(
                f"Folds single-consumer mixin `{mixin_ev.symbol}` back into its sole "
                f"concrete owner `{owner_ev.symbol}` and deletes `{mixin_ev.symbol}`."
            ),
        ).with_proved_operation(operation, context)
    except (NeedsInput, ValueError) as error:
        return synthesizer.stopped_evaluation(error)
    return synthesizer.executable_evaluation(recipe)


__all__ = (
    "CollapseSingleConsumerMixinOperation",
    "evaluate_collapse_mixin_finding",
)
