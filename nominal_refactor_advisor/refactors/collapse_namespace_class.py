"""Collapse stateless namespace-bag classes into module-level functions and constants.

Paper1 Theorem 4.6: a class with zero instance state, zero bases, and zero subclasses
that exists solely as a namespace bag for `@staticmethod`/`@classmethod`/stateless
methods and constants supplies no inheritance edge — every `Cls.fn(...)` / `Cls().fn(...)`
call site restates a module prefix outside the module namespace.

`CollapseNamespaceClassOperation` (`collapse-namespace-class`):
1. Proves the class is a top-level stateless namespace bag (zero bases, zero subclasses,
   zero custom metaclasses/keywords, zero non-dataclass decorators, zero instance state,
   zero dunders, `>= 1` method, zero `super()` calls, zero attribute mutations, and
   every `self`/`cls` reference strictly `recv.<own_member>`).
2. Proves every reference to the class across the scanned repository (and `--with`
   sibling repos) is strictly `Cls.<own_member>` or `Cls().<own_member>` (never passed
   as a value, stored as an instance, annotated as a type, or accessed dynamically).
3. Chooses collision-free top-level names (keeping member names when free across the
   defining and referencing modules, falling back to `<snake_class>_<member>` on
   collision), un-nests the class body to module level (stripping `@staticmethod` /
   `@classmethod` and leading `cls`/`self` parameters, unwrapping `ClassVar[T]`),
   rewrites all call sites, updates imports and `__all__`, prunes newly unused
   `dataclass`/`ClassVar` imports, and deletes the class with zero `TIME-3` shims.
"""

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
from nominal_refactor_advisor.codemod_payload import (
    OptionalStringPayloadValueCodec,
    codemod_payload_field,
)
from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_source_edits import NominalSourceEdit, SourceSpanEdit
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.refactors.class_overlap import OverlapClass
from nominal_refactor_advisor.refactors.collapse_mixin import (
    _CollapseAstProbe,
    _TopLevelBindingsCollector,
    _bindings_for_parsed_module,
    _class_line_bounds,
    _non_direct_import_refusal_reason,
    _string_import_refusal_reason,
)
from nominal_refactor_advisor.refactors.collapse_protocol import (
    _AllExportFinder,
    _import_from_remaining_line,
)
from nominal_refactor_advisor.refactors.horizontal_collapse import (
    _ModuleRefRewriteVisitor,
    _TextSpanEdit,
    _coalesce_line_span_edits,
    _import_from_matches_module,
)
from nominal_refactor_advisor.refactors.sibling_override_block import (
    MethodBindingKind,
    _DECORATOR_BINDINGS,
)
from nominal_refactor_advisor.registration_facets import _string_constant

_BUILTIN_NAMES: frozenset[str] = frozenset(dir(builtins))
_DISALLOWED_METHOD_DECORATORS: frozenset[str] = frozenset(
    {"property", "cached_property", "abstractmethod", "abstractclassmethod", "abstractstaticmethod"}
)
_PASSTHROUGH_METHOD_DECORATORS: frozenset[str] = frozenset({"cache", "lru_cache"})
_CAMEL_BOUNDARY_1 = re.compile(r"(.)([A-Z][a-z]+)")
_CAMEL_BOUNDARY_2 = re.compile(r"([a-z0-9])([A-Z])")
_TRAILING_COMMA_RE = re.compile(r"[ \t]*,[ \t]*")
_SOLO_POSONLY_SLASH_RE = re.compile(r"[ \t\r\n]*/[ \t]*(?:,[ \t]*)?\n?")


def _camel_to_snake(name: str) -> str:
    leading = "_" if name.startswith("_") else ""
    stripped = name.lstrip("_")
    step1 = _CAMEL_BOUNDARY_1.sub(r"\1_\2", stripped)
    snake = _CAMEL_BOUNDARY_2.sub(r"\1_\2", step1).lower()
    return f"{leading}{snake}" if leading else snake


def _prefixed_member_name(prefix: str, member_name: str) -> str:
    clean_prefix = prefix.strip("_")
    if member_name.startswith("_"):
        return f"_{clean_prefix}_{member_name.lstrip('_')}"
    return f"{clean_prefix}_{member_name}"


# ---------------------------------------------------------------------------
# Zero-type-check AST probe for stateless namespace-class inspection
# ---------------------------------------------------------------------------


class _NamespaceAstProbe(ast.NodeVisitor):
    """Single reusable AST probe for namespace-class syntax checks (zero type checks)."""

    def __init__(self) -> None:
        self._is_empty_seq = False
        self._is_store = False
        self._imp: ast.Import | None = None
        self._attr_pair: tuple[str, str] | None = None
        self._call_name = ""
        self._call_attr: tuple[str, str] | None = None
        self._dec_terminal = ""
        self._dec_dotted = ""
        self._is_classvar = False
        self._classvar_slice: ast.expr | None = None
        self._class_defs: dict[int, ast.ClassDef] = {}
        self._follow_call = False

    def is_empty_sequence(self, node: ast.AST) -> bool:
        self._is_empty_seq = False
        self.visit(node)
        return self._is_empty_seq

    def is_store_ctx(self, ctx: ast.expr_context) -> bool:
        self._is_store = False
        self.visit(ctx)
        return self._is_store

    def as_import(self, node: ast.AST) -> ast.Import | None:
        self._imp = None
        self.visit(node)
        return self._imp

    def simple_attr(self, node: ast.AST) -> tuple[str, str] | None:
        self._attr_pair = None
        self.visit(node)
        return self._attr_pair

    def zero_arg_call(self, node: ast.AST) -> tuple[str, tuple[str, str] | None]:
        self._call_name = ""
        self._call_attr = None
        self._follow_call = False
        self.visit(node)
        return self._call_name, self._call_attr

    def decorator_terminal(self, dec: ast.expr) -> tuple[str, str]:
        self._dec_terminal = ""
        self._dec_dotted = ""
        self._follow_call = True
        self.visit(dec)
        return self._dec_terminal, self._dec_dotted

    def classvar_info(self, ann: ast.expr) -> tuple[bool, ast.expr | None]:
        self._is_classvar = False
        self._classvar_slice = None
        self._follow_call = False
        self.visit(ann)
        return self._is_classvar, self._classvar_slice

    def top_level_class_defs(self, tree: ast.Module) -> dict[int, ast.ClassDef]:
        self._class_defs = {}
        for stmt in tree.body:
            self.visit(stmt)
        return dict(self._class_defs)

    def visit_Tuple(self, node: ast.Tuple) -> None:
        self._is_empty_seq = not node.elts

    def visit_List(self, node: ast.List) -> None:
        self._is_empty_seq = not node.elts

    def visit_Store(self, node: ast.Store) -> None:
        self._is_store = True

    def visit_Import(self, node: ast.Import) -> None:
        self._imp = node

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._class_defs[node.lineno] = node

    def visit_Name(self, node: ast.Name) -> None:
        self._dec_terminal = node.id
        self._dec_dotted = node.id
        self._is_classvar = node.id == "ClassVar"

    def visit_Attribute(self, node: ast.Attribute) -> None:
        base = _CollapseAstProbe().name_id(node.value)
        self._attr_pair = (base, node.attr) if base else None
        self._dec_terminal = node.attr
        self._dec_dotted = f"{base}.{node.attr}" if base else node.attr
        self._is_classvar = node.attr == "ClassVar"

    def visit_Subscript(self, node: ast.Subscript) -> None:
        term, _dotted = _NamespaceAstProbe().decorator_terminal(node.value)
        if term == "ClassVar":
            self._is_classvar = True
            self._classvar_slice = node.slice

    def visit_Call(self, node: ast.Call) -> None:
        if self._follow_call:
            self.visit(node.func)
            return
        if node.args or node.keywords:
            return
        callee = _CollapseAstProbe().name_id(node.func)
        if callee:
            self._call_name = callee
            return
        self._call_attr = _NamespaceAstProbe().simple_attr(node.func)

    def generic_visit(self, node: ast.AST) -> None:
        return


def top_level_class_defs_by_line(tree: ast.Module) -> dict[int, ast.ClassDef]:
    """Return `{lineno: ast.ClassDef}` for every top-level class in `tree`."""
    return _NamespaceAstProbe().top_level_class_defs(tree)


def _is_load_ctx(ctx: ast.expr_context) -> bool:
    return _CollapseAstProbe().is_load_ctx(ctx)


def _is_store_ctx(ctx: ast.expr_context) -> bool:
    return _NamespaceAstProbe().is_store_ctx(ctx)


def _decorator_terminal(dec: ast.expr) -> tuple[str, str]:
    return _NamespaceAstProbe().decorator_terminal(dec)


@dataclass(frozen=True, slots=True)
class NamespaceMemberSpec:
    """One stateless method or constant inside a namespace-bag class."""

    name: str
    stmt: ast.stmt
    receiver_param: str = ""
    strip_decorator_lines: tuple[int, ...] = ()
    func_node: ast.FunctionDef | ast.AsyncFunctionDef | None = None
    value_expr: ast.expr | None = None
    ann_node: ast.expr | None = None
    classvar_slice: ast.expr | None = None

    @classmethod
    def for_method(
        cls,
        node: ast.FunctionDef | ast.AsyncFunctionDef,
        *,
        receiver_param: str,
        strip_decorator_lines: tuple[int, ...],
    ) -> NamespaceMemberSpec:
        return cls(
            name=node.name,
            stmt=node,
            receiver_param=receiver_param,
            strip_decorator_lines=strip_decorator_lines,
            func_node=node,
        )

    @classmethod
    def for_constant(
        cls,
        name: str,
        stmt: ast.stmt,
        *,
        value_expr: ast.expr,
        ann_node: ast.expr | None = None,
        classvar_slice: ast.expr | None = None,
    ) -> NamespaceMemberSpec:
        return cls(
            name=name,
            stmt=stmt,
            value_expr=value_expr,
            ann_node=ann_node,
            classvar_slice=classvar_slice,
        )


@dataclass(frozen=True, slots=True)
class NamespaceClassInspection:
    """Result of stateless namespace-bag AST inspection on one `ast.ClassDef`."""

    ok: bool
    reason: str
    is_dataclass: bool
    members: tuple[NamespaceMemberSpec, ...]
    method_count: int
    constant_count: int


class _ClassBodyInspector(ast.NodeVisitor):
    """Inspect top-level statements inside a candidate namespace class body."""

    def __init__(self, *, is_dataclass: bool) -> None:
        self._is_dataclass = is_dataclass
        self.members: list[NamespaceMemberSpec] = []
        self.method_count = 0
        self.constant_count = 0
        self.refusal = ""
        self._seen_names: set[str] = set()
        self._current_lineno = 0

    def inspect_statement(self, stmt: ast.stmt) -> None:
        self._current_lineno = stmt.lineno
        self.visit(stmt)

    def _record_name(self, name: str) -> bool:
        if name in self._seen_names:
            self.refusal = f"declares `{name}` more than once"
            return False
        self._seen_names.add(name)
        return True

    def _visit_method(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        if node.name.startswith("__") and node.name.endswith("__"):
            self.refusal = f"declares dunder method `{node.name}`"
            return
        if not self._record_name(node.name):
            return
        method_binding = MethodBindingKind()
        strip_lines: list[int] = []
        for dec in node.decorator_list:
            term, _dotted = _decorator_terminal(dec)
            if term in _DISALLOWED_METHOD_DECORATORS:
                self.refusal = f"method `{node.name}` uses `@{term}`"
                return
            binding = _DECORATOR_BINDINGS.get(term)
            if binding is not None:
                method_binding = binding
                strip_lines.extend(range(dec.lineno, (dec.end_lineno or dec.lineno) + 1))
            elif term not in _PASSTHROUGH_METHOD_DECORATORS:
                self.refusal = f"method `{node.name}` uses unsupported decorator `@{term or '?'}`"
                return
        pos_names = tuple(arg.arg for arg in (*node.args.posonlyargs, *node.args.args))
        needs_receiver = bool(method_binding.receiver_from_params(("__recv__",)))
        if needs_receiver and not pos_names:
            self.refusal = f"method `{node.name}` has no leading receiver parameter"
            return
        receiver = method_binding.receiver_from_params(pos_names)
        self.method_count += 1
        self.members.append(
            NamespaceMemberSpec.for_method(
                node,
                receiver_param=receiver,
                strip_decorator_lines=tuple(strip_lines),
            )
        )

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_method(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_method(node)

    def visit_Expr(self, node: ast.Expr) -> None:
        if _string_constant(node.value) is None:
            self.refusal = f"executes non-docstring statement at line {node.lineno}"

    def visit_Pass(self, node: ast.Pass) -> None:
        return

    def visit_Assign(self, node: ast.Assign) -> None:
        if len(node.targets) != 1:
            self.refusal = f"multi-target assignment at line {node.lineno}"
            return
        target_name = _CollapseAstProbe().name_id(node.targets[0]) or ""
        if not target_name:
            self.refusal = f"non-simple assignment target at line {node.lineno}"
            return
        if target_name == "__slots__":
            if not _NamespaceAstProbe().is_empty_sequence(node.value):
                self.refusal = "declares non-empty `__slots__` (instance state)"
            return
        if target_name.startswith("__") and target_name.endswith("__"):
            self.refusal = f"declares dunder attribute `{target_name}`"
            return
        if not self._record_name(target_name):
            return
        self.constant_count += 1
        self.members.append(
            NamespaceMemberSpec.for_constant(
                target_name,
                node,
                value_expr=node.value,
            )
        )

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        target_name = _CollapseAstProbe().name_id(node.target) or ""
        if not target_name:
            self.refusal = f"non-simple annotated target at line {node.lineno}"
            return
        if target_name.startswith("__") and target_name.endswith("__"):
            self.refusal = f"declares dunder attribute `{target_name}`"
            return
        is_classvar, cv_slice = _NamespaceAstProbe().classvar_info(node.annotation)
        if self._is_dataclass and not is_classvar:
            self.refusal = f"declares dataclass instance field `{target_name}`"
            return
        val = node.value
        if not val:
            self.refusal = f"declares uninitialized attribute `{target_name}`"
            return
        if not self._record_name(target_name):
            return
        self.constant_count += 1
        self.members.append(
            NamespaceMemberSpec.for_constant(
                target_name,
                node,
                value_expr=val,
                ann_node=node.annotation,
                classvar_slice=cv_slice,
            )
        )

    def generic_visit(self, node: ast.AST) -> None:
        self.refusal = f"unsupported class-body statement at line {self._current_lineno}"


class _MethodBodySafetyAndRewriteProbe(ast.NodeVisitor):
    """Verify receiver usage (`self`/`cls`) and collect internal member rewrite spans."""

    def __init__(
        self,
        *,
        receiver_param: str,
        class_name: str,
        own_member_names: frozenset[str],
        name_map: Mapping[str, str],
    ) -> None:
        self._receiver = receiver_param
        self._class_name = class_name
        self._own = own_member_names
        self._name_map = name_map
        self.refusal = ""
        self.span_edits: list[_TextSpanEdit] = []
        self._nested_depth = 0

    def visit(self, node: ast.AST) -> None:
        if self.refusal:
            return
        super().visit(node)

    def _visit_nested_fn(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        if self._receiver:
            nested_params = {
                arg.arg
                for arg in (
                    *node.args.posonlyargs,
                    *node.args.args,
                    *node.args.kwonlyargs,
                    *((node.args.vararg,) if node.args.vararg else ()),
                    *((node.args.kwarg,) if node.args.kwarg else ()),
                )
            }
            if self._receiver in nested_params:
                self.refusal = f"nested function `{node.name}` rebinds `{self._receiver}`"
                return
        self._nested_depth += 1
        self.generic_visit(node)
        self._nested_depth -= 1

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_nested_fn(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_nested_fn(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._nested_depth += 1
        self.generic_visit(node)
        self._nested_depth -= 1

    def visit_Call(self, node: ast.Call) -> None:
        callee = _CollapseAstProbe().name_id(node.func)
        if callee == "super":
            self.refusal = f"calls `super()` at line {node.lineno}"
            return
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        base = _CollapseAstProbe().name_id(node.value) or ""
        if self._receiver and base == self._receiver:
            if not _is_load_ctx(node.ctx):
                self.refusal = f"mutates `{self._receiver}.{node.attr}` at line {node.lineno}"
                return
            if node.attr not in self._own:
                self.refusal = (
                    f"reads non-own attribute `{self._receiver}.{node.attr}` at line {node.lineno}"
                )
                return
            if node.end_lineno != node.lineno:
                self.refusal = f"multi-line `{self._receiver}.{node.attr}` span at line {node.lineno}"
                return
            self.span_edits.append(_TextSpanEdit.for_node(node, self._name_map[node.attr]))
            return
        if base == self._class_name:
            if not _is_load_ctx(node.ctx):
                self.refusal = f"mutates `{self._class_name}.{node.attr}` at line {node.lineno}"
                return
            if node.attr not in self._own:
                self.refusal = (
                    f"reads non-own attribute `{self._class_name}.{node.attr}` at line {node.lineno}"
                )
                return
            if node.end_lineno != node.lineno:
                self.refusal = f"multi-line `{self._class_name}.{node.attr}` span at line {node.lineno}"
                return
            self.span_edits.append(_TextSpanEdit.for_node(node, self._name_map[node.attr]))
            return
        callee_name, _callee_attr = _NamespaceAstProbe().zero_arg_call(node.value)
        if callee_name == self._class_name:
            if not _is_load_ctx(node.ctx):
                self.refusal = f"mutates `{self._class_name}().{node.attr}` at line {node.lineno}"
                return
            if node.attr not in self._own:
                self.refusal = (
                    f"reads non-own attribute `{self._class_name}().{node.attr}` at line {node.lineno}"
                )
                return
            if node.end_lineno != node.lineno:
                self.refusal = f"multi-line `{self._class_name}().{node.attr}` span at line {node.lineno}"
                return
            self.span_edits.append(_TextSpanEdit.for_node(node, self._name_map[node.attr]))
            return
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if self._receiver and node.id == self._receiver:
            self.refusal = f"uses `{self._receiver}` as a value at line {node.lineno}"
            return
        if node.id == self._class_name:
            self.refusal = f"uses `{self._class_name}` as a runtime value at line {node.lineno}"


class _ConstantRhsRewriteProbe(ast.NodeVisitor):
    """Rewrite `Cls.OTHER` or bare `OTHER` references inside a class constant RHS."""

    def __init__(
        self,
        *,
        class_name: str,
        own_member_names: frozenset[str],
        name_map: Mapping[str, str],
    ) -> None:
        self._class_name = class_name
        self._own = own_member_names
        self._name_map = name_map
        self.refusal = ""
        self.span_edits: list[_TextSpanEdit] = []

    def visit(self, node: ast.AST) -> None:
        if self.refusal:
            return
        super().visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        base = _CollapseAstProbe().name_id(node.value) or ""
        if base == self._class_name:
            if node.attr not in self._own or not _is_load_ctx(node.ctx):
                self.refusal = f"unsupported `{self._class_name}.{node.attr}` in constant at line {node.lineno}"
                return
            if node.end_lineno != node.lineno:
                self.refusal = f"multi-line `{self._class_name}.{node.attr}` at line {node.lineno}"
                return
            self.span_edits.append(_TextSpanEdit.for_node(node, self._name_map[node.attr]))
            return
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if node.id == self._class_name:
            self.refusal = f"uses `{self._class_name}` as a value in constant at line {node.lineno}"
            return
        if node.id in self._own and self._name_map[node.id] != node.id:
            self.span_edits.append(_TextSpanEdit.for_node(node, self._name_map[node.id]))


def _visit_method_parts(
    probe: _MethodBodySafetyAndRewriteProbe,
    fn_node: ast.FunctionDef | ast.AsyncFunctionDef,
    strip_lines: frozenset[int],
    *,
    class_name: str,
    own_member_names: frozenset[str],
    name_map: Mapping[str, str],
) -> None:
    """Visit non-stripped decorators, defaults (class scope), annotations, and body."""
    for dec in fn_node.decorator_list:
        if dec.lineno not in strip_lines:
            probe.visit(dec)
    all_args = (
        *fn_node.args.posonlyargs,
        *fn_node.args.args,
        *fn_node.args.kwonlyargs,
        *((fn_node.args.vararg,) if fn_node.args.vararg else ()),
        *((fn_node.args.kwarg,) if fn_node.args.kwarg else ()),
    )
    for arg in all_args:
        ann = arg.annotation
        if ann:
            probe.visit(ann)
    ret = fn_node.returns
    if ret:
        probe.visit(ret)
    # Method defaults evaluate in class-body scope (so bare own-member names resolve to the class).
    rhs_probe = _ConstantRhsRewriteProbe(
        class_name=class_name,
        own_member_names=own_member_names,
        name_map=name_map,
    )
    for default in fn_node.args.defaults:
        rhs_probe.visit(default)
    for kw_def in fn_node.args.kw_defaults:
        if kw_def:
            rhs_probe.visit(kw_def)
    if rhs_probe.refusal:
        probe.refusal = rhs_probe.refusal
        return
    probe.span_edits.extend(rhs_probe.span_edits)
    for item in fn_node.body:
        probe.visit(item)


def inspect_namespace_class_node(cls_node: ast.ClassDef) -> NamespaceClassInspection:
    """Fast pure-AST check: is `cls_node` a stateless namespace-bag class?"""
    if cls_node.keywords:
        return NamespaceClassInspection(False, "has class keywords/metaclass", False, (), 0, 0)
    if cls_node.bases:
        if len(cls_node.bases) != 1:
            return NamespaceClassInspection(False, "inherits base classes", False, (), 0, 0)
        base_id = _CollapseAstProbe().name_id(cls_node.bases[0]) or ""
        if base_id != "object":
            return NamespaceClassInspection(False, "inherits non-object base class", False, (), 0, 0)

    is_dataclass = False
    for dec in cls_node.decorator_list:
        term, dotted = _decorator_terminal(dec)
        if term == "dataclass" and dotted in {"dataclass", "dataclasses.dataclass"}:
            is_dataclass = True
        else:
            return NamespaceClassInspection(
                False, f"has non-dataclass decorator `@{dotted or '?'}`", False, (), 0, 0
            )

    inspector = _ClassBodyInspector(is_dataclass=is_dataclass)
    for stmt in cls_node.body:
        inspector.inspect_statement(stmt)
        if inspector.refusal:
            return NamespaceClassInspection(False, inspector.refusal, is_dataclass, (), 0, 0)

    if inspector.method_count == 0:
        return NamespaceClassInspection(
            False, "declares 0 methods (pure constant container)", is_dataclass, (), 0, 0
        )

    own_names = frozenset(m.name for m in inspector.members)
    identity_map = {name: name for name in own_names}
    for member in inspector.members:
        fn_node = member.func_node
        if fn_node is not None:
            probe = _MethodBodySafetyAndRewriteProbe(
                receiver_param=member.receiver_param,
                class_name=cls_node.name,
                own_member_names=own_names,
                name_map=identity_map,
            )
            _visit_method_parts(
                probe,
                fn_node,
                frozenset(member.strip_decorator_lines),
                class_name=cls_node.name,
                own_member_names=own_names,
                name_map=identity_map,
            )
            if probe.refusal:
                return NamespaceClassInspection(
                    False,
                    f"in `{member.name}`: {probe.refusal}",
                    is_dataclass,
                    (),
                    0,
                    0,
                )
        else:
            value_expr = member.value_expr
            if value_expr is not None:
                rhs_probe = _ConstantRhsRewriteProbe(
                    class_name=cls_node.name,
                    own_member_names=own_names,
                    name_map=identity_map,
                )
                rhs_probe.visit(value_expr)
                if rhs_probe.refusal:
                    return NamespaceClassInspection(
                        False,
                        f"in `{member.name}`: {rhs_probe.refusal}",
                        is_dataclass,
                        (),
                        0,
                        0,
                    )
    return NamespaceClassInspection(
        True,
        "",
        is_dataclass,
        tuple(inspector.members),
        inspector.method_count,
        inspector.constant_count,
    )


# ---------------------------------------------------------------------------
# Cross-module reference inspection and scope-collision checks
# ---------------------------------------------------------------------------


class _ModuleNameInventoryCollector(ast.NodeVisitor):
    """Collect all identifier names bound or referenced in a module (outside excluded subtrees)."""

    def __init__(self, excluded_node_ids: frozenset[int]) -> None:
        self._excluded = excluded_node_ids
        self.names: set[str] = set()

    def visit(self, node: ast.AST) -> None:
        if id(node) in self._excluded:
            return
        super().visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        self.names.add(node.id)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self.names.add(node.name)
        for arg in (
            *node.args.posonlyargs,
            *node.args.args,
            *node.args.kwonlyargs,
            *((node.args.vararg,) if node.args.vararg else ()),
            *((node.args.kwarg,) if node.args.kwarg else ()),
        ):
            self.names.add(arg.arg)
        self.generic_visit(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self.names.add(node.name)
        for arg in (
            *node.args.posonlyargs,
            *node.args.args,
            *node.args.kwonlyargs,
            *((node.args.vararg,) if node.args.vararg else ()),
            *((node.args.kwarg,) if node.args.kwarg else ()),
        ):
            self.names.add(arg.arg)
        self.generic_visit(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self.names.add(node.name)
        self.generic_visit(node)

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            self.names.add(alias.asname or alias.name.split(".", 1)[0])

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        for alias in node.names:
            self.names.add(alias.asname or alias.name)


class _NamespaceExternalRefCollector(_ModuleRefRewriteVisitor):
    """Validate and collect every `Cls.<m>`, `Cls().<m>`, `mod.Cls.<m>`, `mod.Cls().<m>` reference."""

    def __init__(
        self,
        *,
        local_class_names: frozenset[str],
        module_aliases: frozenset[str],
        class_name: str,
        own_member_names: frozenset[str],
        name_map: Mapping[str, str],
        excluded_node_ids: frozenset[int],
        source: str,
    ) -> None:
        super().__init__(excluded_node_ids, source)
        self._local_names = local_class_names
        self._mod_aliases = module_aliases
        self._class_name = class_name
        self._own = own_member_names
        self._name_map = name_map
        self.used_members: set[str] = set()
        self.used_via_local: set[str] = set()

    def visit_Attribute(self, node: ast.Attribute) -> None:
        # Form 1: Cls.<member> or Alias.<member>
        base_id = _CollapseAstProbe().name_id(node.value) or ""
        if base_id in self._local_names:
            if not _is_load_ctx(node.ctx):
                self.unsafe_reason = f"mutates `{base_id}.{node.attr}` at line {node.lineno}"
                return
            if node.attr not in self._own:
                self.unsafe_reason = (
                    f"accesses non-member `{base_id}.{node.attr}` at line {node.lineno}"
                )
                return
            if node.end_lineno != node.lineno:
                self.unsafe_reason = f"multi-line `{base_id}.{node.attr}` at line {node.lineno}"
                return
            self.used_members.add(node.attr)
            self.used_via_local.add(node.attr)
            self.span_edits.append(_TextSpanEdit.for_node(node, self._name_map[node.attr]))
            return

        # Form 2: Cls().<member> or Alias().<member> or mod.Cls().<member>
        callee_name, callee_attr = _NamespaceAstProbe().zero_arg_call(node.value)
        if callee_name in self._local_names:
            if not _is_load_ctx(node.ctx):
                self.unsafe_reason = f"mutates `{callee_name}().{node.attr}` at line {node.lineno}"
                return
            if node.attr not in self._own:
                self.unsafe_reason = (
                    f"accesses non-member `{callee_name}().{node.attr}` at line {node.lineno}"
                )
                return
            if node.end_lineno != node.lineno:
                self.unsafe_reason = f"multi-line `{callee_name}().{node.attr}` at line {node.lineno}"
                return
            self.used_members.add(node.attr)
            self.used_via_local.add(node.attr)
            self.span_edits.append(_TextSpanEdit.for_node(node, self._name_map[node.attr]))
            return
        if callee_attr:
            mod_name, attr_cls = callee_attr
            if mod_name in self._mod_aliases and attr_cls == self._class_name:
                if not _is_load_ctx(node.ctx) or node.attr not in self._own:
                    self.unsafe_reason = (
                        f"unsafe `{mod_name}.{attr_cls}().{node.attr}` at line {node.lineno}"
                    )
                    return
                if node.end_lineno != node.lineno:
                    self.unsafe_reason = f"multi-line `{mod_name}.{attr_cls}().{node.attr}` at line {node.lineno}"
                    return
                self.used_members.add(node.attr)
                self.span_edits.append(
                    _TextSpanEdit.for_node(node, f"{mod_name}.{self._name_map[node.attr]}")
                )
                return

        # Form 3: mod.Cls.<member>
        pair = _NamespaceAstProbe().simple_attr(node.value)
        if pair:
            mod_name, attr_cls = pair
            if mod_name in self._mod_aliases and attr_cls == self._class_name:
                if not _is_load_ctx(node.ctx) or node.attr not in self._own:
                    self.unsafe_reason = (
                        f"unsafe `{mod_name}.{attr_cls}.{node.attr}` at line {node.lineno}"
                    )
                    return
                if node.end_lineno != node.lineno:
                    self.unsafe_reason = f"multi-line `{mod_name}.{attr_cls}.{node.attr}` at line {node.lineno}"
                    return
                self.used_members.add(node.attr)
                self.span_edits.append(
                    _TextSpanEdit.for_node(node, f"{mod_name}.{self._name_map[node.attr]}")
                )
                return

        # Form 4: bare `mod.Cls` (not followed by `.<member>`)
        if base_id in self._mod_aliases and node.attr == self._class_name:
            self.unsafe_reason = (
                f"uses `{base_id}.{self._class_name}` as a runtime/type value at line {node.lineno}"
            )
            return

        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if node.id in self._local_names:
            self.unsafe_reason = (
                f"uses `{node.id}` as a runtime/type value or standalone instantiation at line {node.lineno}"
            )

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        self._check_string_annotation(node.annotation)
        self.generic_visit(node)

    def visit_arg(self, node: ast.arg) -> None:
        ann = node.annotation
        if ann:
            self._check_string_annotation(ann)
        self.generic_visit(node)

    def _check_string_annotation(self, ann: ast.expr) -> None:
        probe = _StringAnnotationRefProbe(self._local_names)
        probe.visit(ann)
        if probe.hit:
            self.unsafe_reason = (
                f"references `{probe.hit}` inside string annotation at line {ann.lineno}"
            )


class _MethodLocalNamesCollector(ast.NodeVisitor):
    """Collect parameter and locally bound names inside namespace methods to prevent shadowing."""

    def __init__(self, receiver_param: str) -> None:
        self._receiver = receiver_param
        self.names: set[str] = set()

    def _collect_args(self, args: ast.arguments, *, skip_receiver: bool) -> None:
        all_args = (
            *args.posonlyargs,
            *args.args,
            *args.kwonlyargs,
            *((args.vararg,) if args.vararg else ()),
            *((args.kwarg,) if args.kwarg else ()),
        )
        for idx, arg in enumerate(all_args):
            if skip_receiver and idx == 0:
                if arg.arg == self._receiver:
                    continue
            self.names.add(arg.arg)

    def collect_method(self, fn_node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        self._collect_args(fn_node.args, skip_receiver=bool(self._receiver))
        for item in fn_node.body:
            self.visit(item)

    def visit_Name(self, node: ast.Name) -> None:
        if _is_store_ctx(node.ctx):
            self.names.add(node.id)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self.names.add(node.name)
        self._collect_args(node.args, skip_receiver=False)
        self.generic_visit(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self.names.add(node.name)
        self._collect_args(node.args, skip_receiver=False)
        self.generic_visit(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self.names.add(node.name)
        self.generic_visit(node)

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
        if node.name:
            self.names.add(node.name)
        self.generic_visit(node)


class _StringAnnotationRefProbe(ast.NodeVisitor):
    """Detect stringized type annotations mentioning a collapsed class name."""

    def __init__(self, target_names: frozenset[str]) -> None:
        self._targets = target_names
        self.hit = ""

    def visit_Constant(self, node: ast.Constant) -> None:
        text = _string_constant(node)
        if text is None:
            return
        for name in self._targets:
            if re.search(rf"\b{re.escape(name)}\b", text):
                self.hit = name
                return


# ---------------------------------------------------------------------------
# Un-nesting source renderer
# ---------------------------------------------------------------------------


def _line_offset_table(lines: Sequence[str]) -> list[int]:
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line))
    return offsets


def _char_offset(offsets: Sequence[int], lineno: int, col: int) -> int:
    return offsets[lineno - 1] + col


def _receiver_removal_span(
    fn_node: ast.FunctionDef | ast.AsyncFunctionDef,
    line_offsets: Sequence[int],
    member_start_offset: int,
    raw_member_text: str,
) -> tuple[int, int]:
    """Return `(rel_start, rel_end)` to delete leading `self`/`cls` (and solo `, /`) in `raw_member_text`."""
    posonly = fn_node.args.posonlyargs
    pos = (*posonly, *fn_node.args.args)
    first_arg = pos[0]
    end_lineno = first_arg.end_lineno
    end_col = first_arg.end_col_offset
    if end_lineno is None or end_col is None:
        raise NeedsInput(
            f"cannot locate parameter span for `{fn_node.name}` receiver `{first_arg.arg}`",
            NeededInput.PROOF,
        )
    abs_start = _char_offset(line_offsets, first_arg.lineno, first_arg.col_offset)
    abs_end = _char_offset(line_offsets, end_lineno, end_col)
    rel_start = abs_start - member_start_offset
    rel_end = abs_end - member_start_offset

    # Advance past optional trailing comma & horizontal whitespace
    cursor = rel_end
    comma_match = _TRAILING_COMMA_RE.match(raw_member_text, cursor)
    if comma_match is not None:
        cursor = comma_match.end()
        # If parameter sat on its own line in a multi-line signature, eat its whole line
        line_before_start = raw_member_text.rfind("\n", 0, rel_start)
        if line_before_start != -1 and not raw_member_text[line_before_start + 1 : rel_start].strip():
            if raw_member_text.startswith("\n", cursor):
                rel_start = line_before_start + 1
                cursor += 1
    # If `first_arg` was the ONLY posonlyarg, also remove the following `/` (and optional `,`)
    if len(posonly) == 1:
        slash_match = _SOLO_POSONLY_SLASH_RE.match(raw_member_text, cursor)
        if slash_match is not None:
            cursor = slash_match.end()

    return rel_start, cursor


def _render_unnested_member(
    *,
    member: NamespaceMemberSpec,
    new_name: str,
    class_name: str,
    own_member_names: frozenset[str],
    name_map: Mapping[str, str],
    src_lines: Sequence[str],
    line_offsets: Sequence[int],
    full_source: str,
) -> str:
    """Render one un-nested top-level function or constant with internal rewrites applied."""
    stmt = member.stmt
    start_line = statement_start_line(stmt)
    end_line = stmt.end_lineno or start_line
    strip_set = frozenset(member.strip_decorator_lines)

    # 1. Collect per-line span edits inside this member statement
    span_edits: list[_TextSpanEdit] = []
    fn_node = member.func_node
    if fn_node is not None:
        probe = _MethodBodySafetyAndRewriteProbe(
            receiver_param=member.receiver_param,
            class_name=class_name,
            own_member_names=own_member_names,
            name_map=name_map,
        )
        _visit_method_parts(
            probe,
            fn_node,
            strip_set,
            class_name=class_name,
            own_member_names=own_member_names,
            name_map=name_map,
        )
        if probe.refusal:
            raise NeedsInput(f"cannot un-nest `{member.name}`: {probe.refusal}", NeededInput.PROOF)
        span_edits.extend(probe.span_edits)
    else:
        rhs_val = member.value_expr
        if rhs_val is not None:
            rhs_probe = _ConstantRhsRewriteProbe(
                class_name=class_name,
                own_member_names=own_member_names,
                name_map=name_map,
            )
            rhs_probe.visit(rhs_val)
            if rhs_probe.refusal:
                raise NeedsInput(
                    f"cannot un-nest constant `{member.name}`: {rhs_probe.refusal}",
                    NeededInput.PROOF,
                )
            span_edits.extend(rhs_probe.span_edits)
        # Unwrap `ClassVar[T]` -> `T` when present on AnnAssign
        cv_slice = member.classvar_slice
        ann = member.ann_node
        if cv_slice is not None and ann is not None:
            end_col = ann.end_col_offset
            if ann.end_lineno == ann.lineno and end_col:
                slice_src = ast.get_source_segment(full_source, cv_slice)
                if slice_src:
                    span_edits.append(_TextSpanEdit.for_node(ann, slice_src))

    # 2. Apply single-line span edits (and receiver removal in one unified offset pass for methods)
    by_line: dict[int, list[_TextSpanEdit]] = defaultdict(list)
    for edit in span_edits:
        by_line[edit.lineno].append(edit)

    if fn_node is not None and member.receiver_param:
        def_line = fn_node.lineno
        prefix_lines: list[str] = []
        for ln in range(start_line, def_line):
            if ln in strip_set:
                continue
            text = src_lines[ln - 1]
            if ln in by_line:
                ordered = sorted(
                    by_line[ln],
                    key=lambda item: (item.col_offset, item.end_col_offset),
                    reverse=True,
                )
                for item in ordered:
                    text = f"{text[:item.col_offset]}{item.replacement}{text[item.end_col_offset:]}"
            prefix_lines.append(text)
        def_block = "".join(src_lines[def_line - 1 : end_line])
        def_block_start_offset = line_offsets[def_line - 1]
        char_edits: list[tuple[int, int, str]] = []
        recv_start, recv_end = _receiver_removal_span(
            fn_node, line_offsets, def_block_start_offset, def_block
        )
        char_edits.append((recv_start, recv_end, ""))
        for edit in span_edits:
            if def_line <= edit.lineno <= end_line:
                rel_s = _char_offset(line_offsets, edit.lineno, edit.col_offset) - def_block_start_offset
                rel_e = _char_offset(line_offsets, edit.lineno, edit.end_col_offset) - def_block_start_offset
                char_edits.append((rel_s, rel_e, edit.replacement))
        for rel_s, rel_e, repl in sorted(char_edits, key=lambda item: (item[0], item[1]), reverse=True):
            def_block = f"{def_block[:rel_s]}{repl}{def_block[rel_e:]}"
        raw_block = "".join(prefix_lines) + def_block
    else:
        rendered_lines: list[str] = []
        for ln in range(start_line, end_line + 1):
            if ln in strip_set:
                continue
            text = src_lines[ln - 1]
            if ln in by_line:
                ordered = sorted(
                    by_line[ln],
                    key=lambda item: (item.col_offset, item.end_col_offset),
                    reverse=True,
                )
                for item in ordered:
                    text = f"{text[:item.col_offset]}{item.replacement}{text[item.end_col_offset:]}"
            rendered_lines.append(text)
        raw_block = "".join(rendered_lines)

    dedented = textwrap.dedent(raw_block)

    # 4. Rename declaration header if `new_name != member.name`
    if new_name != member.name:
        if fn_node is not None:
            dedented = re.sub(
                rf"^((?:async\s+)?def\s+){re.escape(member.name)}(\s*\()",
                rf"\g<1>{new_name}\g<2>",
                dedented,
                count=1,
                flags=re.MULTILINE,
            )
        else:
            dedented = re.sub(
                rf"^({re.escape(member.name)})(\s*[:=])",
                rf"{new_name}\g<2>",
                dedented,
                count=1,
                flags=re.MULTILINE,
            )

    if dedented and not dedented.endswith("\n"):
        dedented += "\n"
    return dedented


def _rewrite_import_from_replacing_class(
    imp_from: ast.ImportFrom,
    *,
    class_name: str,
    replacement_names: Sequence[str],
) -> str:
    """Replace `class_name` (and any alias) in `imp_from` with `replacement_names` (or `''`)."""
    remaining_aliases: list[str] = []
    existing_local: set[str] = set()
    for alias in imp_from.names:
        if alias.name == class_name:
            continue
        rendered = f"{alias.name} as {alias.asname}" if alias.asname else alias.name
        remaining_aliases.append(rendered)
        existing_local.add(alias.asname or alias.name)
    for name in sorted(dict.fromkeys(replacement_names)):
        if name not in existing_local:
            remaining_aliases.append(name)
            existing_local.add(name)
    if not remaining_aliases:
        return ""
    dots = "." * imp_from.level
    mod_part = f"{dots}{imp_from.module or ''}"
    joined = ", ".join(remaining_aliases)
    single = f"from {mod_part} import {joined}\n"
    if len(single) <= 98:
        return single
    body = "".join(f"    {item},\n" for item in remaining_aliases)
    return f"from {mod_part} import (\n{body})\n"


def _module_uses_name_outside_lines(
    tree: ast.Module,
    name: str,
    skip_lines: frozenset[int],
) -> bool:
    """True if `name` is referenced anywhere in `tree` outside imports and `skip_lines`."""

    class _Probe(ast.NodeVisitor):
        def __init__(self) -> None:
            self.found = False

        def visit(self, node: ast.AST) -> None:
            if self.found:
                return
            super().visit(node)

        def visit_Import(self, node: ast.Import) -> None:
            return

        def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
            return

        def visit_Name(self, node: ast.Name) -> None:
            if node.lineno in skip_lines:
                return
            if node.id == name:
                self.found = True

    probe = _Probe()
    probe.visit(tree)
    return probe.found


@dataclass(frozen=True, slots=True)
class ModuleNamespaceBindings:
    """How one non-defining module imports and binds a candidate namespace class."""

    local_names: frozenset[str]
    module_aliases: frozenset[str]
    matching_imports: tuple[ast.ImportFrom, ...]
    refusal: str = ""


def collect_module_namespace_class_bindings(
    tree: ast.Module,
    *,
    module_name: str,
    file_path: str,
    source_module: str,
    class_name: str,
) -> ModuleNamespaceBindings:
    """Inspect how `tree` imports `class_name` from `source_module` (shared by codemod and leverage)."""
    bindings = _bindings_for_parsed_module(tree, module_name, file_path)
    bindings.collect_module(tree)
    top_ids = frozenset(id(imp) for imp in bindings.import_nodes)
    local_names: set[str] = set()
    mod_aliases: set[str] = set()
    matching_imports: list[ast.ImportFrom] = []

    for imp in bindings.import_nodes:
        imp_from = _CollapseAstProbe().as_import_from(imp)
        if imp_from is not None:
            if _import_from_matches_module(bindings, imp_from, source_module):
                for alias in imp_from.names:
                    if alias.name.startswith("*"):
                        return ModuleNamespaceBindings(
                            frozenset(),
                            frozenset(),
                            (),
                            f"wildcard import from `{source_module}` in `{file_path}`",
                        )
                    if alias.name == class_name:
                        local_names.add(alias.asname or alias.name)
                        matching_imports.append(imp_from)
            continue
        imp_plain = _NamespaceAstProbe().as_import(imp)
        if imp_plain is not None:
            for alias in imp_plain.names:
                if alias.name == source_module or alias.name.endswith(f".{source_module}"):
                    if alias.asname:
                        mod_aliases.add(alias.asname)
                    elif "." not in alias.name:
                        mod_aliases.add(alias.name)
                    else:
                        return ModuleNamespaceBindings(
                            frozenset(),
                            frozenset(),
                            (),
                            f"dotted module import `import {alias.name}` in `{file_path}` "
                            f"cannot be safely rewritten for `{class_name}`",
                        )

    # Reject local (non-top-level) `from <source_module> import <class_name>` inside functions/classes
    for node in ast.walk(tree):
        imp_from = _CollapseAstProbe().as_import_from(node)
        if imp_from is None or id(imp_from) in top_ids:
            continue
        if _import_from_matches_module(bindings, imp_from, source_module):
            if any(alias.name == class_name or alias.name.startswith("*") for alias in imp_from.names):
                return ModuleNamespaceBindings(
                    frozenset(),
                    frozenset(),
                    (),
                    f"local import of `{class_name}` from `{source_module}` at `{file_path}:{imp_from.lineno}`",
                )

    # Reject caller modules that publicly re-export `class_name` via `__all__`
    if local_names:
        caller_all = _AllExportFinder()
        for top_stmt in tree.body:
            caller_all.visit(top_stmt)
        reexported = sorted(local_names & frozenset(caller_all.all_names))
        if reexported:
            return ModuleNamespaceBindings(
                frozenset(),
                frozenset(),
                (),
                f"caller `{file_path}` re-exports `{reexported[0]}` in `__all__`",
            )

    return ModuleNamespaceBindings(
        frozenset(local_names),
        frozenset(mod_aliases),
        tuple(matching_imports),
    )


# ---------------------------------------------------------------------------
# Operation: CollapseNamespaceClassOperation (`collapse-namespace-class`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, kw_only=True)
class CollapseNamespaceClassOperation(RepositorySourceReprovedOperation):
    """Collapse a stateless namespace-bag class into module-level functions and constants."""

    prefix: str | None = codemod_payload_field(
        OptionalStringPayloadValueCodec(),
        default=None,
    )

    def source_edits_from_snapshot(
        self,
        snapshot: CodemodSourceSnapshot,
    ) -> tuple[NominalSourceEdit, ...]:
        source_path = self.required_source_path(snapshot, self.operation_key())
        qualname = self.target.qualname
        if not qualname or "." in qualname:
            raise NeedsInput(
                "collapse-namespace-class requires a top-level class name",
                NeededInput.OPERATION,
            )

        cls_obj = OverlapClass.require(snapshot, self.target)
        cls_node = cls_obj.node
        parsed_source = snapshot.parsed_module_for_source_path(source_path)
        source_module = parsed_source.module_name

        # 1. Must have zero subclasses anywhere in scanned snapshot (incl. --with)
        class_index = snapshot.compact_class_index
        descendants = class_index.descendant_symbols(cls_obj.facts.symbol)
        if descendants:
            sample = ", ".join(sorted(descendants)[:3])
            raise NeedsInput(
                f"`{qualname}` has {len(descendants)} subclass(es) ({sample}); not a namespace bag.",
                NeededInput.PROOF,
            )

        # 2. Pure-AST stateless namespace inspection
        inspection = inspect_namespace_class_node(cls_node)
        if not inspection.ok:
            raise NeedsInput(
                f"`{qualname}` is not a stateless namespace class: {inspection.reason}.",
                NeededInput.PROOF,
            )

        # 3. Guard against non-direct / string imports across snapshot
        non_direct = _non_direct_import_refusal_reason(
            snapshot,
            {source_module: frozenset({qualname})},
            {qualname: source_path},
        )
        if non_direct:
            raise NeedsInput(non_direct, NeededInput.PROOF)
        string_imp = _string_import_refusal_reason(snapshot, source_module, qualname)
        if string_imp:
            raise NeedsInput(string_imp, NeededInput.PROOF)

        own_names = frozenset(m.name for m in inspection.members)
        cls_start_line, cls_end_line = _class_line_bounds(cls_node)

        # 4. Identify every module in snapshot that references `qualname` (local or imported)
        source_leaf = source_module.rsplit(".", 1)[-1]
        referencing_modules: list[
            tuple[ParsedModule, frozenset[str], frozenset[str], tuple[ast.ImportFrom, ...]]
        ] = []
        for mod in snapshot.parsed_modules:
            if mod.file_path == source_path:
                referencing_modules.append((mod, frozenset({qualname}), frozenset(), ()))
                continue
            src = mod.source
            if qualname not in src and source_leaf not in src:
                if "import *" not in src:
                    continue
            mod_bindings = collect_module_namespace_class_bindings(
                mod.module,
                module_name=mod.module_name,
                file_path=mod.file_path,
                source_module=source_module,
                class_name=qualname,
            )
            if mod_bindings.refusal:
                raise NeedsInput(f"{mod_bindings.refusal}.", NeededInput.PROOF)
            if mod_bindings.local_names or mod_bindings.module_aliases:
                referencing_modules.append(
                    (
                        mod,
                        mod_bindings.local_names,
                        mod_bindings.module_aliases,
                        mod_bindings.matching_imports,
                    )
                )

        # 5. Pre-validate every reference across all referencing modules & collect blocked names
        blocked_names: set[str] = set(_BUILTIN_NAMES)
        source_inventory = _ModuleNameInventoryCollector(frozenset({id(cls_node)}))
        source_inventory.visit(parsed_source.module)
        blocked_names.update(source_inventory.names - {qualname})
        for member in inspection.members:
            func_node = member.func_node
            if func_node is not None:
                local_collector = _MethodLocalNamesCollector(member.receiver_param)
                local_collector.collect_method(func_node)
                blocked_names.update(local_collector.names)

        identity_map = {name: name for name in own_names}
        caller_used_members: dict[str, set[str]] = {}
        for mod, local_set, mod_alias_set, _imps in referencing_modules:
            excluded = frozenset({id(cls_node)}) if mod.file_path == source_path else frozenset()
            probe = _NamespaceExternalRefCollector(
                local_class_names=local_set,
                module_aliases=mod_alias_set,
                class_name=qualname,
                own_member_names=own_names,
                name_map=identity_map,
                excluded_node_ids=excluded,
                source=mod.source,
            )
            probe.visit(mod.module)
            if probe.unsafe_reason:
                raise NeedsInput(
                    f"cannot collapse `{qualname}`: `{mod.file_path}` {probe.unsafe_reason}.",
                    NeededInput.PROOF,
                )
            caller_used_members[mod.file_path] = probe.used_via_local
            if mod.file_path != source_path and probe.used_via_local:
                inv = _ModuleNameInventoryCollector(frozenset())
                inv.visit(mod.module)
                blocked_names.update(inv.names - local_set)

        # 6. Pick collision-free target names for every un-nested member
        auto_prefix = (self.prefix or _camel_to_snake(qualname)).strip("_")
        name_map: dict[str, str] = {}
        assigned_targets: set[str] = set()
        for member in inspection.members:
            if self.prefix:
                candidate = _prefixed_member_name(auto_prefix, member.name)
            elif member.name not in blocked_names and member.name not in assigned_targets:
                candidate = member.name
            else:
                candidate = _prefixed_member_name(auto_prefix, member.name)
            if candidate in blocked_names or candidate in assigned_targets:
                raise NeedsInput(
                    f"cannot collapse `{qualname}`: target top-level name `{candidate}` "
                    f"collides with an existing binding.",
                    NeededInput.PROOF,
                )
            name_map[member.name] = candidate
            assigned_targets.add(candidate)

        # 7. Render un-nested members in defining module and syntax-verify
        src_text = parsed_source.source
        src_lines = src_text.splitlines(keepends=True)
        line_offsets = _line_offset_table(src_lines)
        rendered_blocks: list[str] = []
        for member in inspection.members:
            block = _render_unnested_member(
                member=member,
                new_name=name_map[member.name],
                class_name=qualname,
                own_member_names=own_names,
                name_map=name_map,
                src_lines=src_lines,
                line_offsets=line_offsets,
                full_source=src_text,
            )
            try:
                ast.parse(block)
            except SyntaxError as exc:
                raise NeedsInput(
                    f"un-nested `{member.name}` failed syntax check: {exc}",
                    NeededInput.PROOF,
                ) from exc
            rendered_blocks.append(block.rstrip("\n") + "\n")

        unnested_text = "\n\n".join(block.rstrip("\n") for block in rendered_blocks) + "\n"
        rationale = self.rationale or f"Collapse stateless namespace class `{qualname}` into module-level functions."

        edits: list[NominalSourceEdit] = []

        # 8. Emit defining module edits (replace class block, rewrite remaining refs, update __all__, prune imports)
        class_skip_lines = frozenset(range(cls_start_line, cls_end_line + 1))
        edits.append(
            SourceSpanEdit.from_replacement_lines(
                file_path=source_path,
                start_line=cls_start_line,
                end_line=cls_end_line,
                replacement_lines=tuple(unnested_text.splitlines(keepends=True)),
                rationale=rationale,
            )
        )

        # Rewrite any remaining `Cls.<m>` / `Cls().<m>` refs outside the class block in defining module
        source_rewriter = _NamespaceExternalRefCollector(
            local_class_names=frozenset({qualname}),
            module_aliases=frozenset(),
            class_name=qualname,
            own_member_names=own_names,
            name_map=name_map,
            excluded_node_ids=frozenset({id(cls_node)}),
            source=src_text,
        )
        source_rewriter.visit(parsed_source.module)
        edits.extend(
            _coalesce_line_span_edits(
                source_path,
                src_text,
                source_rewriter.span_edits,
                class_skip_lines,
                rationale,
            )
        )

        # Update `__all__` in defining module if `qualname` is exported
        public_new_names = tuple(
            name_map[m.name] for m in inspection.members if not name_map[m.name].startswith("_")
        )
        all_finder = _AllExportFinder()
        for top_stmt in parsed_source.module.body:
            all_finder.visit(top_stmt)
        all_node = all_finder._all_node
        if all_node is not None and qualname in all_finder.all_names:
            all_start = all_node.lineno
            all_end = all_node.end_lineno or all_start
            current_exports: list[str] = []
            for item in all_finder.all_names:
                if item == qualname:
                    current_exports.extend(public_new_names)
                else:
                    current_exports.append(item)
            dedup_exports = tuple(dict.fromkeys(current_exports))
            if not dedup_exports:
                replacement: tuple[str, ...] = ()
            else:
                items = ", ".join(repr(item) for item in dedup_exports)
                line = f"__all__ = [{items}]\n"
                if len(line) <= 98:
                    replacement = (line,)
                else:
                    body = "".join(f"    {item!r},\n" for item in dedup_exports)
                    replacement = (f"__all__ = [\n{body}]\n",)
            edits.append(
                SourceSpanEdit.from_replacement_lines(
                    file_path=source_path,
                    start_line=all_start,
                    end_line=all_end,
                    replacement_lines=replacement,
                    rationale=rationale,
                )
            )

        # Prune newly unused `dataclass` / `ClassVar` imports in defining module
        source_bindings = _bindings_for_parsed_module(parsed_source, source_module, source_path)
        source_bindings.collect_module(parsed_source.module)
        prune_candidates: list[str] = []
        if inspection.is_dataclass and not _module_uses_name_outside_lines(
            parsed_source.module, "dataclass", class_skip_lines
        ):
            prune_candidates.append("dataclass")
        if any(m.classvar_slice for m in inspection.members) and not _module_uses_name_outside_lines(
            parsed_source.module, "ClassVar", class_skip_lines
        ):
            prune_candidates.append("ClassVar")
        if prune_candidates:
            prune_set = frozenset(prune_candidates)
            for imp in source_bindings.import_nodes:
                imp_from = _CollapseAstProbe().as_import_from(imp)
                if not imp_from:
                    continue
                drop_here = frozenset(
                    alias.name
                    for alias in imp_from.names
                    if alias.name in prune_set and not alias.asname
                )
                if not drop_here:
                    continue
                rem = _import_from_remaining_line(imp_from, drop_here)
                edits.append(
                    SourceSpanEdit.from_replacement_lines(
                        file_path=source_path,
                        start_line=imp_from.lineno,
                        end_line=imp_from.end_lineno or imp_from.lineno,
                        replacement_lines=(rem,) if rem else (),
                        rationale=rationale,
                    )
                )

        # 9. Emit external caller edits (rewrite call sites + replace imports)
        for mod, local_set, mod_alias_set, matching_imports in referencing_modules:
            if mod.file_path == source_path:
                continue
            rewriter = _NamespaceExternalRefCollector(
                local_class_names=local_set,
                module_aliases=mod_alias_set,
                class_name=qualname,
                own_member_names=own_names,
                name_map=name_map,
                excluded_node_ids=frozenset(),
                source=mod.source,
            )
            rewriter.visit(mod.module)
            if rewriter.unsafe_reason:
                raise NeedsInput(
                    f"cannot collapse `{qualname}`: `{mod.file_path}` {rewriter.unsafe_reason}.",
                    NeededInput.PROOF,
                )
            import_skip_lines: set[int] = set()
            needed_targets = tuple(sorted(name_map[m] for m in rewriter.used_via_local))
            for idx, imp_from in enumerate(matching_imports):
                s_ln = imp_from.lineno
                e_ln = imp_from.end_lineno or s_ln
                import_skip_lines.update(range(s_ln, e_ln + 1))
                repl = _rewrite_import_from_replacing_class(
                    imp_from,
                    class_name=qualname,
                    replacement_names=needed_targets if idx == 0 else (),
                )
                edits.append(
                    SourceSpanEdit.from_replacement_lines(
                        file_path=mod.file_path,
                        start_line=s_ln,
                        end_line=e_ln,
                        replacement_lines=tuple(repl.splitlines(keepends=True)) if repl else (),
                        rationale=rationale,
                    )
                )
            edits.extend(
                _coalesce_line_span_edits(
                    mod.file_path,
                    mod.source,
                    rewriter.span_edits,
                    frozenset(import_skip_lines),
                    rationale,
                )
            )

        return tuple(edits)


def namespace_class_refs_are_safe(
    tree: ast.Module,
    source: str,
    *,
    class_name: str,
    local_names: frozenset[str],
    module_aliases: frozenset[str],
    own_member_names: frozenset[str],
    excluded_node_ids: frozenset[int] = frozenset(),
) -> bool:
    """Fast pure-AST preflight check for `leverage --emit-chain`: every reference is `Cls.<m>` or `Cls().<m>`."""
    identity_map = {name: name for name in own_member_names}
    probe = _NamespaceExternalRefCollector(
        local_class_names=local_names,
        module_aliases=module_aliases,
        class_name=class_name,
        own_member_names=own_member_names,
        name_map=identity_map,
        excluded_node_ids=excluded_node_ids,
        source=source,
    )
    probe.visit(tree)
    return not probe.unsafe_reason


__all__ = (
    "CollapseNamespaceClassOperation",
    "ModuleNamespaceBindings",
    "NamespaceClassInspection",
    "NamespaceMemberSpec",
    "collect_module_namespace_class_bindings",
    "inspect_namespace_class_node",
    "namespace_class_refs_are_safe",
    "top_level_class_defs_by_line",
)
