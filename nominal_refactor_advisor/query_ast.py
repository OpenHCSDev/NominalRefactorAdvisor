"""Pure-AST extraction, symbol/reference collection, and static receiver typing for `nra query`."""

from __future__ import annotations

import ast
from abc import ABC, abstractmethod
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

from metaclass_registry import AutoRegisterMeta

from nominal_refactor_advisor.ast_field_decoders import (
    capture_names,
    declared_annotations,
    end_line_numbers,
    import_modules,
    optional_values,
    variadic_parameters,
)
from nominal_refactor_advisor.ast_projection import (
    ExpressionReference,
    ShallowAstNodeProbe,
)
from nominal_refactor_advisor.import_cycle_cuts import (
    collect_module_lightweight_declarations,
)
from nominal_refactor_advisor.lexical_bindings import LEXICAL_SCOPE_BINDING_AUTHORITY
from nominal_refactor_advisor.lexical_scopes import ScopeBindingProjection
from nominal_refactor_advisor.python_module_identity import PythonModulePathIdentity
from nominal_refactor_advisor.query_records import (
    ArgvBuilderTuple,
    CallSiteTuple,
    ClassMemberTuple,
    DataclassFieldTuple,
    FamilyKeySpecTuple,
    FamilyRosterTuple,
    FieldAccessTuple,
    ForeignValueAdapter,
    ImportEdgeTuple,
    MemberTypeTuple,
    QueryClassRecord,
    QueryModuleRecord,
    QuerySymbolRecord,
    ReferenceSiteTuple,
    _BUILTIN_NAMES,
    _CLASS_FACTORY_METHOD_PREFIXES,
    _CLI_RUNNER_TOKENS,
    _CONTAINER_ELEMENT_WRAPPERS,
    _ENUM_BASE_NAMES,
    _FAMILY_ITER_METHOD_NAMES,
    _MAX_ROSTER_LITERAL_ITEMS,
    _MEMBER_ROSTER_ATTR_NAMES,
    _NON_CLASS_TYPE_NAMES,
    _STDLIB_ROOTS,
    _TYPE_WRAPPER_NAMES,
    _is_receiver_param_name,
    _looks_like_class_identifier,
    extract_cli_flags,
    extract_cli_scripts,
    has_cli_runner_token,
)

_PASSTHROUGH_ITER_FUNCS: frozenset[str] = frozenset(
    {"enumerate", "reversed", "sorted", "iter", "tuple", "list", "set", "frozenset"}
)
_ARGPARSE_DECL_CALL_NAMES: frozenset[str] = frozenset(
    {"ArgumentParser", "add_argument", "add_parser", "add_mutually_exclusive_group"}
)


@dataclass(frozen=True)
class _ConstantValueAdapter(ForeignValueAdapter):
    """Single-boundary MRO adapter for Python `ast.Constant.value` builtins."""

    __registry__: ClassVar[dict[type, type[_ConstantValueAdapter]]]
    __registry_key__: ClassVar[str] = "adapts"

    @classmethod
    def decode(cls, value: object) -> _ConstantValueAdapter:
        return cls.decode_with_fallback(value, cls.__registry__, _FallbackConstantAdapter)

    def as_str_tuple(self) -> tuple[str, ...]:
        return ()

    def record_true_keyword(self, arg_name: str, target: set[str]) -> None:
        del arg_name, target

    def record_declared_name(self, probe: _DeclaredNameKwProbe) -> None:
        del probe


@dataclass(frozen=True)
class _FallbackConstantAdapter(_ConstantValueAdapter):
    adapts = object


@dataclass(frozen=True)
class _StrConstantAdapter(_ConstantValueAdapter):
    adapts = str
    value: str

    def as_str_tuple(self) -> tuple[str, ...]:
        return (self.value,)

    def record_declared_name(self, probe: _DeclaredNameKwProbe) -> None:
        probe.explicit_name = self.value


@dataclass(frozen=True)
class _BoolConstantAdapter(_ConstantValueAdapter):
    adapts = bool
    value: bool

    def record_true_keyword(self, arg_name: str, target: set[str]) -> None:
        if self.value:
            target.add(arg_name)


@dataclass(frozen=True)
class _NoneConstantAdapter(_ConstantValueAdapter):
    adapts = type(None)
    value: None

    def record_declared_name(self, probe: _DeclaredNameKwProbe) -> None:
        probe.is_unnamed = True


def _node_end_line(node: ast.stmt) -> int:
    ends = end_line_numbers(node)
    return ends[0] if ends else node.lineno


class _ConstantStrProbe(ShallowAstNodeProbe):
    def __init__(self) -> None:
        self.values: list[str] = []

    def visit_Constant(self, node: ast.Constant) -> None:
        self.values.extend(_ConstantValueAdapter.decode(node.value).as_str_tuple())


def _constant_str_values(node: ast.expr) -> tuple[str, ...]:
    probe = _ConstantStrProbe()
    probe.visit(node)
    return tuple(probe.values)


class _TrueKeywordProbe(ShallowAstNodeProbe):
    def __init__(self, arg_name: str, target: set[str]) -> None:
        self._arg_name = arg_name
        self._target = target

    def visit_Constant(self, node: ast.Constant) -> None:
        _ConstantValueAdapter.decode(node.value).record_true_keyword(
            self._arg_name, self._target
        )


def _bare_name_id(node: ast.AST) -> str:
    return ExpressionReference.decoded(node).identifier or ""


def _name_or_attr_tail(node: ast.expr) -> str:
    return ExpressionReference.decoded(node).terminal_name or ""


class _DottedNameStepProbe(ShallowAstNodeProbe):
    def __init__(self, parts: list[str]) -> None:
        self._parts = parts
        self.next_expr: list[ast.expr] = []
        self.done = False

    def visit_Name(self, node: ast.Name) -> None:
        self._parts.append(node.id)
        self.done = True

    def visit_Attribute(self, node: ast.Attribute) -> None:
        self._parts.append(node.attr)
        self.next_expr.append(node.value)

    def visit_Subscript(self, node: ast.Subscript) -> None:
        self.next_expr.append(node.value)


def _dotted_name(expr: ast.expr) -> str:
    """Extract a dotted identifier chain (`a.b.c`) in O(depth) without `ast.unparse`."""

    parts: list[str] = []
    cur = expr
    while True:
        step = _DottedNameStepProbe(parts)
        step.visit(cur)
        if step.done:
            parts.reverse()
            return ".".join(parts)
        if not step.next_expr:
            return ""
        cur = step.next_expr[0]


def _expr_label(expr: ast.expr) -> str:
    dotted = _dotted_name(expr)
    if dotted:
        return dotted
    return ast.unparse(expr)


class _CompactExprLabelProbe(ShallowAstNodeProbe):
    def __init__(self, max_len: int) -> None:
        self._max_len = max_len
        self.label = ""

    def visit_Name(self, node: ast.Name) -> None:
        self.label = node.id

    def visit_Attribute(self, node: ast.Attribute) -> None:
        prefix = _compact_expr_label(node.value, max_len=self._max_len)
        self.label = f"{prefix}.{node.attr}"

    def visit_Call(self, node: ast.Call) -> None:
        prefix = _compact_expr_label(node.func, max_len=self._max_len)
        self.label = f"{prefix}()"

    def visit_Subscript(self, node: ast.Subscript) -> None:
        prefix = _compact_expr_label(node.value, max_len=self._max_len)
        self.label = f"{prefix}[...]"

    def generic_visit(self, node: ast.AST) -> None:
        self.label = " ".join(ast.unparse(node).split())


def _compact_expr_label(expr: ast.expr, *, max_len: int = 48) -> str:
    """Compact single-line receiver label for arbitrary expressions (calls, subscripts, ops)."""

    probe = _CompactExprLabelProbe(max_len)
    probe.visit(expr)
    label = probe.label
    if len(label) <= max_len:
        return label
    return f"{label[: max_len - 3]}..."


def _first_docstring_line(
    node: ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef,
) -> str:
    doc = ast.get_docstring(node, clean=True)
    if not doc:
        return ""
    return doc.splitlines()[0].strip()


class _AsyncFnPrefixProbe(ShallowAstNodeProbe):
    def __init__(self) -> None:
        self.prefix = "def "
        self.decl_kind = "function"

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        del node
        self.prefix = "async def "
        self.decl_kind = "async_function"


def _function_signature(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    probe = _AsyncFnPrefixProbe()
    probe.visit(node)
    args_src = ast.unparse(node.args)
    ret_anns = declared_annotations(node)
    ret_src = f" -> {ast.unparse(ret_anns[0])}" if ret_anns else ""
    return f"{probe.prefix}{node.name}({args_src}){ret_src}"


class _DecoratorLabelProbe(ShallowAstNodeProbe):
    def __init__(self) -> None:
        self.label = ""

    def visit_Call(self, node: ast.Call) -> None:
        dotted = _dotted_name(node.func)
        self.label = f"{dotted}(...)" if dotted else ast.unparse(node)

    def generic_visit(self, node: ast.AST) -> None:
        del node


def _decorator_label(decorator: ast.expr) -> str:
    probe = _DecoratorLabelProbe()
    probe.visit(decorator)
    return probe.label or _expr_label(decorator)


class _DataclassDecoratorProbe(ShallowAstNodeProbe):
    def __init__(self) -> None:
        self.is_dataclass = False
        self.is_frozen = False
        self.kw_only_default = False

    def visit_Name(self, node: ast.Name) -> None:
        self.is_dataclass = node.id == "dataclass"

    def visit_Attribute(self, node: ast.Attribute) -> None:
        self.is_dataclass = node.attr == "dataclass"

    def visit_Call(self, node: ast.Call) -> None:
        if _name_or_attr_tail(node.func) != "dataclass":
            return
        true_kw_args: set[str] = set()
        for kw in node.keywords:
            if kw.arg:
                _TrueKeywordProbe(kw.arg, true_kw_args).visit(kw.value)
        self.is_dataclass = True
        self.is_frozen = "frozen" in true_kw_args
        self.kw_only_default = "kw_only" in true_kw_args


def _dataclass_decorator_flags(decorator: ast.expr) -> tuple[bool, bool, bool]:
    """Return `(is_dataclass, is_frozen, kw_only_default)` for one decorator."""

    probe = _DataclassDecoratorProbe()
    probe.visit(decorator)
    return probe.is_dataclass, probe.is_frozen, probe.kw_only_default


class _CallFuncUnwrapProbe(ShallowAstNodeProbe):
    def __init__(self) -> None:
        self.funcs: list[ast.expr] = []

    def visit_Call(self, node: ast.Call) -> None:
        self.funcs.append(node.func)


class _SingleDispatchAttrProbe(ShallowAstNodeProbe):
    def __init__(self) -> None:
        self.owner = ""

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr == "register":
            self.owner = _bare_name_id(node.value)


def _singledispatch_register_owner(decorator: ast.expr) -> str:
    """Return `<owner>` if decorator is `@<owner>.register(...)`, else empty string."""

    unwrap = _CallFuncUnwrapProbe()
    unwrap.visit(decorator)
    target = unwrap.funcs[0] if unwrap.funcs else decorator
    probe = _SingleDispatchAttrProbe()
    probe.visit(target)
    return probe.owner


def _is_abstractmethod_decorator(decorator: ast.expr) -> bool:
    return _name_or_attr_tail(decorator) == "abstractmethod"


class _PropertyDecoratorProbe(ShallowAstNodeProbe):
    _NAME_TARGETS: ClassVar[frozenset[str]] = frozenset({"property", "cached_property"})
    _ATTR_TARGETS: ClassVar[frozenset[str]] = frozenset(
        {"property", "cached_property", "setter", "deleter"}
    )

    def __init__(self) -> None:
        self.is_property = False

    def visit_Name(self, node: ast.Name) -> None:
        self.is_property = node.id in self._NAME_TARGETS

    def visit_Attribute(self, node: ast.Attribute) -> None:
        self.is_property = node.attr in self._ATTR_TARGETS


def _is_property_decorator(decorator: ast.expr) -> bool:
    probe = _PropertyDecoratorProbe()
    probe.visit(decorator)
    return probe.is_property


class _NamedAnnotationProbe(ShallowAstNodeProbe):
    def __init__(self, target_name: str, *, allow_string: bool = False) -> None:
        self._target_name = target_name
        self._allow_string = allow_string
        self.matched = False

    def visit_Name(self, node: ast.Name) -> None:
        self.matched = node.id == self._target_name

    def visit_Attribute(self, node: ast.Attribute) -> None:
        self.matched = node.attr == self._target_name

    def visit_Subscript(self, node: ast.Subscript) -> None:
        self.matched = _name_or_attr_tail(node.value) == self._target_name

    def visit_Constant(self, node: ast.Constant) -> None:
        if not self._allow_string:
            return
        text = str(node.value).strip()
        self.matched = text.startswith((self._target_name, f"typing.{self._target_name}"))


def _is_classvar_annotation(annotation: ast.expr) -> bool:
    probe = _NamedAnnotationProbe("ClassVar", allow_string=True)
    probe.visit(annotation)
    return probe.matched


def _is_initvar_annotation(annotation: ast.expr) -> bool:
    probe = _NamedAnnotationProbe("InitVar", allow_string=False)
    probe.visit(annotation)
    return probe.matched


class _FieldDefaultProbe(ShallowAstNodeProbe):
    def __init__(self) -> None:
        self.rendered = ""

    def visit_Call(self, node: ast.Call) -> None:
        if _name_or_attr_tail(node.func) == "field":
            parts = [f"{kw.arg}={ast.unparse(kw.value)}" for kw in node.keywords if kw.arg]
            self.rendered = ", ".join(parts) if parts else "field(...)"
        else:
            self.rendered = ast.unparse(node)

    def generic_visit(self, node: ast.AST) -> None:
        self.rendered = ast.unparse(node)


def _extract_field_default(value: ast.expr) -> str:
    probe = _FieldDefaultProbe()
    probe.visit(value)
    rendered = probe.rendered
    if len(rendered) > 64:
        return f"{rendered[:61]}..."
    return rendered


class _DataclassFieldStmtProbe(ShallowAstNodeProbe):
    def __init__(self, items: list[DataclassFieldTuple]) -> None:
        self._items = items

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        field_name = _bare_name_id(node.target)
        if not field_name:
            return
        if _is_classvar_annotation(node.annotation) or _is_initvar_annotation(
            node.annotation
        ):
            return
        vals = optional_values(node)
        default_src = _extract_field_default(vals[0]) if vals else ""
        self._items.append((field_name, ast.unparse(node.annotation), default_src))


def _extract_dataclass_fields(class_node: ast.ClassDef) -> tuple[DataclassFieldTuple, ...]:
    items: list[DataclassFieldTuple] = []
    probe = _DataclassFieldStmtProbe(items)
    for stmt in class_node.body:
        probe.visit(stmt)
    return tuple(items)


class _ClassMemberStmtProbe(ShallowAstNodeProbe):
    def __init__(self, members: list[ClassMemberTuple]) -> None:
        self._members = members

    def _record_function(self, stmt: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        is_prop = any(_is_property_decorator(d) for d in stmt.decorator_list)
        is_abs = any(_is_abstractmethod_decorator(d) for d in stmt.decorator_list)
        is_cls = any(_decorator_label(d) == "classmethod" for d in stmt.decorator_list)
        is_static = any(
            _decorator_label(d) == "staticmethod" for d in stmt.decorator_list
        )
        if is_prop:
            kind = "property"
        elif is_cls:
            kind = "classmethod"
        elif is_static:
            kind = "staticmethod"
        else:
            kind = "method"
        self._members.append(
            (
                stmt.name,
                kind,
                stmt.lineno,
                _function_signature(stmt),
                is_abs,
                True,
            )
        )

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._record_function(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._record_function(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        attr_name = _bare_name_id(node.target)
        if not attr_name:
            return
        kind = "classvar" if _is_classvar_annotation(node.annotation) else "field"
        sig = f"{attr_name}: {ast.unparse(node.annotation)}"
        for val in optional_values(node):
            default_src = _extract_field_default(val)
            if default_src:
                sig = f"{sig} = {default_src}"
        self._members.append((attr_name, kind, node.lineno, sig, False, False))

    def visit_Assign(self, node: ast.Assign) -> None:
        for target in node.targets:
            attr_name = _bare_name_id(target)
            if not attr_name:
                continue
            val_src = _extract_field_default(node.value)
            sig = f"{attr_name} = {val_src}" if val_src else attr_name
            self._members.append((attr_name, "attr", node.lineno, sig, False, False))


def _extract_class_members(class_node: ast.ClassDef) -> tuple[ClassMemberTuple, ...]:
    members: list[ClassMemberTuple] = []
    probe = _ClassMemberStmtProbe(members)
    for stmt in class_node.body:
        probe.visit(stmt)
    return tuple(members)


class _DeclaredNameKwProbe(ShallowAstNodeProbe):
    """Extract `declared_name=None` vs `declared_name='...'` without AST `match`."""

    def __init__(self) -> None:
        self.explicit_name = ""
        self.is_unnamed = False

    def visit_Constant(self, node: ast.Constant) -> None:
        _ConstantValueAdapter.decode(node.value).record_declared_name(self)


class _FamilyBodyNameProbe(ShallowAstNodeProbe):
    """Extract `declared_name = '...'` or `value = '...'` from a class body statement."""

    def __init__(self) -> None:
        self.explicit_name = ""

    def visit_Assign(self, node: ast.Assign) -> None:
        if len(node.targets) == 1 and _bare_name_id(node.targets[0]) in _MEMBER_ROSTER_ATTR_NAMES:
            for raw in _constant_str_values(node.value):
                self.explicit_name = raw

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if _bare_name_id(node.target) in _MEMBER_ROSTER_ATTR_NAMES:
            for val in optional_values(node):
                for raw in _constant_str_values(val):
                    self.explicit_name = raw


class _EnumMemberAssignProbe(ShallowAstNodeProbe):
    """Extract `MEMBER = 'value'` from an Enum class body statement."""

    def __init__(self) -> None:
        self.entries: list[tuple[str, str]] = []

    def visit_Assign(self, node: ast.Assign) -> None:
        if len(node.targets) != 1:
            return
        member_name = _bare_name_id(node.targets[0])
        if not member_name or member_name.startswith("_"):
            return
        for raw in _constant_str_values(node.value):
            self.entries.append((member_name, raw))


def _extract_family_key_spec(class_node: ast.ClassDef) -> FamilyKeySpecTuple:
    """Extract `(affix, explicit_declared_name, is_unnamed_intermediate)` from a class declaration."""

    kw_map = {kw.arg: kw.value for kw in class_node.keywords if kw.arg}
    affix = ""
    affix_node = kw_map.get("affix")
    if affix_node is not None:
        for raw_affix in _constant_str_values(affix_node):
            affix = raw_affix
    explicit_name = ""
    is_unnamed = False
    decl_node = kw_map.get("declared_name")
    if decl_node is not None:
        kw_probe = _DeclaredNameKwProbe()
        kw_probe.visit(decl_node)
        explicit_name = kw_probe.explicit_name
        is_unnamed = kw_probe.is_unnamed
    if not explicit_name and not is_unnamed:
        for stmt in class_node.body:
            body_probe = _FamilyBodyNameProbe()
            body_probe.visit(stmt)
            if body_probe.explicit_name:
                explicit_name = body_probe.explicit_name
                break
    return (affix, explicit_name, is_unnamed)


def _extract_enum_member_values(
    class_node: ast.ClassDef,
    raw_bases: tuple[str, ...],
) -> tuple[tuple[str, str], ...]:
    if not any(b.rsplit(".", 1)[-1] in _ENUM_BASE_NAMES for b in raw_bases):
        return ()
    entries: list[tuple[str, str]] = []
    for stmt in class_node.body:
        probe = _EnumMemberAssignProbe()
        probe.visit(stmt)
        entries.extend(probe.entries)
    return tuple(entries)


def _is_nominal_family_class(
    class_node: ast.ClassDef,
    raw_bases: tuple[str, ...],
) -> bool:
    for base in raw_bases:
        tail = base.rsplit(".", 1)[-1]
        if tail.endswith("Family") or tail == "Case":
            return True
    kw_names = {kw.arg for kw in class_node.keywords if kw.arg}
    if not kw_names.isdisjoint({"affix", "declared_name"}):
        return True
    return any(
        _dotted_name(kw.value).rsplit(".", 1)[-1] == "AutoRegisterMeta"
        for kw in class_node.keywords
    )


def _resolve_expr_to_symbol(
    expr: ast.expr,
    import_bindings: Mapping[str, str],
    module_name: str,
    local_top_level: frozenset[str],
) -> str:
    dotted = _dotted_name(expr)
    if not dotted:
        return ast.unparse(expr)
    head, sep, rest = dotted.partition(".")
    if head in import_bindings:
        bound = import_bindings[head]
        return f"{bound}.{rest}" if sep else bound
    if head in local_top_level:
        return f"{module_name}.{dotted}"
    return dotted


class _TupleDescentProbe(ShallowAstNodeProbe):
    """Shared shallow-probe mixin descending into each element of an `ast.Tuple`."""

    def visit_Tuple(self, node: ast.Tuple) -> None:
        ast.NodeVisitor.generic_visit(self, node)


class _BoundTargetCollector(_TupleDescentProbe):
    def __init__(self, bound: set[str]) -> None:
        self._bound = bound

    def visit_Name(self, node: ast.Name) -> None:
        self._bound.add(node.id)

    def visit_List(self, node: ast.List) -> None:
        for elt in node.elts:
            self.visit(elt)

    def visit_Starred(self, node: ast.Starred) -> None:
        self.visit(node.value)


def _collect_bound_targets(target: ast.expr, bound: set[str]) -> None:
    _BoundTargetCollector(bound).visit(target)


class _CtxModeProbe(ShallowAstNodeProbe):
    def __init__(self) -> None:
        self.is_load = False
        self.is_write = False

    def visit_Load(self, node: ast.Load) -> None:
        del node
        self.is_load = True

    def visit_Store(self, node: ast.Store) -> None:
        del node
        self.is_write = True

    def visit_Del(self, node: ast.Del) -> None:
        del node
        self.is_write = True


class _FreeNameCollector(ast.NodeVisitor):
    """Pure-visitor lexical free-name collector for one top-level declaration."""

    def __init__(self, root: ast.AST) -> None:
        self._root = root
        self.bound: set[str] = set()
        self.loaded: set[str] = set()

    def _collect_args(self, args: ast.arguments) -> None:
        for arg in (
            *args.posonlyargs,
            *args.args,
            *args.kwonlyargs,
            *variadic_parameters(args),
        ):
            self.bound.add(arg.arg)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        if node is not self._root:
            self.bound.add(node.name)
        self._collect_args(node.args)
        self.generic_visit(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        if node is not self._root:
            self.bound.add(node.name)
        self._collect_args(node.args)
        self.generic_visit(node)

    def visit_Lambda(self, node: ast.Lambda) -> None:
        self._collect_args(node.args)
        self.generic_visit(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        if node is not self._root:
            self.bound.add(node.name)
        self.generic_visit(node)

    def visit_arg(self, node: ast.arg) -> None:
        self.bound.add(node.arg)
        self.generic_visit(node)

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
        for exc_name in capture_names(node):
            self.bound.add(exc_name)
        self.generic_visit(node)

    def visit_comprehension(self, node: ast.comprehension) -> None:
        _collect_bound_targets(node.target, self.bound)
        self.generic_visit(node)

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            self.bound.add(alias.asname or alias.name.split(".", 1)[0])

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        for alias in node.names:
            self.bound.add(alias.asname or alias.name.split(".", 1)[0])

    def visit_Name(self, node: ast.Name) -> None:
        ctx_probe = _CtxModeProbe()
        ctx_probe.visit(node.ctx)
        if ctx_probe.is_write:
            self.bound.add(node.id)
        elif ctx_probe.is_load:
            self.loaded.add(node.id)


def _collect_free_names(node: ast.AST) -> tuple[str, ...]:
    """Fast pure-AST lexical free-name collector for one top-level declaration."""

    collector = _FreeNameCollector(node)
    collector.visit(node)
    return tuple(sorted(collector.loaded - collector.bound - _BUILTIN_NAMES))


class _NestedImportCollector(ast.NodeVisitor):
    def __init__(self, recorder: _ImportStatementCollector) -> None:
        self._recorder = recorder

    def visit_Import(self, node: ast.Import) -> None:
        self._recorder.record_import(node, top_level=False)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        self._recorder.record_import_from(node, top_level=False)


class _ImportStatementCollector(ShallowAstNodeProbe):
    def __init__(self, identity: PythonModulePathIdentity) -> None:
        self._identity = identity
        self.edges: list[ImportEdgeTuple] = []
        self.top_bindings: dict[str, str] = {}
        self._nested = _NestedImportCollector(self)

    def record_import(self, stmt: ast.Import, *, top_level: bool) -> None:
        for alias in stmt.names:
            self.edges.append((alias.name, (), stmt.lineno, top_level))
            if top_level:
                if alias.asname:
                    self.top_bindings[alias.asname] = alias.name
                else:
                    root = alias.name.split(".", 1)[0]
                    self.top_bindings[root] = root

    def record_import_from(self, stmt: ast.ImportFrom, *, top_level: bool) -> None:
        mods = import_modules(stmt)
        resolved = self._identity.resolve_import_from_module(
            imported_module=mods[0] if mods else None,
            level=stmt.level,
        )
        if not resolved:
            return
        imported_names = tuple(alias.name for alias in stmt.names)
        self.edges.append((resolved, imported_names, stmt.lineno, top_level))
        if top_level:
            for alias in stmt.names:
                if "*" in alias.name:
                    continue
                local = alias.asname or alias.name
                self.top_bindings[local] = f"{resolved}.{alias.name}"

    def walk_top_level(self, stmts: Sequence[ast.stmt]) -> None:
        for stmt in stmts:
            self.visit(stmt)

    def visit_Import(self, node: ast.Import) -> None:
        self.record_import(node, top_level=True)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        self.record_import_from(node, top_level=True)

    def visit_If(self, node: ast.If) -> None:
        self.walk_top_level(node.body)
        self.walk_top_level(node.orelse)

    def visit_Try(self, node: ast.Try) -> None:
        self.walk_top_level(node.body)
        for handler in node.handlers:
            self.walk_top_level(handler.body)
        self.walk_top_level(node.orelse)
        self.walk_top_level(node.finalbody)

    def generic_visit(self, node: ast.AST) -> None:
        self._nested.visit(node)


def _collect_imports(
    tree: ast.Module,
    identity: PythonModulePathIdentity,
) -> tuple[tuple[ImportEdgeTuple, ...], dict[str, str]]:
    """Collect top-level and local import edges plus top-level local-name bindings."""

    collector = _ImportStatementCollector(identity)
    collector.walk_top_level(tree.body)
    return tuple(collector.edges), collector.top_bindings


class _SequenceEltsProbe(ShallowAstNodeProbe):
    """Read `.elts` of `Tuple`/`List`/`Set` literals without AST `match`."""

    def __init__(self) -> None:
        self.elts: tuple[ast.expr, ...] = ()
        self.is_sequence = False

    def visit_Tuple(self, node: ast.Tuple) -> None:
        self.elts = tuple(node.elts)
        self.is_sequence = True

    def visit_List(self, node: ast.List) -> None:
        self.elts = tuple(node.elts)
        self.is_sequence = True

    def visit_Set(self, node: ast.Set) -> None:
        self.elts = tuple(node.elts)
        self.is_sequence = True


class _BitOrOpProbe(ShallowAstNodeProbe):
    def __init__(self) -> None:
        self.is_bitor = False

    def visit_BitOr(self, node: ast.BitOr) -> None:
        del node
        self.is_bitor = True


class _AnnotationTypeProbe(ShallowAstNodeProbe):
    def __init__(self, collector: _ReferenceAndFieldCollector) -> None:
        self._collector = collector
        self.result = ""

    def visit_Constant(self, node: ast.Constant) -> None:
        for raw in _constant_str_values(node):
            self.result = self._collector._type_from_string_annotation(raw)

    def visit_Name(self, node: ast.Name) -> None:
        if node.id == "Self":
            self.result = self._collector._current_class_fqn()
        else:
            self.result = self._collector._resolve_type_symbol(node.id)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        self.result = self._collector._resolve_type_symbol(_dotted_name(node))

    def visit_BinOp(self, node: ast.BinOp) -> None:
        op_probe = _BitOrOpProbe()
        op_probe.visit(node.op)
        if not op_probe.is_bitor:
            return
        left_t = self._collector._type_from_annotation(node.left)
        right_t = self._collector._type_from_annotation(node.right)
        if left_t and not right_t:
            self.result = left_t
        elif right_t and not left_t:
            self.result = right_t
        elif left_t == right_t:
            self.result = left_t

    def visit_Subscript(self, node: ast.Subscript) -> None:
        base_tail = _dotted_name(node.value).rsplit(".", 1)[-1]
        if base_tail in _TYPE_WRAPPER_NAMES:
            if base_tail == "Annotated":
                seq = _SequenceEltsProbe()
                seq.visit(node.slice)
                if seq.elts:
                    self.result = self._collector._type_from_annotation(seq.elts[0])
                    return
            self.result = self._collector._type_from_annotation(node.slice)
            return
        if base_tail == "Union":
            seq = _SequenceEltsProbe()
            seq.visit(node.slice)
            if seq.elts:
                found = [
                    t
                    for elt in seq.elts
                    if (t := self._collector._type_from_annotation(elt))
                ]
                if len(set(found)) == 1:
                    self.result = found[0]
            return
        if base_tail in _CONTAINER_ELEMENT_WRAPPERS:
            return
        self.result = self._collector._type_from_annotation(node.value)


class _AnnotationElemTypeProbe(ShallowAstNodeProbe):
    def __init__(self, collector: _ReferenceAndFieldCollector) -> None:
        self._collector = collector
        self.result = ""

    def visit_Constant(self, node: ast.Constant) -> None:
        for raw in _constant_str_values(node):
            self.result = self._collector._elem_type_from_string_annotation(raw)

    def visit_BinOp(self, node: ast.BinOp) -> None:
        op_probe = _BitOrOpProbe()
        op_probe.visit(node.op)
        if op_probe.is_bitor:
            self.result = self._collector._elem_type_from_annotation(
                node.left
            ) or self._collector._elem_type_from_annotation(node.right)

    def visit_Subscript(self, node: ast.Subscript) -> None:
        base_tail = _dotted_name(node.value).rsplit(".", 1)[-1]
        if base_tail in _TYPE_WRAPPER_NAMES:
            self.result = self._collector._elem_type_from_annotation(node.slice)
            return
        if base_tail in _CONTAINER_ELEMENT_WRAPPERS:
            seq = _SequenceEltsProbe()
            seq.visit(node.slice)
            inner = seq.elts[0] if seq.elts else node.slice
            self.result = self._collector._type_from_annotation(inner)


class _ExprTypeProbe(ShallowAstNodeProbe):
    def __init__(self, collector: _ReferenceAndFieldCollector) -> None:
        self._collector = collector
        self.result = ""

    def visit_Name(self, node: ast.Name) -> None:
        if _is_receiver_param_name(node.id):
            cur_cls = self._collector._current_class_fqn()
            if cur_cls:
                self.result = cur_cls
                return
        bound = self._collector._lookup_var_type(node.id)
        if bound:
            self.result = bound
            return
        resolved = self._collector._resolve_head(node.id)
        if resolved and (
            node.id in self._collector._local_class_names
            or _looks_like_class_identifier(node.id)
        ):
            self.result = resolved

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if _bare_name_id(node.value) == "self":
            cur_cls = self._collector._current_class_fqn()
            if cur_cls:
                self.result = self._collector._lookup_local_class_member_val(
                    cur_cls, node.attr
                )
            return
        dotted = _dotted_name(node)
        if dotted and _looks_like_class_identifier(node.attr):
            resolved = self._collector._resolve_type_symbol(dotted)
            if resolved:
                self.result = resolved
                return
        inner_type = self._collector._infer_expr_type(node.value)
        if inner_type:
            self.result = self._collector._lookup_local_class_member_val(
                inner_type, node.attr
            )

    def visit_Call(self, node: ast.Call) -> None:
        fn_probe = _CallCalleeTypeProbe(self._collector, node)
        fn_probe.visit(node.func)
        self.result = fn_probe.result

    def visit_Subscript(self, node: ast.Subscript) -> None:
        ident = _bare_name_id(node.value)
        if ident:
            self.result = self._collector._lookup_var_elem_type(ident)
            return
        self.result = self._collector._infer_iter_elem_type(node.value)

    def visit_IfExp(self, node: ast.IfExp) -> None:
        body_t = self._collector._infer_expr_type(node.body)
        else_t = self._collector._infer_expr_type(node.orelse)
        if body_t and not else_t:
            self.result = body_t
        elif else_t and not body_t:
            self.result = else_t
        elif body_t == else_t:
            self.result = body_t


class _SpecialCalleeTypeResolver(ABC, metaclass=AutoRegisterMeta):
    """Nominal family resolving return types of special built-in/receiver callees."""

    __registry__: ClassVar[dict[str, type[_SpecialCalleeTypeResolver]]]
    __registry_key__: ClassVar[str] = "callee_name"
    callee_name: ClassVar[str]

    @classmethod
    @abstractmethod
    def resolve(
        cls,
        collector: _ReferenceAndFieldCollector,
        call_node: ast.Call,
    ) -> str: ...


class _ClsCalleeTypeResolver(_SpecialCalleeTypeResolver):
    callee_name = "cls"

    @classmethod
    def resolve(
        cls,
        collector: _ReferenceAndFieldCollector,
        call_node: ast.Call,
    ) -> str:
        del call_node
        return collector._current_class_fqn()


class _TypeCalleeTypeResolver(_SpecialCalleeTypeResolver):
    callee_name = "type"

    @classmethod
    def resolve(
        cls,
        collector: _ReferenceAndFieldCollector,
        call_node: ast.Call,
    ) -> str:
        if len(call_node.args) == 1:
            return collector._infer_expr_type(call_node.args[0])
        return ""


class _CallCalleeTypeProbe(ShallowAstNodeProbe):
    def __init__(
        self,
        collector: _ReferenceAndFieldCollector,
        call_node: ast.Call,
    ) -> None:
        self._collector = collector
        self._call_node = call_node
        self.result = ""

    def visit_Name(self, node: ast.Name) -> None:
        special = _SpecialCalleeTypeResolver.__registry__.get(node.id)
        if special is not None:
            self.result = special.resolve(self._collector, self._call_node)
        elif (
            node.id in self._collector._local_class_names
            or _looks_like_class_identifier(node.id)
        ):
            self.result = self._collector._resolve_type_symbol(node.id)
        else:
            self.result = self._collector._local_return_types.get(node.id, ("", ""))[0]

    def visit_Attribute(self, node: ast.Attribute) -> None:
        owner_type = self._collector._infer_expr_type(node.value)
        if owner_type:
            member_val = self._collector._lookup_local_class_member_val(
                owner_type, node.attr
            )
            if member_val:
                self.result = member_val
                return
            if node.attr.startswith(_CLASS_FACTORY_METHOD_PREFIXES):
                self.result = owner_type
                return
        if node.attr in self._collector._local_return_types:
            self.result = self._collector._local_return_types[node.attr][0]
            return
        if _looks_like_class_identifier(node.attr):
            dotted = _dotted_name(self._call_node.func)
            if dotted:
                self.result = self._collector._resolve_type_symbol(dotted)

    def visit_Call(self, node: ast.Call) -> None:
        self.result = self._collector._infer_expr_type(node)


class _IterElemTypeProbe(ShallowAstNodeProbe):
    def __init__(self, collector: _ReferenceAndFieldCollector) -> None:
        self._collector = collector
        self.result = ""

    def visit_Name(self, node: ast.Name) -> None:
        self.result = self._collector._lookup_var_elem_type(node.id)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        owner_type = self._collector._infer_expr_type(node.value)
        if owner_type:
            self.result = self._collector._lookup_local_class_member_elem(
                owner_type, node.attr
            )

    def visit_Call(self, node: ast.Call) -> None:
        callee_name = _bare_name_id(node.func)
        if callee_name in _PASSTHROUGH_ITER_FUNCS and node.args:
            self.result = self._collector._infer_iter_elem_type(node.args[0])
            return
        if callee_name in self._collector._local_return_types:
            self.result = self._collector._local_return_types[callee_name][1]
            return
        attr_probe = _AttrAccessProbe()
        attr_probe.visit(node.func)
        for owner, attr in attr_probe.matches:
            owner_type = self._collector._infer_expr_type(owner)
            if owner_type:
                elem = self._collector._lookup_local_class_member_elem(owner_type, attr)
                if elem:
                    self.result = elem
                    return
            if attr in _FAMILY_ITER_METHOD_NAMES:
                self.result = owner_type
            elif attr == "values":
                self.result = self._collector._infer_iter_elem_type(owner)

    def _infer_sequence_elts(self, elts: Sequence[ast.expr]) -> None:
        if not elts:
            return
        inferred = [
            t for elt in elts if (t := self._collector._infer_expr_type(elt))
        ]
        if inferred and len(set(inferred)) == 1:
            self.result = inferred[0]

    def visit_Tuple(self, node: ast.Tuple) -> None:
        self._infer_sequence_elts(node.elts)

    def visit_List(self, node: ast.List) -> None:
        self._infer_sequence_elts(node.elts)

    def visit_Set(self, node: ast.Set) -> None:
        self._infer_sequence_elts(node.elts)

    def _infer_comp_elt(
        self,
        generators: Sequence[ast.comprehension],
        elt: ast.expr,
    ) -> None:
        pushed = 0
        for gen in generators:
            self._collector._push_type_frame()
            pushed += 1
            self._collector._bind_loop_target(gen.target, gen.iter)
        self.result = self._collector._infer_expr_type(elt)
        for _ in range(pushed):
            self._collector._pop_type_frame()

    def visit_GeneratorExp(self, node: ast.GeneratorExp) -> None:
        self._infer_comp_elt(node.generators, node.elt)

    def visit_ListComp(self, node: ast.ListComp) -> None:
        self._infer_comp_elt(node.generators, node.elt)

    def visit_SetComp(self, node: ast.SetComp) -> None:
        self._infer_comp_elt(node.generators, node.elt)


class _ExprChainProbe(ShallowAstNodeProbe):
    """Build a compact cross-module resolution chain when local receiver typing is empty."""

    def __init__(self, collector: _ReferenceAndFieldCollector) -> None:
        self._collector = collector
        self.chain = ""

    def visit_Name(self, node: ast.Name) -> None:
        bound_chain = self._collector._lookup_var_chain(node.id)
        if bound_chain:
            self.chain = bound_chain
            return
        resolved = self._collector._resolve_head(node.id)
        if resolved and not _looks_like_class_identifier(node.id):
            self.chain = f"@F:{resolved}"

    def visit_Attribute(self, node: ast.Attribute) -> None:
        owner_type = self._collector._infer_expr_type(node.value)
        if owner_type:
            self.chain = f"@T:{owner_type}|.{node.attr}"
            return
        owner_chain = self._collector._infer_expr_chain(node.value)
        if owner_chain:
            self.chain = f"{owner_chain}|.{node.attr}"

    def visit_Call(self, node: ast.Call) -> None:
        callee_name = _bare_name_id(node.func)
        if callee_name == "type" and len(node.args) == 1:
            self.chain = self._collector._infer_expr_chain(node.args[0])
            return
        if callee_name in _PASSTHROUGH_ITER_FUNCS and node.args:
            self.chain = self._collector._infer_expr_chain(node.args[0])
            return
        if callee_name:
            resolved = self._collector._resolve_head(callee_name)
            if resolved:
                self.chain = f"@F:{resolved}"
            return
        attr_probe = _AttrAccessProbe()
        attr_probe.visit(node.func)
        for owner, attr in attr_probe.matches:
            owner_type = self._collector._infer_expr_type(owner)
            if owner_type:
                if attr in _FAMILY_ITER_METHOD_NAMES:
                    self.chain = f"@E:{owner_type}"
                else:
                    self.chain = f"@T:{owner_type}|.{attr}()"
                return
            owner_chain = self._collector._infer_expr_chain(owner)
            if owner_chain:
                if attr.startswith(_CLASS_FACTORY_METHOD_PREFIXES):
                    self.chain = owner_chain
                elif attr == "values":
                    self.chain = owner_chain
                else:
                    self.chain = f"{owner_chain}|.{attr}()"
                return
            dotted = _dotted_name(node.func)
            if dotted:
                head, sep, rest = dotted.partition(".")
                resolved = self._collector._resolve_head(head)
                if resolved:
                    target = f"{resolved}.{rest}" if sep else resolved
                    self.chain = f"@F:{target}"
            return
        # Call(func=Call(...))
        unwrap = _CallFuncUnwrapProbe()
        unwrap.visit(node.func)
        if unwrap.funcs:
            self.chain = self._collector._infer_expr_chain(node.func)

    def visit_Subscript(self, node: ast.Subscript) -> None:
        owner_chain = self._collector._infer_expr_chain(node.value)
        if owner_chain:
            self.chain = f"{owner_chain}|[]"

    def visit_IfExp(self, node: ast.IfExp) -> None:
        self.chain = self._collector._infer_expr_chain(
            node.body
        ) or self._collector._infer_expr_chain(node.orelse)


class _AttrAccessProbe(ShallowAstNodeProbe):
    def __init__(self) -> None:
        self.matches: list[tuple[ast.expr, str]] = []

    def visit_Attribute(self, node: ast.Attribute) -> None:
        self.matches.append((node.value, node.attr))


class _RosterKeyProbe(ShallowAstNodeProbe):
    def __init__(self, collector: _ReferenceAndFieldCollector) -> None:
        self._collector = collector
        self.keys: list[str] = []

    def visit_Constant(self, node: ast.Constant) -> None:
        self.keys.extend(_constant_str_values(node))

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr in _MEMBER_ROSTER_ATTR_NAMES:
            dotted = _dotted_name(node.value)
            if dotted:
                resolved = self._collector._resolve_type_symbol(dotted) or dotted
                self.keys.append(f"@member:{resolved}")


class _IsinstanceNarrowProbe(ShallowAstNodeProbe):
    def __init__(self, collector: _ReferenceAndFieldCollector) -> None:
        self._collector = collector
        self.var_name = ""
        self.narrow_type = ""

    def visit_Call(self, node: ast.Call) -> None:
        if _bare_name_id(node.func) != "isinstance" or len(node.args) != 2:
            return
        var_name = _bare_name_id(node.args[0])
        if not var_name:
            return
        narrow_type = self._collector._type_from_annotation(node.args[1])
        if narrow_type:
            self.var_name = var_name
            self.narrow_type = narrow_type


class _EnumerateCallProbe(ShallowAstNodeProbe):
    def __init__(self) -> None:
        self.is_enumerate = False

    def visit_Call(self, node: ast.Call) -> None:
        self.is_enumerate = _bare_name_id(node.func) == "enumerate"


class _LambdaNodeProbe(ShallowAstNodeProbe):
    def __init__(self) -> None:
        self.lambdas: list[ast.Lambda] = []

    def visit_Lambda(self, node: ast.Lambda) -> None:
        self.lambdas.append(node)


class _DottedOwnerProbe(ShallowAstNodeProbe):
    def __init__(self) -> None:
        self.is_dotted_owner = False

    def visit_Name(self, node: ast.Name) -> None:
        del node
        self.is_dotted_owner = True

    def visit_Attribute(self, node: ast.Attribute) -> None:
        del node
        self.is_dotted_owner = True


class _PrecollectModuleProbe(ShallowAstNodeProbe):
    """Pre-collect top-level function return annotations and module global types."""

    def __init__(self, collector: _ReferenceAndFieldCollector) -> None:
        self._collector = collector

    def _record_fn(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        for ann in declared_annotations(node):
            val_t = self._collector._type_from_annotation(ann)
            elem_t = self._collector._elem_type_from_annotation(ann)
            if val_t or elem_t:
                self._collector._local_return_types[node.name] = (val_t, elem_t)
                self._collector.module_func_types[node.name] = (val_t, elem_t)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._record_fn(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._record_fn(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        ident = _bare_name_id(node.target)
        if not ident:
            return
        val_t = self._collector._type_from_annotation(node.annotation)
        elem_t = self._collector._elem_type_from_annotation(node.annotation)
        if val_t or elem_t:
            self._collector.module_func_types[ident] = (val_t, elem_t)


class _ClassBodyPrecollectProbe(ShallowAstNodeProbe):
    """Pre-collect a class's annotated fields, properties, and method return types."""

    def __init__(
        self,
        collector: _ReferenceAndFieldCollector,
        member_types: dict[str, tuple[str, str]],
    ) -> None:
        self._collector = collector
        self._member_types = member_types

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        field_name = _bare_name_id(node.target)
        if not field_name:
            return
        val_t = self._collector._type_from_annotation(node.annotation)
        elem_t = self._collector._elem_type_from_annotation(node.annotation)
        if val_t or elem_t:
            self._member_types[field_name] = (val_t, elem_t)

    def _record_method(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        for ret_ann in declared_annotations(node):
            val_t = self._collector._type_from_annotation(ret_ann)
            elem_t = self._collector._elem_type_from_annotation(ret_ann)
            if val_t or elem_t:
                self._member_types[node.name] = (val_t, elem_t)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._record_method(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._record_method(node)


class _ClassBodyVisitProbe(ShallowAstNodeProbe):
    def __init__(
        self,
        collector: _ReferenceAndFieldCollector,
        class_name: str,
        class_fqn: str,
    ) -> None:
        self._collector = collector
        self._class_name = class_name
        self._class_fqn = class_fqn

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        field_name = _bare_name_id(node.target)
        if field_name:
            self._collector._add_field(
                field_name,
                line=node.lineno,
                mode="declare",
                owner_hint=self._class_name,
                receiver_type=self._class_fqn,
            )
            self._collector.visit(node.annotation)
            for val in optional_values(node):
                self._collector.visit(val)
        else:
            self._collector.visit(node)

    def _visit_maybe_property(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        if any(_is_property_decorator(d) for d in node.decorator_list):
            self._collector._add_field(
                node.name,
                line=node.lineno,
                mode="declare",
                owner_hint=self._class_name,
                receiver_type=self._class_fqn,
            )
        self._collector.visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_maybe_property(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_maybe_property(node)

    def generic_visit(self, node: ast.AST) -> None:
        self._collector.visit(node)


class _SpecialBuiltinCallHandler(ABC, metaclass=AutoRegisterMeta):
    """Nominal family handling special bare-name Python calls during AST collection."""

    __registry__: ClassVar[dict[str, type[_SpecialBuiltinCallHandler]]]
    __registry_key__: ClassVar[str] = "call_name"
    call_name: ClassVar[str]

    @classmethod
    @abstractmethod
    def handle(
        cls,
        collector: _ReferenceAndFieldCollector,
        call_node: ast.Call,
    ) -> bool:
        """Return True if the call is fully handled and needs no generic symbol ref."""


class _TypeTestBuiltinCallHandler(_SpecialBuiltinCallHandler):
    @classmethod
    def handle(
        cls,
        collector: _ReferenceAndFieldCollector,
        call_node: ast.Call,
    ) -> bool:
        if len(call_node.args) >= 2:
            collector._record_type_test(call_node.args[1], call_node.lineno)
            return True
        return False


class _IsInstanceCallHandler(_TypeTestBuiltinCallHandler):
    call_name = "isinstance"


class _IsSubclassCallHandler(_TypeTestBuiltinCallHandler):
    call_name = "issubclass"


class _AttrAccessBuiltinCallHandler(_SpecialBuiltinCallHandler):
    access_mode: ClassVar[str]

    @classmethod
    def handle(
        cls,
        collector: _ReferenceAndFieldCollector,
        call_node: ast.Call,
    ) -> bool:
        if len(call_node.args) < 2:
            return False
        for attr_name in _constant_str_values(call_node.args[1]):
            if attr_name:
                recv_type, recv_chain = collector._receiver_type_and_chain(
                    call_node.args[0]
                )
                collector._add_field(
                    attr_name,
                    line=call_node.lineno,
                    mode=cls.access_mode,
                    owner_hint=_compact_expr_label(call_node.args[0]),
                    receiver_type=recv_type,
                    receiver_chain=recv_chain,
                )
        return True


class _GetAttrCallHandler(_AttrAccessBuiltinCallHandler):
    call_name = "getattr"
    access_mode = "read"


class _HasAttrCallHandler(_AttrAccessBuiltinCallHandler):
    call_name = "hasattr"
    access_mode = "read"


class _SetAttrCallHandler(_AttrAccessBuiltinCallHandler):
    call_name = "setattr"
    access_mode = "write"


class _SetRosterBuiltinCallHandler(_SpecialBuiltinCallHandler):
    @classmethod
    def handle(
        cls,
        collector: _ReferenceAndFieldCollector,
        call_node: ast.Call,
    ) -> bool:
        if len(call_node.args) != 1:
            return False
        seq = _SequenceEltsProbe()
        seq.visit(call_node.args[0])
        if not seq.is_sequence:
            return False
        collector._record_roster(
            call_node,
            lineno=call_node.lineno,
            container_kind=cls.call_name,
            key_nodes=seq.elts,
        )
        collector._covered_roster_ids.add(id(call_node.args[0]))
        return True


class _FrozenSetCallHandler(_SetRosterBuiltinCallHandler):
    call_name = "frozenset"


class _SetCallHandler(_SetRosterBuiltinCallHandler):
    call_name = "set"


class _KeyLambdaBuiltinCallHandler(_SpecialBuiltinCallHandler):
    @classmethod
    def handle(
        cls,
        collector: _ReferenceAndFieldCollector,
        call_node: ast.Call,
    ) -> bool:
        if call_node.args:
            collector._hint_key_lambda(call_node.args[0], call_node.keywords)
        return False


class _SortedCallHandler(_KeyLambdaBuiltinCallHandler):
    call_name = "sorted"


class _MinCallHandler(_KeyLambdaBuiltinCallHandler):
    call_name = "min"


class _MaxCallHandler(_KeyLambdaBuiltinCallHandler):
    call_name = "max"


class _FirstLambdaBuiltinCallHandler(_SpecialBuiltinCallHandler):
    @classmethod
    def handle(
        cls,
        collector: _ReferenceAndFieldCollector,
        call_node: ast.Call,
    ) -> bool:
        if len(call_node.args) >= 2:
            collector._hint_lambda_arg(call_node.args[0], call_node.args[1])
        return False


class _MapCallHandler(_FirstLambdaBuiltinCallHandler):
    call_name = "map"


class _FilterCallHandler(_FirstLambdaBuiltinCallHandler):
    call_name = "filter"


class _CallFuncDispatchProbe(ShallowAstNodeProbe):
    def __init__(
        self,
        collector: _ReferenceAndFieldCollector,
        call_node: ast.Call,
    ) -> None:
        self._collector = collector
        self._call = call_node

    def visit_Name(self, node: ast.Name) -> None:
        fn_name = node.id
        line = self._call.lineno
        self._collector._add_call(fn_name, fn_name, line=line, expr=f"{fn_name}(...)")
        handler = _SpecialBuiltinCallHandler.__registry__.get(fn_name)
        if handler is not None and handler.handle(self._collector, self._call):
            return
        resolved = self._collector._resolve_head(fn_name)
        if resolved:
            self._collector._add_ref(
                resolved, line=line, role="call", expr=f"{fn_name}(...)"
            )
            self._collector._mark_covered_dotted(self._call.func)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        owner_label = _compact_expr_label(node.value)
        callee_dotted = f"{owner_label}.{node.attr}"
        line = self._call.lineno
        self._collector._add_call(
            node.attr,
            callee_dotted,
            line=line,
            expr=f"{callee_dotted}(...)",
        )
        dotted = _dotted_name(self._call.func)
        if dotted:
            head, sep, rest = dotted.partition(".")
            resolved = self._collector._resolve_head(head)
            if resolved:
                target = f"{resolved}.{rest}" if sep else resolved
                self._collector._add_ref(
                    target,
                    line=line,
                    role="call",
                    expr=f"{dotted}(...)",
                )
                self._collector._mark_covered_dotted(self._call.func)


class _TypeTestArgProbe(_TupleDescentProbe):
    def __init__(self, collector: _ReferenceAndFieldCollector, line: int) -> None:
        self._collector = collector
        self._line = line

    def visit_Name(self, node: ast.Name) -> None:
        resolved = self._collector._resolve_head(node.id)
        if resolved:
            self._collector._add_ref(
                resolved, line=self._line, role="type_test", expr=node.id
            )
            self._collector._mark_covered_dotted(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        dotted = _dotted_name(node)
        if dotted:
            head, sep, rest = dotted.partition(".")
            resolved = self._collector._resolve_head(head)
            if resolved:
                target = f"{resolved}.{rest}" if sep else resolved
                self._collector._add_ref(
                    target, line=self._line, role="type_test", expr=dotted
                )
                self._collector._mark_covered_dotted(node)

    def visit_BinOp(self, node: ast.BinOp) -> None:
        op_probe = _BitOrOpProbe()
        op_probe.visit(node.op)
        if op_probe.is_bitor:
            self.visit(node.left)
            self.visit(node.right)


def _bind_target_var_or_self_field(
    collector: _ReferenceAndFieldCollector,
    target: ast.expr,
    inferred_type: str,
    elem_type: str = "",
    expr_chain: str = "",
) -> None:
    ident = _bare_name_id(target)
    if ident:
        collector._bind_var_type(ident, inferred_type, elem_type, expr_chain)
        return
    if not inferred_type and not elem_type:
        return
    attr_probe = _AttrAccessProbe()
    attr_probe.visit(target)
    for owner, attr in attr_probe.matches:
        if _bare_name_id(owner) == "self":
            cur_cls = collector._current_class_fqn()
            if cur_cls:
                member_map = collector._class_member_types.setdefault(cur_cls, {})
                existing = member_map.get(attr, ("", ""))
                member_map[attr] = (
                    existing[0] or inferred_type,
                    existing[1] or elem_type,
                )


def _is_enumerate_call(node: ast.expr) -> bool:
    probe = _EnumerateCallProbe()
    probe.visit(node)
    return probe.is_enumerate


class _FormattedPartProbe(ShallowAstNodeProbe):
    """Inspect one element of an `ast.JoinedStr` (literal text vs formatted value)."""

    def __init__(self, collector: _ReferenceAndFieldCollector) -> None:
        self._collector = collector
        self.literal_parts: list[str] = []
        self.preview_parts: list[str] = []
        self.refs: list[str] = []

    def visit_Constant(self, node: ast.Constant) -> None:
        for raw in _constant_str_values(node):
            self.literal_parts.append(raw)
            self.preview_parts.append(raw)

    def visit_FormattedValue(self, node: ast.FormattedValue) -> None:
        self.preview_parts.append("{" + _compact_expr_label(node.value, max_len=36) + "}")
        for key in self._collector._extract_roster_key(node.value):
            if key.startswith("@member:"):
                self.refs.append(key)


class _DocstringConstantIdProbe(ShallowAstNodeProbe):
    """Record the `id()` of a leading docstring `Expr(Constant)` node."""

    def __init__(self, target_ids: set[int]) -> None:
        self._target_ids = target_ids

    def visit_Expr(self, node: ast.Expr) -> None:
        if _constant_str_values(node.value):
            self._target_ids.add(id(node.value))


class _ReferenceAndFieldCollector(ast.NodeVisitor):
    """Single-pass AST collector for cross-module refs, typed field accesses, calls, rosters, and argv builders."""

    def __init__(
        self,
        *,
        module_name: str,
        top_bindings: Mapping[str, str],
        local_top_level: frozenset[str],
        local_class_names: frozenset[str] = frozenset(),
    ) -> None:
        self._module_name = module_name
        self._top_bindings = top_bindings
        self._local_top_level = local_top_level
        self._local_class_names = local_class_names
        self._scope_stack: list[str] = []
        self._class_stack: list[str] = []
        self._local_imports: dict[str, str] = {}
        self._local_bound_stack: list[frozenset[str]] = []
        self._var_type_stack: list[dict[str, str]] = [{}]
        self._var_elem_type_stack: list[dict[str, str]] = [{}]
        self._var_chain_stack: list[dict[str, str]] = [{}]
        self._class_member_types: dict[str, dict[str, tuple[str, str]]] = {}
        self._local_return_types: dict[str, tuple[str, str]] = {}
        self._lambda_arg_hints: dict[int, tuple[str, str]] = {}
        self._covered_ref_node_ids: set[int] = set()
        self._covered_roster_ids: set[int] = set()
        self._covered_argv_ids: set[int] = set()
        self._docstring_const_ids: set[int] = set()
        self._argparse_decl_depth: int = 0
        self._joined_str_depth: int = 0
        self._loop_depth: int = 0
        self.references: list[ReferenceSiteTuple] = []
        self.field_accesses: list[FieldAccessTuple] = []
        self.call_sites: list[CallSiteTuple] = []
        self.rosters: list[FamilyRosterTuple] = []
        self.argv_builders: list[ArgvBuilderTuple] = []
        self.module_func_types: dict[str, tuple[str, str]] = {}

    def _mark_leading_docstring(self, body: Sequence[ast.stmt]) -> None:
        if body:
            _DocstringConstantIdProbe(self._docstring_const_ids).visit(body[0])

    def precollect_module(self, tree: ast.Module) -> None:
        self._mark_leading_docstring(tree.body)
        probe = _PrecollectModuleProbe(self)
        for stmt in tree.body:
            probe.visit(stmt)

    def class_member_type_rows(self, cls_fqn: str) -> tuple[MemberTypeTuple, ...]:
        member_map = self._class_member_types.get(cls_fqn)
        if not member_map:
            return ()
        return tuple(
            (name, val_t, elem_t)
            for name, (val_t, elem_t) in sorted(member_map.items())
            if val_t or elem_t
        )

    def module_func_type_rows(self) -> tuple[MemberTypeTuple, ...]:
        return tuple(
            (name, val_t, elem_t)
            for name, (val_t, elem_t) in sorted(self.module_func_types.items())
            if val_t or elem_t
        )

    def _scope(self) -> str:
        if not self._scope_stack:
            return self._module_name
        return f"{self._module_name}.{'.'.join(self._scope_stack)}"

    def _current_class_fqn(self) -> str:
        if not self._class_stack:
            return ""
        return f"{self._module_name}.{'.'.join(self._class_stack)}"

    def _lookup_local_class_member_val(self, cls_fqn: str, attr: str) -> str:
        return self._class_member_types.get(cls_fqn, {}).get(attr, ("", ""))[0]

    def _lookup_local_class_member_elem(self, cls_fqn: str, attr: str) -> str:
        return self._class_member_types.get(cls_fqn, {}).get(attr, ("", ""))[1]

    def _resolve_head(self, name: str) -> str:
        if name in self._local_imports:
            return self._local_imports[name]
        if any(name in frame for frame in self._local_bound_stack):
            return ""
        if name in self._top_bindings:
            return self._top_bindings[name]
        if name in self._local_top_level:
            return f"{self._module_name}.{name}"
        return ""

    def _resolve_type_symbol(self, dotted: str) -> str:
        if not dotted:
            return ""
        tail = dotted.rsplit(".", 1)[-1]
        if tail in _NON_CLASS_TYPE_NAMES:
            return ""
        head, sep, rest = dotted.partition(".")
        if head in self._local_imports:
            bound = self._local_imports[head]
            return f"{bound}.{rest}" if sep else bound
        if head in self._top_bindings:
            bound = self._top_bindings[head]
            return f"{bound}.{rest}" if sep else bound
        if head in self._local_top_level:
            return f"{self._module_name}.{dotted}"
        return dotted if _looks_like_class_identifier(tail) else ""

    def _type_from_string_annotation(self, text: str) -> str:
        stripped = text.strip()
        if not stripped or len(stripped) > 160:
            return ""
        try:
            parsed = ast.parse(stripped, mode="eval")
        except SyntaxError:
            return ""
        return self._type_from_annotation(parsed.body)

    def _elem_type_from_string_annotation(self, text: str) -> str:
        stripped = text.strip()
        if not stripped or len(stripped) > 160:
            return ""
        try:
            parsed = ast.parse(stripped, mode="eval")
        except SyntaxError:
            return ""
        return self._elem_type_from_annotation(parsed.body)

    def _type_from_annotation(self, ann: ast.expr) -> str:
        probe = _AnnotationTypeProbe(self)
        probe.visit(ann)
        return probe.result

    def _elem_type_from_annotation(self, ann: ast.expr) -> str:
        probe = _AnnotationElemTypeProbe(self)
        probe.visit(ann)
        return probe.result

    def _push_type_frame(
        self,
        var_types: dict[str, str] | None = None,
        elem_types: dict[str, str] | None = None,
        var_chains: dict[str, str] | None = None,
    ) -> None:
        self._var_type_stack.append(dict(var_types) if var_types else {})
        self._var_elem_type_stack.append(dict(elem_types) if elem_types else {})
        self._var_chain_stack.append(dict(var_chains) if var_chains else {})

    def _pop_type_frame(self) -> None:
        self._var_type_stack.pop()
        self._var_elem_type_stack.pop()
        self._var_chain_stack.pop()

    def _lookup_var_type(self, name: str) -> str:
        for frame in reversed(self._var_type_stack):
            found = frame.get(name)
            if found:
                return found
        return ""

    def _lookup_var_elem_type(self, name: str) -> str:
        for frame in reversed(self._var_elem_type_stack):
            found = frame.get(name)
            if found:
                return found
        return ""

    def _lookup_var_chain(self, name: str) -> str:
        for frame in reversed(self._var_chain_stack):
            found = frame.get(name)
            if found:
                return found
        return ""

    def _bind_var_type(
        self,
        name: str,
        resolved_type: str,
        elem_type: str = "",
        expr_chain: str = "",
    ) -> None:
        if resolved_type:
            self._var_type_stack[-1][name] = resolved_type
            self._var_chain_stack[-1].pop(name, None)
        elif expr_chain:
            self._var_chain_stack[-1][name] = expr_chain
        if elem_type:
            self._var_elem_type_stack[-1][name] = elem_type

    def _infer_expr_type(self, expr: ast.expr) -> str:
        probe = _ExprTypeProbe(self)
        probe.visit(expr)
        return probe.result

    def _infer_iter_elem_type(self, iter_expr: ast.expr) -> str:
        probe = _IterElemTypeProbe(self)
        probe.visit(iter_expr)
        return probe.result

    def _infer_expr_chain(self, expr: ast.expr) -> str:
        probe = _ExprChainProbe(self)
        probe.visit(expr)
        return probe.chain

    def _receiver_type_and_chain(self, expr: ast.expr) -> tuple[str, str]:
        local_type = self._infer_expr_type(expr)
        if local_type:
            return local_type, ""
        return "", self._infer_expr_chain(expr)

    def _infer_iter_elem_type_or_chain(self, iter_expr: ast.expr) -> tuple[str, str]:
        elem_type = self._infer_iter_elem_type(iter_expr)
        if elem_type:
            return elem_type, ""
        chain = self._infer_expr_chain(iter_expr)
        if not chain:
            return "", ""
        if chain.startswith("@E:"):
            return chain[3:], ""
        return "", f"{chain}|[]"

    def _hint_lambda_arg(self, maybe_lambda: ast.expr, iter_expr: ast.expr) -> None:
        probe = _LambdaNodeProbe()
        probe.visit(maybe_lambda)
        if not probe.lambdas:
            return
        elem_type, elem_chain = self._infer_iter_elem_type_or_chain(iter_expr)
        if elem_type or elem_chain:
            self._lambda_arg_hints[id(probe.lambdas[0])] = (elem_type, elem_chain)

    def _hint_key_lambda(
        self,
        iter_expr: ast.expr,
        keywords: Sequence[ast.keyword],
    ) -> None:
        for kw in keywords:
            if kw.arg == "key":
                self._hint_lambda_arg(kw.value, iter_expr)

    def _extract_roster_key(self, node: ast.expr) -> tuple[str, ...]:
        probe = _RosterKeyProbe(self)
        probe.visit(node)
        return tuple(probe.keys)

    def _record_roster(
        self,
        node: ast.AST,
        *,
        lineno: int,
        container_kind: str,
        key_nodes: Sequence[ast.expr | None],
    ) -> None:
        if id(node) in self._covered_roster_ids:
            return
        if len(key_nodes) < 2 or len(key_nodes) > _MAX_ROSTER_LITERAL_ITEMS:
            return
        keys: list[str] = []
        seen: set[str] = set()
        for item in key_nodes:
            if not item:
                return
            extracted = self._extract_roster_key(item)
            if not extracted:
                if container_kind != "dict":
                    return
                continue
            key_val = extracted[0]
            if key_val not in seen:
                seen.add(key_val)
                keys.append(key_val)
        if len(keys) >= 2:
            self._covered_roster_ids.add(id(node))
            self.rosters.append((lineno, self._scope(), container_kind, tuple(keys)))

    def _mark_covered_dotted(self, node: ast.expr) -> None:
        for descendant in ast.walk(node):
            self._covered_ref_node_ids.add(id(descendant))

    def _add_ref(self, target: str, *, line: int, role: str, expr: str) -> None:
        self.references.append((target, line, self._scope(), role, expr))

    def _add_field(
        self,
        field_name: str,
        *,
        line: int,
        mode: str,
        owner_hint: str,
        receiver_type: str = "",
        receiver_chain: str = "",
    ) -> None:
        self.field_accesses.append(
            (
                field_name,
                line,
                self._scope(),
                mode,
                owner_hint,
                self._loop_depth,
                receiver_type,
                receiver_chain,
            )
        )

    def _add_call(
        self,
        callee_leaf: str,
        callee_dotted: str,
        *,
        line: int,
        expr: str,
    ) -> None:
        self.call_sites.append(
            (callee_leaf, callee_dotted, line, self._scope(), self._loop_depth, expr)
        )

    def _bind_loop_target(self, target: ast.expr, iter_expr: ast.expr) -> None:
        elem_type, elem_chain = self._infer_iter_elem_type_or_chain(iter_expr)
        if not elem_type and not elem_chain:
            return
        ident = _bare_name_id(target)
        if ident:
            self._bind_var_type(ident, elem_type, "", elem_chain)
            return
        if _is_enumerate_call(iter_expr):
            seq = _SequenceEltsProbe()
            seq.visit(target)
            if len(seq.elts) == 2:
                val_ident = _bare_name_id(seq.elts[1])
                if val_ident:
                    self._bind_var_type(val_ident, elem_type, "", elem_chain)

    def _visit_comprehension(
        self,
        generators: Sequence[ast.comprehension],
        value_nodes: Sequence[ast.expr],
    ) -> None:
        pushed = 0
        for gen in generators:
            self.visit(gen.iter)
            self._loop_depth += 1
            comp_bound: set[str] = set()
            _collect_bound_targets(gen.target, comp_bound)
            self._local_bound_stack.append(frozenset(comp_bound))
            self._push_type_frame()
            self._bind_loop_target(gen.target, gen.iter)
            pushed += 1
            self.visit(gen.target)
            for cond in gen.ifs:
                self.visit(cond)
        for value_node in value_nodes:
            self.visit(value_node)
        for _ in range(pushed):
            self._local_bound_stack.pop()
            self._pop_type_frame()
        self._loop_depth -= len(generators)

    def _visit_for_loop(self, node: ast.For | ast.AsyncFor) -> None:
        self.visit(node.iter)
        self._loop_depth += 1
        self._push_type_frame()
        self._bind_loop_target(node.target, node.iter)
        self.visit(node.target)
        self._mark_leading_docstring(node.body)
        for stmt in node.body:
            self.visit(stmt)
        self._pop_type_frame()
        for stmt in node.orelse:
            self.visit(stmt)
        self._loop_depth -= 1

    def visit_For(self, node: ast.For) -> None:
        self._visit_for_loop(node)

    def visit_AsyncFor(self, node: ast.AsyncFor) -> None:
        self._visit_for_loop(node)

    def visit_While(self, node: ast.While) -> None:
        self._loop_depth += 1
        self.visit(node.test)
        self._mark_leading_docstring(node.body)
        for stmt in node.body:
            self.visit(stmt)
        for stmt in node.orelse:
            self.visit(stmt)
        self._loop_depth -= 1

    def visit_If(self, node: ast.If) -> None:
        self.visit(node.test)
        narrow_probe = _IsinstanceNarrowProbe(self)
        narrow_probe.visit(node.test)
        if narrow_probe.var_name:
            self._push_type_frame(
                var_types={narrow_probe.var_name: narrow_probe.narrow_type}
            )
            for stmt in node.body:
                self.visit(stmt)
            self._pop_type_frame()
        else:
            for stmt in node.body:
                self.visit(stmt)
        for stmt in node.orelse:
            self.visit(stmt)

    def visit_Assign(self, node: ast.Assign) -> None:
        self.visit(node.value)
        inferred_type, inferred_chain = self._receiver_type_and_chain(node.value)
        inferred_elem = self._infer_iter_elem_type(node.value)
        for target in node.targets:
            _bind_target_var_or_self_field(
                self,
                target,
                inferred_type,
                inferred_elem,
                inferred_chain,
            )
            if not self._scope_stack and (inferred_type or inferred_elem):
                ident = _bare_name_id(target)
                if ident and ident not in self.module_func_types:
                    self.module_func_types[ident] = (inferred_type, inferred_elem)
            self.visit(target)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        ann_type = self._type_from_annotation(node.annotation)
        elem_type = self._elem_type_from_annotation(node.annotation)
        inferred_chain = ""
        for val_expr in optional_values(node):
            self.visit(val_expr)
            if not ann_type:
                ann_type, inferred_chain = self._receiver_type_and_chain(val_expr)
            if not elem_type:
                elem_type = self._infer_iter_elem_type(val_expr)
        _bind_target_var_or_self_field(
            self,
            node.target,
            ann_type,
            elem_type,
            inferred_chain,
        )
        self.visit(node.annotation)
        self.visit(node.target)

    def visit_NamedExpr(self, node: ast.NamedExpr) -> None:
        self.visit(node.value)
        inferred_type, inferred_chain = self._receiver_type_and_chain(node.value)
        if inferred_type or inferred_chain:
            self._bind_var_type(node.target.id, inferred_type, "", inferred_chain)
        self.visit(node.target)

    def visit_Dict(self, node: ast.Dict) -> None:
        self._record_roster(
            node, lineno=node.lineno, container_kind="dict", key_nodes=node.keys
        )
        self.generic_visit(node)

    def visit_Set(self, node: ast.Set) -> None:
        self._record_roster(
            node, lineno=node.lineno, container_kind="set", key_nodes=node.elts
        )
        self.generic_visit(node)

    def _compact_argv_preview(self, text: str) -> str:
        collapsed = " ".join(text.split())
        if len(collapsed) <= 116:
            return collapsed
        return f"{collapsed[:113]}..."

    @staticmethod
    def _argv_sequence_qualifies(
        *,
        elt_count: int,
        flag_count: int,
        has_refs: bool,
        has_runner: bool,
    ) -> bool:
        if flag_count >= 2:
            return True
        if has_runner and has_refs:
            return True
        if flag_count == 0:
            return False
        if elt_count >= 3:
            return True
        return has_refs or has_runner

    @staticmethod
    def _fstring_cmd_qualifies(
        *,
        flag_count: int,
        has_refs: bool,
        has_scripts: bool,
        has_runner: bool,
        has_part_refs: bool,
    ) -> bool:
        if flag_count >= 2:
            return True
        if flag_count > 0 and (has_refs or has_runner):
            return True
        return has_scripts and (has_runner or has_part_refs)

    @staticmethod
    def _is_cli_module_token(raw: str) -> bool:
        return bool(raw) and not raw.startswith("-")

    def _should_skip_str_cmd(self, node: ast.Constant) -> bool:
        if self._argparse_decl_depth > 0 or self._joined_str_depth > 0:
            return True
        return id(node) in self._docstring_const_ids

    def _record_argv_sequence(
        self,
        node: ast.Tuple | ast.List,
        *,
        kind: str,
    ) -> None:
        if self._argparse_decl_depth > 0 or id(node) in self._covered_argv_ids:
            return
        if len(node.elts) < 2 or len(node.elts) > 64:
            return
        flags: list[str] = []
        refs: list[str] = []
        preview_tokens: list[str] = []
        has_runner = False
        prev_was_dash_m = False
        for idx, elt in enumerate(node.elts):
            const_strs = _constant_str_values(elt)
            if const_strs:
                raw = const_strs[0]
                preview_tokens.append(raw)
                flags.extend(extract_cli_flags(raw))
                refs.extend(extract_cli_scripts(raw))
                if prev_was_dash_m and self._is_cli_module_token(raw):
                    refs.append(f"-m {raw}")
                prev_was_dash_m = raw == "-m"
                if idx == 0:
                    base = raw.rsplit("/", 1)[-1]
                    if base in _CLI_RUNNER_TOKENS or has_cli_runner_token(raw):
                        has_runner = True
                continue
            prev_was_dash_m = False
            label = _compact_expr_label(elt, max_len=32)
            preview_tokens.append("{" + label + "}")
            if idx == 0 and label in ("sys.executable", "executable"):
                has_runner = True
            for key in self._extract_roster_key(elt):
                if key.startswith("@member:"):
                    refs.append(key)
        unique_flags = tuple(sorted(set(flags)))
        unique_refs = tuple(dict.fromkeys(refs))
        if not self._argv_sequence_qualifies(
            elt_count=len(node.elts),
            flag_count=len(unique_flags),
            has_refs=bool(unique_refs),
            has_runner=has_runner,
        ):
            return
        self._covered_argv_ids.add(id(node))
        self.argv_builders.append(
            (
                node.lineno,
                self._scope(),
                kind,
                unique_flags,
                unique_refs,
                self._compact_argv_preview(" ".join(preview_tokens)),
            )
        )

    def visit_JoinedStr(self, node: ast.JoinedStr) -> None:
        if self._argparse_decl_depth == 0 and self._joined_str_depth == 0:
            part_probe = _FormattedPartProbe(self)
            for part in node.values:
                part_probe.visit(part)
            literal_text = " ".join(part_probe.literal_parts)
            flags = extract_cli_flags(literal_text)
            scripts = extract_cli_scripts(literal_text)
            refs = tuple(dict.fromkeys((*scripts, *part_probe.refs)))
            runner = has_cli_runner_token(literal_text)
            if self._fstring_cmd_qualifies(
                flag_count=len(flags),
                has_refs=bool(refs),
                has_scripts=bool(scripts),
                has_runner=runner,
                has_part_refs=bool(part_probe.refs),
            ):
                self.argv_builders.append(
                    (
                        node.lineno,
                        self._scope(),
                        "fstring_cmd",
                        flags,
                        refs,
                        self._compact_argv_preview("".join(part_probe.preview_parts)),
                    )
                )
        self._joined_str_depth += 1
        self.generic_visit(node)
        self._joined_str_depth -= 1

    def visit_Constant(self, node: ast.Constant) -> None:
        if self._should_skip_str_cmd(node):
            return
        for raw in _constant_str_values(node):
            if len(raw) < 12 or len(raw) > 2000:
                continue
            flags = extract_cli_flags(raw)
            if len(flags) < 2:
                continue
            scripts = extract_cli_scripts(raw)
            if not scripts and not has_cli_runner_token(raw):
                continue
            self.argv_builders.append(
                (
                    node.lineno,
                    self._scope(),
                    "str_cmd",
                    flags,
                    scripts,
                    self._compact_argv_preview(raw),
                )
            )

    def visit_Tuple(self, node: ast.Tuple) -> None:
        self._record_roster(
            node, lineno=node.lineno, container_kind="tuple", key_nodes=node.elts
        )
        self._record_argv_sequence(node, kind="tuple_argv")
        self.generic_visit(node)

    def visit_List(self, node: ast.List) -> None:
        self._record_roster(
            node, lineno=node.lineno, container_kind="list", key_nodes=node.elts
        )
        self._record_argv_sequence(node, kind="list_argv")
        self.generic_visit(node)

    def visit_ListComp(self, node: ast.ListComp) -> None:
        self._visit_comprehension(node.generators, (node.elt,))

    def visit_SetComp(self, node: ast.SetComp) -> None:
        self._visit_comprehension(node.generators, (node.elt,))

    def visit_GeneratorExp(self, node: ast.GeneratorExp) -> None:
        self._visit_comprehension(node.generators, (node.elt,))

    def visit_DictComp(self, node: ast.DictComp) -> None:
        self._visit_comprehension(node.generators, (node.key, node.value))

    def visit_Import(self, node: ast.Import) -> None:
        if self._scope_stack:
            for alias in node.names:
                local = alias.asname or alias.name.split(".", 1)[0]
                self._local_imports[local] = (
                    alias.name if alias.asname else alias.name.split(".", 1)[0]
                )

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if self._scope_stack:
            for mod in import_modules(node):
                for alias in node.names:
                    if "*" in alias.name:
                        continue
                    local = alias.asname or alias.name
                    self._local_imports[local] = f"{mod}.{alias.name}"

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        for dec in node.decorator_list:
            self.visit(dec)
        for base in node.bases:
            dotted = _dotted_name(base)
            if dotted:
                head, sep, rest = dotted.partition(".")
                resolved = self._resolve_head(head)
                if resolved:
                    target = f"{resolved}.{rest}" if sep else resolved
                    self._add_ref(target, line=base.lineno, role="base", expr=dotted)
                    self._mark_covered_dotted(base)
            self.visit(base)
        for kw in node.keywords:
            self.visit(kw.value)
        saved_depth = self._loop_depth
        saved_local_imports = dict(self._local_imports)
        self._loop_depth = 0
        self._scope_stack.append(node.name)
        self._class_stack.append(node.name)
        cur_cls_fqn = self._current_class_fqn()
        member_types = self._class_member_types.setdefault(cur_cls_fqn, {})
        precollect = _ClassBodyPrecollectProbe(self, member_types)
        for stmt in node.body:
            precollect.visit(stmt)
        self._mark_leading_docstring(node.body)
        body_probe = _ClassBodyVisitProbe(self, node.name, cur_cls_fqn)
        for stmt in node.body:
            body_probe.visit(stmt)
        self._class_stack.pop()
        self._scope_stack.pop()
        self._local_imports = saved_local_imports
        self._loop_depth = saved_depth

    def _visit_function(
        self,
        node: ast.FunctionDef | ast.AsyncFunctionDef,
    ) -> None:
        for dec in node.decorator_list:
            self.visit(dec)
        for default in node.args.defaults:
            self.visit(default)
        for kw_default in node.args.kw_defaults:
            if kw_default:
                self.visit(kw_default)
        param_types: dict[str, str] = {}
        param_elem_types: dict[str, str] = {}
        for arg in (
            *node.args.posonlyargs,
            *node.args.args,
            *node.args.kwonlyargs,
            *variadic_parameters(node.args),
        ):
            for annotation in declared_annotations(arg):
                self.visit(annotation)
                t_name = self._type_from_annotation(annotation)
                if t_name:
                    param_types[arg.arg] = t_name
                e_name = self._elem_type_from_annotation(annotation)
                if e_name:
                    param_elem_types[arg.arg] = e_name
        for annotation in declared_annotations(node):
            self.visit(annotation)
            ret_type = self._type_from_annotation(annotation)
            ret_elem = self._elem_type_from_annotation(annotation)
            if ret_type or ret_elem:
                self._local_return_types[node.name] = (ret_type, ret_elem)
        saved_depth = self._loop_depth
        saved_local_imports = dict(self._local_imports)
        local_names = ScopeBindingProjection.from_nodes(
            node.body,
            LEXICAL_SCOPE_BINDING_AUTHORITY.argument_names(node),
            node=node,
        ).local_names
        self._loop_depth = 0
        self._scope_stack.append(node.name)
        self._local_bound_stack.append(local_names)
        self._push_type_frame(var_types=param_types, elem_types=param_elem_types)
        self._mark_leading_docstring(node.body)
        for stmt in node.body:
            self.visit(stmt)
        self._pop_type_frame()
        self._local_bound_stack.pop()
        self._scope_stack.pop()
        self._local_imports = saved_local_imports
        self._loop_depth = saved_depth

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_function(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_function(node)

    def visit_Lambda(self, node: ast.Lambda) -> None:
        for default in node.args.defaults:
            self.visit(default)
        for kw_default in node.args.kw_defaults:
            if kw_default:
                self.visit(kw_default)
        hint = self._lambda_arg_hints.pop(id(node), ("", ""))
        var_types: dict[str, str] = {}
        var_chains: dict[str, str] = {}
        pos_args = (*node.args.posonlyargs, *node.args.args)
        if pos_args and (hint[0] or hint[1]):
            first_arg = pos_args[0].arg
            if hint[0]:
                var_types[first_arg] = hint[0]
            elif hint[1]:
                var_chains[first_arg] = hint[1]
        self._local_bound_stack.append(
            LEXICAL_SCOPE_BINDING_AUTHORITY.argument_names(node)
        )
        self._push_type_frame(var_types=var_types, var_chains=var_chains)
        self.visit(node.body)
        self._pop_type_frame()
        self._local_bound_stack.pop()

    def visit_Call(self, node: ast.Call) -> None:
        _CallFuncDispatchProbe(self, node).visit(node.func)
        is_argparse_decl = _name_or_attr_tail(node.func) in _ARGPARSE_DECL_CALL_NAMES
        if is_argparse_decl:
            self._argparse_decl_depth += 1
        self.generic_visit(node)
        if is_argparse_decl:
            self._argparse_decl_depth -= 1

    def _record_type_test(self, arg: ast.expr, line: int) -> None:
        _TypeTestArgProbe(self, line).visit(arg)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        ctx_probe = _CtxModeProbe()
        ctx_probe.visit(node.ctx)
        mode = "write" if ctx_probe.is_write else "read"
        owner_hint = _compact_expr_label(node.value)
        receiver_type, receiver_chain = self._receiver_type_and_chain(node.value)
        self._add_field(
            node.attr,
            line=node.lineno,
            mode=mode,
            owner_hint=owner_hint,
            receiver_type=receiver_type,
            receiver_chain=receiver_chain,
        )
        if id(node) not in self._covered_ref_node_ids:
            owner_probe = _DottedOwnerProbe()
            owner_probe.visit(node.value)
            if owner_probe.is_dotted_owner:
                dotted_owner = _dotted_name(node.value)
                if dotted_owner:
                    head, sep, rest = dotted_owner.partition(".")
                    resolved = self._resolve_head(head)
                    if resolved and not _is_receiver_param_name(head):
                        target = (
                            f"{resolved}.{rest}.{node.attr}"
                            if sep
                            else f"{resolved}.{node.attr}"
                        )
                        self._add_ref(
                            target,
                            line=node.lineno,
                            role="reference",
                            expr=f"{dotted_owner}.{node.attr}",
                        )
                        self._mark_covered_dotted(node)
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if id(node) in self._covered_ref_node_ids:
            return
        ctx_probe = _CtxModeProbe()
        ctx_probe.visit(node.ctx)
        if ctx_probe.is_load:
            if _is_receiver_param_name(node.id):
                return
            resolved = self._resolve_head(node.id)
            if resolved:
                self._add_ref(
                    resolved,
                    line=node.lineno,
                    role="reference",
                    expr=node.id,
                )


def _classify_import_roots(
    import_edges: Sequence[ImportEdgeTuple],
    repo_roots: frozenset[str],
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    top_internal: set[str] = set()
    all_internal: set[str] = set()
    top_external: set[str] = set()
    all_external: set[str] = set()
    for target_mod, _names, _line, is_top_level in import_edges:
        root_pkg = target_mod.split(".", 1)[0]
        if root_pkg in repo_roots:
            all_internal.add(target_mod)
            if is_top_level:
                top_internal.add(target_mod)
        elif root_pkg and root_pkg not in _STDLIB_ROOTS:
            all_external.add(root_pkg)
            if is_top_level:
                top_external.add(root_pkg)
    return (
        tuple(sorted(top_internal)),
        tuple(sorted(all_internal)),
        tuple(sorted(top_external)),
        tuple(sorted(all_external)),
    )


class _GuardTestProbe(ShallowAstNodeProbe):
    """Detect `TYPE_CHECKING` and `__name__ == '__main__'` branch guards."""

    _MAIN_COMPARE_TEXTS: ClassVar[frozenset[str]] = frozenset(
        ("__name__ == '__main__'", "'__main__' == __name__")
    )

    def __init__(self) -> None:
        self.is_guard = False

    def visit_Name(self, node: ast.Name) -> None:
        self.is_guard = node.id == "TYPE_CHECKING"

    def visit_Attribute(self, node: ast.Attribute) -> None:
        self.is_guard = node.attr == "TYPE_CHECKING"

    def visit_Compare(self, node: ast.Compare) -> None:
        self.is_guard = ast.unparse(node) in self._MAIN_COMPARE_TEXTS


def _is_guard_test(test: ast.expr) -> bool:
    probe = _GuardTestProbe()
    probe.visit(test)
    return probe.is_guard


class _PureDeclarationStmtProbe(ShallowAstNodeProbe):
    """Whether a statement inside a top-level `if` is a pure declaration."""

    def __init__(self) -> None:
        self.is_pure = False

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        del node
        self.is_pure = True

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        del node
        self.is_pure = True

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        del node
        self.is_pure = True

    def visit_TypeAlias(self, node: ast.TypeAlias) -> None:
        del node
        self.is_pure = True

    def visit_Pass(self, node: ast.Pass) -> None:
        del node
        self.is_pure = True

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        self.is_pure = bool(_bare_name_id(node.target))

    def visit_Assign(self, node: ast.Assign) -> None:
        self.is_pure = bool(node.targets) and all(
            bool(name := _bare_name_id(target)) and name != "__all__"
            for target in node.targets
        )

    def visit_If(self, node: ast.If) -> None:
        self.is_pure = _is_pure_declaration_if(node)


def _is_pure_declaration_stmt(stmt: ast.stmt) -> bool:
    probe = _PureDeclarationStmtProbe()
    probe.visit(stmt)
    return probe.is_pure


def _is_pure_declaration_if(stmt: ast.If) -> bool:
    if _is_guard_test(stmt.test):
        return False
    branch_stmts = (*stmt.body, *stmt.orelse)
    return bool(branch_stmts) and all(
        _is_pure_declaration_stmt(child) for child in branch_stmts
    )


class _TopLevelDeclarationFlattener(ShallowAstNodeProbe):
    """Flatten pure-declaration top-level `if` blocks while preserving guard refs."""

    def __init__(self) -> None:
        self.declarations: list[tuple[ast.stmt, tuple[str, ...]]] = []
        self._guard_free_names: tuple[str, ...] = ()

    def flatten(
        self, stmts: Sequence[ast.stmt], guard_free_names: tuple[str, ...] = ()
    ) -> None:
        previous = self._guard_free_names
        self._guard_free_names = guard_free_names
        try:
            for stmt in stmts:
                self.visit(stmt)
        finally:
            self._guard_free_names = previous

    def visit_If(self, node: ast.If) -> None:
        if _is_pure_declaration_if(node):
            next_guard = tuple(
                sorted({*self._guard_free_names, *_collect_free_names(node.test)})
            )
            self.flatten(node.body, next_guard)
            self.flatten(node.orelse, next_guard)
            return
        self.declarations.append((node, self._guard_free_names))

    def generic_visit(self, node: ast.AST) -> None:
        self.declarations.append((node, self._guard_free_names))  # type: ignore[arg-type]


def _iter_top_level_declaration_statements(
    stmts: Sequence[ast.stmt],
) -> tuple[tuple[ast.stmt, tuple[str, ...]], ...]:
    flattener = _TopLevelDeclarationFlattener()
    flattener.flatten(stmts)
    return tuple(flattener.declarations)


class _TopLevelNameProbe(ShallowAstNodeProbe):
    def __init__(self, names: set[str]) -> None:
        self._names = names

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._names.add(node.name)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._names.add(node.name)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._names.add(node.name)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        ident = _bare_name_id(node.target)
        if ident:
            self._names.add(ident)

    def visit_TypeAlias(self, node: ast.TypeAlias) -> None:
        ident = _bare_name_id(node.name)
        if ident:
            self._names.add(ident)

    def visit_Assign(self, node: ast.Assign) -> None:
        for target in node.targets:
            ident = _bare_name_id(target)
            if ident:
                self._names.add(ident)


class _ClassDefListProbe(ShallowAstNodeProbe):
    def __init__(self) -> None:
        self.class_defs: list[ast.ClassDef] = []

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self.class_defs.append(node)


class _TopLevelSymbolProbe(ShallowAstNodeProbe):
    def __init__(
        self,
        *,
        module_name: str,
        symbols: list[QuerySymbolRecord],
        seen_names: set[str],
        handler_ordinals: dict[str, int],
    ) -> None:
        self._module_name = module_name
        self._symbols = symbols
        self._seen = seen_names
        self._handler_ordinals = handler_ordinals
        self._guard_free_names: tuple[str, ...] = ()
        self._free_names: tuple[str, ...] = ()

    def visit_stmt(
        self,
        stmt: ast.stmt,
        guard_free_names: tuple[str, ...],
    ) -> None:
        free_names = _collect_free_names(stmt)
        if guard_free_names:
            free_names = tuple(sorted({*free_names, *guard_free_names}))
        self._guard_free_names = guard_free_names
        self._free_names = free_names
        self.visit(stmt)

    def _collect_class_symbols(
        self,
        cls_stmt: ast.ClassDef,
        prefix: str,
        guard_free_names: tuple[str, ...] = (),
    ) -> None:
        qual = f"{prefix}.{cls_stmt.name}" if prefix else cls_stmt.name
        if qual not in self._seen:
            self._seen.add(qual)
            bases_str = ", ".join(_expr_label(b) for b in cls_stmt.bases)
            sig = (
                f"class {cls_stmt.name}({bases_str})"
                if bases_str
                else f"class {cls_stmt.name}"
            )
            cls_free = _collect_free_names(cls_stmt)
            if guard_free_names:
                cls_free = tuple(sorted({*cls_free, *guard_free_names}))
            self._symbols.append(
                QuerySymbolRecord(
                    fqn=f"{self._module_name}.{qual}",
                    owner_module=self._module_name,
                    local_qualname=qual,
                    line_span=(cls_stmt.lineno, _node_end_line(cls_stmt)),
                    doc_summary=_first_docstring_line(cls_stmt),
                    decorator_names=tuple(
                        _decorator_label(d) for d in cls_stmt.decorator_list
                    ),
                    free_names=cls_free,
                    decl_kind="class",
                    call_sig=sig,
                    registered_owner="",
                )
            )
        nested = _ClassDefListProbe()
        for child in cls_stmt.body:
            nested.visit(child)
        for child_cls in nested.class_defs:
            self._collect_class_symbols(child_cls, qual)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._collect_class_symbols(node, "", self._guard_free_names)

    def _record_function(self, stmt: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        reg_owner = ""
        for dec in stmt.decorator_list:
            owner = _singledispatch_register_owner(dec)
            if owner:
                reg_owner = owner
                break
        qual = stmt.name
        if reg_owner and stmt.name == "_":
            self._handler_ordinals[reg_owner] += 1
            qual = f"{reg_owner}.__register_{self._handler_ordinals[reg_owner]}"
        if qual in self._seen:
            return
        self._seen.add(qual)
        kind_probe = _AsyncFnPrefixProbe()
        kind_probe.visit(stmt)
        self._symbols.append(
            QuerySymbolRecord(
                fqn=f"{self._module_name}.{qual}",
                owner_module=self._module_name,
                local_qualname=qual,
                line_span=(stmt.lineno, _node_end_line(stmt)),
                doc_summary=_first_docstring_line(stmt),
                decorator_names=tuple(
                    _decorator_label(d) for d in stmt.decorator_list
                ),
                free_names=self._free_names,
                decl_kind=kind_probe.decl_kind,
                call_sig=_function_signature(stmt),
                registered_owner=reg_owner,
            )
        )

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._record_function(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._record_function(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        name = _bare_name_id(node.target)
        if not name or name in self._seen:
            return
        self._seen.add(name)
        self._symbols.append(
            QuerySymbolRecord.binding(
                owner_module=self._module_name,
                name=name,
                line_span=(node.lineno, _node_end_line(node)),
                free_names=self._free_names,
                decl_kind="assignment",
                call_sig=f"{name}: {ast.unparse(node.annotation)}",
            )
        )

    def visit_TypeAlias(self, node: ast.TypeAlias) -> None:
        name = _bare_name_id(node.name)
        if not name or name in self._seen:
            return
        self._seen.add(name)
        val_src = _extract_field_default(node.value)
        self._symbols.append(
            QuerySymbolRecord.binding(
                owner_module=self._module_name,
                name=name,
                line_span=(node.lineno, _node_end_line(node)),
                free_names=self._free_names,
                decl_kind="type_alias",
                call_sig=f"type {name} = {val_src}" if val_src else f"type {name}",
            )
        )

    def visit_Assign(self, node: ast.Assign) -> None:
        for target in node.targets:
            name = _bare_name_id(target)
            if not name or name in self._seen:
                continue
            self._seen.add(name)
            val_src = _extract_field_default(node.value)
            self._symbols.append(
                QuerySymbolRecord.binding(
                    owner_module=self._module_name,
                    name=name,
                    line_span=(node.lineno, _node_end_line(node)),
                    free_names=self._free_names,
                    decl_kind="assignment",
                    call_sig=f"{name} = {val_src}" if val_src else name,
                )
            )


class _MemberSourceSpanVisitor(ast.NodeVisitor):
    """Locate the exact `(start_line, end_line)` for a class member declaration."""

    def __init__(self, target_line: int) -> None:
        self._target_line = target_line
        self.span: tuple[int, int] = (target_line, target_line)
        self._found = False

    def _check_decorated(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        if not self._found and node.lineno == self._target_line:
            start = min((d.lineno for d in node.decorator_list), default=node.lineno)
            self.span = (start, _node_end_line(node))
            self._found = True
            return
        if not self._found:
            self.generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._check_decorated(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._check_decorated(node)

    def visit_Assign(self, node: ast.Assign) -> None:
        if not self._found and node.lineno == self._target_line:
            self.span = (node.lineno, _node_end_line(node))
            self._found = True

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if not self._found and node.lineno == self._target_line:
            self.span = (node.lineno, _node_end_line(node))
            self._found = True


def member_source_span(source_text: str, member_line: int) -> tuple[int, int]:
    """Return `(start_line, end_line)` (including decorators) for a declaration at `member_line`."""

    tree = ast.parse(source_text)
    visitor = _MemberSourceSpanVisitor(member_line)
    visitor.visit(tree)
    return visitor.span


def _summarize_module(
    identity: PythonModulePathIdentity,
    *,
    mtime_ns: int,
    byte_size: int,
    repo_roots: frozenset[str],
) -> tuple[
    QueryModuleRecord,
    tuple[ReferenceSiteTuple, ...],
    tuple[FieldAccessTuple, ...],
    tuple[CallSiteTuple, ...],
]:
    source_path = identity.resolved_file_path
    module_name = identity.import_name
    text = identity.path.read_text(encoding="utf-8", errors="replace")
    tree = ast.parse(text, filename=source_path)

    import_edges, top_bindings = _collect_imports(tree, identity)
    top_internal, all_internal, top_external, all_external = _classify_import_roots(
        import_edges, repo_roots
    )

    top_level_decls = _iter_top_level_declaration_statements(tree.body)
    local_top_level_names: set[str] = set()
    name_probe = _TopLevelNameProbe(local_top_level_names)
    for stmt, _guard_names in top_level_decls:
        name_probe.visit(stmt)
    local_top_level = frozenset(local_top_level_names)

    top_class_probe = _ClassDefListProbe()
    for stmt, _guard in top_level_decls:
        top_class_probe.visit(stmt)
    local_class_names = frozenset(cls_node.name for cls_node in top_class_probe.class_defs)

    collector = _ReferenceAndFieldCollector(
        module_name=module_name,
        top_bindings=top_bindings,
        local_top_level=local_top_level,
        local_class_names=local_class_names,
    )
    collector.precollect_module(tree)
    collector.visit(tree)

    classes: list[QueryClassRecord] = []

    def _collect_classes(stmts: Sequence[ast.stmt], prefix: str) -> None:
        cls_probe = _ClassDefListProbe()
        for stmt in stmts:
            cls_probe.visit(stmt)
        for cls_node in cls_probe.class_defs:
            qual = f"{prefix}.{cls_node.name}" if prefix else cls_node.name
            fqn = f"{module_name}.{qual}"
            raw_bases = tuple(_expr_label(b) for b in cls_node.bases)
            resolved_bases = tuple(
                _resolve_expr_to_symbol(b, top_bindings, module_name, local_top_level)
                for b in cls_node.bases
            )
            is_dc = False
            is_frozen = False
            kw_only = False
            for dec in cls_node.decorator_list:
                dc, frz, kwo = _dataclass_decorator_flags(dec)
                if dc:
                    is_dc = True
                    is_frozen = is_frozen or frz
                    kw_only = kw_only or kwo
            members = _extract_class_members(cls_node)
            dc_fields = _extract_dataclass_fields(cls_node) if is_dc else ()
            is_abs = any(m[4] for m in members) or any(
                b.rsplit(".", 1)[-1] == "ABC" for b in raw_bases
            )
            free_names = _collect_free_names(cls_node)
            classes.append(
                QueryClassRecord(
                    fqn=fqn,
                    owner_module=module_name,
                    local_qualname=qual,
                    line_span=(cls_node.lineno, _node_end_line(cls_node)),
                    doc_summary=_first_docstring_line(cls_node),
                    decorator_names=tuple(
                        _decorator_label(d) for d in cls_node.decorator_list
                    ),
                    free_names=free_names,
                    short_name=cls_node.name,
                    raw_bases=raw_bases,
                    resolved_bases=resolved_bases,
                    dataclass_flags=(is_dc, is_frozen, kw_only),
                    is_nominal_family=_is_nominal_family_class(cls_node, raw_bases),
                    is_abstract=is_abs,
                    members=members,
                    dataclass_fields=dc_fields,
                    family_key_spec=_extract_family_key_spec(cls_node),
                    enum_member_values=_extract_enum_member_values(cls_node, raw_bases),
                    member_types=collector.class_member_type_rows(fqn),
                )
            )
            _collect_classes(cls_node.body, qual)

    _collect_classes(tuple(stmt for stmt, _guard in top_level_decls), "")

    symbols: list[QuerySymbolRecord] = []
    seen_symbol_names: set[str] = set()
    handler_ordinals: dict[str, int] = defaultdict(int)
    symbol_probe = _TopLevelSymbolProbe(
        module_name=module_name,
        symbols=symbols,
        seen_names=seen_symbol_names,
        handler_ordinals=handler_ordinals,
    )
    for stmt, guard_free_names in top_level_decls:
        symbol_probe.visit_stmt(stmt, guard_free_names)

    lightweight = collect_module_lightweight_declarations(tree)
    record = QueryModuleRecord(
        import_name=module_name,
        source_path=source_path,
        mtime_ns=mtime_ns,
        byte_size=byte_size,
        import_edges=import_edges,
        internal_imports=top_internal,
        all_internal_imports=all_internal,
        external_roots=top_external,
        all_external_roots=all_external,
        classes=tuple(classes),
        symbols=tuple(symbols),
        type_aliases=lightweight.type_aliases,
        marker_classes=lightweight.marker_classes,
        rosters=tuple(collector.rosters),
        func_return_types=collector.module_func_type_rows(),
        argv_builders=tuple(collector.argv_builders),
    )
    return (
        record,
        tuple(collector.references),
        tuple(collector.field_accesses),
        tuple(collector.call_sites),
    )


def parse_external_module_classes(
    src_path: Path,
    module_name: str,
) -> tuple[str, dict[str, QueryClassRecord], dict[str, str]] | None:
    """Parse an installed external module's top-level classes and import bindings via AST."""

    try:
        text = src_path.read_text(encoding="utf-8", errors="replace")
        tree = ast.parse(text, filename=str(src_path))
    except (OSError, SyntaxError):
        return None
    identity = PythonModulePathIdentity(
        path=src_path,
        import_name=module_name,
    )
    _edges, top_bindings = _collect_imports(tree, identity)
    cls_probe = _ClassDefListProbe()
    for stmt in tree.body:
        cls_probe.visit(stmt)
    class_defs = cls_probe.class_defs
    local_names = frozenset(cls_node.name for cls_node in class_defs)
    collector = _ReferenceAndFieldCollector(
        module_name=module_name,
        top_bindings=top_bindings,
        local_top_level=local_names,
        local_class_names=local_names,
    )
    cls_map: dict[str, QueryClassRecord] = {}
    for stmt in class_defs:
        raw_bases = tuple(_expr_label(b) for b in stmt.bases)
        resolved_bases = tuple(
            _resolve_expr_to_symbol(b, top_bindings, module_name, local_names)
            for b in stmt.bases
        )
        members = _extract_class_members(stmt)
        is_dc = any(_dataclass_decorator_flags(d)[0] for d in stmt.decorator_list)
        dc_fields = _extract_dataclass_fields(stmt) if is_dc else ()
        is_abs = any(m[4] for m in members) or any(
            b.rsplit(".", 1)[-1] == "ABC" for b in raw_bases
        )
        member_types: dict[str, tuple[str, str]] = {}
        precollect = _ClassBodyPrecollectProbe(collector, member_types)
        for body_stmt in stmt.body:
            precollect.visit(body_stmt)
        member_type_rows = tuple(
            (name, val_t, elem_t)
            for name, (val_t, elem_t) in sorted(member_types.items())
            if val_t or elem_t
        )
        cls_map[stmt.name] = QueryClassRecord(
            fqn=f"{module_name}.{stmt.name}",
            owner_module=module_name,
            local_qualname=stmt.name,
            line_span=(stmt.lineno, _node_end_line(stmt)),
            doc_summary=_first_docstring_line(stmt),
            decorator_names=tuple(_decorator_label(d) for d in stmt.decorator_list),
            free_names=(),
            short_name=stmt.name,
            raw_bases=raw_bases,
            resolved_bases=resolved_bases,
            dataclass_flags=(is_dc, False, False),
            is_nominal_family=_is_nominal_family_class(stmt, raw_bases),
            is_abstract=is_abs,
            members=members,
            dataclass_fields=dc_fields,
            family_key_spec=_extract_family_key_spec(stmt),
            enum_member_values=_extract_enum_member_values(stmt, raw_bases),
            member_types=member_type_rows,
        )
    return src_path.as_posix(), cls_map, top_bindings
