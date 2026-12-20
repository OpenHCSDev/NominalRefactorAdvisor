"""Pure-AST extraction, symbol/reference collection, and static receiver typing for `nra query`."""

from __future__ import annotations

import ast
import dataclasses
import hashlib
from collections import defaultdict
from collections.abc import Mapping, Sequence
from functools import partial
from typing import ClassVar

from nominal_refactor_advisor.ast_field_decoders import (
    capture_names,
    declared_annotations,
    end_line_numbers,
    import_modules,
    optional_values,
    variadic_parameters,
)
from nominal_refactor_advisor.ast_projection import AstNodeVisitor, ExpressionReference, ShallowAstNodeProbe
from nominal_refactor_advisor.builtin_calls import BuiltinCall
from nominal_refactor_advisor.class_index import ModuleNominalBindingTimeline
from nominal_refactor_advisor.class_creation_store import (
    CreatedClassStore,
    module_callees,
)
from nominal_refactor_advisor.import_cycle_cuts import (
    collect_module_lightweight_declarations,
)
from nominal_refactor_advisor.python_module_identity import PythonImportNamespace
from nominal_refactor_advisor.query_compilation import (
    ModuleSummary,
    CompiledModuleSummary,
    ForeignSyntaxSkip,
    ModuleCompilationOutcome,
    PendingModuleSummary,
    SummaryInput,
)
from nominal_refactor_advisor.query_syntax import QuerySourceText
from nominal_refactor_advisor.source_geometry import SourceLineSegmentAuthority
from nominal_refactor_advisor.query_ast_probes import (
    _bare_name_id,
    _CallFuncUnwrapProbe,
    _collect_bound_targets,
    _constant_str_values,
    _ConstantValueAdapter,
    _CtxModeProbe,
    _DeclaredNameKwProbe,
    _dotted_name,
    _is_property_decorator,
    _FirstUseIndex,
    _ModuleSyntaxProbe,
    _name_or_attr_tail,
)
from nominal_refactor_advisor.query_collector import (
    _ReferenceAndFieldCollector,
    first_docstring_line,
)
from nominal_refactor_advisor.query_records import (
    _BUILTIN_NAMES,
    _ENUM_BASE_NAMES,
    _MEMBER_ROSTER_ATTR_NAMES,
    _STDLIB_ROOTS,
    AssignmentDecl,
    AsyncFunctionDecl,
    ClassDecl,
    ClassMemberTuple,
    DataclassFieldTuple,
    DefaultFactoryTuple,
    FamilyKeySpecTuple,
    InstanceFieldTuple,
    FunctionDecl,
    ImportEdgeTuple,
    QueryClassRecord,
    QueryModuleRecord,
    QuerySymbolRecord,
    TypeAliasDecl,
)


def _node_end_line(node: ast.stmt) -> int:
    ends = end_line_numbers(node)
    return ends[0] if ends else node.lineno


class _TrueKeywordProbe(ShallowAstNodeProbe):
    def __init__(self, arg_name: str, target: set[str]) -> None:
        self._arg_name = arg_name
        self._target = target

    def visit_Constant(self, node: ast.Constant) -> None:
        _ConstantValueAdapter.decode(node.value).record_true_keyword(
            self._arg_name, self._target
        )


def _expr_label(expr: ast.expr) -> str:
    dotted = _dotted_name(expr)
    if dotted:
        return dotted
    return ast.unparse(expr)


class _AsyncFnPrefixProbe(ShallowAstNodeProbe):
    def __init__(self) -> None:
        self.prefix = "def "
        self.decl_kind = FunctionDecl.label

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        del node
        self.prefix = "async def "
        self.decl_kind = AsyncFunctionDecl.label


def _function_signature(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    probe = _AsyncFnPrefixProbe()
    probe.visit(node)
    args_src = ast.unparse(node.args)
    ret_anns = declared_annotations(node)
    ret_src = f" -> {ast.unparse(ret_anns[0])}" if ret_anns else ""
    type_params = (
        f"[{', '.join(ast.unparse(parameter) for parameter in node.type_params)}]"
        if node.type_params else ""
    )
    return f"{probe.prefix}{node.name}{type_params}({args_src}){ret_src}"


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


class _FalseKeywordProbe(ShallowAstNodeProbe):
    def __init__(self, keyword_name: str, matched: set[str]) -> None:
        self._keyword_name = keyword_name
        self._matched = matched

    def visit_Constant(self, node: ast.Constant) -> None:
        if node.value is False:
            self._matched.add(self._keyword_name)


class _DataclassDecoratorProbe(ShallowAstNodeProbe):
    def __init__(self) -> None:
        self.is_dataclass = False
        self.is_frozen = False
        self.kw_only_default = False
        self.init_enabled = True

    def visit_Name(self, node: ast.Name) -> None:
        self.is_dataclass = node.id == "dataclass"

    def visit_Attribute(self, node: ast.Attribute) -> None:
        self.is_dataclass = node.attr == "dataclass"

    def visit_Call(self, node: ast.Call) -> None:
        if _name_or_attr_tail(node.func) != "dataclass":
            return
        true_kw_args: set[str] = set()
        false_kw_args: set[str] = set()
        for kw in node.keywords:
            if kw.arg:
                _TrueKeywordProbe(kw.arg, true_kw_args).visit(kw.value)
                _FalseKeywordProbe(kw.arg, false_kw_args).visit(kw.value)
        self.is_dataclass = True
        self.is_frozen = "frozen" in true_kw_args
        self.kw_only_default = "kw_only" in true_kw_args
        self.init_enabled = "init" not in false_kw_args


def _dataclass_decorator_flags(decorator: ast.expr) -> tuple[bool, bool, bool, bool]:
    """Return `(is_dataclass, is_frozen, kw_only_default, init_enabled)` for one decorator."""

    probe = _DataclassDecoratorProbe()
    probe.visit(decorator)
    return probe.is_dataclass, probe.is_frozen, probe.kw_only_default, probe.init_enabled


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


_DEFAULT_FACTORY_KEYWORD: str = dataclasses.Field.default_factory.__name__  # type: ignore[misc,union-attr]
"""The `field(...)` keyword naming a default factory: the `dataclasses.Field` slot it fills (read
off the class, where the slot is its member descriptor; mypy types only instance access)."""


class _FieldDefaultProbe(ShallowAstNodeProbe):
    """A class-body default as text, and the keywords of the `field(...)` call it is, if any."""

    def __init__(self) -> None:
        self.rendered = ""
        self.field_keywords: tuple[ast.keyword, ...] = ()

    def visit_Call(self, node: ast.Call) -> None:
        if _name_or_attr_tail(node.func) == "field":
            parts = [f"{kw.arg}={ast.unparse(kw.value)}" for kw in node.keywords if kw.arg]
            self.rendered = ", ".join(parts) if parts else "field(...)"
            self.field_keywords = tuple(node.keywords)
        else:
            self.rendered = ast.unparse(node)

    def generic_visit(self, node: ast.AST) -> None:
        self.rendered = ast.unparse(node)

    @classmethod
    def of(cls, value: ast.expr) -> _FieldDefaultProbe:
        probe = cls()
        probe.visit(value)
        return probe

    @property
    def summary(self) -> str:
        """The default as text, cut to 64 characters."""

        rendered = self.rendered
        if len(rendered) > 64:
            return f"{rendered[:61]}..."
        return rendered

    @property
    def default_factories(self) -> tuple[ast.expr, ...]:
        """What the `field(...)` call passes as `default_factory`."""

        return tuple(kw.value for kw in self.field_keywords if kw.arg == _DEFAULT_FACTORY_KEYWORD)


def _extract_field_default(value: ast.expr) -> str:
    return _FieldDefaultProbe.of(value).summary


def _factory_name(value: ast.expr) -> str:
    """A `default_factory=` value as the dotted name it calls, or '' for a lambda or any other
    expression."""

    return ExpressionReference.decoded(value).qualified_name or ""


class _DataclassFieldStmtProbe(ShallowAstNodeProbe):
    def __init__(
        self,
        items: list[DataclassFieldTuple],
        factories: list[DefaultFactoryTuple],
        init_vars: list[str],
        class_vars: list[str],
    ) -> None:
        self._items = items
        self._factories = factories
        self._init_vars = init_vars
        self._class_vars = class_vars

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        field_name = _bare_name_id(node.target)
        if not field_name:
            return
        if _is_classvar_annotation(node.annotation):
            self._class_vars.append(field_name)
            return
        if _is_initvar_annotation(node.annotation):
            self._init_vars.append(field_name)
            return
        defaults = tuple(_FieldDefaultProbe.of(value) for value in optional_values(node))
        self._items.append(
            (
                field_name,
                ast.unparse(node.annotation),
                "".join(default.summary for default in defaults),
            )
        )
        self._factories.extend(
            (field_name, factory.lineno, _factory_name(factory))
            for default in defaults
            for factory in default.default_factories
        )


def _extract_dataclass_fields(
    class_node: ast.ClassDef,
) -> tuple[
    tuple[DataclassFieldTuple, ...],
    tuple[DefaultFactoryTuple, ...],
    tuple[str, ...],
    tuple[str, ...],
]:
    """A dataclass body's fields, `field(default_factory=...)` calls, `InitVar` and `ClassVar` names."""

    items: list[DataclassFieldTuple] = []
    factories: list[DefaultFactoryTuple] = []
    init_vars: list[str] = []
    class_vars: list[str] = []
    probe = _DataclassFieldStmtProbe(items, factories, init_vars, class_vars)
    for stmt in class_node.body:
        probe.visit(stmt)
    return tuple(items), tuple(factories), tuple(init_vars), tuple(class_vars)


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
            if attr_name == "__slots__":
                self._record_slots(node)

    def _record_slots(self, node: ast.Assign) -> None:
        """`__slots__ = ("_planes", "_lock")` declares each name as an instance attribute."""
        for slot in (name for item in ast.walk(node.value) for name in _constant_str_values(item)):
            self._members.append((slot, "slot", node.lineno, slot, False, False))


def _method_digests(class_node: ast.ClassDef) -> tuple[tuple[str, str], ...]:
    """Each member's full-AST digest (methods: decorators, parameters and body without docstring;
    fields/attributes: full annotation and value AST): equal digests are one declaration written
    twice (`nra query shared-members`)."""

    probe = _MethodDigestProbe()
    for stmt in class_node.body:
        probe.visit(stmt)
    return tuple(probe.digests)


class _MethodDigestProbe(ShallowAstNodeProbe):
    def __init__(self) -> None:
        self.digests: list[tuple[str, str]] = []

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self.digests.append((node.name, _implementation_digest(node)))

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self.digests.append((node.name, _implementation_digest(node)))

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        attr_name = _bare_name_id(node.target)
        if attr_name:
            self.digests.append((attr_name, _field_declaration_digest(node)))

    def visit_Assign(self, node: ast.Assign) -> None:
        digest = _assign_declaration_digest(node.value)
        for target in node.targets:
            attr_name = _bare_name_id(target)
            if attr_name:
                self.digests.append((attr_name, digest))


def _implementation_digest(function: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    body = function.body[1:] if ast.get_docstring(function) is not None else function.body
    shape = "\n".join(ast.dump(node) for node in (*function.decorator_list, function.args, *body))
    return hashlib.sha256(shape.encode()).hexdigest()[:16]


def _field_declaration_digest(node: ast.AnnAssign) -> str:
    parts = [ast.dump(node.annotation)]
    for val in optional_values(node):
        parts.append(ast.dump(val))
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()[:16]


def _assign_declaration_digest(value: ast.expr) -> str:
    return hashlib.sha256(ast.dump(value).encode()).hexdigest()[:16]




class _SelfAttrNameProbe(ShallowAstNodeProbe):
    """Extract `<attr>` when an expression is `<self_name>.<attr>`."""

    def __init__(self, self_name: str) -> None:
        self._self_name = self_name
        self.attr_name = ""

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if _bare_name_id(node.value) == self._self_name:
            self.attr_name = node.attr


def _read_self_attr(node: ast.AST) -> str:
    probe = _SelfAttrNameProbe("self")
    probe.visit(node)
    return probe.attr_name


_CONSTANT_TYPE_NAMES: dict[type[object], str] = {
    type(None): "None",
    bool: "bool",
    int: "int",
    float: "float",
    str: "str",
    bytes: "bytes",
}


class _ValueMeaningProbe(ShallowAstNodeProbe):
    """Best-effort compact type/value meaning for an instance attribute RHS."""

    def __init__(self) -> None:
        self.meaning = ""

    def visit_Constant(self, node: ast.Constant) -> None:
        self.meaning = _CONSTANT_TYPE_NAMES.get(type(node.value), "")

    def visit_List(self, node: ast.List) -> None:
        self.meaning = "list"

    def visit_Dict(self, node: ast.Dict) -> None:
        self.meaning = "dict"

    def visit_Set(self, node: ast.Set) -> None:
        self.meaning = "set"

    def visit_Tuple(self, node: ast.Tuple) -> None:
        self.meaning = "tuple"

    def visit_Call(self, node: ast.Call) -> None:
        self.meaning = ast.unparse(node.func)


def _read_value_meaning(node: ast.AST) -> str:
    probe = _ValueMeaningProbe()
    probe.visit(node)
    return probe.meaning


class _MethodStmtFieldProbe(ShallowAstNodeProbe):
    """Collect ``self.<attr>`` writes inside a method body, skipping nested scopes."""

    def __init__(self, method_name: str) -> None:
        self._method_name = method_name
        self.pending: list[ast.stmt] = []
        self.writes: list[InstanceFieldTuple] = []
        self._seen: dict[str, int] = {}

    def _record(self, attr_name: str, lineno: int, meaning: str) -> None:
        existing_idx = self._seen.get(attr_name)
        if existing_idx is not None:
            prev_attr, prev_method, prev_line, prev_meaning = self.writes[existing_idx]
            if meaning and (not prev_meaning or prev_meaning == "None"):
                self.writes[existing_idx] = (prev_attr, prev_method, prev_line, meaning)
            return
        self._seen[attr_name] = len(self.writes)
        self.writes.append((attr_name, self._method_name, lineno, meaning))

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        attr_name = _read_self_attr(node.target)
        if not attr_name:
            return
        meaning = ast.unparse(node.annotation)
        self._record(attr_name, node.lineno, meaning)

    def visit_Assign(self, node: ast.Assign) -> None:
        meaning = _read_value_meaning(node.value)
        lineno = node.lineno
        for target in node.targets:
            attr_name = _read_self_attr(target)
            if attr_name:
                self._record(attr_name, lineno, meaning)

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        attr_name = _read_self_attr(node.target)
        if attr_name:
            self._record(attr_name, node.lineno, "")

    def visit_If(self, node: ast.If) -> None:
        self.pending.extend(node.body)
        self.pending.extend(node.orelse)

    def visit_For(self, node: ast.For) -> None:
        self.pending.extend(node.body)
        self.pending.extend(node.orelse)

    def visit_AsyncFor(self, node: ast.AsyncFor) -> None:
        self.pending.extend(node.body)
        self.pending.extend(node.orelse)

    def visit_While(self, node: ast.While) -> None:
        self.pending.extend(node.body)
        self.pending.extend(node.orelse)

    def visit_With(self, node: ast.With) -> None:
        self.pending.extend(node.body)

    def visit_AsyncWith(self, node: ast.AsyncWith) -> None:
        self.pending.extend(node.body)

    def visit_Try(self, node: ast.Try) -> None:
        self.pending.extend(node.body)
        for handler in node.handlers:
            self.pending.extend(handler.body)
        self.pending.extend(node.orelse)
        self.pending.extend(node.finalbody)

    def visit_TryStar(self, node: ast.TryStar) -> None:
        self.pending.extend(node.body)
        for handler in node.handlers:
            self.pending.extend(handler.body)
        self.pending.extend(node.orelse)
        self.pending.extend(node.finalbody)

    def visit_Match(self, node: ast.Match) -> None:
        for case in node.cases:
            self.pending.extend(case.body)


class _ClassInstanceFieldProbe(ShallowAstNodeProbe):
    """Extract instance attribute writes from a class body method."""

    def __init__(self) -> None:
        self.writes: list[InstanceFieldTuple] = []

    def _visit_method(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        decorators = {
            ast.unparse(d).rsplit(".", 1)[-1]
            for d in node.decorator_list
        }
        if "staticmethod" in decorators or "classmethod" in decorators:
            return
        probe = _MethodStmtFieldProbe(node.name)
        probe.pending.extend(node.body)
        idx = 0
        while idx < len(probe.pending):
            probe.visit(probe.pending[idx])
            idx += 1
        self.writes = probe.writes

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_method(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_method(node)


def _extract_instance_fields(cls_node: ast.ClassDef) -> tuple[InstanceFieldTuple, ...]:
    """Extract ``self.<attr>`` writes across all instance methods on ``cls_node``."""
    out: list[InstanceFieldTuple] = []
    for stmt in cls_node.body:
        probe = _ClassInstanceFieldProbe()
        probe.visit(stmt)
        out.extend(probe.writes)
    return tuple(out)

def _extract_class_members(class_node: ast.ClassDef) -> tuple[ClassMemberTuple, ...]:
    members: list[ClassMemberTuple] = []
    probe = _ClassMemberStmtProbe(members)
    for stmt in class_node.body:
        probe.visit(stmt)
    return tuple(members)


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


def _class_bases_with_pep695_generic(
    cls_node: ast.ClassDef,
    raw_bases: tuple[str, ...],
    resolved_bases: tuple[str, ...],
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Synthesize PEP-695's implicit `typing.Generic` base when `cls_node.type_params` is set."""

    if not cls_node.type_params:
        return raw_bases, resolved_bases
    if any(
        base == "typing.Generic" or base == "Generic"
        for base in (*resolved_bases, *raw_bases)
    ):
        return raw_bases, resolved_bases
    return (*raw_bases, "typing.Generic"), (*resolved_bases, "typing.Generic")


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


class _FreeNameCollector(AstNodeVisitor):
    """Collect original declaration names and retain requested child answers."""

    def __init__(
        self,
        root: ast.AST,
        declarations: dict[ast.AST, tuple[str, ...]],
        requested_functions: frozenset[ast.FunctionDef | ast.AsyncFunctionDef] = frozenset(),
    ) -> None:
        self._root = root
        self._declarations = declarations
        self._requested_functions = requested_functions
        self.bound: set[str] = set()
        self.loaded: set[str] = set()

    def free_names(self) -> tuple[str, ...]:
        return tuple(sorted(self.loaded - self.bound - _BUILTIN_NAMES))

    def _include_declaration(self, child: _FreeNameCollector) -> None:
        # Transfer the larger sets instead of copying a growing subtree summary
        # at every enclosing class. Retained answers are immutable tuples.
        if len(self.bound) < len(child.bound):
            self.bound, child.bound = child.bound, self.bound
        self.bound.update(child.bound)
        if len(self.loaded) < len(child.loaded):
            self.loaded, child.loaded = child.loaded, self.loaded
        self.loaded.update(child.loaded)

    def _collect_args(self, args: ast.arguments) -> None:
        for arg in (
            *args.posonlyargs,
            *args.args,
            *args.kwonlyargs,
            *variadic_parameters(args),
        ):
            self.bound.add(arg.arg)

    def _collect_nested(
        self, node: ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef,
    ) -> None:
        self.bound.add(node.name)
        child = _FreeNameCollector(node, self._declarations, self._requested_functions)
        child.visit(node)
        self._declarations[node] = child.free_names()
        self._include_declaration(child)

    def visit_FunctionDef(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        if node is not self._root:
            if node in self._requested_functions:
                self._collect_nested(node)
                return
            self.bound.add(node.name)
        self._collect_args(node.args)
        self.generic_visit(node)

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_Lambda(self, node: ast.Lambda) -> None:
        self._collect_args(node.args)
        self.generic_visit(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        if node is self._root:
            self.generic_visit(node)
            return
        self._collect_nested(node)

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


class _DeclarationFreeNames:
    """One answer per original declaration, shared by class and symbol records."""

    def __init__(self) -> None:
        self._declarations: dict[ast.AST, tuple[str, ...]] = {}
        self._requested_functions: frozenset[ast.FunctionDef | ast.AsyncFunctionDef] = frozenset()

    def request_functions(self, nodes: Sequence[ast.FunctionDef | ast.AsyncFunctionDef]) -> None:
        self._requested_functions |= frozenset(nodes)

    def for_node(self, node: ast.AST) -> tuple[str, ...]:
        if node not in self._declarations:
            collector = _FreeNameCollector(node, self._declarations, self._requested_functions)
            collector.visit(node)
            self._declarations[node] = collector.free_names()
        return self._declarations[node]


_STMT_CONTAINER_FIELDS = frozenset({"body", "orelse", "finalbody", "handlers", "cases"})


class _TypeCheckingGuardTestProbe(ShallowAstNodeProbe):
    """Detect `if TYPE_CHECKING:` or `if typing.TYPE_CHECKING:` guard tests."""

    def __init__(self) -> None:
        self.matched = False

    def visit_Name(self, node: ast.Name) -> None:
        if node.id == "TYPE_CHECKING":
            self.matched = True

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr == "TYPE_CHECKING":
            self.matched = True


def _is_type_checking_guard_expr(expr: ast.expr) -> bool:
    probe = _TypeCheckingGuardTestProbe()
    probe.visit(expr)
    return probe.matched


class _NestedImportCollector(AstNodeVisitor):
    def __init__(self, recorder: _ImportStatementCollector) -> None:
        self._recorder = recorder
        self._enclosing_symbol = ""

    def generic_visit(self, node: ast.AST) -> None:
        # Import statements only occur inside statement containers (Module/stmt/handler/case
        # body, orelse, finalbody, handlers, cases), never inside expressions.
        for field_name, value in ast.iter_fields(node):
            if field_name in _STMT_CONTAINER_FIELDS:
                for child in value:
                    self.visit(child)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        prev = self._enclosing_symbol
        if not prev:
            self._enclosing_symbol = node.name
        self.generic_visit(node)
        self._enclosing_symbol = prev

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        prev = self._enclosing_symbol
        if not prev:
            self._enclosing_symbol = node.name
        self.generic_visit(node)
        self._enclosing_symbol = prev

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        prev = self._enclosing_symbol
        if not prev:
            self._enclosing_symbol = node.name
        self.generic_visit(node)
        self._enclosing_symbol = prev

    def visit_Import(self, node: ast.Import) -> None:
        self._recorder.record_import(
            node, top_level=False, enclosing_symbol=self._enclosing_symbol
        )

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        self._recorder.record_import_from(
            node, top_level=False, enclosing_symbol=self._enclosing_symbol
        )


class _TopLevelImportStatementCollector(ShallowAstNodeProbe):
    """Module bindings, including conditional imports, without scanning nested scopes."""

    def __init__(self, identity: PythonImportNamespace) -> None:
        self._identity = identity
        self.edges: list[ImportEdgeTuple] = []
        self.top_bindings: dict[str, str] = {}
        self.type_checking_imports: set[str] = set()
        self.symbol_local_imports: set[tuple[str, str]] = set()
        self._in_type_checking = False

    def record_import(
        self,
        stmt: ast.Import,
        *,
        top_level: bool,
        enclosing_symbol: str = "",
    ) -> None:
        for alias in stmt.names:
            self.edges.append((alias.name, (), stmt.lineno, top_level))
            if top_level:
                if self._in_type_checking:
                    self.type_checking_imports.add(alias.name)
                if alias.asname:
                    self.top_bindings[alias.asname] = alias.name
                else:
                    root = alias.name.split(".", 1)[0]
                    self.top_bindings[root] = root
            elif enclosing_symbol:
                self.symbol_local_imports.add((enclosing_symbol, alias.name))

    def record_import_from(
        self,
        stmt: ast.ImportFrom,
        *,
        top_level: bool,
        enclosing_symbol: str = "",
    ) -> None:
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
            if self._in_type_checking:
                self.type_checking_imports.add(resolved)
            for alias in stmt.names:
                if "*" in alias.name:
                    continue
                local = alias.asname or alias.name
                self.top_bindings[local] = f"{resolved}.{alias.name}"
        elif enclosing_symbol:
            for alias in stmt.names:
                if "*" in alias.name:
                    self.symbol_local_imports.add((enclosing_symbol, resolved))
                else:
                    self.symbol_local_imports.add(
                        (enclosing_symbol, f"{resolved}.{alias.name}")
                    )

    def walk_top_level(self, stmts: Sequence[ast.stmt]) -> None:
        for stmt in stmts:
            self.visit(stmt)

    def visit_Import(self, node: ast.Import) -> None:
        self.record_import(node, top_level=True)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        self.record_import_from(node, top_level=True)

    def visit_If(self, node: ast.If) -> None:
        if _is_type_checking_guard_expr(node.test):
            prev = self._in_type_checking
            self._in_type_checking = True
            self.walk_top_level(node.body)
            self._in_type_checking = prev
            self.walk_top_level(node.orelse)
            return
        self.walk_top_level(node.body)
        self.walk_top_level(node.orelse)

    def visit_Try(self, node: ast.Try) -> None:
        self.walk_top_level(node.body)
        for handler in node.handlers:
            self.walk_top_level(handler.body)
        self.walk_top_level(node.orelse)
        self.walk_top_level(node.finalbody)


class _ImportStatementCollector(_TopLevelImportStatementCollector):
    """The same module bindings plus import edges inside nested scopes."""

    def __init__(self, identity: PythonImportNamespace) -> None:
        super().__init__(identity)
        self._nested = _NestedImportCollector(self)

    def generic_visit(self, node: ast.AST) -> None:
        self._nested.visit(node)


def _collect_imports(
    tree: ast.Module,
    identity: PythonImportNamespace,
) -> tuple[
    tuple[ImportEdgeTuple, ...],
    dict[str, str],
    tuple[str, ...],
    tuple[tuple[str, str], ...],
]:
    """Collect top-level, TYPE_CHECKING, and local import edges plus bindings."""

    collector = _ImportStatementCollector(identity)
    collector.walk_top_level(tree.body)
    return (
        tuple(collector.edges),
        collector.top_bindings,
        tuple(sorted(collector.type_checking_imports)),
        tuple(sorted(collector.symbol_local_imports)),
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

    def __init__(self, free_names: _DeclarationFreeNames) -> None:
        self._free_names = free_names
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
                sorted({*self._guard_free_names, *self._free_names.for_node(node.test)})
            )
            self.flatten(node.body, next_guard)
            self.flatten(node.orelse, next_guard)
            return
        self.declarations.append((node, self._guard_free_names))

    def generic_visit(self, node: ast.AST) -> None:
        self.declarations.append((node, self._guard_free_names))  # type: ignore[arg-type]


def _iter_top_level_declaration_statements(
    stmts: Sequence[ast.stmt],
    free_names: _DeclarationFreeNames,
) -> tuple[tuple[ast.stmt, tuple[str, ...]], ...]:
    flattener = _TopLevelDeclarationFlattener(free_names)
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


class _LexicalSymbolProbe(SourceLineSegmentAuthority, ShallowAstNodeProbe):
    """One declaration emitter for module statements and captured lexical nodes."""

    def __init__(
        self,
        *,
        module_name: str,
        symbols: list[QuerySymbolRecord],
        seen_names: set[str],
        handler_ordinals: dict[str, int],
        free_names: _DeclarationFreeNames,
        source: str,
    ) -> None:
        SourceLineSegmentAuthority.__init__(self, source)
        self._declaration_free_names = free_names
        self._module_name = module_name
        self._symbols = symbols
        self._seen = seen_names
        self._handler_ordinals = handler_ordinals
        self._scope_prefix: tuple[str, ...] = ()
        self._guard_free_names: tuple[str, ...] = ()
        self._free_names: tuple[str, ...] = ()

    def visit_stmt(
        self,
        stmt: ast.stmt,
        guard_free_names: tuple[str, ...],
        *,
        scope: tuple[str, ...] = (),
    ) -> None:
        free_names = self._declaration_free_names.for_node(stmt)
        if guard_free_names:
            free_names = tuple(sorted({*free_names, *guard_free_names}))
        self._scope_prefix = scope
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
            cls_free = self._declaration_free_names.for_node(cls_stmt)
            if guard_free_names:
                cls_free = tuple(sorted({*cls_free, *guard_free_names}))
            self._append_symbol(
                cls_stmt,
                qual,
                free_names=cls_free,
                decl_kind=ClassDecl.label,
                call_sig=sig,
            )
        nested = _ClassDefListProbe()
        for child in cls_stmt.body:
            nested.visit(child)
        for child_cls in nested.class_defs:
            self._collect_class_symbols(child_cls, qual)

    def _append_symbol(
        self,
        stmt: ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef,
        qual: str,
        *,
        free_names: tuple[str, ...],
        decl_kind: str,
        call_sig: str,
        registered_owner: str = "",
    ) -> None:
        self._symbols.append(
            QuerySymbolRecord(
                fqn=f"{self._module_name}.{qual}",
                owner_module=self._module_name,
                local_qualname=qual,
                line_span=(stmt.lineno, _node_end_line(stmt)),
                doc_summary=first_docstring_line(stmt),
                decorator_names=tuple(_decorator_label(d) for d in stmt.decorator_list),
                free_names=free_names,
                decl_kind=decl_kind,
                call_sig=call_sig,
                registered_owner=registered_owner,
                source_start_line=self.decorated_node_start_line(stmt),
            )
        )

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._collect_class_symbols(node, "", self._guard_free_names)

    def _record_function(self, stmt: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        reg_owner = ""
        for dec in stmt.decorator_list:
            owner = _singledispatch_register_owner(dec)
            if owner:
                reg_owner = owner
                break
        qual = ".".join((*self._scope_prefix, stmt.name))
        if reg_owner and stmt.name == "_":
            scoped_owner = ".".join((*self._scope_prefix, reg_owner))
            self._handler_ordinals[scoped_owner] += 1
            qual = f"{scoped_owner}.__register_{self._handler_ordinals[scoped_owner]}"
        if qual in self._seen:
            return
        self._seen.add(qual)
        kind_probe = _AsyncFnPrefixProbe()
        kind_probe.visit(stmt)
        self._append_symbol(
            stmt,
            qual,
            free_names=self._free_names,
            decl_kind=kind_probe.decl_kind,
            call_sig=_function_signature(stmt),
            registered_owner=reg_owner,
        )

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._record_function(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._record_function(node)

    def _ignores_binding(self, name: str) -> bool:
        return not name or name in self._seen

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        name = _bare_name_id(node.target)
        if self._ignores_binding(name):
            return
        self._seen.add(name)
        self._symbols.append(
            QuerySymbolRecord.binding(
                owner_module=self._module_name,
                name=name,
                line_span=(node.lineno, _node_end_line(node)),
                free_names=self._free_names,
                decl_kind=AssignmentDecl.label,
                call_sig=f"{name}: {ast.unparse(node.annotation)}",
            )
        )

    def visit_TypeAlias(self, node: ast.TypeAlias) -> None:
        name = _bare_name_id(node.name)
        if self._ignores_binding(name):
            return
        self._seen.add(name)
        val_src = _extract_field_default(node.value)
        self._symbols.append(
            QuerySymbolRecord.binding(
                owner_module=self._module_name,
                name=name,
                line_span=(node.lineno, _node_end_line(node)),
                free_names=self._free_names,
                decl_kind=TypeAliasDecl.label,
                call_sig=f"type {name} = {val_src}" if val_src else f"type {name}",
            )
        )

    def visit_Assign(self, node: ast.Assign) -> None:
        for target in node.targets:
            name = _bare_name_id(target)
            if self._ignores_binding(name):
                continue
            self._seen.add(name)
            val_src = _extract_field_default(node.value)
            self._symbols.append(
                QuerySymbolRecord.binding(
                    owner_module=self._module_name,
                    name=name,
                    line_span=(node.lineno, _node_end_line(node)),
                    free_names=self._free_names,
                    decl_kind=AssignmentDecl.label,
                    call_sig=f"{name} = {val_src}" if val_src else name,
                )
            )


class _MemberSourceSpanVisitor(SourceLineSegmentAuthority, AstNodeVisitor):
    """Index declaration ranges once over their admitted text and syntax."""

    def __init__(self, source: str) -> None:
        SourceLineSegmentAuthority.__init__(self, source)
        self.spans: dict[int, tuple[int, int]] = {}

    def _record_decorated(
        self, node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef,
    ) -> None:
        self.spans[node.lineno] = (
            self.decorated_node_start_line(node), _node_end_line(node),
        )
        self.generic_visit(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._record_decorated(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._record_decorated(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._record_decorated(node)

    def visit_Assign(self, node: ast.Assign) -> None:
        self.spans.setdefault(node.lineno, (node.lineno, _node_end_line(node)))

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        self.spans.setdefault(node.lineno, (node.lineno, _node_end_line(node)))


def member_source_spans(tree: ast.Module, source: str) -> dict[int, tuple[int, int]]:
    """Recover every declaration range from one authenticated source snapshot."""
    visitor = _MemberSourceSpanVisitor(source)
    visitor.visit(tree)
    return visitor.spans


class _RuntimeClassBases(_ModuleSyntaxProbe):
    """The bases each `type(name, (base, ...), namespace)` call in a module names."""

    def __init__(self, tree: ast.Module) -> None:
        super().__init__(tree)
        self._bases: list[ast.expr] = []

    @property
    def bases(self) -> list[ast.expr]:
        _ = self.collected
        return self._bases

    def visit_Call(self, node: ast.Call) -> None:
        self._bases.extend(BuiltinCall.decoded(node).created_class_bases)
        super().visit_Call(node)


class _ModuleSyntaxFacts(_FirstUseIndex, _RuntimeClassBases):
    """Original use positions and dynamic class bases share one syntax walk."""


def compile_summary_request(request: PendingModuleSummary) -> ModuleCompilationOutcome:
    """Prepare syntax and facts in one worker."""
    try:
        inputs, source_text, syntax, tree = request.prepare()
    except SyntaxError as error:
        return ForeignSyntaxSkip(
            source_path=error.filename or request.display_source_path,
            lineno=error.lineno,
            reason=error.msg or "invalid syntax",
        )
    summary = _summarize_module(inputs, tree, source_text)
    return CompiledModuleSummary(summary=summary, syntax=syntax)


def _build_class_record(
    cls_node: ast.ClassDef,
    *,
    module_name: str,
    qual: str,
    top_bindings: Mapping[str, str],
    local_top_level: frozenset[str],
    free_names: tuple[str, ...],
    member_types: tuple[tuple[str, str, str], ...],
    include_full_dataclass_flags: bool = True,
    subclass_hook_computes: bool = False,
    method_digests: tuple[tuple[str, str], ...] = (),
) -> QueryClassRecord:
    raw_bases, resolved_bases = _class_bases_with_pep695_generic(
        cls_node,
        tuple(_expr_label(b) for b in cls_node.bases),
        tuple(
            _resolve_expr_to_symbol(b, top_bindings, module_name, local_top_level)
            for b in cls_node.bases
        ),
    )
    is_dc = False
    is_frozen = False
    kw_only = False
    init_enabled = True
    for dec in cls_node.decorator_list:
        dc, frz, kwo, init_flag = _dataclass_decorator_flags(dec)
        if dc:
            is_dc = True
            init_enabled = init_enabled and init_flag
            if include_full_dataclass_flags:
                is_frozen = is_frozen or frz
                kw_only = kw_only or kwo
    members = _extract_class_members(cls_node)
    instance_fields = _extract_instance_fields(cls_node)
    dc_fields, dc_factories, dc_init_vars, dc_class_vars = (
        _extract_dataclass_fields(cls_node) if is_dc else ((), (), (), ())
    )
    is_abs = any(m[4] for m in members) or any(
        b.rsplit(".", 1)[-1] == "ABC" for b in raw_bases
    )
    return QueryClassRecord(
        fqn=f"{module_name}.{qual}",
        owner_module=module_name,
        local_qualname=qual,
        line_span=(cls_node.lineno, _node_end_line(cls_node)),
        doc_summary=first_docstring_line(cls_node),
        decorator_names=tuple(_decorator_label(d) for d in cls_node.decorator_list),
        free_names=free_names,
        short_name=cls_node.name,
        raw_bases=raw_bases,
        resolved_bases=resolved_bases,
        dataclass_flags=(is_dc, is_frozen, kw_only),
        is_nominal_family=_is_nominal_family_class(cls_node, raw_bases),
        is_abstract=is_abs,
        members=members,
        dataclass_fields=dc_fields,
        dataclass_init_enabled=init_enabled,
        dataclass_init_vars=dc_init_vars,
        dataclass_class_vars=dc_class_vars,
        default_factories=dc_factories if include_full_dataclass_flags else (),
        family_key_spec=_extract_family_key_spec(cls_node),
        enum_member_values=_extract_enum_member_values(cls_node, raw_bases),
        member_types=member_types,
        subclass_hook_computes=subclass_hook_computes,
        method_digests=method_digests,
        instance_fields=instance_fields,
    )


def _summarize_module(
    inputs: SummaryInput, tree: ast.Module, source_text: QuerySourceText,
) -> ModuleSummary:
    module_name = inputs.import_name
    import_edges, top_bindings, type_checking_imports, symbol_local_imports = (
        _collect_imports(tree, inputs)
    )
    top_internal, all_internal, top_external, all_external = _classify_import_roots(
        import_edges, inputs.repo_roots
    )

    free_name_facts = _DeclarationFreeNames()
    top_level_decls = _iter_top_level_declaration_statements(tree.body, free_name_facts)
    local_top_level_names: set[str] = set()
    name_probe = _TopLevelNameProbe(local_top_level_names)
    for stmt, _guard_names in top_level_decls:
        name_probe.visit(stmt)
    local_top_level = frozenset(local_top_level_names)

    top_class_probe = _ClassDefListProbe()
    for stmt, _guard in top_level_decls:
        top_class_probe.visit(stmt)
    local_class_names = frozenset(cls_node.name for cls_node in top_class_probe.class_defs)

    runtime_bases = _ModuleSyntaxFacts.of(tree)
    collector = _ReferenceAndFieldCollector(
        module_name=module_name,
        module_bindings=ModuleNominalBindingTimeline.from_syntax(tree, inputs),
        top_bindings=top_bindings,
        local_top_level=local_top_level,
        local_class_names=local_class_names,
        first_uses=runtime_bases,
    )
    collector.precollect_module(tree)
    collector.visit(tree)
    free_name_facts.request_functions(
        tuple(declaration.node for declaration in collector.nested_functions)
    )
    callees = module_callees(tree.body)

    classes: list[QueryClassRecord] = []

    def _collect_classes(stmts: Sequence[ast.stmt], prefix: str) -> None:
        cls_probe = _ClassDefListProbe()
        for stmt in stmts:
            cls_probe.visit(stmt)
        for cls_node in cls_probe.class_defs:
            qual = f"{prefix}.{cls_node.name}" if prefix else cls_node.name
            fqn = f"{module_name}.{qual}"
            creation_store = CreatedClassStore.of_module_callees(cls_node, callees)
            classes.append(
                _build_class_record(
                    cls_node,
                    module_name=module_name,
                    qual=qual,
                    top_bindings=top_bindings,
                    local_top_level=local_top_level,
                    free_names=free_name_facts.for_node(cls_node),
                    member_types=collector.class_member_type_rows(fqn),
                    subclass_hook_computes=(
                        creation_store.subclass_hook_bindings().computed
                        or creation_store.instance_new_computes()
                    ),
                    method_digests=_method_digests(cls_node),
                )
            )
            _collect_classes(cls_node.body, qual)

    _collect_classes(tuple(stmt for stmt, _guard in top_level_decls), "")

    symbols: list[QuerySymbolRecord] = []
    seen_symbol_names: set[str] = set()
    handler_ordinals: dict[str, int] = defaultdict(int)
    symbol_probe = _LexicalSymbolProbe(
        module_name=module_name,
        symbols=symbols,
        seen_names=seen_symbol_names,
        handler_ordinals=handler_ordinals,
        free_names=free_name_facts,
        source=source_text.text,
    )
    for stmt, guard_free_names in top_level_decls:
        symbol_probe.visit_stmt(stmt, guard_free_names)
    for declaration in collector.nested_functions:
        symbol_probe.visit_stmt(declaration.node, (), scope=declaration.scope)

    lightweight = collect_module_lightweight_declarations(tree)
    record_factory = partial(
        QueryModuleRecord,
        import_name=module_name,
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
        namespace_dests=tuple(filter(None, collector.namespace_dests)),
        param_signatures=tuple(collector.param_signatures),
        call_args=tuple(collector.call_args),
        member_bindings=tuple(collector.member_bindings),
        signatures=tuple(collector.signatures),
        call_shapes=tuple(collector.call_shapes),
        class_calls=tuple(collector.class_calls),
        constructions=tuple(collector.constructions),
        receiver_constructions=tuple(collector.receiver_constructions),
        super_calls=tuple(collector.super_calls),
        runtime_class_bases=tuple(
            _resolve_expr_to_symbol(base, top_bindings, module_name, local_top_level)
            for base in runtime_bases.bases
        ),
        docstrings=tuple(collector.docstrings),
        top_import_bindings=tuple(sorted(top_bindings.items())),
        type_checking_imports=type_checking_imports,
        symbol_local_imports=symbol_local_imports,
    )
    return ModuleSummary(
        inputs=inputs,
        source_text=source_text,
        record_factory=record_factory,
        references=tuple(collector.references),
        field_accesses=tuple(collector.field_accesses),
        call_sites=tuple(collector.call_sites),
    )
