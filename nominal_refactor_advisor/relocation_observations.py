"""Relocation shapes: where an absence or kind probe reappears under another spelling.

Removing an `x is None` probe or a kind comparison does not remove the branch
when the fact moves somewhere a probe detector does not look: a family member
that answers which member it is, a property that derives a fixed answer from
the object's own state, a method that takes both branches as callables, a
0/1 tuple, or an `X | None` parameter.
These families collect each spelling so the count cannot drop while the branch
stays.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import ast
import builtins
import re
from collections import defaultdict
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import ClassVar, cast

from metaclass_registry import AutoRegisterMeta

from nominal_refactor_advisor.hidden_imports import top_level_imported_modules
from nominal_refactor_advisor.annotation_semantics import (
    NominalAnnotationSourceAuthority,
    TypeWrapper,
)
from nominal_refactor_advisor.ast_field_decoders import (
    TYPE_PARAMETERS,
    declared_annotations,
    optional_values,
    variadic_parameters,
)
from nominal_refactor_advisor.ast_projection import (
    AstNameFamily,
    ExpressionReference,
    ShallowAstNodeProbe,
)
from nominal_refactor_advisor.ast_tools import (
    ParsedModule,
    ParsedModuleFact,
    PresenceSiteModuleFamilyMixin,
)
from nominal_refactor_advisor.class_index import (
    ABSTRACT_METHOD_DECORATOR,
    CLASS_METHOD_DECORATOR,
    OVERLOAD_DECORATOR,
    PROPERTY_DECORATORS,
    STATIC_METHOD_DECORATOR,
    ModuleNominalBindingAuthority,
    ModuleNominalBindingSnapshot,
    module_import_aliases,
)
from nominal_refactor_advisor.class_symbols import ClassSymbolResolutionAuthority
from nominal_refactor_advisor.foreign_family import (
    ConditionalBlock,
    ConditionalExpression,
    FunctionDefinition,
    ImportFromStatement,
    ImportStatement,
    MatchCase,
    NameExpression,
)
from nominal_refactor_advisor.observation_families import (
    ShapeFamily,
    TypeArgumentResolver,
)
from nominal_refactor_advisor.probe_owner import (
    ProbeOwner,
    ProbeOwnerResolver,
    UnresolvedProbeOwner,
)
from nominal_refactor_advisor.restated_fact_observations import (
    RestatingSiteFamily,
    RestatingSiteModule,
)
from nominal_refactor_advisor.observation_shapes import (
    LinenoSymbolObservationMixin,
    RestatingSite,
)

def statements_of(scope: ast.AST) -> list[ast.stmt]:
    """The statement list of a module, class or def."""

    match scope:
        case ast.Module(body=body) | ast.ClassDef(body=body):
            return body
        case ast.FunctionDef(body=body) | ast.AsyncFunctionDef(body=body):
            return body
    return []


@dataclass(frozen=True)
class ScopedDefinition:
    """A def statement with its dotted name and immediate lexical scope."""

    qualname: str
    node: ast.FunctionDef | ast.AsyncFunctionDef
    owner: ast.AST


def scoped_definitions(parsed_module: ParsedModule) -> Iterator[ScopedDefinition]:
    """Every def in the module, named by its enclosing classes and functions."""

    children = parsed_module.syntax_index.named_scope_children
    for prefix, scope in walk_scopes(parsed_module):
        for nested in FunctionDefinition.within(children[scope]):
            yield ScopedDefinition(
                f"{prefix}{nested.name}",
                cast(ast.FunctionDef | ast.AsyncFunctionDef, nested),
                scope,
            )


def walk_scopes(parsed_module: ParsedModule) -> Iterator[tuple[str, ast.AST]]:
    """The module, every class and every def, each with the prefix of its members."""

    children = parsed_module.syntax_index.named_scope_children
    stack: list[tuple[str, ast.AST]] = [("", parsed_module.module)]
    while stack:
        prefix, scope = stack.pop()
        yield prefix, scope
        for nested in children[scope]:
            stack.append((f"{prefix}{nested.name}.", nested))


def scoped_classes(parsed_module: ParsedModule) -> Iterator[tuple[str, ast.ClassDef]]:
    """Every original class with its dotted name, retaining the scope walk's order."""

    children = parsed_module.syntax_index.named_scope_children
    for prefix, scope in walk_scopes(parsed_module):
        for nested in children[scope]:
            if isinstance(nested, ast.ClassDef):
                yield f"{prefix}{nested.name}", nested


def bound_classes(
    parsed_module: ParsedModule,
) -> Iterator[tuple[str, ast.ClassDef, ModuleNominalBindingSnapshot]]:
    """Every class in the module with its dotted name and the module bindings its
    body's decorators resolve through, taken in one pass."""

    classes = tuple(scoped_classes(parsed_module))
    snapshots = ModuleNominalBindingAuthority(parsed_module).snapshots_before(
        node.lineno for _qualname, node in classes
    )
    for qualname, node in classes:
        yield qualname, node, snapshots[node.lineno]


def statements_after_docstring(body: list[ast.stmt]) -> list[ast.stmt]:
    match body:
        case [ast.Expr(value=ast.Constant(value=str())), *rest]:
            return rest
    return body


class _NameIdProbe(ShallowAstNodeProbe):
    """Read `node.id` when `node` is an `ast.Name`."""

    def __init__(self) -> None:
        self.name: str | None = None

    def visit_Name(self, node: ast.Name) -> None:
        self.name = node.id


def _name_id_or_none(node: ast.AST) -> str | None:
    probe = _NameIdProbe()
    probe.visit(node)
    return probe.name


class _DeleteOnlyParamsProbe(ShallowAstNodeProbe):
    """Whether a statement is `del p1, ...` targeting only method parameter names."""

    def __init__(self, parameters: frozenset[str]) -> None:
        self._parameters = parameters
        self.matches = False

    def visit_Delete(self, node: ast.Delete) -> None:
        self.matches = bool(node.targets) and all(
            (name := _name_id_or_none(target)) is not None and name in self._parameters
            for target in node.targets
        )


def _deletes_only_parameters(statement: ast.stmt, parameters: frozenset[str]) -> bool:
    probe = _DeleteOnlyParamsProbe(parameters)
    probe.visit(statement)
    return probe.matches


def effective_method_statements(
    body: list[ast.stmt], parameters: frozenset[str]
) -> list[ast.stmt]:
    """Body statements after any docstring and unused-parameter `del` statements."""

    return [
        statement
        for statement in statements_after_docstring(body)
        if not _deletes_only_parameters(statement, parameters)
    ]


class _EllipsisOrNotImplementedProbe(ShallowAstNodeProbe):
    """Whether a single body statement is `...` or `raise NotImplementedError(...)`."""

    def __init__(self) -> None:
        self.is_stub = False
        self._in_raise = False

    def visit_Expr(self, node: ast.Expr) -> None:
        self.visit(node.value)

    def visit_Constant(self, node: ast.Constant) -> None:
        if not self._in_raise and node.value is builtins.Ellipsis:
            self.is_stub = True

    def visit_Raise(self, node: ast.Raise) -> None:
        if node.exc is not None:
            self._in_raise = True
            self.visit(node.exc)
            self._in_raise = False

    def visit_Name(self, node: ast.Name) -> None:
        if self._in_raise and node.id == "NotImplementedError":
            self.is_stub = True

    def visit_Call(self, node: ast.Call) -> None:
        if self._in_raise and _name_id_or_none(node.func) == "NotImplementedError":
            self.is_stub = True


def declares_abstract_stub(
    node: ast.FunctionDef | ast.AsyncFunctionDef, bindings: ModuleNominalBindingSnapshot
) -> bool:
    """Whether `node` is an uncallable abstract stub (`@abstractmethod`, `@overload`,
    `...`, or `raise NotImplementedError`), as distinct from a concrete `pass`/`return` no-op."""

    if bindings.decorated_by(node, (ABSTRACT_METHOD_DECORATOR, OVERLOAD_DECORATOR)):
        return True
    statements = statements_after_docstring(node.body)
    if len(statements) != 1:
        return False
    probe = _EllipsisOrNotImplementedProbe()
    probe.visit(statements[0])
    return probe.is_stub


def takes_only_receiver(node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    arguments = node.args
    return (
        len([*arguments.posonlyargs, *arguments.args]) == 1
        and not variadic_parameters(arguments)
        and not arguments.kwonlyargs
    )


def declares_abstract(
    node: ast.FunctionDef | ast.AsyncFunctionDef, bindings: ModuleNominalBindingSnapshot
) -> bool:
    """An abstract declaration asks the question; it answers nothing."""

    if bindings.decorated_by(node, (ABSTRACT_METHOD_DECORATOR,)):
        return True
    match statements_after_docstring(node.body):
        case [] | [ast.Pass()] | [ast.Expr(value=ast.Constant(value=builtins.Ellipsis))]:
            return True
        case [
            ast.Raise(
                exc=ast.Name(id="NotImplementedError")
                | ast.Call(func=ast.Name(id="NotImplementedError"))
            )
        ]:
            return True
    return False


def is_frozen_record(
    node: ast.ClassDef, bindings: ModuleNominalBindingSnapshot
) -> bool:
    """A frozen dataclass or a NamedTuple: its state is fixed once built.

    The decorator and the base are resolved through the module's bindings, so a
    local class named `dataclass` or `NamedTuple` is not one.
    """

    def resolves_to(reference: ast.expr, qualified_name: str) -> bool:
        parts = ExpressionReference.decoded(
            ClassSymbolResolutionAuthority.reference_node(reference)
        ).attribute_chain
        return parts is not None and bindings.reference_for(parts).has_bound_name(qualified_name)

    if any(resolves_to(base, "typing.NamedTuple") for base in node.bases):
        return True
    return any(
        isinstance(decorator, ast.Call)
        and resolves_to(decorator.func, "dataclasses.dataclass")
        and any(
            keyword.arg == "frozen"
            and isinstance(keyword.value, ast.Constant)
            and keyword.value.value is True
            for keyword in decorator.keywords
        )
        for decorator in node.decorator_list
    )


def function_nodes(node: ast.FunctionDef | ast.AsyncFunctionDef) -> Iterator[ast.AST]:
    """The nodes of one function body, not of the functions or classes it nests."""

    for statement in node.body:
        yield from scope_nodes(statement)


def scope_nodes(node: ast.AST) -> Iterator[ast.AST]:
    stack: list[ast.AST] = [node]
    while stack:
        current = stack.pop()
        yield current
        if isinstance(current, (*FunctionDefinition.members, ast.ClassDef, ast.Lambda)):
            continue
        children = tuple(ast.iter_child_nodes(current))
        if children:
            stack.extend(reversed(children))


# ---- the class shapes every family join reads


@dataclass(frozen=True)
class ConstantAnswer:
    """A member whose declaration answers with one constant."""

    member: str
    value: str
    lineno: int


@dataclass(frozen=True)
class FoldDeclaration:
    """A method that returns a call of exactly one of its callable parameters."""

    member: str
    called_parameter: str
    lineno: int


@dataclass
class ChurchFamilySummary:
    """Accumulated override actions for one `(family, method_name)` Church-dispatch group."""

    behaviors: set[tuple[str, str]] = field(default_factory=set)
    callback_invocations: int = 0
    parametric_returns: set[str] = field(default_factory=set)

    def is_church_encoded(self) -> bool:
        return (
            (self.callback_invocations > 0 and len(self.behaviors) >= 2)
            or len(self.parametric_returns) >= 2
        )


class ChurchDispatchRole(ABC, metaclass=AutoRegisterMeta):
    """How one family member overrides a Church-encoded dispatch method."""

    __registry_key__ = "tag"
    tag: ClassVar[str]

    @classmethod
    @abstractmethod
    def describe(cls, class_name: str, parameter: str) -> str:
        raise NotImplementedError

    @classmethod
    @abstractmethod
    def record_in(cls, summary: ChurchFamilySummary, parameter: str) -> None:
        raise NotImplementedError


class NoOpChurchRole(ChurchDispatchRole):
    tag = "noop"

    @classmethod
    def describe(cls, class_name: str, parameter: str) -> str:
        del parameter
        return f"{class_name} is a no-op"

    @classmethod
    def record_in(cls, summary: ChurchFamilySummary, parameter: str) -> None:
        del parameter
        summary.behaviors.add((cls.tag, ""))


class CallParamChurchRole(ChurchDispatchRole):
    tag = "call_param"

    @classmethod
    def describe(cls, class_name: str, parameter: str) -> str:
        return f"{class_name} calls `{parameter}`"

    @classmethod
    def record_in(cls, summary: ChurchFamilySummary, parameter: str) -> None:
        summary.behaviors.add((cls.tag, parameter))
        summary.callback_invocations += 1


class ReturnParamChurchRole(ChurchDispatchRole):
    """Shared rendering for roles whose override returns one caller parameter."""

    @classmethod
    def describe(cls, class_name: str, parameter: str) -> str:
        return f"{class_name} returns `{parameter}`"


class ParametricReturnChurchRole(ReturnParamChurchRole):
    tag = "parametric_return"

    @classmethod
    def record_in(cls, summary: ChurchFamilySummary, parameter: str) -> None:
        summary.behaviors.add((cls.tag, parameter))
        summary.parametric_returns.add(parameter)


class TypedReturnChurchRole(ReturnParamChurchRole):
    tag = "typed_return"

    @classmethod
    def record_in(cls, summary: ChurchFamilySummary, parameter: str) -> None:
        summary.behaviors.add((cls.tag, parameter))


@dataclass(frozen=True)
class ChurchDispatchDeclaration:
    """A concrete family override that only picks/calls a caller parameter or no-ops."""

    member: str
    role: type[ChurchDispatchRole]
    parameter: str
    lineno: int


_PARAMETRIC_QUALIFIED_ANNOTATIONS = frozenset(
    {
        "typing.Any",
        "typing_extensions.Any",
        "builtins.object",
        "typing.Callable",
        "collections.abc.Callable",
    }
)


class _CallCalleeProbe(ShallowAstNodeProbe):
    """Read `node.func` when `node` is an `ast.Call`."""

    def __init__(self) -> None:
        self.call: ast.Call | None = None

    def visit_Call(self, node: ast.Call) -> None:
        self.call = node


def _call_or_none(node: ast.AST) -> ast.Call | None:
    probe = _CallCalleeProbe()
    probe.visit(node)
    return probe.call


class _TypeVarModuleVisitor(ShallowAstNodeProbe):
    """Collect module-level `T = TypeVar(...)` / `P = ParamSpec(...)` bindings."""

    def __init__(self) -> None:
        self.names: set[str] = set()

    def visit_Assign(self, node: ast.Assign) -> None:
        if len(node.targets) != 1:
            return
        name = _name_id_or_none(node.targets[0])
        call = _call_or_none(node.value)
        if (
            name is not None
            and call is not None
            and ExpressionReference.decoded(call.func).terminal_name
            in ("TypeVar", "ParamSpec")
        ):
            self.names.add(name)


def _module_type_var_names(parsed_module: ParsedModule) -> frozenset[str]:
    visitor = _TypeVarModuleVisitor()
    for statement in parsed_module.module.body:
        visitor.visit(statement)
    return frozenset(visitor.names)


class _SubscriptBaseProbe(ShallowAstNodeProbe):
    """Unwrap `X[...]` to `X`, returning any other expression unchanged."""

    def __init__(self, node: ast.AST) -> None:
        self.base: ast.AST = node

    def visit_Subscript(self, node: ast.Subscript) -> None:
        self.base = node.value


def _is_parametric_parameter(
    parameter: ast.arg,
    bindings: ModuleNominalBindingSnapshot,
    type_vars: frozenset[str],
) -> bool:
    """Whether `parameter` is unannotated, a TypeVar, `Any`/`object`, or `Callable`."""

    annotations = declared_annotations(parameter)
    if not annotations:
        return True
    parsed = NominalAnnotationSourceAuthority.expression_or_none(annotations[0])
    if parsed is None:
        return False
    base_probe = _SubscriptBaseProbe(parsed)
    base_probe.visit(parsed)
    base = base_probe.base
    name = _name_id_or_none(base)
    if name is not None and name in type_vars:
        return True
    parts = ExpressionReference.decoded(base).attribute_chain
    if parts is None:
        return False
    reference = bindings.reference_for(parts)
    return any(
        reference.has_bound_name(qualified)
        for qualified in _PARAMETRIC_QUALIFIED_ANNOTATIONS
    )


class _NoneConstantProbe(ShallowAstNodeProbe):
    """Whether an AST expression is literally `None`."""

    def __init__(self) -> None:
        self.is_none_constant = False

    def visit_Constant(self, node: ast.Constant) -> None:
        self.is_none_constant = node.value is None


def _is_none_constant(node: ast.AST) -> bool:
    probe = _NoneConstantProbe()
    probe.visit(node)
    return probe.is_none_constant


def _call_uses_only_names(call: ast.Call, allowed_names: frozenset[str]) -> bool:
    argument_nodes = (*call.args, *(keyword.value for keyword in call.keywords))
    return all(
        (name := _name_id_or_none(argument)) is not None and name in allowed_names
        for argument in argument_nodes
    )


class _TupleElementsProbe(ShallowAstNodeProbe):
    """Extract elements when a node is an `ast.Tuple`, else empty."""

    def __init__(self) -> None:
        self.elements: tuple[ast.expr, ...] = ()

    def visit_Tuple(self, node: ast.Tuple) -> None:
        self.elements = tuple(node.elts)


class _ChurchStatementProbe(ShallowAstNodeProbe):
    """Classify one stripped method statement as no-op, parameter return, or parameter call."""

    def __init__(
        self,
        parameter_args: Mapping[str, ast.arg],
        allowed_call_args: frozenset[str],
        bindings: ModuleNominalBindingSnapshot,
        type_vars: frozenset[str],
        receiver: str = "",
    ) -> None:
        self._parameter_args = parameter_args
        self._allowed_call_args = allowed_call_args
        self._bindings = bindings
        self._type_vars = type_vars
        self._receiver = receiver
        self.role: type[ChurchDispatchRole] | None = None
        self.parameter = ""

    def visit_Pass(self, node: ast.Pass) -> None:
        del node
        self.role = NoOpChurchRole

    def visit_Return(self, node: ast.Return) -> None:
        returned = optional_values(node)
        if not returned or _is_none_constant(returned[0]):
            self.role = NoOpChurchRole
            return
        value = returned[0]
        tuple_probe = _TupleElementsProbe()
        tuple_probe.visit(value)
        if tuple_probe.elements:
            if all(_is_none_constant(element) for element in tuple_probe.elements):
                self.role = NoOpChurchRole
                return
            called_params: list[str] = []
            all_simple = True
            for element in tuple_probe.elements:
                called = self._param_call_name(element)
                if called is not None:
                    called_params.append(called)
                elif not self._is_simple_tuple_element(element):
                    all_simple = False
                    break
            if all_simple and len(called_params) == 1:
                self.role = CallParamChurchRole
                self.parameter = called_params[0]
                return
        selected = _name_id_or_none(value)
        if selected is not None and selected in self._parameter_args:
            self.role = (
                ParametricReturnChurchRole
                if _is_parametric_parameter(
                    self._parameter_args[selected], self._bindings, self._type_vars
                )
                else TypedReturnChurchRole
            )
            self.parameter = selected
            return
        self._check_param_call(value)

    def _is_simple_tuple_element(self, expr: ast.expr) -> bool:
        if _is_none_constant(expr):
            return True
        name = _name_id_or_none(expr)
        if name is not None and name in self._allowed_call_args:
            return True
        if self._receiver and _receiver_attr_or_none(expr, self._receiver) is not None:
            return True
        return False

    def _param_call_name(self, expr: ast.expr) -> str | None:
        call = _call_or_none(expr)
        if call is None:
            return None
        called = _name_id_or_none(call.func)
        if (
            called is not None
            and called in self._parameter_args
            and _call_uses_only_names(call, self._allowed_call_args)
        ):
            return called
        return None

    def visit_Expr(self, node: ast.Expr) -> None:
        self._check_param_call(node.value)

    def _check_param_call(self, expr: ast.expr) -> None:
        called = self._param_call_name(expr)
        if called is not None:
            self.role = CallParamChurchRole
            self.parameter = called

    def declaration(self, name: str, lineno: int) -> ChurchDispatchDeclaration | None:
        if self.role is None:
            return None
        return ChurchDispatchDeclaration(name, self.role, self.parameter, lineno)


def _classify_church_dispatch(
    name: str,
    statement: ast.FunctionDef | ast.AsyncFunctionDef,
    effective: list[ast.stmt],
    parameter_args: Mapping[str, ast.arg],
    allowed_call_args: frozenset[str],
    bindings: ModuleNominalBindingSnapshot,
    type_vars: frozenset[str],
    receiver: str = "",
) -> ChurchDispatchDeclaration | None:
    if name.startswith("__") and name.endswith("__"):
        return None
    if not parameter_args:
        return None
    if not effective:
        return ChurchDispatchDeclaration(name, NoOpChurchRole, "", statement.lineno)
    if len(effective) != 1:
        return None
    probe = _ChurchStatementProbe(
        parameter_args, allowed_call_args, bindings, type_vars, receiver=receiver
    )
    probe.visit(effective[0])
    return probe.declaration(name, statement.lineno)


def absence_tuple_arities(node: ast.FunctionDef | ast.AsyncFunctionDef) -> frozenset[int]:
    """The arities a function returns when every return is `()` or `(x,)`
    (absence spelled as a collection); empty when any return is something else."""

    arities: set[int] = set()
    for child in function_nodes(node):
        match child:
            case ast.Return(value=ast.Tuple(elts=elements)) if len(
                elements
            ) <= 1 and not any(isinstance(element, ast.Starred) for element in elements):
                arities.add(len(elements))
            case ast.Return():
                return frozenset()
    return frozenset(arities)


@dataclass(frozen=True)
class TupleArity:
    """A member whose every return is `()` or a one-element tuple, and which."""

    member: str
    arities: frozenset[int]
    lineno: int


@dataclass
class ClassBodyReading:
    """One pass over a class body sorting each member declaration by how it answers.

    A constant answer is a zero-argument method or property returning one bool
    or str constant, a class attribute assigned a bool constant, or a `ClassVar`
    assigned a bool or str constant. Abstract declarations and bare annotations
    answer nothing; every other declaration is computed.
    """

    bindings: ModuleNominalBindingSnapshot
    answers: list[ConstantAnswer]
    computed: set[str]
    declared: set[str]
    folds: list[FoldDeclaration]
    arities: list[TupleArity]
    church_dispatches: list[ChurchDispatchDeclaration]
    type_vars: frozenset[str] = frozenset()

    @classmethod
    def of(
        cls,
        node: ast.ClassDef,
        bindings: ModuleNominalBindingSnapshot,
        module_type_vars: frozenset[str] = frozenset(),
    ) -> ClassBodyReading:
        class_type_vars = module_type_vars | frozenset(TYPE_PARAMETERS.names(node))
        reading = cls(bindings, [], set(), set(), [], [], [], class_type_vars)
        for statement in node.body:
            reading.read(statement)
        return reading

    def read(self, statement: ast.stmt) -> None:
        match statement:
            case ast.FunctionDef(name=name) | ast.AsyncFunctionDef(name=name) | ast.Assign(
                targets=[ast.Name(id=name)]
            ) | ast.AnnAssign(target=ast.Name(id=name)):
                self.declared.add(name)
        match statement:
            case ast.FunctionDef(name=name) | ast.AsyncFunctionDef(name=name):
                self.read_definition(name, statement)
            case ast.Assign(
                targets=[ast.Name(id=name)], value=ast.Constant(value=bool() as value)
            ) if not name.startswith("__"):
                self.answers.append(ConstantAnswer(name, repr(value), statement.lineno))
            case ast.AnnAssign(
                target=ast.Name(id=name),
                annotation=annotation,
                value=ast.Constant(value=bool() | str() as value),
            ) if not name.startswith("__") and "ClassVar" in ast.unparse(annotation):
                self.answers.append(ConstantAnswer(name, repr(value), statement.lineno))
            case ast.AnnAssign(target=ast.Name(id=name), value=ast.expr()) | ast.Assign(
                targets=[ast.Name(id=name)]
            ):
                self.computed.add(name)

    def read_definition(
        self, name: str, statement: ast.FunctionDef | ast.AsyncFunctionDef
    ) -> None:
        arities = absence_tuple_arities(statement)
        if arities:
            self.arities.append(TupleArity(name, arities, statement.lineno))
        is_staticmethod = self.bindings.decorated_by(
            statement, (STATIC_METHOD_DECORATOR,)
        )
        positional = [*statement.args.posonlyargs, *statement.args.args]
        value_args = (
            [*positional, *statement.args.kwonlyargs]
            if is_staticmethod
            else [*positional[1:], *statement.args.kwonlyargs]
        )
        parameter_args = {argument.arg: argument for argument in value_args}
        parameter_names = frozenset(parameter_args)
        receiver = "" if is_staticmethod or not positional else positional[0].arg
        allowed_call_args = parameter_names | (
            frozenset() if not receiver else frozenset((receiver,))
        )
        effective = effective_method_statements(statement.body, parameter_names)
        if not declares_abstract_stub(statement, self.bindings):
            method_type_vars = self.type_vars | frozenset(
                TYPE_PARAMETERS.names(statement)
            )
            church = _classify_church_dispatch(
                name,
                statement,
                effective,
                parameter_args,
                allowed_call_args,
                self.bindings,
                method_type_vars,
                receiver=receiver,
            )
            if church is not None:
                self.church_dispatches.append(church)
        if declares_abstract(statement, self.bindings):
            return
        match statements_after_docstring(statement.body):
            case [ast.Return(value=ast.Constant(value=bool() | str() as value))] if (
                not name.startswith("__") and takes_only_receiver(statement)
            ):
                self.answers.append(ConstantAnswer(name, repr(value), statement.lineno))
                return
        match effective:
            case [ast.Return(value=ast.Call(func=ast.Name(id=called)))] if (
                called in parameter_names and len(parameter_names) >= 2
            ):
                self.folds.append(FoldDeclaration(name, called, statement.lineno))
        self.computed.add(name)


@dataclass(frozen=True)
class ClassShape:
    """The members one class declares, and which of them it computes.

    `symbol` is the class's module-qualified name, the key the compact class
    index (`CompactClassFamilyIndex`) resolves its bases under.
    """

    symbol: str
    declared: frozenset[str]
    computed: frozenset[str]
    zero_one_methods: frozenset[str] = frozenset()
    church_methods: frozenset[str] = frozenset()

    @classmethod
    def of(
        cls,
        parsed_module: ParsedModule,
        qualname: str,
        node: ast.ClassDef,
        bindings: ModuleNominalBindingSnapshot,
        module_type_vars: frozenset[str] = frozenset(),
    ) -> ClassShape:
        reading = ClassBodyReading.of(node, bindings, module_type_vars)
        return cls(
            symbol=f"{parsed_module.module_name}.{qualname}",
            declared=frozenset(reading.declared),
            computed=frozenset(reading.computed),
            zero_one_methods=frozenset(arity.member for arity in reading.arities),
            church_methods=frozenset(item.member for item in reading.church_dispatches),
        )


@dataclass(frozen=True)
class ClassShapesModule:
    module_name: str
    classes: tuple[ClassShape, ...]


class ClassShapeFamily(ShapeFamily[ClassShapesModule]):
    """Each class's bases and the member answers family joins compare."""

    item_type = ClassShapesModule

    @classmethod
    def collect(cls, parsed_module: ParsedModule) -> list[ClassShapesModule]:
        module_type_vars = _module_type_var_names(parsed_module)
        return [
            ClassShapesModule(
                parsed_module.module_name,
                tuple(
                    ClassShape.of(parsed_module, qualname, node, bindings, module_type_vars)
                    for qualname, node, bindings in bound_classes(parsed_module)
                ),
            )
        ]


# ---- consumers: where an answer selects a branch, or a call passes lambdas


@dataclass(frozen=True)
class MemberUse(LinenoSymbolObservationMixin):
    """`x.member` used by a consumer: where, and what `x` is declared to be.

    `receiver` is `x` as its module declares it (`DeclaredPathProbeOwner`):
    a parameter's annotation, the method's own class, a member's annotation or
    a declared return, a declared collection's element, or a local bound from
    one. The scan's declarations resolve it to the class it is declared as
    (`ProbeOwner.resolved`); anything else says why it stays unresolved.
    """

    file_path: str
    lineno: int
    symbol: str
    member: str
    receiver: ProbeOwner


@dataclass(frozen=True)
class BranchRead(MemberUse):
    """`x.member` (or `x.member()`) read in a test that selects a branch."""

    called: bool
    body_sources: tuple[str, ...]
    """The modules the selected branches draw their imported names from: moving a
    branch onto another module makes that module import these."""


@dataclass(frozen=True)
class LambdaCall(MemberUse):
    """`x.member(...)` called with two or more lambdas."""

    lambdas: int


@dataclass(frozen=True)
class ConsumerShapesModule:
    """A module's member uses."""

    module_name: str
    branch_reads: tuple[BranchRead, ...]
    lambda_calls: tuple[LambdaCall, ...]
    imported_modules: tuple[str, ...]
    """The modules this module imports at top level."""


def branch_bodies(node: ast.AST) -> Iterator[ast.AST]:
    """The code a branch test at this node selects between."""

    for block in ConditionalBlock.within((node,)):
        yield from (*block.body, *block.orelse)
    for expression in ConditionalExpression.within((node,)):
        yield from (expression.body, expression.orelse)
    for case in MatchCase.within((node,)):
        yield from case.body


def _imported_name_sources(parsed_module: ParsedModule) -> Mapping[str, str]:
    """Each name a top-level import binds, with the module it comes from."""

    sources: dict[str, str] = {}
    body = parsed_module.module.body
    for statement in ImportStatement.within(body):
        for alias in statement.names:
            root = alias.name.partition(".")[0]
            sources[alias.asname or root] = alias.name if alias.asname else root
    for imported in ImportFromStatement.within(body):
        resolved = parsed_module.module_path_identity.resolve_import_from_module(
            imported_module=imported.module, level=imported.level
        )
        if resolved is not None:
            for alias in imported.names:
                if alias.name != "*":
                    sources[alias.asname or alias.name] = resolved
    return sources


def branch_tests(node: ast.AST) -> Iterator[ast.expr]:
    """The expressions whose truth selects a branch at this node."""

    match node:
        case ast.If(test=test) | ast.While(test=test) | ast.IfExp(test=test):
            yield test
        case ast.comprehension(ifs=tests):
            yield from tests
        case ast.match_case(guard=ast.expr() as guard):
            yield guard


def tested_reads(test: ast.expr) -> Iterator[tuple[ast.expr, str, bool]]:
    """Attribute reads a branch test decides on, through `not`, `and` and `or`."""

    match test:
        case ast.UnaryOp(op=ast.Not(), operand=operand):
            yield from tested_reads(operand)
        case ast.BoolOp(values=values):
            for value in values:
                yield from tested_reads(value)
        case ast.Attribute(attr=member):
            yield test, member, False
        case ast.Call(func=ast.Attribute(attr=member), args=[], keywords=[]):
            yield test, member, True


def enclosing_symbols(parsed_module: ParsedModule) -> dict[int, str]:
    """The dotted name of the def or class enclosing each node."""

    children = parsed_module.syntax_index.named_scope_children
    symbols: dict[int, str] = {}
    for prefix, scope in walk_scopes(parsed_module):
        symbol = prefix.rstrip(".") or "<module>"
        for statement in statements_of(scope):
            for node in scope_nodes(statement):
                symbols[id(node)] = symbol
        for nested in children[scope]:
            for child in ast.iter_child_nodes(nested):
                if not isinstance(child, ast.stmt):
                    for node in ast.walk(child):
                        symbols.setdefault(id(node), symbol)
    return symbols


class ConsumerShapeFamily(ShapeFamily[ConsumerShapesModule]):
    """Branch tests that read a member, and calls that pass two or more lambdas."""

    item_type = ConsumerShapesModule

    @staticmethod
    def receiver(node: ast.expr, resolver: ProbeOwnerResolver) -> ProbeOwner:
        """The object `node.member` or `node.member()` is read from, as its module declares it."""

        match node:
            case ast.Attribute(value=receiver) | ast.Call(
                func=ast.Attribute(value=receiver)
            ):
                return resolver.owner(receiver)
        return UnresolvedProbeOwner(f"`{ast.unparse(node)}` reads no member")

    @classmethod
    def collect(cls, parsed_module: ParsedModule) -> list[ConsumerShapesModule]:
        index = parsed_module.syntax_index
        resolver = ProbeOwnerResolver.of(parsed_module)
        reads = []
        calls = []
        file_path = parsed_module.file_path
        sources = _imported_name_sources(parsed_module)
        for node_type in (ast.If, ast.While, ast.IfExp, ast.comprehension, ast.match_case):
            for node_index, node in index.indexed_nodes_of_type(node_type):
                tests = tuple(branch_tests(node))
                if not tests:
                    continue
                symbol = index.lexical_symbol(node_index)
                for test in tests:
                    for read, member, called in tested_reads(test):
                        reads.append(
                            BranchRead(
                                file_path,
                                read.lineno,
                                symbol,
                                member,
                                cls.receiver(read, resolver),
                                called,
                                tuple(
                                    sorted(
                                        {
                                            sources[name.id]
                                            for part in branch_bodies(node)
                                            for name in NameExpression.within(ast.walk(part))
                                            if name.id in sources
                                        }
                                    )
                                ),
                            )
                        )
        for node_index, node in index.indexed_nodes_of_type(ast.Call):
            match node:
                case ast.Call(func=ast.Attribute(attr=member), args=arguments, keywords=keywords):
                    lambdas = sum(
                        isinstance(argument, ast.Lambda)
                        for argument in (*arguments, *(keyword.value for keyword in keywords))
                    )
                    if lambdas >= 2:
                        calls.append(
                            LambdaCall(
                                file_path,
                                node.lineno,
                                index.lexical_symbol(node_index),
                                member,
                                cls.receiver(node, resolver),
                                lambdas,
                            )
                        )
        return [
            ConsumerShapesModule(
                parsed_module.module_name,
                tuple(reads),
                tuple(calls),
                top_level_imported_modules(parsed_module),
            )
        ]


# ---- site families, one per relocation detector


@dataclass(frozen=True)
class ModuleClassBodyReadings(ParsedModuleFact):
    """Per-class body readings derived once per module and shared across site families."""

    entries: tuple[tuple[str, ClassBodyReading], ...]

    @classmethod
    def derive(cls, parsed_module: ParsedModule) -> ModuleClassBodyReadings:
        module_type_vars = _module_type_var_names(parsed_module)
        return cls(
            tuple(
                (qualname, ClassBodyReading.of(node, bindings, module_type_vars))
                for qualname, node, bindings in bound_classes(parsed_module)
            )
        )


class ConstantAnswerSiteFamily(RestatingSiteFamily[RestatingSiteModule]):
    """A member declaration that answers with one constant: `group` is the member."""

    item_type = RestatingSiteModule
    focused_report_local_only = False

    @classmethod
    def sites(cls, parsed_module: ParsedModule) -> Iterator[RestatingSite]:
        for qualname, reading in parsed_module.fact(ModuleClassBodyReadings).entries:
            for answer in reading.answers:
                yield RestatingSite(
                    parsed_module.file_path,
                    answer.lineno,
                    f"{qualname}.{answer.member}",
                    answer.member,
                    (f"{parsed_module.module_name}.{qualname}", answer.value),
                )


def reads_through_self(expression: ast.expr) -> bool:
    """An attribute chain whose root is `self`: another of the record's own fields."""

    match expression:
        case ast.Name(id="self"):
            return True
        case ast.Attribute(value=inner):
            return reads_through_self(inner)
    return False


def _mutated_module_state(
    parsed_module: ParsedModule,
) -> tuple[frozenset[tuple[str, str]], frozenset[str]]:
    """Class attributes and module globals mutated after import inside functions.

    Comparing a frozen field against a mutable `ClassVar` (e.g.
    `self.generation == Declarations.generation` where `Declarations.changed`
    increments `cls.generation`) or a mutated module global is not fixed at
    construction."""

    mutated_attrs: set[tuple[str, str]] = set()
    mutated_globals: set[str] = set()

    def record_target(
        target: ast.AST,
        receiver_owners: dict[str, str],
        declared_globals: frozenset[str],
    ) -> None:
        match target:
            case ast.Attribute(value=ast.Name(id=owner), attr=attr):
                mutated_attrs.add((receiver_owners.get(owner, owner), attr))
            case ast.Name(id=name) if name in declared_globals:
                mutated_globals.add(name)
            case ast.Tuple(elts=elts) | ast.List(elts=elts):
                for elt in elts:
                    record_target(elt, receiver_owners, declared_globals)

    for definition in scoped_definitions(parsed_module):
        positional = (*definition.node.args.posonlyargs, *definition.node.args.args)
        receiver_owners = (
            {positional[0].arg: definition.owner.name}
            if isinstance(definition.owner, ast.ClassDef) and positional
            else {}
        )
        declared_globals = frozenset(
            name
            for node in ast.walk(definition.node)
            if isinstance(node, ast.Global)
            for name in node.names
        )
        for node in ast.walk(definition.node):
            match node:
                case ast.Assign(targets=targets):
                    for target in targets:
                        record_target(target, receiver_owners, declared_globals)
                case ast.AugAssign(target=target) | ast.AnnAssign(
                    target=target, value=ast.expr()
                ):
                    record_target(target, receiver_owners, declared_globals)
                case ast.Delete(targets=targets):
                    for target in targets:
                        record_target(target, receiver_owners, declared_globals)
                case ast.Call(
                    func=ast.Name(id="setattr" | "delattr"),
                    args=[ast.Name(id=owner), ast.Constant(value=str() as attr), *_],
                ):
                    mutated_attrs.add((receiver_owners.get(owner, owner), attr))
    return frozenset(mutated_attrs), frozenset(mutated_globals)


def own_state_probes(
    expression: ast.expr,
    *,
    mutated_attrs: frozenset[tuple[str, str]] = frozenset(),
    mutated_globals: frozenset[str] = frozenset(),
) -> Iterator[str]:
    """Each direct probe of one of the record's own fields: absence or a kind.

    A kind is a constant, an unmutated name or another object's unmutated
    attribute; a comparison with a computed value (`self.count == len(self.items)`),
    with another own field (`self.start == self.end`), or with a mutable class
    attribute (`self.generation == Declarations.generation`) is not fixed at
    construction.
    """

    for node in ast.walk(expression):
        match node:
            case ast.Compare(
                left=ast.Attribute(value=ast.Name(id="self")) as field,
                ops=[ast.Is() | ast.IsNot()],
                comparators=[ast.Constant(value=None)],
            ):
                yield f"probes `{ast.unparse(field)}` for absence"
            case ast.Call(
                func=ast.Name(id="isinstance"),
                args=[ast.Attribute(value=ast.Name(id="self")) as field, _],
            ):
                yield f"tests the kind of `{ast.unparse(field)}`"
            case ast.Compare(
                left=ast.Attribute(value=ast.Name(id="self")),
                comparators=[ast.Attribute() as other],
            ) if reads_through_self(other):
                pass
            case ast.Compare(
                left=ast.Attribute(value=ast.Name(id="self")),
                comparators=[ast.Attribute(value=ast.Name(id=owner), attr=attr)],
            ) if (owner, attr) in mutated_attrs:
                pass
            case ast.Compare(
                left=ast.Attribute(value=ast.Name(id="self")),
                comparators=[ast.Name(id=name)],
            ) if name in mutated_globals:
                pass
            case ast.Compare(
                left=ast.Attribute(value=ast.Name(id="self")) as field,
                ops=[ast.Eq() | ast.NotEq() | ast.Is() | ast.IsNot() | ast.In() | ast.NotIn()],
                comparators=[ast.Constant() | ast.Name() | ast.Attribute()],
            ):
                yield f"compares `{ast.unparse(field)}` with a kind"


PURE_BUILTINS = frozenset(
    ("all", "any", "bool", "frozenset", "isinstance", "issubclass", "len", "max", "min", "set", "sorted", "sum", "tuple")
)


def calls_only_pure_builtins(
    expression: ast.expr, snapshot: ModuleNominalBindingSnapshot
) -> bool:
    """Every call in the expression is a pure builtin the module does not shadow.

    A call of anything else (a method of a field, a global's accessor) can read
    state the record does not hold, so the answer is not fixed at construction.
    """

    for node in ast.walk(expression):
        match node:
            case ast.Call(func=ast.Name(id=name)) if name in PURE_BUILTINS and (
                snapshot.resolves_unshadowed_builtin(name)
            ):
                pass
            case ast.Call():
                return False
    return True


class OwnStateBoolSiteFamily(RestatingSiteFamily[RestatingSiteModule]):
    """A `-> bool` property or zero-argument method of a frozen record whose
    answer is a state of the record: its one return probes an own field for
    absence or a kind, and calls nothing but pure builtins."""

    item_type = RestatingSiteModule
    focused_report_local_only = False

    @classmethod
    def sites(cls, parsed_module: ParsedModule) -> Iterator[RestatingSite]:
        mutated_attrs, mutated_globals = _mutated_module_state(parsed_module)
        for qualname, node, bindings in bound_classes(parsed_module):
            if not is_frozen_record(node, bindings):
                continue
            for statement in node.body:
                match statement:
                    case ast.FunctionDef(
                        name=name,
                        returns=ast.Name(id="bool"),
                        body=body,
                    ) if takes_only_receiver(statement):
                        pass
                    case _:
                        continue
                match statements_after_docstring(body):
                    case [ast.Return(value=ast.expr() as expression)] if calls_only_pure_builtins(
                        expression, bindings
                    ):
                        probes = list(
                            own_state_probes(
                                expression,
                                mutated_attrs=mutated_attrs,
                                mutated_globals=mutated_globals,
                            )
                        )
                    case _:
                        continue
                match probes:
                    case [first, *_]:
                        accessed = (
                            "property"
                            if bindings.decorated_by(
                                statement, PROPERTY_DECORATORS
                            )
                            else "method"
                        )
                        yield RestatingSite(
                            parsed_module.file_path,
                            statement.lineno,
                            f"{qualname}.{name}",
                            name,
                            (
                                f"{parsed_module.module_name}.{qualname}",
                                accessed,
                                first,
                            ),
                        )


class LambdaFoldSiteFamily(RestatingSiteFamily[RestatingSiteModule]):
    """A method returning a call of exactly one of its callable parameters."""

    item_type = RestatingSiteModule
    focused_report_local_only = False

    @classmethod
    def sites(cls, parsed_module: ParsedModule) -> Iterator[RestatingSite]:
        for qualname, reading in parsed_module.fact(ModuleClassBodyReadings).entries:
            for fold in reading.folds:
                yield RestatingSite(
                    parsed_module.file_path,
                    fold.lineno,
                    f"{qualname}.{fold.member}",
                    fold.member,
                    (f"{parsed_module.module_name}.{qualname}", fold.called_parameter),
                )


class ChurchDispatchSiteFamily(
    PresenceSiteModuleFamilyMixin, RestatingSiteFamily[RestatingSiteModule]
):
    """A concrete class-family override that only picks/calls a parameter or no-ops."""

    item_type = RestatingSiteModule
    focused_report_local_only = False

    @classmethod
    def sites(cls, parsed_module: ParsedModule) -> Iterator[RestatingSite]:
        for qualname, reading in parsed_module.fact(ModuleClassBodyReadings).entries:
            for item in reading.church_dispatches:
                yield RestatingSite(
                    parsed_module.file_path,
                    item.lineno,
                    f"{qualname}.{item.member}",
                    item.member,
                    (
                        f"{parsed_module.module_name}.{qualname}",
                        item.role.tag,
                        item.parameter,
                    ),
                )


class _ReceiverAttrProbe(ShallowAstNodeProbe):
    """Read `<attr>` from `<receiver>.<attr>`."""

    def __init__(self, receiver: str) -> None:
        self._receiver = receiver
        self.attr: str | None = None

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if _name_id_or_none(node.value) == self._receiver:
            self.attr = node.attr


def _receiver_attr_or_none(node: ast.AST, receiver: str) -> str | None:
    probe = _ReceiverAttrProbe(receiver)
    probe.visit(node)
    return probe.attr


class _IdentityCompareOpProbe(ShallowAstNodeProbe):
    """Whether a comparison operator is `is` or `is not`."""

    def __init__(self) -> None:
        self.is_identity = False

    def visit_Is(self, node: ast.Is) -> None:
        del node
        self.is_identity = True

    def visit_IsNot(self, node: ast.IsNot) -> None:
        del node
        self.is_identity = True


class _OptionalTrampolineBodyVisitor(ShallowAstNodeProbe):
    """Collect `self.<attr> is [not] None` probes and parameter callback calls in one body."""

    def __init__(
        self, receiver: str, class_name: str, parameters: frozenset[str]
    ) -> None:
        self._receiver = receiver
        self._class_name = class_name
        self._parameters = parameters
        self.probed_attrs: set[str] = set()
        self.callback_calls: list[tuple[ast.Call, str]] = []
        self.wrapped_by_owner: set[int] = set()
        self.has_other_calls = False

    def visit_Compare(self, node: ast.Compare) -> None:
        if len(node.ops) == 1 and len(node.comparators) == 1:
            op_probe = _IdentityCompareOpProbe()
            op_probe.visit(node.ops[0])
            if op_probe.is_identity:
                if _is_none_constant(node.comparators[0]):
                    attr = _receiver_attr_or_none(node.left, self._receiver)
                    if attr is not None:
                        self.probed_attrs.add(attr)
                elif _is_none_constant(node.left):
                    attr = _receiver_attr_or_none(node.comparators[0], self._receiver)
                    if attr is not None:
                        self.probed_attrs.add(attr)

    def visit_Call(self, node: ast.Call) -> None:
        callee = _name_id_or_none(node.func)
        if callee is not None and callee in self._parameters:
            self.callback_calls.append((node, callee))
            return
        self.has_other_calls = True
        if self._is_owner_constructor(node):
            for argument in (*node.args, *(keyword.value for keyword in node.keywords)):
                if _call_or_none(argument) is not None:
                    self.wrapped_by_owner.add(id(argument))

    def _is_owner_constructor(self, call: ast.Call) -> bool:
        if _name_id_or_none(call.func) == self._class_name:
            return True
        func_call = _call_or_none(call.func)
        return (
            func_call is not None
            and _name_id_or_none(func_call.func) == "type"
            and len(func_call.args) == 1
            and not func_call.keywords
            and _name_id_or_none(func_call.args[0]) == self._receiver
        )


class _SimpleTrampolineStatementProbe(ShallowAstNodeProbe):
    """Whether every statement in a block is `return`, `if`, or a parameter callback call."""

    def __init__(self, parameters: frozenset[str]) -> None:
        self._parameters = parameters
        self.is_simple = False

    def visit_Return(self, node: ast.Return) -> None:
        del node
        self.is_simple = True

    def visit_Expr(self, node: ast.Expr) -> None:
        call = _call_or_none(node.value)
        self.is_simple = (
            call is not None
            and (callee := _name_id_or_none(call.func)) is not None
            and callee in self._parameters
        )

    def visit_If(self, node: ast.If) -> None:
        self.is_simple = all(
            _is_simple_trampoline_statement(child, self._parameters)
            for child in (*node.body, *node.orelse)
        )


def _is_simple_trampoline_statement(
    statement: ast.stmt, parameters: frozenset[str]
) -> bool:
    probe = _SimpleTrampolineStatementProbe(parameters)
    probe.visit(statement)
    return probe.is_simple


def _callback_passes_probed_attr(
    call: ast.Call, receiver: str, probed_attrs: frozenset[str]
) -> bool:
    return any(
        (attr := _receiver_attr_or_none(argument, receiver)) is not None
        and attr in probed_attrs
        for argument in (*call.args, *(keyword.value for keyword in call.keywords))
    )


class _ClassMethodCollector(ShallowAstNodeProbe):
    """Collect direct `def` / `async def` statements from a class body."""

    def __init__(self) -> None:
        self.methods: list[ast.FunctionDef | ast.AsyncFunctionDef] = []

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self.methods.append(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self.methods.append(node)


class OptionalFieldTrampolineSiteFamily(RestatingSiteFamily[RestatingSiteModule]):
    """An instance method that probes `self.<attr> is [not] None` solely to forward
    to caller-supplied callback parameters instead of splitting into state subtypes."""

    item_type = RestatingSiteModule

    @classmethod
    def sites(cls, parsed_module: ParsedModule) -> Iterator[RestatingSite]:
        for qualname, node, bindings in bound_classes(parsed_module):
            method_collector = _ClassMethodCollector()
            for member in node.body:
                method_collector.visit(member)
            for statement in method_collector.methods:
                name = statement.name
                if name.startswith("__") and name.endswith("__"):
                    continue
                if declares_abstract_stub(statement, bindings):
                    continue
                if bindings.decorated_by(
                    statement, (CLASS_METHOD_DECORATOR, STATIC_METHOD_DECORATOR)
                ):
                    continue
                positional = [*statement.args.posonlyargs, *statement.args.args]
                if not positional:
                    continue
                receiver = positional[0].arg
                parameters = frozenset(
                    argument.arg
                    for argument in (*positional[1:], *statement.args.kwonlyargs)
                )
                if not parameters:
                    continue
                body_visitor = _OptionalTrampolineBodyVisitor(
                    receiver, node.name, parameters
                )
                for child in function_nodes(statement):
                    body_visitor.visit(child)
                if not body_visitor.probed_attrs or not body_visitor.callback_calls:
                    continue
                probed_attrs = frozenset(body_visitor.probed_attrs)
                effective = effective_method_statements(statement.body, parameters)
                is_pure_trampoline = (
                    not body_visitor.has_other_calls
                    and bool(effective)
                    and all(
                        _is_simple_trampoline_statement(child, parameters)
                        for child in effective
                    )
                )
                forwards_probed_attr = any(
                    id(call) not in body_visitor.wrapped_by_owner
                    and _callback_passes_probed_attr(call, receiver, probed_attrs)
                    for call, _callee in body_visitor.callback_calls
                )
                if not (is_pure_trampoline or forwards_probed_attr):
                    continue
                yield RestatingSite(
                    parsed_module.file_path,
                    statement.lineno,
                    f"{qualname}.{name}",
                    name,
                    (
                        f"{parsed_module.module_name}.{qualname}",
                        ", ".join(sorted(probed_attrs)),
                        ", ".join(
                            sorted({callee for _call, callee in body_visitor.callback_calls})
                        ),
                    ),
                )


class ZeroOneTupleSiteFamily(RestatingSiteFamily[RestatingSiteModule]):
    """A function whose every return is `()` or a one-element tuple, with both.

    Overrides that each return one arity are left out: a family whose members
    contribute zero or one item already splits present from absent.
    """

    item_type = RestatingSiteModule

    @classmethod
    def sites(cls, parsed_module: ParsedModule) -> Iterator[RestatingSite]:
        for definition in scoped_definitions(parsed_module):
            if absence_tuple_arities(definition.node) != {0, 1}:
                continue
            yield RestatingSite(
                parsed_module.file_path,
                definition.node.lineno,
                definition.qualname,
                definition.node.name,
                (),
            )


def spells_none(node: ast.AST) -> bool:
    match node:
        case ast.Constant(value=None):
            return True
    return False


def optional_annotation(annotation: ast.expr | None) -> bool:
    match annotation:
        case ast.BinOp(op=ast.BitOr()):
            return any(spells_none(part) for part in ast.walk(annotation))
        case ast.Subscript(value=wrapper) if TypeWrapper.OPTIONAL.spelled_by(
            ExpressionReference.decoded(wrapper).terminal_name
        ):
            return True
        case ast.Constant(value=str() as text):
            return "| None" in text or "None |" in text or text.startswith("Optional[")
    return False


def undefaulted_parameters(node: ast.FunctionDef | ast.AsyncFunctionDef) -> list[ast.arg]:
    positional = [*node.args.posonlyargs, *node.args.args]
    undefaulted = positional[: len(positional) - len(node.args.defaults)]
    undefaulted.extend(
        argument
        for argument, default in zip(node.args.kwonlyargs, node.args.kw_defaults)
        if not isinstance(default, ast.expr)
    )
    return undefaulted


REACTIVE_DECLARERS = frozenset({"reactive", "var", "Reactive"})
"""Textual's reactive descriptors: a class attribute assigned one of these is a reactive."""

REACTIVE_CALLBACK = re.compile(r"_?(?:watch|validate)_(?P<reactive>\w+)")
"""Textual calls `watch_x`/`validate_x` (or `_watch_x`/`_validate_x`) with reactive `x`'s value."""


def reactive_names(owner: ast.ClassDef) -> frozenset[str]:
    """The reactives the class body declares: `x = reactive(...)` or `x: T = var(...)`."""

    names: set[str] = set()
    for statement in owner.body:
        match statement:
            case ast.Assign(targets=[ast.Name(id=name)], value=ast.Call(func=callee)) | ast.AnnAssign(
                target=ast.Name(id=name), value=ast.Call(func=callee)
            ) if ExpressionReference.decoded(_called(callee)).terminal_name in REACTIVE_DECLARERS:
                names.add(name)
    return frozenset(names)


def _called(callee: ast.expr) -> ast.expr:
    """`reactive[int](...)` is a call of `reactive`."""

    return callee.value if isinstance(callee, ast.Subscript) else callee


def _optional_parameters(node: ast.FunctionDef | ast.AsyncFunctionDef) -> dict[str, ast.arg]:
    """Every parameter annotated `X | None`, defaulted or not."""

    return {
        argument.arg: argument
        for argument in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs)
        if optional_annotation(argument.annotation)
    }


def _none_default(node: ast.FunctionDef | ast.AsyncFunctionDef, name: str) -> bool:
    """Whether the parameter's default is `None`."""

    positional = [*node.args.posonlyargs, *node.args.args]
    defaulted = positional[len(positional) - len(node.args.defaults):]
    defaults: dict[str, ast.expr] = {
        argument.arg: default for argument, default in zip(defaulted, node.args.defaults)
    }
    defaults |= {
        argument.arg: default
        for argument, default in zip(node.args.kwonlyargs, node.args.kw_defaults)
        if default is not None
    }
    return name in defaults and spells_none(defaults[name])


@dataclass(frozen=True)
class OptionalParameterThread:
    """One function's undefaulted `X | None` parameters, and how a call passes them.

    A private function whose every call in the module passes, for one of them,
    an optional parameter of its caller is a copy of that caller's absence: the
    absence starts at the caller, so the copy is not reported and the caller's
    `None` default is, once (IDEN-5: the same sentinel restated at every level it
    is passed through)."""

    definition: ScopedDefinition
    optional: frozenset[str]

    @classmethod
    def of(cls, definition: ScopedDefinition) -> OptionalParameterThread:
        return cls(definition, frozenset(
            argument.arg
            for argument in undefaulted_parameters(definition.node)
            if optional_annotation(argument.annotation)
        ))

    @property
    def private(self) -> bool:
        name = self.definition.node.name
        return name.startswith("_") and not name.endswith("__")

    def passed(self, call: ast.Call, parameter: str, on_receiver: bool) -> ast.expr | None:
        """What the call passes for the parameter, when the call spells it."""

        for keyword in call.keywords:
            if keyword.arg == parameter:
                return keyword.value
        node = self.definition.node
        positional = [argument.arg for argument in (*node.args.posonlyargs, *node.args.args)]
        if on_receiver:
            positional = positional[1:]
        if parameter not in positional or positional.index(parameter) >= len(call.args):
            return None
        argument = call.args[positional.index(parameter)]
        return None if isinstance(argument, ast.Starred) else argument


_BOUNDARY_CALLBACK_DECORATORS = AstNameFamily.from_names(
    frozenset({"boundary_decoder", "pyqtSlot", "Slot"})
)


class _SignalConnectedSlotCollector(ast.NodeVisitor):
    """Collect `self.<method>` / `cls.<method>` names passed to `<signal>.connect(...)`."""

    def __init__(self) -> None:
        self.slots: set[str] = set()

    def visit_Call(self, node: ast.Call) -> None:
        func_chain = ExpressionReference.decoded(node.func).attribute_chain
        if func_chain and len(func_chain) >= 2 and func_chain[-1] == "connect":
            for arg in (*node.args, *(kw.value for kw in node.keywords)):
                arg_chain = ExpressionReference.decoded(arg).attribute_chain
                if (
                    arg_chain
                    and len(arg_chain) == 2
                    and arg_chain[0] in ("self", "cls")
                ):
                    self.slots.add(arg_chain[1])
        self.generic_visit(node)


class _ClassNodeProbe(ShallowAstNodeProbe):
    """Test whether an owner node is a class body and collect signal-connected slots."""

    def __init__(self) -> None:
        self.slots: frozenset[str] = frozenset()

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        collector = _SignalConnectedSlotCollector()
        collector.visit(node)
        self.slots = frozenset(collector.slots)

    def connected_slots_of(self, owner: ast.AST) -> frozenset[str]:
        self.slots = frozenset()
        self.visit(owner)
        return self.slots


class _EnclosingFunctionCallbackCollector(ast.NodeVisitor):
    """Collect calls inside an enclosing function that invoke or pass a nested callback."""

    def __init__(self, target_node: ast.AST, callback_name: str) -> None:
        self._target_node = target_node
        self._callback_name = callback_name
        self.called_directly = False
        self.callee_chains: list[tuple[str, ...] | None] = []

    def visit(self, node: ast.AST) -> None:
        if node is self._target_node:
            return
        super().visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        callee_ref = ExpressionReference.decoded(node.func)
        if callee_ref.identifier == self._callback_name:
            self.called_directly = True
        for arg in (*node.args, *(kw.value for kw in node.keywords)):
            if ExpressionReference.decoded(arg).identifier == self._callback_name:
                self.callee_chains.append(callee_ref.attribute_chain)
        self.generic_visit(node)


class _EnclosingFunctionProbe(ShallowAstNodeProbe):
    """Check whether an owner node is an enclosing function."""

    def __init__(self) -> None:
        self.is_function = False

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        del node
        self.is_function = True

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        del node
        self.is_function = True

    def matches(self, owner: ast.AST) -> bool:
        self.is_function = False
        self.visit(owner)
        return self.is_function


def _is_external_callee(
    chain: tuple[str, ...] | None,
    import_aliases: Mapping[str, str],
    root_package: str,
) -> bool:
    if not chain or chain[0] not in import_aliases:
        return False
    resolved = import_aliases[chain[0]]
    resolved_root = resolved.partition(".")[0]
    return bool(resolved_root) and resolved_root != root_package


def _is_direct_external_callback_closure(
    definition: ScopedDefinition,
    import_aliases: Mapping[str, str],
    root_package: str,
) -> bool:
    if not _EnclosingFunctionProbe().matches(definition.owner):
        return False
    collector = _EnclosingFunctionCallbackCollector(
        definition.node, definition.node.name
    )
    collector.visit(definition.owner)
    if collector.called_directly or not collector.callee_chains:
        return False
    return all(
        _is_external_callee(chain, import_aliases, root_package)
        for chain in collector.callee_chains
    )


class _ReturnOrIfStmtProbe(ShallowAstNodeProbe):
    """Classifies a single statement as `ast.Return` or `ast.If` without type switches."""

    def __init__(self) -> None:
        self.returns: list[ast.Return] = []
        self.ifs: list[ast.If] = []

    def visit_Return(self, node: ast.Return) -> None:
        self.returns.append(node)

    def visit_If(self, node: ast.If) -> None:
        self.ifs.append(node)


class _CallFuncReceiverProbe(ShallowAstNodeProbe):
    """Extracts a call's callee and, for `receiver.method(...)`, its receiver expression."""

    def __init__(self) -> None:
        self.callee_exprs: list[ast.expr] = []
        self.receiver_exprs: list[ast.expr] = []

    def visit_Call(self, node: ast.Call) -> None:
        self.callee_exprs.append(node.func)
        self.visit(node.func)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        self.receiver_exprs.append(node.value)


class _OwnerClassNameProbe(ShallowAstNodeProbe):
    """Reads an enclosing class definition's name when the scope owner is a class."""

    def __init__(self) -> None:
        self.class_name = ""

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self.class_name = node.name


def _block_ends_with_return(stmts: list[ast.stmt]) -> bool:
    if not stmts:
        return False
    for index, stmt in enumerate(stmts):
        probe = _ReturnOrIfStmtProbe()
        probe.visit(stmt)
        if probe.returns:
            return True
        if probe.ifs:
            if_stmt = probe.ifs[0]
            if _block_ends_with_return(if_stmt.body) and (
                _block_ends_with_return(if_stmt.orelse)
                or _block_ends_with_return(stmts[index + 1 :])
            ):
                return True
    return False


def _collect_own_class_deciding_tests(
    stmts: list[ast.stmt],
    deciding: set[int],
) -> None:
    for index, stmt in enumerate(stmts):
        probe = _ReturnOrIfStmtProbe()
        probe.visit(stmt)
        if not probe.ifs:
            continue
        if_stmt = probe.ifs[0]
        if _block_ends_with_return(if_stmt.body) and (
            _block_ends_with_return(if_stmt.orelse)
            or _block_ends_with_return(stmts[index + 1 :])
        ):
            deciding.add(id(if_stmt.test))
            _collect_own_class_deciding_tests(if_stmt.body, deciding)
            _collect_own_class_deciding_tests(if_stmt.orelse, deciding)


def _classmethod_decodes_own_class(definition: ScopedDefinition) -> bool:
    """Whether `definition` is a `@classmethod` whose non-optional return is its own class."""

    owner_probe = _OwnerClassNameProbe()
    owner_probe.visit(definition.owner)
    owner_name = owner_probe.class_name
    if not owner_name:
        return False
    is_classmethod = any(
        ExpressionReference.decoded(dec).terminal_name == "classmethod"
        for dec in definition.node.decorator_list
    )
    if not is_classmethod:
        return False
    annotations = declared_annotations(definition.node)
    if not annotations:
        return False
    ann = annotations[0]
    if optional_annotation(ann):
        return False
    terminal = ExpressionReference.decoded(ann).terminal_name or ""
    if not terminal:
        fallback = _AnnotationTextFallbackProbe()
        fallback.visit(ann)
        terminal = fallback.name.rsplit(".", 1)[-1]
    return terminal in {owner_name, "Self"}


class ThreadedAbsenceSiteFamily(RestatingSiteFamily[RestatingSiteModule]):
    """An undefaulted `X | None` parameter that its own body compares with None.

    A probe choosing between the parameter itself and a replacement
    (`default if value is None else value`), or choosing the returned value of
    a function whose declared return is not optional, is where absence is
    decided, not asked again, so it is left out. So is a dunder method: the language's
    protocol fixes its signature and the interpreter is its caller. So is the
    decoder the factoring builds: a `@boundary_decoder`, and a probe whose None
    branch answers with a class (the site's second detail, which the detector
    checks against the scan's families). So is a Textual callback (`watch_x`,
    `validate_x`) of a reactive `x` its class declares: the framework calls it with
    the reactive's value.

    A parameter passed through from its callers' optional parameters is reported
    once, at the caller parameter whose `None` default starts the absence (see
    `OptionalParameterThread`).
    """

    item_type = RestatingSiteModule

    @classmethod
    def sites(cls, parsed_module: ParsedModule) -> Iterator[RestatingSite]:
        resolver = TypeArgumentResolver(parsed_module)
        definitions = list(scoped_definitions(parsed_module))
        threads = {
            id(definition.node): OptionalParameterThread.of(definition)
            for definition in definitions
        }
        calls_by_target = cls.index_calls(definitions)
        optional_params_by_def = {
            id(definition.node): _optional_parameters(definition.node)
            for definition in definitions
        }
        copies = cls.threaded_copies(
            definitions, threads, calls_by_target, optional_params_by_def
        )
        slot_probe = _ClassNodeProbe()
        connected_slots_by_owner: dict[int, frozenset[str]] = {}
        for definition in definitions:
            owner_id = id(definition.owner)
            if owner_id not in connected_slots_by_owner:
                connected_slots_by_owner[owner_id] = slot_probe.connected_slots_of(
                    definition.owner
                )
        import_aliases = module_import_aliases(parsed_module)
        root_package = parsed_module.module_name.partition(".")[0]
        decided = frozenset(
            id(definition.node)
            for definition in definitions
            if cls.decides(
                definition,
                connected_slots=connected_slots_by_owner.get(
                    id(definition.owner), frozenset()
                ),
                import_aliases=import_aliases,
                root_package=root_package,
            )
        )
        for definition in definitions:
            if id(definition.node) in decided:
                continue
            optional = threads[id(definition.node)].optional - copies.get(
                id(definition.node), frozenset()
            )
            if not optional:
                continue
            yield from cls.probes(parsed_module, resolver, definition, optional)
        yield from cls.origins(
            parsed_module,
            resolver,
            definitions,
            threads,
            copies,
            decided,
            calls_by_target,
            optional_params_by_def,
        )

    @staticmethod
    def decides(
        definition: ScopedDefinition,
        *,
        connected_slots: frozenset[str] = frozenset(),
        import_aliases: Mapping[str, str] = MappingProxyType({}),
        root_package: str = "",
    ) -> bool:
        """Whether the function is where absence is decided, by its own declaration: a
        dunder, a `@boundary_decoder` / Qt slot, a signal-connected method, a direct
        external-library callback closure, or a Textual callback of a reactive its class declares."""

        name = definition.node.name
        if name.startswith("__") and name.endswith("__"):
            return True
        if any(
            _BOUNDARY_CALLBACK_DECORATORS.matches(decorator)
            for decorator in definition.node.decorator_list
        ):
            return True
        if name in connected_slots:
            return True
        if import_aliases and _is_direct_external_callback_closure(
            definition, import_aliases, root_package
        ):
            return True
        callback = REACTIVE_CALLBACK.fullmatch(name)
        return (
            isinstance(definition.owner, ast.ClassDef)
            and callback is not None
            and callback["reactive"] in reactive_names(definition.owner)
        )

    @classmethod
    def probes(
        cls,
        parsed_module: ParsedModule,
        resolver: TypeArgumentResolver,
        definition: ScopedDefinition,
        optional: frozenset[str],
    ) -> Iterator[RestatingSite]:
        if not optional:
            return
        match definition.node.returns:
            case ast.expr() as declared:
                settles = not optional_annotation(declared)
            case _:
                settles = False
        deciding: set[int] = set()
        branches: dict[int, tuple[list[ast.AST], list[ast.AST]]] = {}
        compares: list[ast.Compare] = []
        for node in function_nodes(definition.node):
            if isinstance(node, ast.If):
                branches[id(node.test)] = (list(node.body), list(node.orelse))
            elif isinstance(node, ast.IfExp):
                branches[id(node.test)] = ([node.body], [node.orelse])
                if any(
                    isinstance(arm, ast.Name) and arm.id in optional
                    for arm in (node.body, node.orelse)
                ):
                    deciding.add(id(node.test))
            elif (
                settles
                and isinstance(node, ast.Return)
                and isinstance(node.value, ast.IfExp)
            ):
                deciding.add(id(node.value.test))
            elif isinstance(node, ast.Compare):
                compares.append(node)
        decodes_own_class = settles and _classmethod_decodes_own_class(definition)
        body_stmts = statements_after_docstring(definition.node.body)
        if decodes_own_class:
            _collect_own_class_deciding_tests(body_stmts, deciding)
        for index, stmt in enumerate(body_stmts):
            stmt_probe = _ReturnOrIfStmtProbe()
            stmt_probe.visit(stmt)
            if not stmt_probe.ifs:
                continue
            if_stmt = stmt_probe.ifs[0]
            if not _block_ends_with_return(if_stmt.body):
                continue
            if not if_stmt.orelse and index + 1 < len(body_stmts):
                next_probe = _ReturnOrIfStmtProbe()
                next_probe.visit(body_stmts[index + 1])
                if next_probe.returns:
                    branches[id(if_stmt.test)] = (
                        list(if_stmt.body),
                        [next_probe.returns[0]],
                    )
        for node in compares:
            match node:
                case ast.Compare(
                    left=ast.Name(id=name),
                    ops=[ast.Is() | ast.IsNot() as operator],
                    comparators=[ast.Constant(value=None)],
                ) if name in optional and id(node) not in deciding:
                    is_none = isinstance(operator, ast.Is)
                    yield RestatingSite(
                        parsed_module.file_path,
                        node.lineno,
                        definition.qualname,
                        name,
                        (
                            "is None" if is_none else "is not None",
                            (
                                ""
                                if (node_branches := branches.get(id(node))) is None
                                else cls.none_answer(
                                    resolver, definition, node_branches, is_none
                                )
                            ),
                        ),
                    )

    @staticmethod
    def none_answer(
        resolver: TypeArgumentResolver,
        definition: ScopedDefinition,
        branches: tuple[list[ast.AST], list[ast.AST]],
        is_none: bool,
    ) -> str:
        """The class the None branch answers with (`return C(...)`, `return C`), or ""."""

        match branches[0] if is_none else branches[1]:
            case [ast.Return(value=ast.expr() as answer), *_] | [ast.expr() as answer]:
                pass
            case _:
                return ""
        call_probe = _CallFuncReceiverProbe()
        call_probe.visit(answer)
        candidates = (
            (*call_probe.callee_exprs, *call_probe.receiver_exprs)
            if call_probe.callee_exprs
            else (answer,)
        )
        for candidate in candidates:
            if not ExpressionReference.decoded(candidate).attribute_chain:
                continue
            resolved = resolver.qualified_class_at(candidate, (definition.node,))
            if resolved:
                return resolved
        return ""

    @staticmethod
    def index_calls(
        definitions: list[ScopedDefinition],
    ) -> dict[tuple[int | None, str], list[tuple[ScopedDefinition, ast.Call, bool]]]:
        """Index every module-function call and `self`/`cls` method call once per module."""

        indexed: dict[
            tuple[int | None, str], list[tuple[ScopedDefinition, ast.Call, bool]]
        ] = defaultdict(list)
        for caller in definitions:
            caller_owner_id = id(caller.owner)
            for node in function_nodes(caller.node):
                if not isinstance(node, ast.Call):
                    continue
                match node.func:
                    case ast.Name(id=name):
                        indexed[(None, name)].append((caller, node, False))
                    case ast.Attribute(value=ast.Name(id="self" | "cls"), attr=name):
                        indexed[(caller_owner_id, name)].append((caller, node, True))
        return indexed

    @staticmethod
    def calls_for(
        calls_by_target: Mapping[
            tuple[int | None, str], list[tuple[ScopedDefinition, ast.Call, bool]]
        ],
        callee: ScopedDefinition,
    ) -> list[tuple[ScopedDefinition, ast.Call, bool]]:
        key = (
            None if isinstance(callee.owner, ast.Module) else id(callee.owner),
            callee.node.name,
        )
        return calls_by_target.get(key, [])

    @staticmethod
    def calls(
        definitions: list[ScopedDefinition], callee: ScopedDefinition
    ) -> Iterator[tuple[ScopedDefinition, ast.Call, bool]]:
        """Each call of `callee` in this module: by name for a module function,
        through `self`/`cls` from its own class's methods for a method."""

        yield from ThreadedAbsenceSiteFamily.calls_for(
            ThreadedAbsenceSiteFamily.index_calls(definitions), callee
        )

    @classmethod
    def threaded_copies(
        cls,
        definitions: list[ScopedDefinition],
        threads: dict[int, OptionalParameterThread],
        calls_by_target: Mapping[
            tuple[int | None, str], list[tuple[ScopedDefinition, ast.Call, bool]]
        ],
        optional_params_by_def: Mapping[int, dict[str, ast.arg]],
    ) -> dict[int, frozenset[str]]:
        """For each private function, the optional parameters that every call in the
        module passes an optional parameter of its caller."""

        copies: dict[int, frozenset[str]] = {}
        for definition in definitions:
            thread = threads[id(definition.node)]
            if not thread.private or not thread.optional:
                continue
            calls = cls.calls_for(calls_by_target, definition)
            if not calls:
                continue
            copies[id(definition.node)] = frozenset(
                parameter
                for parameter in thread.optional
                if all(
                    isinstance(
                        passed := thread.passed(call, parameter, on_receiver), ast.Name
                    )
                    and passed.id in optional_params_by_def[id(caller.node)]
                    for caller, call, on_receiver in calls
                )
            )
        return copies

    @classmethod
    def origins(
        cls,
        parsed_module: ParsedModule,
        resolver: TypeArgumentResolver,
        definitions: list[ScopedDefinition],
        threads: dict[int, OptionalParameterThread],
        copies: dict[int, frozenset[str]],
        decided: frozenset[int],
        calls_by_target: Mapping[
            tuple[int | None, str], list[tuple[ScopedDefinition, ast.Call, bool]]
        ],
        optional_params_by_def: Mapping[int, dict[str, ast.arg]],
    ) -> Iterator[RestatingSite]:
        """One site per caller parameter whose `None` reaches a threaded copy that
        probes it: the outermost declaration in the module that owns the absence, its
        `None` default or the optional it is passed itself, unless that caller decides
        absence (`decides`). A copy that only
        passes the value on, or reads it some other way (`row_type or cls`), asks
        nothing of the absence."""

        seen: set[tuple[int, str]] = set()
        for definition in definitions:
            copied = copies.get(id(definition.node))
            if not copied:
                continue
            branches: dict[int, tuple[list[ast.AST], list[ast.AST]]] = {}
            compares: list[ast.Compare] = []
            for node in function_nodes(definition.node):
                if isinstance(node, ast.If):
                    branches[id(node.test)] = (list(node.body), list(node.orelse))
                elif isinstance(node, ast.IfExp):
                    branches[id(node.test)] = ([node.body], [node.orelse])
                elif isinstance(node, ast.Compare):
                    compares.append(node)
            probed_answers: dict[str, str] = {}
            for node in compares:
                match node:
                    case ast.Compare(
                        left=ast.Name(id=pname),
                        ops=[ast.Is() | ast.IsNot() as operator],
                        comparators=[ast.Constant(value=None)],
                    ) if pname in copied:
                        answer = (
                            ""
                            if (node_branches := branches.get(id(node))) is None
                            else cls.none_answer(
                                resolver,
                                definition,
                                node_branches,
                                isinstance(operator, ast.Is),
                            )
                        )
                        if pname not in probed_answers or answer:
                            probed_answers[pname] = answer
            for parameter in sorted(probed_answers):
                none_class = probed_answers[parameter]
                pending = [(definition, parameter)]
                while pending:
                    callee, name = pending.pop()
                    thread = threads[id(callee.node)]
                    for caller, call, on_receiver in cls.calls_for(
                        calls_by_target, callee
                    ):
                        passed = thread.passed(call, name, on_receiver)
                        if (
                            not isinstance(passed, ast.Name)
                            or (id(caller.node), passed.id) in seen
                        ):
                            continue
                        seen.add((id(caller.node), passed.id))
                        if passed.id in copies.get(id(caller.node), frozenset()):
                            pending.append((caller, passed.id))
                        elif id(caller.node) not in decided:
                            yield RestatingSite(
                                parsed_module.file_path,
                                optional_params_by_def[id(caller.node)][passed.id].lineno,
                                caller.qualname,
                                passed.id,
                                (
                                    f"defaults to None, threaded to `{definition.node.name}`"
                                    if _none_default(caller.node, passed.id)
                                    else f"is passed on as `X | None` to `{definition.node.name}`",
                                    none_class,
                                ),
                            )


class _NoneCompareProbe(ShallowAstNodeProbe):
    """Whether an AST expression is an `x is None` / `x is not None` comparison."""

    def __init__(self) -> None:
        self.matches = False

    def visit_Compare(self, node: ast.Compare) -> None:
        if len(node.ops) != 1 or len(node.comparators) != 1:
            return
        op_probe = _IdentityCompareOpProbe()
        op_probe.visit(node.ops[0])
        if not op_probe.is_identity:
            return
        self.matches = _is_none_constant(node.comparators[0]) or _is_none_constant(
            node.left
        )


def _is_none_comparison(expr: ast.expr) -> bool:
    probe = _NoneCompareProbe()
    probe.visit(expr)
    return probe.matches


class _PassStmtProbe(ShallowAstNodeProbe):
    """Whether a statement is `pass`."""

    def __init__(self) -> None:
        self.is_pass = False

    def visit_Pass(self, node: ast.Pass) -> None:
        del node
        self.is_pass = True


def _effective_iter_statements(stmts: list[ast.stmt]) -> list[ast.stmt]:
    """Statements after any docstring, dropping bare `pass`."""

    effective: list[ast.stmt] = []
    for stmt in statements_after_docstring(stmts):
        pass_probe = _PassStmtProbe()
        pass_probe.visit(stmt)
        if not pass_probe.is_pass:
            effective.append(stmt)
    return effective


class _StarredExprProbe(ShallowAstNodeProbe):
    """Whether an AST expression is a starred unpack `*x`."""

    def __init__(self) -> None:
        self.is_starred = False

    def visit_Starred(self, node: ast.Starred) -> None:
        del node
        self.is_starred = True


class _ZeroOneSequenceProbe(ShallowAstNodeProbe):
    """Arity `{0}` or `{1}` for a tuple/list literal with 0 or 1 non-starred item."""

    def __init__(self) -> None:
        self.arities: frozenset[int] = frozenset()

    def _record_elts(self, elts: list[ast.expr]) -> None:
        if not elts:
            self.arities = frozenset({0})
        elif len(elts) == 1:
            starred = _StarredExprProbe()
            starred.visit(elts[0])
            if not starred.is_starred:
                self.arities = frozenset({1})

    def visit_Tuple(self, node: ast.Tuple) -> None:
        self._record_elts(node.elts)

    def visit_List(self, node: ast.List) -> None:
        self._record_elts(node.elts)


def _sequence_literal_arities(expr: ast.expr) -> frozenset[int]:
    probe = _ZeroOneSequenceProbe()
    probe.visit(expr)
    return probe.arities


class _IterExprArityProbe(ShallowAstNodeProbe):
    """Arities `{0}`, `{1}`, or `{0, 1}` for an iterator expression returned from `__iter__`."""

    def __init__(self) -> None:
        self.arities: frozenset[int] = frozenset()

    def visit_Call(self, node: ast.Call) -> None:
        if node.keywords:
            return
        if (
            ExpressionReference.decoded(node.func).identifier == "iter"
            and len(node.args) == 1
        ):
            self.arities = _sequence_literal_arities(node.args[0])
            return
        if not node.args:
            dunder_probe = _IterDunderReceiverProbe()
            dunder_probe.visit(node.func)
            self.arities = dunder_probe.arities

    def visit_IfExp(self, node: ast.IfExp) -> None:
        if not _is_none_comparison(node.test):
            return
        left = _expr_iter_arities(node.body)
        right = _expr_iter_arities(node.orelse)
        if left and right:
            self.arities = left | right


class _IterDunderReceiverProbe(ShallowAstNodeProbe):
    """Checks `(<0/1 seq>).__iter__` attribute access."""

    def __init__(self) -> None:
        self.arities: frozenset[int] = frozenset()

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr == "__iter__":
            self.arities = _sequence_literal_arities(node.value)


def _expr_iter_arities(expr: ast.expr) -> frozenset[int]:
    probe = _IterExprArityProbe()
    probe.visit(expr)
    return probe.arities


class _YieldExprArityProbe(ShallowAstNodeProbe):
    """Arities for `yield x` (`{1}`) or `yield from ()/(x,)` (`{0}`/`{1}`)."""

    def __init__(self) -> None:
        self.arities: frozenset[int] = frozenset()

    def visit_Yield(self, node: ast.Yield) -> None:
        del node
        self.arities = frozenset({1})

    def visit_YieldFrom(self, node: ast.YieldFrom) -> None:
        self.arities = _sequence_literal_arities(node.value)


class _FalseConstantProbe(ShallowAstNodeProbe):
    """Whether an AST expression is literally `False`."""

    def __init__(self) -> None:
        self.is_false = False

    def visit_Constant(self, node: ast.Constant) -> None:
        self.is_false = node.value is False


class _IterStmtArityProbe(ShallowAstNodeProbe):
    """Arities `{0}`, `{1}`, or `{0, 1}` for a single statement inside `__iter__`."""

    def __init__(self) -> None:
        self.arities: frozenset[int] = frozenset()

    def visit_Return(self, node: ast.Return) -> None:
        values = optional_values(node)
        if not values:
            self.arities = frozenset({0})
            return
        self.arities = _expr_iter_arities(values[0])

    def visit_Expr(self, node: ast.Expr) -> None:
        yield_probe = _YieldExprArityProbe()
        yield_probe.visit(node.value)
        self.arities = yield_probe.arities

    def visit_If(self, node: ast.If) -> None:
        false_probe = _FalseConstantProbe()
        false_probe.visit(node.test)
        if false_probe.is_false and not node.orelse and _block_iter_arities(node.body) == frozenset({1}):
            self.arities = frozenset({0})
            return
        if not _is_none_comparison(node.test):
            return
        then_arities = _block_iter_arities(node.body)
        else_arities = _block_iter_arities(node.orelse) if node.orelse else frozenset({0})
        if then_arities and else_arities:
            self.arities = then_arities | else_arities


def _block_iter_arities(stmts: list[ast.stmt]) -> frozenset[int]:
    """Arities `{0}`, `{1}`, or `{0, 1}` for a `__iter__` body or branch."""

    effective = _effective_iter_statements(stmts)
    if not effective:
        return frozenset({0})
    if len(effective) != 1:
        return frozenset()
    probe = _IterStmtArityProbe()
    probe.visit(effective[0])
    return probe.arities


def _iter_yield_arities(node: ast.FunctionDef | ast.AsyncFunctionDef) -> tuple[int, ...]:
    """Sorted subset of `(0, 1)` yielded by a pure zero-or-one `__iter__`, else `()`."""

    effective = _effective_iter_statements(node.body)
    if not effective:
        return ()
    return tuple(sorted(_block_iter_arities(effective)))


class _NoneFactoryBodyProbe(ShallowAstNodeProbe):
    """Detects `is None` branching between two constructor returns inside a factory."""

    def __init__(self) -> None:
        self.is_ternary_factory = False
        self.has_none_if = False
        self.return_calls = 0

    def visit_Return(self, node: ast.Return) -> None:
        for returned in optional_values(node):
            expr_probe = _NoneFactoryReturnExprProbe()
            expr_probe.visit(returned)
            if expr_probe.is_ternary_factory:
                self.is_ternary_factory = True
                return
            if expr_probe.is_call:
                self.return_calls += 1

    def visit_If(self, node: ast.If) -> None:
        if _is_none_comparison(node.test):
            self.has_none_if = True


class _NoneFactoryReturnExprProbe(ShallowAstNodeProbe):
    """Classifies a factory's return expression as a call or `A() if x is None else B()`."""

    def __init__(self) -> None:
        self.is_call = False
        self.is_ternary_factory = False

    def visit_Call(self, node: ast.Call) -> None:
        del node
        self.is_call = True

    def visit_IfExp(self, node: ast.IfExp) -> None:
        if not _is_none_comparison(node.test):
            return
        left = _NoneFactoryReturnExprProbe()
        left.visit(node.body)
        right = _NoneFactoryReturnExprProbe()
        right.visit(node.orelse)
        self.is_ternary_factory = left.is_call and right.is_call


def _is_none_dispatch_factory(node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    """Whether a factory method branches on `is None` to return two constructed values."""

    probe = _NoneFactoryBodyProbe()
    for child in function_nodes(node):
        probe.visit(child)
        if probe.is_ternary_factory:
            return True
    return probe.has_none_if and probe.return_calls >= 2


class _AnnotationTextFallbackProbe(ShallowAstNodeProbe):
    """Reads a stringified forward-reference annotation (`"OptionalPresence[T]"`)."""

    def __init__(self) -> None:
        self.name = ""

    def visit_Constant(self, node: ast.Constant) -> None:
        value = node.value
        if value is not None and type(value).__name__ == "str":
            self.name = str(value).split("[", 1)[0].strip()


def _resolved_annotation_base_symbol(
    annotation: ast.expr,
    import_aliases: Mapping[str, str],
    local_classes: frozenset[str],
    module_name: str,
) -> str:
    """Resolve a return annotation's outer class name (stripping `[T]`), or `""`."""

    chain = ExpressionReference.decoded(annotation).attribute_chain
    name = ".".join(chain) if chain else ""
    if not name:
        fallback = _AnnotationTextFallbackProbe()
        fallback.visit(annotation)
        name = fallback.name
    if not name:
        return ""
    if name in import_aliases:
        return import_aliases[name]
    head, dot, tail = name.partition(".")
    if dot and head in import_aliases:
        return f"{import_aliases[head]}.{tail}"
    if name in local_classes:
        return f"{module_name}.{name}"
    return ""


class _ModuleTopLevelNameCollector(ShallowAstNodeProbe):
    """Collects top-level class and function names in a module body."""

    def __init__(self) -> None:
        self.class_names: set[str] = set()
        self.all_symbols: set[str] = set()

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self.class_names.add(node.name)
        self.all_symbols.add(node.name)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self.all_symbols.add(node.name)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self.all_symbols.add(node.name)


@dataclass(frozen=True)
class ZeroOneIterableClassInfo:
    """Compact per-class summary for detecting 0/1-iteration absence wrappers."""

    symbol: str
    iter_arities: tuple[int, ...]
    has_domain_methods: bool
    none_factories: tuple[str, ...]


@dataclass(frozen=True)
class ZeroOneIterableModule:
    """Per-module 0/1-iterable classes and functions returning scanned class types."""

    module_name: str
    classes: tuple[ZeroOneIterableClassInfo, ...]
    return_types: tuple[tuple[str, str], ...]


class ZeroOneIterableClassFamily(ShapeFamily[ZeroOneIterableModule]):
    """Classes whose `__iter__` yields zero or one item, plus `is None` factories."""

    item_type = ZeroOneIterableModule

    @classmethod
    def collect(cls, parsed_module: ParsedModule) -> list[ZeroOneIterableModule]:
        import_aliases = module_import_aliases(parsed_module)
        top_names = _ModuleTopLevelNameCollector()
        for stmt in parsed_module.module.body:
            top_names.visit(stmt)
        local_classes = frozenset(top_names.class_names)
        classes: list[ZeroOneIterableClassInfo] = []
        for qualname, node, bindings in bound_classes(parsed_module):
            iter_arities: tuple[int, ...] = ()
            has_domain_methods = False
            none_factories: list[str] = []
            for statement in FunctionDefinition.within(node.body):
                name = statement.name
                if name == "__iter__":
                    iter_arities = _iter_yield_arities(statement)
                    continue
                if name.startswith("__") and name.endswith("__"):
                    continue
                if bindings.decorated_by(
                    statement, (CLASS_METHOD_DECORATOR, STATIC_METHOD_DECORATOR)
                ):
                    if _is_none_dispatch_factory(statement):
                        none_factories.append(name)
                    continue
                if not declares_abstract_stub(statement, bindings):
                    has_domain_methods = True
            if iter_arities or has_domain_methods or none_factories:
                classes.append(
                    ZeroOneIterableClassInfo(
                        symbol=f"{parsed_module.module_name}.{qualname}",
                        iter_arities=iter_arities,
                        has_domain_methods=has_domain_methods,
                        none_factories=tuple(sorted(none_factories)),
                    )
                )
        return_types: list[tuple[str, str]] = []
        for definition in scoped_definitions(parsed_module):
            for return_ann in declared_annotations(definition.node):
                target = _resolved_annotation_base_symbol(
                    return_ann,
                    import_aliases,
                    local_classes,
                    parsed_module.module_name,
                )
                if target:
                    return_types.append(
                        (f"{parsed_module.module_name}.{definition.qualname}", target)
                    )
        return [
            ZeroOneIterableModule(
                module_name=parsed_module.module_name,
                classes=tuple(classes),
                return_types=tuple(return_types),
            )
        ]


def _resolve_iterable_call(
    call: ast.Call,
    *,
    import_aliases: Mapping[str, str],
    local_symbols: frozenset[str],
    module_name: str,
    owner_qualname: str,
) -> tuple[str, str, str, str, str] | None:
    """Resolve `Cls.factory(x)`, `Cls(x)`, `fn(x)`, or `self.fn(x)` on an iterable call.

    Returns `(callee_symbol, method_name, iter_kind, display, arg_display)` or `None`.
    """

    arg_display = ""
    if call.args:
        arg_display = ast.unparse(call.args[0])
    elif call.keywords:
        arg_display = ast.unparse(call.keywords[0].value)

    ref = ExpressionReference.decoded(call.func)
    chain = ref.attribute_chain
    if chain is not None and len(chain) == 2:
        receiver_name, attr_name = chain
        if receiver_name in {"self", "cls"} and owner_qualname:
            return (
                f"{module_name}.{owner_qualname}.{attr_name}",
                "",
                "call",
                f"{receiver_name}.{attr_name}",
                arg_display,
            )
        if receiver_name in import_aliases:
            return (
                import_aliases[receiver_name],
                attr_name,
                "factory",
                f"{receiver_name}.{attr_name}",
                arg_display,
            )
        if receiver_name in local_symbols:
            return (
                f"{module_name}.{receiver_name}",
                attr_name,
                "factory",
                f"{receiver_name}.{attr_name}",
                arg_display,
            )
        return None
    callee_name = ref.identifier
    if callee_name is not None:
        if callee_name in import_aliases:
            return (
                import_aliases[callee_name],
                "",
                "call",
                callee_name,
                arg_display,
            )
        if callee_name in local_symbols:
            return (
                f"{module_name}.{callee_name}",
                "",
                "call",
                callee_name,
                arg_display,
            )
    return None


class _IterLoopCollector(ShallowAstNodeProbe):
    """Collects `(lineno, iter_expr, loop_kind)` for loops and comprehensions."""

    def __init__(self) -> None:
        self.targets: list[tuple[int, ast.expr, str]] = []

    def visit_For(self, node: ast.For) -> None:
        self.targets.append((node.lineno, node.iter, "for"))

    def visit_AsyncFor(self, node: ast.AsyncFor) -> None:
        self.targets.append((node.lineno, node.iter, "async for"))

    def _record_comp(self, lineno: int, generators: list[ast.comprehension]) -> None:
        for generator in generators:
            self.targets.append((lineno, generator.iter, "comprehension"))

    def visit_ListComp(self, node: ast.ListComp) -> None:
        self._record_comp(node.lineno, node.generators)

    def visit_SetComp(self, node: ast.SetComp) -> None:
        self._record_comp(node.lineno, node.generators)

    def visit_DictComp(self, node: ast.DictComp) -> None:
        self._record_comp(node.lineno, node.generators)

    def visit_GeneratorExp(self, node: ast.GeneratorExp) -> None:
        self._record_comp(node.lineno, node.generators)


class _IterTargetExprProbe(ShallowAstNodeProbe):
    """Resolves a loop iterable or RHS expression as a call or a bound local name."""

    def __init__(
        self,
        *,
        import_aliases: Mapping[str, str],
        local_symbols: frozenset[str],
        module_name: str,
        owner_qualname: str,
        local_bindings: Mapping[str, tuple[str, str, str, str, str]] = MappingProxyType({}),
    ) -> None:
        self.import_aliases = import_aliases
        self.local_symbols = local_symbols
        self.module_name = module_name
        self.owner_qualname = owner_qualname
        self.local_bindings = local_bindings
        self.matches: list[tuple[str, str, str, str, str]] = []

    def visit_Call(self, node: ast.Call) -> None:
        resolved = _resolve_iterable_call(
            node,
            import_aliases=self.import_aliases,
            local_symbols=self.local_symbols,
            module_name=self.module_name,
            owner_qualname=self.owner_qualname,
        )
        if resolved is not None:
            self.matches.append(resolved)

    def visit_Name(self, node: ast.Name) -> None:
        resolved = self.local_bindings.get(node.id)
        if resolved is not None:
            self.matches.append(resolved)


class _LocalCallBindingCollector(ShallowAstNodeProbe):
    """Tracks single-variable assignments `var = call(...)` within one function scope."""

    def __init__(
        self,
        *,
        import_aliases: Mapping[str, str],
        local_symbols: frozenset[str],
        module_name: str,
        owner_qualname: str,
    ) -> None:
        self.import_aliases = import_aliases
        self.local_symbols = local_symbols
        self.module_name = module_name
        self.owner_qualname = owner_qualname
        self.bindings: dict[str, tuple[str, str, str, str, str]] = {}

    def _record(self, target: ast.expr, value: ast.expr) -> None:
        var_name = ExpressionReference.decoded(target).identifier
        if var_name is None:
            return
        expr_probe = _IterTargetExprProbe(
            import_aliases=self.import_aliases,
            local_symbols=self.local_symbols,
            module_name=self.module_name,
            owner_qualname=self.owner_qualname,
        )
        expr_probe.visit(value)
        if expr_probe.matches:
            self.bindings[var_name] = expr_probe.matches[0]

    def visit_Assign(self, node: ast.Assign) -> None:
        if len(node.targets) == 1:
            self._record(node.targets[0], node.value)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        for value in optional_values(node):
            self._record(node.target, value)


class _OwnerClassQualnameProbe(ShallowAstNodeProbe):
    """Whether an AST scope owner is a class definition."""

    def __init__(self) -> None:
        self.is_class = False

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        del node
        self.is_class = True


class IteratedAbsenceSiteFamily(
    PresenceSiteModuleFamilyMixin, RestatingSiteFamily[RestatingSiteModule]
):
    """`for` loops and comprehensions iterating over calls or locally bound wrapper calls."""

    focused_report_local_only = True
    item_type = RestatingSiteModule

    @classmethod
    def sites(cls, parsed_module: ParsedModule) -> Iterator[RestatingSite]:
        import_aliases = module_import_aliases(parsed_module)
        top_names = _ModuleTopLevelNameCollector()
        for stmt in parsed_module.module.body:
            top_names.visit(stmt)
        local_symbols = frozenset(top_names.all_symbols)
        for definition in scoped_definitions(parsed_module):
            owner_probe = _OwnerClassQualnameProbe()
            owner_probe.visit(definition.owner)
            owner_qualname = (
                definition.qualname.rsplit(".", 1)[0]
                if owner_probe.is_class and "." in definition.qualname
                else ""
            )
            scoped_nodes = list(function_nodes(definition.node))
            binding_collector = _LocalCallBindingCollector(
                import_aliases=import_aliases,
                local_symbols=local_symbols,
                module_name=parsed_module.module_name,
                owner_qualname=owner_qualname,
            )
            loop_collector = _IterLoopCollector()
            for child in scoped_nodes:
                binding_collector.visit(child)
                loop_collector.visit(child)
            for lineno, iter_expr, loop_kind in loop_collector.targets:
                expr_probe = _IterTargetExprProbe(
                    import_aliases=import_aliases,
                    local_symbols=local_symbols,
                    module_name=parsed_module.module_name,
                    owner_qualname=owner_qualname,
                    local_bindings=binding_collector.bindings,
                )
                expr_probe.visit(iter_expr)
                if not expr_probe.matches:
                    continue
                callee_symbol, method_name, iter_kind, display, arg_display = expr_probe.matches[0]
                group = f"{display}:{arg_display}" if arg_display else display
                yield RestatingSite(
                    parsed_module.file_path,
                    lineno,
                    definition.qualname,
                    group,
                    (callee_symbol, method_name, iter_kind, display, loop_kind),
                )
