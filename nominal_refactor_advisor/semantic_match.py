"""Small typed carriers for fail-soft semantic matching pipelines."""

from __future__ import annotations

import ast
import inspect
from abc import ABC, abstractmethod
from collections.abc import Collection, Iterator
from dataclasses import dataclass
from functools import singledispatch
from typing import Any, Callable, ClassVar, Generic, Sequence, TypeVar, cast, overload
from typing import Never

T = TypeVar("T")
U = TypeVar("U")
V = TypeVar("V")
ContextT = TypeVar("ContextT")
AstT = TypeVar("AstT", bound=ast.AST)
AstA = TypeVar("AstA", bound=ast.AST)
AstB = TypeVar("AstB", bound=ast.AST)
AstC = TypeVar("AstC", bound=ast.AST)
OwnerT = TypeVar("OwnerT", bound=ast.AST)
DeclarationT = TypeVar("DeclarationT")


def loaded_nominal_descendants(
    root: type[DeclarationT],
) -> tuple[type[DeclarationT], ...]:
    """Derive the loaded nominal family without a parallel registry."""

    descendants: list[type[DeclarationT]] = []
    seen: set[type[DeclarationT]] = set()
    pending = list(root.__subclasses__())
    while pending:
        member = pending.pop(0)
        pending.extend(member.__subclasses__())
        if member in seen:
            continue
        seen.add(member)
        descendants.append(member)
    return tuple(descendants)


def loaded_concrete_nominal_descendants(
    root: type[DeclarationT],
) -> tuple[type[DeclarationT], ...]:
    """Derive the concrete members of a loaded nominal family."""

    return tuple(
        declaration_type
        for declaration_type in loaded_nominal_descendants(root)
        if not inspect.isabstract(declaration_type)
    )


class EffectStep(ABC, Generic[T, U]):
    """Nominal stage in a typed semantic matching effect pipeline."""

    @abstractmethod
    def apply(self, value: T) -> U | None:
        raise NotImplementedError




class GuardedEffectStep(EffectStep[T, U], Generic[T, U]):
    """Template-method effect step: shared optional flow, small semantic hooks."""

    def apply(self, value: T) -> U | None:
        if not self.accepts(value):
            return None
        return self.project(value)

    def accepts(self, value: T) -> bool:
        del value
        return True

    @abstractmethod
    def project(self, value: T) -> U | None:
        raise NotImplementedError




class AstPredicateRule(ABC, Generic[ContextT, AstT, U]):
    """Declarative AST matcher rule with shared type narrowing semantics."""

    node_type: ClassVar[type[AstT]]

    def apply(self, node: ast.AST, context: ContextT) -> U | None:
        narrowed = as_ast(node, self.node_type)
        return None if narrowed is None else self.project_ast(narrowed, context)

    @abstractmethod
    def project_ast(self, node: AstT, context: ContextT) -> U | None:
        raise NotImplementedError

    @classmethod
    def rules(cls) -> tuple[AstPredicateRule[ContextT, ast.AST, U], ...]:
        return tuple(
            cast(AstPredicateRule[ContextT, ast.AST, U], rule_type())
            for rule_type in loaded_concrete_nominal_descendants(cls)
        )

    @classmethod
    def matches_anywhere(cls, root: ast.AST, context: ContextT) -> tuple[U, ...]:
        matches: list[U] = []
        for node in ast.walk(root):
            for rule in cls.rules():
                if (match := rule.apply(node, context)) is not None:
                    matches.append(match)
        return tuple(matches)

    @classmethod
    def first_match_anywhere(cls, root: ast.AST, context: ContextT) -> U | None:
        return single_item(cls.matches_anywhere(root, context))


@dataclass(frozen=True)
class SingleCompareMatch:
    left: ast.AST
    operator: ast.cmpop
    right: ast.AST




@dataclass(frozen=True)
class _AttributeCallParts:
    call: ast.Call
    attribute: ast.Attribute


@dataclass(frozen=True)
class _AttributeCallOwnedParts(_AttributeCallParts, Generic[OwnerT]):
    owner: OwnerT


@dataclass(frozen=True)
class AttributeCallMatch(_AttributeCallOwnedParts[OwnerT]):
    single_argument: ast.AST | None


@dataclass(frozen=True)
class CallArgumentMatch:
    argument: ast.AST | None
    arguments: tuple[ast.AST, ...] = ()


@dataclass(frozen=True)
class NamedCallAssignment:
    target_name: str
    call: ast.Call


@dataclass(frozen=True)
class NamedValueBinding:
    name: str
    value: ast.expr | None
    line: int

    def record_module_value(self, values):
        """Record this named binding's value when present."""
        if self.value is not None:
            values[self.name] = (self.line, self.value)

    def record_unique_allowed_value(
        self,
        values: dict[str, ast.expr],
        allowed_names: Collection[str],
    ) -> bool:
        """Record this binding's expression value when allowed and not yet seen."""
        if (
            self.value is None
            or self.name in values
            or self.name not in allowed_names
        ):
            return False
        values[self.name] = self.value
        return True

    def as_assigned(self) -> AssignedNamedValueBinding | None:
        """Promote this binding when an expression value is present."""
        if self.value is None:
            return None
        return AssignedNamedValueBinding(self.name, self.value, self.line)


@dataclass(frozen=True)
class AssignedNamedValueBinding(NamedValueBinding):
    """Named binding guaranteed to carry an assigned expression value."""

    value: ast.expr

    def as_assigned(self) -> AssignedNamedValueBinding:
        return self


@dataclass(frozen=True)
class AstTemplateNameBinding:
    """One expression bound to a declared name in an AST template."""

    name: str
    value: ast.expr


@dataclass(frozen=True)
class AstNameTemplateMatch:
    """Exact AST-shape match with typed bindings for declared template names."""

    bindings: tuple[AstTemplateNameBinding, ...]

    @classmethod
    def from_expression_pairs(
        cls,
        template_expressions: Sequence[ast.expr],
        candidate_expressions: Sequence[ast.expr],
        bindable_names: Sequence[str],
    ) -> AstNameTemplateMatch | None:
        if len(template_expressions) != len(candidate_expressions):
            return None
        ordered_names = tuple(dict.fromkeys(bindable_names))
        bindings_by_name: dict[str, ast.expr] = {}
        if not all(
            cls._matches_value(
                template,
                candidate,
                frozenset(ordered_names),
                bindings_by_name,
            )
            for template, candidate in zip(
                template_expressions,
                candidate_expressions,
                strict=True,
            )
        ):
            return None
        return cls(
            tuple(
                AstTemplateNameBinding(name, bindings_by_name[name])
                for name in ordered_names
                if name in bindings_by_name
            )
        )

    def value_for(self, name: str) -> ast.expr | None:
        return next(
            (binding.value for binding in self.bindings if binding.name == name),
            None,
        )

    def required_value_for(self, name: str) -> ast.expr:
        value = self.value_for(name)
        if value is None:
            raise ValueError(f"AST template match has no binding for {name!r}")
        return value

    @classmethod
    def _matches_value(
        cls,
        template: object,
        candidate: object,
        bindable_names: frozenset[str],
        bindings_by_name: dict[str, ast.expr],
    ) -> bool:
        if isinstance(template, ast.Name) and template.id in bindable_names:
            if not isinstance(candidate, ast.expr):
                return False
            bound = bindings_by_name.get(template.id)
            if bound is None:
                bindings_by_name[template.id] = candidate
                return True
            return ast.dump(bound, include_attributes=False) == ast.dump(
                candidate,
                include_attributes=False,
            )
        if isinstance(template, ast.AST):
            if not isinstance(candidate, type(template)):
                return False
            template_fields = tuple(ast.iter_fields(template))
            candidate_fields = tuple(ast.iter_fields(candidate))
            if tuple(name for name, _value in template_fields) != tuple(
                name for name, _value in candidate_fields
            ):
                return False
            return bool(
                all(
                    cls._matches_value(
                        template_value,
                        candidate_value,
                        bindable_names,
                        bindings_by_name,
                    )
                    for (_template_field, template_value), (
                        _candidate_field,
                        candidate_value,
                    ) in zip(
                        template_fields,
                        candidate_fields,
                        strict=True,
                    )
                )
            )
        if isinstance(template, list):
            return bool(
                isinstance(candidate, list)
                and len(template) == len(candidate)
                and all(
                    cls._matches_value(
                        template_item,
                        candidate_item,
                        bindable_names,
                        bindings_by_name,
                    )
                    for template_item, candidate_item in zip(
                        template,
                        candidate,
                        strict=True,
                    )
                )
            )
        return template == candidate


@dataclass(frozen=True)
class CollectionLiteral:
    node: ast.Tuple | ast.List | ast.Set
    elements: tuple[ast.AST, ...]


@dataclass(frozen=True)
class _AttributeCallMethodStep(GuardedEffectStep[ast.Call, _AttributeCallParts]):
    method_names: frozenset[str]

    def project(self, value: ast.Call) -> _AttributeCallParts | None:
        attribute = as_ast(value.func, ast.Attribute)
        if attribute is None:
            return None
        if self.method_names and attribute.attr not in self.method_names:
            return None
        return _AttributeCallParts(value, attribute)


@dataclass(frozen=True)
class _AttributeCallOwnerStep(
    GuardedEffectStep[_AttributeCallParts, _AttributeCallOwnedParts[OwnerT]],
    Generic[OwnerT],
):
    owner_type: type[OwnerT]
    owner_name: str | None

    def project(
        self, value: _AttributeCallParts
    ) -> _AttributeCallOwnedParts[OwnerT] | None:
        owner = as_ast(value.attribute.value, self.owner_type)
        if owner is None:
            return None
        if self.owner_name is not None and (
            not node_has_owner_name(owner, self.owner_name)
        ):
            return None
        return _AttributeCallOwnedParts(value.call, value.attribute, owner)


@dataclass(frozen=True)
class _AttributeCallArgumentStep(
    GuardedEffectStep[_AttributeCallOwnedParts[OwnerT], AttributeCallMatch[OwnerT]],
    Generic[OwnerT],
):
    single_argument_name: str | None
    single_argument_required: bool
    argument_count: int | None
    allow_keywords: bool

    def project(
        self, value: _AttributeCallOwnedParts[OwnerT]
    ) -> AttributeCallMatch[OwnerT] | None:
        argument = call_argument_match(
            value.call,
            argument_name=self.single_argument_name,
            required=self.single_argument_required,
            argument_count=self.argument_count,
            allow_keywords=self.allow_keywords,
        )
        if argument is None:
            return None
        return AttributeCallMatch(
            value.call, value.attribute, value.owner, argument.argument
        )


class Maybe(ABC, Generic[T]):
    """Typed optional-effect carrier for semantic extractors."""

    @classmethod
    def of(cls, value: T | None) -> Maybe[T]:
        if value is None:
            return cast(Maybe[T], _NOTHING)
        return Just(value)

    @abstractmethod
    def bind_step(self, step: EffectStep[T, U]) -> Maybe[U]:
        raise NotImplementedError

    @abstractmethod
    def project(self, projector: Callable[[T], U | None]) -> Maybe[U]:
        raise NotImplementedError

    @abstractmethod
    def map(self, projector: Callable[[T], U]) -> Maybe[U]:
        raise NotImplementedError

    @abstractmethod
    def filter(self, predicate: Callable[[T], bool]) -> Maybe[T]:
        raise NotImplementedError

    @abstractmethod
    def with_projection(
        self, projector: Callable[[T], U | None]
    ) -> Maybe[tuple[T, U]]:
        raise NotImplementedError

    @abstractmethod
    def combine(
        self,
        projector: Callable[[T], U | None],
        combiner: Callable[[T, U], V],
    ) -> Maybe[V]:
        raise NotImplementedError

    @abstractmethod
    def unwrap_or_none(self) -> T | None:
        raise NotImplementedError

    def bind_all(self, steps: Sequence[EffectStep[Any, Any]]) -> Maybe[Any]:
        result: Maybe[Any] = cast(Maybe[Any], self)
        for step in steps:
            result = result.bind_step(step)
        return result

    def bind(self, step: EffectStep[T, U]) -> Maybe[U]:
        return self.bind_step(step)


@dataclass(frozen=True)
class Just(Maybe[T]):
    """Present value carried by a semantic-matching `Maybe` pipeline."""

    value: T

    def bind_step(self, step: EffectStep[T, U]) -> Maybe[U]:
        return Maybe.of(step.apply(self.value))

    def project(self, projector: Callable[[T], U | None]) -> Maybe[U]:
        return Maybe.of(projector(self.value))

    def map(self, projector: Callable[[T], U]) -> Maybe[U]:
        return Maybe.of(projector(self.value))

    def filter(self, predicate: Callable[[T], bool]) -> Maybe[T]:
        return self if predicate(self.value) else cast(Maybe[T], _NOTHING)

    def with_projection(
        self, projector: Callable[[T], U | None]
    ) -> Maybe[tuple[T, U]]:
        projected = projector(self.value)
        if projected is None:
            return cast(Maybe[tuple[T, U]], _NOTHING)
        return Just((self.value, projected))

    def combine(
        self,
        projector: Callable[[T], U | None],
        combiner: Callable[[T, U], V],
    ) -> Maybe[V]:
        projected = projector(self.value)
        if projected is None:
            return cast(Maybe[V], _NOTHING)
        return Maybe.of(combiner(self.value, projected))

    def unwrap_or_none(self) -> T:
        return self.value


@dataclass(frozen=True)
class _Nothing(Maybe[Never]):
    """Absent terminal state of a semantic-matching `Maybe` pipeline."""

    def bind_step(self, step: EffectStep[Never, U]) -> Maybe[U]:
        del step
        return cast(Maybe[U], self)

    def project(self, projector: Callable[[Never], U | None]) -> Maybe[U]:
        del projector
        return cast(Maybe[U], self)

    def map(self, projector: Callable[[Never], U]) -> Maybe[U]:
        del projector
        return cast(Maybe[U], self)

    def filter(self, predicate: Callable[[Never], bool]) -> Maybe[Never]:
        del predicate
        return self

    def with_projection(
        self, projector: Callable[[Never], U | None]
    ) -> Maybe[tuple[Never, U]]:
        del projector
        return cast(Maybe[tuple[Never, U]], self)

    def combine(
        self,
        projector: Callable[[Never], U | None],
        combiner: Callable[[Never, U], V],
    ) -> Maybe[V]:
        del projector, combiner
        return cast(Maybe[V], self)

    def unwrap_or_none(self) -> None:
        return None


_NOTHING = _Nothing()


def single_item(items: Sequence[T]) -> T | None:
    return items[0] if len(items) == 1 else None


def as_ast(node: ast.AST | None, node_type: type[AstT]) -> AstT | None:
    return cast(AstT, node) if isinstance(node, node_type) else None


@overload
def ast_sequence(
    items: Sequence[ast.AST], first_type: type[AstA]
) -> tuple[AstA] | None: ...


@overload
def ast_sequence(
    items: Sequence[ast.AST], first_type: type[AstA], second_type: type[AstB]
) -> tuple[AstA, AstB] | None: ...


@overload
def ast_sequence(
    items: Sequence[ast.AST],
    first_type: type[AstA],
    second_type: type[AstB],
    third_type: type[AstC],
) -> tuple[AstA, AstB, AstC] | None: ...


def ast_sequence(
    items: Sequence[ast.AST], *node_types: type[ast.AST]
) -> tuple[ast.AST, ...] | None:
    if len(items) != len(node_types):
        return None
    nodes = tuple(as_ast(item, node_type) for item, node_type in zip(items, node_types))
    return None if any(node is None for node in nodes) else cast(Any, nodes)


def single_ast(items: Sequence[ast.AST], node_type: type[AstT]) -> AstT | None:
    return as_ast(single_item(items), node_type)


def named_call_assignment(node: ast.Assign) -> NamedCallAssignment | None:
    target = as_ast(single_assign_target(node), ast.Name)
    call = as_ast(node.value, ast.Call)
    if target is None or call is None:
        return None
    return NamedCallAssignment(target.id, call)


def named_assign_value_binding(node: ast.AST) -> AssignedNamedValueBinding | None:
    return (
        Maybe.of(as_ast(node, ast.Assign))
        .project(
            lambda assignment: name_id(single_assign_target(assignment)),
        )
        .map(
            lambda name: AssignedNamedValueBinding(
                name, cast(ast.Assign, node).value, cast(ast.Assign, node).lineno
            )
        )
        .unwrap_or_none()
    )


def named_ann_assign_value_binding(node: ast.AST) -> NamedValueBinding | None:
    return (
        Maybe.of(as_ast(node, ast.AnnAssign))
        .project(lambda assignment: name_id(assignment.target))
        .map(
            lambda name: NamedValueBinding(
                name,
                cast(ast.AnnAssign, node).value,
                cast(ast.AnnAssign, node).lineno,
            )
        )
        .unwrap_or_none()
    )


def assigned_named_value_binding(node: ast.AST) -> AssignedNamedValueBinding | None:
    binding = named_value_binding(node)
    return None if binding is None else binding.as_assigned()


def named_value_binding(node: ast.AST) -> NamedValueBinding | None:
    return named_assign_value_binding(node) or named_ann_assign_value_binding(node)


def single_compare_match(
    node: ast.Compare, operator_type: type[ast.cmpop] | tuple[type[ast.cmpop], ...]
) -> SingleCompareMatch | None:
    operator = single_item(node.ops)
    comparator = single_item(node.comparators)
    if not isinstance(operator, operator_type) or comparator is None:
        return None
    return SingleCompareMatch(node.left, operator, comparator)


def single_return_value(body: Sequence[ast.stmt]) -> ast.AST | None:
    statement = single_ast(body, ast.Return)
    return None if statement is None else statement.value


def return_value(statement: ast.stmt) -> ast.AST | None:
    returned = as_ast(statement, ast.Return)
    return None if returned is None else returned.value


def return_call(statement: ast.stmt) -> ast.Call | None:
    return as_ast(return_value(statement), ast.Call)


def single_return_call(body: Sequence[ast.stmt]) -> ast.Call | None:
    return as_ast(single_return_value(body), ast.Call)


def single_call_arg(node: ast.AST) -> ast.AST | None:
    call = as_ast(node, ast.Call)
    return None if call is None else single_item(call.args)


def single_named_call_argument(
    node: ast.AST, *, call_name: str, argument_type: type[AstT]
) -> AstT | None:
    call = as_ast(node, ast.Call)
    argument = single_item(call.args) if call is not None else None
    if (
        call is None
        or name_id(call.func) != call_name
        or call.keywords
        or (argument is None)
    ):
        return None
    return as_ast(argument, argument_type)


def call_argument_match(
    call: ast.Call,
    *,
    argument_name: str | None = None,
    required: bool = False,
    argument_count: int | None = None,
    allow_keywords: bool = True,
) -> CallArgumentMatch | None:
    if (not allow_keywords and call.keywords) or (
        argument_count is not None and len(call.args) != argument_count
    ):
        return None
    if argument_name is None and (not required):
        return CallArgumentMatch(None, tuple(call.args))
    return (
        Maybe.of(single_item(call.args))
        .project(
            lambda argument: (
                argument
                if argument_name is None or name_id(argument) == argument_name
                else None
            )
        )
        .map(lambda argument: CallArgumentMatch(argument, tuple(call.args)))
        .unwrap_or_none()
    )


def collection_literal(
    node: ast.AST,
    *,
    collection_types: tuple[type[ast.Tuple], type[ast.List], type[ast.Set]] = (
        ast.Tuple,
        ast.List,
        ast.Set,
    ),
) -> CollectionLiteral | None:
    if not isinstance(node, collection_types):
        return None
    return CollectionLiteral(node, tuple(node.elts))


def name_id(node: ast.AST | None) -> str | None:
    name = as_ast(node, ast.Name)
    return None if name is None else name.id


def constant_value(node: ast.AST | None) -> object | None:
    constant = as_ast(node, ast.Constant)
    return None if constant is None else constant.value


def attribute_name(
    node: ast.AST | None, *, owner_name: str | None = None
) -> str | None:
    attribute = as_ast(node, ast.Attribute)
    if attribute is None:
        return None
    if owner_name is not None and name_id(attribute.value) != owner_name:
        return None
    return attribute.attr


def node_has_owner_name(node: ast.AST | None, owner_name: str) -> bool:
    return (
        name_id(node) == owner_name
        or attribute_name(node, owner_name=owner_name) is not None
    )


def call_attribute_name(
    node: ast.AST | None, *, owner_name: str | None = None
) -> str | None:
    call = as_ast(node, ast.Call)
    return None if call is None else attribute_name(call.func, owner_name=owner_name)


def attribute_call_match(
    call: ast.Call,
    *,
    method_name: str = "",
    method_names: frozenset[str] = frozenset(),
    owner_type: type[OwnerT],
    owner_name: str | None = None,
    single_argument_name: str | None = None,
    single_argument_required: bool = False,
    argument_count: int | None = None,
    allow_keywords: bool = True,
) -> AttributeCallMatch[OwnerT] | None:
    resolved_method_names = (
        method_names
        if method_names
        else (frozenset({method_name}) if method_name else frozenset())
    )
    return (
        Maybe.of(call)
        .bind(_AttributeCallMethodStep(resolved_method_names))
        .bind(_AttributeCallOwnerStep(owner_type, owner_name))
        .bind(
            _AttributeCallArgumentStep(
                single_argument_name,
                single_argument_required,
                argument_count,
                allow_keywords,
            )
        )
        .unwrap_or_none()
    )


def single_call_arg_name(node: ast.AST | None) -> str | None:
    call = as_ast(node, ast.Call)
    return None if call is None else name_id(single_item(call.args))


def single_assign_target(node: ast.stmt) -> ast.AST | None:
    assignment = as_ast(node, ast.Assign)
    return None if assignment is None else single_item(assignment.targets)


def is_ast(node: ast.AST | None, node_type: type[ast.AST]) -> bool:
    """Whether `node` is an instance of `node_type` without allocating a visitor."""

    return as_ast(node, node_type) is not None


@singledispatch
def _value_as_str(value: object) -> str | None:
    del value
    return None


@_value_as_str.register(str)
def _value_as_str_str(value: str) -> str | None:
    return value


@singledispatch
def _value_as_bool(value: object) -> bool | None:
    del value
    return None


@_value_as_bool.register(bool)
def _value_as_bool_bool(value: bool) -> bool | None:
    return value


@singledispatch
def _value_as_int(value: object) -> int | None:
    del value
    return None


@_value_as_int.register(int)
def _value_as_int_int(value: int) -> int | None:
    return value


@_value_as_int.register(bool)
def _value_as_int_bool(value: bool) -> int | None:
    del value
    return None


def constant_str(node: ast.AST | None) -> str | None:
    """Return the string payload of an `ast.Constant`, or `None`."""

    constant = as_ast(node, ast.Constant)
    return None if constant is None else _value_as_str(constant.value)


def constant_bool(node: ast.AST | None) -> bool | None:
    """Return the boolean payload of an `ast.Constant`, or `None`."""

    constant = as_ast(node, ast.Constant)
    return None if constant is None else _value_as_bool(constant.value)


def constant_int(node: ast.AST | None) -> int | None:
    """Return the non-bool integer payload of an `ast.Constant`, or `None`."""

    constant = as_ast(node, ast.Constant)
    return None if constant is None else _value_as_int(constant.value)


def is_none_constant(node: ast.AST | None) -> bool:
    """Whether `node` is the literal `None` constant."""

    constant = as_ast(node, ast.Constant)
    return constant is not None and constant.value is None


def is_ellipsis_constant(node: ast.AST | None) -> bool:
    """Whether `node` is the literal `...` constant."""

    constant = as_ast(node, ast.Constant)
    return constant is not None and constant.value is Ellipsis


def dotted_name(expr: ast.AST | None) -> str:
    """Extract a dotted identifier chain (`a.b.c`, unwrapping subscripts) in O(depth)."""

    parts: list[str] = []
    current: ast.AST | None = expr
    while current is not None:
        name = as_ast(current, ast.Name)
        if name is not None:
            parts.append(name.id)
            parts.reverse()
            return ".".join(parts)
        attr = as_ast(current, ast.Attribute)
        if attr is not None:
            parts.append(attr.attr)
            current = attr.value
            continue
        sub = as_ast(current, ast.Subscript)
        if sub is not None:
            current = sub.value
            continue
        return ""
    return ""


def self_attr_name(
    expr: ast.AST | None,
    owner_names: frozenset[str] = frozenset({"self"}),
) -> str | None:
    """Return `attr` when `expr` is `<owner>.attr` for an owner in `owner_names`."""

    attr = as_ast(expr, ast.Attribute)
    if attr is None:
        return None
    owner = name_id(attr.value)
    return attr.attr if owner is not None and owner in owner_names else None


def decorator_leaf_name(decorator: ast.AST | None) -> str | None:
    """Terminal identifier of a decorator (`@dec`, `@mod.dec`, `@mod.dec(...)`)."""

    call = as_ast(decorator, ast.Call)
    target = call.func if call is not None else decorator
    return name_id(target) or attribute_name(target)


def is_docstring_stmt(stmt: ast.stmt) -> bool:
    """Whether `stmt` is a standalone string-literal expression statement."""

    expr = as_ast(stmt, ast.Expr)
    return expr is not None and constant_str(expr.value) is not None


def statements_after_docstring(body: Sequence[ast.stmt]) -> Sequence[ast.stmt]:
    """Return `body` without a leading docstring statement."""

    if body and is_docstring_stmt(body[0]):
        return body[1:]
    return body


def collect_ast_nodes(root: ast.AST, node_type: type[AstT]) -> tuple[AstT, ...]:
    """Collect every descendant of `root` matching `node_type` without a custom visitor class."""

    return tuple(
        matched
        for candidate in ast.walk(root)
        if (matched := as_ast(candidate, node_type)) is not None
    )


def iter_ast_nodes(root: ast.AST, node_type: type[AstT]) -> Iterator[AstT]:
    """Yield every descendant of `root` matching `node_type` in exact DFS preorder."""

    stack: list[ast.AST] = [root]
    while stack:
        current = stack.pop()
        matched = as_ast(current, node_type)
        if matched is not None:
            yield matched
        children = list(ast.iter_child_nodes(current))
        if children:
            stack.extend(reversed(children))


@singledispatch
def tuple_or_list_elts(node: object) -> tuple[ast.expr, ...] | None:
    """Return `.elts` of an `ast.Tuple` or `ast.List`, else `None`."""

    del node
    return None


@tuple_or_list_elts.register(ast.Tuple)
@tuple_or_list_elts.register(ast.List)
def _tuple_or_list_elts_seq(node: ast.Tuple | ast.List) -> tuple[ast.expr, ...]:
    return tuple(node.elts)


@singledispatch
def sequence_elts(node: object) -> tuple[ast.expr, ...] | None:
    """Return `.elts` of an `ast.Tuple`, `ast.List`, or `ast.Set`, else `None`."""

    del node
    return None


@sequence_elts.register(ast.Tuple)
@sequence_elts.register(ast.List)
@sequence_elts.register(ast.Set)
def _sequence_elts_seq(node: ast.Tuple | ast.List | ast.Set) -> tuple[ast.expr, ...]:
    return tuple(node.elts)


def is_load_context(ctx: ast.expr_context) -> bool:
    return is_ast(ctx, ast.Load)


def is_store_context(ctx: ast.expr_context) -> bool:
    return is_ast(ctx, ast.Store)


def is_write_context(ctx: ast.expr_context) -> bool:
    return is_ast(ctx, ast.Store) or is_ast(ctx, ast.Del)


def method_call_parts(node: ast.AST | None) -> tuple[ast.Call, ast.expr, str] | None:
    """Return `(call, receiver, method_name)` when `node` is `receiver.method(...)`."""

    call = as_ast(node, ast.Call)
    if call is None:
        return None
    attr = as_ast(call.func, ast.Attribute)
    if attr is None:
        return None
    return call, attr.value, attr.attr


def call_callee_name(node: ast.AST | None) -> str | None:
    """Return the bare or terminal attribute name called by `node`, or `None`."""

    call = as_ast(node, ast.Call)
    if call is None:
        return None
    return name_id(call.func) or attribute_name(call.func)


def base_simple_name(expr: ast.expr) -> str:
    """Return the simple leaf name of a base/annotation expression (unwrapping one `Subscript`)."""

    sub = as_ast(expr, ast.Subscript)
    current: ast.expr = expr if sub is None else sub.value
    bare = name_id(current)
    if bare is not None:
        return bare
    attr = as_ast(current, ast.Attribute)
    return "" if attr is None else attr.attr


def is_classvar_annotation(annotation: ast.expr | None) -> bool:
    """Return True when `annotation` spells `ClassVar` or `ClassVar[...]`."""

    return annotation is not None and base_simple_name(annotation) == "ClassVar"


def is_dataclass_class(node: ast.ClassDef) -> bool:
    """Return True when `node` carries a `@dataclass` / `@dataclasses.dataclass` decorator."""

    return any(decorator_leaf_name(dec) == "dataclass" for dec in node.decorator_list)


def has_future_annotations(module: ast.Module) -> bool:
    """Return True when `module` enables `from __future__ import annotations`."""

    return any(
        imp.module == "__future__" and any(alias.name == "annotations" for alias in imp.names)
        for stmt in module.body
        if (imp := as_ast(stmt, ast.ImportFrom)) is not None
    )
