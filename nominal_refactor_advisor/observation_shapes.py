"""Collected semantic shapes and structural projection carriers.

These frozen records represent the normalized items emitted by observation specs.
Most detector families reason over these carriers indirectly through their
structural observation projections.
"""

from __future__ import annotations

import ast
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from functools import cached_property
from typing import TYPE_CHECKING, Any, ClassVar, cast

from nominal_refactor_advisor.constructor_algebra import (
    ConstructorDerivedField,
    ConstructorVariantCatalog,
    ConstructorVariantSpec,
)
from nominal_refactor_advisor.descriptor_algebra import AliasProperty
from nominal_refactor_advisor.export_tools import (
    PublicExportPolicy,
    derive_public_exports,
)
from nominal_refactor_advisor.models import SourceLocation
from nominal_refactor_advisor.observation_graph import (
    ObservationKind,
    StructuralExecutionLevel,
    StructuralObservation,
    StructuralObservationCarrier,
)
from nominal_refactor_advisor.semantic_algebra import DispatchAxisExpression

if TYPE_CHECKING:
    from nominal_refactor_advisor.ast_tools import ParsedModule


class LiteralKind(StrEnum):
    """Literal kinds used by literal-dispatch observations."""

    literal_type: type[str] | type[int]

    def __new__(
        cls,
        value: str,
        literal_type: type[str] | type[int],
    ) -> LiteralKind:
        member = str.__new__(cls, value)
        member._value_ = value
        member.literal_type = literal_type
        return member

    STRING = ("string", str)
    NUMERIC = ("numeric", int)


class FieldOriginKind(StrEnum):
    """Origins from which a field observation can be recovered."""

    CLASS_ASSIGNMENT = "class_assignment"
    CLASS_ANNOTATION = "class_annotation"
    DATACLASS_FIELD = "dataclass_field"
    INIT_ASSIGNMENT = "init_assignment"

    @property
    def declares_record_field(self) -> bool:
        """Whether this origin declares a field of a record class (not an assignment or init)."""

        return self in (
            FieldOriginKind.DATACLASS_FIELD,
            FieldOriginKind.CLASS_ANNOTATION,
        )


@dataclass(frozen=True)
class StructuralObservationTemplate(StructuralObservationCarrier):
    """Base class for shapes that project to structural observations."""

    file_path: str
    OBSERVATION_KIND: ClassVar[ObservationKind]

    @property
    def observation_kind(self) -> ObservationKind:
        return type(self).OBSERVATION_KIND

    @property
    @abstractmethod
    def observation_execution_level(self) -> StructuralExecutionLevel:
        raise NotImplementedError

    @property
    @abstractmethod
    def observation_line(self) -> int:
        raise NotImplementedError

    @property
    @abstractmethod
    def owner_symbol(self) -> str:
        raise NotImplementedError

    @property
    @abstractmethod
    def nominal_witness(self) -> str:
        raise NotImplementedError

    @property
    @abstractmethod
    def observed_name(self) -> str:
        raise NotImplementedError

    @property
    @abstractmethod
    def fiber_key(self) -> str:
        raise NotImplementedError

    @property
    def structural_observation(self) -> StructuralObservation:
        return StructuralObservation(
            file_path=self.file_path,
            owner_symbol=self.owner_symbol,
            nominal_witness=self.nominal_witness,
            line=self.observation_line,
            observation_kind=self.observation_kind,
            execution_level=self.observation_execution_level,
            observed_name=self.observed_name,
            fiber_key=self.fiber_key,
        )

    @property
    def source_location(self) -> SourceLocation:
        """Project this structural observation onto its source coordinate."""

        return SourceLocation(
            self.file_path,
            self.observation_line,
            self.owner_symbol,
        )


class ExecutionLevelObservationMixin(ABC):
    execution_level: StructuralExecutionLevel
    observation_execution_level = AliasProperty[StructuralExecutionLevel](
        "execution_level"
    )


class StaticExecutionLevelMixin(ABC):
    OBSERVATION_EXECUTION_LEVEL: ClassVar[StructuralExecutionLevel]

    @property
    def observation_execution_level(self) -> StructuralExecutionLevel:
        return type(self).OBSERVATION_EXECUTION_LEVEL


class FunctionBodyExecutionMixin(StaticExecutionLevelMixin):
    OBSERVATION_EXECUTION_LEVEL = StructuralExecutionLevel.FUNCTION_BODY


class ModuleBodyExecutionMixin(StaticExecutionLevelMixin):
    OBSERVATION_EXECUTION_LEVEL = StructuralExecutionLevel.MODULE_BODY


class LineObservationMixin(ABC):
    line: int
    observation_line = AliasProperty[int]("line")


class LinenoObservationMixin(ABC):
    lineno: int
    observation_line = AliasProperty[int]("lineno")


class SymbolOwnerMixin(ABC):
    symbol: str

    @property
    def owner_symbol(self) -> str:
        return cast(Any, self).symbol


class SymbolNominalWitnessMixin(ABC):
    @property
    def nominal_witness(self) -> str:
        return cast(Any, self).symbol


class LineSymbolObservationMixin(
    LineObservationMixin,
    SymbolOwnerMixin,
    SymbolNominalWitnessMixin,
):
    file_path: str


class FunctionBodyLineSymbolObservationMixin(
    FunctionBodyExecutionMixin,
    LineSymbolObservationMixin,
):
    pass


class ModuleBodyLineSymbolObservationMixin(
    ModuleBodyExecutionMixin,
    LineSymbolObservationMixin,
):
    pass


class LinenoSymbolObservationMixin(
    LinenoObservationMixin,
    SymbolOwnerMixin,
):
    file_path: str


class FunctionBodyLinenoSymbolObservationMixin(
    FunctionBodyExecutionMixin,
    LinenoSymbolObservationMixin,
):
    pass


@dataclass(frozen=True)
class FunctionBodyCallLikeShape(
    FunctionBodyLinenoSymbolObservationMixin,
    StructuralObservationTemplate,
):
    """Shared function-body call projection fields for call-like observations."""

    class_name: str | None
    function_name: str | None
    lineno: int
    value_fingerprint: tuple[str, ...]
    source_arity: int
    source_name: str | None
    identity_field_names: tuple[str, ...]

    @property
    def owner_prefix(self) -> str:
        owner = self.function_name or "<module>"
        if self.class_name:
            owner = f"{self.class_name}.{owner}"
        return owner

    @property
    def nominal_witness(self) -> str:
        return self.class_name or self.function_name or cast(Any, self).symbol


class FunctionNameOwnerMixin(ABC):
    function_name: str
    owner_symbol = AliasProperty[str]("function_name")


class ClassNameNominalWitnessMixin(ABC):
    class_name: str
    nominal_witness = AliasProperty[str]("class_name")


class FunctionNameNominalWitnessMixin(ABC):
    function_name: str
    nominal_witness = AliasProperty[str]("function_name")


class FunctionNameObservedNameMixin(ABC):
    function_name: str
    observed_name = AliasProperty[str]("function_name")


@dataclass(frozen=True)
class FieldObservation(
    ExecutionLevelObservationMixin,
    LinenoObservationMixin,
    SymbolOwnerMixin,
    ClassNameNominalWitnessMixin,
    StructuralObservationTemplate,
):
    OBSERVATION_KIND = ObservationKind.FIELD
    class_name: str
    field_name: str
    lineno: int
    execution_level: StructuralExecutionLevel
    origin_kind: FieldOriginKind
    is_dataclass_family: bool
    value_fingerprint: str | None = None
    annotation_text: str | None = None
    annotation_fingerprint: str | None = None

    @property
    def symbol(self) -> str:
        return f"{self.class_name}.{self.field_name}"

    observed_name: ClassVar[AliasProperty[str]] = AliasProperty("field_name")
    fiber_key: ClassVar[AliasProperty[str]] = AliasProperty("field_name")


@dataclass(frozen=True)
class LiteralDispatchObservation(
    ExecutionLevelObservationMixin,
    LineObservationMixin,
    SymbolOwnerMixin,
    DispatchAxisExpression,
    StructuralObservationTemplate,
):
    OBSERVATION_KIND = ObservationKind.LITERAL_DISPATCH
    line: int
    symbol: str
    axis_fingerprint: str
    literal_cases: tuple[str, ...]
    literal_kind: LiteralKind
    execution_level: StructuralExecutionLevel
    branch_lines: tuple[int, ...] = ()
    scope_owner: str | None = None

    @property
    def nominal_witness(self) -> str:
        return self.scope_owner or self.symbol

    observed_name: ClassVar[AliasProperty[str]] = AliasProperty(
        "dispatch_axis_expression"
    )

    @property
    def fiber_key(self) -> str:
        return f"{self.literal_kind}:{self.axis_fingerprint}"


@dataclass(frozen=True)
class SentinelTypeObservation(
    ModuleBodyLineSymbolObservationMixin,
    StructuralObservationTemplate,
):
    OBSERVATION_KIND = ObservationKind.SENTINEL_TYPE
    line: int
    symbol: str
    sentinel_name: str

    observed_name: ClassVar[AliasProperty[str]] = AliasProperty("sentinel_name")
    fiber_key: ClassVar[AliasProperty[str]] = AliasProperty("sentinel_name")


@dataclass(frozen=True)
class DynamicMethodInjectionObservation(
    FunctionBodyLineSymbolObservationMixin,
    StructuralObservationTemplate,
):
    OBSERVATION_KIND = ObservationKind.DYNAMIC_METHOD_INJECTION
    line: int
    symbol: str
    mutator_name: str

    observed_name: ClassVar[AliasProperty[str]] = AliasProperty("mutator_name")
    fiber_key: ClassVar[AliasProperty[str]] = AliasProperty("mutator_name")


@dataclass(frozen=True)
class BuilderCallShape(FunctionBodyCallLikeShape):
    OBSERVATION_KIND = ObservationKind.BUILDER_CALL
    callee_name: str
    field_names: tuple[str, ...]

    @property
    def symbol(self) -> str:
        return f"{self.owner_prefix}:{self.callee_name}"

    @property
    def is_nominal_owner_projection(self) -> bool:
        """Whether the nominal record already owns this projection site."""

        return self.class_name == self.callee_name

    observed_name: ClassVar[AliasProperty[str]] = AliasProperty("callee_name")

    @property
    def fiber_key(self) -> str:
        return f"{self.callee_name}:{self.field_names}:{self.value_fingerprint}"


@dataclass(frozen=True)
class ModuleExpressionShape(LinenoSymbolObservationMixin):
    """One maximal expression computed only from imported-module attributes."""

    file_path: str
    lineno: int
    symbol: str
    expression_key: str
    expression_text: str


@dataclass(frozen=True)
class RestatingSite(LinenoSymbolObservationMixin):
    """One place that writes a fact again.

    `group` names what one finding covers inside `symbol` (the dispatch subject,
    the receiver of a probe, the declared name); `detail` is what the site says.
    """

    file_path: str
    lineno: int
    symbol: str
    group: str
    detail: tuple[str, ...]

    @property
    def location(self) -> SourceLocation:
        return SourceLocation(self.file_path, self.lineno, self.symbol)


class DetailNamedSite:
    """A site whose `detail` starts with the name the site binds or declares."""

    detail: tuple[str, ...]

    @property
    def name(self) -> str:
        return self.detail[0]


@dataclass(frozen=True)
class SubjectReading:
    """What a type test's subject is before the test: a value the code already
    holds as itself, so dispatch on it would answer what the test asks."""

    def restated(self, names: tuple[str, ...], scope: DeclaredClassScope) -> tuple[str, ...]:
        """The tested classes whose membership the test restates, given what the scan declares."""

        return names

    def or_imported_alias(self, alias_name: str | None) -> SubjectReading:
        """Preserve a specialized reading, or defer a single imported name to `DeclaredClassScope`."""

        return self if alias_name is None else ImportedTypeAliasSubject(alias_name)


@dataclass(frozen=True)
class _NonRestatingSubject(SubjectReading):
    """A type-test subject that selects no own-family behaviour and restates nothing."""

    def restated(self, names: tuple[str, ...], scope: DeclaredClassScope) -> tuple[str, ...]:
        del names, scope
        return ()


@dataclass(frozen=True)
class AssertedSubject(_NonRestatingSubject):
    """A type test inside an `assert`: it observes what a value is to check a
    contract, and selects no behaviour, so no method on the family could replace it."""

    @staticmethod
    def asserts(ancestors: Sequence[ast.AST]) -> bool:
        """Whether the innermost statement holding the test is an `assert` and the test
        is in its condition, not its message. `ancestors` run from the module down."""

        for position in range(len(ancestors) - 1, -1, -1):
            statement = ancestors[position]
            if isinstance(statement, ast.stmt):
                return (
                    isinstance(statement, ast.Assert)
                    and position + 1 < len(ancestors)
                    and ancestors[position + 1] is statement.test
                )
        return False


@dataclass(frozen=True)
class NoBranchSubject(AssertedSubject):
    """A type test no branch hangs on, so it routes no arm to the tested classes:
    besides an `assert`, an `if` whose only statement raises checks the same
    contract, a comprehension's filter keeps or drops each element as the class
    it is, and a predicate lambda handed straight to a call (a wait's condition,
    `filter`'s test) is kept or waited on by a callee that knows no family, so it
    routes no member's arm either. A restated test supplies an arm, one
    implementation of the tested classes, from outside them (paper1 Theorem
    4.6); with no arm there is
    no method for the family to own. The class is the key the test reads
    (Theorem 3.2), and a test of a family class admits every later member
    through its base list (Proposition 3.3).

    A test whose answer is a returned or bound bool, or passed as a value, is not
    one: it turns the class into a flag some consumer branches on."""

    @staticmethod
    def holds(ancestors: Sequence[ast.AST]) -> bool:
        """Whether the test is asserted, or, walking up from it through `and`, `or`
        and `not`, its first holder is the condition of an `if` whose body only
        raises, a comprehension's filter, or the body of a lambda that is itself a
        call's argument. `ancestors` run from the module down to the test."""

        if AssertedSubject.asserts(ancestors):
            return True
        for position in range(len(ancestors) - 2, -1, -1):
            holder, held = ancestors[position], ancestors[position + 1]
            match holder:
                case ast.BoolOp() | ast.UnaryOp(op=ast.Not()):
                    continue
                case ast.If(test=test, body=[ast.Raise()], orelse=[]):
                    return test is held
                case ast.comprehension(ifs=filters):
                    return any(condition is held for condition in filters)
                case ast.Lambda(body=body) if body is held:
                    return position > 0 and NoBranchSubject.passed(ancestors[: position + 1])
            return False
        return False

    @staticmethod
    def passed(ancestors: Sequence[ast.AST]) -> bool:
        """Whether the last node, a lambda, is a call's positional or keyword argument."""

        lambda_node, holder = ancestors[-1], ancestors[-2]
        match holder:
            case ast.Call(args=arguments):
                return any(argument is lambda_node for argument in arguments)
            case ast.keyword(value=value) if value is lambda_node:
                return len(ancestors) > 2 and isinstance(ancestors[-3], ast.Call)
        return False


@dataclass(frozen=True)
class ForeignSubject(_NonRestatingSubject):
    """A parameter annotated `object`, or the operand of a comparison method: the
    value is foreign until this test decodes it (`__eq__(self, other)`, a codec's
    input). Nothing in the language derives its membership, so the test is the
    decoder and restates nothing.

    The data model hands a comparison method's operand any object, annotated or
    not, and asks it to answer `NotImplemented` for one it cannot compare.
    """

    COMPARISON_METHODS: ClassVar[frozenset[str]] = frozenset(
        ("__eq__", "__ne__", "__lt__", "__le__", "__gt__", "__ge__")
    )
    UNION_FORMS: ClassVar[frozenset[str]] = frozenset(
        ("typing.Union", "typing.Optional", "typing_extensions.Union", "typing_extensions.Optional")
    )
    ITERABLE_FORMS: ClassVar[frozenset[str]] = frozenset(
        f"{module}.{name}"
        for module, names in (
            ("typing", ("Iterable", "Iterator", "Collection", "Sequence", "MutableSequence",
                        "AbstractSet", "Set", "FrozenSet", "List", "Tuple")),
            ("collections.abc", ("Iterable", "Iterator", "Collection", "Sequence",
                                 "MutableSequence", "Set")),
            ("builtins", ("list", "tuple", "set", "frozenset")),
        )
        for name in names
    )
    """Annotations whose one type argument is the type of each element a `for` reads."""

    def or_imported_alias(self, alias_name: str | None) -> SubjectReading:
        del alias_name
        return self

    @staticmethod
    def proved_a_class(subject: ast.expr, ancestors: Sequence[ast.AST]) -> bool:
        """Whether an `issubclass` test follows `isinstance(subject, type)` in the same
        `and`: the code did not know the subject was a class, so it is foreign until
        these tests decode it (an annotation's argument, a codec's target)."""

        match ancestors[-1]:
            case ast.Call(func=ast.Name(id="issubclass")):
                pass
            case _:
                return False
        tested = ast.dump(subject)
        for position in range(len(ancestors) - 2, -1, -1):
            match ancestors[position]:
                case ast.BoolOp(op=ast.And(), values=values):
                    for value in values[: values.index(ancestors[position + 1])]:
                        match value:
                            case ast.Call(
                                func=ast.Name(id="isinstance"), args=[first, ast.Name(id="type")]
                            ) if ast.dump(first) == tested:
                                return True
                case _:
                    return False
        return False


@dataclass(frozen=True)
class ForeignUnionSubject(ForeignSubject):
    """A parameter declared as a union of `members`, each a resolved class name. When
    one member is a class the scan does not declare (a builtin, a library type), the
    value is foreign until the test decodes which member arrived, as an `object`
    parameter is (BOUND-1): no family the scan owns holds `str` beside `Color`, so no
    override could answer the test. A union of the scan's own classes is still held
    as one of them, and the test restates the family."""

    members: tuple[str, ...]

    def restated(self, names: tuple[str, ...], scope: DeclaredClassScope) -> tuple[str, ...]:
        if scope.union_has_foreign_member(self.members):
            return ()
        return names


@dataclass(frozen=True)
class ImportedTypeAliasSubject(ForeignSubject):
    """A parameter annotated with a single resolved name that may denote a
    `TypeAlias` union declared in another scanned module (`from mod import Value`).
    When the scan declares that name as a union containing a foreign type, the
    value is foreign until decoded, matching `ForeignUnionSubject` in the alias's
    own module; otherwise the test still restates the family."""

    alias_name: str

    def restated(self, names: tuple[str, ...], scope: DeclaredClassScope) -> tuple[str, ...]:
        expanded = scope.expanded_union_members(self.alias_name)
        if expanded is not None and scope.union_has_foreign_member(expanded):
            return ()
        return names


@dataclass(frozen=True)
class ForeignBaseHookSubject(ForeignSubject):
    """A parameter of a method that overrides a foreign framework's hook, annotated
    as one of that framework's classes: Textual's `Message.can_replace(self,
    message: Message)` hands the override any queued Message. `hook_bases` are the
    method's class's bases that declare the hook with `annotation` in their
    ancestry, or whose source no lookup reads (which may declare anything).

    When the scan declares neither the annotation nor any of those bases, no family
    it owns holds the other instances, so the test is the decoder, as for an
    `object` parameter; otherwise the test restates the scan's own family."""

    annotation: str
    hook_bases: tuple[str, ...]

    def restated(self, names: tuple[str, ...], scope: DeclaredClassScope) -> tuple[str, ...]:
        if scope.declares_class(self.annotation) or all(
            scope.declares_class(base) for base in self.hook_bases
        ):
            return names
        return ()


@dataclass(frozen=True)
class DecodedOwnedClassSubject(ForeignSubject):
    """A parameter decoded against a specific owned class set (`decoded`), while
    tests against any other owned class (such as a subclass or sibling) still
    restate the family."""

    decoded: tuple[str, ...]

    def restated(self, names: tuple[str, ...], scope: DeclaredClassScope) -> tuple[str, ...]:
        del scope
        return tuple(name for name in names if name not in self.decoded)


@dataclass(frozen=True)
class BinaryOperandSubject(DecodedOwnedClassSubject):
    """A method's other operand, annotated as its own class or one of its listed bases
    (`Update.can_replace(self, message: Message)`). Like `__eq__`, the answer depends on
    both objects, so no override of the receiver alone can answer which class the
    operand is: the test of the receiver's own class or that base decodes the operand.
    A test of any other class still restates the family."""


@dataclass(frozen=True)
class OwnClassBoundaryCoercerSubject(DecodedOwnedClassSubject):
    """A boundary parameter (`Any` or unannotated) of a class's own `@classmethod` or
    `@staticmethod` tested with `isinstance(value, OwnClass)`. That idempotent guard
    is semantically identical to `isinstance(value, cls)` and decodes only `OwnClass`;
    testing a subclass or another owned class still restates the family."""


@dataclass(frozen=True)
class TypeTestShape(RestatingSite):
    """One `isinstance`/`issubclass` site or class pattern whose classes resolved.

    `type_names` (the site's detail) are qualified class names, each reached
    through an import, a module declaration or a builtin; `subject` (its group)
    is the dump of the tested expression, so sites testing the same value can be
    told from sites testing a part of it.
    """

    reading: SubjectReading = SubjectReading()
    type_names = AliasProperty[tuple[str, ...]]("detail")
    subject = AliasProperty[str]("group")

    @property
    def owners(self) -> frozenset[str]:
        """The modules the tested classes are declared in."""

        return frozenset(name.rpartition(".")[0] for name in self.type_names)

    def declared_type_names(self, scope: DeclaredClassScope) -> tuple[str, ...]:
        """The tested classes declared in the scan's modules: the syntax already
        proves each is a class."""

        return tuple(name for name in self.type_names if scope.declares_class(name))

    def own_type_names(self, scope: DeclaredClassScope) -> tuple[str, ...]:
        """The declared tested classes whose membership this test restates."""

        return self.reading.restated(self.declared_type_names(scope), scope)

    def spelled_type_names(self, scope: DeclaredClassScope) -> tuple[str, ...]:
        """The tested classes this test reaches through their declared names: none,
        unless the test compares a spelling (`DeclaredNameTestShape`)."""

        return ()

    def is_foreign_to(
        self, scanned_module_names: Sequence[str] | DeclaredClassScope
    ) -> bool:
        """Whether no tested class is declared in the scan."""

        scope = (
            scanned_module_names
            if isinstance(scanned_module_names, DeclaredClassScope)
            else DeclaredClassScope(tuple(scanned_module_names))
        )
        return not self.declared_type_names(scope)


@dataclass(frozen=True)
class ClassIdentityTestShape(TypeTestShape):
    """`x is C` or `x in (A, B)`: a type test only when each name is a family class.

    The syntax does not prove the name is a class (`mode is DEFAULT_MODE` is not
    a type test), and a class proves no type test either: identity on a class
    that no scanned class extends and that extends no scanned class (a sentinel
    such as `class MISSING: pass`) asks which object the value is, not which
    family member. So a name counts only when the scan declares it as a class in
    one of its own families (`DeclaredClassScope.family_class_symbols`), and a
    foreign name is never proved one.
    """

    def declared_type_names(self, scope: DeclaredClassScope) -> tuple[str, ...]:
        return tuple(
            name for name in self.type_names if name in scope.family_class_symbols
        )

    def is_foreign_to(
        self, scanned_module_names: Sequence[str] | DeclaredClassScope
    ) -> bool:
        return False


@dataclass(frozen=True)
class DeclaredNameTestShape(ClassIdentityTestShape):
    """`x == C.declared_name` or `x in (A.declared_name, B.declared_name)`: a type
    test spelled through the member's declared name.

    The value carries which member it is as that member's spelling, so the
    comparison re-derives at the consumer which class it stands for, exactly as
    `x is C` does. Swapping the literal `"text"` for `C.declared_name` derives the
    spelling from its owner but keeps the case decision at the consumer: the
    member awareness is unchanged, only the literal is gone (BOUND-8). As with
    identity, a name counts only when it is a class in one of the scan's own
    families.
    """

    def spelled_type_names(self, scope: DeclaredClassScope) -> tuple[str, ...]:
        return self.declared_type_names(scope)


@dataclass(frozen=True)
class DeclaredClassScope:
    """What the scan declares: its module names and, when indexed, the symbols of
    its family classes, those with a scanned base or a scanned subclass."""

    module_names: tuple[str, ...]
    family_class_symbols: frozenset[str] = frozenset()
    union_type_aliases: tuple[tuple[str, tuple[str, ...]], ...] = ()
    declared_class_symbols: frozenset[str] = frozenset()

    @cached_property
    def _union_type_alias_map(self) -> dict[str, tuple[str, ...]]:
        return dict(self.union_type_aliases)

    def expanded_union_members(self, name: str) -> tuple[str, ...] | None:
        """Resolved union alternatives for a scanned `TypeAlias`, or None if `name` is not one."""

        return self._union_type_alias_map.get(name)

    def union_has_foreign_member(self, members: tuple[str, ...]) -> bool:
        """Whether any member (after expanding scanned union type aliases) lies outside the scan."""

        alias_map = self._union_type_alias_map
        for member in members:
            expanded = alias_map.get(member)
            if expanded is not None:
                if any(not self.declares_module_of(item) for item in expanded):
                    return True
            elif not self.declares_module_of(member):
                return True
        return False

    @cached_property
    def _module_name_set(self) -> frozenset[str]:
        return frozenset(self.module_names)

    @cached_property
    def _module_prefixes(self) -> frozenset[str]:
        prefixes: set[str] = set()
        for scanned in self.module_names:
            prefixes.add(scanned)
            index = scanned.find(".")
            while index != -1:
                prefixes.add(scanned[:index])
                index = scanned.find(".", index + 1)
        return frozenset(prefixes)

    def _inside_scanned_module(self, owner: str) -> bool:
        module_names = self._module_name_set
        index = owner.find(".")
        while index != -1:
            if owner[:index] in module_names:
                return True
            index = owner.find(".", index + 1)
        return False

    def declares_module_of(self, name: str) -> bool:
        """Whether a scanned module is, contains, or sits inside the module of `name`."""

        owner = name.rpartition(".")[0]
        return owner in self._module_prefixes or self._inside_scanned_module(owner)

    @cached_property
    def _declared_class_simple_names(self) -> frozenset[str]:
        return frozenset(
            symbol.rpartition(".")[2] for symbol in self.declared_class_symbols
        )

    def declares_class(self, name: str) -> bool:
        """Whether `name` names a class declared in the scan (excluding non-class
        module constants such as stdlib AST tuple aliases and attribute chains on
        non-class module bindings)."""

        owner, _, short = name.rpartition(".")
        if owner in self._module_name_set:
            if not self.declared_class_symbols:
                return True
            if name in self.declared_class_symbols:
                return True
            expanded = self.expanded_union_members(name)
            if expanded is not None:
                return any(self.declares_class(member) for member in expanded)
            return short in self._declared_class_simple_names
        if owner in self._module_prefixes:
            return (
                not self.declared_class_symbols
                or short in self._declared_class_simple_names
            )
        if self._inside_scanned_module(owner):
            return (
                not self.declared_class_symbols
                or name in self.declared_class_symbols
            )
        return False


@dataclass(frozen=True)
class TypeTestModule:
    """One module's type tests, kept even when empty so a scan knows its modules.
    Whether each tested class is declared in the scan is decided against the whole scan."""

    module_name: str
    sites: tuple[TypeTestShape, ...]


@dataclass(frozen=True)
class ForeignFamilySiteShape(LinenoSymbolObservationMixin):
    """One site whose tested classes are exactly one declared family's members."""

    file_path: str
    lineno: int
    symbol: str
    family: str


@dataclass(frozen=True)
class StaticProjectionSiteShape(ForeignFamilySiteShape):
    """A call of a static projection class that its adapter family answers."""

    projector: str


@dataclass(frozen=True)
class ForeignFamilySiteModule:
    """One module's sites of one family-routing shape, kept even when empty."""

    module_name: str
    sites: tuple[ForeignFamilySiteShape, ...]


@dataclass(frozen=True)
class RegistrationShape:
    """Normalized record for one recovered manual registration site."""

    file_path: str
    lineno: int
    registry_name: str
    registered_class: str
    key_fingerprint: str
    key_expression: str
    constructors: ClassVar[ConstructorVariantCatalog] = ConstructorVariantCatalog(
        (
            ConstructorVariantSpec(
                "from_registration_call",
                (
                    "parsed_module",
                    "node",
                    "registry_name",
                    "registered_class",
                    "key_fingerprint",
                ),
                parameter_fields=(
                    "registry_name",
                    "registered_class",
                    "key_fingerprint",
                ),
                derived_fields=(
                    ConstructorDerivedField(
                        "file_path", lambda bound: bound["parsed_module"].file_path
                    ),
                    ConstructorDerivedField(
                        "lineno", lambda bound: bound["node"].lineno
                    ),
                    ConstructorDerivedField(
                        "key_expression",
                        lambda bound: ast.unparse(
                            bound["node"].args[1]
                            if len(bound["node"].args) >= 2
                            else bound["node"].args[0]
                        ),
                    ),
                ),
            ),
            ConstructorVariantSpec(
                "from_decorator",
                (
                    "parsed_module",
                    "node",
                    "decorator",
                    "registry_name",
                    "key_fingerprint",
                ),
                parameter_fields=("registry_name", "key_fingerprint"),
                derived_fields=(
                    ConstructorDerivedField(
                        "file_path", lambda bound: bound["parsed_module"].file_path
                    ),
                    ConstructorDerivedField(
                        "lineno", lambda bound: bound["node"].lineno
                    ),
                    ConstructorDerivedField(
                        "registered_class", lambda bound: bound["node"].name
                    ),
                    ConstructorDerivedField(
                        "key_expression",
                        lambda bound: ast.unparse(
                            bound["decorator"].args[1]
                            if len(bound["decorator"].args) >= 2
                            else ast.Constant(value=bound["node"].name)
                        ),
                    ),
                ),
            ),
            ConstructorVariantSpec(
                "from_factory_decorator",
                (
                    "parsed_module",
                    "node",
                    "registry_name",
                    "key_expression",
                    "key_fingerprint",
                ),
                parameter_fields=(
                    "registry_name",
                    "key_expression",
                    "key_fingerprint",
                ),
                derived_fields=(
                    ConstructorDerivedField(
                        "file_path", lambda bound: bound["parsed_module"].file_path
                    ),
                    ConstructorDerivedField(
                        "lineno", lambda bound: bound["node"].lineno
                    ),
                    ConstructorDerivedField(
                        "registered_class", lambda bound: bound["node"].name
                    ),
                ),
            ),
        )
    )

    @classmethod
    def from_assignment(
        cls,
        parsed_module: ParsedModule,
        node: ast.Assign,
        registry_name: str,
        key_fingerprint: str,
    ) -> RegistrationShape:
        if not isinstance(node.value, ast.Name):
            raise TypeError("Registration assignment value must be a class name")
        return cls(
            file_path=parsed_module.file_path,
            lineno=node.lineno,
            registry_name=registry_name,
            registered_class=node.value.id,
            key_fingerprint=key_fingerprint,
            key_expression=(
                ast.unparse(node.targets[0].slice)
                if isinstance(node.targets[0], ast.Subscript)
                else "..."
            ),
        )

    from_registration_call, from_decorator, from_factory_decorator = (
        constructors.derived_methods()
    )

    @property
    def symbol(self) -> str:
        return f"{self.registry_name}[...] = {self.registered_class}"


_PUBLIC_EXPORT_POLICY = PublicExportPolicy(
    module_name=__name__,
    include_enums=True,
    exclude_abstract=True,
    root_types=(StructuralObservationCarrier,),
)


__all__ = derive_public_exports(globals(), _PUBLIC_EXPORT_POLICY)
