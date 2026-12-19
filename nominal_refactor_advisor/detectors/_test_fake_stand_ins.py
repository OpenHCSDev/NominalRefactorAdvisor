"""Detect test fakes standing in for production objects (PatternId 66).

A fake is a `SimpleNamespace`, a `Mock` family instance, or an instance of a
class a test declares with no production class among its ancestors. It stands
in for a production object when the code that receives it is production code:

(a) it is an argument of a call whose callee resolves, through the test
    module's imports and the class index, to a function, constructor or method
    declared in a scanned production module;
(b) it is the receiver of `ProductionClass.method(fake)`;
(c) it is assigned onto an attribute of a production object, class or module;
(d) a test declares a subclass of a production class whose `__init__` never
    runs the inherited one, so its instances are production-typed fakes.

A fake reaches a site through the names it is bound to and the literals,
lambdas and fakes that hold it, never through the result of another call. A
`SimpleNamespace` that no production code receives is a local record and is
not reported; neither is a recording mock the test only calls and asserts on,
nor a fake bound to a parameter the production callee declares `Callable`.
"""

from __future__ import annotations

import ast
import collections.abc
import typing
from collections import defaultdict
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from functools import cached_property
from types import SimpleNamespace
from unittest.mock import (
    AsyncMock,
    MagicMock,
    Mock,
    NonCallableMagicMock,
    NonCallableMock,
)

from nominal_refactor_advisor.annotation_semantics import TYPING_MODULES
from nominal_refactor_advisor.ast_field_decoders import optional_values
from nominal_refactor_advisor.codemod_runtime import (
    FindingRecipeEvaluation,
    RefactorRecipe,
)
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.finding_recipe_actions import FindingRecipeActionKey
from nominal_refactor_advisor.needed_input import NeededInput
from nominal_refactor_advisor.observation_shapes import LineSymbolObservationMixin
from nominal_refactor_advisor.refactor_concepts import TestContractInheritanceConcept
from nominal_refactor_advisor.refactors.fake_stand_in import (
    InheritDeclaredContractOperation,
)
from nominal_refactor_advisor.refactors.finding_recipes import (
    FindingRecipeSynthesizer,
    PrimaryEvidenceLineActionKeysMixin,
)
from nominal_refactor_advisor.source_index import AstTargetNodeKind

_ABC_QUALIFIED_BASES = frozenset({"abc.ABC"})
_ABC_METACLASSES = frozenset({"abc.ABCMeta"})

_PROTOCOL_QUALIFIED_BASES = frozenset(
    f"{module_name}.Protocol" for module_name in TYPING_MODULES
)
_PROTOCOL_IGNORED_METHODS = frozenset(
    {
        "__init__",
        "__new__",
        "__subclasshook__",
        "__init_subclass__",
        "__class_getitem__",
    }
)
_PROTOCOL_IGNORED_ATTRIBUTES = frozenset(
    {
        "__slots__",
        "__annotations__",
        "__doc__",
        "__orig_bases__",
        "__parameters__",
        "__protocol_attrs__",
    }
)


def _declared_class_member_names(
    declaration: ast.ClassDef,
    *,
    include_init_attributes: bool,
) -> frozenset[str]:
    members: set[str] = set()
    for statement in declaration.body:
        match statement:
            case ast.FunctionDef(name=name) | ast.AsyncFunctionDef(name=name):
                if name not in _PROTOCOL_IGNORED_METHODS:
                    members.add(name)
                if include_init_attributes and name == "__init__":
                    positional = (
                        *statement.args.posonlyargs,
                        *statement.args.args,
                    )
                    if positional:
                        self_name = positional[0].arg
                        for child in ast.walk(statement):
                            match child:
                                case ast.Assign(targets=targets):
                                    for target in targets:
                                        if (
                                            isinstance(target, ast.Attribute)
                                            and isinstance(target.value, ast.Name)
                                            and target.value.id == self_name
                                            and target.attr
                                            not in _PROTOCOL_IGNORED_ATTRIBUTES
                                        ):
                                            members.add(target.attr)
                                case ast.AnnAssign(
                                    target=ast.Attribute(
                                        value=ast.Name(id=owner_name),
                                        attr=attr_name,
                                    )
                                ) if (
                                    owner_name == self_name
                                    and attr_name not in _PROTOCOL_IGNORED_ATTRIBUTES
                                ):
                                    members.add(attr_name)
            case ast.AnnAssign(target=ast.Name(id=name)):
                if name not in _PROTOCOL_IGNORED_ATTRIBUTES:
                    members.add(name)
            case ast.Assign(targets=targets):
                for target in targets:
                    if (
                        isinstance(target, ast.Name)
                        and target.id not in _PROTOCOL_IGNORED_ATTRIBUTES
                    ):
                        members.add(target.id)
    return frozenset(members)
from nominal_refactor_advisor.ast_tools import ParsedModule, ParsedModuleFact, ParsedModuleSet
from nominal_refactor_advisor.call_binding import (
    CompactCallArgument,
    CompactFunctionSignature,
    CompactKeywordArgument,
)
from nominal_refactor_advisor.class_families.parsed_index import (
    build_class_family_index,
)
from nominal_refactor_advisor.class_identity_observations import QualifiedNames
from nominal_refactor_advisor.class_index import (
    ClassDeclaration,
    ClassDeclarationIndex,
    CompactClassFamilyIndex,
    CompactModuleClassProjectionFamily,
    ModuleTopLevelFunctions,
    module_import_aliases,
)
from nominal_refactor_advisor.class_symbols import ClassSymbolResolutionAuthority
from nominal_refactor_advisor.detectors._base import (
    CompactMultiProjectionCandidateDetector,
    CompactProjectionGroups,
    DetectorConfig,
    finding_spec_template,
)
from nominal_refactor_advisor.false_distinction_observations import (
    SiblingTestModules,
)
from nominal_refactor_advisor.foreign_family import (
    AssignmentStatement,
    ForeignFamily,
    FunctionDefinition,
)
from nominal_refactor_advisor.source_location import SourceLocation
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.observation_shapes import RestatingSite
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.restated_fact_observations import (
    RestatingSiteFamily,
    RestatingSiteModule,
)
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag


class FakeConstructor(ForeignFamily):
    """Library classes whose instances answer whatever attribute a test gives them."""

    members = (
        SimpleNamespace,
        Mock,
        MagicMock,
        AsyncMock,
        NonCallableMock,
        NonCallableMagicMock,
    )


class RecordingMock(ForeignFamily):
    """Mocks that record their calls, so a test can pass one as a callback and assert on it."""

    members = (Mock, MagicMock, AsyncMock)


class BuiltinCollection(ForeignFamily):
    """Builtin collection constructors: what they are given, they hold."""

    members = (tuple, list, set, frozenset, dict)


class StaticMethodDecorator(ForeignFamily):
    """A method decorator that binds no receiver."""

    members = (staticmethod,)


class ClassMethodDecorator(ForeignFamily):
    """A method decorator that binds the class as receiver."""

    members = (classmethod,)


_RECORDING_MOCK_INTERFACE = frozenset(
    name for name in dir(AsyncMock) if not name.startswith("_")
)
"""The attributes a recording mock answers itself; reading any other configures a stand-in."""

_CALLBACK_MOCK_KEYWORDS = frozenset({"return_value", "side_effect", "wraps", "name"})
"""Constructor keywords that configure a mock as something called, not something read."""

_TYPE_CASTS = frozenset(
    f"{declared.__module__}.{declared.__qualname__}" for declared in (typing.cast,)
)
"""Calls that return their last argument unchanged, only relabelled for a type checker."""


_CALLABLE_ANNOTATIONS = frozenset(
    f"{module}.Callable" for module in (*TYPING_MODULES, collections.abc.__name__)
)
"""`Callable` as each module exporting it spells it."""

_NON_NOMINAL_TYPE_NAMES = frozenset(
    {
        "builtins.object",
        *(f"{module}.Any" for module in TYPING_MODULES),
    }
)

_SEQUENCE_CONTAINER_ANNOTATIONS = frozenset(
    {
        "builtins.list",
        "builtins.tuple",
        "builtins.set",
        "builtins.frozenset",
        *(
            f"{module}.{name}"
            for module in (*TYPING_MODULES, collections.abc.__name__)
            for name in (
                "Sequence",
                "MutableSequence",
                "Iterable",
                "Collection",
                "AbstractSet",
                "MutableSet",
                "List",
                "Tuple",
                "Set",
                "FrozenSet",
            )
        ),
    }
)

_MAPPING_CONTAINER_ANNOTATIONS = frozenset(
    {
        "builtins.dict",
        *(
            f"{module}.{name}"
            for module in (*TYPING_MODULES, collections.abc.__name__)
            for name in ("Mapping", "MutableMapping", "Dict")
        ),
    }
)


_CLASSVAR_ANNOTATIONS = frozenset(
    f"{module}.ClassVar" for module in TYPING_MODULES
)
_KW_ONLY_ANNOTATIONS = frozenset(
    f"{module}.KW_ONLY" for module in ("dataclasses",)
)


def _is_field_keyword_true(value: ast.expr | None, keyword_name: str) -> bool:
    if not isinstance(value, ast.Call):
        return False
    return any(
        kw.arg == keyword_name
        and isinstance(kw.value, ast.Constant)
        and kw.value.value is True
        for kw in value.keywords
    )


def _is_field_init_false(value: ast.expr | None) -> bool:
    if not isinstance(value, ast.Call):
        return False
    return any(
        kw.arg == "init"
        and isinstance(kw.value, ast.Constant)
        and kw.value.value is False
        for kw in value.keywords
    )


def _is_field_defaulted(value: ast.expr) -> bool:
    if isinstance(value, ast.Call) and isinstance(value.func, (ast.Name, ast.Attribute)):
        callee_name = (
            value.func.id
            if isinstance(value.func, ast.Name)
            else value.func.attr
        )
        if callee_name == "field":
            return any(
                kw.arg in {"default", "default_factory"} for kw in value.keywords
            )
    return True


def _class_is_kw_only_dataclass(node: ast.ClassDef) -> bool:
    for decorator in node.decorator_list:
        if isinstance(decorator, ast.Call) and any(
            kw.arg == "kw_only"
            and isinstance(kw.value, ast.Constant)
            and kw.value.value is True
            for kw in decorator.keywords
        ):
            return True
    return False


def _class_calls_inherited_init(node: ast.ClassDef) -> bool:
    """Whether `node` either inherits `__init__` or invokes some `__init__` inside its override."""

    initializers = tuple(
        definition
        for definition in FunctionDefinition.within(node.body)
        if definition.name == "__init__"
    )
    return not initializers or any(
        isinstance(call, ast.Call)
        and isinstance(call.func, ast.Attribute)
        and call.func.attr == "__init__"
        for statement in initializers[-1].body
        for call in ast.walk(statement)
    )


class UnionForm(Enum):
    """A typing union subscript, by its name and whether it also admits `None`."""

    OPTIONAL = ("Optional", True)
    UNION = ("Union", False)

    @property
    def qualified_names(self) -> frozenset[str]:
        return frozenset(f"{module}.{self.value[0]}" for module in TYPING_MODULES)

    @property
    def admits_none(self) -> bool:
        return self.value[1]

    @classmethod
    def spelled(cls, qualified_name: str) -> UnionForm | None:
        return next(
            (form for form in cls if qualified_name in form.qualified_names), None
        )


@dataclass(frozen=True)
class ContractInheritanceMatch:
    """A test-declared class that already implements every member of one stateless production ABC."""

    test_class_file_path: str
    test_class_line: int
    test_class_name: str
    contract_symbol: str
    contract_file_path: str
    contract_name: str


@dataclass(frozen=True)
class FakeUse:
    """One production site a fake reaches."""

    line: int
    role: str


@dataclass(frozen=True)
class FakeStandInCandidate(LineSymbolObservationMixin):
    """A fake built in a test, with the production sites it reaches."""

    file_path: str
    line: int
    symbol: str
    fake: str
    uses: tuple[FakeUse, ...]


@dataclass(frozen=True)
class _ProductionCallee:
    """A callee whose code is production code, with the signature it binds a call to."""

    name: str
    signature: CompactFunctionSignature | None
    owner: ParsedModule
    receiver_parameter: str | None = None
    parameter_owners: dict[str, ParsedModule] | None = None

    def owner_for(self, parameter: str) -> ParsedModule:
        if self.parameter_owners is not None:
            return self.parameter_owners.get(parameter, self.owner)
        return self.owner

    def annotation_for(self, parameter: str) -> str | None:
        if self.signature is None:
            return None
        return self.signature.annotations_by_name.get(parameter)

    def bind_call_arguments(
        self, call: ast.Call
    ) -> Iterator[tuple[str | None, ast.expr]]:
        """Each argument with the parameter this callee binds it to, when exact."""

        arguments = (*call.args, *(keyword.value for keyword in call.keywords))
        if self.signature is None:
            yield from ((None, argument) for argument in arguments)
            return
        binding = self.signature.bind(
            tuple(
                CompactCallArgument(argument, isinstance(argument, ast.Starred))
                for argument in call.args
            ),
            tuple(
                CompactKeywordArgument(keyword.arg, keyword.value)
                for keyword in call.keywords
            ),
        )
        if not binding.is_exact:
            yield from ((None, argument) for argument in arguments)
            return
        for parameter in self.signature.parameters:
            bound = binding.argument_for(parameter.name)
            if bound is not None:
                yield from ((parameter.name, value) for value in bound.values)


class _ClassDefCollector(ast.NodeVisitor):
    """Collects `ast.ClassDef` nodes keyed by `(qualname, lineno)` and `lineno`."""

    def __init__(self) -> None:
        self._prefix = ""
        self.by_qualname_and_line: dict[tuple[str, int], ast.ClassDef] = {}
        self.by_line: dict[int, ast.ClassDef] = {}

    def _qualified(self, name: str) -> str:
        return f"{self._prefix}.{name}" if self._prefix else name

    def _visit_body(self, body: Sequence[ast.stmt], next_prefix: str) -> None:
        previous = self._prefix
        self._prefix = next_prefix
        try:
            for stmt in body:
                self.visit(stmt)
        finally:
            self._prefix = previous

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        qualname = self._qualified(node.name)
        self.by_qualname_and_line[(qualname, node.lineno)] = node
        self.by_line.setdefault(node.lineno, node)
        self._visit_body(node.body, qualname)

    def _visit_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        self._visit_body(node.body, f"{self._qualified(node.name)}.<locals>")

    visit_FunctionDef = _visit_function
    visit_AsyncFunctionDef = _visit_function


@dataclass(frozen=True)
class _ModuleClassDefs(ParsedModuleFact):
    """Per-module lookup from `(qualname, line)` to `ast.ClassDef`, dropped with transient AST caches."""

    by_qualname_and_line: dict[tuple[str, int], ast.ClassDef]
    by_line: dict[int, ast.ClassDef]

    @classmethod
    def derive(cls, parsed_module: ParsedModule) -> _ModuleClassDefs:
        collector = _ClassDefCollector()
        for stmt in parsed_module.module.body:
            collector.visit(stmt)
        return cls(collector.by_qualname_and_line, collector.by_line)


class _LazyParsedModuleMap(Mapping[str, ParsedModule]):
    """On-demand module loader keeping ASTs lazy and bounded by `ParsedModule._LIVE_AST_LIMIT`."""

    def __init__(
        self,
        sites_by_name: dict[str, FakeStandInModuleSite],
        loaded: dict[str, ParsedModule],
    ) -> None:
        self._sites_by_name = sites_by_name
        self._loaded = loaded

    def __contains__(self, key: object) -> bool:
        return key in self._sites_by_name

    def __len__(self) -> int:
        return len(self._sites_by_name)

    def __iter__(self) -> Iterator[str]:
        return iter(self._sites_by_name)

    def __getitem__(self, key: str) -> ParsedModule:
        site = self._sites_by_name[key]
        existing = self._loaded.get(key)
        if existing is not None:
            return existing
        file_path = Path(site.file_path)
        source = file_path.read_text(encoding="utf-8")
        parsed = ParsedModule(
            path=file_path,
            module_name=site.module_name,
            module=ast.Module(body=[], type_ignores=[]),
            source=source,
        )
        parsed.release_transient_ast_caches()
        self._loaded[key] = parsed
        return parsed

    def release_all(self) -> None:
        for parsed in self._loaded.values():
            parsed.release_transient_ast_caches()
        self._loaded.clear()


@dataclass(frozen=True)
class _ProductionScope:
    """Which scanned modules are production code, and the class index over all of them."""

    index: ClassDeclarationIndex[typing.Any]
    modules_by_name: Mapping[str, ParsedModule]
    all_modules_by_name: Mapping[str, ParsedModule]
    import_aliases_by_module_name: Mapping[str, Mapping[str, str]]

    @classmethod
    def of(cls, modules: ParsedModuleSet) -> _ProductionScope:
        class_index = build_class_family_index(modules)
        return cls(
            class_index,
            {
                module.module_name: module
                for module in modules
                if not SiblingTestModules.repository_test(module)
            },
            {module.module_name: module for module in modules},
            class_index.import_aliases_by_module_name,
        )

    @classmethod
    def from_compact_index(
        cls,
        index: CompactClassFamilyIndex,
        sites: Sequence[FakeStandInModuleSite],
        import_aliases_by_module_name: Mapping[str, Mapping[str, str]],
    ) -> tuple[_ProductionScope, _LazyParsedModuleMap]:
        shared_loaded: dict[str, ParsedModule] = {}
        all_map = _LazyParsedModuleMap(
            {site.module_name: site for site in sites},
            shared_loaded,
        )
        prod_map = _LazyParsedModuleMap(
            {site.module_name: site for site in sites if not site.is_test},
            shared_loaded,
        )
        return cls(index, prod_map, all_map, import_aliases_by_module_name), all_map

    def class_node(self, record: ClassDeclaration) -> ast.ClassDef | None:
        owner = self.all_modules_by_name.get(record.module_name)
        if owner is None:
            return None
        defs = owner.fact(_ModuleClassDefs)
        return defs.by_qualname_and_line.get(
            (record.qualname, record.line)
        ) or defs.by_line.get(record.line)

    def declares(self, symbol: str) -> bool:
        record = self.index.classes_by_symbol.get(symbol)
        return record is not None and record.module_name in self.modules_by_name

    def typed(self, symbol: str) -> bool:
        """Whether an instance of the class is a production object: the class or an ancestor is production."""

        return self.declares(symbol) or any(
            self.declares(ancestor) for ancestor in self.index.ancestor_symbols(symbol)
        )

    def member(
        self, symbol: str, name: str
    ) -> tuple[ClassDeclaration, FunctionDefinition | None] | None:
        """The class along the inheritance of `symbol` that binds `name`, with its `def`."""

        for owner_symbol in (symbol, *self.index.ancestor_symbols(symbol)):
            record = self.index.classes_by_symbol.get(owner_symbol)
            if record is None or name not in record.member_binding_names:
                continue
            record_node = self.class_node(record)
            definitions = (
                tuple(
                    definition
                    for definition in FunctionDefinition.within(record_node.body)
                    if definition.name == name
                )
                if record_node is not None
                else ()
            )
            return record, (definitions[-1] if definitions else None)
        return None

    def initializer(self, symbol: str) -> str | None:
        """The production class along the inheritance of `symbol` whose initializer a
        subclass's `__init__` skips by not calling it: one that binds `__init__`, or a
        dataclass that generates one."""

        for owner_symbol in (symbol, *self.index.ancestor_symbols(symbol)):
            record = self.index.classes_by_symbol.get(owner_symbol)
            if record is None or record.module_name not in self.modules_by_name:
                continue
            if (
                "__init__" in record.member_binding_names
                or record.dataclass_declaration.generates_construction
            ):
                return record.qualname
        return None

    def function(self, qualified_name: str) -> _ProductionCallee | None:
        """The production module-level function a qualified name names, through re-exports."""

        for _hop in range(4):
            module_name, _, name = qualified_name.rpartition(".")
            module = self.modules_by_name.get(module_name)
            if module is None:
                return None
            definition = module.fact(ModuleTopLevelFunctions).functions.get(name)
            if definition is not None:
                return _ProductionCallee(
                    qualified_name,
                    CompactFunctionSignature.from_arguments(definition.args),
                    module,
                )
            reexported = module.fact(QualifiedNames).imports.get(name)
            if reexported is None:
                return None
            qualified_name = reexported
        return None


@dataclass
class _TestModuleFakeFlow:
    """Where the fakes one test module builds reach production code."""

    module: ParsedModule
    scope: _ProductionScope
    uses: dict[ast.Call, list[FakeUse]] = field(
        default_factory=lambda: defaultdict(list)
    )

    @cached_property
    def references(self) -> ClassSymbolResolutionAuthority:
        return ClassSymbolResolutionAuthority(
            parsed_module=self.module,
            import_aliases=module_import_aliases(self.module),
            known_symbols=self.scope.index.known_symbols,
            unique_symbols_by_name=self.scope.index.unique_symbols_by_name,
            allow_unique_unqualified=False,
            import_aliases_by_module_name=self.scope.import_aliases_by_module_name,
        )

    @cached_property
    def qualified_names(self) -> QualifiedNames:
        return self.module.fact(QualifiedNames)

    @cached_property
    def node_indices(self) -> dict[ast.AST, int]:
        return {
            node: node_index
            for node_index, node in enumerate(self.module.syntax_index.depth_first_nodes)
        }

    @cached_property
    def name_indices_by_span(self) -> dict[tuple[int, int, str], int]:
        return {
            (node.lineno, node.col_offset, node.id): node_index
            for node_index, node in self.module.syntax_index.indexed_nodes_of_type(ast.Name)
        }

    def owner_index(self, node: ast.AST) -> int:
        """The class, function or module whose own variables `node` binds."""

        index = self.module.syntax_index
        return index.scopes[index.scope_ids[self.node_indices[node]]].owner_node_index

    @cached_property
    def bound_values(self) -> dict[tuple[int, str], tuple[ast.expr, ...]]:
        values: dict[tuple[int, str], list[ast.expr]] = defaultdict(list)
        for node in self.module.syntax_index.depth_first_nodes:
            statement = AssignmentStatement.decoded(node)
            if statement is None or statement.value is None:
                continue
            for target in statement.targets:
                if isinstance(target, ast.Name):
                    values[(self.owner_index(node), target.id)].append(statement.value)
        return {key: tuple(items) for key, items in values.items()}

    @cached_property
    def bound_annotations(self) -> dict[tuple[int, str], ast.expr]:
        annotations: dict[tuple[int, str], ast.expr] = {}
        for node in self.module.syntax_index.depth_first_nodes:
            match node:
                case ast.arg(arg=name, annotation=ast.expr() as annotation):
                    annotations[(self.owner_index(node), name)] = annotation
                case ast.AnnAssign(target=ast.Name(id=name), annotation=annotation):
                    annotations[(self.owner_index(node), name)] = annotation
        return annotations

    @cached_property
    def local_classes(self) -> dict[tuple[int, str], ast.ClassDef]:
        return {
            (self.owner_index(node), node.name): node
            for node in self.module.syntax_index.depth_first_nodes
            if isinstance(node, ast.ClassDef)
        }

    def binding_key(self, name: ast.Name) -> tuple[int, str] | None:
        """The scope binding a read of `name`: its own, then each enclosing function's, then the module's."""

        node_index = self.node_indices.get(name)
        if node_index is None:
            node_index = self.name_indices_by_span.get(
                (name.lineno, name.col_offset, name.id)
            )
            if node_index is None:
                return None
        index = self.module.syntax_index
        scope = index.scopes[index.scope_ids[node_index]]
        for owner in dict.fromkeys(
            (scope.owner_node_index, *reversed(scope.function_node_indices), 0)
        ):
            key = (owner, name.id)
            if (
                key in self.bound_values
                or key in self.bound_annotations
                or key in self.local_classes
            ):
                return key
        return None

    def class_symbol(self, reference: ast.expr) -> str | None:
        symbol = self.references.symbol_for_node(reference)
        if symbol in self.scope.index.classes_by_symbol:
            return symbol
        return None

    def local_class(self, reference: ast.expr) -> ast.ClassDef | None:
        match reference:
            case ast.Name():
                key = self.binding_key(reference)
                return None if key is None else self.local_classes.get(key)
        return None

    def class_is_fake(self, reference: ast.expr) -> bool:
        """A class a test declares with no production class among its ancestors."""

        symbol = self.class_symbol(reference)
        if symbol is not None:
            return not self.scope.typed(symbol)
        declaration = self.local_class(reference)
        return declaration is not None and not any(
            self.production_typed(base) for base in declaration.bases
        )

    def production_typed(self, reference: ast.expr) -> bool:
        symbol = self.class_symbol(reference)
        if symbol is not None:
            return self.scope.typed(symbol)
        declaration = self.local_class(reference)
        return declaration is not None and any(
            self.production_typed(base) for base in declaration.bases
        )

    @cached_property
    def fake_constructions(self) -> frozenset[ast.Call]:
        library_fakes = FakeConstructor.member_names()
        return frozenset(
            call
            for _index, call in self.module.syntax_index.indexed_nodes_of_type(ast.Call)
            if self.references.imported_name_for_node(call.func) in library_fakes
            or self.class_is_fake(call.func)
        )

    def carried(
        self,
        expression: ast.AST,
        visiting: frozenset[tuple[int, str]] = frozenset(),
        *,
        held: bool = False,
    ) -> frozenset[ast.Call]:
        """The fakes an expression's value is or holds. A fake built inline inside
        another (`held`) is part of it; one bound to a name is its own object."""

        match expression:
            case ast.Call(args=args, keywords=keywords) if (
                expression in self.fake_constructions
            ):
                inner = self._carried_all(
                    (*args, *(keyword.value for keyword in keywords)), visiting, held=True
                )
                return inner if held else inner | {expression}
            case ast.Call(func=func, args=[*_, value]) if (
                self.references.imported_name_for_node(func) in _TYPE_CASTS
            ):
                return self.carried(value, visiting, held=held)
            case ast.Call(func=func, args=args, keywords=keywords) if (
                self.qualified_names.qualified(func) in BuiltinCollection.member_names()
            ):
                return self._carried_all(
                    (*args, *(keyword.value for keyword in keywords)), visiting, held=held
                )
            case ast.Name(ctx=ast.Load()):
                key = self.binding_key(expression)
                if key is None or key in visiting:
                    return frozenset()
                return self._carried_all(
                    self.bound_values.get(key, ()), visiting | {key}, held=False
                )
            case ast.Lambda(body=item) | ast.Starred(value=item) | ast.NamedExpr(
                value=item
            ) | ast.GeneratorExp(elt=item) | ast.ListComp(elt=item) | ast.SetComp(
                elt=item
            ) | ast.DictComp(value=item):
                return self.carried(item, visiting, held=held)
            case ast.Tuple(elts=items) | ast.List(elts=items) | ast.Set(
                elts=items
            ) | ast.Dict(values=items) | ast.BoolOp(values=items):
                return self._carried_all(items, visiting, held=held)
            case ast.IfExp(body=body, orelse=orelse):
                return self._carried_all((body, orelse), visiting, held=held)
        return frozenset()

    def _carried_all(
        self,
        expressions: Sequence[ast.AST | None],
        visiting: frozenset[tuple[int, str]],
        *,
        held: bool,
    ) -> frozenset[ast.Call]:
        return frozenset().union(
            *(
                self.carried(item, visiting, held=held)
                for item in expressions
                if item is not None
            )
        )

    def instance_symbol(self, reference: ast.expr) -> str | None:
        """The production-typed class an expression is an instance of: a construction
        (`C(...)`, or `C.__new__(C)` skipping its initializer), or a local name bound
        only to constructions of it or annotated with it."""

        match reference:
            case ast.Call(func=ast.Attribute(value=func, attr="__new__")) | ast.Call(
                func=func
            ):
                symbol = self.class_symbol(func)
                return symbol if symbol is not None and self.scope.typed(symbol) else None
            case ast.Name():
                pass
            case _:
                return None
        key = self.binding_key(reference)
        if key is None:
            return None
        annotation = self.bound_annotations.get(key)
        if annotation is not None:
            symbol = self.class_symbol(annotation)
            return symbol if symbol is not None and self.scope.typed(symbol) else None
        symbols = {
            self.instance_symbol(value) if isinstance(value, ast.Call) else None
            for value in self.bound_values.get(key, ())
        }
        match tuple(symbols):
            case (str() as symbol,):
                return symbol
        return None

    def production_module(self, reference: ast.expr) -> bool:
        return self.references.imported_name_for_node(reference) in self.scope.modules_by_name

    def callee(self, func: ast.expr) -> _ProductionCallee | None:
        """The production code a call runs, resolved through imports and the class index."""

        class_symbol = self.class_symbol(func)
        if class_symbol is not None:
            return self.constructor(class_symbol)
        match func:
            case ast.Attribute(value=owner, attr=name):
                owner_class = self.class_symbol(owner)
                if owner_class is not None:
                    return self.method(owner_class, name, through_class=True)
                instance_class = self.instance_symbol(owner)
                if instance_class is not None:
                    return self.method(instance_class, name, through_class=False)
        qualified_name = self.references.imported_name_for_node(func)
        if qualified_name is None:
            return None
        return self.scope.function(qualified_name)

    def constructor(self, symbol: str) -> _ProductionCallee | None:
        found = self.scope.member(symbol, "__init__")
        if found is not None:
            record, definition = found
            if record.module_name not in self.scope.modules_by_name:
                return None
            return _ProductionCallee(
                self.scope.index.classes_by_symbol[symbol].qualname,
                None
                if definition is None
                else CompactFunctionSignature.from_arguments(
                    definition.args
                ).without_leading_parameters(1),
                self.scope.modules_by_name[record.module_name],
            )
        if not self.scope.declares(symbol):
            return None
        record = self.scope.index.classes_by_symbol[symbol]
        signature, parameter_owners = self._dataclass_signature(symbol)
        return _ProductionCallee(
            record.qualname,
            signature,
            self.scope.modules_by_name[record.module_name],
            parameter_owners=parameter_owners,
        )

    def _dataclass_signature(
        self, symbol: str
    ) -> tuple[CompactFunctionSignature | None, dict[str, ParsedModule] | None]:
        record = self.scope.index.classes_by_symbol.get(symbol)
        if record is None or not record.dataclass_declaration.generates_construction:
            return None, None
        # Collect dataclass fields from base to derived, preserving declaration order.
        ordered_fields: dict[str, tuple[ast.arg, bool, bool, ParsedModule]] = {}
        for ancestor_symbol in reversed(
            (symbol, *self.scope.index.ancestor_symbols(symbol))
        ):
            ancestor = self.scope.index.classes_by_symbol.get(ancestor_symbol)
            if ancestor is None or not ancestor.dataclass_declaration.generates_construction:
                continue
            ancestor_module = self.scope.all_modules_by_name.get(ancestor.module_name)
            if ancestor_module is None:
                continue
            ancestor_names = ancestor_module.fact(QualifiedNames)
            ancestor_node = self.scope.class_node(ancestor)
            if ancestor_node is None:
                continue
            kw_only_section = _class_is_kw_only_dataclass(ancestor_node)
            for stmt in ancestor_node.body:
                if not isinstance(stmt, ast.AnnAssign) or not isinstance(
                    stmt.target, ast.Name
                ):
                    continue
                ann_head = (
                    stmt.annotation.value
                    if isinstance(stmt.annotation, ast.Subscript)
                    else stmt.annotation
                )
                ann_qname = ancestor_names.qualified(ann_head)
                if ann_qname in _CLASSVAR_ANNOTATIONS:
                    continue
                if ann_qname in _KW_ONLY_ANNOTATIONS:
                    kw_only_section = True
                    continue
                if _is_field_init_false(stmt.value):
                    ordered_fields.pop(stmt.target.id, None)
                    continue
                field_kw_only = kw_only_section or _is_field_keyword_true(
                    stmt.value, "kw_only"
                )
                field_defaulted = any(
                    _is_field_defaulted(value) for value in optional_values(stmt)
                )
                arg_node = ast.arg(arg=stmt.target.id, annotation=stmt.annotation)
                ordered_fields[stmt.target.id] = (
                    arg_node,
                    field_kw_only,
                    field_defaulted,
                    ancestor_module,
                )
        if not ordered_fields:
            return None, None
        pos_args: list[ast.arg] = []
        pos_defaults: list[ast.expr] = []
        kw_args: list[ast.arg] = []
        kw_defaults: list[ast.expr | None] = []
        parameter_owners: dict[str, ParsedModule] = {}
        seen_pos_default = False
        for name, (arg_node, is_kw_only, is_defaulted, owner_mod) in ordered_fields.items():
            parameter_owners[name] = owner_mod
            if is_kw_only:
                kw_args.append(arg_node)
                kw_defaults.append(ast.Constant(value=None) if is_defaulted else None)
            else:
                if seen_pos_default and not is_defaulted:
                    # Non-defaulted field after a defaulted base field cannot form valid positional args.
                    return None, None
                pos_args.append(arg_node)
                if is_defaulted:
                    seen_pos_default = True
                    pos_defaults.append(ast.Constant(value=None))
        arguments = ast.arguments(
            posonlyargs=[],
            args=pos_args,
            vararg=None,
            kwonlyargs=kw_args,
            kw_defaults=kw_defaults,
            kwarg=None,
            defaults=pos_defaults,
        )
        return CompactFunctionSignature.from_arguments(arguments), parameter_owners

    def method(
        self, symbol: str, name: str, *, through_class: bool
    ) -> _ProductionCallee | None:
        found = self.scope.member(symbol, name)
        if found is None:
            return None
        record, definition = found
        owner = self.scope.modules_by_name.get(record.module_name)
        if owner is None or definition is None:
            return None
        signature = CompactFunctionSignature.from_arguments(definition.args)
        decorators = {
            owner.fact(QualifiedNames).qualified(decorator)
            for decorator in definition.decorator_list
        }
        label = f"{record.qualname}.{name}"
        if decorators & StaticMethodDecorator.member_names():
            return _ProductionCallee(label, signature, owner)
        if decorators & ClassMethodDecorator.member_names() or not through_class:
            return _ProductionCallee(label, signature.without_leading_parameters(1), owner)
        receiver = signature.parameters[0].name if signature.parameters else None
        return _ProductionCallee(label, signature, owner, receiver_parameter=receiver)

    def record_call(self, call: ast.Call) -> None:
        if call in self.fake_constructions:
            return
        callee = self.callee(call.func)
        if callee is None:
            return
        for parameter, value in self.bound_arguments(call, callee):
            fakes = self.carried(value)
            if not fakes:
                continue
            if parameter is not None and self.declares_callable(callee, parameter):
                continue
            role = (
                f"passed as self to `{callee.name}`"
                if parameter is not None and parameter == callee.receiver_parameter
                else f"passed as `{parameter}` to `{callee.name}`"
                if parameter is not None
                else f"passed to `{callee.name}`"
            )
            for fake in fakes:
                if parameter is not None and self.satisfies_declared_contract(
                    fake, value, callee, parameter
                ):
                    continue
                self.uses[fake].append(FakeUse(call.lineno, role))

    def bound_arguments(
        self, call: ast.Call, callee: _ProductionCallee
    ) -> Iterator[tuple[str | None, ast.expr]]:
        """Each argument with the parameter the callee binds it to, when the binding is exact."""

        return callee.bind_call_arguments(call)

    def declares_callable(self, callee: _ProductionCallee, parameter: str) -> bool:
        annotation = callee.annotation_for(parameter)
        if annotation is None:
            return False
        return CallableAnnotation(callee.owner_for(parameter).fact(QualifiedNames)).holds(
            ast.parse(annotation, mode="eval").body
        )

    def _is_direct_fake_argument(self, fake: ast.Call, value: ast.expr) -> bool:
        if value is fake:
            return True
        if isinstance(value, ast.Name):
            key = self.binding_key(value)
            if key is not None and fake in self.bound_values.get(key, ()):
                return True
        return False

    def _symbol_skips_production_initializer(self, symbol: str) -> bool:
        record = self.scope.index.classes_by_symbol.get(symbol)
        record_node = self.scope.class_node(record) if record is not None else None
        if record_node is None or _class_calls_inherited_init(record_node):
            return False
        return self.scope.initializer(symbol) is not None

    def _local_class_skips_production_initializer(
        self,
        declaration: ast.ClassDef,
    ) -> bool:
        if _class_calls_inherited_init(declaration):
            return False
        return any(
            (base_symbol := self.class_symbol(base)) is not None
            and self.scope.initializer(base_symbol) is not None
            for base in declaration.bases
        )

    def inherited_qualified_bases(
        self,
        reference: ast.expr,
        visiting: frozenset[str] = frozenset(),
    ) -> frozenset[str]:
        """Qualified base class names inherited by a test-declared class whose `__init__` chain runs."""

        symbol = self.class_symbol(reference)
        if symbol is not None:
            if symbol in visiting:
                return frozenset()
            record = self.scope.index.classes_by_symbol.get(symbol)
            if record is None or self._symbol_skips_production_initializer(symbol):
                return frozenset()
            owner_module = self.scope.all_modules_by_name.get(record.module_name)
            owner_names = (
                owner_module.fact(QualifiedNames)
                if owner_module is not None
                else self.qualified_names
            )
            bases: set[str] = set()
            seen = visiting | {symbol}
            for ancestor_symbol in (symbol, *self.scope.index.ancestor_symbols(symbol)):
                ancestor_record = self.scope.index.classes_by_symbol.get(ancestor_symbol)
                if ancestor_record is None:
                    continue
                if (
                    ancestor_record.module_name not in self.scope.modules_by_name
                    and self._symbol_skips_production_initializer(ancestor_symbol)
                ):
                    return frozenset()
                ancestor_module = self.scope.all_modules_by_name.get(
                    ancestor_record.module_name
                )
                ancestor_names = (
                    ancestor_module.fact(QualifiedNames)
                    if ancestor_module is not None
                    else owner_names
                )
                ancestor_node = self.scope.class_node(ancestor_record)
                if ancestor_node is None:
                    continue
                for base in ancestor_node.bases:
                    qualified = ancestor_names.qualified(base)
                    if qualified:
                        bases.add(qualified)
                    if (
                        ancestor_symbol == symbol
                        and ancestor_module is self.module
                        and qualified not in seen
                    ):
                        local = self.local_class(base)
                        if local is not None:
                            bases.update(self._local_class_bases(local, seen))
            return frozenset(bases)
        declaration = self.local_class(reference)
        if declaration is None:
            return frozenset()
        return self._local_class_bases(declaration, visiting)

    def _local_class_bases(
        self,
        declaration: ast.ClassDef,
        visiting: frozenset[str],
    ) -> frozenset[str]:
        marker = f"<local>:{declaration.lineno}:{declaration.name}"
        if marker in visiting or self._local_class_skips_production_initializer(
            declaration
        ):
            return frozenset()
        seen = visiting | {marker}
        bases: set[str] = set()
        for base in declaration.bases:
            qualified = self.qualified_names.qualified(base)
            if qualified:
                bases.add(qualified)
            nested_symbol = self.class_symbol(base)
            if nested_symbol is not None:
                nested_bases = self.inherited_qualified_bases(base, seen)
                if not nested_bases and not self.scope.declares(nested_symbol):
                    if self._symbol_skips_production_initializer(nested_symbol):
                        return frozenset()
                bases.update(nested_bases)
                continue
            nested_local = self.local_class(base)
            if nested_local is not None:
                if self._local_class_skips_production_initializer(nested_local):
                    return frozenset()
                bases.update(self._local_class_bases(nested_local, seen))
        return frozenset(bases)

    def _is_stateless_production_abc(self, symbol: str) -> bool:
        record = self.scope.index.classes_by_symbol.get(symbol)
        if (
            record is None
            or record.module_name not in self.scope.modules_by_name
            or "." in record.qualname
            or self._is_protocol_symbol(symbol)
            or self.scope.initializer(symbol) is not None
        ):
            return False
        has_abc_root = False
        for ancestor_symbol in (symbol, *self.scope.index.ancestor_symbols(symbol)):
            ancestor_record = self.scope.index.classes_by_symbol.get(ancestor_symbol)
            if ancestor_record is None:
                continue
            if "__init_subclass__" in ancestor_record.member_binding_names:
                return False
            ancestor_module = self.scope.all_modules_by_name.get(
                ancestor_record.module_name
            )
            if ancestor_module is None:
                continue
            ancestor_names = ancestor_module.fact(QualifiedNames)
            ancestor_node = self.scope.class_node(ancestor_record)
            if ancestor_node is None:
                continue
            for kw in ancestor_node.keywords:
                if kw.arg == "metaclass":
                    metaclass_qname = ancestor_names.qualified(kw.value)
                    if metaclass_qname in _ABC_METACLASSES:
                        has_abc_root = True
                    else:
                        return False
            for base in ancestor_node.bases:
                base_expr = base.value if isinstance(base, ast.Subscript) else base
                if ancestor_names.qualified(base_expr) in _ABC_QUALIFIED_BASES:
                    has_abc_root = True
        return has_abc_root

    @cached_property
    def contract_inheritance_matches(self) -> dict[tuple[int, str], ContractInheritanceMatch]:
        """Map `(fake_call_line, lexical_symbol)` to a provable stateless-ABC inheritance match."""

        index = self.module.syntax_index
        candidates_by_fake: dict[ast.Call, set[str]] = defaultdict(set)
        blocked_fakes: set[ast.Call] = set()
        for node in index.depth_first_nodes:
            if not isinstance(node, ast.Call) or node in self.fake_constructions:
                continue
            callee = self.callee(node.func)
            if callee is None:
                continue
            for parameter, value in self.bound_arguments(node, callee):
                fakes = self.carried(value)
                if not fakes:
                    continue
                if parameter is not None and self.declares_callable(callee, parameter):
                    continue
                for fake in fakes:
                    if parameter is not None and self.satisfies_declared_contract(
                        fake, value, callee, parameter
                    ):
                        continue
                    if (
                        parameter is None
                        or self.references.imported_name_for_node(fake.func)
                        in FakeConstructor.member_names()
                    ):
                        blocked_fakes.add(fake)
                        continue
                    annotation = callee.annotation_for(parameter)
                    if annotation is None:
                        blocked_fakes.add(fake)
                        continue
                    try:
                        annotation_expr = ast.parse(annotation, mode="eval").body
                    except SyntaxError:
                        blocked_fakes.add(fake)
                        continue
                    in_container = not self._is_direct_fake_argument(fake, value)
                    expected = CallableAnnotation(
                        callee.owner_for(parameter).fact(QualifiedNames)
                    ).declared_nominal_types(annotation_expr, allow_containers=in_container)
                    abcs = tuple(
                        sym for sym in expected if self._is_stateless_production_abc(sym)
                    )
                    if len(abcs) != 1:
                        blocked_fakes.add(fake)
                        continue
                    candidates_by_fake[fake].add(abcs[0])
        matches: dict[tuple[int, str], ContractInheritanceMatch] = {}
        for fake, contract_symbols in candidates_by_fake.items():
            if fake in blocked_fakes or len(contract_symbols) != 1:
                continue
            (contract_symbol,) = contract_symbols
            required = self._abc_required_members(contract_symbol)
            provided = self._declared_class_members(fake.func)
            if not (required <= provided):
                continue
            if not required and not (provided & self._protocol_required_members(contract_symbol)):
                continue
            test_symbol = self.class_symbol(fake.func)
            if test_symbol is not None:
                test_record = self.scope.index.classes_by_symbol.get(test_symbol)
                test_node = (
                    self.scope.class_node(test_record)
                    if test_record is not None
                    else None
                )
                if (
                    test_record is None
                    or test_node is None
                    or test_record.module_name in self.scope.modules_by_name
                    or test_node.bases
                    or test_node.keywords
                ):
                    continue
                test_file_path = test_record.file_path
                test_line = test_record.line
                test_name = test_record.simple_name
            else:
                local_cls = self.local_class(fake.func)
                if local_cls is None or local_cls.bases or local_cls.keywords:
                    continue
                test_file_path = self.module.file_path
                test_line = local_cls.lineno
                test_name = local_cls.name
            contract_record = self.scope.index.classes_by_symbol[contract_symbol]
            node_index = self.node_indices.get(fake)
            if node_index is None:
                continue
            site_key = (fake.lineno, index.lexical_symbol(node_index))
            matches[site_key] = ContractInheritanceMatch(
                test_class_file_path=test_file_path,
                test_class_line=test_line,
                test_class_name=test_name,
                contract_symbol=contract_symbol,
                contract_file_path=contract_record.file_path,
                contract_name=contract_record.simple_name,
            )
        return matches

    def satisfies_declared_contract(
        self,
        fake: ast.Call,
        value: ast.expr,
        callee: _ProductionCallee,
        parameter: str,
    ) -> bool:
        """Whether a test-declared class genuinely inherits the parameter's declared nominal type."""

        if self.references.imported_name_for_node(fake.func) in FakeConstructor.member_names():
            return False
        annotation = callee.annotation_for(parameter)
        if annotation is None:
            return False
        try:
            annotation_expr = ast.parse(annotation, mode="eval").body
        except SyntaxError:
            return False
        in_container = not self._is_direct_fake_argument(fake, value)
        expected = CallableAnnotation(
            callee.owner_for(parameter).fact(QualifiedNames)
        ).declared_nominal_types(annotation_expr, allow_containers=in_container)
        if not expected:
            return False
        if self.inherited_qualified_bases(fake.func) & expected:
            return True
        return self.satisfies_declared_protocol(fake.func, expected)

    def satisfies_declared_protocol(
        self,
        reference: ast.expr,
        expected: frozenset[str],
    ) -> bool:
        """Whether a test-declared class implements every member of a declared Protocol parameter."""

        provided = self._declared_class_members(reference)
        if not provided:
            return False
        for symbol in expected:
            if not self._is_protocol_symbol(symbol):
                continue
            required = self._protocol_required_members(symbol)
            if required and required <= provided:
                return True
        return False

    def _is_protocol_symbol(self, symbol: str) -> bool:
        record = self.scope.index.classes_by_symbol.get(symbol)
        if record is None:
            return False
        for ancestor_symbol in (symbol, *self.scope.index.ancestor_symbols(symbol)):
            ancestor_record = self.scope.index.classes_by_symbol.get(ancestor_symbol)
            if ancestor_record is None:
                continue
            ancestor_module = self.scope.all_modules_by_name.get(
                ancestor_record.module_name
            )
            if ancestor_module is None:
                continue
            ancestor_node = self.scope.class_node(ancestor_record)
            if ancestor_node is None:
                continue
            ancestor_names = ancestor_module.fact(QualifiedNames)
            for base in ancestor_node.bases:
                base_expr = base.value if isinstance(base, ast.Subscript) else base
                if ancestor_names.qualified(base_expr) in _PROTOCOL_QUALIFIED_BASES:
                    return True
        return False

    def _abc_required_members(self, symbol: str) -> frozenset[str]:
        """Unimplemented `@abstractmethod` members a concrete subclass of `symbol` must define."""

        abstract: set[str] = set()
        concrete: set[str] = set()
        for ancestor_symbol in (symbol, *self.scope.index.ancestor_symbols(symbol)):
            ancestor_record = self.scope.index.classes_by_symbol.get(ancestor_symbol)
            if ancestor_record is None:
                continue
            ancestor_module = self.scope.all_modules_by_name.get(ancestor_record.module_name)
            ancestor_names = (
                ancestor_module.fact(QualifiedNames) if ancestor_module is not None else None
            )
            ancestor_node = self.scope.class_node(ancestor_record)
            if ancestor_node is None:
                continue
            for statement in FunctionDefinition.within(ancestor_node.body):
                is_abstract = any(
                    (
                        ancestor_names is not None
                        and ancestor_names.qualified(decorator) == "abc.abstractmethod"
                    )
                    or (isinstance(decorator, ast.Name) and decorator.id == "abstractmethod")
                    or (isinstance(decorator, ast.Attribute) and decorator.attr == "abstractmethod")
                    for decorator in statement.decorator_list
                )
                if is_abstract:
                    if statement.name not in concrete:
                        abstract.add(statement.name)
                else:
                    concrete.add(statement.name)
        return frozenset(abstract)

    def _protocol_required_members(self, symbol: str) -> frozenset[str]:
        required: set[str] = set()
        for ancestor_symbol in (symbol, *self.scope.index.ancestor_symbols(symbol)):
            ancestor_record = self.scope.index.classes_by_symbol.get(ancestor_symbol)
            if ancestor_record is None:
                continue
            ancestor_node = self.scope.class_node(ancestor_record)
            if ancestor_node is None:
                continue
            required.update(
                _declared_class_member_names(
                    ancestor_node,
                    include_init_attributes=False,
                )
            )
        return frozenset(required)

    def _declared_class_members(
        self,
        reference: ast.expr,
        visiting: frozenset[str] = frozenset(),
    ) -> frozenset[str]:
        symbol = self.class_symbol(reference)
        if symbol is not None:
            if symbol in visiting:
                return frozenset()
            record = self.scope.index.classes_by_symbol.get(symbol)
            if record is None:
                return frozenset()
            seen = visiting | {symbol}
            members: set[str] = set()
            for ancestor_symbol in (symbol, *self.scope.index.ancestor_symbols(symbol)):
                ancestor_record = self.scope.index.classes_by_symbol.get(
                    ancestor_symbol
                )
                if ancestor_record is None:
                    continue
                ancestor_node = self.scope.class_node(ancestor_record)
                if ancestor_node is None:
                    continue
                members.update(
                    _declared_class_member_names(
                        ancestor_node,
                        include_init_attributes=True,
                    )
                )
                if ancestor_symbol == symbol and (
                    self.scope.all_modules_by_name.get(ancestor_record.module_name)
                    is self.module
                ):
                    for base in ancestor_node.bases:
                        local = self.local_class(base)
                        if local is not None:
                            members.update(self._local_class_members(local, seen))
            return frozenset(members)
        declaration = self.local_class(reference)
        if declaration is None:
            return frozenset()
        return self._local_class_members(declaration, visiting)

    def _local_class_members(
        self,
        declaration: ast.ClassDef,
        visiting: frozenset[str],
    ) -> frozenset[str]:
        marker = f"<local>:{declaration.lineno}:{declaration.name}"
        if marker in visiting:
            return frozenset()
        seen = visiting | {marker}
        members = set(
            _declared_class_member_names(
                declaration,
                include_init_attributes=True,
            )
        )
        for base in declaration.bases:
            nested_symbol = self.class_symbol(base)
            if nested_symbol is not None:
                members.update(self._declared_class_members(base, seen))
                continue
            nested_local = self.local_class(base)
            if nested_local is not None:
                members.update(self._local_class_members(nested_local, seen))
        return frozenset(members)

    def record_attribute_store(self, statement: AssignmentStatement) -> None:
        if statement.value is None:
            return
        for target in statement.targets:
            match target:
                case ast.Attribute(value=owner, attr=name):
                    symbol = self.instance_symbol(owner) or self.class_symbol(owner)
                    if (symbol is None or not self.scope.typed(symbol)) and not (
                        self.production_module(owner)
                    ):
                        continue
                    for fake in self.carried(statement.value):
                        self.uses[fake].append(
                            FakeUse(
                                target.lineno,
                                f"stored as `{name}` on production `{ast.unparse(owner)}`",
                            )
                        )

    def is_callback_mock(self, call: ast.Call) -> bool:
        """A recording mock the test only calls and asserts on: it stands in for a function."""

        if self.references.imported_name_for_node(call.func) not in RecordingMock.member_names():
            return False
        keywords = {keyword.arg for keyword in call.keywords}
        if call.args or not keywords <= _CALLBACK_MOCK_KEYWORDS:
            return False
        keys = self.names_bound_to(call)
        reads = tuple(self.attribute_reads(keys))
        if any(name not in _RECORDING_MOCK_INTERFACE for name in reads):
            return False
        return bool(keywords or reads)

    def names_bound_to(self, call: ast.Call) -> frozenset[tuple[int, str]]:
        return frozenset(
            key for key, values in self.bound_values.items() if call in values
        )

    def attribute_reads(self, keys: frozenset[tuple[int, str]]) -> Iterator[str]:
        if not keys:
            return
        index = self.module.syntax_index
        for node_index, name in index.indexed_nodes_of_type(ast.Name):
            if self.binding_key(name) not in keys:
                continue
            match index.parent_node(node_index):
                case ast.Attribute(attr=attribute):
                    yield attribute

    def candidates(self) -> Iterator[FakeStandInCandidate]:
        index = self.module.syntax_index
        for node in index.depth_first_nodes:
            if isinstance(node, ast.Call):
                self.record_call(node)
                continue
            statement = AssignmentStatement.decoded(node)
            if statement is not None:
                self.record_attribute_store(statement)
        for fake, uses in self.uses.items():
            if self.is_callback_mock(fake):
                continue
            yield FakeStandInCandidate(
                file_path=self.module.file_path,
                line=fake.lineno,
                symbol=index.lexical_symbol(self.node_indices[fake]),
                fake=f"{ast.unparse(fake.func)}()",
                uses=tuple(dict.fromkeys(uses)),
            )
        yield from self.uninitialized_subclasses()

    def uninitialized_subclasses(self) -> Iterator[FakeStandInCandidate]:
        """(d): test subclasses of production classes whose `__init__` never runs the inherited one."""

        index = self.module.syntax_index
        for node in self.local_classes.values():
            skipped = next(
                (
                    initialized
                    for base in node.bases
                    if (symbol := self.class_symbol(base)) is not None
                    and (initialized := self.scope.initializer(symbol)) is not None
                ),
                None,
            )
            if skipped is None:
                continue
            initializers = tuple(
                definition
                for definition in FunctionDefinition.within(node.body)
                if definition.name == "__init__"
            )
            if not initializers or any(
                isinstance(call, ast.Call)
                and isinstance(call.func, ast.Attribute)
                and call.func.attr == "__init__"
                for statement in initializers[-1].body
                for call in ast.walk(statement)
            ):
                continue
            yield FakeStandInCandidate(
                file_path=self.module.file_path,
                line=node.lineno,
                symbol=index.lexical_symbol(self.node_indices[node]),
                fake=f"class {node.name}({', '.join(map(ast.unparse, node.bases))})",
                uses=(
                    FakeUse(
                        initializers[-1].lineno,
                        f"its `__init__` skips `{skipped}.__init__`",
                    ),
                ),
            )


@dataclass(frozen=True)
class CallableAnnotation:
    """Whether an annotation, read in its own module, declares a callable (optionally `None`)."""

    names: QualifiedNames

    def holds(self, annotation: ast.expr) -> bool:
        members = tuple(self.members(annotation))
        return any(member is not None for member in members) and all(
            member is None or self.names.qualified(member) in _CALLABLE_ANNOTATIONS
            for member in members
        )

    def declared_nominal_types(
        self, annotation: ast.expr, *, allow_containers: bool = False
    ) -> frozenset[str]:
        """Qualified nominal type names admitted by `annotation` (excluding `object` and `Any`)."""

        types: set[str] = set()
        for member in self.members(annotation):
            if member is None:
                continue
            match member:
                case ast.Subscript(value=head, slice=inner):
                    head_name = self.names.qualified(head)
                    if head_name and head_name not in _NON_NOMINAL_TYPE_NAMES:
                        types.add(head_name)
                    if allow_containers and head_name in _SEQUENCE_CONTAINER_ANNOTATIONS:
                        items = inner.elts if isinstance(inner, ast.Tuple) else (inner,)
                        for item in items:
                            if not (
                                isinstance(item, ast.Constant) and item.value is Ellipsis
                            ):
                                types.update(
                                    self.declared_nominal_types(
                                        item, allow_containers=True
                                    )
                                )
                    elif allow_containers and head_name in _MAPPING_CONTAINER_ANNOTATIONS:
                        if isinstance(inner, ast.Tuple) and len(inner.elts) == 2:
                            types.update(
                                self.declared_nominal_types(
                                    inner.elts[1], allow_containers=True
                                )
                            )
                case _:
                    qualified = self.names.qualified(member)
                    if qualified and qualified not in _NON_NOMINAL_TYPE_NAMES:
                        types.add(qualified)
        return frozenset(types)

    def members(self, annotation: ast.expr) -> Iterator[ast.expr | None]:
        match annotation:
            case ast.Constant(value=str() as text):
                yield from self.members(ast.parse(text, mode="eval").body)
            case ast.Constant(value=None):
                yield None
            case ast.BinOp(left=left, op=ast.BitOr(), right=right):
                yield from self.members(left)
                yield from self.members(right)
            case ast.Subscript(value=head, slice=inner) if (
                form := UnionForm.spelled(self.names.qualified(head))
            ) is not None:
                items = inner.elts if isinstance(inner, ast.Tuple) else (inner,)
                for item in items:
                    yield from self.members(item)
                if form.admits_none:
                    yield None
            case _:
                yield annotation




@dataclass(frozen=True)
class FakeStandInModuleSite(RestatingSite):
    """Per-module compact manifest entry for test fake stand-in detection."""

    module_name: str
    is_test: bool


@dataclass(frozen=True)
class FakeStandInModuleProjection(RestatingSiteModule):
    """Compact module projection recording whether a scanned module is a test module."""

    sites: tuple[FakeStandInModuleSite, ...]


class FakeStandInProjectionFamily(RestatingSiteFamily[FakeStandInModuleProjection]):
    """Per-module compact manifest avoiding AST retention on production-only scans."""

    item_type = FakeStandInModuleProjection

    @classmethod
    def sites(cls, parsed_module: ParsedModule) -> Iterator[FakeStandInModuleSite]:
        yield FakeStandInModuleSite(
            file_path=parsed_module.file_path,
            lineno=1,
            symbol=parsed_module.module_name,
            group=parsed_module.module_name,
            detail=(),
            module_name=parsed_module.module_name,
            is_test=SiblingTestModules.repository_test(parsed_module),
        )


class FakeStandInDetector(
    CompactMultiProjectionCandidateDetector[FakeStandInCandidate],
    PrimaryEvidenceLineActionKeysMixin,
    FindingRecipeSynthesizer,
    TestContractInheritanceConcept,
):
    """A fake object standing in for a production object in a test."""

    supports_focused_report_scope = True
    module_projection_families = (
        FakeStandInProjectionFamily,
        CompactModuleClassProjectionFamily,
    )
    compact_shared_group_context_builder = staticmethod(
        CompactClassFamilyIndex.from_projection_groups
    )

    def detect_focused_report_scope(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
        includes_path: Callable[[Path], bool],
    ) -> list[RefactorFinding]:
        del config
        target_modules = tuple(
            module for module in modules if includes_path(module.path)
        )
        if not target_modules:
            return []
        target_tests = tuple(
            module
            for module in target_modules
            if SiblingTestModules.repository_test(module)
        )
        if not target_tests:
            return []
        scope = _ProductionScope.of(modules)
        candidates = sorted(
            (
                candidate
                for module in target_tests
                for candidate in _TestModuleFakeFlow(module, scope).candidates()
            ),
            key=lambda item: (item.file_path, item.line, item.fake),
        )
        return [self._finding_for_candidate(candidate) for candidate in candidates]

    finding_spec = finding_spec_template(
        PatternId.TEST_FAKE_STAND_IN,
        "Test fake standing in for a production object",
        "A SimpleNamespace, MagicMock, or Mock is used where the code expects a "
        "production type. The test cannot reach states the production object "
        "would, and changes to the production type leave the test green on "
        "unreachable state (Corollary 4.10: passing runs cannot reveal shape).",
        "AST pattern: fake constructor call passed to, used as self for, or "
        "stored on a production function, method, or object",
        "a fake constructor in a test file passed to or used as a production object",
        (CapabilityTag.PROVENANCE,),
        (ObservationTag.PARTIAL_VIEW,),
    )

    def _candidates_from_compact_projection_groups_context(
        self,
        projections_by_family: CompactProjectionGroups,
        context: object | None,
        config: DetectorConfig,
    ) -> Sequence[FakeStandInCandidate]:
        del config
        proj_modules = FakeStandInProjectionFamily.modules_in(projections_by_family)
        all_sites = tuple(site for mod in proj_modules for site in mod.sites)
        test_sites = tuple(site for site in all_sites if site.is_test)
        if not test_sites:
            return ()
        class_index = typing.cast(
            CompactClassFamilyIndex,
            context
            or CompactClassFamilyIndex.from_projection_groups(projections_by_family),
        )
        import_aliases_by_module_name: dict[str, dict[str, str]] = {
            projection.module_name: dict(projection.import_aliases)
            for projection in CompactModuleClassProjectionFamily.modules_in(
                projections_by_family
            )
        }
        scope, module_loader = _ProductionScope.from_compact_index(
            class_index, all_sites, import_aliases_by_module_name
        )
        candidates: list[FakeStandInCandidate] = []
        try:
            for site in test_sites:
                test_module = module_loader[site.module_name]
                try:
                    candidates.extend(
                        _TestModuleFakeFlow(test_module, scope).candidates()
                    )
                finally:
                    test_module.release_transient_ast_caches()
        finally:
            module_loader.release_all()
        return tuple(
            sorted(
                candidates,
                key=lambda item: (item.file_path, item.line, item.fake),
            )
        )

    def _candidate_items(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
    ) -> Sequence[FakeStandInCandidate]:
        del config
        scope = _ProductionScope.of(modules)
        candidates = tuple(
            candidate
            for module in modules
            if module.module_name not in scope.modules_by_name
            for candidate in _TestModuleFakeFlow(module, scope).candidates()
        )
        return tuple(
            sorted(candidates, key=lambda item: (item.file_path, item.line, item.fake))
        )

    def _finding_for_candidate(
        self, candidate: FakeStandInCandidate
    ) -> RefactorFinding:
        first = candidate.uses[0]
        extra = (
            f" (+{len(candidate.uses) - 1} more site(s))" if len(candidate.uses) > 1 else ""
        )
        return self.build_finding(
            f"`{candidate.fake}` in `{candidate.symbol}` stands in for a production "
            f"object: {first.role}{extra}; build the production object instead.",
            (
                SourceLocation(candidate.file_path, candidate.line, candidate.symbol),
                *(
                    SourceLocation(candidate.file_path, use.line, use.role)
                    for use in candidate.uses[:5]
                ),
            ),
        )

    def evaluate_recipe_for_finding(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext | None = None,
    ) -> FindingRecipeEvaluation:
        if context is None:
            return self.rejected_evaluation(
                "fake stand-in synthesis requires a source selector context",
                (NeededInput.PROOF,),
            )
        evidence = finding.primary_evidence
        if evidence is None:
            return self.rejected_evaluation(
                "fake stand-in finding has no primary source evidence",
                (NeededInput.PROOF,),
            )
        scope = context.retained_operation_derivation(
            ("fake_stand_in_scope",),
            lambda: _ProductionScope.of(
                ParsedModuleSet.of(
                    context.parsed_module_for_source_path(path)
                    for path in sorted(context.source_file_paths)
                )
            ),
        )
        flow = context.retained_operation_derivation(
            ("fake_stand_in_flow", evidence.file_path),
            lambda: _TestModuleFakeFlow(
                context.parsed_module_for_source_path(evidence.file_path),
                scope,
            ),
        )
        match = flow.contract_inheritance_matches.get(
            (evidence.line, evidence.subject_symbol)
        )
        if match is None:
            return self.rejected_evaluation(
                "test stand-in does not satisfy a stateless production ABC contract; "
                "build the production object or declare a conforming subclass in source",
                (NeededInput.SOURCE_CHANGE,),
            )
        target = next(
            (
                digest
                for digest in context.source_index.target_by_id.values()
                if digest.node_kind is AstTargetNodeKind.CLASS
                and digest.file_path == match.test_class_file_path
                and digest.line == match.test_class_line
                and digest.name == match.test_class_name
            ),
            None,
        )
        if target is None:
            return self.rejected_evaluation(
                f"could not index test class `{match.test_class_name}` at "
                f"{match.test_class_file_path}:{match.test_class_line}",
                (NeededInput.PROOF,),
            )
        operation = InheritDeclaredContractOperation(
            target=SourceRewriteTarget(target_id=target.target_id),
            contract_file_path=match.contract_file_path,
            contract_name=match.contract_name,
            rationale="",
        )
        try:
            operation.source_edits(context)
        except ValueError as refusal:
            return self.stopped_evaluation(refusal)
        return self.executable_evaluation(
            RefactorRecipe(
                recipe_id=f"{finding.stable_id}-inherit-declared-contract",
                reason=(
                    f"Inherit stateless production contract `{match.contract_name}` "
                    f"on `{match.test_class_name}`."
                ),
            ).with_operation(operation)
        )


__all__ = (
    "FakeStandInCandidate",
    "FakeStandInDetector",
    "FakeUse",
)
