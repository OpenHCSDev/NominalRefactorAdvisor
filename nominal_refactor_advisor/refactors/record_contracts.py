"""Value consumers a representation-changing class conversion must preserve.

Constructor agreement does not establish serialized layout or nominal identity.
Project value observations once, then join their declared classes to each plan.
"""
from __future__ import annotations
from nominal_refactor_advisor.class_families.declarative import declare_record

import ast
import builtins
from abc import ABC, abstractmethod
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, astuple, dataclass, fields
from inspect import signature

from nominal_refactor_advisor.ast_field_decoders import optional_values
from nominal_refactor_advisor.ast_projection import ExpressionReference
from nominal_refactor_advisor.ast_tools import (
    AstFreeCollectedFamily,
    ParsedModule,
    ParsedModuleSet,
    collect_family_items,
)
from nominal_refactor_advisor.class_identity_observations import NameBindings
from nominal_refactor_advisor.class_index import module_import_aliases, native_identity
from nominal_refactor_advisor.declared_receivers import (
    DeclaredReceiverTyping,
    ReceiverPath,
    ReceiverPathBuilder,
)
from nominal_refactor_advisor.lexical_bindings import LEXICAL_SCOPE_BINDING_AUTHORITY
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.scan_cache import ScanCache

_SCHEMA_FUNCTIONS = frozenset(
    native_identity(function) for function in (asdict, astuple, fields, vars, repr, type)
)
_SCHEMA_ATTRIBUTES = frozenset(
    {"__dict__", "__class__", "__dataclass_fields__", "__dataclass_params__", "__match_args__", "__slots__"}
)
_DATACLASS_DEFAULTS = {
    name: parameter.default for name, parameter in signature(dataclass).parameters.items()
}


@dataclass(frozen=True)
class RecordContractObservation(ABC):
    file_path: str
    line: int
    values: tuple[ReceiverPath, ...]

    def carried_symbols(self, typing: DeclaredReceiverTyping) -> frozenset[str]:
        return frozenset(
            symbol
            for value in self.values
            for path in value.carried_paths()
            for symbol in path.declared(typing).carried_class_symbols()
        )

    def constructor_symbols(self, typing: DeclaredReceiverTyping) -> tuple[str, ...]:
        return ()

    def unprojected_symbols(self, typing: DeclaredReceiverTyping) -> frozenset[str]:
        """An unknown collection read cannot erase its known input components."""
        return frozenset(
            symbol
            for value in self.values
            for branch in value.branch_paths_with()
            if not branch.declared(typing).declared_items()
            for component in branch.root.carried_parts()
            for path in component.carried_paths()
            for symbol in path.declared(typing).carried_class_symbols()
        )

    @abstractmethod
    def require_boundary_preserved(self, typing: DeclaredReceiverTyping) -> None: ...


RecordCallable = declare_record('RecordCallable', [('path', 'ReceiverPath')], namespace={'qualified_native': lambda self, typing: ''})


@dataclass(frozen=True)
class ImportedRecordCallable(RecordCallable):
    def qualified_native(self, typing: DeclaredReceiverTyping) -> str:
        return self.path.qualified_reference(typing)


@dataclass(frozen=True)
class RecordCallObservation(RecordContractObservation):
    callee: RecordCallable

    def constructor_symbols(self, typing: DeclaredReceiverTyping) -> tuple[str, ...]:
        return self.callee.path.declared(typing).class_symbols()

    def require_boundary_preserved(self, typing: DeclaredReceiverTyping) -> None:
        qualified = self.callee.qualified_native(typing)
        # The class-reference rewriter separately proves and rewrites these tests.
        if qualified == native_identity(isinstance):
            return
        if qualified in _SCHEMA_FUNCTIONS:
            raise NeedsInput(
                f"`{self.file_path}:{self.line}` observes the original record through "
                f"`{qualified}`; changing its representation alters layout or nominal identity.",
                NeededInput.SOURCE_CHANGE,
            )
        raise NeedsInput(
            f"`{self.file_path}:{self.line}` hands an affected record to a callable; "
            "constructor agreement does not prove its wire or identity observations "
            "unchanged. Supply the complete value-consumer proof.",
            NeededInput.PROOF,
        )


@dataclass(frozen=True)
class RecordEscapeObservation(RecordContractObservation):
    boundary: str

    def require_boundary_preserved(self, typing: DeclaredReceiverTyping) -> None:
        raise NeedsInput(
            f"`{self.file_path}:{self.line}` exposes an affected record through "
            f"{self.boundary}; supply the complete wire and identity consumer proof "
            "before replacing its nominal variants with a tagged owner.",
            NeededInput.PROOF,
        )


@dataclass(frozen=True)
class RecordLayoutObservation(RecordContractObservation):
    attribute: str

    def require_boundary_preserved(self, typing: DeclaredReceiverTyping) -> None:
        raise NeedsInput(
            f"`{self.file_path}:{self.line}` reads record protocol `{self.attribute}`; "
            "a generated tag changes the original record contract.",
            NeededInput.SOURCE_CHANGE,
        )


@dataclass(frozen=True)
class RecordDecoratorObservation(RecordContractObservation):
    class_symbol: str
    callee: RecordCallable
    positional_count: int
    changed_options: tuple[str, ...]
    unprojected_options: tuple[str, ...]

    def carried_symbols(self, typing: DeclaredReceiverTyping) -> frozenset[str]:
        return frozenset({self.class_symbol})

    def require_boundary_preserved(self, typing: DeclaredReceiverTyping) -> None:
        if self.callee.qualified_native(typing) != native_identity(dataclass):
            raise NeedsInput(
                f"`{self.file_path}:{self.line}` has an uncaptured class decorator; "
                "its constructor and record protocols must be preserved before tagging.",
                NeededInput.PROOF,
            )
        if self.callee.path.reference_name() != dataclass.__name__ or self.positional_count:
            raise NeedsInput(
                f"`{self.file_path}:{self.line}` needs normalized dataclass "
                "constructor/decorator binding before tagging.", NeededInput.PROOF,
            )
        if self.changed_options:
            raise NeedsInput(
                f"The owner renderer drops dataclass options {self.changed_options}; "
                "keep the variants until those declared protocols are preserved.",
                NeededInput.SOURCE_CHANGE,
            )
        if self.unprojected_options:
            raise NeedsInput(
                f"Dataclass options {self.unprojected_options} need their actual "
                "declared values before tagging.", NeededInput.PROOF,
            )


class RecordSyntaxCollector(ReceiverPathBuilder, ast.NodeVisitor):
    """The AST boundary; receiver/class semantics remain on their existing owners."""

    uncertain_globals: frozenset[str]

    def __init__(self, parsed: ParsedModule) -> None:
        aliases = module_import_aliases(parsed)
        module = parsed.module
        parents = parsed.syntax_index.parent_index
        if parents.root is not module:
            raise NeedsInput("Record observations need one coherent module parse.", NeededInput.PROOF)
        non_imports, imports = LEXICAL_SCOPE_BINDING_AUTHORITY.import_only_bindings(module.body)
        uncertain = frozenset(non_imports) | (frozenset(aliases) - imports.keys())
        if parsed.fact(NameBindings).starred:
            uncertain |= frozenset(aliases) | frozenset(vars(builtins))
        super().__init__(parsed.module_name, module, aliases, parents)
        self.uncertain_globals = uncertain
        self.file_path = parsed.file_path
        self.observations: list[RecordContractObservation] = []

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        for decorator in node.decorator_list:
            reference = ExpressionReference.decoded(decorator)
            changed: list[str] = []
            unprojected: list[str] = []
            for keyword in reference.keywords.entries:
                if not keyword.names or keyword.names[0] not in _DATACLASS_DEFAULTS:
                    unprojected.append(keyword.source())
                    continue
                try:
                    value = ast.literal_eval(keyword.value)
                except (ValueError, TypeError):
                    unprojected.append(keyword.source())
                    continue
                if value is not True and value is not False:
                    unprojected.append(keyword.source())
                elif keyword.names[0] != "frozen" and value != _DATACLASS_DEFAULTS[keyword.names[0]]:
                    changed.append(keyword.source())
            self.observations.append(RecordDecoratorObservation(
                self.file_path, decorator.lineno, (),
                f"{self.module_name}.{self.class_qualnames[id(node)]}",
                self.observed_callable(reference.callee.referenced),
                len(reference.arguments), tuple(changed), tuple(unprojected),
            ))
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        self.observations.append(RecordCallObservation(
            self.file_path, node.lineno,
            tuple(self.path_of(argument) for argument in (*node.args, *(kw.value for kw in node.keywords))),
            self.observed_callable(node.func),
        ))
        self.generic_visit(node)

    def observe_escape(self, node: ast.stmt | ast.expr, value: ast.expr, boundary: str) -> None:
        self.observations.append(RecordEscapeObservation(
            self.file_path, node.lineno, (self.path_of(value),), boundary,
        ))

    def visit_Return(self, node: ast.Return) -> None:
        for value in optional_values(node):
            self.observe_escape(node, value, "a returned or yielded value")
        self.generic_visit(node)

    def visit_Yield(self, node: ast.Yield) -> None:
        for value in optional_values(node):
            self.observe_escape(node, value, "a returned or yielded value")
        self.generic_visit(node)

    def visit_YieldFrom(self, node: ast.YieldFrom) -> None:
        self.observe_escape(node, node.value, "a returned or yielded value")
        self.generic_visit(node)

    def visit_FormattedValue(self, node: ast.FormattedValue) -> None:
        self.observe_escape(node, node.value, "a formatted string")
        self.generic_visit(node)

    def observe_binding(self, node: ast.stmt | ast.expr, targets: Sequence[ast.expr], value: ast.expr) -> None:
        if not self.assignment_targets_are_local(targets):
            self.observe_escape(node, value, "nonlocal storage")

    def visit_Assign(self, node: ast.Assign) -> None:
        self.observe_binding(node, node.targets, node.value)
        self.generic_visit(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        for value in optional_values(node):
            self.observe_binding(node, (node.target,), value)
        self.generic_visit(node)

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        self.observe_binding(node, (node.target,), node.value)
        self.generic_visit(node)

    def visit_NamedExpr(self, node: ast.NamedExpr) -> None:
        self.observe_binding(node, (node.target,), node.value)
        self.generic_visit(node)

    def visit_For(self, node: ast.For) -> None:
        self.observe_binding(node, (node.target,), node.iter)
        self.generic_visit(node)

    def visit_AsyncFor(self, node: ast.AsyncFor) -> None:
        self.observe_binding(node, (node.target,), node.iter)
        self.generic_visit(node)

    def visit_Lambda(self, node: ast.Lambda) -> None:
        self.observe_escape(node, node.body, "a returned or yielded value")
        self.generic_visit(node)

    def visit_Match(self, node: ast.Match) -> None:
        self.observe_escape(node, node.subject, "pattern matching")
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr in _SCHEMA_ATTRIBUTES:
            self.observations.append(RecordLayoutObservation(
                self.file_path, node.lineno, (self.path_of(node.value),), node.attr,
            ))
        self.generic_visit(node)

    def observed_callable(self, expression: ast.expr) -> RecordCallable:
        path = self.path_of(expression)
        if path.reference_visible_from(self.module_name, self.uncertain_globals):
            return ImportedRecordCallable(path)
        return RecordCallable(path)


class RecordContractObservationFamily(AstFreeCollectedFamily[RecordContractObservation]):
    item_type = RecordContractObservation

    @classmethod
    def collect(cls, parsed_module: ParsedModule) -> list[RecordContractObservation]:
        collector = RecordSyntaxCollector(parsed_module)
        collector.visit(collector.module)
        return collector.observations


@dataclass(frozen=True)
class RecordContractIndex:
    """One snapshot's typed observer edges, not a rescan for every candidate."""

    typing: DeclaredReceiverTyping
    by_class: Mapping[str, tuple[RecordContractObservation, ...]]
    constructors_by_class: Mapping[str, tuple[RecordContractObservation, ...]]

    @classmethod
    @ScanCache.cached
    def from_modules(cls, modules: ParsedModuleSet) -> RecordContractIndex:
        typing = DeclaredReceiverTyping.from_modules(modules).scanned_instance_typing(
            allowed_stub_roots=frozenset({"builtins"})
        )
        by_class: dict[str, list[RecordContractObservation]] = defaultdict(list)
        constructors: dict[str, list[RecordContractObservation]] = defaultdict(list)
        for module in modules:
            for observation in collect_family_items(module, RecordContractObservationFamily):
                for symbol in observation.constructor_symbols(typing):
                    constructors[symbol].append(observation)
                known = observation.carried_symbols(typing)
                for symbol in known:
                    by_class[symbol].append(observation)
                uncertain = observation.unprojected_symbols(typing) - known
                if uncertain:
                    incomplete = RecordEscapeObservation(
                        observation.file_path, observation.line, (),
                        "an unprojected collection read",
                    )
                    for symbol in uncertain:
                        by_class[symbol].append(incomplete)
        return cls(
            typing,
            {symbol: tuple(items) for symbol, items in by_class.items()},
            {symbol: tuple(items) for symbol, items in constructors.items()},
        )

    def require_base_constructor_preserved(self, symbol: str) -> None:
        for site in self.constructors_by_class.get(symbol, ()):
            raise NeedsInput(
                f"`{site.file_path}:{site.line}` calls the existing base constructor; "
                "a required tag changes that public signature. Keep the base or "
                "supply the complete constructor mapping proof.", NeededInput.PROOF,
            )

    def require_consumers_preserved(self, changed_symbols: frozenset[str]) -> None:
        for symbol in sorted(changed_symbols):
            for observation in self.by_class.get(symbol, ()):
                observation.require_boundary_preserved(self.typing)
