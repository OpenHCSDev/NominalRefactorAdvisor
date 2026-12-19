"""Value consumers a record-to-tagged-owner conversion must preserve.

Constructor agreement does not establish serialized layout or nominal identity.
Project value observations once, then join their declared classes to each plan.
"""
from __future__ import annotations

import ast
import builtins
from abc import ABC, abstractmethod
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import asdict, astuple, dataclass, fields
from inspect import signature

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
    ReferenceRoot,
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


class DataclassOption(ABC):
    @abstractmethod
    def require_renderer_support(self) -> None: ...


@dataclass(frozen=True)
class BooleanDataclassOption(DataclassOption):
    name: str
    value: bool

    def require_renderer_support(self) -> None:
        # Frozen is copied by the renderer; the other options use stdlib defaults.
        if self.name != "frozen" and self.value != _DATACLASS_DEFAULTS[self.name]:
            raise NeedsInput(
                f"The owner renderer drops dataclass option `{self.name}={self.value}`; "
                "keep the variants until that declared protocol is preserved.",
                NeededInput.SOURCE_CHANGE,
            )


@dataclass(frozen=True)
class UnprojectedDataclassOption(DataclassOption):
    source: str

    def require_renderer_support(self) -> None:
        raise NeedsInput(
            f"Dataclass option `{self.source}` needs its actual declared value before tagging.",
            NeededInput.PROOF,
        )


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


@dataclass(frozen=True)
class RecordCallable:
    path: ReceiverPath

    def qualified_native(self, typing: DeclaredReceiverTyping) -> str:
        return ""


@dataclass(frozen=True)
class ImportedRecordCallable(RecordCallable):
    def qualified_native(self, typing: DeclaredReceiverTyping) -> str:
        if not self.path.steps:
            match self.path.root:
                case ReferenceRoot(module_name=module, parts=parts):
                    return typing.qualified(module, parts)
        return ""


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
    options: tuple[DataclassOption, ...]
    positional_count: int

    def carried_symbols(self, typing: DeclaredReceiverTyping) -> frozenset[str]:
        return frozenset({self.class_symbol})

    def require_boundary_preserved(self, typing: DeclaredReceiverTyping) -> None:
        match self.callee.path:
            case ReceiverPath(root=ReferenceRoot(parts=parts), steps=()):
                if self.callee.qualified_native(typing) == native_identity(dataclass):
                    if parts[-1] != dataclass.__name__ or self.positional_count:
                        raise NeedsInput(
                            f"`{self.file_path}:{self.line}` needs normalized dataclass "
                            "constructor/decorator binding before tagging.", NeededInput.PROOF,
                        )
                    for option in self.options:
                        option.require_renderer_support()
                    return
        raise NeedsInput(
            f"`{self.file_path}:{self.line}` has an uncaptured class decorator; "
            "its constructor and record protocols must be preserved before tagging.",
            NeededInput.PROOF,
        )


@dataclass
class RecordObservationPathBuilder(ReceiverPathBuilder):
    uncertain_globals: frozenset[str] = frozenset()

    def observed_callable(self, expression: ast.expr) -> RecordCallable:
        path = self.path_of(expression)
        match path.root:
            case ReferenceRoot(module_name=module, parts=(head, *_)) if module == self.module_name:
                if head in self.uncertain_globals:
                    return RecordCallable(path)
        return ImportedRecordCallable(path)


class RecordContractObservationFamily(AstFreeCollectedFamily[RecordContractObservation]):
    item_type = RecordContractObservation

    @classmethod
    def collect(cls, parsed_module: ParsedModule) -> list[RecordContractObservation]:
        aliases = module_import_aliases(parsed_module)
        module = parsed_module.module
        parents = parsed_module.syntax_index.parent_index
        if parents.root is not module:
            raise NeedsInput("Record observations need one coherent module parse.", NeededInput.PROOF)
        non_imports, imports = LEXICAL_SCOPE_BINDING_AUTHORITY.import_only_bindings(module.body)
        uncertain_globals = frozenset(non_imports) | (frozenset(aliases) - imports.keys())
        if parsed_module.fact(NameBindings).starred:
            uncertain_globals |= frozenset(aliases) | frozenset(vars(builtins))
        builder = RecordObservationPathBuilder(
            parsed_module.module_name, module, aliases, parents,
            uncertain_globals=uncertain_globals,
        )
        observations: list[RecordContractObservation] = []
        for node in ast.walk(module):
            match node:
                case ast.ClassDef(decorator_list=decorators):
                    for decorator in decorators:
                        options: list[DataclassOption] = []
                        callee = decorator
                        positional_count = 0
                        match decorator:
                            case ast.Call(func=callee, args=args, keywords=keywords):
                                positional_count = len(args)
                                for keyword in keywords:
                                    match keyword:
                                        case ast.keyword(arg=str() as option_name, value=ast.Constant(value=bool() as option_value)):
                                            options.append(BooleanDataclassOption(option_name, option_value))
                                        case _:
                                            options.append(UnprojectedDataclassOption(ast.unparse(keyword)))
                        observations.append(RecordDecoratorObservation(
                            parsed_module.file_path, decorator.lineno, (),
                            f"{parsed_module.module_name}.{builder.class_qualnames[id(node)]}",
                            builder.observed_callable(callee), tuple(options), positional_count,
                        ))
                case ast.Call(args=args, keywords=keywords):
                    values = tuple(
                        builder.path_of(argument)
                        for argument in (*args, *(keyword.value for keyword in keywords))
                    )
                    observations.append(RecordCallObservation(
                        parsed_module.file_path, node.lineno, values, builder.observed_callable(node.func)
                    ))
                case ast.FormattedValue(value=value):
                    observations.append(RecordEscapeObservation(
                        parsed_module.file_path, node.lineno, (builder.path_of(value),),
                        "a formatted string",
                    ))
                case ast.Return(value=value) | ast.Yield(value=value) | ast.YieldFrom(value=value) if value is not None:
                    observations.append(RecordEscapeObservation(
                        parsed_module.file_path, node.lineno, (builder.path_of(value),),
                        "a returned or yielded value",
                    ))
                case ast.Assign(targets=targets, value=value):
                    if isinstance(parents.get(node), ast.Module) or any(
                        not isinstance(target, ast.Name) for target in targets
                    ):
                        observations.append(RecordEscapeObservation(
                            parsed_module.file_path, node.lineno, (builder.path_of(value),),
                            "nonlocal storage",
                        ))
                case ast.AnnAssign(target=target, value=value) if value is not None:
                    if isinstance(parents.get(node), ast.Module) or not isinstance(target, ast.Name):
                        observations.append(RecordEscapeObservation(
                            parsed_module.file_path, node.lineno, (builder.path_of(value),),
                            "nonlocal storage",
                        ))
                case ast.Attribute(value=value, attr=attribute) if attribute in _SCHEMA_ATTRIBUTES:
                    observations.append(RecordLayoutObservation(
                        parsed_module.file_path, node.lineno, (builder.path_of(value),), attribute
                    ))
        return observations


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
