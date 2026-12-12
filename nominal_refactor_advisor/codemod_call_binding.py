"""Reprove changed callable interfaces against the final native invocation family."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from functools import cached_property
from types import MappingProxyType

from nominal_refactor_advisor.ast_tools import ParsedModule
from nominal_refactor_advisor.codemod_preflight import CodemodOperationPreflightReport
from nominal_refactor_advisor.codemod_semantics import CodemodPreflightStatus
from nominal_refactor_advisor.json_reports import DataclassJsonReport
from nominal_refactor_advisor.needed_input import NeededInput
from nominal_refactor_advisor.native_compilation import NativeFunctionExecution
from nominal_refactor_advisor.product_flow import CompactFunctionDeclaration
from nominal_refactor_advisor.product_flow_authority import (
    PLAIN_CALLABLE_SIGNATURE_AUTHORITY,
    CallableSignatureAuthority,
    CompactFunctionCallIdentity,
    ProductFlowRepository,
    SourceProductFlowRepository,
)


@dataclass(frozen=True)
class ChangedSourceSignature:
    symbol: str
    before: tuple[CompactFunctionDeclaration, ...]
    after: tuple[CompactFunctionDeclaration, ...]

    @property
    def unchanged(self) -> bool:
        return len(self.before) == len(self.after) and all(
            before.binding_kind is after.binding_kind
            and before.signature_decorator_hazard == after.signature_decorator_hazard
            and before.signature.binding_interface == after.signature.binding_interface
            for before, after in zip(self.before, self.after)
        )

    def require_unique_declarations(self) -> None:
        if len(self.before) != 1 or len(self.after) != 1:
            raise ValueError(
                f"Changed signature {self.symbol} needs unique declaration ownership"
            )


@dataclass(frozen=True)
class PreservedAnnotationSignatures(CallableSignatureAuthority):
    """Required annotation names licensed by paired original native headers."""

    changes: tuple[ChangedSourceSignature, ...]
    before_modules: tuple[ParsedModule, ...]
    after_modules: tuple[ParsedModule, ...]

    @cached_property
    def names(self) -> Mapping[NativeFunctionExecution, frozenset[str]]:
        names: dict[NativeFunctionExecution, frozenset[str]] = {}
        before_modules = {module.file_path: module for module in self.before_modules}
        after_modules = {module.file_path: module for module in self.after_modules}
        for change in self.changes:
            change.require_unique_declarations()
            (before,) = change.before
            (after,) = change.after
            pairs = tuple(zip(before.signature.parameters, after.signature.parameters))
            equivalent = (
                before.binding_kind is after.binding_kind
                and len(before.signature.parameters) == len(after.signature.parameters)
                and (
                    before.return_annotation_expression
                    == after.return_annotation_expression
                )
                and all(
                    old.kind is new.kind
                    and bool(old.undefaulted_names) == bool(new.undefaulted_names)
                    and tuple(old.annotations_by_name.values())
                    == tuple(new.annotations_by_name.values())
                    for old, new in pairs
                )
            )
            for declaration, source_modules in (
                (before, before_modules), (after, after_modules)
            ):
                preserved = frozenset(
                    parameter.name
                    for parameter in declaration.call_signature.parameters
                    if equivalent
                    and parameter.annotations_by_name
                    and parameter.undefaulted_names
                    and parameter.name in declaration.call_signature.fixed_names
                )
                if preserved:
                    compilation = source_modules[
                        declaration.execution.compilation.file_path
                    ].native_compilation
                    _ = compilation.deferred_function_annotator(declaration.execution)
                names[declaration.execution] = preserved
        return MappingProxyType(names)

    def parameter_names(
        self, declaration: CompactFunctionDeclaration
    ) -> frozenset[str]:
        return (
            PLAIN_CALLABLE_SIGNATURE_AUTHORITY.parameter_names(declaration)
            | self.names[declaration.execution]
        )


@dataclass(frozen=True)
class ComposedCallBindings(DataclassJsonReport):
    changed_symbols: tuple[str, ...]
    obligation: str

    @property
    def sentence(self) -> str:
        return (
            f"Changed call interfaces {', '.join(self.changed_symbols)} need "
            f"native binding proof: {self.obligation}"
        )


@dataclass(frozen=True)
class ChangedCallBindingProof:
    before: SourceProductFlowRepository
    after: SourceProductFlowRepository
    modules: tuple[ParsedModule, ...]
    before_modules: tuple[ParsedModule, ...]

    def declarations(
        self, repository: SourceProductFlowRepository,
    ) -> dict[str, tuple[CompactFunctionDeclaration, ...]]:
        if not self.candidate_symbols:
            return {}
        grouped: dict[str, list[CompactFunctionDeclaration]] = {}
        for projection in repository.projections_for_symbol(*sorted(self.candidate_symbols)):
            for declaration in projection.function_declarations:
                if declaration.identity.symbol in self.candidate_symbols:
                    grouped.setdefault(declaration.identity.symbol, []).append(declaration)
        return {symbol: tuple(rows) for symbol, rows in grouped.items()}

    @staticmethod
    def module_sources(
        modules: tuple[ParsedModule, ...],
    ) -> dict[tuple[str, str], tuple[str, ...]]:
        """Group original source text without collapsing repeated module owners."""
        grouped: dict[tuple[str, str], list[str]] = {}
        for module in modules:
            grouped.setdefault((module.file_path, module.module_name), []).append(
                module.source
            )
        return {identity: tuple(sources) for identity, sources in grouped.items()}

    @cached_property
    def unchanged_source_modules(self) -> frozenset[tuple[str, str]]:
        before = self.module_sources(self.before_modules)
        after = self.module_sources(self.modules)
        return frozenset(
            identity for identity in before.keys() & after.keys()
            if before[identity] == after[identity]
        )

    @cached_property
    def candidate_symbols(self) -> frozenset[str]:
        """Demand headers only from changed source owners before selecting full groups."""
        return frozenset(
            declaration.identity.symbol
            for repository in (self.before, self.after)
            for module in repository.modules
            if (module.file_path, module.module_name) not in self.unchanged_source_modules
            for declaration in repository.source_projection(module).compact.function_declarations
        )

    @cached_property
    def parameter_changes(self) -> tuple[ChangedSourceSignature, ...]:
        """Parameter declarations requiring namespace proof, including positional names."""
        before = self.declarations(self.before)
        after = self.declarations(self.after)
        return tuple(
            change
            for symbol in sorted(before.keys() & after.keys())
            if not (
                change := ChangedSourceSignature(symbol, before[symbol], after[symbol])
            ).unchanged
            or any(
                old.signature != new.signature
                for old, new in zip(change.before, change.after)
            )
        )

    @cached_property
    def changes(self) -> tuple[ChangedSourceSignature, ...]:
        """Externally changed binding interfaces requiring actual invocation coverage."""
        return tuple(change for change in self.parameter_changes if not change.unchanged)

    @cached_property
    def changed_symbols(self) -> tuple[str, ...]:
        return tuple(change.symbol for change in self.changes)

    @cached_property
    def preserved_annotations(self) -> PreservedAnnotationSignatures:
        return PreservedAnnotationSignatures(
            self.parameter_changes, self.before_modules, self.modules
        )

    def require_closed(self) -> None:
        for change in self.parameter_changes:
            change.require_unique_declarations()
        modules = {module.file_path: module for module in self.modules}
        bound_source_symbols: set[str] = set()
        # A missing nominal candidate is not an exclusion proof. Every original
        # invocation must bind or name its unsupported native premise.
        for resolution in self.after.function_call_resolutions:
            context, call = resolution.context, resolution.call
            environment = self.after.native_reference_environment(modules[context.file_path])
            try:
                declarations = resolution.target_resolution.require_signature_binding(
                    environment, context, call
                )
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"{context.file_path}:{call.line}: {error}"
                ) from error
            bound_source_symbols.update(
                declaration.identity.symbol for declaration in declarations
            )
        missing = frozenset(self.changed_symbols) - bound_source_symbols
        if missing:
            raise ValueError(
                "Native invocation coverage remains open for " + ", ".join(sorted(missing))
            )
        self.require_call_family(
            self.before,
            {change.symbol: change.before for change in self.parameter_changes},
        )
        self.require_call_family(
            self.after,
            {change.symbol: change.after for change in self.parameter_changes},
        )

    def require_call_family(
        self,
        repository: ProductFlowRepository,
        declarations: Mapping[str, tuple[CompactFunctionDeclaration, ...]],
    ) -> None:
        parameters = {
            symbol: frozenset(
                parameter.name
                for declaration in members
                for parameter in declaration.call_signature.parameters
            )
            for symbol, members in declarations.items()
        }
        calls = frozenset(
            CompactFunctionCallIdentity.from_resolution(resolved)
            for resolution in repository.function_call_resolutions
            if (resolved := resolution.resolved_call) is not None
        )
        proof = repository.callable_component_authority_proof(
            parameters, calls, signature_authority=self.preserved_annotations
        )
        if not proof.is_closed:
            raise ValueError(
                "Complete callable namespace, reader and call-family coverage remains open"
            )

    def report(self) -> CodemodOperationPreflightReport | None:
        if not self.changes:
            return None
        try:
            self.require_closed()
        except (TypeError, ValueError) as error:
            detail = ComposedCallBindings(self.changed_symbols, str(error))
            return CodemodOperationPreflightReport(
                operation=type(detail).__name__,
                status=CodemodPreflightStatus.FAILED,
                message=detail.sentence,
                detail=detail,
                needs=(NeededInput.PROOF,),
            )
        return None
