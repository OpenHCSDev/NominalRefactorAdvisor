"""Reprove changed callable interfaces against the final native invocation family."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from functools import cached_property

from nominal_refactor_advisor.ast_tools import ParsedModule
from nominal_refactor_advisor.codemod_preflight import CodemodOperationPreflightReport
from nominal_refactor_advisor.codemod_semantics import CodemodPreflightStatus
from nominal_refactor_advisor.json_reports import DataclassJsonReport
from nominal_refactor_advisor.needed_input import NeededInput
from nominal_refactor_advisor.product_flow import CompactFunctionDeclaration
from nominal_refactor_advisor.product_flow_authority import (
    CompactFunctionCallIdentity,
    ProductFlowRepository,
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
    before: ProductFlowRepository
    after: ProductFlowRepository
    modules: tuple[ParsedModule, ...]

    @staticmethod
    def declarations(
        repository: ProductFlowRepository,
    ) -> dict[str, tuple[CompactFunctionDeclaration, ...]]:
        grouped: dict[str, list[CompactFunctionDeclaration]] = {}
        for projection in repository.product_projections:
            for declaration in projection.function_declarations:
                grouped.setdefault(declaration.identity.symbol, []).append(declaration)
        return {symbol: tuple(rows) for symbol, rows in grouped.items()}

    @cached_property
    def changes(self) -> tuple[ChangedSourceSignature, ...]:
        before = self.declarations(self.before)
        after = self.declarations(self.after)
        return tuple(
            change
            for symbol in sorted(before.keys() & after.keys())
            if not (
                change := ChangedSourceSignature(symbol, before[symbol], after[symbol])
            ).unchanged
        )

    @cached_property
    def changed_symbols(self) -> tuple[str, ...]:
        return tuple(change.symbol for change in self.changes)

    def require_closed(self) -> None:
        for change in self.changes:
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
            self.before, {change.symbol: change.before for change in self.changes}
        )
        self.require_call_family(
            self.after, {change.symbol: change.after for change in self.changes}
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
        proof = repository.callable_component_authority_proof(parameters, calls)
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
