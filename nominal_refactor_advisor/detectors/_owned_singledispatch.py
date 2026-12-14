"""Detect `@functools.singledispatch` / `@singledispatchmethod` switching on owned classes (IMPL-3 / IMPL-4)."""

from __future__ import annotations

import ast
from collections import defaultdict
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

from nominal_refactor_advisor.ast_projection import ExpressionReference
from nominal_refactor_advisor.ast_tools import ParsedModule, ParsedModuleSet
from nominal_refactor_advisor.class_index import (
    CompactClassFamilyIndex,
    CompactClassReferenceResolver,
    CompactModuleClassHeader,
    CompactModuleClassProjectionFamily,
)
from nominal_refactor_advisor.detectors._base import (
    CompactClassRepositoryContext,
    CompactMultiProjectionCandidateDetector,
    CompactProjectionGroups,
    DetectorConfig,
    finding_spec_template,
)
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.observation_shapes import RestatingSite
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.restated_fact_observations import (
    RestatingSiteFamily,
    RestatingSiteModule,
)
from nominal_refactor_advisor.source_location import SourceLocation
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.refactors.finding_recipes import FindingEvidenceActionKeysMixin
from nominal_refactor_advisor.codemod_runtime import FindingRecipeEvaluation
from nominal_refactor_advisor.refactors.finding_recipes import FindingRecipeSynthesizer
from nominal_refactor_advisor.needed_input import NeededInput
from nominal_refactor_advisor.refactors.owned_single_dispatch import OwnedSingleDispatchProof
from nominal_refactor_advisor.refactors.owned_single_dispatch import PushOwnedSingleDispatchOperation
from nominal_refactor_advisor.codemod_runtime import RefactorRecipe
from nominal_refactor_advisor.refactor_concepts import TypeTestDispatchConcept


_DISPATCH_DECORATOR_NAMES = frozenset({"singledispatch", "singledispatchmethod"})


@dataclass(frozen=True)
class OwnedSingleDispatchSite(RestatingSite):
    """Per-module compact projection of one `@singledispatch` dispatcher and its registrations."""

    module_name: str
    dispatcher_name: str
    decorator_name: str
    registered_targets: tuple[tuple[tuple[str, ...], int], ...]


@dataclass(frozen=True)
class OwnedSingleDispatchModule(RestatingSiteModule):
    """All `@singledispatch` dispatchers collected from one module."""

    sites: tuple[OwnedSingleDispatchSite, ...]


@dataclass(frozen=True)
class OwnedSingleDispatchCandidate:
    """One `@singledispatch` / `@singledispatchmethod` dispatcher registering owned classes."""

    file_path: str
    line: int
    dispatcher_name: str
    decorator_name: str
    owned_target_symbols: tuple[str, ...]
    registration_lines: tuple[int, ...]


def _decorator_simple_name(decorator: ast.expr) -> str | None:
    if isinstance(decorator, ast.Name):
        return decorator.id
    if isinstance(decorator, ast.Attribute):
        return decorator.attr
    return None


def _extract_registered_type_chains(expr: ast.expr) -> tuple[tuple[str, ...], ...]:
    """Unwrap `T`, `A | B`, `typing.Union[A, B]`, or `(A, B)` type targets to attribute chains."""

    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.BitOr):
        return (
            *_extract_registered_type_chains(expr.left),
            *_extract_registered_type_chains(expr.right),
        )
    if isinstance(expr, ast.Tuple):
        out: list[tuple[str, ...]] = []
        for elt in expr.elts:
            out.extend(_extract_registered_type_chains(elt))
        return tuple(out)
    if (
        isinstance(expr, ast.Subscript)
        and _decorator_simple_name(expr.value) == "Union"
    ):
        return _extract_registered_type_chains(expr.slice)
    chain = ExpressionReference.decoded(expr).attribute_chain
    if chain:
        return (chain,)
    return ()


def _first_dispatched_parameter_annotation(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
    *,
    is_method: bool,
) -> ast.expr | None:
    positional = (*node.args.posonlyargs, *node.args.args)
    index = 1 if is_method else 0
    if len(positional) <= index:
        return None
    return positional[index].annotation


def _register_call_target_and_arg(
    dec: ast.expr,
) -> tuple[str, ast.expr] | None:
    if not isinstance(dec, ast.Call) or not dec.args:
        return None
    func = dec.func
    if (
        isinstance(func, ast.Attribute)
        and func.attr == "register"
        and isinstance(func.value, ast.Name)
    ):
        return (func.value.id, dec.args[0])
    return None


def _collect_module_singledispatch_sites(
    module: ParsedModule,
) -> tuple[OwnedSingleDispatchSite, ...]:
    if "singledispatch" not in module.source:
        return ()
    dispatchers: dict[str, tuple[int, str, bool]] = {}
    registered_by_dispatcher: dict[str, list[tuple[tuple[str, ...], int]]] = defaultdict(
        list
    )

    def _visit_block(
        statements: Sequence[ast.stmt],
        *,
        enclosing_class: str | None = None,
    ) -> None:
        for stmt in statements:
            if isinstance(stmt, ast.ClassDef):
                _visit_block(stmt.body, enclosing_class=stmt.name)
                continue
            if not isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            qualname = (
                f"{enclosing_class}.{stmt.name}"
                if enclosing_class is not None
                else stmt.name
            )
            for dec in stmt.decorator_list:
                dec_name = _decorator_simple_name(dec)
                if dec_name in _DISPATCH_DECORATOR_NAMES:
                    dispatchers[qualname] = (
                        stmt.lineno,
                        dec_name,
                        dec_name == "singledispatchmethod"
                        or enclosing_class is not None,
                    )
                    continue
                reg_call = _register_call_target_and_arg(dec)
                if reg_call is not None:
                    base_name, first_arg = reg_call
                    target_name = (
                        f"{enclosing_class}.{base_name}"
                        if enclosing_class is not None
                        and f"{enclosing_class}.{base_name}" in dispatchers
                        else base_name
                    )
                    for chain in _extract_registered_type_chains(first_arg):
                        registered_by_dispatcher[target_name].append(
                            (chain, stmt.lineno)
                        )
                elif (
                    isinstance(dec, ast.Attribute)
                    and dec.attr == "register"
                    and isinstance(dec.value, ast.Name)
                ):
                    target_name = (
                        f"{enclosing_class}.{dec.value.id}"
                        if enclosing_class is not None
                        and f"{enclosing_class}.{dec.value.id}" in dispatchers
                        else dec.value.id
                    )
                    is_method = enclosing_class is not None
                    if target_name in dispatchers:
                        is_method = dispatchers[target_name][2]
                    ann = _first_dispatched_parameter_annotation(
                        stmt, is_method=is_method
                    )
                    if ann is not None:
                        for chain in _extract_registered_type_chains(ann):
                            registered_by_dispatcher[target_name].append(
                                (chain, stmt.lineno)
                            )

    _visit_block(module.module.body)
    found: list[OwnedSingleDispatchSite] = []
    for dispatcher_name, (line, decorator_name, _is_method) in sorted(
        dispatchers.items(), key=lambda item: (item[1][0], item[0])
    ):
        regs = registered_by_dispatcher.get(dispatcher_name, ())
        if not regs:
            continue
        found.append(
            OwnedSingleDispatchSite(
                file_path=module.file_path,
                lineno=line,
                symbol=dispatcher_name,
                group=dispatcher_name,
                detail=tuple(".".join(chain) for chain, _ln in regs),
                module_name=module.module_name,
                dispatcher_name=dispatcher_name,
                decorator_name=decorator_name,
                registered_targets=tuple(regs),
            )
        )
    return tuple(found)


class OwnedSingleDispatchProjectionFamily(
    RestatingSiteFamily[OwnedSingleDispatchModule]
):
    """Per-module compact projection for `@singledispatch` dispatchers."""

    item_type = OwnedSingleDispatchModule

    @classmethod
    def sites(cls, parsed_module: ParsedModule) -> Iterator[OwnedSingleDispatchSite]:
        yield from _collect_module_singledispatch_sites(parsed_module)


class OwnedSingleDispatchDetector(
    CompactMultiProjectionCandidateDetector[OwnedSingleDispatchCandidate],
    FindingEvidenceActionKeysMixin,
    FindingRecipeSynthesizer,
    TypeTestDispatchConcept,
):
    """Detect `@singledispatch` / `@singledispatchmethod` dispatching over owned classes."""

    supports_focused_report_scope = True
    module_projection_families = (
        OwnedSingleDispatchProjectionFamily,
        CompactModuleClassProjectionFamily,
    )
    compact_shared_group_context_builder = staticmethod(
        CompactClassFamilyIndex.from_projection_groups
    )

    finding_spec = finding_spec_template(
        PatternId.OWNED_SINGLEDISPATCH,
        "Owned classes dispatched via `@singledispatch` instead of methods (IMPL-3 / IMPL-4)",
        "Registering repository-owned classes on an external `@singledispatch` function duplicates class dispatch outside the family (the same slop as an `isinstance` chain), forcing every new subclass to add a registration in another function.",
        "a default method on the family base and overrides on the registered subclasses",
        "`@singledispatch` or `@singledispatchmethod` whose `.register(...)` targets resolve to classes declared in this repository",
        (CapabilityTag.AUTHORITATIVE_DISPATCH, CapabilityTag.MRO_ORDERING),
        (ObservationTag.BRANCH_DISPATCH, ObservationTag.CLASS_FAMILY),
    )

    def detect_focused_report_scope(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
        includes_path: Callable[[Path], bool],
    ) -> list[RefactorFinding]:
        target_modules = tuple(
            module
            for module in modules
            if includes_path(module.path) and "singledispatch" in module.source
        )
        if not target_modules:
            return []
        site_modules = tuple(
            OwnedSingleDispatchModule(
                module_name=mod.module_name,
                sites=_collect_module_singledispatch_sites(mod),
            )
            for mod in target_modules
        )
        if not any(mod.sites for mod in site_modules):
            return []
        class_index = CompactClassFamilyIndex.from_modules(tuple(modules))
        headers = CompactModuleClassHeader.from_modules(target_modules)
        resolver = CompactClassReferenceResolver.from_index(headers, class_index)
        candidates = self._candidates_from_sites(
            site_modules, class_index, resolver
        )
        return [self._finding_for_candidate(candidate) for candidate in candidates]

    def _candidates_from_compact_projection_groups_context(
        self,
        projections_by_family: CompactProjectionGroups,
        context: object | None,
        config: DetectorConfig,
    ) -> Sequence[OwnedSingleDispatchCandidate]:
        del config
        site_modules = OwnedSingleDispatchProjectionFamily.modules_in(
            projections_by_family
        )
        class_projections = CompactModuleClassProjectionFamily.modules_in(
            projections_by_family
        )
        index = CompactClassFamilyIndex.require(context)
        resolver = CompactClassReferenceResolver.from_index(class_projections, index)
        return self._candidates_from_sites(site_modules, index, resolver)

    @staticmethod
    def _candidates_from_sites(
        site_modules: Sequence[OwnedSingleDispatchModule],
        index: CompactClassFamilyIndex,
        resolver: CompactClassReferenceResolver,
    ) -> tuple[OwnedSingleDispatchCandidate, ...]:
        candidates: list[OwnedSingleDispatchCandidate] = []
        for mod in site_modules:
            for site in mod.sites:
                owned_symbols: list[str] = []
                reg_lines: list[int] = []
                for chain, reg_line in site.registered_targets:
                    sym = resolver.symbol_for(
                        module_name=site.module_name,
                        reference_parts=chain,
                        allow_unique_unqualified=False,
                    )
                    if sym and sym in index.classes_by_symbol:
                        if sym not in owned_symbols:
                            owned_symbols.append(sym)
                        if reg_line not in reg_lines:
                            reg_lines.append(reg_line)
                if not owned_symbols:
                    continue
                candidates.append(
                    OwnedSingleDispatchCandidate(
                        file_path=site.file_path,
                        line=site.lineno,
                        dispatcher_name=site.dispatcher_name,
                        decorator_name=site.decorator_name,
                        owned_target_symbols=tuple(owned_symbols),
                        registration_lines=tuple(reg_lines),
                    )
                )
        return tuple(
            sorted(
                candidates,
                key=lambda item: (item.file_path, item.line, item.dispatcher_name),
            )
        )

    def _finding_for_candidate(
        self, candidate: OwnedSingleDispatchCandidate
    ) -> RefactorFinding:
        targets = ", ".join(
            f"`{sym.rsplit('.', 1)[-1]}`" for sym in candidate.owned_target_symbols[:6]
        )
        extra = (
            f" (+{len(candidate.owned_target_symbols) - 6} more)"
            if len(candidate.owned_target_symbols) > 6
            else ""
        )
        return self.build_finding(
            f"`@{candidate.decorator_name}` on `{candidate.dispatcher_name}` dispatches "
            f"externally over {len(candidate.owned_target_symbols)} owned class(es) "
            f"({targets}{extra}) (IMPL-3 / IMPL-4); move the default onto the family "
            "base and each registered arm onto its owning class.",
            (
                SourceLocation(
                    candidate.file_path,
                    candidate.line,
                    candidate.dispatcher_name,
                ),
            ),
        )

    def evaluate_recipe_for_finding(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext | None = None,
    ) -> FindingRecipeEvaluation:
        if context is None or not finding.evidence:
            return self.rejected_evaluation(
                "pushing an owned `@singledispatch` onto its class family needs source context and evidence",
                (NeededInput.SOURCE_CHANGE,),
            )
        snapshot = context.execution_snapshot()
        target = self.primary_evidence_target(finding)
        try:
            proof = OwnedSingleDispatchProof.require(snapshot, target)
        except ValueError as error:
            return self.stopped_evaluation(error)
        operation = PushOwnedSingleDispatchOperation(
            target=target,
            method_name=proof.method_name,
        )
        try:
            recipe = RefactorRecipe(
                recipe_id=f"{finding.stable_id}-{operation.operation_key()}",
                reason=proof.rationale(),
            ).with_proved_operation(operation, context)
        except ValueError as error:
            return self.stopped_evaluation(error)
        return self.executable_evaluation(recipe)


__all__ = (
    "OwnedSingleDispatchCandidate",
    "OwnedSingleDispatchDetector",
    "OwnedSingleDispatchModule",
    "OwnedSingleDispatchProjectionFamily",
    "OwnedSingleDispatchSite",
)
