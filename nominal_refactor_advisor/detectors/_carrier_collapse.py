"""Proof-gated findings for collapsing flat fields into nominal carriers."""

from __future__ import annotations

from abc import ABC, abstractmethod
import ast
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
import re
from typing import ClassVar

from nominal_refactor_advisor.ast_tools import (
    CollectedFamily,
    CollectedFamilyCacheContext,
    ParsedModule,
    ParsedModuleSet,
    ScanCache,
    collect_family_items,
    suspend_cyclic_gc,
)
from nominal_refactor_advisor.carrier_collapse import ClosedCarrierCollapseComponent
from nominal_refactor_advisor.carrier_expansion import DeclaredCarrierExpansionBuilder
from nominal_refactor_advisor.class_index import (
    CompactClassFamilyIndex,
    CompactModuleClassHeader,
    CompactModuleClassProjectionFamily,
)
from nominal_refactor_advisor.refactors.carrier_collapse import (
    CarrierCollapseFindingRecipeSynthesizer,
    CarrierCollapseOperationABC,
    CollapseClosedParameterConveyorOperation,
    CollapseDeclaredCarrierExpansionOperation,
)
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.models import (
    ParameterThreadMetrics,
    RefactorFinding,
)
from nominal_refactor_advisor.parameter_conveyor import (
    ClosedParameterConveyorComponentBuilder,
)
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.product_flow import (
    CompactProductFlowModuleProjectionFamily,
)
from nominal_refactor_advisor.product_flow_authority import (
    CompactProductFlowRepository,
    ProductFlowRepository,
    SourceProductFlowRepository,
)
from nominal_refactor_advisor.source_location import SourceLocation
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag
from nominal_refactor_advisor.detectors._base import (
    CompactMultiProjectionCandidateDetector,
    CompactProjectionGroups,
    DetectorConfig,
    high_confidence_certified_spec,
)


_PRIVATE_CALL_OR_DEF_RE = re.compile(r"(?<![A-Za-z0-9_])_[A-Za-z0-9_]+\s*\(")
_IDENT_RE = re.compile(r"\b[A-Za-z_]\w*\b")


def _private_multi_param_names(module: ParsedModule) -> frozenset[str]:
    names: set[str] = set()
    stack: list[ast.stmt] = list(module.module.body)
    while stack:
        stmt = stack.pop()
        match stmt:
            case ast.FunctionDef(name=fn_name, args=args, body=body) | ast.AsyncFunctionDef(
                name=fn_name, args=args, body=body
            ):
                if (
                    fn_name.startswith("_")
                    and not (fn_name.startswith("__") and fn_name.endswith("__"))
                    and len(args.posonlyargs) + len(args.args) + len(args.kwonlyargs) >= 2
                ):
                    names.add(fn_name)
                stack.extend(body)
            case ast.ClassDef(body=body):
                stack.extend(body)
    return frozenset(names)


@ScanCache.cached
def _focused_product_flow_repository(
    focused_modules: tuple[ParsedModule, ...],
    all_modules: ParsedModuleSet,
) -> CompactProductFlowRepository:
    with suspend_cyclic_gc():
        CollectedFamilyCacheContext.preload_family_batches(
            focused_modules, CompactProductFlowModuleProjectionFamily
        )
        return CompactProductFlowRepository(
            product_projections=tuple(
                item
                for module in focused_modules
                for item in collect_family_items(
                    module, CompactProductFlowModuleProjectionFamily
                )
            ),
            class_projections=CompactModuleClassHeader.from_modules(all_modules.modules),
        )


@ScanCache.cached
def _header_import_bindings_by_module(
    modules: ParsedModuleSet,
) -> dict[str, tuple[frozenset[str], dict[str, frozenset[str]]]]:
    mod_names = frozenset(m.module_name for m in modules)
    headers = CompactModuleClassHeader.from_modules(modules.modules)
    result: dict[str, tuple[frozenset[str], dict[str, frozenset[str]]]] = {}
    for header in headers:
        imported_mods: set[str] = set()
        imported_names: dict[str, set[str]] = defaultdict(set)
        for _local, target in header.import_aliases:
            if target in mod_names:
                imported_mods.add(target)
                imported_names[target].add("*")
            elif "." in target:
                parent, attr = target.rsplit(".", 1)
                if parent in mod_names:
                    imported_mods.add(parent)
                    imported_names[parent].add(attr)
        for origin in header.star_import_origins:
            resolved = origin.resolved_module_name
            if resolved is not None and resolved in mod_names:
                imported_mods.add(resolved)
                imported_names[resolved].add("*")
        result[header.module_name] = (
            frozenset(imported_mods),
            {mod: frozenset(names) for mod, names in imported_names.items()},
        )
    return result


class CarrierCollapseCandidateDetector(
    CarrierCollapseFindingRecipeSynthesizer,
    CompactMultiProjectionCandidateDetector[ClosedCarrierCollapseComponent],
):
    """Share product-flow authority and finding assembly across collapse forms."""

    module_projection_families = (
        CompactProductFlowModuleProjectionFamily,
        CompactModuleClassProjectionFamily,
    )
    supports_focused_report_scope = True
    include_return_factories: ClassVar[bool] = False
    compact_shared_group_context_builder = staticmethod(
        CompactProductFlowRepository.from_projection_groups
    )

    @classmethod
    def _focused_product_flow_modules(
        cls,
        modules: ParsedModuleSet,
        includes_path: Callable[[Path], bool],
        config: DetectorConfig | None = None,
    ) -> tuple[ParsedModule, ...]:
        mod_by_name = {module.module_name: module for module in modules}
        target_modules = tuple(
            module for module in modules if includes_path(module.path)
        )
        if not target_modules:
            return ()
        target_names = frozenset(module.module_name for module in target_modules)

        # Derive exact candidate product authorities from the scan-cached class
        # family index without forcing whole-repo `CompactModuleClassProjectionFamily`.
        del config
        class_index = CompactClassFamilyIndex.from_modules(modules.modules)
        auth_names_by_mod: dict[str, set[str]] = defaultdict(set)
        for symbol, resolution in (
            class_index.product_authority_resolutions_by_symbol.items()
        ):
            authority = resolution.authority
            if authority is None or len(authority.field_names) < 2:
                continue
            indexed = class_index.classes_by_symbol.get(symbol)
            if indexed is not None:
                auth_names_by_mod[indexed.module_name].add(indexed.simple_name)

        all_auth_simple_names = frozenset(
            name for names in auth_names_by_mod.values() for name in names
        )
        factory_names_by_mod: dict[str, set[str]] = defaultdict(set)
        if cls.include_return_factories and all_auth_simple_names:
            for mod in modules:
                if "->" not in mod.source:
                    continue
                if all_auth_simple_names.isdisjoint(_IDENT_RE.findall(mod.source)):
                    continue
                has_return_hit = False
                for part in mod.source.split("->")[1:]:
                    ret_head = part.split(":", 1)[0]
                    if not all_auth_simple_names.isdisjoint(_IDENT_RE.findall(ret_head)):
                        has_return_hit = True
                        break
                if not has_return_hit:
                    continue
                for stmt in mod.module.body:
                    if (
                        isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef))
                        and stmt.returns is not None
                    ):
                        stack: list[ast.AST] = [stmt.returns]
                        matched = False
                        while stack:
                            cur = stack.pop()
                            cur_type = type(cur)
                            if cur_type is ast.Name and cur.id in all_auth_simple_names:  # type: ignore[attr-defined]
                                matched = True
                                break
                            if cur_type is ast.Attribute and cur.attr in all_auth_simple_names:  # type: ignore[attr-defined]
                                matched = True
                                break
                            if (
                                cur_type is ast.Constant
                                and isinstance(cur.value, str)  # type: ignore[attr-defined]
                                and any(
                                    tok in all_auth_simple_names
                                    for tok in _IDENT_RE.findall(cur.value)  # type: ignore[attr-defined]
                                )
                            ):
                                matched = True
                                break
                            node_dict = cur.__dict__
                            for field_name in cur_type._fields:
                                child = node_dict.get(field_name)
                                if isinstance(child, list):
                                    for item in child:
                                        if isinstance(item, ast.AST):
                                            stack.append(item)
                                elif isinstance(child, ast.AST):
                                    stack.append(child)
                        if matched:
                            factory_names_by_mod[mod.module_name].add(stmt.name)

        priv_names_by_mod: dict[str, frozenset[str]] = {
            module.module_name: _private_multi_param_names(module)
            for module in target_modules
        }
        bindings_by_mod = _header_import_bindings_by_module(modules)
        empty_bindings: tuple[frozenset[str], dict[str, frozenset[str]]] = (
            frozenset(),
            {},
        )

        def direct_import_bindings(
            module: ParsedModule,
        ) -> tuple[frozenset[str], dict[str, frozenset[str]]]:
            return bindings_by_mod.get(module.module_name, empty_bindings)

        selected_names: set[str] = set(target_names)
        for module in target_modules:
            down_mods, _down_names = direct_import_bindings(module)
            for dep in down_mods:
                if dep in selected_names:
                    continue
                if (
                    auth_names_by_mod.get(dep)
                    or factory_names_by_mod.get(dep)
                    or _private_multi_param_names(mod_by_name[dep])
                ):
                    selected_names.add(dep)

        for module in modules:
            if module.module_name in selected_names:
                continue
            imported_mods, imported_names = direct_import_bindings(module)
            touched_targets = imported_mods & target_names
            if not touched_targets:
                continue
            has_priv_syntax: bool | None = None
            hit = False
            for target_mod in touched_targets:
                t_privs = priv_names_by_mod.get(target_mod, frozenset())
                t_auths = auth_names_by_mod.get(
                    target_mod, set()
                ) | factory_names_by_mod.get(target_mod, set())
                if not t_privs and not t_auths:
                    continue
                names = imported_names.get(target_mod, frozenset())
                if "*" in names:
                    if any(sym in module.source for sym in t_privs):
                        hit = True
                        break
                    if any(sym in module.source for sym in t_auths):
                        if has_priv_syntax is None:
                            has_priv_syntax = bool(
                                _PRIVATE_CALL_OR_DEF_RE.search(module.source)
                            )
                        if has_priv_syntax:
                            hit = True
                            break
                else:
                    if names & t_privs:
                        hit = True
                        break
                    if names & t_auths:
                        if has_priv_syntax is None:
                            has_priv_syntax = bool(
                                _PRIVATE_CALL_OR_DEF_RE.search(module.source)
                            )
                        if has_priv_syntax:
                            hit = True
                            break
            if hit:
                selected_names.add(module.module_name)

        # Include any module providing a private multi-param callee, authority, or
        # authority-returning factory imported by the newly added caller modules.
        added_callers = tuple(selected_names - target_names)
        for caller_name in added_callers:
            dep_mods, dep_names = direct_import_bindings(mod_by_name[caller_name])
            for dep in dep_mods:
                if dep in selected_names:
                    continue
                dep_privs = _private_multi_param_names(mod_by_name[dep])
                dep_auths = auth_names_by_mod.get(
                    dep, set()
                ) | factory_names_by_mod.get(dep, set())
                names = dep_names.get(dep, frozenset())
                if (
                    (names & dep_privs)
                    or (
                        "*" in names
                        and any(
                            sym in mod_by_name[caller_name].source
                            for sym in dep_privs
                        )
                    )
                    or (names & dep_auths)
                    or (
                        "*" in names
                        and any(
                            sym in mod_by_name[caller_name].source
                            for sym in dep_auths
                        )
                    )
                ):
                    selected_names.add(dep)

        # Close private-participant callers for any non-target module added above.
        extra_priv_by_mod = {
            mod_name: privs
            for mod_name in selected_names - target_names
            if (privs := _private_multi_param_names(mod_by_name[mod_name]))
        }
        if extra_priv_by_mod:
            extra_mod_names = frozenset(extra_priv_by_mod)
            for module in modules:
                if module.module_name in selected_names:
                    continue
                imported_mods, imported_names = direct_import_bindings(module)
                for extra_mod in imported_mods & extra_mod_names:
                    privs = extra_priv_by_mod[extra_mod]
                    names = imported_names.get(extra_mod, frozenset())
                    if (names & privs) or (
                        "*" in names and any(sym in module.source for sym in privs)
                    ):
                        selected_names.add(module.module_name)
                        break

        return tuple(
            module for module in modules if module.module_name in selected_names
        )

    @classmethod
    def focused_prewarm_plan(
        cls,
        modules: ParsedModuleSet,
        includes_path: Callable[[Path], bool],
    ) -> tuple[ParsedModuleSet, tuple[type[CollectedFamily], ...]] | None:
        focused = cls._focused_product_flow_modules(modules, includes_path)
        if not focused:
            return None
        return (
            ParsedModuleSet.of(focused),
            (CompactProductFlowModuleProjectionFamily,),
        )

    def detect_focused_report_scope(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
        includes_path: Callable[[Path], bool],
    ) -> list[RefactorFinding]:
        focused_modules = self._focused_product_flow_modules(
            modules, includes_path, config
        )
        if not focused_modules:
            return []
        repository = _focused_product_flow_repository(focused_modules, modules)
        return [
            finding
            for component in self._proven_components(repository)
            for finding in (self._finding_for_candidate(component),)
            if any(includes_path(Path(loc.file_path)) for loc in finding.evidence)
        ]

    def _candidate_items(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
    ) -> tuple[ClosedCarrierCollapseComponent, ...]:
        del config
        return self._proven_components(
            SourceProductFlowRepository.from_modules(tuple(modules))
        )

    def _candidates_from_compact_projection_groups_context(
        self,
        projections_by_family: CompactProjectionGroups,
        context: object | None,
        config: DetectorConfig,
    ) -> tuple[ClosedCarrierCollapseComponent, ...]:
        del projections_by_family, config
        return self._proven_components(
            ProductFlowRepository.require(context)
        )

    @abstractmethod
    def _proven_components(
        self,
        repository: ProductFlowRepository,
    ) -> tuple[ClosedCarrierCollapseComponent, ...]:
        raise NotImplementedError

    def _finding_for_candidate(
        self,
        component: ClosedCarrierCollapseComponent,
    ) -> RefactorFinding:
        authority = component.authority
        authority_location = SourceLocation(
            authority.file_path,
            authority.line,
            authority.class_symbol,
        )
        participant_locations = tuple(
            SourceLocation(
                participant.context.file_path,
                participant.declaration.line,
                participant.symbol,
            )
            for participant in component.participants
        )
        call_locations = tuple(
            SourceLocation(
                edge.resolved_call.context.file_path,
                edge.resolved_call.call.line,
                edge.resolved_call.context.owner_symbol,
            )
            for edge in component.edges
        )
        return self.build_finding(
            (
                f"`{authority.class_symbol}` is flattened across "
                f"{len(component.participants)} private participant(s) and "
                f"{len(call_locations)} complete call edge(s)."
            ),
            (authority_location, *participant_locations, *call_locations),
            authority_evidence=authority_location,
            metrics=ParameterThreadMetrics(
                function_count=len(component.participants),
                shared_parameter_count=len(authority.field_names),
                shared_parameter_names=authority.field_names,
            ),
        )


class ClosedParameterConveyorDetector(CarrierCollapseCandidateDetector):
    """Expose constructor-derived call families proven safe to collapse."""

    finding_spec = high_confidence_certified_spec(
        PatternId.AUTHORITATIVE_CONTEXT,
        "Closed parameter conveyor should use its existing nominal carrier",
        "A complete private call family repeatedly transports every field of one "
        "existing product authority while the product is already constructed at "
        "its roots. The proven component can carry that authority directly without "
        "preserving parallel flat parameters.",
        "one existing nominal carrier across the complete participating call family",
        "every product field is transported injectively through one closed call component",
        (
            CapabilityTag.AUTHORITATIVE_MAPPING,
            CapabilityTag.PROVENANCE,
            CapabilityTag.NOMINAL_IDENTITY,
        ),
        (
            ObservationTag.DATAFLOW_ROOT,
            ObservationTag.KEYWORD_MAPPING,
        ),
    )

    @classmethod
    def carrier_collapse_operation(
        cls,
        target: SourceRewriteTarget,
    ) -> CarrierCollapseOperationABC:
        return CollapseClosedParameterConveyorOperation(target=target)

    def _proven_components(
        self,
        repository: ProductFlowRepository,
    ) -> tuple[ClosedCarrierCollapseComponent, ...]:
        return ClosedParameterConveyorComponentBuilder(repository).proven_components()


class DeclaredCarrierExpansionDetector(CarrierCollapseCandidateDetector):
    """Expose declaration-typed field expansions proven safe to collapse."""

    include_return_factories = True

    finding_spec = high_confidence_certified_spec(
        PatternId.AUTHORITATIVE_CONTEXT,
        "Declared carrier expansion should preserve its nominal carrier",
        "A complete private call family expands every field of one product authority "
        "from a value whose declared result type already proves that carrier. The "
        "proven component can preserve the carrier through every call instead of "
        "recreating a parallel flat parameter surface.",
        "one declared nominal carrier across the complete participating call family",
        "every carrier field is projected injectively through one closed call component",
        (
            CapabilityTag.AUTHORITATIVE_MAPPING,
            CapabilityTag.PROVENANCE,
            CapabilityTag.NOMINAL_IDENTITY,
        ),
        (
            ObservationTag.DATAFLOW_ROOT,
            ObservationTag.KEYWORD_MAPPING,
        ),
    )

    @classmethod
    def carrier_collapse_operation(
        cls,
        target: SourceRewriteTarget,
    ) -> CarrierCollapseOperationABC:
        return CollapseDeclaredCarrierExpansionOperation(target=target)

    def _proven_components(
        self,
        repository: ProductFlowRepository,
    ) -> tuple[ClosedCarrierCollapseComponent, ...]:
        return DeclaredCarrierExpansionBuilder(repository).proven_components()
