"""Detector for bare-literal call-site overrides of owner class default constants."""

from __future__ import annotations

import ast
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
import re

from nominal_refactor_advisor.ast_tools import (
    CollectedFamily,
    CollectedFamilyCacheContext,
    ParsedModule,
    ParsedModuleSet,
    collect_family_items,
)
from nominal_refactor_advisor.class_index import (
    CompactClassFamilyIndex,
    CompactClassReferenceResolver,
    CompactModuleClassHeader,
    CompactModuleClassProjectionFamily,
)
from nominal_refactor_advisor.detectors._base import (
    CompactClassIndexMultiProjectionDetector,
    CompactProjectionGroups,
    DetectorConfig,
    FocusedCompactScopeContext,
    IssueDetector,
    finding_spec_template,
)
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.observation_shapes import RestatingSite
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.refactors.owner_default_literal_override import (
    OwnerDefaultConstant,
    OwnerDefaultLiteralOverrideSite,
    _decode_scalar_literal,
    _extract_class_owner_defaults,
    _is_test_path,
    _reference_parts,
)
from nominal_refactor_advisor.restated_fact_observations import (
    RestatingSiteFamily,
    RestatingSiteModule,
)
from nominal_refactor_advisor.source_location import SourceLocation
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag
from nominal_refactor_advisor.codemod_authority_claims import AstTargetAuthorityClaim
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.refactors.owner_default_literal_override import DropRedundantOwnerDefaultArgOperation
from nominal_refactor_advisor.codemod_runtime import FindingRecipeActionKey
from nominal_refactor_advisor.codemod_runtime import FindingRecipeEvaluation
from nominal_refactor_advisor.refactors.finding_recipes import FindingRecipeSynthesizer
from nominal_refactor_advisor.needed_input import NeededInput
from nominal_refactor_advisor.refactors.owner_default_literal_override import OwnerDefaultCallSiteSpec
from nominal_refactor_advisor.refactor_concepts import OwnerDefaultLiteralOverrideConcept
from nominal_refactor_advisor.codemod_runtime import RefactorRecipe
from nominal_refactor_advisor.codemod_selection_context import ResolvedClassTarget
from nominal_refactor_advisor.semantic_descent import SemanticAuthorityKind
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget


@dataclass(frozen=True)
class CompactLiteralKwargCall(RestatingSite):
    """One call expression passing at least one bare scalar literal keyword argument."""

    enclosing_classes: tuple[str, ...]
    col_offset: int
    func_parts: tuple[str, ...]
    literal_kwargs: tuple[tuple[str, int | float | bool, str], ...]


@dataclass(frozen=True)
class OwnerDefaultProjectionSite(RestatingSite):
    """Per-module compact payload carrying declared owner defaults and scalar-kwarg calls."""

    module_name: str
    owner_defaults: tuple[OwnerDefaultConstant, ...]
    literal_calls: tuple[CompactLiteralKwargCall, ...]


@dataclass(frozen=True)
class OwnerDefaultProjectionModule(RestatingSiteModule):
    """Compact module projection for owner default constant override analysis."""

    sites: tuple[OwnerDefaultProjectionSite, ...]


class _OwnerDefaultCollector(ast.NodeVisitor):
    """Collect owner default constants and scalar-kwarg calls without type-switching AST nodes."""

    def __init__(self, module: ParsedModule) -> None:
        self._module = module
        self._class_prefix: list[str] = []
        self._scope_parts: list[str] = []
        self._enclosing_classes: list[str] = []
        self.owner_defaults: list[OwnerDefaultConstant] = []
        self.literal_calls: list[CompactLiteralKwargCall] = []

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._class_prefix.append(node.name)
        qualname = ".".join(self._class_prefix)
        symbol = f"{self._module.module_name}.{qualname}"
        if not self._scope_parts or len(self._scope_parts) == len(self._class_prefix) - 1:
            extracted = _extract_class_owner_defaults(
                node,
                owner_symbol=symbol,
                owner_qualname=qualname,
                owner_file_path=self._module.file_path,
            )
            self.owner_defaults.extend(extracted.values())
        self._scope_parts.append(node.name)
        scope_symbol = f"{self._module.module_name}.{'.'.join(self._scope_parts)}"
        self._enclosing_classes.append(scope_symbol)
        for child in node.body:
            self.visit(child)
        self._enclosing_classes.pop()
        self._scope_parts.pop()
        self._class_prefix.pop()

    def _visit_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        self._scope_parts.append(node.name)
        for child in node.body:
            self.visit(child)
        self._scope_parts.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_function(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_function(node)

    def visit_Call(self, node: ast.Call) -> None:
        parts = _reference_parts(node.func)
        if parts and node.keywords:
            decoded_kwargs: list[tuple[str, int | float | bool, str]] = []
            for kw in node.keywords:
                if not kw.arg:
                    continue
                decoded = _decode_scalar_literal(kw.value)
                if decoded:
                    decoded_kwargs.append((kw.arg, decoded[0], decoded[1]))
            if decoded_kwargs:
                caller_label = ".".join(self._scope_parts) or "<module>"
                self.literal_calls.append(
                    CompactLiteralKwargCall(
                        file_path=self._module.file_path,
                        lineno=node.lineno,
                        symbol=caller_label,
                        group=caller_label,
                        detail=parts,
                        enclosing_classes=tuple(self._enclosing_classes),
                        col_offset=node.col_offset,
                        func_parts=parts,
                        literal_kwargs=tuple(decoded_kwargs),
                    )
                )
        self.generic_visit(node)


def _collect_owner_default_projection(
    module: ParsedModule,
) -> Iterator[OwnerDefaultProjectionSite]:
    if _is_test_path(module.file_path):
        return
    collector = _OwnerDefaultCollector(module)
    for stmt in module.module.body:
        collector.visit(stmt)
    if collector.owner_defaults or collector.literal_calls:
        yield OwnerDefaultProjectionSite(
            file_path=module.file_path,
            lineno=1,
            symbol=module.module_name,
            group=module.module_name,
            detail=(),
            module_name=module.module_name,
            owner_defaults=tuple(collector.owner_defaults),
            literal_calls=tuple(collector.literal_calls),
        )


class OwnerDefaultLiteralOverrideProjectionFamily(
    RestatingSiteFamily[OwnerDefaultProjectionModule]
):
    """Per-module compact projection for owner-default literal overrides."""

    item_type = OwnerDefaultProjectionModule
    focused_report_local_only = False

    @classmethod
    def sites(cls, parsed_module: ParsedModule) -> Iterator[OwnerDefaultProjectionSite]:
        yield from _collect_owner_default_projection(parsed_module)


class OwnerDefaultLiteralOverrideDetector(
    CompactClassIndexMultiProjectionDetector,
    IssueDetector,
    FindingRecipeSynthesizer,
    OwnerDefaultLiteralOverrideConcept,
):
    """Detect consumer constructor calls passing bare scalar literals for owner-defaulted kwargs."""

    module_projection_families = (
        OwnerDefaultLiteralOverrideProjectionFamily,
        CompactModuleClassProjectionFamily,
    )
    supports_focused_report_scope = True

    @classmethod
    def focused_context_modules_by_family(
        cls,
        scope_context: FocusedCompactScopeContext,
    ) -> dict[type[CollectedFamily], frozenset[str] | None]:
        local_projs = [
            item
            for item in scope_context.target_items_by_family.get(
                OwnerDefaultLiteralOverrideProjectionFamily, ()
            )
            if not any(
                _is_test_path(proj.file_path)
                for proj in item.sites  # type: ignore[attr-defined]
            )
        ]
        local_calls = [
            (proj.module_name, call)
            for item in local_projs
            for proj in item.sites  # type: ignore[attr-defined]
            for call in proj.literal_calls
        ]
        local_owner_names = frozenset(
            default.owner_qualname.rsplit(".", 1)[-1]
            for item in local_projs
            for proj in item.sites  # type: ignore[attr-defined]
            for default in proj.owner_defaults
        )
        if not local_calls and not local_owner_names:
            return {}
        class_index = scope_context.class_index
        class_resolver = CompactClassReferenceResolver.from_index(
            scope_context.class_projections, class_index
        )
        needed_mods: set[str] = set(scope_context.target_module_names)
        for mod_name, call in local_calls:
            resolved = class_resolver.symbol_for(
                module_name=mod_name,
                reference_parts=call.func_parts,
            )
            if not resolved or resolved in call.enclosing_classes:
                continue
            indexed = class_index.classes_by_symbol.get(resolved)
            if indexed is not None:
                needed_mods.add(indexed.module_name)
        if local_owner_names:
            for mod_name, src in scope_context.sources_by_mod.items():
                if mod_name in needed_mods:
                    continue
                file_path = scope_context.file_path_by_mod.get(mod_name, "")
                if file_path and _is_test_path(file_path):
                    continue
                if any(name in src for name in local_owner_names):
                    needed_mods.add(mod_name)
        return {
            OwnerDefaultLiteralOverrideProjectionFamily: frozenset(needed_mods)
        }

    def detect_focused_report_scope(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
        includes_path: Callable[[Path], bool],
    ) -> list[RefactorFinding]:
        del config
        target_modules = tuple(
            m for m in modules if includes_path(m.path) and not _is_test_path(m.file_path)
        )
        if not target_modules:
            return []
        CollectedFamilyCacheContext.preload_family_batches(
            target_modules, OwnerDefaultLiteralOverrideProjectionFamily
        )
        local_projs = [
            item
            for m in target_modules
            for item in collect_family_items(m, OwnerDefaultLiteralOverrideProjectionFamily)
        ]
        local_calls = [
            (proj.module_name, call)
            for item in local_projs
            for proj in item.sites
            for call in proj.literal_calls
        ]
        local_owner_names = frozenset(
            default.owner_qualname.rsplit(".", 1)[-1]
            for item in local_projs
            for proj in item.sites
            for default in proj.owner_defaults
        )
        if not local_calls and not local_owner_names:
            return []
        class_headers = CompactModuleClassHeader.from_modules(modules.modules)
        class_index = CompactClassFamilyIndex.from_modules(modules.modules)
        class_resolver = CompactClassReferenceResolver.from_index(
            class_headers, class_index
        )
        target_paths = frozenset(m.file_path for m in target_modules)
        callee_owner_paths: set[str] = set()
        for mod_name, call in local_calls:
            resolved = class_resolver.symbol_for(
                module_name=mod_name,
                reference_parts=call.func_parts,
            )
            if not resolved or resolved in call.enclosing_classes:
                continue
            indexed = class_index.classes_by_symbol.get(resolved)
            if indexed is not None and indexed.file_path not in target_paths:
                callee_owner_paths.add(indexed.file_path)
        owner_pattern = (
            re.compile(
                "|".join(re.escape(name) for name in sorted(local_owner_names))
            )
            if local_owner_names
            else None
        )
        extra_modules = tuple(
            m
            for m in modules
            if m.file_path not in target_paths
            and not _is_test_path(m.file_path)
            and (
                m.file_path in callee_owner_paths
                or (owner_pattern is not None and owner_pattern.search(m.source) is not None)
            )
        )
        if extra_modules:
            CollectedFamilyCacheContext.preload_family_batches(
                extra_modules, OwnerDefaultLiteralOverrideProjectionFamily
            )
        proj_modules = list(local_projs)
        for m in extra_modules:
            proj_modules.extend(
                collect_family_items(m, OwnerDefaultLiteralOverrideProjectionFamily)
            )
        defaults_by_symbol: dict[str, dict[str, OwnerDefaultConstant]] = {}
        for mod in proj_modules:
            for proj in mod.sites:
                for default in proj.owner_defaults:
                    defaults_by_symbol.setdefault(default.owner_symbol, {})[
                        default.param_name
                    ] = default
        if not defaults_by_symbol:
            return []
        return self._findings_from_defaults_and_modules(
            defaults_by_symbol, proj_modules, class_resolver
        )
    finding_spec = finding_spec_template(
        PatternId.OWNER_DEFAULT_LITERAL_OVERRIDE,
        "Call site passes bare scalar literal for owner-defaulted parameter (TIME-7)",
        "Passing a bare scalar literal for a parameter whose default is owned by an `ALL_CAPS` "
        "class constant either copies the owner default or silently overrides the owner's "
        "invariant from a consumer call site (TIME-7 / Paper1 Theorem 4.13).",
        "drop the redundant literal or declare a named constant/policy on the owning class",
        "constructor call passing a bare scalar literal for a keyword parameter bound to an owner `ALL_CAPS` class constant",
        (CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.PROVENANCE),
        (ObservationTag.METHOD_ROLE,),
    )

    def _findings_from_compact_projection_groups_context(
        self,
        projections_by_family: CompactProjectionGroups,
        context: object | None,
        config: DetectorConfig,
    ) -> list[RefactorFinding]:
        del config
        class_projections = CompactModuleClassProjectionFamily.modules_in(
            projections_by_family
        )
        class_index = CompactClassFamilyIndex.require(context)
        class_resolver = CompactClassReferenceResolver.from_index(
            class_projections, class_index
        )
        proj_modules = OwnerDefaultLiteralOverrideProjectionFamily.modules_in(
            projections_by_family
        )

        defaults_by_symbol: dict[str, dict[str, OwnerDefaultConstant]] = {}
        for mod in proj_modules:
            for proj in mod.sites:
                for default in proj.owner_defaults:
                    defaults_by_symbol.setdefault(default.owner_symbol, {})[
                        default.param_name
                    ] = default

        if not defaults_by_symbol:
            return []
        return self._findings_from_defaults_and_modules(
            defaults_by_symbol, proj_modules, class_resolver
        )

    def _findings_from_defaults_and_modules(
        self,
        defaults_by_symbol: dict[str, dict[str, OwnerDefaultConstant]],
        proj_modules: Sequence[OwnerDefaultProjectionModule],
        class_resolver: CompactClassReferenceResolver,
    ) -> list[RefactorFinding]:
        sites: list[OwnerDefaultLiteralOverrideSite] = []
        for mod in proj_modules:
            for proj in mod.sites:
                for call in proj.literal_calls:
                    resolved = class_resolver.symbol_for(
                        module_name=proj.module_name,
                        reference_parts=call.func_parts,
                    )
                    if not resolved or resolved in call.enclosing_classes:
                        continue
                    owner_defaults = defaults_by_symbol.get(resolved)
                    if not owner_defaults:
                        continue
                    for kw_arg, arg_value, arg_repr in call.literal_kwargs:
                        owner_default = owner_defaults.get(kw_arg)
                        if not owner_default:
                            continue
                        sites.append(
                            OwnerDefaultLiteralOverrideSite(
                                call_file_path=call.file_path,
                                caller_symbol=call.symbol,
                                call_line=call.lineno,
                                call_col=call.col_offset,
                                owner_default=owner_default,
                                arg_value=arg_value,
                                arg_repr=arg_repr,
                            )
                        )

        findings: list[RefactorFinding] = []
        for site in sites:
            owner = site.owner_default
            if site.matches_owner_default:
                message = (
                    f"`{site.caller_symbol}` passes redundant `{owner.param_name}={site.arg_repr}` "
                    f"duplicating `{owner.owner_qualname}.{owner.constant_name} = {owner.literal_repr}` "
                    f"(TIME-7); drop the argument so the caller inherits the owner's default."
                )
            else:
                message = (
                    f"`{site.caller_symbol}` passes bare literal `{owner.param_name}={site.arg_repr}` "
                    f"silently overriding `{owner.owner_qualname}.{owner.constant_name} = {owner.literal_repr}` "
                    f"(TIME-7 / Paper1 Thm 4.13); inherit the owner's default or declare a named constant/policy on `{owner.owner_qualname}`."
                )
            findings.append(
                self.build_finding(
                    message,
                    (
                        SourceLocation(
                            site.call_file_path,
                            site.call_line,
                            f"{site.caller_symbol}:{owner.param_name}",
                        ),
                        SourceLocation(
                            owner.owner_file_path,
                            owner.constant_line,
                            f"{owner.owner_qualname}.{owner.constant_name}",
                        ),
                    ),
                )
            )
        return findings

    def action_keys_for_finding(
        self,
        finding: RefactorFinding,
    ) -> tuple[FindingRecipeActionKey, ...]:
        if not finding.evidence:
            return ()
        call_loc = finding.evidence[0]
        return FindingRecipeActionKey.from_finding_file_subjects(
            finding,
            ((call_loc.file_path, f"{call_loc.symbol}@{call_loc.line}"),),
        )

    def evaluate_recipe_for_finding(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext | None = None,
    ) -> FindingRecipeEvaluation:
        if context is None or len(finding.evidence) < 2:
            return self.rejected_evaluation(
                "owner default override synthesis requires call-site and owner-constant evidence",
                (NeededInput.PROOF,),
            )
        call_loc = finding.evidence[0]
        owner_loc = finding.evidence[1]
        if ":" not in call_loc.symbol or "." not in owner_loc.symbol:
            return self.rejected_evaluation(
                "owner default override evidence must name `caller:param` and `Owner.CONSTANT`",
                (NeededInput.PROOF,),
            )
        _, param_name = call_loc.symbol.rsplit(":", 1)
        owner_qualname, constant_name = owner_loc.symbol.rsplit(".", 1)

        snapshot = context.execution_snapshot()
        try:
            call_paths = context.resolve_source_paths((call_loc.file_path,))
            owner_paths = context.resolve_source_paths((owner_loc.file_path,))
        except ValueError:
            return self.rejected_evaluation(
                "call-site or owner source path could not be resolved",
                (NeededInput.PROOF,),
            )
        if len(call_paths) != 1 or len(owner_paths) != 1:
            return self.rejected_evaluation(
                "call-site or owner source path did not resolve uniquely",
                (NeededInput.PROOF,),
            )

        owner_target = SourceRewriteTarget.for_symbol(
            next(iter(owner_paths)),
            owner_qualname,
        )
        operation = DropRedundantOwnerDefaultArgOperation(
            target=owner_target,
            site=OwnerDefaultCallSiteSpec(
                file_path=next(iter(call_paths)),
                line=call_loc.line,
                param_name=param_name,
                constant_name=constant_name,
            ),
        )
        try:
            resolved_owner = ResolvedClassTarget.from_rewrite_target(snapshot, owner_target)
            recipe = (
                RefactorRecipe(
                    recipe_id=f"{finding.stable_id}-{operation.operation_key()}",
                    reason=(
                        f"Drop redundant `{param_name}` literal duplicating "
                        f"`{owner_qualname}.{constant_name}`."
                    ),
                )
                .with_authority_claim(
                    AstTargetAuthorityClaim.from_target(
                        resolved_owner,
                        authority_kind=SemanticAuthorityKind.CLASS_FAMILY,
                    )
                )
                .with_proved_operation(operation, snapshot)
            )
        except ValueError as error:
            return self.stopped_evaluation(error)
        return self.executable_evaluation(recipe)


__all__ = (
    "CompactLiteralKwargCall",
    "OwnerDefaultLiteralOverrideDetector",
    "OwnerDefaultLiteralOverrideProjectionFamily",
    "OwnerDefaultProjectionModule",
    "OwnerDefaultProjectionSite",
)
