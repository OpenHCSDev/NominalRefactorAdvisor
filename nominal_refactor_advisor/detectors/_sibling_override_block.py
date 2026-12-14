"""Detector for repeated chained 2-statement computation blocks across sibling method overrides."""

from __future__ import annotations

import ast
from collections import defaultdict
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

from nominal_refactor_advisor.ast_tools import (
    CollectedFamily,
    CollectedFamilyCacheContext,
    ParsedModule,
    ParsedModuleSet,
    collect_family_items,
)
from nominal_refactor_advisor.class_index import (
    CompactClassFamilyIndex,
    CompactIndexedClass,
    CompactModuleClassProjectionFamily,
)
from nominal_refactor_advisor.detectors._base import (
    CompactClassIndexMultiProjectionDetector,
    CompactProjectionGroups,
    DetectorConfig,
    FocusedCompactScopeContext,
    IssueDetector,
    ShallowMethodVisitor,
    finding_spec_template,
)
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.observation_shapes import RestatingSite
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.refactors.sibling_override_block import (
    SiblingBlockOccurrenceSpec,
    SiblingOverrideBlockSite,
    _chained_blocks_in_method,
    _module_global_names,
)
from nominal_refactor_advisor.restated_fact_observations import (
    RestatingSiteFamily,
    RestatingSiteModule,
)
from nominal_refactor_advisor.source_location import SourceLocation
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag
from nominal_refactor_advisor.codemod_authority_claims import AstTargetAuthorityClaim
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.refactors.sibling_override_block import ExtractSiblingOverrideBlockOperation
from nominal_refactor_advisor.refactors.finding_recipes import FindingRecipeActionKey
from nominal_refactor_advisor.codemod_runtime import FindingRecipeEvaluation
from nominal_refactor_advisor.refactors.finding_recipes import FindingRecipeSynthesizer
from nominal_refactor_advisor.needed_input import NeededInput
from nominal_refactor_advisor.codemod_runtime import RefactorRecipe
from nominal_refactor_advisor.codemod_selection_context import ResolvedClassTarget
from nominal_refactor_advisor.semantic_descent import SemanticAuthorityKind
from nominal_refactor_advisor.refactor_concepts import SiblingOverrideBlockConcept
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget


@dataclass(frozen=True)
class CompactChainedBlockSummary(RestatingSite):
    """Compact summary of one chained 2-statement block inside a method."""

    ordered_params: tuple[str, ...]
    key_dump: tuple[str, str]


@dataclass(frozen=True)
class CompactMethodBlocksSite(RestatingSite):
    """Per-method compact projection of method line and extracted chained blocks."""

    class_qualname: str
    method_name: str
    blocks: tuple[CompactChainedBlockSummary, ...]


@dataclass(frozen=True)
class CompactMethodBlocksModule(RestatingSiteModule):
    """All class method block summaries collected from one module."""

    sites: tuple[CompactMethodBlocksSite, ...]


class _SiblingBlockCollector(ShallowMethodVisitor):
    """Collect chained 2-statement method blocks without AST type switches."""

    def __init__(
        self,
        parsed_module: ParsedModule,
        mod_globals: frozenset[str],
    ) -> None:
        self._module = parsed_module
        self._mod_globals = mod_globals
        self._class_stack: list[str] = []
        self.sites: list[CompactMethodBlocksSite] = []

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._class_stack.append(node.name)
        for item in node.body:
            self.visit(item)
        self._class_stack.pop()

    def _visit_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        if not self._class_stack:
            return
        qual = ".".join(self._class_stack)
        method_symbol = f"{self._module.module_name}.{qual}.{node.name}"
        blocks = tuple(
            CompactChainedBlockSummary(
                file_path=self._module.file_path,
                lineno=blk.s1.lineno,
                symbol=method_symbol,
                group=blk.output_var,
                detail=blk.key_dump,
                ordered_params=blk.input_params,
                key_dump=blk.key_dump,
            )
            for blk in _chained_blocks_in_method(node, self._mod_globals)
        )
        self.sites.append(
            CompactMethodBlocksSite(
                file_path=self._module.file_path,
                lineno=node.lineno,
                symbol=method_symbol,
                group=f"{self._module.module_name}.{qual}",
                detail=(node.name,),
                class_qualname=qual,
                method_name=node.name,
                blocks=blocks,
            )
        )


class SiblingOverrideBlockProjectionFamily(
    RestatingSiteFamily[CompactMethodBlocksModule]
):
    """Per-module compact projection for repeated chained blocks across sibling overrides."""

    item_type = CompactMethodBlocksModule
    focused_report_local_only = False

    @classmethod
    def sites(cls, parsed_module: ParsedModule) -> Iterator[CompactMethodBlocksSite]:
        mod_globals = _module_global_names(parsed_module.module)
        collector = _SiblingBlockCollector(parsed_module, mod_globals)
        collector.visit(parsed_module.module)
        yield from collector.sites


def _find_sibling_override_blocks_from_compact(
    class_index: CompactClassFamilyIndex,
    block_modules: Sequence[CompactMethodBlocksModule],
    target_symbols: frozenset[str] | None = None,
) -> tuple[SiblingOverrideBlockSite, ...]:
    methods_by_symbol: dict[str, dict[str, CompactMethodBlocksSite]] = defaultdict(dict)
    for mod in block_modules:
        for site in mod.sites:
            sym = class_index.symbol_for(
                file_path=site.file_path,
                qualname=site.class_qualname,
            )
            if sym:
                methods_by_symbol[sym][site.method_name] = site

    groups: dict[
        tuple[str, str], list[tuple[CompactIndexedClass, CompactMethodBlocksSite]]
    ] = defaultdict(list)
    for sym, methods in sorted(methods_by_symbol.items()):
        if not any(method_site.blocks for method_site in methods.values()):
            continue
        indexed = class_index.class_for(sym)
        if not indexed:
            continue
        ancestors = class_index.ancestor_symbols(sym)
        for method_name, method_site in sorted(methods.items()):
            if not method_site.blocks or method_name.startswith("__"):
                continue
            for anc_sym in ancestors:
                if method_name in methods_by_symbol.get(anc_sym, {}):
                    groups[(anc_sym, method_name)].append((indexed, method_site))
                    break

    sites: list[SiblingOverrideBlockSite] = []
    for (anc_sym, method_name), members in sorted(groups.items()):
        if len(members) < 2:
            continue
        if target_symbols is not None and anc_sym not in target_symbols:
            if not any(indexed.symbol in target_symbols for indexed, _ in members):
                continue
        anc_class = class_index.class_for(anc_sym)
        if not anc_class:
            continue
        anc_method = methods_by_symbol.get(anc_sym, {}).get(method_name)
        anc_line = anc_method.lineno if anc_method else anc_class.line

        by_dump: dict[
            tuple[str, str],
            list[tuple[CompactIndexedClass, CompactChainedBlockSummary]],
        ] = defaultdict(list)
        for indexed, method_site in members:
            for block in method_site.blocks:
                by_dump[block.key_dump].append((indexed, block))

        for _dump, occs in sorted(by_dump.items()):
            occ_symbols = frozenset(idx.symbol for idx, _ in occs)
            independent = [
                (idx, blk)
                for idx, blk in occs
                if occ_symbols.isdisjoint(class_index.ancestor_symbols(idx.symbol))
            ]
            per_class: dict[
                str, tuple[CompactIndexedClass, CompactChainedBlockSummary]
            ] = {}
            for idx, blk in sorted(
                independent, key=lambda item: (item[0].file_path, item[1].lineno)
            ):
                if idx.symbol not in per_class:
                    per_class[idx.symbol] = (idx, blk)
            if len(per_class) < 2:
                continue
            ordered_entries = sorted(
                per_class.values(),
                key=lambda item: (item[0].file_path, item[1].lineno),
            )
            first_blk = ordered_entries[0][1]
            occ_specs = tuple(
                SiblingBlockOccurrenceSpec(
                    file_path=idx.file_path,
                    class_qualname=idx.qualname,
                    method_name=method_name,
                    first_stmt_line=blk.lineno,
                )
                for idx, blk in ordered_entries
            )
            sites.append(
                SiblingOverrideBlockSite(
                    ancestor_file_path=anc_class.file_path,
                    ancestor_qualname=anc_class.qualname,
                    ancestor_line=anc_line,
                    method_name=method_name,
                    output_var=first_blk.group,
                    input_params=first_blk.ordered_params,
                    occurrences=occ_specs,
                )
            )
    sites.sort(
        key=lambda s: (
            s.occurrences[0].file_path,
            s.occurrences[0].first_stmt_line,
            s.output_var,
        )
    )
    return tuple(sites)


class SiblingOverrideBlockDetector(
    CompactClassIndexMultiProjectionDetector,
    IssueDetector,
    FindingRecipeSynthesizer,
    SiblingOverrideBlockConcept,
):
    """Detect >=2 sibling overrides repeating an identical chained 2-statement computation block."""

    supports_focused_report_scope = True

    @classmethod
    def focused_context_modules_by_family(
        cls,
        scope_context: FocusedCompactScopeContext,
    ) -> dict[type[CollectedFamily], frozenset[str] | None]:
        class_index = scope_context.class_index
        classes = class_index.classes_by_symbol
        target_paths = scope_context.target_file_paths
        target_symbols = frozenset(
            sym for sym, indexed in classes.items() if indexed.file_path in target_paths
        )
        if not target_symbols:
            return {}
        descendants_by_symbol: dict[str, list[str]] = defaultdict(list)
        for sym in classes:
            for anc in class_index.ancestor_symbols(sym):
                descendants_by_symbol[anc].append(sym)
        target_syms_with_blocks: set[str] = set()
        for mod in scope_context.target_items_by_family.get(
            SiblingOverrideBlockProjectionFamily, ()
        ):
            for site in mod.sites:  # type: ignore[attr-defined]
                if not site.blocks:
                    continue
                site_sym = class_index.symbol_for(
                    file_path=site.file_path,
                    qualname=site.class_qualname,
                )
                if site_sym:
                    target_syms_with_blocks.add(site_sym)
        relevant_ancestors: set[str] = {
            sym
            for sym in target_symbols
            if len(descendants_by_symbol.get(sym, ())) >= 2
        }
        for sym in target_syms_with_blocks:
            relevant_ancestors.update(class_index.ancestor_symbols(sym))
        if not relevant_ancestors:
            return {}
        needed_symbols: set[str] = set(relevant_ancestors)
        for anc in relevant_ancestors:
            for sub in descendants_by_symbol.get(anc, ()):
                needed_symbols.add(sub)
                needed_symbols.update(class_index.ancestor_symbols(sub))
        return {
            SiblingOverrideBlockProjectionFamily: scope_context.module_names_for_symbols(
                needed_symbols
            )
        }
    module_projection_families = (
        SiblingOverrideBlockProjectionFamily,
        CompactModuleClassProjectionFamily,
    )
    finding_spec = finding_spec_template(
        PatternId.SIBLING_OVERRIDE_BLOCK,
        "Sibling overrides repeat identical chained computation block (IMPL-12)",
        "Two or more independent subclasses overriding the same inherited method repeat an "
        "identical chained multi-statement computation producing one local output from method "
        "parameters — a missing shared helper or capability mixin (Paper1 Theorem 4.6).",
        "extract the repeated computation once onto the declaring ancestor or a shared capability mixin",
        "independent sibling overrides of one ancestor method containing an identical chained 2-statement assignment block",
        (CapabilityTag.MRO_ORDERING, CapabilityTag.PROVENANCE),
        (ObservationTag.CLASS_FAMILY,),
    )

    def _findings_from_sites(
        self,
        sites: Sequence[SiblingOverrideBlockSite],
    ) -> list[RefactorFinding]:
        findings: list[RefactorFinding] = []
        for site in sites:
            siblings_str = ", ".join(f"`{occ.class_qualname}`" for occ in site.occurrences)
            evidence = (
                *(
                    SourceLocation(
                        occ.file_path,
                        occ.first_stmt_line,
                        f"{occ.class_qualname}.{occ.method_name}",
                    )
                    for occ in site.occurrences
                ),
                SourceLocation(
                    site.ancestor_file_path,
                    site.ancestor_line,
                    f"{site.ancestor_qualname}.{site.method_name}",
                ),
            )
            findings.append(
                self.build_finding(
                    f"{siblings_str} each repeat the same chained `{site.output_var}` computation "
                    f"inside `{site.ancestor_qualname}.{site.method_name}` (IMPL-12); extract it "
                    f"once onto `{site.ancestor_qualname}` or a shared capability mixin.",
                    evidence,
                )
            )
        return findings

    def detect_focused_report_scope(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
        includes_path: Callable[[Path], bool],
    ) -> list[RefactorFinding]:
        class_index = CompactClassFamilyIndex.from_modules(modules.modules)
        target_symbols = frozenset(
            sym
            for sym, indexed in class_index.classes_by_symbol.items()
            if includes_path(Path(indexed.file_path))
        )
        if not target_symbols:
            return []
        descendants_by_symbol: dict[str, list[str]] = defaultdict(list)
        for sym in class_index.classes_by_symbol:
            for anc in class_index.ancestor_symbols(sym):
                descendants_by_symbol[anc].append(sym)
        target_modules = tuple(m for m in modules if includes_path(m.path))
        CollectedFamilyCacheContext.preload_family_batches(
            target_modules, SiblingOverrideBlockProjectionFamily
        )
        target_block_mods = tuple(
            projection
            for module in target_modules
            for projection in collect_family_items(
                module, SiblingOverrideBlockProjectionFamily
            )
        )
        target_syms_with_blocks: set[str] = set()
        for mod in target_block_mods:
            for site in mod.sites:
                if not site.blocks:
                    continue
                site_sym = class_index.symbol_for(
                    file_path=site.file_path,
                    qualname=site.class_qualname,
                )
                if site_sym:
                    target_syms_with_blocks.add(site_sym)
        relevant_ancestors: set[str] = {
            sym
            for sym in target_symbols
            if len(descendants_by_symbol.get(sym, ())) >= 2
        }
        for sym in target_syms_with_blocks:
            relevant_ancestors.update(class_index.ancestor_symbols(sym))
        if not relevant_ancestors:
            return []
        needed_symbols: set[str] = set(relevant_ancestors)
        for anc in relevant_ancestors:
            for sub in descendants_by_symbol.get(anc, ()):
                needed_symbols.add(sub)
                needed_symbols.update(class_index.ancestor_symbols(sub))
        needed_files = frozenset(
            class_index.classes_by_symbol[sym].file_path
            for sym in needed_symbols
            if sym in class_index.classes_by_symbol
        )
        needed_modules = tuple(m for m in modules if m.file_path in needed_files)
        CollectedFamilyCacheContext.preload_family_batches(
            needed_modules, SiblingOverrideBlockProjectionFamily
        )
        block_modules = tuple(
            projection
            for module in needed_modules
            for projection in collect_family_items(
                module, SiblingOverrideBlockProjectionFamily
            )
        )
        sites = _find_sibling_override_blocks_from_compact(
            class_index,
            block_modules,
            target_symbols=target_symbols,
        )
        return self._normalize_findings(self._findings_from_sites(sites), config)

    def _findings_from_compact_projection_groups_context(
        self,
        projections_by_family: CompactProjectionGroups,
        context: object | None,
        config: DetectorConfig,
    ) -> list[RefactorFinding]:
        del config
        class_index = CompactClassFamilyIndex.require(context)
        block_modules = SiblingOverrideBlockProjectionFamily.modules_in(
            projections_by_family
        )
        return self._findings_from_sites(
            _find_sibling_override_blocks_from_compact(class_index, block_modules)
        )

    def action_keys_for_finding(
        self,
        finding: RefactorFinding,
    ) -> tuple[FindingRecipeActionKey, ...]:
        return FindingRecipeActionKey.from_finding_file_subjects(
            finding,
            tuple(
                (loc.file_path, f"{loc.symbol}@{loc.line}")
                for loc in finding.evidence[:-1]
            ),
        )

    def evaluate_recipe_for_finding(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext | None = None,
    ) -> FindingRecipeEvaluation:
        if context is None or len(finding.evidence) < 3:
            return self.rejected_evaluation(
                "extracting a sibling override block requires at least 2 sibling sites and the declaring ancestor",
                (NeededInput.PROOF,),
            )
        ancestor_loc = finding.evidence[-1]
        sibling_locs = finding.evidence[:-1]
        if "." not in ancestor_loc.symbol:
            return self.rejected_evaluation(
                "ancestor evidence must name `Ancestor.method`",
                (NeededInput.PROOF,),
            )
        ancestor_qualname, method_name = ancestor_loc.symbol.rsplit(".", 1)
        snapshot = context.execution_snapshot()
        try:
            anc_resolved = context.resolve_source_paths((ancestor_loc.file_path,))
        except ValueError:
            return self.rejected_evaluation(
                "ancestor source path could not be resolved",
                (NeededInput.PROOF,),
            )
        if len(anc_resolved) != 1:
            return self.rejected_evaluation(
                "ancestor source path did not resolve uniquely",
                (NeededInput.PROOF,),
            )
        anc_path = next(iter(anc_resolved))
        occ_specs: list[SiblingBlockOccurrenceSpec] = []
        for loc in sibling_locs:
            if "." not in loc.symbol:
                return self.rejected_evaluation(
                    f"sibling evidence `{loc.symbol}` must name `Class.method`",
                    (NeededInput.PROOF,),
                )
            sib_qual, sib_method = loc.symbol.rsplit(".", 1)
            try:
                resolved = context.resolve_source_paths((loc.file_path,))
            except ValueError:
                return self.rejected_evaluation(
                    f"sibling source path `{loc.file_path}` could not be resolved",
                    (NeededInput.PROOF,),
                )
            if len(resolved) != 1:
                return self.rejected_evaluation(
                    f"sibling source path `{loc.file_path}` did not resolve uniquely",
                    (NeededInput.PROOF,),
                )
            occ_specs.append(
                SiblingBlockOccurrenceSpec(
                    file_path=next(iter(resolved)),
                    class_qualname=sib_qual,
                    method_name=sib_method,
                    first_stmt_line=loc.line,
                )
            )

        ancestor_target = SourceRewriteTarget.for_symbol(anc_path, ancestor_qualname)
        operation = ExtractSiblingOverrideBlockOperation(
            target=ancestor_target,
            occurrences=tuple(occ_specs),
        )
        try:
            resolved_ancestor = ResolvedClassTarget.from_rewrite_target(snapshot, ancestor_target)
            recipe = (
                RefactorRecipe(
                    recipe_id=f"{finding.stable_id}-{operation.operation_key()}",
                    reason=(
                        f"Extract repeated chained block in sibling overrides of "
                        f"`{ancestor_qualname}.{method_name}` into one shared helper."
                    ),
                )
                .with_authority_claim(
                    AstTargetAuthorityClaim.from_target(
                        resolved_ancestor,
                        authority_kind=SemanticAuthorityKind.CLASS_FAMILY,
                    )
                )
                .with_proved_operation(operation, snapshot)
            )
        except ValueError as error:
            return self.stopped_evaluation(error)
        return self.executable_evaluation(recipe)


__all__ = (
    "CompactChainedBlockSummary",
    "CompactMethodBlocksModule",
    "CompactMethodBlocksSite",
    "SiblingOverrideBlockDetector",
    "SiblingOverrideBlockProjectionFamily",
)
