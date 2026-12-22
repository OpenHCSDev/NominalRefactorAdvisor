from __future__ import annotations
import ast
from collections import defaultdict
from collections.abc import Iterator, Sequence
from nominal_refactor_advisor.ast_tools import CollectedFamily, ParsedModule
from nominal_refactor_advisor.class_families.declarative import declare_record
from nominal_refactor_advisor.class_index import CompactClassFamilyIndex, CompactIndexedClass, CompactModuleClassProjectionFamily
from nominal_refactor_advisor.codemod_authority_claims import ast_target_authority_claim_from_target
from nominal_refactor_advisor.codemod_runtime import FindingRecipeEvaluation, RefactorRecipe
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext, ResolvedClassTarget
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.detectors._base import CompactClassIndexMultiProjectionDetector, CompactProjectionGroups, DetectorConfig, FocusedCompactScopeContext, IssueDetector, finding_spec_template
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.needed_input import NeededInput
from nominal_refactor_advisor.observation_shapes import RestatingSite
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.refactor_concepts import NominalBoundaryConcept
from nominal_refactor_advisor.refactors.finding_recipes import FindingRecipeActionKey, FindingRecipeSynthesizer
from nominal_refactor_advisor.refactors.sibling_override_block import ExtractSiblingOverrideBlockOperation, SiblingBlockOccurrenceSpec, SiblingOverrideBlockSite, _chained_blocks_in_method, _module_global_names
from nominal_refactor_advisor.restated_fact_observations import RestatingSiteFamily, RestatingSiteModule
from nominal_refactor_advisor.semantic_descent import SemanticAuthorityKind
from nominal_refactor_advisor.source_location import SourceLocation
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag
CompactChainedBlockSummary = declare_record('CompactChainedBlockSummary', [('ordered_params', 'tuple[str, ...]'), ('key_dump', 'tuple[str, str]')], _bases=(RestatingSite,))
CompactMethodBlocksSite = declare_record('CompactMethodBlocksSite', [('class_qualname', 'str'), ('method_name', 'str'), ('blocks', 'tuple[CompactChainedBlockSummary, ...]')], _bases=(RestatingSite,))
CompactMethodBlocksModule = declare_record('CompactMethodBlocksModule', [('sites', 'tuple[CompactMethodBlocksSite, ...]')], _bases=(RestatingSiteModule,))

class SiblingOverrideBlockProjectionFamily(RestatingSiteFamily[CompactMethodBlocksModule]):
    item_type = CompactMethodBlocksModule
    focused_report_local_only = False
    @classmethod
    def sites(cls, parsed_module: ParsedModule) -> Iterator[CompactMethodBlocksSite]:
        if 'class ' not in parsed_module.source: return
        mod_globals = _module_global_names(parsed_module.module)
        def _walk(stmts: Sequence[ast.stmt], class_stack: list[str]) -> Iterator[CompactMethodBlocksSite]:
            for node in stmts:
                if isinstance(node, ast.ClassDef):
                    class_stack.append(node.name)
                    yield from _walk(node.body, class_stack)
                    class_stack.pop()
                elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and class_stack:
                    qual = '.'.join(class_stack)
                    msym = f'{parsed_module.module_name}.{qual}.{node.name}'
                    blocks = tuple((CompactChainedBlockSummary(file_path=parsed_module.file_path, lineno=blk.s1.lineno, symbol=msym, group=blk.output_var, detail=blk.key_dump, ordered_params=blk.input_params, key_dump=blk.key_dump) for blk in _chained_blocks_in_method(node, mod_globals)))
                    yield CompactMethodBlocksSite(file_path=parsed_module.file_path, lineno=node.lineno, symbol=msym, group=f'{parsed_module.module_name}.{qual}', detail=(node.name,), class_qualname=qual, method_name=node.name, blocks=blocks)
                elif isinstance(node, (ast.If, ast.Try, ast.TryStar, ast.With, ast.AsyncWith, ast.For, ast.AsyncFor, ast.While, ast.Match)):
                    for child in ast.iter_child_nodes(node):
                        if isinstance(child, ast.stmt): yield from _walk((child,), class_stack)
                        elif isinstance(child, (ast.ExceptHandler, ast.match_case)): yield from _walk(child.body, class_stack)
        yield from _walk(parsed_module.module.body, [])

class SiblingOverrideBlockDetector(FindingRecipeSynthesizer, NominalBoundaryConcept, CompactClassIndexMultiProjectionDetector, IssueDetector):
    supports_focused_report_scope = True
    @classmethod
    def focused_context_modules_by_family(cls, scope_context: FocusedCompactScopeContext) -> dict[type[CollectedFamily], frozenset[str] | None]:
        class_index = scope_context.class_index
        classes = class_index.classes_by_symbol
        if not (target_symbols := frozenset((sym for sym, indexed in classes.items() if indexed.file_path in scope_context.target_file_paths))): return {}
        descendants_by_symbol: dict[str, list[str]] = defaultdict(list)
        for sym in classes:
            for anc in class_index.ancestor_symbols(sym): descendants_by_symbol[anc].append(sym)
        target_syms_with_blocks = {site_sym for mod in scope_context.target_items_by_family.get(SiblingOverrideBlockProjectionFamily, ()) if isinstance(mod, CompactMethodBlocksModule) for site in mod.sites if site.blocks and (site_sym := class_index.symbol_for(file_path=site.file_path, qualname=site.class_qualname))}
        relevant_ancestors = {sym for sym in target_symbols if len(descendants_by_symbol.get(sym, ())) >= 2} | {anc for sym in target_syms_with_blocks for anc in class_index.ancestor_symbols(sym)}
        if not relevant_ancestors: return {}
        needed_symbols = set(relevant_ancestors)
        for anc in relevant_ancestors:
            for sub in descendants_by_symbol.get(anc, ()): needed_symbols.add(sub); needed_symbols.update(class_index.ancestor_symbols(sub))
        return {SiblingOverrideBlockProjectionFamily: scope_context.module_names_for_symbols(needed_symbols)}
    module_projection_families = (SiblingOverrideBlockProjectionFamily, CompactModuleClassProjectionFamily)
    finding_spec = finding_spec_template(PatternId.SIBLING_OVERRIDE_BLOCK, 'Sibling overrides repeat identical chained computation block (IMPL-12)', 'Two or more independent subclasses overriding the same inherited method repeat an identical chained multi-statement computation producing one local output from method parameters — a missing shared helper or capability mixin (Paper1 Theorem 4.6).', 'extract the repeated computation once onto the declaring ancestor or a shared capability mixin', 'independent sibling overrides of one ancestor method containing an identical chained 2-statement assignment block', (CapabilityTag.MRO_ORDERING, CapabilityTag.PROVENANCE), (ObservationTag.CLASS_FAMILY,))
    def _findings_from_compact_projection_groups_context(self, projections_by_family: CompactProjectionGroups, context: object | None, config: DetectorConfig) -> list[RefactorFinding]:
        class_index = CompactClassFamilyIndex.require(context)
        methods_by_symbol: dict[str, dict[str, CompactMethodBlocksSite]] = defaultdict(dict)
        for mod in SiblingOverrideBlockProjectionFamily.modules_in(projections_by_family):
            for site in mod.sites:
                if (sym := class_index.symbol_for(file_path=site.file_path, qualname=site.class_qualname)): methods_by_symbol[sym][site.method_name] = site
        groups: dict[tuple[str, str], list[tuple[CompactIndexedClass, CompactMethodBlocksSite]]] = defaultdict(list)
        for sym, methods in sorted(methods_by_symbol.items()):
            if not any((ms.blocks for ms in methods.values())) or not (indexed := class_index.class_for(sym)): continue
            ancestors = class_index.ancestor_symbols(sym)
            for method_name, method_site in sorted(methods.items()):
                if method_site.blocks and not method_name.startswith('__'):
                    for anc_sym in ancestors:
                        if method_name in methods_by_symbol.get(anc_sym, {}):
                            groups[anc_sym, method_name].append((indexed, method_site))
                            break
        sites: list[SiblingOverrideBlockSite] = []
        for (anc_sym, method_name), members in sorted(groups.items()):
            if len(members) < 2 or not (anc_class := class_index.class_for(anc_sym)): continue
            anc_method = methods_by_symbol.get(anc_sym, {}).get(method_name)
            anc_line = anc_method.lineno if anc_method else anc_class.line
            by_dump: dict[tuple[str, str], list[tuple[CompactIndexedClass, CompactChainedBlockSummary]]] = defaultdict(list)
            for indexed, method_site in members:
                for block in method_site.blocks: by_dump[block.key_dump].append((indexed, block))
            for _dump, occs in sorted(by_dump.items()):
                occ_symbols = frozenset((idx.symbol for idx, _ in occs))
                per_class: dict[str, tuple[CompactIndexedClass, CompactChainedBlockSummary]] = {}
                for idx, blk in sorted(((idx, blk) for idx, blk in occs if occ_symbols.isdisjoint(class_index.ancestor_symbols(idx.symbol))), key=lambda item: (item[0].file_path, item[1].lineno)):
                    per_class.setdefault(idx.symbol, (idx, blk))
                if len(per_class) < 2: continue
                ordered = sorted(per_class.values(), key=lambda item: (item[0].file_path, item[1].lineno))
                first_blk = ordered[0][1]
                sites.append(SiblingOverrideBlockSite(ancestor_file_path=anc_class.file_path, ancestor_qualname=anc_class.qualname, ancestor_line=anc_line, method_name=method_name, output_var=first_blk.group, input_params=first_blk.ordered_params, occurrences=tuple((SiblingBlockOccurrenceSpec(file_path=idx.file_path, class_qualname=idx.qualname, method_name=method_name, first_stmt_line=blk.lineno) for idx, blk in ordered))))
        sites.sort(key=lambda s: (s.occurrences[0].file_path, s.occurrences[0].first_stmt_line, s.output_var))
        return [self.build_finding(f"{', '.join((f'`{occ.class_qualname}`' for occ in site.occurrences))} each repeat the same chained `{site.output_var}` computation inside `{site.ancestor_qualname}.{site.method_name}` (IMPL-12); extract it once onto `{site.ancestor_qualname}` or a shared capability mixin.", (*(SourceLocation(occ.file_path, occ.first_stmt_line, f'{occ.class_qualname}.{occ.method_name}') for occ in site.occurrences), SourceLocation(site.ancestor_file_path, site.ancestor_line, f'{site.ancestor_qualname}.{site.method_name}'))) for site in sites]
    def action_keys_for_finding(self, finding: RefactorFinding) -> tuple[FindingRecipeActionKey, ...]: return FindingRecipeActionKey.from_finding_file_subjects(finding, tuple(((loc.file_path, f'{loc.symbol}@{loc.line}') for loc in finding.evidence[:-1])))
    def evaluate_recipe_for_finding(self, finding: RefactorFinding, context: CodemodSelectorContext | None=None) -> FindingRecipeEvaluation:
        if context is None or len(finding.evidence) < 3: return self.rejected_evaluation('extracting a sibling override block requires at least 2 sibling sites and the declaring ancestor', (NeededInput.PROOF,))
        if '.' not in (ancestor_loc := finding.evidence[-1]).symbol: return self.rejected_evaluation('ancestor evidence must name `Ancestor.method`', (NeededInput.PROOF,))
        ancestor_qualname, method_name = ancestor_loc.symbol.rsplit('.', 1)
        snapshot = context.execution_snapshot()
        try: anc_resolved = context.resolve_source_paths((ancestor_loc.file_path,))
        except ValueError: return self.rejected_evaluation('ancestor source path could not be resolved', (NeededInput.PROOF,))
        if len(anc_resolved) != 1: return self.rejected_evaluation('ancestor source path did not resolve uniquely', (NeededInput.PROOF,))
        occ_specs: list[SiblingBlockOccurrenceSpec] = []
        for loc in finding.evidence[:-1]:
            if '.' not in loc.symbol: return self.rejected_evaluation(f'sibling evidence `{loc.symbol}` must name `Class.method`', (NeededInput.PROOF,))
            sib_qual, sib_method = loc.symbol.rsplit('.', 1)
            try: resolved = context.resolve_source_paths((loc.file_path,))
            except ValueError: return self.rejected_evaluation(f'sibling source path `{loc.file_path}` could not be resolved', (NeededInput.PROOF,))
            if len(resolved) != 1: return self.rejected_evaluation(f'sibling source path `{loc.file_path}` did not resolve uniquely', (NeededInput.PROOF,))
            occ_specs.append(SiblingBlockOccurrenceSpec(file_path=next(iter(resolved)), class_qualname=sib_qual, method_name=sib_method, first_stmt_line=loc.line))
        ancestor_target = SourceRewriteTarget.for_symbol(next(iter(anc_resolved)), ancestor_qualname)
        operation = ExtractSiblingOverrideBlockOperation(target=ancestor_target, occurrences=tuple(occ_specs))
        try:
            recipe = RefactorRecipe(recipe_id=f'{finding.stable_id}-{operation.operation_key()}', reason=f'Extract repeated chained block in sibling overrides of `{ancestor_qualname}.{method_name}` into one shared helper.').with_authority_claim(ast_target_authority_claim_from_target(ResolvedClassTarget.from_rewrite_target(snapshot, ancestor_target), authority_kind=SemanticAuthorityKind.CLASS_FAMILY)).with_proved_operation(operation, snapshot)
        except ValueError as error: return self.stopped_evaluation(error)
        return self.executable_evaluation(recipe)
__all__ = ('CompactChainedBlockSummary', 'CompactMethodBlocksModule', 'CompactMethodBlocksSite', 'SiblingOverrideBlockDetector', 'SiblingOverrideBlockProjectionFamily')
