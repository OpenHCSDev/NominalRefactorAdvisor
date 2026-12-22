from __future__ import annotations
import ast
from collections.abc import Iterator
from nominal_refactor_advisor.ast_projection import ExpressionReference
from nominal_refactor_advisor.ast_tools import CollectedFamily, ParsedModule
from nominal_refactor_advisor.class_families.declarative import declare_record
from nominal_refactor_advisor.class_index import CompactClassFamilyIndex, CompactClassReferenceResolver, CompactModuleClassProjectionFamily
from nominal_refactor_advisor.codemod_authority_claims import ast_target_authority_claim_from_target
from nominal_refactor_advisor.codemod_runtime import FindingRecipeActionKey, FindingRecipeEvaluation, RefactorRecipe
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext, ResolvedClassTarget
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.detectors._base import CompactClassIndexMultiProjectionDetector, CompactProjectionGroups, DetectorConfig, FocusedCompactScopeContext, IssueDetector, finding_spec_template
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.needed_input import NeededInput
from nominal_refactor_advisor.observation_shapes import RestatingSite
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.refactor_concepts import NominalBoundaryConcept
from nominal_refactor_advisor.refactors.finding_recipes import FindingRecipeSynthesizer
from nominal_refactor_advisor.refactors.owner_default_literal_override import DropRedundantOwnerDefaultArgOperation, OwnerDefaultCallSiteSpec, OwnerDefaultConstant, OwnerDefaultLiteralOverrideSite, _decode_scalar_literal, _extract_class_owner_defaults, _is_test_path
from nominal_refactor_advisor.restated_fact_observations import RestatingSiteFamily, RestatingSiteModule
from nominal_refactor_advisor.semantic_descent import SemanticAuthorityKind
from nominal_refactor_advisor.source_location import SourceLocation
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag
CompactLiteralKwargCall = declare_record('CompactLiteralKwargCall', [('enclosing_classes', 'tuple[str, ...]'), ('col_offset', 'int'), ('func_parts', 'tuple[str, ...]'), ('literal_kwargs', 'tuple[tuple[str, int | float | bool, str], ...]')], _bases=(RestatingSite,))
OwnerDefaultProjectionSite = declare_record('OwnerDefaultProjectionSite', [('module_name', 'str'), ('owner_defaults', 'tuple[OwnerDefaultConstant, ...]'), ('literal_calls', 'tuple[CompactLiteralKwargCall, ...]')], _bases=(RestatingSite,))
OwnerDefaultProjectionModule = declare_record('OwnerDefaultProjectionModule', [('sites', 'tuple[OwnerDefaultProjectionSite, ...]')], _bases=(RestatingSiteModule,))

class OwnerDefaultLiteralOverrideProjectionFamily(RestatingSiteFamily[OwnerDefaultProjectionModule]):
    item_type = OwnerDefaultProjectionModule
    focused_report_local_only = False
    @classmethod
    def sites(cls, parsed_module: ParsedModule) -> Iterator[OwnerDefaultProjectionSite]:
        if _is_test_path(parsed_module.file_path): return
        cls_prefix: list[str] = []
        scope_parts: list[str] = []
        enclosing: list[str] = []
        defaults: list[OwnerDefaultConstant] = []
        calls: list[CompactLiteralKwargCall] = []
        def _visit(node: ast.AST) -> None:
            match node:
                case ast.ClassDef():
                    cls_prefix.append(node.name)
                    qn = '.'.join(cls_prefix)
                    if not scope_parts or len(scope_parts) == len(cls_prefix) - 1:
                        defaults.extend(_extract_class_owner_defaults(node, owner_symbol=f'{parsed_module.module_name}.{qn}', owner_qualname=qn, owner_file_path=parsed_module.file_path).values())
                    scope_parts.append(node.name)
                    enclosing.append(f"{parsed_module.module_name}.{'.'.join(scope_parts)}")
                    for ch in node.body: _visit(ch)
                    enclosing.pop()
                    scope_parts.pop()
                    cls_prefix.pop()
                case ast.FunctionDef() | ast.AsyncFunctionDef():
                    scope_parts.append(node.name)
                    for ch in node.body: _visit(ch)
                    scope_parts.pop()
                case ast.Call():
                    if (parts := ExpressionReference.decoded(node.func).attribute_chain) and node.keywords and (kws := tuple(((kw.arg, d[0], d[1]) for kw in node.keywords if kw.arg and (d := _decode_scalar_literal(kw.value))))):
                        lbl = '.'.join(scope_parts) or '<module>'
                        calls.append(CompactLiteralKwargCall(file_path=parsed_module.file_path, lineno=node.lineno, symbol=lbl, group=lbl, detail=parts, enclosing_classes=tuple(enclosing), col_offset=node.col_offset, func_parts=parts, literal_kwargs=kws))
                    for ch in ast.iter_child_nodes(node): _visit(ch)
                case _:
                    for ch in ast.iter_child_nodes(node): _visit(ch)
        for stmt in parsed_module.module.body: _visit(stmt)
        if defaults or calls: yield OwnerDefaultProjectionSite(file_path=parsed_module.file_path, lineno=1, symbol=parsed_module.module_name, group=parsed_module.module_name, detail=(), module_name=parsed_module.module_name, owner_defaults=tuple(defaults), literal_calls=tuple(calls))

class OwnerDefaultLiteralOverrideDetector(FindingRecipeSynthesizer, NominalBoundaryConcept, CompactClassIndexMultiProjectionDetector, IssueDetector):
    module_projection_families = (OwnerDefaultLiteralOverrideProjectionFamily, CompactModuleClassProjectionFamily)
    supports_focused_report_scope = True
    finding_spec = finding_spec_template(PatternId.OWNER_DEFAULT_LITERAL_OVERRIDE, 'Call site passes bare scalar literal for owner-defaulted parameter (TIME-7)', "Passing a bare scalar literal for a parameter whose default is owned by an `ALL_CAPS` class constant either copies the owner default or silently overrides the owner's invariant from a consumer call site (TIME-7 / Paper1 Theorem 4.13).", 'drop the redundant literal or declare a named constant/policy on the owning class', 'constructor call passing a bare scalar literal for a keyword parameter bound to an owner `ALL_CAPS` class constant', (CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.PROVENANCE), (ObservationTag.METHOD_ROLE,))
    @classmethod
    def focused_context_modules_by_family(cls, scope_context: FocusedCompactScopeContext) -> dict[type[CollectedFamily], frozenset[str] | None]:
        local_sites = [p for i in scope_context.target_items_by_family.get(OwnerDefaultLiteralOverrideProjectionFamily, ()) if not any((_is_test_path(p.file_path) for p in i.sites)) for p in i.sites]  # type: ignore[attr-defined]
        local_calls = [(p.module_name, c) for p in local_sites for c in p.literal_calls]
        local_owners = frozenset((d.owner_qualname.rsplit('.', 1)[-1] for p in local_sites for d in p.owner_defaults))
        if not local_calls and not local_owners: return {}
        ci = scope_context.class_index
        resolver = CompactClassReferenceResolver.from_index(scope_context.class_projections, ci)
        needed = set(scope_context.target_module_names)
        for mname, call in local_calls:
            if (res := resolver.symbol_for(module_name=mname, reference_parts=call.func_parts)) and res not in call.enclosing_classes and (idx := ci.classes_by_symbol.get(res)) is not None: needed.add(idx.module_name)
        if local_owners:
            for mname, src in scope_context.sources_by_mod.items():
                if mname not in needed and not ((fp := scope_context.file_path_by_mod.get(mname, '')) and _is_test_path(fp)) and any((n in src for n in local_owners)): needed.add(mname)
        return {OwnerDefaultLiteralOverrideProjectionFamily: frozenset(needed)}
    def _findings_from_compact_projection_groups_context(self, projections_by_family: CompactProjectionGroups, context: object | None, config: DetectorConfig) -> list[RefactorFinding]:
        resolver = CompactClassReferenceResolver.from_index(CompactModuleClassProjectionFamily.modules_in(projections_by_family), CompactClassFamilyIndex.require(context))
        proj_mods = OwnerDefaultLiteralOverrideProjectionFamily.modules_in(projections_by_family)
        defaults: dict[str, dict[str, OwnerDefaultConstant]] = {}
        for mod in proj_mods:
            for p in mod.sites:
                for d in p.owner_defaults: defaults.setdefault(d.owner_symbol, {})[d.param_name] = d
        if not defaults: return []
        findings: list[RefactorFinding] = []
        for mod in proj_mods:
            for p in mod.sites:
                for call in p.literal_calls:
                    if not (res := resolver.symbol_for(module_name=p.module_name, reference_parts=call.func_parts)) or res in call.enclosing_classes or not (odefs := defaults.get(res)): continue
                    for kw, val, rep in call.literal_kwargs:
                        if (od := odefs.get(kw)) is None: continue
                        site = OwnerDefaultLiteralOverrideSite(call_file_path=call.file_path, caller_symbol=call.symbol, call_line=call.lineno, call_col=call.col_offset, owner_default=od, arg_value=val, arg_repr=rep)
                        msg = f"`{site.caller_symbol}` passes redundant `{od.param_name}={rep}` duplicating `{od.owner_qualname}.{od.constant_name} = {od.literal_repr}` (TIME-7); drop the argument so the caller inherits the owner's default." if site.matches_owner_default else f"`{site.caller_symbol}` passes bare literal `{od.param_name}={rep}` silently overriding `{od.owner_qualname}.{od.constant_name} = {od.literal_repr}` (TIME-7 / Paper1 Thm 4.13); inherit the owner's default or declare a named constant/policy on `{od.owner_qualname}`."
                        findings.append(self.build_finding(msg, (SourceLocation(call.file_path, call.lineno, f'{call.symbol}:{od.param_name}'), SourceLocation(od.owner_file_path, od.constant_line, f'{od.owner_qualname}.{od.constant_name}'))))
        return findings
    def action_keys_for_finding(self, finding: RefactorFinding) -> tuple[FindingRecipeActionKey, ...]:
        return () if not finding.evidence else FindingRecipeActionKey.from_finding_file_subjects(finding, (((loc := finding.evidence[0]).file_path, f'{loc.symbol}@{loc.line}'),))
    def evaluate_recipe_for_finding(self, finding: RefactorFinding, context: CodemodSelectorContext | None=None) -> FindingRecipeEvaluation:
        if context is None or len(finding.evidence) < 2: return self.rejected_evaluation('owner default override synthesis requires call-site and owner-constant evidence', (NeededInput.PROOF,))
        if ':' not in (cloc := finding.evidence[0]).symbol or '.' not in (oloc := finding.evidence[1]).symbol: return self.rejected_evaluation('owner default override evidence must name `caller:param` and `Owner.CONSTANT`', (NeededInput.PROOF,))
        _, param_name = cloc.symbol.rsplit(':', 1)
        owner_qn, const_name = oloc.symbol.rsplit('.', 1)
        snapshot = context.execution_snapshot()
        try: cpaths, opaths = (context.resolve_source_paths((cloc.file_path,)), context.resolve_source_paths((oloc.file_path,)))
        except ValueError: return self.rejected_evaluation('call-site or owner source path could not be resolved', (NeededInput.PROOF,))
        if len(cpaths) != 1 or len(opaths) != 1: return self.rejected_evaluation('call-site or owner source path did not resolve uniquely', (NeededInput.PROOF,))
        otarget = SourceRewriteTarget.for_symbol(next(iter(opaths)), owner_qn)
        op = DropRedundantOwnerDefaultArgOperation(target=otarget, site=OwnerDefaultCallSiteSpec(file_path=next(iter(cpaths)), line=cloc.line, param_name=param_name, constant_name=const_name))
        try:
            recipe = RefactorRecipe(recipe_id=f'{finding.stable_id}-{op.operation_key()}', reason=f'Drop redundant `{param_name}` literal duplicating `{owner_qn}.{const_name}`.').with_authority_claim(ast_target_authority_claim_from_target(ResolvedClassTarget.from_rewrite_target(snapshot, otarget), authority_kind=SemanticAuthorityKind.CLASS_FAMILY)).with_proved_operation(op, snapshot)
        except ValueError as error: return self.stopped_evaluation(error)
        return self.executable_evaluation(recipe)

__all__ = ('CompactLiteralKwargCall', 'OwnerDefaultLiteralOverrideDetector', 'OwnerDefaultLiteralOverrideProjectionFamily', 'OwnerDefaultProjectionModule', 'OwnerDefaultProjectionSite')
