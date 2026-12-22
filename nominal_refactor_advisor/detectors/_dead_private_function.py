from __future__ import annotations
import ast
from collections.abc import Iterator, Sequence
import re
from typing import cast
from nominal_refactor_advisor.ast_projection import visit_children
from nominal_refactor_advisor.ast_tools import CollectedFamily, ParsedModule
from nominal_refactor_advisor.class_families.declarative import declare_record
from nominal_refactor_advisor.codemod_runtime import FindingRecipeEvaluation, RefactorRecipe
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.codemod_selector_models import SelectionCountExpectation, SourceRewriteTarget
from nominal_refactor_advisor.codemod_target_selectors import SourceIndexTargetSelector, TargetSetExpressionSelector
from nominal_refactor_advisor.detectors._base import FocusedCompactScopeContext
from nominal_refactor_advisor.detectors._relocation_escapes import ScanJoinedEscapeDetector, is_test_module_path
from nominal_refactor_advisor.detectors._restated_facts import RestatedFact, _listed
from nominal_refactor_advisor.foreign_family import AttributeAccess, ClassDefinition, FunctionDefinition, NameExpression
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.needed_input import NeededInput
from nominal_refactor_advisor.observation_shapes import RestatingSite
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.refactor_concepts import RefactorConcept
from nominal_refactor_advisor.refactors.finding_recipes import PrimaryEvidenceActionKeysMixin, SourceContextFindingRecipeSynthesizer
from nominal_refactor_advisor.refactors.member_delete import DeleteClassMemberOperation
from nominal_refactor_advisor.refactors.sibling_override_block import MethodBindingKind
from nominal_refactor_advisor.refactors.target_deletion import DeleteSelectedTargetsOperation, _PrivateHelperReferenceProbe
from nominal_refactor_advisor.relocation_escape_observations import ScanModule, ScanSiteFamily
from nominal_refactor_advisor.semantic_match import base_simple_name
from nominal_refactor_advisor.source_index import AstTargetNodeKind
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag
_TRIVIAL_BASE_NAMES: frozenset[str] = frozenset({'object', 'ABC', 'Generic', 'NamedTuple', 'TypedDict', 'Enum', 'IntEnum', 'StrEnum', 'Flag', 'IntFlag', 'Exception', 'BaseException'})
_SAFE_METHOD_DECORATORS = frozenset((sub.decorator_name for sub in MethodBindingKind.__subclasses__() if sub.decorator_name))
PrivateNameReads = declare_record('PrivateNameReads', [('names', 'frozenset[str]'), ('defined_classes', 'frozenset[str]', frozenset()), ('class_bases', 'tuple[tuple[str, tuple[str, ...]], ...]', ())])

def _non_trivial_bases(bases: Sequence[ast.expr]) -> tuple[str, ...]:
    return tuple(sorted({s for b in bases if (s := base_simple_name(b)) and s not in _TRIVIAL_BASE_NAMES}))

def _private_name_reference_probe(root: ast.AST) -> PrivateNameReads:
    names, defined_classes = (set(), set())
    class_bases: list[tuple[str, tuple[str, ...]]] = []
    def _visit(node: ast.AST) -> None:
        match node:
            case ast.ClassDef():
                defined_classes.add(node.name)
                if (bases := _non_trivial_bases(node.bases)): class_bases.append((node.name, bases))
                visit_children(node, _visit)
            case ast.Name(id=nid, ctx=ast.Load()) if nid.startswith('_'): names.add(nid)
            case ast.Attribute(attr=attr):
                if attr.startswith('_'): names.add(attr)
                visit_children(node, _visit)
            case ast.ImportFrom(names=aliases): names.update((a.name for a in aliases if a.name.startswith('_')))
            case ast.Constant(value=str(text)) if text.startswith('_'): names.add(text)
            case _: visit_children(node, _visit)
    _visit(root)
    return PrivateNameReads(frozenset(names), frozenset(defined_classes), tuple(class_bases))

def _collect_private_methods(body: Sequence[ast.stmt], prefix: str='') -> list[tuple[str, FunctionDefinition, tuple[str, ...]]]:
    found: list[tuple[str, FunctionDefinition, tuple[str, ...]]] = []
    for cls_node in ClassDefinition.within(body):
        if any((any((n.id == 'Protocol' for n in NameExpression.within((sub,)))) or any((a.attr == 'Protocol' for a in AttributeAccess.within((sub,)))) for base in cls_node.bases for sub in ast.walk(base))): continue
        qualname = f'{prefix}.{cls_node.name}' if prefix else cls_node.name
        direct_bases = _non_trivial_bases(cls_node.bases)
        found.extend(((qualname, fn, direct_bases) for fn in FunctionDefinition.within(cls_node.body) if fn.name.startswith('_') and not fn.name.startswith('__') and all((len((ns := tuple(NameExpression.within((dec,))))) == 1 and ns[0].id in _SAFE_METHOD_DECORATORS for dec in fn.decorator_list))))
        found.extend(_collect_private_methods(cls_node.body, qualname))
    return found

class DeadPrivateFunctionSiteFamily(ScanSiteFamily[RestatingSite, PrivateNameReads]):
    item_type = ScanModule
    @classmethod
    def facts(cls, parsed_module: ParsedModule) -> PrivateNameReads: return _private_name_reference_probe(parsed_module.module)
    @classmethod
    def sites(cls, parsed_module: ParsedModule) -> Iterator[RestatingSite]:
        if is_test_module_path(parsed_module.file_path): return
        for node in FunctionDefinition.within(parsed_module.module.body):
            if (name := node.name).startswith('_') and not (name.startswith('__') and name.endswith('__')) and not node.decorator_list: yield cls.site(parsed_module, node, name, name, (name,))

class DeadPrivateMethodSiteFamily(ScanSiteFamily[RestatingSite, PrivateNameReads]):
    item_type = DeadPrivateFunctionSiteFamily.item_type
    @classmethod
    def facts(cls, parsed_module: ParsedModule) -> PrivateNameReads: return DeadPrivateFunctionSiteFamily.facts(parsed_module)
    @classmethod
    def sites(cls, parsed_module: ParsedModule) -> Iterator[RestatingSite]:
        if is_test_module_path(parsed_module.file_path): return
        for qname, fn_node, direct_bases in _collect_private_methods(parsed_module.module.body):
            yield cls.site(parsed_module, cast(ast.stmt, fn_node), f'{qname}.{fn_node.name}', fn_node.name, (qname, fn_node.name, *direct_bases))

def _referenced_in_snapshot(snapshot, names: frozenset[str]) -> set[str]:
    probe = _PrivateHelperReferenceProbe(names)
    for mod in snapshot.module_nodes_by_file_path.values(): probe.visit(mod)
    return probe.referenced

class DeadPrivateFunctionDetector(ScanJoinedEscapeDetector[RestatingSite, PrivateNameReads, frozenset[str]], PrimaryEvidenceActionKeysMixin, SourceContextFindingRecipeSynthesizer, RefactorConcept):
    supports_focused_report_scope = True
    module_projection_family = DeadPrivateFunctionSiteFamily
    requires_evidence = True
    restated = RestatedFact(fact='The undecorated top-level private function has zero references (name loads, attribute reads, imports, or string literals) anywhere in the scanned repository: dead code left behind after refactoring.', owner='Live helper logic is owned by its callers or by a class in the domain family; unreferenced private helpers belong in git history, not in the module.', factoring='Delete the unreferenced private function (and any imports that become unused once it is removed).')
    finding_spec = restated.spec(PatternId.DEAD_PRIVATE_FUNCTION, 'Unreferenced private top-level function', 'live callers or deletion of dead private helpers', 'an undecorated non-dunder top-level `def _*` / `async def _*` in a non-test module whose name is never loaded, imported, accessed as an attribute, or named in a string literal anywhere in the scanned modules', (CapabilityTag.PROVENANCE, CapabilityTag.NOMINAL_IDENTITY), (ObservationTag.PARTIAL_VIEW,))
    @classmethod
    def focused_context_modules_by_family(cls, scope_context: FocusedCompactScopeContext) -> dict[type[CollectedFamily], frozenset[str] | None]:
        family = cls.module_projection_family
        declared, reads = (set(), set())
        for item in scope_context.target_items_by_family.get(family, ()):
            if isinstance(item, ScanModule):
                declared.update((s.group for s in item.sites))
                if isinstance(item.facts, PrivateNameReads): reads.update(item.facts.names)
        if not (rem := (declared - reads)): return {}
        search = re.compile('|'.join((*sorted(map(re.escape, rem)), '\\\\x', '\\\\u', '\\\\N\\{'))).search
        return {family: frozenset((m for m, src in scope_context.sources_by_mod.items() if search(src) is not None))}
    def joined(self, modules: Sequence[ScanModule[RestatingSite, PrivateNameReads]]) -> frozenset[str]: return frozenset((n for m in modules for n in m.facts.names))
    def restates(self, site: RestatingSite, context: frozenset[str]) -> bool: return site.group not in context
    def describe(self, sites: Sequence[RestatingSite], context: frozenset[str]) -> str: return f"{len(sites)} undecorated top-level private function(s) have zero references across the scan: {_listed((f'`{s.group}`' for s in sites))}."
    def synthesize_recipe_for_finding(self, finding: RefactorFinding, context: CodemodSelectorContext) -> FindingRecipeEvaluation:
        snapshot = context.execution_snapshot()
        candidates: list[tuple[str, str]] = []
        for ev in finding.evidence:
            if not (name := ev.symbol).startswith('_') or (name.startswith('__') and name.endswith('__')): return self.rejected_evaluation(f'target `{name}` is not a private top-level helper', (NeededInput.PROOF,))
            if (key := (ev.file_path, name)) not in candidates: candidates.append(key)
        if (refs := _referenced_in_snapshot(snapshot, frozenset((n for _, n in candidates)))): return self.rejected_evaluation(f"private helper(s) still referenced across full snapshot context: {', '.join(sorted(refs))}", (NeededInput.PROOF,))
        by_file: dict[str, list[str]] = {}
        for fp, name in candidates: by_file.setdefault(fp, []).append(name)
        selector = TargetSetExpressionSelector(include=tuple((SourceIndexTargetSelector(node_kinds=(AstTargetNodeKind.FUNCTION,), file_paths=(fp,), qualnames=tuple(ns)) for fp, ns in by_file.items())))
        if len((selected := selector.target_ids(context))) != len(candidates) or any((snapshot.source_index.target_by_id[tid].decorators for tid in selected)):
            return self.rejected_evaluation('every target must be one undecorated top-level function: ' + ', '.join((f'`{n}`' for _, n in candidates)), (NeededInput.PROOF,))
        return self.executable_evaluation(RefactorRecipe(recipe_id=f'delete-dead-private-function-{finding.stable_id}', reason=f'Delete unreferenced private helper(s) in {finding.evidence[0].file_path}', operations=(DeleteSelectedTargetsOperation(selector=selector, selection_count=SelectionCountExpectation(exact=len(candidates)), rationale='Delete unreferenced private helper(s): ' + ', '.join((f'`{n}`' for _, n in candidates)) + '.'),)))

class DeadPrivateMethodDetector(ScanJoinedEscapeDetector[RestatingSite, PrivateNameReads, tuple[frozenset[str], frozenset[str], frozenset[str]]], PrimaryEvidenceActionKeysMixin, SourceContextFindingRecipeSynthesizer, RefactorConcept):
    module_projection_family = DeadPrivateMethodSiteFamily
    requires_evidence = True
    restated = RestatedFact(fact='The private method has zero references (attribute reads, name loads, imports, or string literals) anywhere in the scanned repository: dead code left behind after refactoring.', owner='Live helper behavior is owned by its callers or by a class in the domain family; unreferenced private methods belong in git history, not in the class body.', factoring='Delete the unreferenced private method via `DeleteClassMemberOperation` (`nra codemod delete-member`).', operations=(DeleteClassMemberOperation,))
    finding_spec = restated.spec(PatternId.DEAD_PRIVATE_METHOD, 'Unreferenced private method', 'live callers or deletion of dead private methods (`nra codemod delete-member`)', 'an undecorated or `@staticmethod`/`@classmethod` non-dunder private method (`def _*`) on a non-Protocol class in a non-test module whose name is never loaded, imported, accessed as an attribute, or named in a string literal anywhere in the scanned modules', (CapabilityTag.PROVENANCE, CapabilityTag.NOMINAL_IDENTITY), (ObservationTag.PARTIAL_VIEW,))
    def joined(self, modules: Sequence[ScanModule[RestatingSite, PrivateNameReads]]) -> tuple[frozenset[str], frozenset[str], frozenset[str]]:
        referenced, defined = (set(), set())
        bases_by_cls: dict[str, set[str]] = {}
        for m in modules:
            referenced.update(m.facts.names)
            defined.update(m.facts.defined_classes)
            for cname, bases in m.facts.class_bases: bases_by_cls.setdefault(cname, set()).update(bases)
        external = {c for c, bs in bases_by_cls.items() if any((b not in defined for b in bs))}
        changed = True
        while changed:
            changed = False
            for c, bs in bases_by_cls.items():
                if c not in external and any((b in external for b in bs)):
                    external.add(c)
                    changed = True
        return (frozenset(referenced), frozenset(defined), frozenset(external))
    def restates(self, site: RestatingSite, context: tuple[frozenset[str], frozenset[str], frozenset[str]]) -> bool:
        referenced, defined, external = context
        return site.group not in referenced and all((b in defined and b not in external for b in site.detail[2:]))
    def describe(self, sites: Sequence[RestatingSite], context: tuple[frozenset[str], frozenset[str], frozenset[str]]) -> str: return f"{len(sites)} private method(s) have zero references across the scan: {_listed((f'`{s.symbol}`' for s in sites))}."
    def synthesize_recipe_for_finding(self, finding: RefactorFinding, context: CodemodSelectorContext) -> FindingRecipeEvaluation:
        snapshot = context.execution_snapshot()
        candidates: list[tuple[str, str, str]] = []
        for ev in finding.evidence:
            if '.' not in ev.symbol: return self.rejected_evaluation(f'target `{ev.symbol}` is not a qualified class method', (NeededInput.PROOF,))
            cq, mname = ev.symbol.rsplit('.', 1)
            if not mname.startswith('_') or mname.startswith('__'): return self.rejected_evaluation(f'target `{ev.symbol}` is not a non-dunder private method', (NeededInput.PROOF,))
            if (key := (ev.file_path, cq, mname)) not in candidates: candidates.append(key)
        if (refs := _referenced_in_snapshot(snapshot, frozenset((m for _, _, m in candidates)))): return self.rejected_evaluation(f"private method(s) still referenced across full snapshot context: {', '.join(sorted(refs))}", (NeededInput.PROOF,))
        recipe = RefactorRecipe(recipe_id=f'delete-dead-private-method-{finding.stable_id}', reason=f'Delete unreferenced private method(s) in {finding.evidence[0].file_path}')
        for fp, cq, mname in candidates:
            if len((tids := SourceIndexTargetSelector(node_kinds=(AstTargetNodeKind.CLASS,), file_paths=(fp,), qualnames=(cq,)).target_ids(context))) != 1:
                return self.rejected_evaluation(f'`{cq}` is not one class in {fp}', (NeededInput.PROOF,))
            recipe = recipe.with_proved_operation(DeleteClassMemberOperation(target=SourceRewriteTarget(target_id=tids[0], file_path=fp, qualname=cq), member_name=mname, rationale=f'Delete unreferenced private method `{cq}.{mname}`.'), context)
        return self.executable_evaluation(recipe)

__all__ = ('DeadPrivateFunctionDetector', 'DeadPrivateFunctionSiteFamily', 'DeadPrivateMethodDetector', 'DeadPrivateMethodSiteFamily', 'PrivateNameReads')
