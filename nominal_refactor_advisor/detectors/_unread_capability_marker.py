from __future__ import annotations
from nominal_refactor_advisor.relocation_escape_observations import scan_site_family
from nominal_refactor_advisor.restated_fact_observations import restating_site
import ast
import re
from abc import ABC
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, Generic, Protocol
from nominal_refactor_advisor.ast_tools import CollectedFamilyCacheContext, ParsedModule, ParsedModuleSet, collect_family_items
from nominal_refactor_advisor.class_index import CompactModuleClassProjection
from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import FindingRecipeEvaluation, RefactorRecipe
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.detectors._base import DetectorConfig
from nominal_refactor_advisor.detectors._relocation_escapes import ScanJoinedEscapeDetector
from nominal_refactor_advisor.detectors._restated_facts import RestatedFact, _listed
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.needed_input import NeededInput
from nominal_refactor_advisor.observation_shapes import RestatingSite
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.refactor_concepts import ClassFamilyAuthorityConcept
from nominal_refactor_advisor.refactors.class_base import CollapseIntermediateClassAuthorityOperation, DeleteUnusedBaseOperation, _INERT_EXTERNAL_BASES
from nominal_refactor_advisor.refactors.finding_recipes import PrimaryEvidenceActionKeysMixin, SourceContextFindingRecipeSynthesizer
from nominal_refactor_advisor.relocation_escape_observations import ScanModule, base_names, statements_after_docstring
from nominal_refactor_advisor.semantic_algebra import ObjectFamilyShape
from nominal_refactor_advisor.semantic_description_length import CompressionCertificate
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag
@dataclass(frozen=True)
class ClassHeader:
    name: str
    bases: tuple[str, ...]
@dataclass(frozen=True)
class ModuleNameUses:
    headers: tuple[ClassHeader, ...]
    read: tuple[str, ...]
@dataclass(frozen=True)
class MarkerNamesModule(ScanModule[RestatingSite, ModuleNameUses]): pass
_SKIP_READ_WALK_TYPES: tuple[type[ast.AST], ...] = (ast.Load, ast.Store, ast.Del, ast.Pass, ast.Break, ast.Continue, ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow, ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Is, ast.IsNot, ast.In, ast.NotIn, ast.And, ast.Or, ast.Not, ast.UAdd, ast.USub, ast.Invert)
_STMT_CONTAINER_TYPES: tuple[type[ast.AST], ...] = (ast.If, ast.For, ast.AsyncFor, ast.While, ast.With, ast.AsyncWith, ast.Try, ast.TryStar, ast.Match, ast.FunctionDef, ast.AsyncFunctionDef)
_INDENTED_CLASS_RE = re.compile('^[ \\t]+class ', re.MULTILINE)

def collect_module_class_headers(parsed_module: ParsedModule) -> tuple[ClassHeader, ...]:
    if 'class ' not in parsed_module.source: return ()
    headers: list[ClassHeader] = []
    stack: list[ast.AST] = list(parsed_module.module.body)
    while stack:
        if (node_type := type((node := stack.pop()))) is ast.ClassDef:
            assert isinstance(node, ast.ClassDef)
            headers.append(ClassHeader(node.name, base_names(node)))
            stack.extend(node.body)
        elif node_type in _STMT_CONTAINER_TYPES: stack.extend(ast.iter_child_nodes(node))
    return tuple(headers)

def _memberless_class_site_family_facts(parsed_module: ParsedModule) -> ModuleNameUses:
    headers: list[ClassHeader] = []
    names: set[str] = set()
    stack: list[ast.AST] = list(parsed_module.module.body)
    while stack:
        if (node_type := type((node := stack.pop()))) in _SKIP_READ_WALK_TYPES:
            continue
        if node_type is ast.Name:
            assert isinstance(node, ast.Name)
            names.add(node.id)
            continue
        if node_type is ast.Attribute:
            assert isinstance(node, ast.Attribute)
            names.add(node.attr)
            stack.append(node.value)
            continue
        if node_type is ast.Constant:
            assert isinstance(node, ast.Constant)
            if type((value := node.value)) is str and value.isidentifier():
                names.add(value)
            continue
        if node_type is ast.ClassDef:
            assert isinstance(node, ast.ClassDef)
            headers.append(ClassHeader(node.name, base_names(node)))
            stack.extend(node.body)
            stack.extend((kw.value for kw in node.keywords))
            stack.extend(node.decorator_list)
            continue
        if node_type is ast.Assign:
            assert isinstance(node, ast.Assign)
            if len(node.targets) == 1 and type((t := node.targets[0])) is ast.Name and (t.id == '__all__'):
                continue
        stack.extend(ast.iter_child_nodes(node))
    return ModuleNameUses(headers=tuple(headers), read=tuple(sorted(names)))
def _memberless_class_site_family_sites(parsed_module: ParsedModule) -> Iterator[RestatingSite]:
    for node in parsed_module.module.body:
        if isinstance(node, ast.ClassDef) and (not node.keywords) and (not node.decorator_list) and (len(node.bases) <= 1) and all((isinstance(base, ast.Name | ast.Attribute) for base in node.bases)) and all((isinstance(s, ast.Pass) for s in statements_after_docstring(node.body))):
            yield restating_site(parsed_module, node, node.name, node.name, base_names(node))
MemberlessClassSiteFamily = scan_site_family('MemberlessClassSiteFamily', _memberless_class_site_family_sites, _memberless_class_site_family_facts, item_type=MarkerNamesModule)

@dataclass(frozen=True)
class ClassNameUses:
    declarations: Counter[str]
    bases_by_class: dict[str, frozenset[str]]
    inheritors: Counter[str]
    read: frozenset[str]
    NEUTRAL_BASES: ClassVar[frozenset[str]] = frozenset({object.__name__, ABC.__name__, Generic.__name__, Protocol.__name__})
    def ancestors(self, name: str) -> frozenset[str]:
        seen: set[str] = set()
        pending = [name]
        while pending:
            for base in self.bases_by_class.get(pending.pop(), frozenset()):
                if base not in seen: seen.add(base); pending.append(base)
        return frozenset(seen)
    def is_unasked(self, name: str) -> bool: return self.declarations[name] == 1 and name not in self.read
    def lineage_is_unasked(self, name: str) -> bool: return all((anc in self.NEUTRAL_BASES or self.is_unasked(anc) for anc in self.ancestors(name)))

class UnreadCapabilityMarkerDetector(ScanJoinedEscapeDetector[RestatingSite, ModuleNameUses, ClassNameUses], PrimaryEvidenceActionKeysMixin, SourceContextFindingRecipeSynthesizer, ClassFamilyAuthorityConcept):
    supports_focused_report_scope = True
    module_projection_family = MemberlessClassSiteFamily
    def detect_focused_report_scope(self, modules: ParsedModuleSet, config: DetectorConfig, includes_path: Callable[[Path], bool]) -> list[RefactorFinding]:
        if not (target_modules := [m for m in modules if includes_path(m.path)]) or not (target_sites := tuple((site for m in target_modules for site in MemberlessClassSiteFamily.sites(m)))): return []
        compact_headers = CompactModuleClassProjection.from_modules(modules.modules)
        headers_list: list[ClassHeader] = []
        indented_candidates: list[tuple[ParsedModule, CompactModuleClassProjection]] = []
        for module, ch in zip(modules.modules, compact_headers):
            if _INDENTED_CLASS_RE.search(module.source) is not None: indented_candidates.append((module, ch))
            else: headers_list.extend((ClassHeader(c.simple_name, tuple((b.rsplit('.', 1)[-1] for b in c.declared_base_names))) for c in ch.classes))
        if indented_candidates:
            top_bases: dict[str, set[str]] = {}
            for h in headers_list: top_bases.setdefault(h.name, set()).update(h.bases)
            for _m, ch in indented_candidates:
                for c in ch.classes: top_bases.setdefault(c.simple_name, set()).update((b.rsplit('.', 1)[-1] for b in c.declared_base_names))
            interesting = {site.group for site in target_sites}
            frontier = list(interesting)
            while frontier:
                for b in top_bases.get(frontier.pop(), ()):
                    if b not in ClassNameUses.NEUTRAL_BASES and b not in interesting: interesting.add(b); frontier.append(b)
            interesting_re = re.compile('|'.join((re.escape(name) for name in sorted(interesting))))
            for module, ch in indented_candidates:
                if interesting_re.search(module.source) is not None: headers_list.extend(collect_module_class_headers(module))
                else: headers_list.extend((ClassHeader(c.simple_name, tuple((b.rsplit('.', 1)[-1] for b in c.declared_base_names))) for c in ch.classes))
        headers = tuple(headers_list)
        declarations = Counter((h.name for h in headers))
        bases_by_class = {h.name: frozenset(h.bases) for h in headers}
        inheritors = Counter((b for h in headers for b in h.bases))
        base_context = ClassNameUses(declarations=declarations, bases_by_class=bases_by_class, inheritors=inheritors, read=frozenset())
        if not (surviving := [site for site in target_sites if inheritors[site.group] > 0 and declarations[site.group] == 1 and all((anc in ClassNameUses.NEUTRAL_BASES or declarations[anc] == 1 for anc in base_context.ancestors(site.group)))]): return []
        needed_names = frozenset({s.group for s in surviving} | {anc for s in surviving for anc in base_context.ancestors(s.group) if anc not in ClassNameUses.NEUTRAL_BASES})
        name_pattern = re.compile('|'.join((re.escape(name) for name in sorted(needed_names))))
        candidate_modules = tuple((m for m in modules if name_pattern.search(m.source) is not None))
        CollectedFamilyCacheContext.preload_family_batches(candidate_modules, MemberlessClassSiteFamily)
        return self._normalize_findings(self.findings_from_sites(surviving, ClassNameUses(declarations=declarations, bases_by_class=bases_by_class, inheritors=inheritors, read=frozenset((r for m in candidate_modules for p in collect_family_items(m, MemberlessClassSiteFamily) for r in p.facts.read)))), config)
    def joined(self, modules: Sequence[ScanModule[RestatingSite, ModuleNameUses]]) -> ClassNameUses:
        headers = tuple((h for m in modules for h in m.facts.headers))
        return ClassNameUses(declarations=Counter((h.name for h in headers)), bases_by_class={h.name: frozenset(h.bases) for h in headers}, inheritors=Counter((b for h in headers for b in h.bases)), read=frozenset((name for m in modules for name in m.facts.read)))
    restated = RestatedFact(fact='The class has no members, other classes inherit it, and the scan names it nowhere but base lists: no isinstance or issubclass test, no registry query, no annotation. Inheriting it changes no lookup and answers no question, so the capability its name declares is implemented, if at all, by code this class does not own, and a class that lacks that code looks the same as one that has it.', owner='The owner of a capability is the class that carries its behaviour. A member-less marker is the owner of one fact, membership, and that fact exists when a consumer asks for it by this name.', factoring='Move the behaviour the name promises onto this class so every inheritor gets it and a class without the base visibly lacks it; or have the consumer that depends on the capability ask for it by this class. If neither exists, delete the class and its base-list entries.')
    finding_spec = restated.spec(PatternId.UNREAD_CAPABILITY_MARKER, 'Capability marker nothing asks about', "the capability's behaviour on the class that names it, or a consumer that asks for the class by name", "a module-level class whose body is at most a docstring, with no decorator, no class keyword and at most one base, declared once in the scan, inherited by at least one class, whose name and whose ancestors' names are read nowhere but base lists, every ancestor being scanned or neutral", (CapabilityTag.CAPABILITY_MARKER_IDENTITY, CapabilityTag.NOMINAL_IDENTITY), (ObservationTag.CLASS_FAMILY,))
    def restates(self, site: RestatingSite, context: ClassNameUses) -> bool: return context.inheritors[site.group] > 0 and context.is_unasked(site.group) and context.lineage_is_unasked(site.group)
    def describe(self, sites: Sequence[RestatingSite], context: ClassNameUses) -> str: return f"{len(sites)} class(es) with no members are named only in base lists: {_listed((f'`{site.group}` (inherited by {context.inheritors[site.group]})' for site in sites))}."
    def compression_certificate(self, sites: Sequence[RestatingSite], context: ClassNameUses) -> CompressionCertificate:
        return CompressionCertificate.from_object_family(manual_object_count=sum((1 + context.inheritors[site.group] for site in sites)), replacement_shape=ObjectFamilyShape(shared_objects=()), semantic_axes=tuple((site.group for site in sites)))
    requires_evidence = True
    def synthesize_recipe_for_finding(self, finding: RefactorFinding, context: CodemodSelectorContext) -> FindingRecipeEvaluation:
        snapshot = context.execution_snapshot()
        family_index, index = (snapshot.required_class_family_index, snapshot.overlap_class_index)
        operations: list[RepositorySourceReprovedOperation] = []
        for location in finding.evidence:
            if (marker_sym := index.symbol_for(file_path=location.file_path, qualname=location.symbol)) is None or marker_sym not in family_index.classes_by_symbol: return self.rejected_evaluation(f'`{location.symbol}` left the source', (NeededInput.PROOF,))
            marker_cls = family_index.classes_by_symbol[marker_sym]
            non_neutral = tuple((base for base in marker_cls.resolved_base_symbols if base not in _INERT_EXTERNAL_BASES))
            target = SourceRewriteTarget(file_path=marker_cls.file_path, qualname=marker_cls.qualname)
            if not non_neutral: operations.append(DeleteUnusedBaseOperation(target=target, rationale=f'Delete unread capability marker `{marker_cls.qualname}` and drop it from subclass base lists.'))
            elif len(non_neutral) == 1 and non_neutral[0] in family_index.classes_by_symbol:
                parent_cls = family_index.classes_by_symbol[non_neutral[0]]
                operations.append(CollapseIntermediateClassAuthorityOperation(target=target, replacement_base=SourceRewriteTarget(file_path=parent_cls.file_path, qualname=parent_cls.qualname), rationale=f'Collapse unread intermediate marker `{marker_cls.qualname}` into `{parent_cls.qualname}`.'))
            else: return self.rejected_evaluation(f"`{marker_cls.qualname}` inherits non-neutral base(s) {', '.join(non_neutral)}", (NeededInput.SOURCE_CHANGE,))
        recipe = RefactorRecipe(recipe_id=f'{finding.stable_id}-delete-unused-base', reason='Delete empty capability marker(s) that nothing queries and drop them from subclass headers.')
        for op in operations: recipe = recipe.with_proved_operation(op, context)
        return self.executable_evaluation(recipe)
__all__ = ('UnreadCapabilityMarkerDetector',)
