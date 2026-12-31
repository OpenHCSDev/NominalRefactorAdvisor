from __future__ import annotations
from nominal_refactor_advisor.relocation_escape_observations import scan_site_family
from nominal_refactor_advisor.restated_fact_observations import restating_site
from nominal_refactor_advisor.restated_fact_observations import site_family, restating_site
import ast
import builtins
import inspect
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from nominal_refactor_advisor.ast_projection import AstNameFamily, CallKeywords, ExpressionReference, iter_ast_preorder, visit_children
from nominal_refactor_advisor.ast_tools import CollectedFamily, CollectedFamilyCacheContext, ModuleSyntaxIndex, ParsedModule, ParsedModuleSet, collect_family_items, suspend_cyclic_gc
from nominal_refactor_advisor.builtin_calls import BuiltinCallName
from nominal_refactor_advisor.class_index import CompactClassFamilyIndex, CompactClassReferenceResolver, CompactIndexedClass, CompactModuleClassProjectionFamily, module_import_aliases, CompactModuleClassProjection
from nominal_refactor_advisor.class_mro import ClassMroAuthority, DeclaredBases
from nominal_refactor_advisor.codemod_runtime import FindingRecipeActionKey, FindingRecipeEvaluation, RefactorRecipe
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.codemod_selector_models import SelectionCountExpectation, SourceRewriteTarget
from nominal_refactor_advisor.codemod_target_selectors import SourceIndexTargetSelector, TargetSetExpressionSelector
from nominal_refactor_advisor.collection_algebra import sorted_tuple
from nominal_refactor_advisor.declared_root import DeclaredRoot
from nominal_refactor_advisor.detectors._base import CandidateFindingRenderer, CompactClassIndexMultiProjectionDetector, CompactClassRepositoryCandidateDetector, CompactClassRepositoryContext, CompactModuleProjectionDetectorMixin, CompactMultiModuleProjectionDetectorMixin, CompactMultiProjectionCandidateDetector, CompactProjectionGroups, ContextualGlobalCacheContract, DetectorConfig, FocusedCompactScopeContext, IssueDetector, PerModuleIssueDetector, RequireAnyTargetProjectionMixin, _contextual_global_rows_digest, _stable_context_signature_payload, _typed_family_items, finding_spec_template
from nominal_refactor_advisor.detectors._relocation_escapes import ScanJoinedEscapeDetector, is_test_module_path
from nominal_refactor_advisor.detectors._restated_facts import RestatedFact, SingleFamilyRestatedFactDetector, _listed
from nominal_refactor_advisor.foreign_family import FunctionDefinition, ast_within
from nominal_refactor_advisor.models import (
    AggregateSiteCountMetrics,
    MappingMetrics,
    RefactorFinding,
    RepeatedModuleExpressionMetrics,
)
from nominal_refactor_advisor.needed_input import NeededInput
from nominal_refactor_advisor.observation_families import ModuleExpressionShapeFamily, TypeTestModuleFamily
from nominal_refactor_advisor.observation_shapes import DeclaredClassScope, ModuleExpressionShape, RestatingSite, TypeTestModule, TypeTestShape
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.refactor_concepts import ClassFamilyAuthorityConcept, NominalBoundaryConcept, RefactorConcept
from nominal_refactor_advisor.refactors.class_overlap import source_rewrite_target
from nominal_refactor_advisor.refactors.collapse_mixin import CollapseSingleConsumerMixinOperation
from nominal_refactor_advisor.refactors.false_distinctions import ClassTargetFindingRecipeSynthesizer
from nominal_refactor_advisor.refactors.finding_recipes import FindingRecipeSynthesizer, PrimaryEvidenceActionKeysMixin, SourceContextFindingRecipeSynthesizer, SourceDesignLeadRecipeSynthesizer
from nominal_refactor_advisor.refactors.forgotten_capability import ForgottenCapabilityCandidate
from nominal_refactor_advisor.refactors.member_delete import DeleteClassMemberOperation
from nominal_refactor_advisor.refactors.omitted_optional_arg import OptionalKwargMethodCatalog, PassAvailableOptionalArgOperation, PassAvailableOptionalArgProof, _OptionalKwargMethod, _block_always_exits, _calls_in_statement_without_nested_defs, _collect_class_self_attrs, _explicit_keyword_names, _extract_target_names, _function_parameter_names, _header_calls, _is_class_or_static_method, _is_test_path, _none_narrowed_binding, _optional_none_kwonly_names, _reference_parts, _statement_assigned_targets
from nominal_refactor_advisor.refactors.owned_single_dispatch import OwnedSingleDispatchFindingRecipeSynthesizer
from nominal_refactor_advisor.refactors.repeated_leaf_mixin import HoistRepeatedLeafMixinOperation, RepeatedLeafMixinCandidate, _identity_discriminated_names, identity_discriminated_predicate, repeated_leaf_mixin_candidates
from nominal_refactor_advisor.refactors.repeated_literal_roster import RepeatedLiteralRosterFindingRecipeSynthesizer, is_inside_dynamic_class_factory_call
from nominal_refactor_advisor.refactors.repeated_module_expression import RepeatedModuleExpressionFindingRecipeSynthesizer
from nominal_refactor_advisor.refactors.severed_cooperative_super import _classify_method_body_default, _is_abstract_method
from nominal_refactor_advisor.refactors.sibling_override_block import MethodBindingKind
from nominal_refactor_advisor.refactors.target_deletion import DeleteSelectedTargetsOperation, _collect_private_helper_references
from nominal_refactor_advisor.relocation_escape_observations import ScanModule, base_names, qualified
from nominal_refactor_advisor.relocation_observations import scoped_definitions
from nominal_refactor_advisor.restated_fact_observations import RestatingSiteModule
from nominal_refactor_advisor.semantic_algebra import UndirectedGraph, VertexIndexEdge
from nominal_refactor_advisor.semantic_match import as_ast, base_simple_name, is_ast, statements_after_docstring
from nominal_refactor_advisor.source_identity import PythonSourcePathPolicy
from nominal_refactor_advisor.source_index import AstTargetNodeKind
from nominal_refactor_advisor.source_location import SourceLocation
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag
from nominal_refactor_advisor.value_expression import CompactValueExpression, LexicalValueReference
from pathlib import Path
from typing import ClassVar, Self, TypeVar, cast
from dataclasses import KW_ONLY
from nominal_refactor_advisor.relocation_escape_observations import ScanFactsT
from nominal_refactor_advisor.detectors._restated_facts import ContextT
from nominal_refactor_advisor.relocation_escape_observations import ScanSiteT

@dataclass(frozen=True)
class ShadowedSiblingMixinSite:
    subclass_file_path: str
    subclass_line: int
    subclass_qualname: str
    method_name: str
    base_file_path: str
    base_method_line: int
    base_qualname: str
    mixin_file_path: str
    mixin_method_line: int
    mixin_qualname: str
    _: KW_ONLY
    _fn_describe: object = None
    def describe(self): return self._fn_describe(self) if self._fn_describe is not None else f'`{self.subclass_qualname}.{self.method_name}` resolves in C3 MRO to base default `{self.base_qualname}.{self.method_name}` BEFORE sibling mixin `{self.mixin_qualname}.{self.method_name}`, silently disabling the mixin; have `{self.mixin_qualname}` inherit from `{self.base_qualname}` (or place it ahead of `{self.base_qualname}` in the base list).'
def FieldShadowedSiblingMixinSite(*args, **kwargs) -> ShadowedSiblingMixinSite: return ShadowedSiblingMixinSite(*args, _fn_describe=lambda self: f'`{self.subclass_qualname}.{self.method_name}` inherits dataclass field `{self.base_qualname}.{self.method_name}` which shadows sibling mixin method `{self.mixin_qualname}.{self.method_name}` at runtime (instance attribute hides callable); rename the field or the method.', **kwargs)
def AbstractMethodShadowedSiblingMixinSite(*args, **kwargs) -> ShadowedSiblingMixinSite: return ShadowedSiblingMixinSite(*args, _fn_describe=lambda self: f"`{self.subclass_qualname}.{self.method_name}` resolves in C3 MRO to `@abstractmethod` `{self.base_qualname}.{self.method_name}` BEFORE concrete sibling provider `{self.mixin_qualname}.{self.method_name}`, leaving `{self.method_name}` abstract at runtime (`TypeError: Can't instantiate`); place `{self.mixin_qualname}` (or its owning base) ahead of `{self.base_qualname}` in `{self.subclass_qualname}`'s base list.", **kwargs)
@dataclass(frozen=True)
class ClassMethodStubSite(RestatingSite):
    class_symbol: str
    method_name: str
    is_abstract: bool
    is_noop_stub: bool
    is_raise_only: bool
    is_property: bool = False
    is_default_literal_return: bool = False
    def is_concrete_implementation(self): return not self.is_abstract and (not self.is_raise_only)
    def is_shadowing_base_default(self): return self.is_noop_stub or self.is_raise_only or self.is_default_literal_return
    def is_shadowed_by_base_default(self, winner): return not self.is_raise_only if winner.is_raise_only else not self.is_shadowing_base_default()
_PROPERTY_DECORATOR_NAMES = frozenset({'property', 'cached_property'})
def _class_method_stub_projection_family_sites(parsed_module: ParsedModule) -> Iterator[ClassMethodStubSite]:
    if 'class ' not in parsed_module.source:
        return

    def _walk(stmts: Sequence[ast.stmt], class_stack: list[str]) -> Iterator[ClassMethodStubSite]:
        for node in stmts:
            if isinstance(node, ast.ClassDef):
                class_stack.append(node.name)
                yield from _walk(node.body, class_stack)
                class_stack.pop()
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and class_stack:
                class_symbol = f"{parsed_module.module_name}.{'.'.join(class_stack)}"
                is_noop, is_raise, is_lit = _classify_method_body_default(node)
                yield ClassMethodStubSite(file_path=parsed_module.file_path, lineno=node.lineno, symbol=f'{class_symbol}.{node.name}', group=class_symbol, detail=(node.name,), class_symbol=class_symbol, method_name=node.name, is_abstract=_is_abstract_method(node), is_noop_stub=is_noop, is_raise_only=is_raise, is_property=any((ast.unparse(dec).rsplit('.', 1)[-1] in _PROPERTY_DECORATOR_NAMES for dec in node.decorator_list)), is_default_literal_return=is_lit)
            elif isinstance(node, (ast.If, ast.Try, ast.TryStar, ast.With, ast.AsyncWith, ast.For, ast.AsyncFor, ast.While, ast.Match)):
                for child in ast.iter_child_nodes(node):
                    if isinstance(child, ast.stmt):
                        yield from _walk((child,), class_stack)
                    elif isinstance(child, (ast.ExceptHandler, ast.match_case)):
                        yield from _walk(child.body, class_stack)
    yield from _walk(parsed_module.module.body, [])
ClassMethodStubProjectionFamily = site_family('ClassMethodStubProjectionFamily', _class_method_stub_projection_family_sites, focused_report_local_only=False)
def _resolved_c3_mros(class_index: CompactClassFamilyIndex, symbols: Sequence[str] | None=None) -> dict[str, tuple[str, ...]]:
    authority = ClassMroAuthority(class_index.classes_by_symbol, DeclaredBases())
    return {symbol: tuple((decl.symbol for decl in authority.lookup_prefix(symbol))) or (symbol,) for symbol in (class_index.classes_by_symbol if symbols is None else symbols)}
def _is_overridden_in_subclasses(class_index: CompactClassFamilyIndex, winner: str, method_name: str, cache: dict[tuple[str, str], bool]) -> bool:
    if (cached := cache.get((key := (winner, method_name)))) is not None: return cached
    classes = class_index.classes_by_symbol
    found = any(((desc_cls := classes.get(desc)) is not None and method_name in desc_cls.method_names and method_name not in desc_cls.abstract_method_names for desc in class_index.descendant_symbols(winner)))
    cache[key] = found
    return found
def _overridden_in_subclasses(class_index: CompactClassFamilyIndex, c3_mros: dict[str, tuple[str, ...]]) -> set[tuple[str, str]]:
    overridden: set[tuple[str, str]] = set()
    classes = class_index.classes_by_symbol
    for sym, indexed in classes.items():
        if (concrete_methods := (frozenset(indexed.method_names) - frozenset(indexed.abstract_method_names))) and (mro := c3_mros.get(sym)) is not None:
            for ancestor in mro[1:]:
                if (anc_cls := classes.get(ancestor)) is not None and anc_cls.method_names: overridden.update(((ancestor, m) for m in concrete_methods.intersection(anc_cls.method_names)))
    return overridden
def _find_shadowed_sites_from_compact(class_index: CompactClassFamilyIndex, stub_modules: Sequence[RestatingSiteModule], *, candidate_symbols: Sequence[str] | None=None, precomputed_mros: Mapping[str, tuple[str, ...]] | None=None) -> tuple[ShadowedSiblingMixinSite, ...]:
    classes = class_index.classes_by_symbol
    methods_by_symbol: dict[str, dict[str, ClassMethodStubSite]] = defaultdict(dict)
    for mod in stub_modules:
        for site in mod.sites:
            if site.class_symbol in classes: methods_by_symbol[site.class_symbol][site.method_name] = site
    symbols_to_check = sorted(candidate_symbols) if candidate_symbols is not None else sorted(classes)
    c3_mros: Mapping[str, tuple[str, ...]] = precomputed_mros if precomputed_mros is not None else _resolved_c3_mros(class_index, symbols_to_check if candidate_symbols is not None else None)
    overridden_in_subclasses = None if candidate_symbols is not None else _overridden_in_subclasses(class_index, dict(c3_mros))
    overridden_cache: dict[tuple[str, str], bool] = {}
    sites: list[ShadowedSiblingMixinSite] = []
    for sym in symbols_to_check:
        if len((direct_bases := (indexed_sub := classes[sym]).resolved_base_symbols)) < 2 or len((ancestors := c3_mros.get(sym, (sym,))[1:])) < 2: continue
        own_methods = methods_by_symbol.get(sym, {})
        providers_by_method: dict[str, list[str]] = {}
        all_providers_by_method: dict[str, list[tuple[int, str, ClassMethodStubSite]]] = {}
        first_non_method_binding_idx: dict[str, int] = {}
        for anc_idx, ancestor in enumerate(ancestors):
            ancestor_methods = methods_by_symbol.get(ancestor, {})
            for method_name, method_site in ancestor_methods.items():
                if method_name.startswith('__') and method_name.endswith('__'): continue
                all_providers_by_method.setdefault(method_name, []).append((anc_idx, ancestor, method_site))
                if not method_site.is_abstract: providers_by_method.setdefault(method_name, []).append(ancestor)
            if (anc_cls := classes.get(ancestor)) is not None:
                for binding_name in anc_cls.member_binding_names:
                    if binding_name not in ancestor_methods: first_non_method_binding_idx.setdefault(binding_name, anc_idx)
        own_member_names = frozenset(own_methods) | indexed_sub.member_binding_names
        if not (indexed_sub.is_abstract or bool(indexed_sub.abstract_method_names) or 'affix' in indexed_sub.class_keyword_names or any((mn not in own_member_names and mn not in first_non_method_binding_idx and all((s.is_abstract for _, _, s in ap)) for mn, ap in all_providers_by_method.items()))):
            for method_name, all_providers in sorted(all_providers_by_method.items()):
                if method_name in own_member_names or len(all_providers) < 2: continue
                first_idx, first_anc, first_site = all_providers[0]
                if not first_site.is_abstract or ((eb := first_non_method_binding_idx.get(method_name)) is not None and eb < first_idx) or (first_cls := classes.get(first_anc)) is None: continue
                first_mro = frozenset(c3_mros.get(first_anc, (first_anc,)))
                for _, later_anc, later_site in all_providers[1:]:
                    if later_site.is_concrete_implementation() and later_anc not in first_mro and (later_cls := classes.get(later_anc)) is not None:
                        sites.append(AbstractMethodShadowedSiblingMixinSite(subclass_file_path=indexed_sub.file_path, subclass_line=indexed_sub.line, subclass_qualname=indexed_sub.qualname, method_name=method_name, base_file_path=first_cls.file_path, base_method_line=first_site.lineno, base_qualname=first_cls.qualname, mixin_file_path=later_cls.file_path, mixin_method_line=later_site.lineno, mixin_qualname=later_cls.qualname))
                        break
        direct_base_set = frozenset(direct_bases)
        direct_base_mros = tuple((frozenset(c3_mros.get(b, (b,))) for b in direct_bases))
        for method_name, providers in sorted(providers_by_method.items()):
            if method_name in own_methods or len(providers) < 2: continue
            winner = providers[0]
            if (winner_cls := classes.get(winner)) is None or not (winner_site := methods_by_symbol.get(winner, {})[method_name]).is_shadowing_base_default() or not (winner_cls.is_abstract or ((winner, method_name) in overridden_in_subclasses if overridden_in_subclasses is not None else _is_overridden_in_subclasses(class_index, winner, method_name, overridden_cache))): continue
            winner_mro = frozenset(c3_mros.get(winner, (winner,)))
            winner_is_indirect = winner not in direct_base_set
            winner_is_family_root = 'affix' in winner_cls.class_keyword_names
            for shadowed in providers[1:]:
                if shadowed in winner_mro or any((winner in bm and shadowed in bm for bm in direct_base_mros)) or (shadowed_cls := classes.get(shadowed)) is None or shadowed not in direct_base_set or (not winner_is_indirect and (not winner_is_family_root or 'affix' in shadowed_cls.class_keyword_names)) or not (shadowed_site := methods_by_symbol[shadowed][method_name]).is_shadowed_by_base_default(winner_site): continue
                sites.append(ShadowedSiblingMixinSite(subclass_file_path=indexed_sub.file_path, subclass_line=indexed_sub.line, subclass_qualname=indexed_sub.qualname, method_name=method_name, base_file_path=winner_cls.file_path, base_method_line=winner_site.lineno, base_qualname=winner_cls.qualname, mixin_file_path=shadowed_cls.file_path, mixin_method_line=shadowed_site.lineno, mixin_qualname=shadowed_cls.qualname))
                break
        field_providers: dict[str, list[str]] = {}
        for ancestor in ancestors:
            if (anc_cls := classes.get(ancestor)) is not None and (dc_decl := anc_cls.dataclass_declaration):
                for fd in dc_decl.fields:
                    if not (fd.name.startswith('__') and fd.name.endswith('__')): field_providers.setdefault(fd.name, []).append(ancestor)
        for field_name, field_ancestors in sorted(field_providers.items()):
            if field_name in own_methods or not (method_providers := providers_by_method.get(field_name)): continue
            matched = False
            for field_anc in field_ancestors:
                if (field_cls := classes.get(field_anc)) is None: continue
                field_mro = frozenset(c3_mros.get(field_anc, (field_anc,)))
                for method_anc in method_providers:
                    if method_anc == field_anc or method_anc in field_mro or field_anc in frozenset(c3_mros.get(method_anc, (method_anc,))) or (method_site := methods_by_symbol[method_anc][field_name]).is_property or method_site.is_abstract or (method_cls := classes.get(method_anc)) is None: continue
                    sites.append(FieldShadowedSiblingMixinSite(subclass_file_path=indexed_sub.file_path, subclass_line=indexed_sub.line, subclass_qualname=indexed_sub.qualname, method_name=field_name, base_file_path=field_cls.file_path, base_method_line=field_cls.line, base_qualname=field_cls.qualname, mixin_file_path=method_cls.file_path, mixin_method_line=method_site.lineno, mixin_qualname=method_cls.qualname))
                    matched = True
                    break
                if matched: break
    return tuple(sites)
class BaseMethodShadowsSiblingMixinDetector(CompactClassIndexMultiProjectionDetector, IssueDetector):
    detector_id = 'base_method_shadows_sibling_mixin'
    supports_focused_report_scope = True
    @classmethod
    def focused_context_modules_by_family(cls, scope_context: FocusedCompactScopeContext) -> dict[type[CollectedFamily], frozenset[str] | None]:
        class_index = scope_context.class_index
        classes = class_index.classes_by_symbol
        in_scope_paths = scope_context.target_file_paths
        authority = class_index.declared_mro_authority
        needed_symbols: set[str] = set()
        for sym, indexed in classes.items():
            if len(indexed.resolved_base_symbols) >= 2 and (indexed.file_path in in_scope_paths or any((anc in classes and classes[anc].file_path in in_scope_paths for anc in class_index.ancestor_symbols(sym)))) and len((mro_syms := (tuple((d.symbol for d in authority.lookup_prefix(sym))) or (sym,)))) >= 3 and any((anc in classes and classes[anc].file_path in in_scope_paths for anc in mro_syms)):
                needed_symbols.update(mro_syms)
        return {} if not needed_symbols else {ClassMethodStubProjectionFamily: scope_context.module_names_for_symbols(needed_symbols)}
    module_projection_families = (ClassMethodStubProjectionFamily, CompactModuleClassProjectionFamily)
    finding_spec = finding_spec_template(PatternId.BASE_METHOD_SHADOWS_SIBLING_MIXIN, 'Base no-op hook shadows sibling mixin override in C3 MRO (IMPL-12)', "A multiple-inheritance class inherits a concrete no-op base method earlier in C3 MRO than a sibling mixin's real implementation, where the base does not inherit from the mixin or call `super()` — silently turning the sibling mixin's override into dead code.", "have the sibling mixin inherit from the base class (or place the mixin before the base) so C3 MRO resolves the mixin's override first", 'MI class whose C3 MRO resolves a concrete method to a base no-op stub ahead of a sibling mixin', (CapabilityTag.MRO_ORDERING, CapabilityTag.PROVENANCE), (ObservationTag.CLASS_FAMILY,))
    def _findings_from_compact_projection_groups_context(self, projections_by_family: CompactProjectionGroups, context: object | None, config: DetectorConfig) -> list[RefactorFinding]:
        return [self.build_finding(site.describe(), (SourceLocation(site.subclass_file_path, site.subclass_line, f'{site.subclass_qualname}.{site.method_name}'), SourceLocation(site.base_file_path, site.base_method_line, f'{site.base_qualname}.{site.method_name}'), SourceLocation(site.mixin_file_path, site.mixin_method_line, f'{site.mixin_qualname}.{site.method_name}'))) for site in _find_shadowed_sites_from_compact(CompactClassFamilyIndex.require(context), ClassMethodStubProjectionFamily.modules_in(projections_by_family))]
_TRIVIAL_BASE_NAMES: frozenset[str] = frozenset({'object', 'ABC', 'Generic', 'NamedTuple', 'TypedDict', 'Enum', 'IntEnum', 'StrEnum', 'Flag', 'IntFlag', 'Exception', 'BaseException'})
_SAFE_METHOD_DECORATORS = frozenset((sub.decorator_name for sub in MethodBindingKind.__subclasses__() if sub.decorator_name))
@dataclass(frozen=True)
class PrivateNameReads:
    names: frozenset[str]
    defined_classes: frozenset[str] = frozenset()
    class_bases: tuple[tuple[str, tuple[str, ...]], ...] = ()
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
    for cls_node in ast_within(body, ast.ClassDef):
        if any((any((n.id == 'Protocol' for n in ast_within((sub,), ast.Name))) or any((a.attr == 'Protocol' for a in ast_within((sub,), ast.Attribute))) for base in cls_node.bases for sub in ast.walk(base))): continue
        qualname = f'{prefix}.{cls_node.name}' if prefix else cls_node.name
        direct_bases = _non_trivial_bases(cls_node.bases)
        found.extend(((qualname, fn, direct_bases) for fn in ast_within(cls_node.body, FunctionDefinition) if fn.name.startswith('_') and not fn.name.startswith('__') and all((len((ns := tuple(ast_within((dec,), ast.Name)))) == 1 and ns[0].id in _SAFE_METHOD_DECORATORS for dec in fn.decorator_list))))
        found.extend(_collect_private_methods(cls_node.body, qualname))
    return found
def _dead_private_function_site_family_facts(parsed_module: ParsedModule) -> PrivateNameReads:
    return _private_name_reference_probe(parsed_module.module)
def _dead_private_function_site_family_sites(parsed_module: ParsedModule) -> Iterator[RestatingSite]:
    if is_test_module_path(parsed_module.file_path):
        return
    for node in ast_within(parsed_module.module.body, FunctionDefinition):
        if (name := node.name).startswith('_') and (not (name.startswith('__') and name.endswith('__'))) and (not node.decorator_list):
            yield restating_site(parsed_module, node, name, name, (name,))
DeadPrivateFunctionSiteFamily = scan_site_family('DeadPrivateFunctionSiteFamily', _dead_private_function_site_family_sites, _dead_private_function_site_family_facts, item_type=ScanModule)
def _dead_private_method_site_family_facts(parsed_module: ParsedModule) -> PrivateNameReads:
    return DeadPrivateFunctionSiteFamily.facts(parsed_module)
def _dead_private_method_site_family_sites(parsed_module: ParsedModule) -> Iterator[RestatingSite]:
    if is_test_module_path(parsed_module.file_path):
        return
    for qname, fn_node, direct_bases in _collect_private_methods(parsed_module.module.body):
        yield restating_site(parsed_module, cast(ast.stmt, fn_node), f'{qname}.{fn_node.name}', fn_node.name, (qname, fn_node.name, *direct_bases))
DeadPrivateMethodSiteFamily = scan_site_family('DeadPrivateMethodSiteFamily', _dead_private_method_site_family_sites, _dead_private_method_site_family_facts, item_type=DeadPrivateFunctionSiteFamily.item_type)
def _referenced_in_snapshot(snapshot, names: frozenset[str]) -> set[str]: return _collect_private_helper_references(snapshot.module_nodes_by_file_path.values(), names)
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
@dataclass(frozen=True)
class TargetContextFacts:
    declared_methods: frozenset[str]
    nonempty_first_arg_methods: frozenset[str]
def _empty_collection_probe(node: ast.AST):
    match node:
        case ast.Tuple(): return len(node.elts) == 0
        case ast.List(): return len(node.elts) == 0
        case _: return False
def _with_call_arg_probe(node: ast.AST):
    if (node := as_ast(node, ast.Call)) is None: return (None, '', False)
    _r_call: ast.Call | None = None
    return (_r_call, '', False) if not node.args or not (projection := ExpressionReference.decoded(node.func).attribute_projection) else (node, projection[1], _empty_collection_probe(node.args[0]))
def _target_context_visitor(_root):
    _s_declared = set()
    _s_nonempty = set()
    _s_empty_calls = []
    def _h__inspect_with(node: ast.With | ast.AsyncWith):
        for item in node.items:
            _probe_call, _probe_method_name, _probe_first_arg_empty = _with_call_arg_probe(item.context_expr)
            if _probe_call and _probe_method_name:
                if _probe_first_arg_empty: _s_empty_calls.append((_probe_call, _probe_method_name))
                else: _s_nonempty.add(_probe_method_name)
        visit_children(node, _visit)
    def _visit(_node):
        match _node:
            case ast.ClassDef() as node:
                _s_declared.update((fn.name for fn in ast_within(node.body, FunctionDefinition) if not fn.name.startswith('_')))
                visit_children(node, _visit)
            case ast.With() as node: _h__inspect_with(node)
            case ast.AsyncWith() as node: _h__inspect_with(node)
            case _: visit_children(_node, _visit)
    _visit(_root)
    return (_s_declared, _s_empty_calls, _s_nonempty)
def _empty_literal_target_call_site_family_facts(parsed_module: ParsedModule) -> TargetContextFacts:
    if 'class ' not in (source := parsed_module.source) and 'with ' not in source:
        return TargetContextFacts(frozenset(), frozenset())
    _visitor_declared, _, _visitor_nonempty = _target_context_visitor(parsed_module.module)
    return TargetContextFacts(frozenset(_visitor_declared), frozenset(_visitor_nonempty))
def _empty_literal_target_call_site_family_sites(parsed_module: ParsedModule) -> Iterator[RestatingSite]:
    if is_test_module_path(parsed_module.file_path) or 'with ' not in parsed_module.source:
        return
    _, _visitor_empty_calls, _ = _target_context_visitor(parsed_module.module)
    for call_node, method_name in _visitor_empty_calls:
        yield restating_site(parsed_module, call_node, method_name, method_name, (ast.unparse(call_node),))
EmptyLiteralTargetCallSiteFamily = scan_site_family('EmptyLiteralTargetCallSiteFamily', _empty_literal_target_call_site_family_sites, _empty_literal_target_call_site_family_facts, item_type=ScanModule)
class EmptyLiteralTargetCallDetector(ScanJoinedEscapeDetector[RestatingSite, TargetContextFacts, frozenset[str]]):
    module_projection_family = EmptyLiteralTargetCallSiteFamily
    supports_focused_report_scope = True
    @classmethod
    def focused_context_modules_by_family(cls, scope_context: FocusedCompactScopeContext) -> Mapping[type[CollectedFamily], frozenset[str] | None] | None:
        if not (target_sites := tuple((site for item in scope_context.target_items_by_family.get(EmptyLiteralTargetCallSiteFamily, ()) if isinstance(item, ScanModule) for site in item.sites))): return {}
        target_methods = frozenset((site.group for site in target_sites))
        req_mods = set(scope_context.target_module_names)
        for mod_name, source in scope_context.sources_by_mod.items():
            if mod_name not in req_mods and ('class ' in source or 'with ' in source) and any((name in source for name in target_methods)): req_mods.add(mod_name)
        return {EmptyLiteralTargetCallSiteFamily: frozenset(req_mods)}
    def joined(self, modules: Sequence[ScanModule[RestatingSite, TargetContextFacts]]) -> frozenset[str]:
        declared: set[str] = set()
        nonempty: set[str] = set()
        for module in modules:
            declared.update(module.facts.declared_methods)
            nonempty.update(module.facts.nonempty_first_arg_methods)
        return frozenset(declared & nonempty)
    restated = RestatedFact(fact='This `with` call passes an empty literal `()` or `[]` as the target collection to a policy/context method whose sibling callers pass real target objects, silently turning the scope into a no-op (IMPL-10).', owner='The target objects (or their target-slot capability mixin) belong in the first argument, and the policy should reject empty targets at entry.', factoring='Pass the owned target module(s)/object(s) to the context manager and inherit the required target-slot capability mixin on the target class. Template: `class TargetModel(ProvidesCompileTargetSlots, BaseModel): ...` and `with policy.active((model,), device): ...`.')
    finding_spec = restated.spec(PatternId.EMPTY_LITERAL_TARGET_CALL, 'Empty literal target collection passed to policy context', 'owned target objects passed to the context manager with target-slot capability inherited', '`with obj.method((), ...)` passes empty collection literal where sibling call sites pass non-empty targets', (CapabilityTag.FAIL_LOUD_CONTRACTS, CapabilityTag.PROVENANCE), (ObservationTag.PARTIAL_VIEW, ObservationTag.BUILDER_CALL))
    def describe(self, sites: Sequence[RestatingSite], context: frozenset[str]) -> str: return f"{len(sites)} `with` scope(s) pass an empty literal target collection ({_listed((f'`{site.detail[0]}`' for site in sites))}) where sibling callers pass real targets — silently disabling the policy."

    def restates(self, site, context): return site.group in context

    def restater_of(self, site, context): return (site.file_path, '', '')
T = TypeVar('T')
DIVERGENCE_LISTING_LIMIT = 8
_UNAMBIGUOUS_JIT_KERNEL_DECORATORS = AstNameFamily.from_names(frozenset({'njit', 'guvectorize', 'cfunc', 'stencil'}))
_QUALIFIED_JIT_KERNEL_DECORATORS: frozenset[str] = frozenset({'numba.jit', 'numba.njit', 'numba.vectorize', 'numba.guvectorize', 'numba.cfunc', 'numba.stencil', 'numba.cuda.jit', 'triton.jit', 'jax.jit', 'taichi.kernel'})
_EXPRESSION_KEY_TOKEN_RE = re.compile("(?:attr|id)='([^']+)'")
def _resolved_decorator_name(decorator: ast.expr, import_aliases: Mapping[str, str]) -> str:
    chain = ExpressionReference.decoded((decorator.func if isinstance(decorator, ast.Call) else decorator)).attribute_chain
    return '.'.join((import_aliases.get(chain[0], chain[0]), *chain[1:])) if chain else ''
def _jit_kernel_function_indices(module: ParsedModule, index: ModuleSyntaxIndex) -> frozenset[int]:
    decorated = [(fn_index, tuple(fn_node.decorator_list)) for fn_index, fn_node in (*index.indexed_nodes_of_type(ast.FunctionDef), *index.indexed_nodes_of_type(ast.AsyncFunctionDef)) if fn_node.decorator_list]
    if not decorated: return frozenset()
    aliases = module_import_aliases(module)
    return frozenset((fn_index for fn_index, decorators in decorated if any((_UNAMBIGUOUS_JIT_KERNEL_DECORATORS.matches(d) or _resolved_decorator_name(d, aliases) in _QUALIFIED_JIT_KERNEL_DECORATORS for d in decorators))))
class LongConditionFactoringLeadDetector(PerModuleIssueDetector, SourceDesignLeadRecipeSynthesizer):
    source_change_reason = 'trace each boolean term to its owner and fold into a named method or rule family while preserving short-circuit order and effects'
    finding_spec = finding_spec_template(PatternId.SOURCE_BACKED_CONDITION_LEAD, 'Long boolean decision splits an owned predicate across inline terms', "A long decision usually restates an owned state check, probes another object's state, or fuses independent rules into one anonymous boolean. Trace the terms to their owner and replace with a named method or rule family while preserving Python's short-circuit order and effects.", 'collapse into an owned method or rule family once short-circuit order and effects are traced', 'three or more direct boolean terms in one original if/while decision test', (CapabilityTag.PROVENANCE,), (ObservationTag.PARTIAL_VIEW,))

    def _findings_for_module(self, module: ParsedModule, config: DetectorConfig) -> list[RefactorFinding]:
        index = module.syntax_index
        jit_functions = _jit_kernel_function_indices(module, index)
        findings: list[RefactorFinding] = []
        for node_index, node in sorted((*index.indexed_nodes_of_type(ast.If), *index.indexed_nodes_of_type(ast.While))):
            if jit_functions and any((fi in jit_functions for fi in index.scopes[index.scope_ids[node_index]].function_node_indices)) or not isinstance((test := node.test), ast.BoolOp) or len(test.values) < 3: continue
            symbol = index.lexical_symbol(node_index)
            original_terms = tuple((module.source_segment(term) or ast.unparse(term) for term in test.values))
            op_name = 'and' if isinstance(test.op, ast.And) else 'or'
            findings.append(self.build_finding(f'decision in {symbol} has {len(original_terms)} direct {op_name} terms in source order {original_terms}; trace the owning class and fold into a named method or rule family while preserving short-circuit effects.', (SourceLocation(module.file_path, node.lineno, symbol),)))
        return findings
@dataclass(frozen=True)
class RepeatedLiteralRosterMetrics(AggregateSiteCountMetrics):
    module_name: str
    container_kind: str
    literals: tuple[str, ...]
    def aggregate_identity_key(self): return f'roster={self.module_name}:{self.container_kind}:{self.literals!r}'
    def action_key_child_subject(self): return f'{self.container_kind}:{self.literals!r}'
class RepeatedLiteralRosterLeadDetector(RepeatedLiteralRosterFindingRecipeSynthesizer, PerModuleIssueDetector):
    finding_spec = finding_spec_template(PatternId.SOURCE_BACKED_ROSTER_LEAD, 'Repeated literal roster duplicates membership outside its owner', 'Identical local literal containers restate one family, capability, or schema across sites. Derive them from the owning family or hoist them to one declared constant.', 'derive from the owning family or hoist to one shared constant', 'two or more literal string containers of at least three values (at least two distinct) with identical values and container kind within a module', (CapabilityTag.PROVENANCE,), (ObservationTag.PARTIAL_VIEW,))

    @staticmethod
    def _enclosing_top_stmt_index(module: ParsedModule, node: ast.AST, top_stmt_indices: dict[ast.stmt, int]) -> tuple[int, bool]:
        parent_by_node = module.syntax_index.parent_by_node
        current: ast.AST = node
        hops = 0
        while (parent := parent_by_node.get(current)) is not None:
            if parent in top_stmt_indices: return (top_stmt_indices[parent], hops >= 1)
            current = parent
            hops += 1
        return (-1, False)

    def _findings_for_module(self, module: ParsedModule, config: DetectorConfig) -> list[RefactorFinding]:
        index = module.syntax_index
        assignments: set[ast.AST] = {*(n for _, n in index.indexed_nodes_of_type(ast.Assign)), *(n for _, n in index.indexed_nodes_of_type(ast.AnnAssign))}
        allowed: set[ast.AST] = assignments | {*(n for _, n in index.indexed_nodes_of_type(ast.Import)), *(n for _, n in index.indexed_nodes_of_type(ast.ImportFrom))}
        body = module.module.body[1:] if ast.get_docstring(module.module, clean=False) is not None else module.module.body
        is_data_doc = any((s in assignments for s in body)) and all((s in allowed for s in body))
        top_stmt_indices = {stmt: idx for idx, stmt in enumerate(module.module.body)}
        literal_slices = {sub.slice for _, sub in index.indexed_nodes_of_type(ast.Subscript) if ExpressionReference.decoded(sub.value).terminal_name == 'Literal'}
        groups: dict[tuple[str, tuple[str, ...]], list[tuple[SourceLocation, int, bool]]] = defaultdict(list)
        for node_index, node in sorted((*index.indexed_nodes_of_type(ast.Set), *index.indexed_nodes_of_type(ast.Tuple), *index.indexed_nodes_of_type(ast.List))):
            if node in literal_slices or len((values := node.elts)) < 2 or (not all((isinstance(v, ast.Constant) and isinstance(v.value, str) for v in values))) or is_inside_dynamic_class_factory_call(node, index.parent_by_node.get): continue
            literals = tuple((v.value for v in values))
            if len((distinct := set(literals))) < 2: continue
            if isinstance(node, ast.Set):
                if len(distinct) != len(literals): continue
                literals = tuple(sorted(literals))
            kind = type(node).__name__
            stmt_idx, is_nested = self._enclosing_top_stmt_index(module, node, top_stmt_indices)
            groups[kind, literals].append((SourceLocation(module.file_path, node.lineno, index.lexical_symbol(node_index)), stmt_idx, is_nested))
        findings: list[RefactorFinding] = []
        for (kind, literals), entries in groups.items():
            if len(entries) < 2 or (is_data_doc and all((n for _, _, n in entries)) and (len({si for _, si, _ in entries}) == 1)): continue
            sites = tuple((loc for loc, _, _ in entries))
            findings.append(self.build_finding(f'{module.path} repeats {kind} literals {literals} at original source lines {tuple((s.line for s in sites))}; classify as family, capability, schema or unrelated and collapse into one declared owner or constant.', sites, metrics=RepeatedLiteralRosterMetrics(site_count=len(sites), module_name=module.module_name, container_kind=kind, literals=literals)))
        return findings
class RepeatedModuleExpressionLeadDetector(RequireAnyTargetProjectionMixin, RepeatedModuleExpressionFindingRecipeSynthesizer, CompactModuleProjectionDetectorMixin[ModuleExpressionShape], ContextualGlobalCacheContract):
    module_projection_family = ModuleExpressionShapeFamily
    supports_focused_report_scope = True
    finding_spec = finding_spec_template(PatternId.SOURCE_BACKED_MODULE_EXPRESSION_LEAD, 'Repeated module expression duplicates one owned value across sites', 'An expression computed only from imported modules and constants, written out at several sites, restates one value each time. Hoist it to one named declaration owned by the domain concept.', 'hoist repeated module expression to one shared declaration', 'one maximal expression over imported-module attributes and constants at or above the configured site count across the scanned modules', (CapabilityTag.PROVENANCE,), (ObservationTag.PARTIAL_VIEW,))

    @classmethod
    def focused_context_modules_by_family(cls, scope_context: FocusedCompactScopeContext) -> Mapping[type[CollectedFamily], frozenset[str] | None] | None:
        if not (target_shapes := tuple((s for s in scope_context.target_items_by_family.get(ModuleExpressionShapeFamily, ()) if isinstance(s, ModuleExpressionShape)))): return {}
        token_groups = tuple((tuple(dict.fromkeys(_EXPRESSION_KEY_TOKEN_RE.findall(k))) for k in frozenset((s.expression_key for s in target_shapes))))
        req_mods = set(scope_context.target_module_names)
        for mod_name, source in scope_context.sources_by_mod.items():
            if mod_name not in req_mods and any((tokens and all((tok in source for tok in tokens)) for tokens in token_groups)): req_mods.add(mod_name)
        return {ModuleExpressionShapeFamily: frozenset(req_mods)}

    @classmethod
    def context_signature(cls, modules: ParsedModuleSet, config: DetectorConfig) -> str:
        shapes = tuple((s for m in modules for s in _typed_family_items(m, ModuleExpressionShapeFamily, ModuleExpressionShape)))
        return _contextual_global_rows_digest(cls, sorted(((repr(_stable_context_signature_payload(s.expression_key)), repr(_stable_context_signature_payload(s))) for s in shapes)))

    def _findings_from_compact_projections(self, projections: Sequence[ModuleExpressionShape], config: DetectorConfig) -> list[RefactorFinding]:
        groups: dict[str, list[ModuleExpressionShape]] = defaultdict(list)
        for shape in projections: groups[shape.expression_key].append(shape)
        findings: list[RefactorFinding] = []
        for shapes in groups.values():
            if len(shapes) < config.min_repeated_module_expression_sites: continue
            sites = sorted(shapes, key=lambda s: (s.file_path, s.lineno))
            modules = {s.file_path for s in sites}
            findings.append(self.build_finding(f'`{sites[0].expression_text}` is written out at {len(sites)} sites in {len(modules)} module(s); declare one shared owner for this value and import it instead of repeating the expression.', tuple((SourceLocation(s.file_path, s.lineno, s.symbol) for s in sites)), metrics=RepeatedModuleExpressionMetrics(site_count=len(sites), expression_key=sites[0].expression_key, module_count=len(modules))))
        return findings
@dataclass(frozen=True)
class ForeignTypeCohortMetrics(AggregateSiteCountMetrics):
    foreign_owner: str
    module_count: int
    type_names: tuple[str, ...]

    def aggregate_identity_key(self) -> str:
        return f'{self._foreigntypeswitchmetrics_aggregate_identity_key()};types={self.type_names!r}'

    def _foreigntypeswitchmetrics_aggregate_identity_key(self):
        return f'foreign_owner={self.foreign_owner}'
def _counted_list(entries: Sequence[tuple[T, int]], render: Callable[[T], str], noun: str) -> str:
    shown = entries[:DIVERGENCE_LISTING_LIMIT]
    text = '; '.join((f'{render(item)} x{count}' for item, count in shown))
    return f'{text}; and {hidden} more {noun}' if (hidden := (len(entries) - len(shown))) else text
def _type_set_text(type_set: tuple[str, ...]) -> str:
    return '`' + ' | '.join(type_set) + '`'
@dataclass(frozen=True)
class ForeignClassRelations:
    twins_by_name: Mapping[str, frozenset[str]]
    classes_by_name: Mapping[str, type]
    unresolved_names: frozenset[str]

    @classmethod
    def from_type_sets(cls, type_sets: Iterable[tuple[str, ...]]) -> Self:
        names = {name for ts in type_sets for name in ts}
        classes_by_name: dict[str, type] = {}
        names_by_shape: dict[tuple[object, ...], set[str]] = defaultdict(set)
        for name in names:
            mod_name, _, attr = name.rpartition('.')
            if (mod := sys.modules.get(mod_name)) is not None and isinstance((declared := vars(mod).get(attr)), type):
                classes_by_name[name] = declared
                if (mfields := vars(declared).get('__match_args__', ())):
                    names_by_shape[(declared.__bases__, mfields, tuple(((fn, repr(ft)) for fn, ft in inspect.get_annotations(declared).items())))].add(name)
        return cls({n: frozenset(ns - {n}) for ns in names_by_shape.values() if len(ns) > 1 for n in ns}, classes_by_name, frozenset(names - classes_by_name.keys()))

    def groups(self, sites: tuple[TypeTestShape, ...]) -> tuple[tuple[TypeTestShape, ...], ...]:
        if self.unresolved_names: return (sites,)
        classes: list[type] = []
        positions: dict[int, int] = {}
        for declared in self.classes_by_name.values():
            if id(declared) not in positions:
                positions[id(declared)] = len(classes)
                classes.append(declared)
        cedges: set[VertexIndexEdge] = set()
        for idx, declared in enumerate(classes):
            for base in declared.__bases__:
                if base is object: continue
                if id(base) not in positions:
                    positions[id(base)] = len(classes)
                    classes.append(base)
                cedges.add(VertexIndexEdge.from_indices(idx, positions[id(base)]))
        nominal_families = {id(d): ci for ci, comp in enumerate(UndirectedGraph(tuple(classes), tuple(cedges)).connected_components) for d in comp}
        first_by_id: dict[object, int] = {}
        edges: set[VertexIndexEdge] = set()
        for idx, site in enumerate(sites):
            identities: list[object] = list(site.type_names)
            if site.subject: identities.append((site.file_path, site.symbol, site.subject))
            identities.extend((nominal_families[id(self.classes_by_name[n])] for n in site.type_names))
            edges.update((VertexIndexEdge.from_indices(first, idx) for ident in identities if (first := first_by_id.setdefault(ident, idx)) != idx))
        return UndirectedGraph(sites, tuple(edges)).connected_components

    def misses(self, type_sets: Iterable[tuple[str, ...]]) -> tuple[tuple[tuple[str, ...], tuple[str, ...]], ...]:
        return tuple(((ts, missing) for ts in sorted(type_sets) if (missing := sorted_tuple({t for n in ts for t in self.twins_by_name.get(n, ())} - set(ts)))))
class ForeignTypeSwitchDetector(CompactMultiModuleProjectionDetectorMixin, IssueDetector, SourceDesignLeadRecipeSynthesizer):
    source_change_reason = 'decide whether these foreign type tests form a closed domain family and assign an owner in source'
    module_projection_families = (TypeTestModuleFamily, CompactModuleClassProjectionFamily)
    supports_focused_report_scope = True
    finding_spec = finding_spec_template(PatternId.FOREIGN_TYPE_SWITCH_LEAD, 'Foreign type tests raise a family-ownership question', 'Several sites test related foreign classes or have unavailable class-relation evidence. Determine the admitted domain and its boundary owner before treating the tests as one closed family.', 'trace the admitted foreign domain and its owner; closedness and migration remain OPEN', 'foreign type tests connected by a tested class, lexical subject or known non-object ancestor; unavailable declarations remain an OPEN namespace lead', (CapabilityTag.PROVENANCE,), (ObservationTag.PARTIAL_VIEW,))

    @classmethod
    def focused_context_modules_by_family(cls, scope_context: FocusedCompactScopeContext) -> Mapping[type[CollectedFamily], frozenset[str] | None] | None:
        scope = DeclaredClassScope(tuple(scope_context.sources_by_mod))
        repo_roots = {r for p in scope_context.roots if (r := DeclaredRoot.enclosing_repo_root(p)) is not None}
        if not repo_roots: repo_roots = {r for fp in scope_context.target_file_paths if (r := DeclaredRoot.enclosing_repo_root(Path(fp))) is not None}
        local_cache: dict[str, bool] = {}

        def _is_external(owner: str) -> bool:
            if not owner: return False
            if (cached := local_cache.get(owner)) is None:
                cached = any((DeclaredRoot.module_file(r, owner) is not None for r in repo_roots))
                local_cache[owner] = cached
            return not cached
        target_owners = {owner for item in scope_context.target_items_by_family.get(TypeTestModuleFamily, ()) if isinstance(item, TypeTestModule) for shape in item.sites if len(shape.owners) == 1 and shape.is_foreign_to(scope) and _is_external((owner := next(iter(shape.owners))))}
        if not target_owners: return {}
        builtins_owner = builtins.__name__
        needs_builtins = builtins_owner in target_owners
        owner_tokens = sorted({o.partition('.')[0] for o in target_owners if o != builtins_owner})
        owner_re = re.compile('\\b(?:' + '|'.join((re.escape(t) for t in owner_tokens)) + ')\\b') if owner_tokens else None
        test_tokens = (BuiltinCallName.ISINSTANCE.value, BuiltinCallName.ISSUBCLASS.value, f'{BuiltinCallName.TYPE.value}(', 'match ')
        req_mods = set(scope_context.target_module_names)
        for mod_name, source in scope_context.sources_by_mod.items():
            if mod_name not in req_mods and any((t in source for t in test_tokens)) and (needs_builtins or (owner_re is not None and owner_re.search(source) is not None)): req_mods.add(mod_name)
        return {TypeTestModuleFamily: frozenset(req_mods)}

    def _findings_from_compact_projection_groups_context(self, projections_by_family: CompactProjectionGroups, context: object | None, config: DetectorConfig) -> list[RefactorFinding]:
        tt_mods = TypeTestModuleFamily.modules_in(projections_by_family)
        scope = DeclaredClassScope(tuple((p.module_name for p in CompactModuleClassProjectionFamily.modules_in(projections_by_family))))
        repo_roots = {r for p in tt_mods for s in p.sites[:1] if (r := DeclaredRoot.enclosing_repo_root(Path(s.file_path))) is not None}
        groups: dict[str, list[TypeTestShape]] = defaultdict(list)
        for proj in tt_mods:
            for shape in proj.sites:
                if len(shape.owners) == 1 and shape.is_foreign_to(scope) and (owner := next(iter(shape.owners))) and (not any((DeclaredRoot.module_file(r, owner) is not None for r in repo_roots))): groups[owner].append(shape)
        findings: list[RefactorFinding] = []
        for owner, shapes in groups.items():
            rels = ForeignClassRelations.from_type_sets((s.type_names for s in shapes))
            findings.extend((f for cohort in rels.groups(tuple(shapes)) if (f := self._finding_from_group(owner, cohort, rels, config)) is not None))
        return findings

    def _finding_from_group(self, owner: str, shapes: tuple[TypeTestShape, ...], relations: ForeignClassRelations, config: DetectorConfig) -> RefactorFinding | None:
        if len(shapes) < config.min_foreign_type_switch_sites: return None
        sites = sorted(shapes, key=lambda s: (s.file_path, s.lineno))
        type_sets = Counter((s.type_names for s in sites))
        modules = {s.file_path for s in sites}
        lines = [f'{len(sites)} type tests (isinstance/issubclass, class patterns, type(x) is C) in {len(modules)} module(s) test classes of `{owner}`, which this repository does not declare. Type sets seen: ' + _counted_list(type_sets.most_common(), _type_set_text, 'type sets') + '. Closedness, the admitted domain and its boundary owner remain OPEN.']
        if relations.unresolved_names: lines.append('Class relationships are unavailable for ' + _type_set_text(tuple(sorted(relations.unresolved_names))) + '; a shared module is provenance, not proof of one family.')
        else: lines.append('Sites connect through an identical tested class, one lexical tested subject, or a shared declared non-object ancestor. This connection does not prove a closed family or a required migration.')
        if (misses := relations.misses(type_sets)): lines.append(f'{sum((type_sets[ts] for ts, _ in misses))} sites test a class without its same-shape twin (possible missed case): ' + _counted_list(sorted(((m, type_sets[m[0]]) for m in misses), key=lambda i: -i[1]), lambda m: f'{_type_set_text(m[0])} without {_type_set_text(m[1])}', 'type sets'))
        return self.build_finding('\n'.join(lines), tuple((SourceLocation(s.file_path, s.lineno, s.symbol) for s in sites)), metrics=ForeignTypeCohortMetrics(foreign_owner=owner, type_names=tuple(sorted({n for s in sites for n in s.type_names})), site_count=len(sites), module_count=len(modules)))
@dataclass(frozen=True)
class ModuleNameCandidateSite(RestatingSite):
    target_module: str
    is_direct_import: bool
def _scan_top_level_imports_and_exports(body: Sequence[ast.stmt]) -> tuple[dict[str, tuple[ast.stmt, str, bool]], set[str], frozenset[str], set[str]]:
    bindings: dict[str, tuple[ast.stmt, str, bool]] = {}
    duplicate_bounds: set[str] = set()
    exported: set[str] = set()
    from_imported_modules: set[str] = set()
    def _record(bound: str, stmt: ast.stmt, target: str, is_direct: bool) -> None:
        if bound in bindings: duplicate_bounds.add(bound)
        else: bindings[bound] = (stmt, target, is_direct)
    def _collect_all(val: ast.expr) -> None:
        for n in ast.walk(val):
            if isinstance(n, ast.Constant) and (text := CompactValueExpression.project(n).constant_string) is not None: exported.add(text)
    for stmt in body:
        match stmt:
            case ast.Import(names=aliases):
                for alias in aliases:
                    if (top := alias.name.split('.', 1)[0]) not in sys.stdlib_module_names: _record(alias.asname or top, stmt, alias.name, True)
            case ast.ImportFrom(module=mod, level=0, names=aliases) if mod and mod.split('.', 1)[0] not in sys.stdlib_module_names:
                from_imported_modules.add(mod)
                for alias in aliases:
                    if alias.name != '*': _record(alias.asname or alias.name, stmt, f'{mod}.{alias.name}', False)
            case ast.Assign(targets=targets, value=val) if any((ExpressionReference.decoded(t).identifier == '__all__' for t in targets)):
                _collect_all(val)
            case ast.AnnAssign(target=target, value=val) if val is not None and ExpressionReference.decoded(target).identifier == '__all__':
                _collect_all(val)
    return (bindings, duplicate_bounds, frozenset(exported), from_imported_modules)
_USAGE_LEAF_SKIP_TYPES: frozenset[type[ast.AST]] = frozenset((ast.Constant, ast.Load, ast.Store, ast.Del, ast.Import, ast.ImportFrom, ast.alias, ast.Pass, ast.Break, ast.Continue, ast.Global, ast.Nonlocal))
def _is_name_only_binding(bound: str, candidates: dict[str, tuple[ast.stmt, str, bool]], read_chains: Sequence[tuple[str, ...]]) -> bool: return bound in candidates and bool(read_chains) and all((chain and chain[-1] == '__name__' for chain in read_chains))
def _import_only_for_module_name_site_family_facts(parsed_module: ParsedModule) -> str:
    return parsed_module.module_name
def _import_only_for_module_name_site_family_sites(parsed_module: ParsedModule) -> Iterator[ModuleNameCandidateSite]:
    if '__name__' not in parsed_module.source:
        return
    bindings, duplicate_bounds, exported, from_imported_modules = _scan_top_level_imports_and_exports(parsed_module.module.body)
    if not (candidates := {bound: info for bound, info in bindings.items() if bound not in duplicate_bounds and bound not in exported}):
        return
    _candidates = frozenset(candidates)
    _uses: dict[str, list[tuple[str, ...]]] = {name: [] for name in _candidates}
    _rebound: set[str] = set()
    skip_types = _USAGE_LEAF_SKIP_TYPES
    iter_children = ast.iter_child_nodes
    stack: list[ast.AST] = list(parsed_module.module.body)
    while stack:
        if (node_type := type((node := stack.pop()))) in skip_types:
            continue
        if node_type is ast.Attribute:
            assert isinstance(node, ast.Attribute)
            attrs: list[str] = [node.attr]
            current: ast.expr = node.value
            while type(current) is ast.Attribute:
                attrs.append(current.attr)
                current = current.value
            if type(current) is ast.Name and current.id in _candidates:
                if isinstance(current.ctx, ast.Load):
                    _uses[current.id].append(tuple(reversed(attrs)))
                else:
                    _rebound.add(current.id)
                continue
            if type(current) not in skip_types:
                stack.append(current)
            continue
        if node_type is ast.Name:
            assert isinstance(node, ast.Name)
            if node.id in _candidates:
                if isinstance(node.ctx, ast.Load):
                    _uses[node.id].append(())
                else:
                    _rebound.add(node.id)
            continue
        stack.extend(iter_children(node))
    uses, rebound = (_uses, _rebound)
    eagerly_loaded_modules = set(from_imported_modules)
    for bound, (_stmt, target_module, is_direct) in bindings.items():
        if is_direct and (not _is_name_only_binding(bound, candidates, (read_chains := uses.get(bound, ())))):
            eagerly_loaded_modules.add(target_module)
    for bound, (stmt, target_module, is_direct_import) in candidates.items():
        if not (bound in rebound or not (read_chains := uses[bound]) or any((loaded == target_module or loaded.startswith(f'{target_module}.') for loaded in eagerly_loaded_modules))) and all((chain and chain[-1] == '__name__' for chain in read_chains)):
            yield ModuleNameCandidateSite(file_path=parsed_module.file_path, lineno=stmt.lineno, symbol=bound, group=target_module, detail=(bound, target_module), target_module=target_module, is_direct_import=is_direct_import)
ImportOnlyForModuleNameSiteFamily = scan_site_family('ImportOnlyForModuleNameSiteFamily', _import_only_for_module_name_site_family_sites, _import_only_for_module_name_site_family_facts, item_type=ScanModule)
class ImportOnlyForModuleNameDetector(ScanJoinedEscapeDetector[ModuleNameCandidateSite, str, frozenset[str]]):
    supports_focused_report_scope = True
    module_projection_family = ImportOnlyForModuleNameSiteFamily
    @classmethod
    def focused_context_modules_by_family(cls, scope_context: FocusedCompactScopeContext) -> Mapping[type[CollectedFamily], frozenset[str] | None] | None:
        if not (target_sites := tuple((site for item in scope_context.target_items_by_family.get(ImportOnlyForModuleNameSiteFamily, ()) if isinstance(item, ScanModule) for site in item.sites if isinstance(site, ModuleNameCandidateSite)))):
            return {}
        req_mods = set(scope_context.target_module_names)
        sources_by_mod = scope_context.sources_by_mod
        req_mods.update((site.target_module for site in target_sites if not site.is_direct_import and site.target_module in sources_by_mod))
        return {ImportOnlyForModuleNameSiteFamily: frozenset(req_mods)}
    def joined(self, modules: Sequence[ScanModule[ModuleNameCandidateSite, str]]) -> frozenset[str]: return frozenset((module.facts for module in modules))
    restated = RestatedFact(fact='The module imports a non-stdlib module at runtime solely to read its `.__name__`, executing that module and pulling its transitive dependencies into import time just to obtain a dotted module name string.', owner='A module path passed to a subprocess or CLI (`python -m ...`) is owned by a lightweight spec/path helper (`importlib.util.find_spec` or verified package-relative path) rather than eagerly executing the target module.', factoring='Delete the eager import and derive the verified module name without importing its runtime dependencies (for example via a verified sibling-path helper or `importlib.util.find_spec`).')
    finding_spec = restated.spec(PatternId.IMPORT_ONLY_FOR_MODULE_NAME, 'Module imported solely to read `.__name__`', 'verified module-path resolution without eager runtime import', 'a top-level non-stdlib `import` (or `from pkg import submod` naming a scanned module) whose only runtime reads anywhere in the module end in `.__name__`', (CapabilityTag.PROVENANCE, CapabilityTag.NOMINAL_IDENTITY), (ObservationTag.PARTIAL_VIEW,))
    def restates(self, site: ModuleNameCandidateSite, context: frozenset[str]) -> bool: return site.is_direct_import or site.target_module in context
    def describe(self, sites: Sequence[ModuleNameCandidateSite], context: frozenset[str]) -> str: return f"{len(sites)} non-stdlib module import(s) are read solely for `.__name__`: {_listed((f'`{site.symbol}` -> `{site.target_module}`' for site in sites))}."

    def restater_of(self, site, context): return (site.file_path, '', '')
@dataclass(frozen=True)
class CompactOptionalArgCall(RestatingSite):
    enclosing_class_symbol: str
    has_self: bool
    has_cls: bool
    in_init: bool
    receiver_parts: tuple[str, ...]
    method_name: str
    passed_keywords: frozenset[str]
    bound_locals: frozenset[str]
    bound_init_self_attrs: frozenset[str]
    excluded_self_attrs: frozenset[str]
    assigned_locals: frozenset[str]
    assigned_self_attrs: frozenset[str]
    def targets_enclosing_class(self): return bool(self.enclosing_class_symbol) and len(self.receiver_parts) == 1 and (self.receiver_parts[0] == 'self' and self.has_self or (self.receiver_parts[0] == 'cls' and self.has_cls))
@dataclass(frozen=True)
class OmittedOptionalArgProjectionSite(RestatingSite):
    module_name: str
    methods: tuple[_OptionalKwargMethod, ...]
    direct_self_attrs: tuple[tuple[str, frozenset[str]], ...]
    calls: tuple[CompactOptionalArgCall, ...]
@dataclass(frozen=True)
class OptionalKwargMethodCatalogSite(RestatingSite):
    methods: tuple[_OptionalKwargMethod, ...]
_COMPOUND_STMT_TYPES: tuple[type[ast.AST], ...] = (ast.If, ast.For, ast.AsyncFor, ast.While, ast.With, ast.AsyncWith, ast.Try, ast.TryStar, ast.Match)
def _walk_omitted_arg_block(statements: Sequence[ast.stmt], *, file_path: str, function_name: str, caller_symbol: str, enclosing_class_symbol: str, has_self: bool, has_cls: bool, in_init: bool, bound_locals: frozenset[str], bound_init_self_attrs: frozenset[str], excluded_self_attrs: frozenset[str], out: list[RestatingSite]) -> None:
    cur_locals, cur_init_self, cur_excluded_self = (set(bound_locals), set(bound_init_self_attrs), set(excluded_self_attrs))
    def _record(calls: Sequence[ast.Call], al: frozenset[str], asa: frozenset[str]) -> None:
        for call in calls:
            if not isinstance(call.func, ast.Attribute) or not (method_name := call.func.attr) or method_name.startswith('_') or method_name == function_name or not (parts := _reference_parts(call.func.value)) or (passed_kw := _explicit_keyword_names(call)) is None: continue
            out.append(CompactOptionalArgCall(file_path=file_path, lineno=call.lineno, symbol=caller_symbol, group=caller_symbol, detail=(*parts, method_name), enclosing_class_symbol=enclosing_class_symbol, has_self=has_self, has_cls=has_cls, in_init=in_init, receiver_parts=parts, method_name=method_name, passed_keywords=passed_kw, bound_locals=frozenset(cur_locals), bound_init_self_attrs=frozenset(cur_init_self), excluded_self_attrs=frozenset(cur_excluded_self), assigned_locals=al, assigned_self_attrs=asa))
    def _spawn(sub_stmts: Sequence[ast.stmt], bl: frozenset[str], bis: frozenset[str], ex: frozenset[str]) -> None:
        if sub_stmts: _walk_omitted_arg_block(sub_stmts, file_path=file_path, function_name=function_name, caller_symbol=caller_symbol, enclosing_class_symbol=enclosing_class_symbol, has_self=has_self, has_cls=has_cls, in_init=in_init, bound_locals=bl, bound_init_self_attrs=bis, excluded_self_attrs=ex, out=out)
    for stmt in statements:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)): continue
        if isinstance(stmt, ast.Delete):
            for target in stmt.targets:
                if isinstance(target, ast.Attribute) and _reference_parts(target.value) == ('self',): cur_init_self.discard(target.attr); cur_excluded_self.add(target.attr)
                else: cur_locals.difference_update(_extract_target_names(target))
        elif isinstance(stmt, ast.If):
            al, asa = _statement_assigned_targets(stmt)
            _record(_header_calls(stmt), al, asa)
            sl, sis, sex = (frozenset(cur_locals | al), frozenset(cur_init_self), frozenset(cur_excluded_self))
            tl, ta = _none_narrowed_binding(stmt.test, on_true=True)
            fl, fa = _none_narrowed_binding(stmt.test, on_true=False)
            _spawn(stmt.body, sl - ({tl} if tl else set()), sis - ({ta} if ta else set()), sex | ({ta} if ta else set()))
            _spawn(stmt.orelse, sl - ({fl} if fl else set()), sis - ({fa} if fa else set()), sex | ({fa} if fa else set()))
            if _block_always_exits(stmt.body):
                if fl: cur_locals.discard(fl)
                if fa: cur_init_self.discard(fa); cur_excluded_self.add(fa)
        elif isinstance(stmt, (ast.For, ast.AsyncFor, ast.While, ast.With, ast.AsyncWith, ast.Try)):
            al, asa = _statement_assigned_targets(stmt)
            _record(_header_calls(stmt), al, asa)
            sl, sis, sex = (frozenset(cur_locals | al), frozenset(cur_init_self), frozenset(cur_excluded_self))
            blocks: Sequence[Sequence[ast.stmt]] = (stmt.body, *(h.body for h in stmt.handlers), stmt.orelse, stmt.finalbody) if isinstance(stmt, ast.Try) else (stmt.body,) if isinstance(stmt, (ast.With, ast.AsyncWith)) else (stmt.body, stmt.orelse)
            for block in blocks: _spawn(block, sl, sis, sex)
        else:
            al, asa = _statement_assigned_targets(stmt)
            _record(_calls_in_statement_without_nested_defs(stmt), al, asa)
            cur_locals.update(al)
            if in_init: cur_init_self.update(asa); cur_excluded_self.difference_update(asa)
def _iter_shallow_class_defs(node: ast.AST, prefix: tuple[str, ...]) -> Iterator[tuple[tuple[str, ...], ast.ClassDef]]:
    for child in ast.iter_child_nodes(node):
        if (ct := type(child)) is ast.ClassDef:
            assert isinstance(child, ast.ClassDef)
            next_prefix = (*prefix, child.name)
            yield (next_prefix, child)
            yield from _iter_shallow_class_defs(child, next_prefix)
        elif ct in _COMPOUND_STMT_TYPES: yield from _iter_shallow_class_defs(child, prefix)
def _collect_module_optional_kwarg_methods(parsed_module: ParsedModule) -> list[_OptionalKwargMethod]:
    if _is_test_path(parsed_module.file_path) or ('classmethod' not in (source := parsed_module.source) and 'staticmethod' not in source) or 'None' not in source: return []
    methods: list[_OptionalKwargMethod] = []
    for qualname_parts, class_node in _iter_shallow_class_defs(parsed_module.module, ()):
        class_symbol = f"{parsed_module.module_name}.{'.'.join(qualname_parts)}"
        for item in class_node.body:
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.decorator_list and item.args.kwonlyargs and not item.name.startswith('_') and _is_class_or_static_method(item) and (kw_names := _optional_none_kwonly_names(item)):
                methods.append(_OptionalKwargMethod(owner_symbol=class_symbol, owner_file_path=parsed_module.file_path, owner_line=item.lineno, method_name=item.name, optional_kwonly_names=kw_names))
    return methods
def _omitted_optional_arg_projection_family_sites(parsed_module: ParsedModule) -> Iterator[OmittedOptionalArgProjectionSite]:
    if _is_test_path(parsed_module.file_path):
        return
    methods: list[_OptionalKwargMethod] = []
    direct_self_attrs: list[tuple[str, frozenset[str]]] = []
    calls: list[RestatingSite] = []

    def _walk(stmts: Sequence[ast.stmt], class_stack: list[str], prefix_stack: list[str]) -> None:
        for node in stmts:
            if isinstance(node, ast.ClassDef):
                class_stack.append(node.name)
                prefix_stack.append(node.name)
                direct_self_attrs.append((f"{parsed_module.module_name}.{'.'.join(class_stack)}", _collect_class_self_attrs(node)))
                _walk(node.body, class_stack, prefix_stack)
                prefix_stack.pop()
                class_stack.pop()
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                enclosing_cls = f"{parsed_module.module_name}.{'.'.join(class_stack)}" if class_stack else ''
                if class_stack and len(prefix_stack) == len(class_stack) and node.decorator_list and node.args.kwonlyargs and (not node.name.startswith('_')) and _is_class_or_static_method(node) and (kw_names := _optional_none_kwonly_names(node)):
                    methods.append(_OptionalKwargMethod(owner_symbol=enclosing_cls, owner_file_path=parsed_module.file_path, owner_line=node.lineno, method_name=node.name, optional_kwonly_names=kw_names))
                if not node.name.startswith('test_'):
                    all_pos = (*node.args.posonlyargs, *node.args.args)
                    first_p = all_pos[0].arg if enclosing_cls and all_pos else ''
                    _walk_omitted_arg_block(node.body, file_path=parsed_module.file_path, function_name=node.name, caller_symbol=f"{''.join((f'{p}.' for p in prefix_stack))}{node.name}", enclosing_class_symbol=enclosing_cls, has_self=first_p == 'self', has_cls=first_p == 'cls', in_init=node.name == '__init__', bound_locals=_function_parameter_names(node), bound_init_self_attrs=frozenset(), excluded_self_attrs=frozenset(), out=calls)
                prefix_stack.append(node.name)
                _walk(node.body, class_stack, prefix_stack)
                prefix_stack.pop()
            elif isinstance(node, _COMPOUND_STMT_TYPES):
                for child in ast.iter_child_nodes(node):
                    if isinstance(child, ast.stmt):
                        _walk((child,), class_stack, prefix_stack)
                    elif isinstance(child, (ast.ExceptHandler, ast.match_case)):
                        _walk(child.body, class_stack, prefix_stack)
    _walk(parsed_module.module.body, [], [])
    if methods or direct_self_attrs or calls:
        yield OmittedOptionalArgProjectionSite(file_path=parsed_module.file_path, lineno=1, symbol=parsed_module.module_name, group=parsed_module.module_name, detail=(), module_name=parsed_module.module_name, methods=tuple(methods), direct_self_attrs=tuple(direct_self_attrs), calls=tuple(calls))
OmittedOptionalArgProjectionFamily = site_family('OmittedOptionalArgProjectionFamily', _omitted_optional_arg_projection_family_sites, focused_report_local_only=False, cache_payload_max_bytes=500000)
def _optional_kwarg_method_catalog_family_sites(parsed_module: ParsedModule) -> Iterator[OptionalKwargMethodCatalogSite]:
    if (methods := _collect_module_optional_kwarg_methods(parsed_module)):
        yield OptionalKwargMethodCatalogSite(file_path=parsed_module.file_path, lineno=1, symbol=parsed_module.module_name, group=parsed_module.module_name, detail=(), methods=tuple(methods))
OptionalKwargMethodCatalogFamily = site_family('OptionalKwargMethodCatalogFamily', _optional_kwarg_method_catalog_family_sites, focused_report_local_only=False)
class OmittedOptionalCapabilityArgDetector(SourceContextFindingRecipeSynthesizer, NominalBoundaryConcept, CompactClassIndexMultiProjectionDetector, IssueDetector):
    supports_focused_report_scope = True
    module_projection_families = (OmittedOptionalArgProjectionFamily, CompactModuleClassProjectionFamily)
    finding_spec = finding_spec_template(PatternId.OMITTED_OPTIONAL_CAPABILITY_ARG, 'Class capability call omits optional kwarg already bound in caller scope (IMPL-12)', 'Calling a class/static capability helper without forwarding an optional `= None` keyword argument that is already bound locally or on `self` silently degrades behavior to the fallback path.', 'either pass the already-bound argument explicitly or derive the capability on the receiver base class', 'class-resolved `@classmethod`/`@staticmethod` call omitting a keyword-only `= None` parameter already definitely bound in the caller', (CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.PROVENANCE), (ObservationTag.METHOD_ROLE,))
    def _findings_from_calls(self, *, caller_modules: Sequence[RestatingSiteModule], methods_map: dict[tuple[str, str], _OptionalKwargMethod], direct_self_map: dict[str, frozenset[str]], class_projections: Sequence[CompactModuleClassProjection], class_index: CompactClassFamilyIndex, includes_path: Callable[[Path], bool] | None=None) -> list[RefactorFinding]:
        if not methods_map: return []
        method_names = frozenset((name for _, name in methods_map))
        class_resolver = CompactClassReferenceResolver.from_index(class_projections, class_index)
        catalog = OptionalKwargMethodCatalog(methods=methods_map, direct_self_attrs=direct_self_map)
        owned_self_cache: dict[str, frozenset[str]] = {}
        findings: list[RefactorFinding] = []
        for mod in caller_modules:
            for proj in mod.sites:
                for call in proj.calls:
                    if call.method_name not in method_names: continue
                    if call.targets_enclosing_class(): receiver_symbol = call.enclosing_class_symbol
                    else:
                        if not (resolved := class_resolver.symbol_for(module_name=proj.module_name, reference_parts=call.receiver_parts)) or resolved not in class_index.classes_by_symbol: continue
                        receiver_symbol = resolved
                    if not (mi := catalog.resolve_method(class_index, receiver_symbol, call.method_name)) or (includes_path is not None and not (includes_path(Path(call.file_path)) or includes_path(Path(mi.owner_file_path)))): continue
                    if call.in_init: avail_self = call.bound_init_self_attrs
                    elif call.enclosing_class_symbol: avail_self = owned_self_cache.setdefault(call.enclosing_class_symbol, catalog.owned_self_attrs(class_index, call.enclosing_class_symbol)) - call.excluded_self_attrs
                    else: avail_self = frozenset()
                    for pn in mi.optional_kwonly_names:
                        if pn in call.passed_keywords or pn in call.assigned_locals or pn in call.assigned_self_attrs: continue
                        src = pn if pn in call.bound_locals else f'self.{pn}' if call.has_self and pn in avail_self else None
                        if src is not None: findings.append(self.build_finding(f'`{call.symbol}` calls `{mi.method_name}` on `{mi.owner_symbol}` without `{pn}={src}` even though `{src}` is already bound in scope (IMPL-12); forward `{pn}={src}` or derive it on the receiver.', (SourceLocation(call.file_path, call.lineno, f'{call.symbol}.{pn}'), SourceLocation(mi.owner_file_path, mi.owner_line, f'{mi.owner_symbol}.{mi.method_name}'))))
        return findings
    def _findings_from_compact_projection_groups_context(self, projections_by_family: CompactProjectionGroups, context: object | None, config: DetectorConfig) -> list[RefactorFinding]:
        arg_modules = OmittedOptionalArgProjectionFamily.modules_in(projections_by_family)
        methods_map = {(m.owner_symbol, m.method_name): m for mod in arg_modules for proj in mod.sites for m in proj.methods}
        direct_self_map = {cs: attrs for mod in arg_modules for proj in mod.sites for cs, attrs in proj.direct_self_attrs}
        return self._findings_from_calls(caller_modules=arg_modules, methods_map=methods_map, direct_self_map=direct_self_map, class_projections=CompactModuleClassProjectionFamily.modules_in(projections_by_family), class_index=CompactClassFamilyIndex.require(context))
    def detect_focused_report_scope(self, modules: ParsedModuleSet, config: DetectorConfig, includes_path: Callable[[Path], bool]) -> list[RefactorFinding]:
        if not (target_modules := [m for m in modules.modules if includes_path(m.path)]): return []
        target_paths = frozenset((m.file_path for m in target_modules))
        catalog_candidates = tuple((m for m in modules.modules if not _is_test_path(m.file_path) and ('classmethod' in m.source or 'staticmethod' in m.source) and 'None' in m.source))
        methods_map: dict[tuple[str, str], _OptionalKwargMethod] = {}
        if catalog_candidates:
            with suspend_cyclic_gc():
                CollectedFamilyCacheContext.preload_family_batches(catalog_candidates, OptionalKwargMethodCatalogFamily)
                for m in catalog_candidates:
                    for mp in collect_family_items(m, OptionalKwargMethodCatalogFamily):
                        for s in mp.sites:
                            for method in s.methods: methods_map[method.owner_symbol, method.method_name] = method
        if not methods_map: return []
        target_method_names = {m.method_name for m in methods_map.values() if m.owner_file_path in target_paths}
        all_method_names = frozenset((name for _, name in methods_map))
        caller_candidates: list[ParsedModule] = [m for m in target_modules if not _is_test_path(m.file_path) and any((n in m.source for n in all_method_names))]
        seen_paths = {m.file_path for m in caller_candidates}
        if target_method_names:
            for m in modules:
                if m.file_path not in seen_paths and not _is_test_path(m.file_path) and any((n in m.source for n in target_method_names)):
                    caller_candidates.append(m); seen_paths.add(m.file_path)
        if not caller_candidates: return []
        with suspend_cyclic_gc():
            CollectedFamilyCacheContext.preload_family_batches(caller_candidates, OmittedOptionalArgProjectionFamily)
            caller_modules = tuple((p for m in caller_candidates for p in collect_family_items(m, OmittedOptionalArgProjectionFamily)))
            if not (matching_calls := [(proj.file_path, call) for mod in caller_modules for proj in mod.sites for call in proj.calls if call.method_name in all_method_names]): return []
            enclosing_classes = {call.enclosing_class_symbol for _, call in matching_calls if call.enclosing_class_symbol}
            class_projections = CompactModuleClassProjection.from_modules(modules.modules) if any((not call.targets_enclosing_class() for _, call in matching_calls)) else ()
            class_index = CompactClassFamilyIndex.from_modules(modules.modules)
        direct_self_map = {cs: attrs for mod in caller_modules for proj in mod.sites for cs, attrs in proj.direct_self_attrs}
        if enclosing_classes and (needed_files := {ac.file_path for cs in enclosing_classes if cs in class_index.classes_by_symbol for anc in class_index.ancestor_symbols(cs) if (ac := class_index.classes_by_symbol.get(anc)) is not None and ac.symbol not in direct_self_map}):
            by_file = {m.file_path: m for m in modules}
            for fp in needed_files:
                if (am := by_file.get(fp)) is not None:
                    for qp, cn in _iter_shallow_class_defs(am.module, ()): direct_self_map[f"{am.module_name}.{'.'.join(qp)}"] = _collect_class_self_attrs(cn)
        return self._normalize_findings(self._findings_from_calls(caller_modules=caller_modules, methods_map=methods_map, direct_self_map=direct_self_map, class_projections=class_projections, class_index=class_index, includes_path=includes_path), config)
    def action_keys_for_finding(self, finding: RefactorFinding) -> tuple[FindingRecipeActionKey, ...]: return () if not finding.evidence else FindingRecipeActionKey.from_finding_file_subjects(finding, (((c := finding.evidence[0]).file_path, f'{c.symbol}@{c.line}'),))
    missing_context_reason: ClassVar[str] = 'omitted optional arg synthesis needs source context and call/callee locations'
    min_evidence_count = 2
    missing_evidence_reason = 'omitted optional arg synthesis needs source context and call/callee locations'
    def synthesize_recipe_for_finding(self, finding: RefactorFinding, context: CodemodSelectorContext) -> FindingRecipeEvaluation:
        call_loc = finding.evidence[0]
        file_path, param_name = (call_loc.file_path, call_loc.symbol.rsplit('.', 1)[-1])
        snapshot = context.execution_snapshot()
        enclosing = snapshot.source_index.targets_by_file.smallest_enclosing_target(file_path, call_loc.line, call_loc.line)
        target = SourceRewriteTarget(target_id=enclosing.target_id) if enclosing is not None else SourceRewriteTarget(file_path=file_path)
        proof = PassAvailableOptionalArgProof.proved(snapshot, target, call_loc.line, param_name)
        return self.prove_operation_for_finding(finding, snapshot, PassAvailableOptionalArgOperation(target=target, call_line=call_loc.line, param_name=param_name), proof.rationale())
_DISPATCH_DECORATOR_NAMES = frozenset({'singledispatch', 'singledispatchmethod'})
_NONE_TYPE_NAMES = frozenset({'None', 'NoneType', 'types.NoneType'})
_ERASED_DISPATCH_NAMES = frozenset({'object', 'Any'})
@dataclass(frozen=True)
class OwnedSingleDispatchSite(RestatingSite):
    module_name: str
    dispatcher_name: str
    decorator_name: str
    registered_targets: tuple[tuple[tuple[str, ...], int], ...]
    base_dispatches_object_fallback: bool = False
@dataclass(frozen=True)
class OwnedSingleDispatchCandidate:
    file_path: str
    line: int
    dispatcher_name: str
    decorator_name: str
    owned_target_symbols: tuple[str, ...]
    registration_lines: tuple[int, ...]
    degenerate_absence_target: str = ''
def _decorator_simple_name(decorator: ast.expr) -> str | None:
    return decorator.id if isinstance(decorator, ast.Name) else decorator.attr if isinstance(decorator, ast.Attribute) else None
def _extract_registered_type_chains(expr: ast.expr) -> tuple[tuple[str, ...], ...]:
    if isinstance(expr, ast.Constant) and expr.value is None:
        return (('None',),)
    if isinstance(expr, ast.Call) and isinstance(expr.func, ast.Name) and expr.func.id == 'type' and len(expr.args) == 1 and isinstance(expr.args[0], ast.Constant) and expr.args[0].value is None:
        return (('None',),)
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.BitOr):
        return (*_extract_registered_type_chains(expr.left), *_extract_registered_type_chains(expr.right))
    if isinstance(expr, ast.Tuple):
        return tuple((_item for elt in expr.elts for _item in _extract_registered_type_chains(elt)))
    if isinstance(expr, ast.Subscript) and _decorator_simple_name(expr.value) == 'Union':
        return _extract_registered_type_chains(expr.slice)
    return (chain,) if (chain := ExpressionReference.decoded(expr).attribute_chain) else ()
def _first_dispatched_parameter_annotation(node: ast.FunctionDef | ast.AsyncFunctionDef, *, is_method: bool) -> ast.expr | None:
    positional = (*node.args.posonlyargs, *node.args.args)
    index = 1 if is_method else 0
    return None if len(positional) <= index else positional[index].annotation
def _is_object_fallback_dispatcher(node: ast.FunctionDef | ast.AsyncFunctionDef, *, is_method: bool) -> bool:
    ann = _first_dispatched_parameter_annotation(node, is_method=is_method)
    if ann is not None and (ExpressionReference.decoded(ann).terminal_name or '') not in _ERASED_DISPATCH_NAMES:
        return False
    eff = [
        stmt for stmt in node.body
        if not (isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str))
    ]
    return bool(eff) and not isinstance(eff[-1], ast.Raise)
def _register_call_target_and_arg(dec: ast.expr) -> tuple[str, ast.expr] | None:
    if not isinstance(dec, ast.Call) or not dec.args:
        return None
    func = dec.func
    if isinstance(func, ast.Attribute) and func.attr == 'register' and isinstance(func.value, ast.Name):
        return (func.value.id, dec.args[0])
    return None
def _normalized_dispatch_body_sig(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    stmts = [st for st in statements_after_docstring(fn.body) if not is_ast(st, ast.Delete)]
    return '|'.join(ast.dump(st, include_attributes=False) for st in stmts)


def _collect_module_singledispatch_sites(module: ParsedModule) -> tuple[OwnedSingleDispatchSite, ...]:
    if 'singledispatch' not in module.source: return ()
    dispatchers: dict[str, tuple[int, str, bool, bool, str]] = {}
    registered_by_dispatcher: dict[str, list[tuple[tuple[str, ...], int]]] = defaultdict(list)
    def _visit_block(statements: Sequence[ast.stmt], *, enclosing_class: str | None=None) -> None:
        for stmt in statements:
            if isinstance(stmt, ast.ClassDef):
                _visit_block(stmt.body, enclosing_class=stmt.name)
                continue
            if not isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)): continue
            qualname = f'{enclosing_class}.{stmt.name}' if enclosing_class is not None else stmt.name
            for dec in stmt.decorator_list:
                if (dec_name := _decorator_simple_name(dec)) in _DISPATCH_DECORATOR_NAMES:
                    is_method = dec_name == 'singledispatchmethod' or enclosing_class is not None
                    dispatchers[qualname] = (
                        stmt.lineno,
                        dec_name,
                        is_method,
                        _is_object_fallback_dispatcher(stmt, is_method=is_method),

                        _normalized_dispatch_body_sig(stmt),
                    )
                    continue
                if (reg_call := _register_call_target_and_arg(dec)) is not None:
                    base_name, first_arg = reg_call
                    target_name = f'{enclosing_class}.{base_name}' if enclosing_class is not None and f'{enclosing_class}.{base_name}' in dispatchers else base_name
                    base_sig = dispatchers[target_name][4] if target_name in dispatchers else None
                    if base_sig is None or _normalized_dispatch_body_sig(stmt) != base_sig:
                        for chain in _extract_registered_type_chains(first_arg):
                            registered_by_dispatcher[target_name].append((chain, stmt.lineno))
                elif isinstance(dec, ast.Attribute) and dec.attr == 'register' and isinstance(dec.value, ast.Name):
                    target_name = f'{enclosing_class}.{dec.value.id}' if enclosing_class is not None and f'{enclosing_class}.{dec.value.id}' in dispatchers else dec.value.id
                    is_m = dispatchers[target_name][2] if target_name in dispatchers else enclosing_class is not None
                    if (ann := _first_dispatched_parameter_annotation(stmt, is_method=is_m)) is not None:
                        if target_name not in dispatchers or _normalized_dispatch_body_sig(stmt) != dispatchers[target_name][4]:
                            for chain in _extract_registered_type_chains(ann):
                                registered_by_dispatcher[target_name].append((chain, stmt.lineno))
    _visit_block(module.module.body)
    return tuple(
        OwnedSingleDispatchSite(
            file_path=module.file_path,
            lineno=line,
            symbol=dispatcher_name,
            group=dispatcher_name,
            detail=tuple('.'.join(chain) for chain, _ln in regs),
            module_name=module.module_name,
            dispatcher_name=dispatcher_name,
            decorator_name=decorator_name,
            registered_targets=tuple(regs),
            base_dispatches_object_fallback=is_obj_fallback,
        )
        for dispatcher_name, (line, decorator_name, _is_method, is_obj_fallback, _base_sig) in sorted(
            dispatchers.items(), key=lambda item: (item[1][0], item[0])
        )
        if (regs := registered_by_dispatcher.get(dispatcher_name, ()))
    )
def _owned_single_dispatch_projection_family_sites(parsed_module: ParsedModule) -> Iterator[OwnedSingleDispatchSite]:
    yield from _collect_module_singledispatch_sites(parsed_module)
OwnedSingleDispatchProjectionFamily = site_family('OwnedSingleDispatchProjectionFamily', _owned_single_dispatch_projection_family_sites)
class OwnedSingleDispatchDetector(CompactMultiProjectionCandidateDetector[OwnedSingleDispatchCandidate], OwnedSingleDispatchFindingRecipeSynthesizer):
    supports_focused_report_scope = True
    module_projection_families = (OwnedSingleDispatchProjectionFamily, CompactModuleClassProjectionFamily)
    compact_shared_group_context_builder = staticmethod(CompactClassFamilyIndex.from_projection_groups)
    finding_spec = finding_spec_template(PatternId.OWNED_SINGLEDISPATCH, 'Owned classes dispatched via `@singledispatch` instead of methods (IMPL-3 / IMPL-4)', 'Registering repository-owned classes on an external `@singledispatch` function duplicates class dispatch outside the family (the same slop as an `isinstance` chain), forcing every new subclass to add a registration in another function.', 'a default method on the family base and overrides on the registered subclasses', '`@singledispatch` or `@singledispatchmethod` whose `.register(...)` targets resolve to classes declared in this repository', (CapabilityTag.AUTHORITATIVE_DISPATCH, CapabilityTag.MRO_ORDERING), (ObservationTag.BRANCH_DISPATCH, ObservationTag.CLASS_FAMILY))
    def detect_focused_report_scope(self, modules: ParsedModuleSet, config: DetectorConfig, includes_path: Callable[[Path], bool]) -> list[RefactorFinding]:
        if not (target_modules := tuple((module for module in modules if includes_path(module.path) and 'singledispatch' in module.source))): return []
        site_modules = tuple((RestatingSiteModule(module_name=mod.module_name, sites=_collect_module_singledispatch_sites(mod)) for mod in target_modules))
        if not any((mod.sites for mod in site_modules)): return []
        class_index = CompactClassFamilyIndex.from_modules(tuple(modules))
        return [self._finding_for_candidate(candidate) for candidate in self._candidates_from_sites(site_modules, class_index, CompactClassReferenceResolver.from_index(CompactModuleClassProjection.from_modules(target_modules), class_index))]
    def _candidates_from_compact_projection_groups_context(self, projections_by_family: CompactProjectionGroups, context: object | None, config: DetectorConfig) -> Sequence[OwnedSingleDispatchCandidate]:
        return self._candidates_from_sites(OwnedSingleDispatchProjectionFamily.modules_in(projections_by_family), (index := CompactClassFamilyIndex.require(context)), CompactClassReferenceResolver.from_index(CompactModuleClassProjectionFamily.modules_in(projections_by_family), index))
    @staticmethod
    def _candidates_from_sites(site_modules: Sequence[RestatingSiteModule], index: CompactClassFamilyIndex, resolver: CompactClassReferenceResolver) -> tuple[OwnedSingleDispatchCandidate, ...]:
        candidates: list[OwnedSingleDispatchCandidate] = []
        for mod in site_modules:
            for site in mod.sites:
                if not isinstance(site, OwnedSingleDispatchSite):
                    continue
                owned_symbols: list[str] = []
                reg_lines: list[int] = []
                all_reg_lines: list[int] = []
                distinct_types: list[str] = []
                for chain, reg_line in site.registered_targets:
                    type_name = '.'.join(chain)
                    if type_name not in distinct_types:
                        distinct_types.append(type_name)
                    if reg_line not in all_reg_lines:
                        all_reg_lines.append(reg_line)
                    sym = resolver.symbol_for(
                        module_name=site.module_name, reference_parts=chain, allow_unique_unqualified=False
                    )
                    if sym and sym in index.classes_by_symbol:
                        if sym not in owned_symbols: owned_symbols.append(sym)
                        if reg_line not in reg_lines: reg_lines.append(reg_line)
                if owned_symbols:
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
                    continue
                non_none = tuple(t for t in distinct_types if t not in _NONE_TYPE_NAMES)
                has_none = any(t in _NONE_TYPE_NAMES for t in distinct_types)
                if len(non_none) == 1 and (has_none or site.base_dispatches_object_fallback):
                    candidates.append(
                        OwnedSingleDispatchCandidate(
                            file_path=site.file_path,
                            line=site.lineno,
                            dispatcher_name=site.dispatcher_name,
                            decorator_name=site.decorator_name,
                            owned_target_symbols=(),
                            registration_lines=tuple(all_reg_lines),
                            degenerate_absence_target=non_none[0],
                        )
                    )
        return tuple(sorted(candidates, key=lambda item: (item.file_path, item.line, item.dispatcher_name)))
    def _finding_for_candidate(self, candidate: OwnedSingleDispatchCandidate) -> RefactorFinding:
        if candidate.degenerate_absence_target:
            return self.build_finding(
                f'`@{candidate.decorator_name}` on `{candidate.dispatcher_name}` is a degenerate 2-branch dispatcher '
                f'over `object`/`None` + `{candidate.degenerate_absence_target}` laundering an `if x is None:` check '
                f'(IMPL-3 / IMPL-9 / IDEN-3); model absence nominally at the caller boundary or split into '
                f'non-optional paths instead of disguising `None` branching behind `@singledispatch`.',
                (SourceLocation(candidate.file_path, candidate.line, candidate.dispatcher_name),),
            )
        shown = ', '.join(f"`{sym.rsplit('.', 1)[-1]}`" for sym in candidate.owned_target_symbols[:6])
        extra = f' (+{len(candidate.owned_target_symbols) - 6} more)' if len(candidate.owned_target_symbols) > 6 else ''
        return self.build_finding(
            f'`@{candidate.decorator_name}` on `{candidate.dispatcher_name}` dispatches externally over '
            f'{len(candidate.owned_target_symbols)} owned class(es) ({shown}{extra}) (IMPL-3 / IMPL-4); '
            f'move the default onto the family base and each registered arm onto its owning class.',
            (SourceLocation(candidate.file_path, candidate.line, candidate.dispatcher_name),),
        )
_HF_MODEL_CLASS_PREFIXES = ('AutoModel',)
_HF_MODEL_CLASS_SUFFIXES = ('ForCausalLM', 'ForImageTextToText', 'ForConditionalGeneration', 'ForVision2Seq', 'ForSequenceClassification', 'ForTokenClassification', 'ForMaskedLM', 'ForQuestionAnswering', 'PreTrainedModel')
_DIRECT_DEVICE_LOAD_KWARGS = frozenset({'device_map', 'low_cpu_mem_usage'})
_HASH_BUILDER_NAMES = frozenset({'blake2b', 'blake2s', 'sha256', 'sha1', 'md5', 'sha512', '_digest_into', 'hexdigest'})
_HASH_FEED_NAMES = frozenset({'_digest_into', 'update', 'blake2b', 'blake2s', 'sha256', 'sha1', 'md5', 'tobytes'})
_ON_DEVICE_REDUCTION_ATTRS = frozenset({'sum', 'vector_norm', 'norm', 'mean', 'amax', 'amin'})
_EXEMPT_STATE_DICT_HASH_OWNERS = frozenset({'digest_state_dict'})
def _find_cpu_staged_pretrained_calls(body: Sequence[ast.stmt]) -> list[tuple[ast.Call, str]]:
    pretrained_by_id: dict[int, tuple[ast.Call, str]] = {}
    assigned_pretrained: dict[str, tuple[ast.Call, str]] = {}
    hits: list[tuple[ast.Call, str]] = []
    def _walk(node: ast.AST) -> None:
        for child in ast.iter_child_nodes(node): _walk(child)
        match node:
            case ast.Assign(targets=targets, value=value) if (loaded := pretrained_by_id.get(id(value))):
                for target in targets:
                    if (tid := ExpressionReference.decoded(target).identifier): assigned_pretrained[tid] = loaded
            case ast.AnnAssign(target=target, value=value) if value is not None and (loaded := pretrained_by_id.get(id(value))):
                if (tid := ExpressionReference.decoded(target).identifier): assigned_pretrained[tid] = loaded
            case ast.Call(func=ast.Attribute(value=recv, attr='from_pretrained')):
                if (chain := ExpressionReference.decoded(node.func).attribute_chain) and len(chain) >= 2 and ((loader := chain[-2]).startswith(_HF_MODEL_CLASS_PREFIXES) or loader.endswith(_HF_MODEL_CLASS_SUFFIXES)) and not (frozenset(CallKeywords.of(node.keywords).names) & _DIRECT_DEVICE_LOAD_KWARGS):
                    pretrained_by_id[id(node)] = (node, loader)
            case ast.Call(func=ast.Attribute(value=recv, attr='to')):
                if (chained := pretrained_by_id.get(id(recv))): hits.append((chained[0], f'{chained[1]}.from_pretrained(...).to(...)'))
                elif (chain := ExpressionReference.decoded(node.func).attribute_chain) and len(chain) == 2 and (assigned := assigned_pretrained.get(chain[0])):
                    hits.append((assigned[0], f'{assigned[1]}.from_pretrained(...) -> {chain[0]}.to(...)'))
    for stmt in body: _walk(stmt)
    return hits
def _cpu_staged_pretrained_load_site_family_sites(parsed_module: ParsedModule) -> Iterator[RestatingSite]:
    if is_test_module_path(parsed_module.file_path) or 'from_pretrained' not in parsed_module.source:
        return
    for definition in scoped_definitions(parsed_module):
        if definition.node.name.startswith('test_'):
            continue
        seen_lines: set[int] = set()
        for call_node, label in _find_cpu_staged_pretrained_calls(definition.node.body):
            if call_node.lineno not in seen_lines:
                seen_lines.add(call_node.lineno)
                yield restating_site(parsed_module, call_node, definition.qualname, definition.node.name, (label,))
CpuStagedPretrainedLoadSiteFamily = site_family('CpuStagedPretrainedLoadSiteFamily', _cpu_staged_pretrained_load_site_family_sites)
class CpuStagedPretrainedLoadDetector(SingleFamilyRestatedFactDetector):
    module_projection_family = CpuStagedPretrainedLoadSiteFamily
    restated = RestatedFact(fact='This `.from_pretrained(...).to(device)` call omits `device_map=` and `low_cpu_mem_usage=True`, materializing multi-GB model weights on host CPU RAM before copying them to the accelerator (IMPL-13 / BOUND-2).', owner="Direct accelerator model loading belongs to `from_pretrained(..., low_cpu_mem_usage=True, device_map={'': str(device)})` (or the repo's shared model loader).", factoring="Pass `low_cpu_mem_usage=True, device_map={'': str(device)}` directly to `.from_pretrained(...)` and drop the trailing `.to(device)` call (or call the repo's shared direct-GPU loader).")
    finding_spec = restated.spec(PatternId.CPU_STAGED_PRETRAINED_LOAD, 'Pretrained model staged on CPU before `.to(device)`', "direct-device loading via `low_cpu_mem_usage=True, device_map={'': str(device)}`", 'HuggingFace model `from_pretrained(...).to(device)` call omitting `device_map` and `low_cpu_mem_usage`', (CapabilityTag.FAIL_LOUD_CONTRACTS, CapabilityTag.PROVENANCE), (ObservationTag.PARTIAL_VIEW, ObservationTag.DATAFLOW_ROOT))
    def describe(self, sites: Sequence[RestatingSite], context: None) -> str:
        return f"`{sites[0].symbol}` stages pretrained weights on host CPU ({_listed((detail for site in sites for detail in site.detail))}) without `device_map=` or `low_cpu_mem_usage=True` — load straight onto the target device with `low_cpu_mem_usage=True, device_map={{'': str(device)}}`."
def _state_dict_cpu_hash_site_family_sites(parsed_module: ParsedModule) -> Iterator[RestatingSite]:
    if is_test_module_path(parsed_module.file_path) or 'state_dict' not in parsed_module.source:
        return
    for definition in scoped_definitions(parsed_module):
        if definition.node.name.startswith('test_') or definition.node.name in _EXEMPT_STATE_DICT_HASH_OWNERS:
            continue
        has_hash_builder = False
        first_raw_loop: tuple[ast.For, str] | None = None
        for root in definition.node.body:
            for node in iter_ast_preorder(root):
                if isinstance(node, ast.Call) and (ExpressionReference.decoded(node.func).terminal_name or '') in _HASH_BUILDER_NAMES:
                    has_hash_builder = True
                elif isinstance(node, ast.For) and first_raw_loop is None and ('.state_dict()' in (iter_src := ast.unparse(node.iter))):
                    terms = {ExpressionReference.decoded(n.func).terminal_name or '' for s in node.body for n in iter_ast_preorder(s) if isinstance(n, ast.Call)}
                    if terms & _HASH_FEED_NAMES and (not terms & _ON_DEVICE_REDUCTION_ATTRS):
                        first_raw_loop = (node, iter_src)
        if has_hash_builder and first_raw_loop is not None:
            yield restating_site(parsed_module, first_raw_loop[0], definition.qualname, definition.node.name, (first_raw_loop[1],))
StateDictCpuHashSiteFamily = site_family('StateDictCpuHashSiteFamily', _state_dict_cpu_hash_site_family_sites)
class StateDictCpuHashDetector(SingleFamilyRestatedFactDetector):
    module_projection_family = StateDictCpuHashSiteFamily
    restated = RestatedFact(fact='Iterating `model.state_dict()` to hash raw tensor bytes copies multi-GB model weights from CUDA to CPU on every run instead of indexing immutable weight files by content digest (IMPL-13 / BOUND-2).', owner='Model-weight cache identity belongs to a file-digest index over the checkpoint files (`FileDigestIndexCache`) or a batched on-device reduction.', factoring='Replace the `for ..., tensor in model.state_dict().items()` byte-hashing loop with `FileDigestIndexCache` over the checkpoint safetensors/weight files (or an on-device batched reduction).')
    finding_spec = restated.spec(PatternId.STATE_DICT_CPU_HASH, 'Raw tensor-byte hashing over `model.state_dict()` loop', 'checkpoint file-digest indexing (`FileDigestIndexCache`) instead of CUDA->CPU state_dict byte hashing', 'hashing function iterating `.state_dict()` and feeding raw tensors into a digest without on-device reduction', (CapabilityTag.FAIL_LOUD_CONTRACTS, CapabilityTag.PROVENANCE), (ObservationTag.PARTIAL_VIEW, ObservationTag.DATAFLOW_ROOT))
    def describe(self, sites: Sequence[RestatingSite], context: None) -> str: return f'`{sites[0].symbol}` iterates `{_listed((detail for site in sites for detail in site.detail))}` and feeds raw tensor bytes into a hasher on CPU — replace with `FileDigestIndexCache` over the checkpoint files or an on-device scalar reduction.'
class RepeatedLeafMixinDetector(CompactClassRepositoryCandidateDetector[RepeatedLeafMixinCandidate], PrimaryEvidenceActionKeysMixin, FindingRecipeSynthesizer, ClassFamilyAuthorityConcept):
    finding_spec = finding_spec_template(PatternId.REPEATED_LEAF_MIXIN, 'Leaf subclasses repeat a capability mixin that belongs on their shared base', 'Subclasses of a shared base manually repeat the same non-conflicting mixin parent in their base lists instead of inheriting it once on the owning base (Proposition 4.2, Theorem 4.14).', 'the shared owning base inheriting the mixin once, with redundant leaf base entries removed', 'resolved class-hierarchy graph where sibling leaves under a shared base repeat a non-conflicting mixin (either 100% leaf coverage or a non-discriminating read-only capability mixin)', (CapabilityTag.MRO_ORDERING, CapabilityTag.SHARED_ALGORITHM_AUTHORITY), (ObservationTag.CLASS_FAMILY,))
    supports_focused_report_scope = True
    finding_renderer = CandidateFindingRenderer(summary=lambda candidate: candidate.summary(), evidence=lambda candidate: candidate.evidence, metrics=lambda candidate: candidate.metrics())
    def detect_focused_report_scope(self, modules: ParsedModuleSet, config: DetectorConfig, includes_path: Callable[[Path], bool]) -> list[RefactorFinding]:
        if not (target_modules := tuple((m for m in modules if includes_path(m.path)))) or all(('class ' not in m.source for m in target_modules)): return []
        target_paths = frozenset((m.file_path for m in target_modules))
        class_index = CompactClassFamilyIndex.from_modules(tuple(modules))
        is_discriminated = identity_discriminated_predicate(modules)
        return [self._finding_for_candidate(candidate) for candidate in tuple((candidate for candidate in repeated_leaf_mixin_candidates(class_index, target_paths=target_paths, is_discriminated=is_discriminated) if ForgottenCapabilityCandidate.for_pair(class_index, candidate.mixin.symbol, candidate.base.symbol, is_discriminated=is_discriminated) is None))]
    def _candidates_from_compact_context(self, context: CompactClassRepositoryContext, config: DetectorConfig) -> tuple[RepeatedLeafMixinCandidate, ...]:
        discriminated_names = _identity_discriminated_names(context.projections)
        return tuple((candidate for candidate in repeated_leaf_mixin_candidates(context.class_index, context.projections) if ForgottenCapabilityCandidate.for_pair(context.class_index, candidate.mixin.symbol, candidate.base.symbol, is_discriminated=discriminated_names.__contains__) is None))
    def evaluate_recipe_for_finding(self, finding: RefactorFinding, context: CodemodSelectorContext | None=None) -> FindingRecipeEvaluation: return self.rejected_evaluation('hoisting a repeated leaf mixin requires source context', (NeededInput.PROOF,)) if context is None else self._evaluate_hoist(finding, finding.evidence, context)
    def _evaluate_hoist(self, finding: RefactorFinding, evidence_items: tuple[SourceLocation, ...], context: CodemodSelectorContext) -> FindingRecipeEvaluation:
        if len(evidence_items) < 2: return self.rejected_evaluation('hoisting a repeated leaf mixin requires base and mixin evidence', (NeededInput.PROOF,))
        index = context.execution_snapshot().overlap_class_index
        base_ev = evidence_items[0]
        mixin_ev = evidence_items[1]
        base_sym = index.symbol_for(file_path=base_ev.file_path, qualname=base_ev.symbol)
        mixin_sym = index.symbol_for(file_path=mixin_ev.file_path, qualname=mixin_ev.symbol)
        if base_sym is None or mixin_sym is None: return self.rejected_evaluation(f'`{base_ev.symbol}` or `{mixin_ev.symbol}` left the source', (NeededInput.PROOF,))
        base_cls = index.classes_by_symbol[base_sym]
        mixin_cls = index.classes_by_symbol[mixin_sym]
        covered_targets = tuple((source_rewrite_target(index.classes_by_symbol[sym]) for ev in evidence_items[2:] if (sym := index.symbol_for(file_path=ev.file_path, qualname=ev.symbol)) is not None))
        if not covered_targets: return self.rejected_evaluation(f'no covered leaf subclasses remain for `{mixin_cls.qualname}` under `{base_cls.qualname}`', (NeededInput.PROOF,))
        operation = HoistRepeatedLeafMixinOperation(target=source_rewrite_target(base_cls), mixin_target=source_rewrite_target(mixin_cls), covered_targets=covered_targets)
        return self.prove_operation_for_finding(finding, context, operation, f'Hoist `{mixin_cls.qualname}` onto `{base_cls.qualname}` so covered leaves inherit it once from their shared base.')
_ENUM_BASE_LEAF_NAMES: frozenset[str] = frozenset({'Enum', 'IntEnum', 'StrEnum', 'Flag', 'IntFlag'})
_ENUM_VALUE_ATTR_NAMES: frozenset[str] = frozenset({'value'})
@dataclass(frozen=True)
class ShadowEnumLeafBinding:
    leaf_symbol: str
    leaf_qualname: str
    leaf_file_path: str
    leaf_line: int
    enum_member_name: str
@dataclass(frozen=True)
class ShadowEnumStrategySite:
    base_symbol: str
    base_qualname: str
    base_file_path: str
    base_line: int
    enum_symbol: str
    enum_qualname: str
    enum_file_path: str
    enum_line: int
    key_attribute: str
    leaf_bindings: tuple[ShadowEnumLeafBinding, ...]
    intermediate_symbols: tuple[str, ...]
    total_enum_members: int
    is_stateless: bool
    is_same_file: bool
    is_registration_authority: bool
    @property
    def deleted_class_count(self): return 1 + len(self.intermediate_symbols) + len(self.leaf_bindings)
    def touched_file_paths(self): return frozenset({self.base_file_path, self.enum_file_path, *(binding.leaf_file_path for binding in self.leaf_bindings)})
    def describe(self): return f"{('Stateless shadow-enum strategy' if self.is_stateless else 'Shadow-enum strategy')} `{self.base_qualname}` maps {len(self.leaf_bindings)}/{self.total_enum_members} concrete leaves 1:1 onto `{self.enum_qualname}` via `{self.key_attribute}`; {(f'fold its methods directly onto `{self.enum_qualname}` and delete the {self.deleted_class_count} shadow classes (`nra codemod collapse-shadow-enum-strategy`)' if self.is_stateless else f'fold stateless dispatch onto `{self.enum_qualname}` (moving mutable state to the owner) or remove the redundant `{self.enum_qualname}` key enum')}."
    def evidence(self): return (SourceLocation(self.base_file_path, self.base_line, self.base_qualname), SourceLocation(self.enum_file_path, self.enum_line, self.enum_qualname), *(SourceLocation(binding.leaf_file_path, binding.leaf_line, f'{binding.leaf_qualname}.{self.key_attribute}') for binding in self.leaf_bindings[:4]))
    def metrics(self): return MappingMetrics(mapping_site_count=len(self.leaf_bindings), field_count=self.deleted_class_count, mapping_name=self.base_qualname, identity_field_names=(self.key_attribute,))
def _enum_member_names(cls: CompactIndexedClass) -> frozenset[str] | None:
    return frozenset(direct_members) if len((direct_members := cls.direct_enum_member_names)) >= 2 else names if any((base.rsplit('.', 1)[-1] in _ENUM_BASE_LEAF_NAMES for base in cls.declared_base_names)) and len((names := frozenset((name for name, expr_text in cls.direct_assignment_expressions if expr_text is not None and (not name.startswith('_')))))) >= 2 else None
def _enum_key_and_member(val: LexicalValueReference) -> tuple[str, str] | None:
    return (val.root_name, path[0]) if len((path := val.attribute_path)) == 1 else ((val.root_name, path[0]) if path[1] in _ENUM_VALUE_ATTR_NAMES else (f'{val.root_name}.{path[0]}', path[1])) if len(path) == 2 else (f'{val.root_name}.{path[0]}', path[1]) if len(path) == 3 and path[2] in _ENUM_VALUE_ATTR_NAMES else None
def _covers_enum_members(leaf_count: int, total_enum_members: int) -> bool: return True if leaf_count == total_enum_members else total_enum_members >= 3 and leaf_count == total_enum_members - 1
def find_shadow_enum_strategies(class_index: CompactClassFamilyIndex) -> tuple[ShadowEnumStrategySite, ...]:
    prod_classes = {sym: cls for sym, cls in class_index.classes_by_symbol.items() if not PythonSourcePathPolicy.is_test_path(Path(cls.file_path))}
    enums_by_symbol: dict[str, tuple[CompactIndexedClass, frozenset[str]]] = {}
    enums_by_short: dict[str, list[str]] = {}
    for sym, cls in prod_classes.items():
        if (members := _enum_member_names(cls)) is None: continue
        enums_by_symbol[sym] = (cls, members)
        enums_by_short.setdefault(cls.simple_name, []).append(sym)
        if '.' in cls.qualname: enums_by_short.setdefault(cls.qualname, []).append(sym)
    if not enums_by_symbol: return ()
    descendants: dict[str, list[str]] = {}
    for sym in prod_classes:
        for anc in class_index.ancestor_symbols(sym):
            if anc in prod_classes: descendants.setdefault(anc, []).append(sym)
    concrete_leaves_by_base: dict[str, tuple[CompactIndexedClass, ...]] = {base_sym: tuple((prod_classes[desc_sym] for desc_sym in desc_syms if not descendants.get(desc_sym) and (not prod_classes[desc_sym].is_abstract))) for base_sym, desc_syms in descendants.items()}
    candidates: list[tuple[ShadowEnumStrategySite, frozenset[str], int]] = []
    for base_sym, base_cls in prod_classes.items():
        if base_sym in enums_by_symbol or not (leaves := concrete_leaves_by_base.get(base_sym)) or len(leaves) < 2: continue
        base_ancestors = class_index.ancestor_symbols(base_sym)
        if not base_cls.is_registration_authority and any((anc in prod_classes and (prod_classes[anc].is_registration_authority or prod_classes[anc].declares_autoregister_meta or '__init_subclass__' in prod_classes[anc].method_names) and (len(concrete_leaves_by_base.get(anc, ())) > len(leaves)) for anc in base_ancestors)) or any((bool(leaf.own_dataclass_field_names) for leaf in leaves)):
            continue
        attr_bindings: dict[tuple[str, str], list[ShadowEnumLeafBinding]] = {}
        for leaf in leaves:
            for decl in leaf.direct_member_declarations:
                if (ref := decl.value.lexical_reference) is None or (parsed_ref := _enum_key_and_member(ref)) is None: continue
                enum_key, member_name = parsed_ref
                if not (matching_enums := enums_by_short.get(enum_key)): continue
                chosen_enum: str | None = None
                for esym in matching_enums:
                    ecls, emembers = enums_by_symbol[esym]
                    if member_name not in emembers: continue
                    if ecls.module_name == leaf.module_name:
                        chosen_enum = esym
                        break
                    if chosen_enum is None: chosen_enum = esym
                if chosen_enum is None: continue
                attr_bindings.setdefault((decl.name, chosen_enum), []).append(ShadowEnumLeafBinding(leaf_symbol=leaf.symbol, leaf_qualname=leaf.qualname, leaf_file_path=leaf.file_path, leaf_line=leaf.line, enum_member_name=member_name))
        leaf_sym_set = frozenset((leaf.symbol for leaf in leaves))
        intermediates = tuple(sorted((desc_sym for desc_sym in descendants[base_sym] if desc_sym not in leaf_sym_set)))
        is_stateless = all(('__init__' not in leaf.method_names and (not leaf.init_attribute_annotations) for leaf in leaves)) and '__init__' not in base_cls.method_names
        for (attr_name, enum_sym), bindings in attr_bindings.items():
            if len(bindings) != len(leaves) or len({binding.enum_member_name for binding in bindings}) != len(leaves): continue
            enum_cls, emembers = enums_by_symbol[enum_sym]
            if not _covers_enum_members(len(leaves), len(emembers)): continue
            is_same_file = enum_cls.file_path == base_cls.file_path and all((leaf.file_path == base_cls.file_path for leaf in leaves)) and all((prod_classes[inter].file_path == base_cls.file_path for inter in intermediates))
            site = ShadowEnumStrategySite(base_symbol=base_cls.symbol, base_qualname=base_cls.qualname, base_file_path=base_cls.file_path, base_line=base_cls.line, enum_symbol=enum_cls.symbol, enum_qualname=enum_cls.qualname, enum_file_path=enum_cls.file_path, enum_line=enum_cls.line, key_attribute=attr_name, leaf_bindings=tuple(sorted(bindings, key=lambda b: (b.enum_member_name, b.leaf_symbol))), intermediate_symbols=intermediates, total_enum_members=len(emembers), is_stateless=is_stateless, is_same_file=is_same_file, is_registration_authority=base_cls.is_registration_authority)
            candidates.append((site, leaf_sym_set, len(base_ancestors)))
    if not candidates: return ()
    by_exact: dict[tuple[frozenset[str], str, str], list[tuple[ShadowEnumStrategySite, frozenset[str], int]]] = {}
    for entry in candidates:
        site, leaf_set, _depth = entry
        by_exact.setdefault((leaf_set, site.key_attribute, site.enum_symbol), []).append(entry)
    deduped = [max(group, key=lambda item: (item[0].is_registration_authority, -item[2] if item[0].is_registration_authority else item[2], item[0].base_symbol)) for group in by_exact.values()]
    return tuple(sorted([site for site, leaf_set, _depth in deduped if not any((other_site is not site and other_site.key_attribute == site.key_attribute and (other_site.enum_symbol == site.enum_symbol) and (leaf_set < other_leaf_set) for other_site, other_leaf_set, _other_depth in deduped))], key=lambda site: (site.base_file_path, site.base_line, site.base_symbol)))
class ShadowEnumStrategyDetector(CompactClassRepositoryCandidateDetector[ShadowEnumStrategySite]):
    detector_id = 'shadow_enum_strategy'
    finding_spec = finding_spec_template(PatternId.SHADOW_ENUM_STRATEGY, 'Shadow-enum strategy hierarchy mirrors an existing Enum 1:1 (IMPL-2)', "A strategy hierarchy whose concrete leaves map 1:1 onto an existing Enum via a class-attribute key restates the Enum's nominal cases across N+1 classes and a lookup registry. Fold stateless methods directly onto the Enum and delete the shadow hierarchy (`nra codemod collapse-shadow-enum-strategy`).", 'behavior owned directly on the Enum with the shadow strategy hierarchy deleted', 'strategy hierarchy whose concrete leaves map 1:1 onto an existing Enum', (CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.ENUMERATION, CapabilityTag.TYPE_LINEAGE), (ObservationTag.CLASS_FAMILY,))
    finding_renderer = CandidateFindingRenderer(summary=lambda candidate: candidate.describe(), evidence=lambda candidate: candidate.evidence(), metrics=lambda candidate: candidate.metrics())
    def _candidates_from_compact_context(self, context, config): return find_shadow_enum_strategies(context.class_index)
    def detect_focused_report_scope(self, modules, config, includes_path): return [] if not (in_scope_paths := frozenset((module.file_path for module in modules if includes_path(module.path)))) else self._normalize_findings([self._finding_for_candidate(candidate) for candidate in tuple((site for site in find_shadow_enum_strategies(CompactClassFamilyIndex.from_modules(modules.modules)) if site.touched_file_paths() & in_scope_paths))], config)
_NEUTRAL_BASES = frozenset({'object', 'ABC', 'Generic', 'Protocol'})
def _single_field_marker_mixin_site_family_sites(parsed_module: ParsedModule) -> Iterator[RestatingSite]:
    index = parsed_module.syntax_index
    for cls_index, node in index.indexed_nodes_of_type(ast.ClassDef):
        if not node.name.endswith('Mixin') or node.keywords or [base for base in base_names(node) if base not in _NEUTRAL_BASES] or any(ast_within(node.body, FunctionDefinition)):
            continue
        instance_fields: list[str] = []
        has_assign = False
        for _node in node.body:
            match _node:
                case ast.Assign():
                    has_assign = True
                case ast.AnnAssign():
                    if not (name := ExpressionReference.decoded(_node.target).identifier):
                        continue
                    if ast.unparse(_node.annotation).split('[', 1)[0].rsplit('.', 1)[-1] != 'ClassVar':
                        instance_fields.append(name)
        _body_probe_has_assign, _body_probe_instance_fields = (has_assign, instance_fields)
        if _body_probe_has_assign or len(_body_probe_instance_fields) != 1:
            continue
        cls_symbol = qualified(index.lexical_symbol(cls_index), node.name)
        yield restating_site(parsed_module, node, cls_symbol, cls_symbol, (_body_probe_instance_fields[0],))
SingleFieldMarkerMixinSiteFamily = site_family('SingleFieldMarkerMixinSiteFamily', _single_field_marker_mixin_site_family_sites, focused_report_local_only=True)
class SingleFieldMarkerMixinDetector(SingleFamilyRestatedFactDetector, ClassTargetFindingRecipeSynthesizer):
    module_projection_family = SingleFieldMarkerMixinSiteFamily
    recipe_reason = 'Fold single-field marker mixin into its sole concrete owner.'
    restated = RestatedFact(fact='The `*Mixin` carries zero behavior and only a single field, shredding a cohesive record schema into one-field micro-mixins that add base-list noise without factoring shared behavior or cohesive field groups.', owner='The owner is either a cohesive domain base record grouping fields that evolve together (or carrying shared behavior over those fields), or the concrete record class declaring the field directly.', factoring='Fold single-field `*Mixin` bags into the cohesive domain record base (or attach the shared behavior operating on that field to the mixin) and delete empty one-field field-shredding mixins.', operations=(CollapseSingleConsumerMixinOperation,))
    collapse_operation_type = CollapseSingleConsumerMixinOperation
    finding_spec = restated.spec(PatternId.SINGLE_FIELD_MARKER_MIXIN, 'Zero-method `*Mixin` declares only a single field', 'cohesive domain record base or behavior-bearing mixin instead of one-field `*Mixin` bags', 'a class whose name ends with `Mixin` with zero non-neutral bases, zero class keywords, zero methods, zero descriptor bindings, and exactly one annotated instance field', (CapabilityTag.SHARED_ALGORITHM_AUTHORITY, CapabilityTag.NOMINAL_IDENTITY), (ObservationTag.CLASS_FAMILY,))
    def describe(self, sites: Sequence[RestatingSite], context: None) -> str:
        site = sites[0]
        field_name, = site.detail
        return f'`{site.symbol}` is a zero-method, zero-base `*Mixin` declaring only a single field `{field_name}`.'
