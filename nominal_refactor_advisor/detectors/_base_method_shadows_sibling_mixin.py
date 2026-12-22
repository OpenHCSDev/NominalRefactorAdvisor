from __future__ import annotations
import ast
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from nominal_refactor_advisor.ast_tools import CollectedFamily, ParsedModule
from nominal_refactor_advisor.class_families.declarative import declare_record
from nominal_refactor_advisor.class_index import CompactClassFamilyIndex, CompactModuleClassProjectionFamily
from nominal_refactor_advisor.class_mro import ClassMroAuthority, DeclaredBases
from nominal_refactor_advisor.detectors._base import CompactClassIndexMultiProjectionDetector, CompactProjectionGroups, DetectorConfig, FocusedCompactScopeContext, IssueDetector, finding_spec_template
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.observation_shapes import RestatingSite
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.refactors.severed_cooperative_super import _MethodBodyDefaultProbe, _is_abstract_method
from nominal_refactor_advisor.restated_fact_observations import RestatingSiteFamily, RestatingSiteModule
from nominal_refactor_advisor.source_location import SourceLocation
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag
ShadowedSiblingMixinSite = declare_record('ShadowedSiblingMixinSite', [('subclass_file_path', 'str'), ('subclass_line', 'int'), ('subclass_qualname', 'str'), ('method_name', 'str'), ('base_file_path', 'str'), ('base_method_line', 'int'), ('base_qualname', 'str'), ('mixin_file_path', 'str'), ('mixin_method_line', 'int'), ('mixin_qualname', 'str')], namespace={'describe': lambda self: f'`{self.subclass_qualname}.{self.method_name}` resolves in C3 MRO to base default `{self.base_qualname}.{self.method_name}` BEFORE sibling mixin `{self.mixin_qualname}.{self.method_name}`, silently disabling the mixin; have `{self.mixin_qualname}` inherit from `{self.base_qualname}` (or place it ahead of `{self.base_qualname}` in the base list).'})
FieldShadowedSiblingMixinSite = declare_record('FieldShadowedSiblingMixinSite', _bases=(ShadowedSiblingMixinSite,), namespace={'describe': lambda self: f'`{self.subclass_qualname}.{self.method_name}` inherits dataclass field `{self.base_qualname}.{self.method_name}` which shadows sibling mixin method `{self.mixin_qualname}.{self.method_name}` at runtime (instance attribute hides callable); rename the field or the method.'})
AbstractMethodShadowedSiblingMixinSite = declare_record('AbstractMethodShadowedSiblingMixinSite', _bases=(ShadowedSiblingMixinSite,), namespace={'describe': lambda self: f"`{self.subclass_qualname}.{self.method_name}` resolves in C3 MRO to `@abstractmethod` `{self.base_qualname}.{self.method_name}` BEFORE concrete sibling provider `{self.mixin_qualname}.{self.method_name}`, leaving `{self.method_name}` abstract at runtime (`TypeError: Can't instantiate`); place `{self.mixin_qualname}` (or its owning base) ahead of `{self.base_qualname}` in `{self.subclass_qualname}`'s base list."})
ClassMethodStubSite = declare_record('ClassMethodStubSite', [('class_symbol', 'str'), ('method_name', 'str'), ('is_abstract', 'bool'), ('is_noop_stub', 'bool'), ('is_raise_only', 'bool'), ('is_property', 'bool', False), ('is_default_literal_return', 'bool', False)], _bases=(RestatingSite,), namespace={'is_concrete_implementation': lambda self: not self.is_abstract and not self.is_raise_only, 'is_shadowing_base_default': lambda self: self.is_noop_stub or self.is_raise_only or self.is_default_literal_return, 'is_shadowed_by_base_default': lambda self, winner: not self.is_raise_only if winner.is_raise_only else not self.is_shadowing_base_default()})
ClassMethodStubModule = declare_record('ClassMethodStubModule', [('sites', 'tuple[ClassMethodStubSite, ...]')], _bases=(RestatingSiteModule,))
_PROPERTY_DECORATOR_NAMES = frozenset({'property', 'cached_property'})

class ClassMethodStubProjectionFamily(RestatingSiteFamily[ClassMethodStubModule]):
    item_type = ClassMethodStubModule
    focused_report_local_only = False
    @classmethod
    def sites(cls, parsed_module: ParsedModule) -> Iterator[ClassMethodStubSite]:
        if 'class ' not in parsed_module.source: return
        probe = _MethodBodyDefaultProbe()
        def _walk(stmts: Sequence[ast.stmt], class_stack: list[str]) -> Iterator[ClassMethodStubSite]:
            for node in stmts:
                if isinstance(node, ast.ClassDef):
                    class_stack.append(node.name)
                    yield from _walk(node.body, class_stack)
                    class_stack.pop()
                elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and class_stack:
                    class_symbol = f"{parsed_module.module_name}.{'.'.join(class_stack)}"
                    is_noop, is_raise, is_lit = probe.classify(node)
                    yield ClassMethodStubSite(file_path=parsed_module.file_path, lineno=node.lineno, symbol=f'{class_symbol}.{node.name}', group=class_symbol, detail=(node.name,), class_symbol=class_symbol, method_name=node.name, is_abstract=_is_abstract_method(node), is_noop_stub=is_noop, is_raise_only=is_raise, is_property=any((ast.unparse(dec).rsplit('.', 1)[-1] in _PROPERTY_DECORATOR_NAMES for dec in node.decorator_list)), is_default_literal_return=is_lit)
                elif isinstance(node, (ast.If, ast.Try, ast.TryStar, ast.With, ast.AsyncWith, ast.For, ast.AsyncFor, ast.While, ast.Match)):
                    for child in ast.iter_child_nodes(node):
                        if isinstance(child, ast.stmt): yield from _walk((child,), class_stack)
                        elif isinstance(child, (ast.ExceptHandler, ast.match_case)): yield from _walk(child.body, class_stack)
        yield from _walk(parsed_module.module.body, [])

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

def _find_shadowed_sites_from_compact(class_index: CompactClassFamilyIndex, stub_modules: Sequence[ClassMethodStubModule], *, candidate_symbols: Sequence[str] | None=None, precomputed_mros: Mapping[str, tuple[str, ...]] | None=None) -> tuple[ShadowedSiblingMixinSite, ...]:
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

def find_base_methods_shadowing_sibling_mixins(modules: Sequence[ParsedModule]) -> tuple[ShadowedSiblingMixinSite, ...]:
    return _find_shadowed_sites_from_compact(CompactClassFamilyIndex.from_modules(tuple(modules)), tuple((ClassMethodStubModule(module_name=mod.module_name, sites=tuple(ClassMethodStubProjectionFamily.sites(mod))) for mod in modules)))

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
__all__ = ('AbstractMethodShadowedSiblingMixinSite', 'BaseMethodShadowsSiblingMixinDetector', 'ClassMethodStubModule', 'ClassMethodStubProjectionFamily', 'ClassMethodStubSite', 'FieldShadowedSiblingMixinSite', 'ShadowedSiblingMixinSite', 'find_base_methods_shadowing_sibling_mixins')
