from __future__ import annotations
import ast
from collections.abc import Iterator, Sequence
from nominal_refactor_advisor.ast_projection import ExpressionReference
from nominal_refactor_advisor.ast_tools import CollectedFamily, ParsedModule
from nominal_refactor_advisor.class_families.declarative import declare_record
from nominal_refactor_advisor.class_index import CompactClassFamilyIndex, CompactModuleClassProjectionFamily
from nominal_refactor_advisor.detectors._base import CompactClassIndexMultiProjectionDetector, CompactProjectionGroups, DetectorConfig, FocusedCompactScopeContext, finding_spec_template
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.observation_shapes import DetailNamedSite, RestatingSite
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.refactors.mapping_read_decode import dataclass_field_properties
from nominal_refactor_advisor.restated_fact_observations import NestedClassSiteFamily, RestatingSiteModule
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag
_DESCRIPTOR_DECORATORS = frozenset({'property', 'abstractmethod', 'setter', 'getter', 'deleter'})
_CLASS_LEVEL_ANNOTATIONS = frozenset({'ClassVar', 'InitVar'})
ClassBindingSite = declare_record('ClassBindingSite', [('class_symbol', 'str'), ('unbound_field', 'bool'), ('descriptor', 'bool')], _bases=(DetailNamedSite, RestatingSite))
ClassBindingModule = declare_record('ClassBindingModule', [('sites', 'tuple[ClassBindingSite, ...]')], _bases=(RestatingSiteModule,))
ShadowedFieldSite = declare_record('ShadowedFieldSite', [('field', 'ClassBindingSite'), ('descriptor', 'ClassBindingSite')])

def _decorator_called_name(dec: ast.expr) -> str:
    match dec:
        case ast.Name(id=n) | ast.Attribute(attr=n) | ast.Call(func=ast.Name(id=n) | ast.Attribute(attr=n)): return n
    return ExpressionReference.decoded(dec).called_name

def _annotation_leaf(node: ast.expr) -> str:
    while isinstance(node, ast.Subscript): node = node.value
    match node:
        case ast.Name(id=n) | ast.Attribute(attr=n): return n
        case ast.Constant(value=str(text)): return text.partition('[')[0].rpartition('.')[2]
    return ExpressionReference.decoded(node).called_name

class ClassBindingProjectionFamily(NestedClassSiteFamily[ClassBindingModule]):
    item_type = ClassBindingModule
    focused_report_local_only = False
    @classmethod
    def class_sites(cls, parsed_module: ParsedModule, node: ast.ClassDef, qualname: tuple[str, ...]) -> Iterator[ClassBindingSite]:
        cls_sym = f"{parsed_module.module_name}.{'.'.join(qualname)}"
        decs = node.decorator_list
        owns_fields = any((isinstance(d, ast.Call) and _decorator_called_name(d) == 'dataclass' and any((kw.arg == 'slots' and isinstance(kw.value, ast.Constant) and kw.value.value is True for kw in d.keywords)) for d in decs))
        deletes_fields = bool(decs) and any((_decorator_called_name(d) == 'dataclass' for d in decs)) and not owns_fields
        def _site(name: str, ln: int, *, unbound: bool=False, desc: bool=False) -> ClassBindingSite: return ClassBindingSite(file_path=parsed_module.file_path, lineno=ln, symbol=f'{cls_sym}.{name}', group=cls_sym, detail=(name,), class_symbol=cls_sym, unbound_field=unbound, descriptor=desc)
        for stmt in node.body:
            match stmt:
                case ast.AnnAssign(target=ast.Name(id=name), annotation=ann):
                    yield _site(name, stmt.lineno, unbound=_annotation_leaf(ann) not in _CLASS_LEVEL_ANNOTATIONS and deletes_fields and not dataclass_field_properties(stmt)[0])
                case ast.Assign(targets=tgts):
                    for t in tgts:
                        if isinstance(t, ast.Name): yield _site(t.id, stmt.lineno)
                case ast.FunctionDef(name=name, decorator_list=sdecs) | ast.AsyncFunctionDef(name=name, decorator_list=sdecs):
                    yield _site(name, stmt.lineno, desc=bool(sdecs) and any((_decorator_called_name(d) in _DESCRIPTOR_DECORATORS for d in sdecs)))

def _shadowed_fields(class_index: CompactClassFamilyIndex, binding_modules: Sequence[ClassBindingModule]) -> Iterator[ShadowedFieldSite]:
    bindings: dict[tuple[str, str], ClassBindingSite] = {}
    for m in binding_modules:
        for s in m.sites: bindings.setdefault((s.class_symbol, s.name), s)
    authority = class_index.declared_mro_authority
    for (cls_sym, name), fsite in sorted(bindings.items()):
        if fsite.unbound_field and cls_sym in class_index.classes_by_symbol:
            for anc in authority.lookup_prefix(cls_sym)[1:]:
                if (b := bindings.get((anc.symbol, name))) is None: continue
                if b.descriptor: yield ShadowedFieldSite(fsite, b)
                if not b.unbound_field: break

class DataclassFieldShadowedByDescriptorDetector(CompactClassIndexMultiProjectionDetector):
    detector_id = 'dataclass_field_shadowed_by_descriptor'
    supports_focused_report_scope = True
    module_projection_families = (ClassBindingProjectionFamily, CompactModuleClassProjectionFamily)
    finding_spec = finding_spec_template(PatternId.DATACLASS_FIELD_SHADOWED_BY_DESCRIPTOR, 'Dataclass field hidden by an inherited property or abstract member (FAIL-LOUD)', "A dataclass field with no default leaves no class attribute, because `@dataclass` deletes it, so an ancestor's property or abstract member under the same name is what the class carries: construction fails on a setter-less property, or the class stays abstract and cannot be instantiated.", "declare the shared fact on the base as what every member is: a field (members redeclare it as their own), or type the base's consumer by its receiver instead of declaring an abstract property", 'dataclass member redeclaring as a no-default field a name its base declares as a property or abstract member', (CapabilityTag.FAIL_LOUD_CONTRACTS, CapabilityTag.MRO_ORDERING), (ObservationTag.CLASS_FAMILY,))
    @classmethod
    def focused_context_modules_by_family(cls, scope_context: FocusedCompactScopeContext) -> dict[type[CollectedFamily], frozenset[str] | None]:
        tmods = scope_context.target_items_by_family.get(ClassBindingProjectionFamily, ())
        cands = {s.class_symbol for m in tmods for s in m.sites if s.unbound_field}  # type: ignore[attr-defined]
        ci = scope_context.class_index
        for dcls in {s.class_symbol for m in tmods for s in m.sites if s.descriptor}: cands.update(ci.descendant_symbols(dcls))  # type: ignore[attr-defined]
        if not cands: return {}
        authority = ci.declared_mro_authority
        needed = set(cands)
        for fcls in cands:
            if fcls in ci.classes_by_symbol: needed.update((a.symbol for a in authority.lookup_prefix(fcls)[1:]))
        return {ClassBindingProjectionFamily: scope_context.module_names_for_symbols(needed)}
    def _findings_from_compact_projection_groups_context(self, projections_by_family: CompactProjectionGroups, context: object | None, config: DetectorConfig) -> list[RefactorFinding]:
        return [self.build_finding(f'`{s.field.symbol}` is a dataclass field with no default, so `@dataclass` deletes its class attribute and `{s.descriptor.symbol}`, a property or abstract member, is what the class carries: construction assigns through a setter-less property or the class stays abstract.', (s.field.location, s.descriptor.location)) for s in _shadowed_fields(CompactClassFamilyIndex.require(context), ClassBindingProjectionFamily.modules_in(projections_by_family))]

__all__ = ('ClassBindingModule', 'ClassBindingProjectionFamily', 'ClassBindingSite', 'DataclassFieldShadowedByDescriptorDetector', 'ShadowedFieldSite')
