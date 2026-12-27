from __future__ import annotations
from nominal_refactor_advisor.ast_tools import collected_family
from dataclasses import dataclass
import ast
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from enum import Enum, IntEnum, StrEnum
from typing import Protocol
from nominal_refactor_advisor.ast_projection import visit_children
from nominal_refactor_advisor.ast_tools import ParsedModule, is_docstring_statement
from nominal_refactor_advisor.class_index import CompactClassFamilyIndex, CompactIndexedClass, NoDataclassDeclaration
from nominal_refactor_advisor.declared_family import DeclaredFamily
from nominal_refactor_advisor.detectors._base import SingleProjectionSpecDetector, finding_spec_template, path_outside_scope as _path_outside_scope
from nominal_refactor_advisor.detectors._relocation_escapes import is_test_module_path
from nominal_refactor_advisor.models import SourceLocation
from nominal_refactor_advisor.needed_input import NeededInput
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.refactors.collapse_mixin import CollapseSingleConsumerMixinOperation, evaluate_collapse_mixin_finding
from nominal_refactor_advisor.refactors.false_distinctions import ClassTargetFindingRecipeSynthesizer
from nominal_refactor_advisor.refactors.finding_recipes import FindingRecipeSynthesizer, PrimaryEvidenceActionKeysMixin
from nominal_refactor_advisor.registration_facets import _string_constant
from nominal_refactor_advisor.semantic_match import base_simple_name as _base_simple_name, is_ast
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag
from nominal_refactor_advisor.value_graph import FastSlottedState
_MAX_CEREMONY_CALL_SITES = 2
_MAX_CEREMONY_METHODS = 3
_REQUIRED_DATACLASS_FLAGS = frozenset({'frozen', 'slots'})
_EXCLUDED_BASE_MARKERS = frozenset({DeclaredFamily.__name__, 'NullMember', Protocol.__name__, Enum.__name__, IntEnum.__name__, StrEnum.__name__})
_OPEN_EXTENSION_KEYWORDS = frozenset({'open_extension', 'extensible'})
_OPEN_EXTENSION_NAME_MARKERS = ('Extension', 'Plugin', 'Hook')
_HOLLOW_MAX_BODY_STMTS = 3
_HOLLOW_MAX_BODY_SPAN_LINES = 10
_TYPE_REF_NAME_RE = re.compile('\\b_?[A-Z][A-Za-z0-9_]*\\b')
_CLASSITIS_MIN_HOLLOW_SUBCLASSES = 6
_CLASSITIS_MIN_HOLLOW_RATIO = 0.75
_CLASSITIS_MAX_HOLLOW_METHODS = 1
_CLASSITIS_MAX_HOLLOW_ATTRS = 2
_CLASSITIS_EXCLUDED_BASE_NAMES: frozenset[str] = frozenset({'Enum', 'IntEnum', 'StrEnum', 'Flag', 'IntFlag', 'Exception', 'BaseException', 'Protocol', 'TypedDict', 'NamedTuple'})
@dataclass(frozen=True, slots=True)
class DelegatingWrapperCandidateRecord(FastSlottedState):
    class_symbol: str
    location: SourceLocation
    field_names: tuple[str, ...]
    field_type_names: tuple[str, ...]
    delegated_owner_fields: tuple[str, ...]
    non_dunder_method_count: int
    is_family_member: bool
    class_line_span: int
@dataclass(frozen=True, slots=True)
class ClassInstantiationRecord(FastSlottedState):
    called_name: str
    location: SourceLocation
@dataclass(frozen=True, slots=True)
class SlopFactoryModuleProjection(FastSlottedState):
    file_path: str
    module_name: str
    wrapper_candidates: tuple[DelegatingWrapperCandidateRecord, ...]
    instantiations: tuple[ClassInstantiationRecord, ...]
    open_extension_symbols: tuple[str, ...]
    direct_value_references: tuple[tuple[str, str], ...] = ()
    substantive_class_symbols: tuple[str, ...] = ()

def _annotation_simple_name(ann: ast.expr) -> str: return ann.id if isinstance(ann, ast.Name) else ann.attr if isinstance(ann, ast.Attribute) else _annotation_simple_name(ann.value) if isinstance(ann, ast.Subscript) else ''
def _is_true_constant(expr: ast.expr) -> bool: return isinstance(expr, ast.Constant) and expr.value is True
def _called_simple_name(call: ast.Call) -> str: return f.id if isinstance((f := call.func), ast.Name) else f.attr if isinstance(f, ast.Attribute) else ''
def _self_attr_name(expr: ast.expr) -> str: return expr.attr if isinstance(expr, ast.Attribute) and isinstance(expr.value, ast.Name) and expr.value.id == 'self' else ''

def _stmt_is_substantive_method(stmt: ast.stmt) -> bool:
    if not isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)): return False
    body = stmt.body[1:] if stmt.body and is_docstring_statement(stmt.body[0]) else stmt.body
    return bool(body) and (len(body) > _HOLLOW_MAX_BODY_STMTS or (body[-1].end_lineno or body[-1].lineno) - body[0].lineno >= _HOLLOW_MAX_BODY_SPAN_LINES or any((is_ast(n, (ast.If, ast.For, ast.AsyncFor, ast.While, ast.Try, ast.TryStar, ast.Match, ast.With, ast.AsyncWith, ast.ListComp, ast.DictComp, ast.SetComp, ast.GeneratorExp, ast.FunctionDef, ast.AsyncFunctionDef)) for s in body for n in ast.walk(s))))

def _delegated_fields_in_methods(methods: Sequence[ast.FunctionDef | ast.AsyncFunctionDef], field_names: frozenset[str]) -> tuple[str, ...]:
    if len(field_names) != 2: return ()
    ordered = tuple(sorted(field_names))
    delegated: set[str] = set()
    for method in methods:
        for node in ast.walk(method):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and (owner_field := _self_attr_name(node.func.value)) in field_names:
                arg_field = ordered[1] if owner_field == ordered[0] else ordered[0]
                if any((_self_attr_name(a) == arg_field for a in (*node.args, *(kw.value for kw in node.keywords)))): delegated.add(owner_field)
    return tuple(sorted(delegated)) if len(delegated) == 1 else ()

def _wrapper_candidate_from_class(stmt: ast.ClassDef, *, class_symbol: str, file_path: str) -> DelegatingWrapperCandidateRecord | None:
    if not any(({kw.arg for kw in dec.keywords if kw.arg in _REQUIRED_DATACLASS_FLAGS and _is_true_constant(kw.value)} >= _REQUIRED_DATACLASS_FLAGS for dec in stmt.decorator_list if isinstance(dec, ast.Call) and _base_simple_name(dec.func) == 'dataclass')): return None
    field_names: list[str] = []; field_type_names: list[str] = []; methods: list[ast.FunctionDef | ast.AsyncFunctionDef] = []
    for item in stmt.body:
        if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name) and (ann_name := _annotation_simple_name(item.annotation)) != 'ClassVar':
            field_names.append(item.target.id); field_type_names.append(ann_name)
        elif isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and not (item.name.startswith('__') and item.name.endswith('__')): methods.append(item)
    return None if len(field_names) != 2 or not methods or not (delegated := _delegated_fields_in_methods(methods, frozenset(field_names))) else DelegatingWrapperCandidateRecord(class_symbol=class_symbol, location=SourceLocation(file_path, stmt.lineno, stmt.name), field_names=tuple(field_names), field_type_names=tuple(field_type_names), delegated_owner_fields=delegated, non_dunder_method_count=len(methods), is_family_member=bool({_base_simple_name(b) for b in stmt.bases} & _EXCLUDED_BASE_MARKERS) or any((kw.arg == 'declared_name' for kw in stmt.keywords)), class_line_span=max(1, (stmt.end_lineno or stmt.lineno) - stmt.lineno + 1))

def _annotation_type_names(root: ast.AST) -> set[str]:
    names: set[str] = set()
    def _visit(node: ast.AST) -> None:
        match node:
            case ast.Name(id=nid) if (s := nid.lstrip('_')) and s[0].isupper(): names.add(nid)
            case ast.Attribute(attr=attr, value=val):
                if (s := attr.lstrip('_')) and s[0].isupper(): names.add(attr)
                _visit(val)
            case ast.Constant() if (text := _string_constant(node)): names.update(_TYPE_REF_NAME_RE.findall(text))
            case _: visit_children(node, _visit)
    _visit(root)
    return names

def _slop_factory_module_family_collect(parsed_module: ParsedModule) -> list[SlopFactoryModuleProjection]:
    if is_test_module_path(parsed_module.file_path):
        return []
    wrappers: list[DelegatingWrapperCandidateRecord] = []
    instantiations: list[ClassInstantiationRecord] = []
    open_ext: list[str] = []
    substantive_classes: list[str] = []
    direct_refs: set[tuple[str, str]] = set()
    class_stack: list[str] = []

    def _enclosing() -> str:
        return f"{parsed_module.module_name}.{'.'.join(class_stack)}" if class_stack else ''

    def _rec_ann(expr: ast.expr | None) -> None:
        if expr is not None:
            owner = _enclosing()
            direct_refs.update(((name, owner) for name in _annotation_type_names(expr)))

    def _walk(node: ast.AST, *, top_level: bool=False) -> None:
        match node:
            case ast.Import() | ast.ImportFrom() | ast.Delete():
                return
            case ast.If() if ast.unparse(node.test).rsplit('.', 1)[-1] == 'TYPE_CHECKING':
                for s in node.orelse:
                    _walk(s)
            case ast.ClassDef():
                for d in node.decorator_list:
                    _walk(d)
                class_stack.append(node.name)
                if top_level:
                    csym = f"{parsed_module.module_name}.{'.'.join(class_stack)}"
                    if any((kw.arg in _OPEN_EXTENSION_KEYWORDS and _is_true_constant(kw.value) for kw in node.keywords)):
                        open_ext.append(csym)
                    if any((_stmt_is_substantive_method(s) for s in node.body)):
                        substantive_classes.append(csym)
                    if (cand := _wrapper_candidate_from_class(node, class_symbol=csym, file_path=parsed_module.file_path)) is not None:
                        wrappers.append(cand)
                for s in node.body:
                    _walk(s, top_level=top_level)
                class_stack.pop()
            case ast.AnnAssign():
                _rec_ann(node.annotation)
                if node.value:
                    _walk(node.value)
            case ast.Assign() | ast.AugAssign():
                _walk(node.value)
            case ast.FunctionDef() | ast.AsyncFunctionDef():
                for d in node.decorator_list:
                    _walk(d)
                for a in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs):
                    _rec_ann(a.annotation)
                if node.args.vararg:
                    _rec_ann(node.args.vararg.annotation)
                if node.args.kwarg:
                    _rec_ann(node.args.kwarg.annotation)
                _rec_ann(node.returns)
                for d in (*node.args.defaults, *(kd for kd in node.args.kw_defaults if kd is not None)):
                    _walk(d)
                for s in node.body:
                    _walk(s)
            case ast.Call():
                if (s := (called := _called_simple_name(node)).lstrip('_')) and s[0].isupper():
                    instantiations.append(ClassInstantiationRecord(called_name=called, location=SourceLocation(parsed_module.file_path, node.lineno, called)))
                visit_children(node, _walk)
            case ast.Name(id=nid):
                if (s := nid.lstrip('_')) and s[0].isupper():
                    direct_refs.add((nid, _enclosing()))
            case ast.Attribute(attr=attr, value=val):
                if (s := attr.lstrip('_')) and s[0].isupper():
                    direct_refs.add((attr, _enclosing()))
                _walk(val)
            case _:
                visit_children(node, _walk)
    for stmt in parsed_module.module.body:
        _walk(stmt, top_level=True)
    return [] if not any((wrappers, instantiations, open_ext, direct_refs, substantive_classes)) else [SlopFactoryModuleProjection(file_path=parsed_module.file_path, module_name=parsed_module.module_name, wrapper_candidates=tuple(wrappers), instantiations=tuple(instantiations), open_extension_symbols=tuple(open_ext), direct_value_references=tuple(sorted(direct_refs)), substantive_class_symbols=tuple(substantive_classes))]
SlopFactoryModuleFamily = collected_family('SlopFactoryModuleFamily', _slop_factory_module_family_collect, item_type=SlopFactoryModuleProjection, focused_report_local_only=False)

def _is_declared_family_or_protocol(cls: CompactIndexedClass, class_index: CompactClassFamilyIndex) -> bool:
    return bool({b.rsplit('.', 1)[-1] for b in cls.declared_base_names} & _EXCLUDED_BASE_MARKERS) or any(((anc := class_index.classes_by_symbol.get(asym)) is not None and bool({b.rsplit('.', 1)[-1] for b in anc.declared_base_names} & _EXCLUDED_BASE_MARKERS) for asym in class_index.ancestor_symbols(cls.symbol)))

def _is_single_consumer_mixin_candidate(cls: CompactIndexedClass, sole_child: CompactIndexedClass, class_index: CompactClassFamilyIndex, open_ext_symbols: frozenset[str], instantiated_names: frozenset[str], value_ref_owners_by_name: Mapping[str, frozenset[str]]) -> bool:
    if cls.symbol in open_ext_symbols or any((m in cls.simple_name for m in _OPEN_EXTENSION_NAME_MARKERS)) or _is_declared_family_or_protocol(cls, class_index) or cls.simple_name in instantiated_names: return False
    if any((owner not in {cls.symbol, sole_child.symbol} for owner in value_ref_owners_by_name.get(cls.simple_name, frozenset()))): return False
    if cls.is_abstract and 'Mixin' not in cls.simple_name and cls.symbol not in sole_child.resolved_base_symbols: return False
    return cls.is_abstract or len(sole_child.declared_base_names) >= 2 or any((b in class_index.classes_by_symbol for b in cls.resolved_base_symbols)) or 'Mixin' in cls.simple_name


class SingleConsumerMixinDetector(
    SingleProjectionSpecDetector[SlopFactoryModuleProjection],
    ClassTargetFindingRecipeSynthesizer,
):
    primary_projection_family = SlopFactoryModuleFamily
    detector_id = 'single_consumer_mixin'
    recipe_reason = 'Fold single-consumer mixin back into its sole concrete owner.'
    collapse_operation_type = CollapseSingleConsumerMixinOperation
    finding_spec = finding_spec_template(PatternId.SINGLE_CONSUMER_MIXIN, 'Single-consumer mixin horizontally slices one concrete owner', 'An uninstantiated mixin or horizontal-slice base class with exactly one concrete subclass in the repository inflates MRO depth without sharing behavior across a family. Fold it back into its sole owner with `nra codemod collapse-mixin` or extract a composed collaborator field — never replace it with a 1-caller pass-through facade.', 'methods folded into the sole concrete owner (`nra codemod collapse-mixin`) or a genuine composed collaborator field (never a 1-caller pass-through facade)', 'an uninstantiated base/mixin class with exactly 1 concrete subclass', (CapabilityTag.MRO_ORDERING, CapabilityTag.TYPE_LINEAGE), (ObservationTag.CLASS_FAMILY,))
    def _match_specs(self, class_index: CompactClassFamilyIndex, projections: Sequence[SlopFactoryModuleProjection], in_scope_paths: frozenset[str]) -> list[tuple[str, tuple[SourceLocation, ...]]]:
        classes = class_index.classes_by_symbol
        if in_scope_paths:
            in_scope_syms = {s for s, c in classes.items() if c.file_path in in_scope_paths and not is_test_module_path(c.file_path)}
            candidate_syms = sorted(in_scope_syms | {a for s in in_scope_syms for a in class_index.ancestor_symbols(s) if a in classes})
        else: candidate_syms = sorted(classes)
        raw_pairs: list[tuple[CompactIndexedClass, CompactIndexedClass]] = []
        for sym in candidate_syms:
            if is_test_module_path((cls := classes[sym]).file_path): continue
            concrete_desc = [dc for ds in class_index.descendant_symbols(sym) if (dc := classes.get(ds)) is not None and not dc.is_abstract and not is_test_module_path(dc.file_path)]
            if len(concrete_desc) == 1 and not _path_outside_scope((cls.file_path, concrete_desc[0].file_path), in_scope_paths): raw_pairs.append((cls, concrete_desc[0]))
        if not raw_pairs: return []
        open_ext = frozenset((sym for p in projections for sym in p.open_extension_symbols))
        instantiated = frozenset((i.called_name for p in projections for i in p.instantiations))
        ref_owners: dict[str, set[str]] = defaultdict(set)
        for p in projections:
            if not is_test_module_path(p.file_path):
                for rn, osym in p.direct_value_references: ref_owners[rn].add(osym)
        owners_frozen = {n: frozenset(oset) for n, oset in ref_owners.items()}
        return [(f'`{cls.simple_name}` is a single-consumer mixin/helper with exactly 1 concrete subclass (`{sc.simple_name}`): fold it back into `{sc.simple_name}` via `nra codemod collapse-mixin {cls.file_path} {cls.qualname}` or extract a composed collaborator field — never replace it with a 1-caller pass-through facade.', (SourceLocation(cls.file_path, cls.line, cls.qualname), SourceLocation(sc.file_path, sc.line, sc.qualname))) for cls, sc in raw_pairs if _is_single_consumer_mixin_candidate(cls, sc, class_index, open_ext, instantiated, owners_frozen)]

def _is_excluded_classitis_base(cls: CompactIndexedClass, class_index: CompactClassFamilyIndex) -> bool:
    return cls.simple_name in _CLASSITIS_EXCLUDED_BASE_NAMES or any((b in _CLASSITIS_EXCLUDED_BASE_NAMES for b in cls.declared_base_names)) or any(((anc := class_index.classes_by_symbol.get(a)) is not None and anc.simple_name in _CLASSITIS_EXCLUDED_BASE_NAMES for a in class_index.ancestors_by_symbol.get(cls.symbol, ())))

class HorizontalSubclassExplosionDetector(SingleProjectionSpecDetector[SlopFactoryModuleProjection]):
    primary_projection_family = SlopFactoryModuleFamily
    detector_id = 'horizontal_subclass_explosion'
    finding_spec = finding_spec_template(PatternId.HORIZONTAL_SUBCLASS_EXPLOSION, 'Base class has horizontal explosion of tiny hollow subclasses', 'A base class with many tiny leaf subclasses that each override at most 1 method and bind at most 2 attributes creates classitis boilerplate; collapse hollow wrappers into a parameterized instance, mixin on the authority, or declarative registration.', 'parameterized authority or declarative registration instead of tiny hollow subclasses', 'a base class with >= 6 tiny hollow leaf subclasses', (CapabilityTag.TYPE_LINEAGE, CapabilityTag.NOMINAL_IDENTITY), (ObservationTag.CLASS_FAMILY,))
    def _match_specs(self, class_index: CompactClassFamilyIndex, projections: Sequence[SlopFactoryModuleProjection], in_scope_paths: frozenset[str]) -> list[tuple[str, tuple[SourceLocation, ...]]]:
        substantive_symbols = frozenset((sym for p in projections for sym in p.substantive_class_symbols))
        matches: list[tuple[str, tuple[SourceLocation, ...]]] = []
        for sym in sorted(class_index.classes_by_symbol):
            if is_test_module_path((cls := class_index.classes_by_symbol[sym]).file_path) or _is_excluded_classitis_base(cls, class_index): continue
            direct_concrete = [cc for cs in class_index.children_by_symbol.get(sym, ()) if (cc := class_index.classes_by_symbol.get(cs)) is not None and not cc.is_abstract and not is_test_module_path(cc.file_path)]
            if len(direct_concrete) < _CLASSITIS_MIN_HOLLOW_SUBCLASSES: continue
            hollow = [cc for cc in direct_concrete if not cc.is_abstract and cc.dataclass_declaration == NoDataclassDeclaration() and cc.symbol not in substantive_symbols and not class_index.children_by_symbol.get(cc.symbol) and len(cc.callable_member_declarations) <= _CLASSITIS_MAX_HOLLOW_METHODS and len(cc.direct_member_declarations) <= _CLASSITIS_MAX_HOLLOW_ATTRS]
            if len(hollow) < _CLASSITIS_MIN_HOLLOW_SUBCLASSES or len(hollow) / len(direct_concrete) < _CLASSITIS_MIN_HOLLOW_RATIO or _path_outside_scope((cls.file_path, *(c.file_path for c in hollow[:4])), in_scope_paths): continue
            matches.append((f"Base class `{cls.simple_name}` has horizontal subclass explosion: {len(hollow)}/{len(direct_concrete)} direct concrete subclasses are tiny hollow wrappers (<= {_CLASSITIS_MAX_HOLLOW_METHODS} method, <= {_CLASSITIS_MAX_HOLLOW_ATTRS} attrs), e.g. {', '.join((f'`{c.simple_name}`' for c in hollow[:4]))}. Collapse hollow subclasses via `nra codemod collapse-hollow-subclasses {cls.file_path} {cls.qualname}` (or into a parameterized instance, mixin, or declarative registration on the authority).", (SourceLocation(cls.file_path, cls.line, cls.qualname), *(SourceLocation(c.file_path, c.line, c.qualname) for c in hollow))))
        return matches

class CeremonyBoundWrapperDetector(SingleProjectionSpecDetector[SlopFactoryModuleProjection]):
    primary_projection_family = SlopFactoryModuleFamily
    detector_id = 'ceremony_bound_wrapper'
    finding_spec = finding_spec_template(PatternId.CEREMONY_BOUND_WRAPPER, 'Ceremony `(owner, arg)` wrapper adds net-positive LOC over too few call sites or methods', 'A frozen/slotted 2-field wrapper class that forwards `self.<arg>` into `self.<owner>.<m>(...)` and is instantiated at <= 2 distinct call sites or wraps <= 3 methods adds ceremony indirection without a real multi-caller cluster. Inline it back onto the owner or pass the argument directly.', 'direct owner methods or a genuine multi-caller bound object (>= 4 methods and >= 3 call sites)', 'a frozen/slotted 2-field delegating wrapper with <= 2 instantiation sites or <= 3 methods', (CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.TYPE_LINEAGE), (ObservationTag.CLASS_FAMILY,))
    def _match_specs(self, class_index: CompactClassFamilyIndex, projections: Sequence[SlopFactoryModuleProjection], in_scope_paths: frozenset[str]) -> list[tuple[str, tuple[SourceLocation, ...]]]:
        instantiations_by_name: dict[str, list[ClassInstantiationRecord]] = defaultdict(list)
        candidates: list[DelegatingWrapperCandidateRecord] = []
        for p in projections:
            candidates.extend(p.wrapper_candidates)
            for i in p.instantiations: instantiations_by_name[i.called_name].append(i)
        matches: list[tuple[str, tuple[SourceLocation, ...]]] = []
        for cand in sorted(candidates, key=lambda item: (item.location.file_path, item.location.line)):
            if cand.is_family_member or _path_outside_scope((cand.location.file_path,), in_scope_paths) or ((idx := class_index.classes_by_symbol.get(cand.class_symbol)) is not None and _is_declared_family_or_protocol(idx, class_index)) or not any((bool(class_index.symbols_by_simple_name.get(ft)) for fn, ft in zip(cand.field_names, cand.field_type_names) if fn in cand.delegated_owner_fields and ft)): continue
            call_sites = instantiations_by_name.get(cand.location.symbol, [])
            n_calls = len({(s.location.file_path, s.location.line) for s in call_sites})
            reasons = [*([] if n_calls > _MAX_CEREMONY_CALL_SITES else [f'instantiated at only {n_calls} call site(s)']), *([] if cand.non_dunder_method_count > _MAX_CEREMONY_METHODS else [f'wraps only {cand.non_dunder_method_count} method(s) across {cand.class_line_span} LOC'])]
            if reasons:
                matches.append((f"`{cand.location.symbol}` is a ceremony frozen/slotted delegating wrapper over {', '.join((f'`self.{f}`' for f in cand.delegated_owner_fields))} ({'; '.join(reasons)}): inline it back onto the owner or pass the argument directly (only bind when >= 4 methods AND >= 3 distinct call sites share the argument).", (cand.location, *(s.location for s in call_sites[:3]))))
        return matches

__all__ = ('CeremonyBoundWrapperDetector', 'ClassInstantiationRecord', 'DelegatingWrapperCandidateRecord', 'HorizontalSubclassExplosionDetector', 'SingleConsumerMixinDetector', 'SlopFactoryModuleFamily', 'SlopFactoryModuleProjection')
class SingleConsumerMixinFindingRecipeSynthesizer(PrimaryEvidenceActionKeysMixin, FindingRecipeSynthesizer):
    @classmethod
    def target_detector_types(cls): return (SingleConsumerMixinDetector,)
    def evaluate_recipe_for_finding(self, finding, context=None): return self.rejected_evaluation('collapsing a single-consumer mixin requires source context', (NeededInput.PROOF,)) if context is None else evaluate_collapse_mixin_finding(self, finding, context)
from nominal_refactor_advisor.refactors import inheritance_family_recipes as _inheritance_family_recipes  # noqa: F401
from nominal_refactor_advisor.refactors import dispatch_registry_family_recipes as _dispatch_registry_family_recipes  # noqa: F401
from nominal_refactor_advisor.refactors import wire_projection_builder_family_recipes as _wire_projection_builder_family_recipes  # noqa: F401
from nominal_refactor_advisor.refactors import hollow_enum_collapse as _hollow_enum_collapse  # noqa: F401
