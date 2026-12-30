from __future__ import annotations
from nominal_refactor_advisor.restated_fact_observations import site_family
from nominal_refactor_advisor.ast_tools import collected_family
import ast
from functools import singledispatch
import re
from abc import abstractmethod
from collections import defaultdict, deque
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from nominal_refactor_advisor.ast_tools import CollectedFamily, ParsedModule
from nominal_refactor_advisor.class_index import CompactClassFamilyIndex, CompactIndexedClass, CompactModuleClassProjectionFamily
from nominal_refactor_advisor.detectors._base import CompactClassIndexMultiProjectionDetector, CompactProjectionGroups, DetectorConfig, FocusedCompactScopeContext, SingleProjectionSpecDetector, finding_spec_template
from nominal_refactor_advisor.detectors._relocation_escapes import is_test_module_path
from nominal_refactor_advisor.models import RefactorFinding, SourceLocation
from nominal_refactor_advisor.observation_shapes import DetailNamedSite, RestatingSite
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.refactors.finding_recipes import SourceDesignLeadRecipeSynthesizer
from nominal_refactor_advisor.refactors.type_test_dispatch import DispatchKind
from nominal_refactor_advisor.restated_fact_observations import COMPREHENSION_NODES, RestatingSiteModule
from nominal_refactor_advisor.semantic_match import as_ast, base_simple_name as _base_simple_name, constant_str
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag
from nominal_refactor_advisor.value_graph import FastSlottedState

_DECLARED_FAMILY_NAME = 'DeclaredFamily'
_NULL_MEMBER_NAME = 'NullMember'
_LOOKUP_METHODS = frozenset({'member_named', 'member_or_default'})
_SOURCE_PREFILTER_TOKENS = (_DECLARED_FAMILY_NAME, 'declared_name', _NULL_MEMBER_NAME, 'member_named', 'member_or_default')
_WRAPPER_ANNOTATION_NAMES = frozenset({'Optional', 'type', 'Type'})
_WIRE_DISCRIMINATOR_ATTRS = frozenset({'action', 'code', 'command', 'event', 'kind', 'method', 'op', 'raw', 'tag', 'type', 'value'})
_WIRE_FRAME_NAME_MARKERS = ('Envelope', 'Frame', 'Header', 'Message', 'Notification', 'Packet', 'Payload', 'Protocol', 'Request', 'Rpc')
_OPEN_EXTENSION_KEYWORDS = frozenset({'open_extension', 'extensible'})
_OPEN_EXTENSION_NAME_MARKERS = ('Extension', 'Plugin', 'Hook')
_POLICY_CAPABILITY_NAME_MARKERS = ('Policy', 'Limit', 'Capability', 'Guard', 'Budget', 'Quota', 'Throttle', 'Constraint', 'Enforcement', 'Override', 'Compaction', 'Retention', 'Timeout', 'Retry', 'RateLimit', 'Safety', 'Permission')
_MAX_NARROW_SHADOW_LEAVES = 2
@dataclass(frozen=True, slots=True)
class DeclaredFamilyMemberRecord(FastSlottedState):
    class_symbol: str
    simple_name: str
    location: SourceLocation
    declared_name: str
    declared_name_is_none: bool
    is_null_member: bool
    affix: str
    is_open_extension: bool
@dataclass(frozen=True, slots=True)
class FamilyLookupSiteRecord(FastSlottedState):
    location: SourceLocation
    enclosing_class_symbol: str
    function_name: str
    target_family_name: str
    target_is_cls: bool
    method_name: str
    def resolved_root_symbols(self, roots_by_member, family_roots_by_simple_name): return (() if not self.enclosing_class_symbol else tuple(roots_by_member.get(self.enclosing_class_symbol, ()))) if self.target_is_cls else tuple((r.symbol for r in family_roots_by_simple_name.get(self.target_family_name, ())))
@dataclass(frozen=True, slots=True)
class NominalMemberLookupRecord(FamilyLookupSiteRecord):
    param_name: str
    param_type_name: str
    attr_names: tuple[str, ...]
@dataclass(frozen=True, slots=True)
class ValueRegistryAxisRecord(FastSlottedState):
    axis_name: str
    location: SourceLocation
    choice_names: tuple[str, ...]
    exact_strings: tuple[str, ...] = ()
    embedded_class_tokens: tuple[str, ...] = ()
    bool_flag_stems: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ValueRegistryBuilderTableRecord(FastSlottedState):
    table_name: str
    location: SourceLocation
    key_names: tuple[str, ...]
    constructed_class_names: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ShadowDeclaredFamilyModuleProjection(FastSlottedState):
    file_path: str
    module_name: str
    members: tuple[DeclaredFamilyMemberRecord, ...]
    lookups: tuple[NominalMemberLookupRecord, ...]
    lookup_sites: tuple[FamilyLookupSiteRecord, ...]
    value_axes: tuple[ValueRegistryAxisRecord, ...] = ()
    value_builder_tables: tuple[ValueRegistryBuilderTableRecord, ...] = ()
@dataclass(frozen=True, slots=True)
class NarrowShadowOverlap:
    foreign_family: CompactIndexedClass
    overlapping_keys: tuple[str, ...]
@dataclass(frozen=True, slots=True)
class DeclaredFamilyMetaAnalysis:
    family_root: CompactIndexedClass
    root_records: tuple[DeclaredFamilyMemberRecord, ...]
    concrete_members: tuple[CompactIndexedClass, ...]
    concrete_leaves: tuple[CompactIndexedClass, ...]
    concrete_named_leaves: tuple[DeclaredFamilyMemberRecord, ...]
    null_members: tuple[DeclaredFamilyMemberRecord, ...]
    nominal_redecodes: tuple[tuple[NominalMemberLookupRecord, CompactIndexedClass], ...]
    lookup_sites: tuple[FamilyLookupSiteRecord, ...]
    foreign_overlaps: tuple[NarrowShadowOverlap, ...]
    @property
    def is_open_extension(self) -> bool: return any((r.is_open_extension for r in self.root_records)) or any((m in n for n in (self.family_root.simple_name, *self.family_root.declared_base_names) for m in _OPEN_EXTENSION_NAME_MARKERS))
    @property
    def has_sentinel_null_member(self) -> bool: return any((m.declared_name_is_none for m in self.null_members))
    @property
    def is_policy_or_capability_family(self) -> bool: return any((m in n for n in (self.family_root.simple_name, *(r.affix for r in self.root_records if r.affix)) for m in _POLICY_CAPABILITY_NAME_MARKERS))
    def touches_scope(self, in_scope_paths: frozenset[str]) -> bool:
        paths = {self.family_root.file_path, *(l.location.file_path for l, _ in self.nominal_redecodes), *(s.location.file_path for s in self.lookup_sites), *(m.file_path for m in self.concrete_members), *(m.location.file_path for m in self.null_members)}
        return bool(paths & in_scope_paths)
def _extract_annotated_class_name(annotation: ast.expr) -> str:
    match annotation:
        case ast.Constant(value=str(text)):
            for part in text.strip().split('|'):
                if not (cand := part.strip()) or cand == 'None': continue
                if '[' in cand:
                    outer, _, inner = cand.partition('[')
                    oname = outer.rsplit('.', 1)[-1].strip()
                    cand = inner.rstrip(']').strip() if oname in _WRAPPER_ANNOTATION_NAMES else oname
                return cand.rsplit('.', 1)[-1]
            return ''
        case ast.BinOp(op=ast.BitOr(), left=left, right=right): return left_name if (left_name := _extract_annotated_class_name(left)) and left_name != 'None' else _extract_annotated_class_name(right)
        case ast.Subscript(value=val, slice=sl): return _extract_annotated_class_name(sl) if (oname := _extract_annotated_class_name(val)) in _WRAPPER_ANNOTATION_NAMES else oname
        case ast.Name(id=name): return '' if name == 'None' else name
        case ast.Attribute(attr=attr): return attr
    return ''
def _collect_function_lookups(func: ast.FunctionDef | ast.AsyncFunctionDef, *, file_path: str, enclosing_class_symbol: str) -> tuple[list[NominalMemberLookupRecord], list[FamilyLookupSiteRecord]]:
    params = {a.arg: tname for a in (*func.args.posonlyargs, *func.args.args, *func.args.kwonlyargs) if a.arg not in {'self', 'cls'} and a.annotation and (tname := _extract_annotated_class_name(a.annotation))}
    var_sources: dict[str, list[tuple[str, str]]] = defaultdict(list)
    if params:
        for node in ast.walk(func):
            match node:
                case ast.Assign(targets=[ast.Name(id=tname)], value=ast.Attribute(value=ast.Name(id=owner), attr=attr)) if owner in params: var_sources[tname].append((owner, attr))
                case ast.For(target=ast.Name(id=tname), iter=ast.Tuple(elts=elts) | ast.List(elts=elts)):
                    for elt in elts:
                        if isinstance(elt, ast.Attribute) and isinstance(elt.value, ast.Name) and elt.value.id in params: var_sources[tname].append((elt.value.id, elt.attr))
    lookups: list[NominalMemberLookupRecord] = []
    lookup_sites: list[FamilyLookupSiteRecord] = []
    for node in ast.walk(func):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute) or node.func.attr not in _LOOKUP_METHODS or not node.args: continue
        match node.func.value:
            case ast.Name(id=recv): tname, is_cls = (recv, recv == 'cls')
            case ast.Attribute(attr=recv): tname, is_cls = (recv, False)
            case _: continue
        if is_cls and not enclosing_class_symbol: continue
        loc = SourceLocation(file_path, node.lineno, func.name)
        lookup_sites.append(FamilyLookupSiteRecord(location=loc, enclosing_class_symbol=enclosing_class_symbol, function_name=func.name, target_family_name=tname, target_is_cls=is_cls, method_name=node.func.attr))
        if not params: continue
        arg0 = node.args[0]
        pairs = [(arg0.value.id, arg0.attr)] if isinstance(arg0, ast.Attribute) and isinstance(arg0.value, ast.Name) and arg0.value.id in params else list(var_sources[arg0.id]) if isinstance(arg0, ast.Name) and arg0.id in var_sources else []
        if not pairs: continue
        attrs_by_param: dict[str, list[str]] = defaultdict(list)
        for pname, aname in pairs:
            if aname not in attrs_by_param[pname]: attrs_by_param[pname].append(aname)
        lookups.extend((NominalMemberLookupRecord(location=loc, enclosing_class_symbol=enclosing_class_symbol, function_name=func.name, target_family_name=tname, target_is_cls=is_cls, method_name=node.func.attr, param_name=pname, param_type_name=params[pname], attr_names=tuple(attrs)) for pname, attrs in attrs_by_param.items()))
    return (lookups, lookup_sites)
@singledispatch
def _ast_ident(node: ast.AST) -> str:
    del node
    return ""


@_ast_ident.register(ast.Name)
def _(node: ast.Name) -> str:
    return node.id


@_ast_ident.register(ast.Attribute)
def _(node: ast.Attribute) -> str:
    return node.attr


@singledispatch
def _ast_callee_target(node: ast.AST) -> tuple[str, str]:
    del node
    return ("", "")


@_ast_callee_target.register(ast.Name)
def _(node: ast.Name) -> tuple[str, str]:
    return ("", node.id)


@_ast_callee_target.register(ast.Attribute)
def _(node: ast.Attribute) -> tuple[str, str]:
    return (_ast_ident(node.value), node.attr)


@singledispatch
def _ast_call_parts(node: ast.AST) -> tuple[str, str, tuple[ast.expr, ...]]:
    del node
    return ("", "", ())


@_ast_call_parts.register(ast.Call)
def _(node: ast.Call) -> tuple[str, str, tuple[ast.expr, ...]]:
    recv_name, method_name = _ast_callee_target(node.func)
    return (recv_name, method_name, tuple(node.args))


@_ast_call_parts.register(ast.Subscript)
def _(node: ast.Subscript) -> tuple[str, str, tuple[ast.expr, ...]]:
    del node
    return ("", "", ())


def _ast_dict_entries(node: ast.AST) -> tuple[tuple[ast.expr, ast.expr], ...]:
    d = as_ast(node, ast.Dict)
    return tuple((k, v) for k, v in zip(d.keys, d.values) if k and v) if d else ()


def _called_ctor_names(expr: ast.AST) -> list[str]:
    found: list[str] = []
    for sub in ast.walk(expr):
        _, fn_name, _ = _ast_call_parts(sub)
        if fn_name and fn_name[0].isupper():
            found.append(fn_name)
    return found


def _ast_str_constant(node: ast.AST) -> str:
    return constant_str(node) or ''

def _bool_discriminator_stem(field_name: str, annotation_name: str) -> str:
    if annotation_name != "bool":
        return ""
    for prefix in ("implies_", "is_"):
        if field_name.startswith(prefix):
            return field_name[len(prefix):]
    return ""


class _ValueRegistryAstCollector(ast.NodeVisitor):
    """Collect runtime ``.register(...)`` choice axes and dict builder tables without AST type-switches."""

    def __init__(self, file_path: str, *, scan_regs: bool, scan_dicts: bool) -> None:
        self.file_path = file_path
        self.scan_regs = scan_regs
        self.scan_dicts = scan_dicts
        self.axis_locs: dict[str, SourceLocation] = {}
        self.choices_by_axis: dict[str, list[str]] = defaultdict(list)
        self.exact_strings_by_axis: dict[str, list[str]] = defaultdict(list)
        self.class_tokens_by_axis: dict[str, list[str]] = defaultdict(list)
        self.bool_stems_by_axis: dict[str, list[str]] = defaultdict(list)
        self.tables: list[ValueRegistryBuilderTableRecord] = []
        self._scope: str = ""
        self._current_class: str = ""
        self._pending_class_stems: list[str] = []

    def scan_module(
        self,
        module: ast.Module,
    ) -> tuple[tuple[ValueRegistryAxisRecord, ...], tuple[ValueRegistryBuilderTableRecord, ...]]:
        for stmt in module.body:
            self.visit(stmt)
        axes = tuple(
            ValueRegistryAxisRecord(
                ax_name,
                self.axis_locs.get(ax_name, SourceLocation(self.file_path, 1, ax_name)),
                tuple(dict.fromkeys(ch_names)),
                tuple(dict.fromkeys(self.exact_strings_by_axis.get(ax_name, ()))),
                tuple(dict.fromkeys(self.class_tokens_by_axis.get(ax_name, ()))),
                tuple(dict.fromkeys(self.bool_stems_by_axis.get(ax_name, ()))),
            )
            for ax_name, ch_names in self.choices_by_axis.items()
            if len(ch_names) >= 2
        )
        return axes, tuple(self.tables)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        if not self.scan_regs:
            return
        self._current_class = node.name
        self._pending_class_stems = []
        for stmt in node.body:
            self.visit(stmt)
        if len(self._pending_class_stems) >= 2:
            self.bool_stems_by_axis[node.name].extend(self._pending_class_stems)
        self._current_class = ""
        self._pending_class_stems = []

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._enter_function(node.name, node.body)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._enter_function(node.name, node.body)

    def _enter_function(self, name: str, body: Sequence[ast.stmt]) -> None:
        if not self.scan_dicts:
            return
        prev = self._scope
        self._scope = f"{prev}.{name}" if prev else name
        for stmt in body:
            self.visit(stmt)
        self._scope = prev

    def visit_Assign(self, node: ast.Assign) -> None:
        for target in node.targets:
            self._handle_binding(target, node.value, node.lineno)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if self._current_class:
            stem = _bool_discriminator_stem(_ast_ident(node.target), _ast_ident(node.annotation))
            if stem:
                self._pending_class_stems.append(stem)
            return
        if node.value:
            self._handle_binding(node.target, node.value, node.lineno)

    @staticmethod
    def _is_class_identifier(name: str) -> bool:
        return bool(name) and name[0].isupper()

    @classmethod
    def _registration_axis_name(cls, value: ast.expr) -> str:
        recv_name, method_name, call_args = _ast_call_parts(value)
        if method_name == "register" and cls._is_class_identifier(recv_name):
            return recv_name
        if len(call_args) >= 2:
            first_arg = _ast_ident(call_args[0])
            if cls._is_class_identifier(first_arg):
                return first_arg
        return ""

    def _record_registration(self, target_name: str, value: ast.expr, lineno: int) -> None:
        axis_name = self._registration_axis_name(value)
        if not axis_name:
            return
        self.axis_locs.setdefault(axis_name, SourceLocation(self.file_path, lineno, axis_name))
        self.choices_by_axis[axis_name].append(target_name)
        for sub in ast.walk(value):
            sval = _ast_str_constant(sub)
            if sval and sval != target_name:
                self.exact_strings_by_axis[axis_name].append(sval)
                for tok in re.findall(r"\b[A-Z][A-Za-z0-9_]{3,}\b", sval):
                    if tok not in (target_name, axis_name):
                        self.class_tokens_by_axis[axis_name].append(tok)

    def _record_builder_dict(self, target_name: str, value: ast.expr, lineno: int) -> None:
        entries = _ast_dict_entries(value)
        if len(entries) < 2:
            return
        k_names = [kn for k, _ in entries if (kn := _ast_ident(k))]
        ctors = [c for _, v in entries for c in _called_ctor_names(v)]
        uniq_ctors = tuple(dict.fromkeys(ctors))
        if len(k_names) >= 2 and len(uniq_ctors) >= 2:
            sym = f"{self._scope}.{target_name}" if self._scope else target_name
            self.tables.append(
                ValueRegistryBuilderTableRecord(
                    target_name,
                    SourceLocation(self.file_path, lineno, sym),
                    tuple(dict.fromkeys(k_names)),
                    uniq_ctors,
                )
            )

    def _handle_binding(self, target: ast.AST, value: ast.expr, lineno: int) -> None:
        target_name = _ast_ident(target)
        if not target_name:
            return
        if self.scan_regs and not self._scope:
            self._record_registration(target_name, value, lineno)
        if self.scan_dicts:
            self._record_builder_dict(target_name, value, lineno)

def _member_matches_value_axis(
    rec: DeclaredFamilyMemberRecord,
    exact_set: frozenset[str],
    ctok_set: frozenset[str],
    stems: tuple[str, ...],
) -> bool:
    if rec.simple_name in ctok_set:
        return True
    dname = rec.declared_name
    if not dname:
        return False
    if dname in exact_set:
        return True
    return len(stems) >= 2 and any(dname == s or dname.startswith(f"{s}_") for s in stems)


def _table_in_scope(ax: ValueRegistryAxisRecord, tb: ValueRegistryBuilderTableRecord, in_scope_paths: frozenset[str]) -> bool:
    if not in_scope_paths:
        return True
    return ax.location.file_path in in_scope_paths or tb.location.file_path in in_scope_paths


def _shadow_declared_family_module_family_collect(parsed_module: ParsedModule) -> list[ShadowDeclaredFamilyModuleProjection]:
    if is_test_module_path(parsed_module.file_path):
        return []
    has_df_tok = any((t in parsed_module.source for t in _SOURCE_PREFILTER_TOKENS))
    has_reg_tok = '.register(' in parsed_module.source
    has_dict_tok = '{' in parsed_module.source and ':' in parsed_module.source
    if not (has_df_tok or has_reg_tok or has_dict_tok):
        return []
    members: list[DeclaredFamilyMemberRecord] = []
    lookups: list[NominalMemberLookupRecord] = []
    lookup_sites: list[FamilyLookupSiteRecord] = []

    def _visit(stmts: Sequence[ast.stmt], stack: tuple[str, ...]) -> None:
        enclosing = f"{parsed_module.module_name}.{'.'.join(stack)}" if stack else ''
        for stmt in stmts:
            if isinstance(stmt, ast.ClassDef):
                nxt = (*stack, stmt.name)
                kws = {kw.arg: kw.value for kw in stmt.keywords if kw.arg}
                decl_expr, affix_expr = (kws.get('declared_name'), kws.get('affix'))
                decl_name = decl_expr.value if isinstance(decl_expr, ast.Constant) and isinstance(decl_expr.value, str) else ''
                decl_none = isinstance(decl_expr, ast.Constant) and decl_expr.value is None
                affix = affix_expr.value if isinstance(affix_expr, ast.Constant) and isinstance(affix_expr.value, str) else ''
                is_open = any((isinstance((v := kws.get(k)), ast.Constant) and v.value is True for k in _OPEN_EXTENSION_KEYWORDS))
                base_names = tuple((_base_simple_name(b) for b in stmt.bases))
                is_null = _NULL_MEMBER_NAME in base_names
                if any((decl_name, decl_none, is_null, _DECLARED_FAMILY_NAME in base_names, affix, is_open)):
                    members.append(DeclaredFamilyMemberRecord(class_symbol=f"{parsed_module.module_name}.{'.'.join(nxt)}", simple_name=stmt.name, location=SourceLocation(parsed_module.file_path, stmt.lineno, stmt.name), declared_name=decl_name, declared_name_is_none=decl_none, is_null_member=is_null, affix=affix, is_open_extension=is_open))
                _visit(stmt.body, nxt)
            elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                fl, fs = _collect_function_lookups(stmt, file_path=parsed_module.file_path, enclosing_class_symbol=enclosing)
                lookups.extend(fl)
                lookup_sites.extend(fs)
    if has_df_tok:
        _visit(parsed_module.module.body, ())
    value_axes: tuple[ValueRegistryAxisRecord, ...] = ()
    value_builder_tables: tuple[ValueRegistryBuilderTableRecord, ...] = ()
    if has_reg_tok or has_dict_tok:
        value_axes, value_builder_tables = _ValueRegistryAstCollector(
            parsed_module.file_path,
            scan_regs=has_reg_tok,
            scan_dicts=has_dict_tok,
        ).scan_module(parsed_module.module)
    return [] if not (members or lookups or lookup_sites or value_axes or value_builder_tables) else [ShadowDeclaredFamilyModuleProjection(file_path=parsed_module.file_path, module_name=parsed_module.module_name, members=tuple(members), lookups=tuple(lookups), lookup_sites=tuple(lookup_sites), value_axes=tuple(value_axes), value_builder_tables=tuple(value_builder_tables))]
ShadowDeclaredFamilyModuleFamily = collected_family('ShadowDeclaredFamilyModuleFamily', _shadow_declared_family_module_family_collect, item_type=ShadowDeclaredFamilyModuleProjection, focused_report_local_only=False)
def _analyze_declared_families(class_index: CompactClassFamilyIndex, projections: Sequence[ShadowDeclaredFamilyModuleProjection]) -> tuple[DeclaredFamilyMetaAnalysis, ...]:
    family_roots: dict[str, CompactIndexedClass] = {}
    family_roots_by_name: dict[str, list[CompactIndexedClass]] = defaultdict(list)
    for sym, idx in class_index.classes_by_symbol.items():
        if any((b.rsplit('.', 1)[-1] == _DECLARED_FAMILY_NAME for b in idx.declared_base_names)):
            family_roots[sym] = idx
            family_roots_by_name[idx.simple_name].append(idx)
    if not family_roots: return ()
    member_recs = {m.class_symbol: m for p in projections for m in p.members}
    all_lookups = [l for p in projections for l in p.lookups]
    all_sites = [s for p in projections for s in p.lookup_sites]
    desc_by_root: dict[str, frozenset[str]] = {}
    roots_by_member: dict[str, list[str]] = defaultdict(list)
    nulls_by_root: dict[str, list[DeclaredFamilyMemberRecord]] = defaultdict(list)
    concrete_by_root: dict[str, list[CompactIndexedClass]] = defaultdict(list)
    leaves_by_root: dict[str, list[CompactIndexedClass]] = defaultdict(list)
    named_by_root: dict[str, list[DeclaredFamilyMemberRecord]] = defaultdict(list)
    names_by_root: dict[str, set[str]] = defaultdict(set)
    for rsym in family_roots:
        desc_by_root[rsym] = descs = frozenset(class_index.descendant_symbols(rsym))
        roots_by_member[rsym].append(rsym)
        for dsym in descs:
            roots_by_member[dsym].append(rsym)
            if (rec := member_recs.get(dsym)) is not None and rec.is_null_member:
                nulls_by_root[rsym].append(rec)
                continue
            if (dcls := class_index.classes_by_symbol.get(dsym)) is None or dcls.is_abstract: continue
            concrete_by_root[rsym].append(dcls)
            if (is_leaf := (not class_index.descendant_symbols(dsym))): leaves_by_root[rsym].append(dcls)
            if rec is not None and rec.declared_name:
                names_by_root[rsym].add(rec.declared_name)
                if is_leaf: named_by_root[rsym].append(rec)
    sites_by_root: dict[str, list[FamilyLookupSiteRecord]] = defaultdict(list)
    for s in all_sites:
        for rsym in s.resolved_root_symbols(roots_by_member, family_roots_by_name): sites_by_root[rsym].append(s)
    redecodes_by_root: dict[str, list[tuple[NominalMemberLookupRecord, CompactIndexedClass]]] = defaultdict(list)
    for lk in all_lookups:
        if (lk.attr_names and all((a in _WIRE_DISCRIMINATOR_ATTRS for a in lk.attr_names)) and any((m in lk.param_type_name for m in _WIRE_FRAME_NAME_MARKERS))) or not (psyms := class_index.symbols_by_simple_name.get(lk.param_type_name, ())) or (pcls := class_index.classes_by_symbol.get(psyms[0])) is None:
            continue
        for rsym in lk.resolved_root_symbols(roots_by_member, family_roots_by_name):
            if pcls.symbol != rsym and pcls.symbol not in desc_by_root.get(rsym, frozenset()): redecodes_by_root[rsym].append((lk, pcls))
    frozen_names = {r: frozenset(ns) for r, ns in names_by_root.items() if ns}
    overlap_by_root: dict[str, NarrowShadowOverlap] = {}
    for rsym, own in frozen_names.items():
        if not nulls_by_root.get(rsym): continue
        best: NarrowShadowOverlap | None = None
        for osym, other in frozen_names.items():
            if osym == rsym or osym in desc_by_root.get(rsym, frozenset()) or rsym in desc_by_root.get(osym, frozenset()): continue
            matched = tuple(sorted({k for k in own if k in other or any((sep in k and k.split(sep, 1)[0] in other for sep in ('/', ':')))}))
            if matched and (best is None or len(matched) > len(best.overlapping_keys)): best = NarrowShadowOverlap(foreign_family=family_roots[osym], overlapping_keys=matched)
        if best is not None: overlap_by_root[rsym] = best
    _cls_pos = lambda c: (c.file_path, c.line)
    _loc_pos = lambda r: (r.location.file_path, r.location.line)
    return tuple((DeclaredFamilyMetaAnalysis(family_root=family_roots[rsym], root_records=(rec,) if (rec := member_recs.get(rsym)) is not None else (), concrete_members=tuple(sorted(concrete_by_root.get(rsym, ()), key=_cls_pos)), concrete_leaves=tuple(sorted(leaves_by_root.get(rsym, ()), key=_cls_pos)), concrete_named_leaves=tuple(sorted(named_by_root.get(rsym, ()), key=_loc_pos)), null_members=tuple(sorted(nulls_by_root.get(rsym, ()), key=_loc_pos)), nominal_redecodes=tuple(sorted(redecodes_by_root.get(rsym, ()), key=lambda x: _loc_pos(x[0]))), lookup_sites=tuple(sorted(sites_by_root.get(rsym, ()), key=_loc_pos)), foreign_overlaps=(ov,) if (ov := overlap_by_root.get(rsym)) is not None else ()) for rsym in sorted(family_roots)))
class _DeclaredFamilyMetaInvariantDetector(SingleProjectionSpecDetector[ShadowDeclaredFamilyModuleProjection], SourceDesignLeadRecipeSynthesizer):
    primary_projection_family = ShadowDeclaredFamilyModuleFamily
    @abstractmethod
    def _match_analysis(self, analysis: DeclaredFamilyMetaAnalysis) -> tuple[str, tuple[SourceLocation, ...]] | None: raise NotImplementedError
    def _extra_projection_matches(self, class_index: CompactClassFamilyIndex, projections: Sequence[ShadowDeclaredFamilyModuleProjection], in_scope_paths: frozenset[str]) -> list[tuple[str, tuple[SourceLocation, ...]]]:
        del class_index, projections, in_scope_paths
        return []
    def _match_specs(self, class_index: CompactClassFamilyIndex, projections: Sequence[ShadowDeclaredFamilyModuleProjection], in_scope_paths: frozenset[str]) -> list[tuple[str, tuple[SourceLocation, ...]]]:
        analyses = _analyze_declared_families(class_index, projections)
        if in_scope_paths: analyses = tuple((a for a in analyses if a.touches_scope(in_scope_paths)))
        matches = [m for a in analyses if (m := self._match_analysis(a)) is not None]
        matches.extend(self._extra_projection_matches(class_index, projections, in_scope_paths))
        return matches
class ShadowDeclaredFamilyDetector(_DeclaredFamilyMetaInvariantDetector):
    detector_id = 'shadow_declared_family_side_table'
    source_change_reason = 'delete the parallel `DeclaredFamily` side-table and lift the capability as a mixin or method onto the existing higher-blast-radius parent class / nominal hierarchy'
    finding_spec = finding_spec_template(PatternId.SHADOW_DECLARED_FAMILY_SIDE_TABLE, 'Parallel DeclaredFamily side-table re-decodes an existing nominal hierarchy', 'Re-decoding string attributes off an already-nominal domain object via `member_named(...)` / `member_or_default(...)` builds a parallel shadow dispatch table that avoids updating the real parent hierarchy. Delete the side-table and lift the capability as a mixin or method onto the existing higher-blast-radius parent class.', 'a capability mixin or method lifted onto the existing nominal parent hierarchy', 'a `DeclaredFamily` lookup (`member_named` / `member_or_default`) whose key expression is extracted from an attribute of an already-nominal repository-declared class', (CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.ENUMERATION), (ObservationTag.CLASS_FAMILY,))
    def _match_analysis(self, analysis: DeclaredFamilyMetaAnalysis) -> tuple[str, tuple[SourceLocation, ...]] | None:
        if not analysis.nominal_redecodes: return None
        r = analysis.family_root
        locs = (SourceLocation(r.file_path, r.line, r.qualname), *(SourceLocation(lk.location.file_path, lk.location.line, f'{r.simple_name}.{lk.function_name}') for lk, _ in analysis.nominal_redecodes))
        parts = '; '.join((f"`{lk.function_name}` re-decodes `{lk.param_name}: {pc.simple_name}` via {', '.join((f'`.{a}`' for a in lk.attr_names))}" for lk, pc in analysis.nominal_redecodes))
        return (f"`{r.simple_name}` is a parallel shadow `DeclaredFamily` side-table ({parts}): delete this shadow lookup table and lift the capability as a shared mixin or method onto the existing higher-blast-radius parent hierarchy.", locs)

    def _extra_projection_matches(self, class_index: CompactClassFamilyIndex, projections: Sequence[ShadowDeclaredFamilyModuleProjection], in_scope_paths: frozenset[str]) -> list[tuple[str, tuple[SourceLocation, ...]]]:
        axes = [ax for p in projections for ax in p.value_axes]
        if not axes:
            return []
        tables = [tb for p in projections for tb in p.value_builder_tables]
        all_df_members = [m for p in projections for m in p.members]
        matches: list[tuple[str, tuple[SourceLocation, ...]]] = []
        matched_axis_keys: set[tuple[str, int, str]] = set()
        classes_by_simple: dict[str, list[CompactIndexedClass]] = defaultdict(list)
        for cls in class_index.classes_by_symbol.values():
            classes_by_simple[cls.simple_name].append(cls)
        for ax in axes:
            choice_set = frozenset(ax.choice_names)
            for tb in tables:
                shared_choices = tuple(k for k in tb.key_names if k in choice_set)
                if len(shared_choices) < 2 or not _table_in_scope(ax, tb, in_scope_paths):
                    continue
                anc_counts: dict[str, tuple[CompactIndexedClass, list[str]]] = {}
                for cname in tb.constructed_class_names:
                    for cand in classes_by_simple.get(cname, ()):
                        for anc_cls in class_index.ancestor_classes(cand.symbol):
                            if anc_cls.symbol == cand.symbol:
                                continue
                            _, subs = anc_counts.setdefault(anc_cls.symbol, (anc_cls, []))
                            if cname not in subs:
                                subs.append(cname)
                qualifying = [
                    (len(subs), anc_cls, subs)
                    for anc_cls, subs in anc_counts.values()
                    if len(subs) >= 2
                ]
                if qualifying:
                    _, anc_cls, subs = max(qualifying, key=lambda item: item[0])
                    sub_list = ', '.join(f'`{s}`' for s in subs[:4])
                    matches.append((
                        f"`{ax.axis_name}` + `{tb.table_name}` form a runtime value-registry shadow side-table mirroring nominal hierarchy `{anc_cls.simple_name}` ({sub_list}): delete the parallel choice registry and edit/dispatch on `{anc_cls.simple_name}` subclasses directly.",
                        (ax.location, tb.location),
                    ))
                    matched_axis_keys.add((ax.location.file_path, ax.location.line, ax.axis_name))
            ax_key = (ax.location.file_path, ax.location.line, ax.axis_name)
            if ax_key in matched_axis_keys or (in_scope_paths and ax.location.file_path not in in_scope_paths):
                continue
            exact_set = frozenset(ax.exact_strings)
            ctok_set = frozenset(ax.embedded_class_tokens)
            stems = ax.bool_flag_stems
            df_member_symbols = frozenset(m.class_symbol for m in all_df_members)
            df_anc_counts: dict[str, tuple[CompactIndexedClass, list[str]]] = {}
            for rec in all_df_members:
                if rec.simple_name == ax.axis_name:
                    continue
                if not _member_matches_value_axis(rec, exact_set, ctok_set, stems):
                    continue
                for anc_cls in class_index.ancestor_classes(rec.class_symbol):
                    if anc_cls.symbol != rec.class_symbol and anc_cls.symbol in df_member_symbols:
                        _, subs = df_anc_counts.setdefault(anc_cls.symbol, (anc_cls, []))
                        if rec.simple_name not in subs:
                            subs.append(rec.simple_name)
            df_qual = [(len(subs), anc_cls, subs) for anc_cls, subs in df_anc_counts.values() if len(subs) >= 2]
            if df_qual:
                _, anc_cls, subs = max(df_qual, key=lambda item: item[0])
                sub_list = ", ".join(f"`{s}`" for s in subs[:4])
                matches.append((
                    f"`{ax.axis_name}` forms a runtime value-registry choice menu shadowing nominal `DeclaredFamily` `{anc_cls.simple_name}` ({sub_list}): delete the parallel `ValueFamily` choice menu and compose/edit `{anc_cls.simple_name}` subclasses directly.",
                    (ax.location, SourceLocation(anc_cls.file_path, anc_cls.line, anc_cls.qualname)),
                ))
        return matches
class LowCardinalityDeclaredFamilyDetector(_DeclaredFamilyMetaInvariantDetector):
    detector_id = 'low_cardinality_declared_family'
    source_change_reason = 'reject low-blast-radius 1-leaf or narrow shadow `DeclaredFamily` wrappers and fold the behavior into a capability mixin or default method on the parent class'
    finding_spec = finding_spec_template(PatternId.LOW_CARDINALITY_DECLARED_FAMILY, 'Low-cardinality DeclaredFamily disguises a narrow special-case branch', "A keyed/lookup `DeclaredFamily` with fewer than two genuine non-null concrete members (or 1-2 concrete leaves plus `NullMember` mirroring another `DeclaredFamily`'s keys) disguises a narrow `if` branch behind a registry wrapper. Fold the behavior into a capability mixin or default method on the shared parent class.", 'a capability mixin or default method on the shared parent class (or >= 2 genuine non-null concrete members on an independent axis)', 'a non-extensible lookup/sentinel `DeclaredFamily` with < 2 concrete non-null members, or 1-2 concrete leaves plus `NullMember` re-keying another `DeclaredFamily`', (CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.ENUMERATION), (ObservationTag.CLASS_FAMILY,))
    def _match_analysis(self, analysis: DeclaredFamilyMetaAnalysis) -> tuple[str, tuple[SourceLocation, ...]] | None:
        if analysis.is_open_extension: return None
        leaf_count = len(analysis.concrete_leaves)
        is_single = len(analysis.concrete_members) == 1 and (bool(analysis.lookup_sites) or analysis.has_sentinel_null_member)
        is_narrow = bool(analysis.null_members) and 0 < leaf_count <= _MAX_NARROW_SHADOW_LEAVES and bool(analysis.foreign_overlaps)
        if not is_single and not is_narrow: return None
        r = analysis.family_root
        locs: list[SourceLocation] = [SourceLocation(r.file_path, r.line, r.qualname), *(SourceLocation(m.file_path, m.line, m.qualname) for m in analysis.concrete_members), *(nm.location for nm in analysis.null_members)]
        reasons: list[str] = [f'declares only 1 concrete non-null member (`{analysis.concrete_members[0].simple_name}`) on a lookup/sentinel `DeclaredFamily`'] if is_single else []
        if is_narrow:
            leaf_names = ', '.join((f'`{l.simple_name}`' for l in analysis.concrete_leaves))
            null_names = ', '.join((f'`{n.simple_name}`' for n in analysis.null_members))
            for ov in analysis.foreign_overlaps:
                locs.append(SourceLocation(ov.foreign_family.file_path, ov.foreign_family.line, ov.foreign_family.qualname))
                reasons.append(f"declares only {leaf_count} concrete leaf(s) ({leaf_names}) plus `NullMember` fallback ({null_names}) re-keying `{ov.foreign_family.simple_name}` domain keys ({', '.join((f'`{k}`' for k in ov.overlapping_keys))})")
        return (f"`{r.simple_name}` fails minimum real-axis cardinality ({'; '.join(reasons)}): reject low-blast-radius `DeclaredFamily` wrappers and fold this behavior into a capability mixin or default method on the shared parent class.", tuple(locs))
class InvertedNullPolicyFamilyDetector(_DeclaredFamilyMetaInvariantDetector):
    detector_id = 'inverted_null_policy_family'
    source_change_reason = 'enforce global-default plus explicit-exception polarity on the parent hierarchy so newly added or unmentioned siblings cannot silently opt out via `NullMember`'
    finding_spec = finding_spec_template(PatternId.INVERTED_NULL_POLICY_FAMILY, 'Inverted NullMember silent opt-out on a policy or capability DeclaredFamily', 'A policy, limit, or capability `DeclaredFamily` that falls back to a `NullMember` no-op silently exempts every unmentioned or newly added sibling from the invariant. Enforce global-default plus explicit-exception polarity on the parent hierarchy so the shared parent provides the fleet default and only genuine exceptions opt out.', 'global-default plus explicit-exception polarity on the shared parent hierarchy', 'a policy/limit/capability `DeclaredFamily` declaring a `NullMember` fallback over an existing domain hierarchy or lookup table', (CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.FAIL_LOUD_CONTRACTS), (ObservationTag.CLASS_FAMILY,))
    def _match_analysis(self, analysis: DeclaredFamilyMetaAnalysis) -> tuple[str, tuple[SourceLocation, ...]] | None:
        if not analysis.null_members or not analysis.is_policy_or_capability_family or not any((analysis.nominal_redecodes, analysis.foreign_overlaps, analysis.lookup_sites, analysis.has_sentinel_null_member)): return None
        r = analysis.family_root
        locs = (SourceLocation(r.file_path, r.line, r.qualname), *(nm.location for nm in analysis.null_members), *(SourceLocation(ov.foreign_family.file_path, ov.foreign_family.line, ov.foreign_family.qualname) for ov in analysis.foreign_overlaps), *(lk.location for lk, _ in analysis.nominal_redecodes))
        null_names = ', '.join((f'`{m.simple_name}`' for m in analysis.null_members))
        target_names = ', '.join((f'`{ov.foreign_family.simple_name}`' for ov in analysis.foreign_overlaps))
        return (f"`{r.simple_name}` uses an inverted `NullMember` fallback ({null_names}){(f' over {target_names}' if target_names else '')} for a policy/capability family, letting unmentioned or newly added siblings silently opt out of the invariant: enforce global-default plus explicit-exception polarity on the parent hierarchy so the parent provides the fleet default and only genuine exceptions override/opt out.", locs)
_OWN_RECEIVERS = frozenset((kind.receiver for kind in DispatchKind.__subclasses__()))
_LEAF_SKIP_TYPES: frozenset[type[ast.AST]] = frozenset((ast.Name, ast.Constant, ast.Load, ast.Store, ast.Del, ast.arg, ast.alias, ast.Pass, ast.Break, ast.Continue, ast.Import, ast.ImportFrom))
@dataclass(frozen=True)
class MethodCall:
    receiver: str
    method: str
    lineno: int
    arguments: tuple[str, ...]
    @property
    def token(self): return f'{self.receiver}.{self.method}@{self.lineno}'
def _reads_tuple(node: ast.AST) -> tuple[str, ...]:
    found: set[str] = set()
    stack: list[ast.AST] = [node]
    while stack:
        if isinstance((inner := stack.pop()), ast.Name):
            if isinstance(inner.ctx, ast.Load): found.add(inner.id)
            continue
        if isinstance(inner, ast.Call) and isinstance((func := inner.func), ast.Attribute) and isinstance(func.value, ast.Name): found.add(f'{func.value.id}.{func.attr}@{inner.lineno}')
        stack.extend(ast.iter_child_nodes(inner))
    return tuple(sorted(found))
def _target_names(target: ast.AST) -> Iterator[str]:
    stack: list[ast.AST] = [target]
    while stack:
        if isinstance((inner := stack.pop()), ast.Name): yield inner.id
        else: stack.extend(ast.iter_child_nodes(inner))
@dataclass(frozen=True)
class FunctionCallsSite(DetailNamedSite, RestatingSite):
    class_symbol: str
    parameters: tuple[str, ...]
    calls: tuple[MethodCall, ...]
    flows: tuple[tuple[str, tuple[str, ...]], ...]
    filters: tuple[str, ...]
    subset_of: tuple[str, ...]
    def derived_from(self, call: MethodCall) -> frozenset[str]:
        derived = {call.token}
        changed = True
        while changed:
            changed = False
            for target, sources in self.flows:
                if target not in derived and derived.intersection(sources):
                    derived.add(target)
                    changed = True
        return frozenset(derived)
def _subset(node: ast.expr | None, bound: dict[str, ast.expr], seen: frozenset[str]=frozenset()) -> Iterator[str]:
    match node:
        case ast.Name(id=name) if name in bound and name not in seen: yield from _subset(bound[name], bound, seen | {name})
        case ast.BoolOp(op=ast.Or(), values=[first, *_]): yield from _subset(first, bound, seen)
        case ast.Call(func=ast.Name(id='tuple' | 'list' | 'set' | 'frozenset'), args=[inner]): yield from _subset(inner, bound, seen)
        case ast.GeneratorExp(elt=ast.Name(id=elt), generators=[ast.comprehension(target=ast.Name(id=tgt), ifs=ifs, iter=it)]) | ast.ListComp(elt=ast.Name(id=elt), generators=[ast.comprehension(target=ast.Name(id=tgt), ifs=ifs, iter=it)]) | ast.SetComp(elt=ast.Name(id=elt), generators=[ast.comprehension(target=ast.Name(id=tgt), ifs=ifs, iter=it)]) if elt == tgt and ifs:
            match it:
                case ast.Call(func=ast.Attribute(value=ast.Name(id=recv), attr=method)) if recv in _OWN_RECEIVERS: yield method
def _function_calls_projection_family_sites(parsed_module: ParsedModule) -> Iterator[FunctionCallsSite]:
    yield from _function_calls_projection_family__functions(parsed_module, parsed_module.module.body, (), '')
def _function_calls_projection_family__functions(parsed_module: ParsedModule, body: Sequence[ast.stmt], qualname: tuple[str, ...], class_symbol: str) -> Iterator[FunctionCallsSite]:
    for stmt in body:
        match stmt:
            case ast.ClassDef(name=name, body=class_body):
                inner = (*qualname, name)
                yield from _function_calls_projection_family__functions(parsed_module, class_body, inner, f"{parsed_module.module_name}.{'.'.join(inner)}")
            case ast.FunctionDef(name=name) | ast.AsyncFunctionDef(name=name):
                symbol = f"{parsed_module.module_name}.{'.'.join((*qualname, name))}"
                calls: list[MethodCall] = []
                flows: list[tuple[str, tuple[str, ...]]] = []
                bound: dict[str, ast.expr] = {}
                filters: set[str] = set()
                returns: list[ast.expr] = []
                queue: deque[ast.AST] = deque((stmt,))
                while queue:
                    if type((node := queue.popleft())) in _LEAF_SKIP_TYPES:
                        continue
                    queue.extend(ast.iter_child_nodes(node))
                    match node:
                        case ast.Call(func=ast.Attribute(value=ast.Name(id=recv), attr=method)):
                            arg_names = {i for a in (*node.args, *(kw.value for kw in node.keywords)) for i in _reads_tuple(a)}
                            calls.append(MethodCall(recv, method, node.lineno, tuple(sorted(arg_names))))
                        case ast.Assign(targets=targets, value=value):
                            sources = _reads_tuple(value)
                            for tgt in targets:
                                if type(tgt) is ast.Name:
                                    bound[tgt.id] = value
                                    flows.append((tgt.id, sources))
                                else:
                                    flows.extend(((tn, sources) for tn in _target_names(tgt)))
                        case ast.AnnAssign(target=ast.Name(id=tname), value=value) | ast.AugAssign(target=ast.Name(id=tname), value=value) | ast.NamedExpr(target=ast.Name(id=tname), value=value) if value is not None:
                            flows.append((tname, _reads_tuple(value)))
                        case ast.For(iter=ast.Call(func=ast.Attribute(value=ast.Name(id=recv), attr=method))) | ast.AsyncFor(iter=ast.Call(func=ast.Attribute(value=ast.Name(id=recv), attr=method))) if recv in _OWN_RECEIVERS:
                            filters.add(method)
                        case ast.Return(value=value) if value is not None:
                            returns.append(value)
                        case _ if isinstance(node, COMPREHENSION_NODES):
                            for gen in node.generators:
                                match gen.iter:
                                    case ast.Call(func=ast.Attribute(value=ast.Name(id=recv), attr=method)) if recv in _OWN_RECEIVERS:
                                        filters.add(method)
                params = tuple(sorted((a.arg for a in (*stmt.args.posonlyargs, *stmt.args.args, *stmt.args.kwonlyargs) if a.arg not in {'self', 'cls'})))
                subset = tuple(sorted({i for rv in returns for i in _subset(rv, bound)}))
                yield FunctionCallsSite(parsed_module.file_path, stmt.lineno, symbol, class_symbol or symbol, (name,), class_symbol, params, tuple(calls), tuple(flows), tuple(sorted(filters)), subset)
FunctionCallsProjectionFamily = site_family('FunctionCallsProjectionFamily', _function_calls_projection_family_sites, focused_report_local_only=False, cache_payload_max_bytes=2000000)
def _site_key(site: FunctionCallsSite) -> tuple[str, int, str]: return (site.file_path, site.lineno, site.symbol)
def _sibling_reads(class_index: CompactClassFamilyIndex, modules: Sequence[RestatingSiteModule]) -> Iterator[tuple[FunctionCallsSite, FunctionCallsSite, FunctionCallsSite, MethodCall, MethodCall, FunctionCallsSite | None]]:
    sites = [s for m in modules for s in m.sites]
    authority, known = (class_index.declared_mro_authority, class_index.classes_by_symbol)
    methods = {(s.class_symbol, s.name): s for s in sites if s.class_symbol}
    pairs = [(f, q) for f in sites for name in f.subset_of if (q := methods.get((f.class_symbol, name))) is not None and q.parameters == f.parameters]
    if not pairs: return
    by_leaf: dict[str, list[str]] = defaultdict(list)
    for sym in known: by_leaf[sym.rpartition('.')[2]].append(sym)
    single_by_leaf = {leaf: cands[0] for leaf, cands in by_leaf.items() if len(cands) == 1}
    resolve_cache: dict[tuple[str, str], FunctionCallsSite | None] = {}
    def _resolve(caller: FunctionCallsSite, call: MethodCall) -> FunctionCallsSite | None:
        if call.receiver in _OWN_RECEIVERS:
            if (recv := caller.class_symbol) not in known: return None
        elif not (recv := single_by_leaf.get(call.receiver, '')): return None
        if (key := (recv, call.method)) in resolve_cache: return resolve_cache[key]
        res = next((m for owner in authority.lookup_prefix(recv) if (m := methods.get((owner.symbol, call.method))) is not None), None)
        resolve_cache[key] = res
        return res
    pairs_by_filtered: dict[tuple[str, int, str], list[tuple[int, FunctionCallsSite, FunctionCallsSite]]] = defaultdict(list)
    filtered_names: set[str] = set()
    for idx, (f, q) in enumerate(pairs):
        pairs_by_filtered[_site_key(f)].append((idx, f, q))
        filtered_names.add(f.name)
    wrapper_inner_keys: dict[tuple[str, int, str], frozenset[tuple[str, int, str]]] = {}
    def _inner_keys(wrapper: FunctionCallsSite) -> frozenset[tuple[str, int, str]]:
        if (cached := wrapper_inner_keys.get((key := _site_key(wrapper)))) is not None: return cached
        res = wrapper_inner_keys[key] = frozenset((_site_key(im) for ic in wrapper.calls if (im := _resolve(wrapper, ic)) is not None))
        return res
    for reader in sites:
        if not any((c.method in filtered_names for c in reader.calls)): continue
        resolved: list[tuple[MethodCall, FunctionCallsSite, tuple[str, int, str]]] = []
        first_by_key: dict[tuple[str, int, str], MethodCall] = {}
        calls_by_key: dict[tuple[str, int, str], list[MethodCall]] = defaultdict(list)
        for call in reader.calls:
            if (method := _resolve(reader, call)) is None: continue
            mkey = _site_key(method)
            resolved.append((call, method, mkey))
            first_by_key.setdefault(mkey, call)
            calls_by_key[mkey].append(call)
        if not (matched := [(i, f, q, fc) for mk, fc in first_by_key.items() for i, f, q in pairs_by_filtered.get(mk, ())]): continue
        matched.sort(key=lambda item: item[0])
        rkey = _site_key(reader)
        for _, filtered, query, fcall in matched:
            fkey, qkey = (_site_key(filtered), _site_key(query))
            if rkey in (fkey, qkey) or query.name in reader.filters: continue
            cands: list[tuple[MethodCall, FunctionCallsSite | None]] = [(c, None) for c in calls_by_key.get(qkey, ())]
            cands.extend(((c, w) for c, w, wk in resolved if wk not in (fkey, qkey) and qkey in (ik := _inner_keys(w)) and fkey not in ik))
            for qcall, wrapper in cands:
                if reader.derived_from(fcall).intersection(qcall.arguments) or reader.derived_from(qcall).intersection(fcall.arguments):
                    yield (reader, filtered, query, fcall, qcall, wrapper)
                    break
class SiblingQueriesDisagreeDetector(CompactClassIndexMultiProjectionDetector):
    detector_id = 'sibling_queries_disagree_in_one_function'
    supports_focused_report_scope = True
    module_projection_families = (FunctionCallsProjectionFamily, CompactModuleClassProjectionFamily)
    finding_spec = finding_spec_template(PatternId.SIBLING_QUERIES_DISAGREE_IN_ONE_FUNCTION, 'One function reads a query and its filtered sibling (IDEN-5)', "A method filters another method's result, and one function reads both: the filtered answer and the unfiltered answer to one question disagree on every member the filter drops, and the function combines them as if they agreed.", 'read one of the two queries everywhere in the function, through one local binding, or pass the chosen query into the wrapper that reads the other', 'function reading a query and its filtered sibling', (CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.FAIL_LOUD_CONTRACTS), (ObservationTag.CLASS_FAMILY,))
    @classmethod
    def focused_context_modules_by_family(cls, scope_context: FocusedCompactScopeContext) -> Mapping[type[CollectedFamily], frozenset[str] | None] | None:
        if not (target_sites := tuple((s for m in scope_context.target_items_by_family.get(FunctionCallsProjectionFamily, ()) if isinstance(m, RestatingSiteModule) for s in m.sites))): return {}
        class_index, sources_by_mod, target_mods = (scope_context.class_index, scope_context.sources_by_mod, scope_context.target_module_names)
        authority, known = (class_index.declared_mro_authority, class_index.classes_by_symbol)
        by_leaf: dict[str, list[str]] = defaultdict(list)
        for sym in known: by_leaf[sym.rpartition('.')[2]].append(sym)
        single_by_leaf = {leaf: cands[0] for leaf, cands in by_leaf.items() if len(cands) == 1}
        hop1_mods, watch_names = (set(), set())
        own_recv_group = '|'.join((re.escape(r) for r in sorted(_OWN_RECEIVERS)))
        for site in target_sites:
            for call in site.calls:
                if (recv := (site.class_symbol if call.receiver in _OWN_RECEIVERS else single_by_leaf.get(call.receiver, ''))) in known:
                    for owner in authority.lookup_prefix(recv):
                        if (ocls := known.get(owner.symbol)) is None or (call.method not in ocls.method_names and call.method not in ocls.abstract_method_names): continue
                        hop1_mods.add(ocls.module_name)
                        if site.class_symbol and ocls.module_name not in target_mods and site.name not in watch_names and 'for ' in (osrc := sources_by_mod.get(ocls.module_name, '')) and 'if ' in osrc and re.search(f'\\b(?:{own_recv_group})\\s*\\.\\s*{re.escape(call.method)}\\s*\\(', osrc) is not None:
                            watch_names.add(site.name)
                        break
        target_map = {(s.class_symbol, s.name): s for s in target_sites if s.class_symbol}
        has_pair = False
        for site in target_sites:
            if site.subset_of and site.class_symbol:
                for qname in site.subset_of:
                    if (q := target_map.get((site.class_symbol, qname))) is not None and q.parameters == site.parameters:
                        has_pair = True
                        watch_names.update((site.name, q.name))
        if not has_pair and not hop1_mods: return {}
        req_mods = set(target_mods | hop1_mods)
        if watch_names:
            pat = re.compile('\\.\\s*(?:' + '|'.join((re.escape(n) for n in sorted(watch_names))) + ')\\s*\\(')
            for m, src in sources_by_mod.items():
                if m not in req_mods and pat.search(src) is not None: req_mods.add(m)
        return {FunctionCallsProjectionFamily: frozenset(req_mods)}
    def _findings_from_compact_projection_groups_context(self, projections_by_family: CompactProjectionGroups, context: object | None, config: DetectorConfig) -> list[RefactorFinding]:
        return [self.build_finding(f"`{r.symbol}` reads `{f.symbol}` (line {fc.lineno}) and{(f' through `{w.symbol}`' if w is not None else '')} `{q.symbol}` (line {qc.lineno}), the unfiltered query it filters: two answers to one question that disagree on every member the filter drops.", tuple((s.location for s in ((r, f, q, w) if w is not None else (r, f, q))))) for r, f, q, fc, qc, w in _sibling_reads(CompactClassFamilyIndex.require(context), FunctionCallsProjectionFamily.modules_in(projections_by_family))]
