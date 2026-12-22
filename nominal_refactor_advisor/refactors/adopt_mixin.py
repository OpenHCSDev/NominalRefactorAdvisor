from __future__ import annotations
from nominal_refactor_advisor.class_families.declarative import declare_member, declare_record
import ast
from abc import ABC, abstractmethod
from collections.abc import Iterator, Mapping, Iterable
from dataclasses import dataclass, field as dataclass_field
import inspect
from itertools import islice
import keyword as keyword_module
from pathlib import Path
from typing import TypeVar
from nominal_refactor_advisor.ast_field_decoders import optional_values
from nominal_refactor_advisor.ast_projection import ExpressionReference, visit_children
from nominal_refactor_advisor.codemod_authority_claims import ast_target_authority_claim_from_target
from nominal_refactor_advisor.codemod_progress import CodemodProgress
from nominal_refactor_advisor.codemod_payload import StringArrayPayloadValueCodec, codemod_payload_field
from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext, ResolvedClassTarget
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.codemod_declaration_source import ClassHeaderSpanSourceAuthority
from nominal_refactor_advisor.codemod_source_edits import Include, NominalSourceEdit, SourceNodeSpan, SourceSpanDeletion, SourceSpanEdit, SourceTextGeometry, SourceTextSpanReplacement
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.class_index import CompactIndexedClass, CompactRepositoryPublicExposureIndex, DataclassFrozenness, NotStandardDataclass
from nominal_refactor_advisor.class_mro import NativeMroBase
from nominal_refactor_advisor.installed_ancestry import InstalledAncestry, installed_external_ancestry
from nominal_refactor_advisor.refactors.answered_method import MroResolvedMember
from nominal_refactor_advisor.refactors.class_base import BASES_READ_AT_CREATION, ClassAuthorityReferenceProof
from nominal_refactor_advisor.refactors.member_rename import RenamedMember, declares
from nominal_refactor_advisor.refactors.import_pruning import prune_imports_for_removed_statements
from nominal_refactor_advisor.semantic_descent import AuthorityClaim, SemanticAuthorityKind

def _class_body_member_name_probe(node: ast.AST) -> str | None:
    match node:
        case ast.FunctionDef(): return node.name
        case ast.AsyncFunctionDef(): return node.name
        case ast.AnnAssign(): return ExpressionReference.decoded(node.target).identifier
        case ast.Assign():
            _result: str | None = None
            if len(node.targets) == 1: _result = ExpressionReference.decoded(node.targets[0]).identifier
            return _result
        case _: return None
_OBJECT_BASE_SPELLINGS = frozenset((NativeMroBase.OBJECT.value, NativeMroBase.OBJECT.python_type.__name__))
T = TypeVar('T')

def _class_body_member_names(class_node: ast.ClassDef) -> frozenset[str]: return frozenset((member_name for stmt in class_node.body if (member_name := _class_body_member_name_probe(stmt)) is not None))
_DATACLASS_FIELD_FN_NAME = dataclass_field.__name__
_DATACLASS_FIELD_PARAMS = tuple(inspect.signature(dataclass_field).parameters)
_DATACLASS_DEFAULT_KEYWORDS = frozenset(_DATACLASS_FIELD_PARAMS[:2])
_DATACLASS_KW_ONLY_KEYWORD = _DATACLASS_FIELD_PARAMS[-1]
_DeclaredFieldSpec = declare_record('_DeclaredFieldSpec', [('has_default', 'bool'), ('annotation', 'str'), ('value_expr', 'str | None')])
_EffectiveDataclassField = declare_record('_EffectiveDataclassField', [('name', 'str'), ('role', 'str'), ('binding', 'str')], _bases=(_DeclaredFieldSpec,))

def _field_call_default_probe_fn(value: ast.expr) -> tuple[bool, str | None]:
    has_default = True
    canonical_value: str | None = ast.unparse(value)
    match value:
        case ast.Call() as node:
            if (ExpressionReference.decoded(node.func).qualified_name or '').rpartition('.')[2] == _DATACLASS_FIELD_FN_NAME:
                has_default = any((kw.arg in _DATACLASS_DEFAULT_KEYWORDS for kw in node.keywords))
                kw_pairs = [(kw.arg, ast.unparse(kw.value)) for kw in node.keywords if kw.arg]
                if not node.args and len(kw_pairs) == len(node.keywords):
                    kept = sorted(((arg_name, arg_val) for arg_name, arg_val in kw_pairs if arg_name != _DATACLASS_KW_ONLY_KEYWORD))
                    canonical_value = f"field({', '.join((f'{k}={v}' for k, v in kept))})" if kept else None
    return (has_default, canonical_value)

def _class_field_specs_probe(class_node: ast.ClassDef) -> dict[str, _DeclaredFieldSpec]:
    (specs): dict[str, _DeclaredFieldSpec] = {}
    for _node in class_node.body:
        match _node:
            case ast.AnnAssign() as node:
                if (name := ExpressionReference.decoded(node.target).identifier) is not None:
                    has_default, value_expr = next((_field_call_default_probe_fn(optional_value) for optional_value in optional_values(node)), (False, None))
                    specs[name] = _DeclaredFieldSpec(has_default=has_default, annotation=ast.unparse(node.annotation), value_expr=value_expr)
    return specs

def _qualname_class_finder(_root, target_qualname: str):
    _s__stack = []
    _s__found = None
    def _visit(_node):
        nonlocal _s__found
        match _node:
            case ast.ClassDef() as node:
                _s__stack.append(node.name)
                if '.'.join(_s__stack) == target_qualname: _s__found = node
                else: visit_children(node, _visit)
                _s__stack.pop()
            case _: visit_children(_node, _visit)
    _visit(_root)
    return {} if _s__found is None else _class_field_specs_probe(_s__found)

def _installed_class_field_specs(anc_decl: CompactIndexedClass) -> dict[str, _DeclaredFieldSpec]:
    try: tree = ast.parse(Path(anc_decl.file_path).read_text(encoding='utf-8'))
    except (OSError, SyntaxError, UnicodeDecodeError): return {}
    return _qualname_class_finder(tree, anc_decl.qualname)

def _effective_dataclass_field_contracts(snapshot: CodemodSourceSnapshot, mro_order: tuple[str, ...], *, dropped_by_symbol: Mapping[str, frozenset[str]] | None=None) -> tuple[_EffectiveDataclassField, ...] | None:
    if not mro_order or (leaf_decl := (compact_index := snapshot.compact_class_index).class_for(mro_order[0])) is None: return None
    try: leaf_decl.dataclass_declaration.require_standard('dataclass field contract check')
    except NotStandardDataclass: return None
    dropped_map = dropped_by_symbol or {}
    family_classes = snapshot.required_class_family_index.classes_by_symbol
    contracts: dict[str, _EffectiveDataclassField] = {}
    for anc_sym in reversed(mro_order):
        if (anc_decl := (compact_index.class_for(anc_sym) or compact_index.installed_class_declaration(anc_sym))) is None: continue
        try: anc_dc = anc_decl.dataclass_declaration.require_standard('dataclass field contract check')
        except NotStandardDataclass: continue
        own_specs = _class_field_specs_probe(family_classes[anc_sym].node) if anc_sym in family_classes else _installed_class_field_specs(anc_decl)
        dropped = dropped_map.get(anc_sym, frozenset())
        for fdecl in anc_dc.fields:
            if fdecl.name in dropped or not fdecl.role.contributes_semantic_field: continue
            spec = own_specs.get(fdecl.name)
            contracts[fdecl.name] = _EffectiveDataclassField(name=fdecl.name, role=str(fdecl.role), binding=str(fdecl.binding), annotation=spec.annotation if spec is not None else '', value_expr=spec.value_expr if spec is not None else None, has_default=spec.has_default if spec is not None else False)
    return tuple(contracts.values())

def dataclass_field_contract_violation(snapshot: CodemodSourceSnapshot, old_order: tuple[str, ...], new_order: tuple[str, ...], *, dropped_by_symbol: Mapping[str, frozenset[str]] | None=None) -> str | None:
    if (before := _effective_dataclass_field_contracts(snapshot, old_order)) is None or (after := _effective_dataclass_field_contracts(snapshot, new_order, dropped_by_symbol=dropped_by_symbol)) is None or before == after:
        return None
    leaf_symbol = old_order[0]
    if (before_names := tuple((f.name for f in before))) != (after_names := tuple((f.name for f in after))):
        missing = [n for n in before_names if n not in after_names]
        added = [n for n in after_names if n not in before_names]
        if missing or added:
            parts = []
            if missing: parts.append(f'drops fields {missing}')
            if added: parts.append(f'adds fields {added}')
            return f"dataclass `{leaf_symbol}` field set changes ({', '.join(parts)})"
        return f'dataclass `{leaf_symbol}` field order changes from {list(before_names)} to {list(after_names)}'
    mismatches: list[str] = []
    for old_f, new_f in zip(before, after):
        diffs: list[str] = []
        if old_f.annotation != new_f.annotation: diffs.append(f'annotation `{old_f.annotation}` -> `{new_f.annotation}`')
        if old_f.binding != new_f.binding: diffs.append(f'kw_only/binding `{old_f.binding}` -> `{new_f.binding}`')
        if old_f.role != new_f.role: diffs.append(f'role `{old_f.role}` -> `{new_f.role}`')
        if old_f.value_expr != new_f.value_expr or old_f.has_default != new_f.has_default: diffs.append(f'default/metadata `{old_f.value_expr}` -> `{new_f.value_expr}`')
        if diffs: mismatches.append(f"`{old_f.name}` ({', '.join(diffs)})")
    return f'dataclass `{leaf_symbol}` field contract changes on ' + '; '.join(mismatches) if mismatches else None

def dataclass_mro_inheritance_violation(snapshot: CodemodSourceSnapshot, mro_order: tuple[str, ...], *, dropped_by_symbol: Mapping[str, frozenset[str]] | None=None) -> str | None:
    if not mro_order or (leaf_decl := (compact_index := snapshot.compact_class_index).class_for((leaf_symbol := mro_order[0]))) is None: return None
    try: leaf_dc = leaf_decl.dataclass_declaration.require_standard('dataclass inheritance check')
    except NotStandardDataclass: return None
    dropped_map = dropped_by_symbol or {}
    family_classes = snapshot.required_class_family_index.classes_by_symbol
    frozenness_seen = [leaf_dc.frozenness]
    positional_defaults: dict[str, bool] = {}
    for anc_sym in reversed(mro_order):
        if (anc_decl := (compact_index.class_for(anc_sym) or compact_index.installed_class_declaration(anc_sym))) is None: continue
        try: anc_dc = anc_decl.dataclass_declaration.require_standard('dataclass inheritance check')
        except NotStandardDataclass: continue
        frozenness_seen.append(anc_dc.frozenness)
        own_specs = _class_field_specs_probe(family_classes[anc_sym].node) if anc_sym in family_classes else _installed_class_field_specs(anc_decl)
        dropped = dropped_map.get(anc_sym, frozenset())
        for fdecl in anc_dc.fields:
            if fdecl.name in dropped or not fdecl.role.contributes_semantic_field: continue
            try: binds_positionally = fdecl.binds_by_position(anc_sym)
            except NeedsInput as exc: return str(exc)
            if not binds_positionally: continue
            spec = own_specs.get(fdecl.name)
            positional_defaults[fdecl.name] = spec.has_default if spec is not None else False
    if not DataclassFrozenness.agree(frozenness_seen): return f'dataclass `{leaf_symbol}` mixes frozen and mutable dataclass bases in its MRO (raises TypeError at import)'
    first_default: str | None = None
    for field_name, has_default in positional_defaults.items():
        if has_default:
            if first_default is None: first_default = field_name
        elif first_default is not None:
            return f'dataclass `{leaf_symbol}` would place non-default positional field `{field_name}` after defaulted field `{first_default}` (raises TypeError at import unless `kw_only=True`)'
    return None

_DYNAMIC_FACTORY_CALLEE_NAMES = frozenset({'declare_member', 'declare_record', 'declare_dataclass_member', 'make_dataclass', 'new_class'})
_DYNAMIC_DECORATOR_CALLEE_NAMES = frozenset({'register_member', 'register_record', 'register_dataclass_member'})
_DYNAMIC_FACTORY_META_KWARGS = frozenset({'_bases', 'bases', '_class_kw', '_ann', 'frozen', 'slots', 'kw_only', 'namespace', 'eq', 'order', 'unsafe_hash', 'init', 'repr', 'match_args'})

def _format_base_tuple(items: tuple[str, ...]) -> str:
    return '()' if not items else f'({items[0]},)' if len(items) == 1 else f"({', '.join(items)})"

def _call_callee_name(call: ast.Call) -> str | None:
    match call.func:
        case ast.Name(id=name): return name
        case ast.Attribute(attr=name): return name
    return None

def _delete_comma_item_span(source: str, start: int, end: int, container_start: int, container_end: int) -> tuple[int, int]:
    after = end
    while after < container_end and source[after] in ' \t\r\n': after += 1
    if after < container_end and source[after] == ',':
        after += 1
        while after < container_end and source[after] in ' \t': after += 1
        return (start, after)
    before = start
    while before > container_start and source[before - 1] in ' \t\r\n': before -= 1
    if before > container_start and source[before - 1] == ',': return (before - 1, end)
    return (start, end)

@dataclass(frozen=True)
class _DynamicFactoryClassTarget:
    file_path: str
    qualname: str
    name: str
    node: ast.Assign | ast.FunctionDef | ast.AsyncFunctionDef
    call: ast.Call
    callee_name: str
    symbol: str
    @classmethod
    def from_rewrite_target(cls, snapshot: CodemodSourceSnapshot, target: SourceRewriteTarget) -> _DynamicFactoryClassTarget | None:
        if '.' in target.qualname: return None
        try: parsed = snapshot.parsed_module_for_source_path(target.file_path)
        except ValueError: return None
        for stmt in parsed.module.body:
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name) and stmt.targets[0].id == target.qualname and isinstance(stmt.value, ast.Call) and (callee := _call_callee_name(stmt.value)) in _DYNAMIC_FACTORY_CALLEE_NAMES:
                if (symbol := snapshot.class_symbol_for(file_path=parsed.file_path, qualname=target.qualname)) is None: return None
                return cls(file_path=parsed.file_path, qualname=target.qualname, name=target.qualname, node=stmt, call=stmt.value, callee_name=callee, symbol=symbol)
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and stmt.name == target.qualname:
                for dec in stmt.decorator_list:
                    if isinstance(dec, ast.Call) and (callee := _call_callee_name(dec)) in _DYNAMIC_DECORATOR_CALLEE_NAMES:
                        if (symbol := snapshot.class_symbol_for(file_path=parsed.file_path, qualname=target.qualname)) is None: return None
                        return cls(file_path=parsed.file_path, qualname=target.qualname, name=target.qualname, node=stmt, call=dec, callee_name=callee, symbol=symbol)
        return None
    def required_symbol(self, snapshot: CodemodSourceSnapshot) -> str: return self.symbol
    def symbol_in(self, snapshot: CodemodSourceSnapshot) -> str: return self.symbol
    @property
    def line(self) -> int: return self.node.lineno
    def _fields_expr(self) -> ast.Tuple | ast.List | None:
        if self.callee_name in ('declare_record', 'register_record'):
            for idx in (2, 1):
                if idx < len(self.call.args) and isinstance(self.call.args[idx], (ast.Tuple, ast.List)): return self.call.args[idx]
        elif self.callee_name == 'make_dataclass' and len(self.call.args) >= 2 and isinstance(self.call.args[1], (ast.Tuple, ast.List)):
            return self.call.args[1]
        return None
    def own_member_names(self) -> frozenset[str]:
        names = {kw.arg for kw in self.call.keywords if kw.arg and kw.arg not in _DYNAMIC_FACTORY_META_KWARGS}
        if self.callee_name in _DYNAMIC_DECORATOR_CALLEE_NAMES and len(self.call.args) >= 3 and isinstance(self.call.args[2], ast.Constant) and isinstance(self.call.args[2].value, str):
            names.add(self.call.args[2].value)
        if (fields_expr := self._fields_expr()) is not None:
            for elt in fields_expr.elts:
                if isinstance(elt, ast.Constant) and isinstance(elt.value, str): names.add(elt.value)
                elif isinstance(elt, (ast.Tuple, ast.List)) and elt.elts and isinstance(elt.elts[0], ast.Constant) and isinstance(elt.elts[0].value, str): names.add(elt.elts[0].value)
        for kw in self.call.keywords:
            if kw.arg == 'namespace' and isinstance(kw.value, ast.Dict):
                for key in kw.value.keys:
                    if isinstance(key, ast.Constant) and isinstance(key.value, str): names.add(key.value)
        return frozenset(names)
    def rewrite_edits(self, source: str, geometry: SourceTextGeometry, *, placement: type[MixinPlacement] | None, mixin_name: str, drop_members: frozenset[str], rationale: str) -> tuple[NominalSourceEdit, ...]:
        call_start, call_end = geometry.required_node_offsets(self.call)
        replacements: list[SourceTextSpanReplacement] = []
        if placement is not None:
            bases_kw_name = 'bases' if self.callee_name in ('make_dataclass', 'new_class') else '_bases'
            bases_kw = next((kw for kw in self.call.keywords if kw.arg == bases_kw_name), None)
            def _tuple_items(expr: ast.expr) -> tuple[str, ...]:
                if isinstance(expr, (ast.Tuple, ast.List)):
                    return tuple((source[s:e].strip() for elt in expr.elts for s, e in (geometry.required_node_offsets(elt),) if source[s:e].strip() not in _OBJECT_BASE_SPELLINGS))
                item = source[geometry.required_node_offsets(expr)[0]:geometry.required_node_offsets(expr)[1]].strip()
                return () if item in _OBJECT_BASE_SPELLINGS else (item,)
            if bases_kw is not None:
                s, e = geometry.required_node_offsets(bases_kw.value)
                replacements.append(SourceTextSpanReplacement.from_offsets(start_offset=s, end_offset=e, replacement_source=_format_base_tuple(placement.placed(mixin_name, _tuple_items(bases_kw.value)))))
            elif self.callee_name == 'new_class' and len(self.call.args) >= 2:
                s, e = geometry.required_node_offsets(self.call.args[1])
                replacements.append(SourceTextSpanReplacement.from_offsets(start_offset=s, end_offset=e, replacement_source=_format_base_tuple(placement.placed(mixin_name, _tuple_items(self.call.args[1])))))
            elif self.callee_name in ('declare_member', 'declare_dataclass_member') and len(self.call.args) >= 2 and isinstance(self.call.args[0], ast.Constant) and isinstance(self.call.args[0].value, str) and isinstance(self.call.args[1], (ast.Tuple, ast.List)):
                s, e = geometry.required_node_offsets(self.call.args[1])
                replacements.append(SourceTextSpanReplacement.from_offsets(start_offset=s, end_offset=e, replacement_source=_format_base_tuple(placement.placed(mixin_name, _tuple_items(self.call.args[1])))))
            else:
                kept = _tuple_items(self.call.args[0]) if self.callee_name in ('declare_member', 'declare_dataclass_member', 'register_member') and self.call.args and not (isinstance(self.call.args[0], ast.Constant) and isinstance(self.call.args[0].value, str)) else ()
                insert_pos = call_end - 1
                prefix = '' if source[:insert_pos].rstrip().endswith((',', '(')) else ', '
                replacements.append(SourceTextSpanReplacement.from_offsets(start_offset=insert_pos, end_offset=insert_pos, replacement_source=f'{prefix}{bases_kw_name}={_format_base_tuple(placement.placed(mixin_name, kept))}'))
        if drop_members:
            dropped_found: set[str] = set()
            for kw in self.call.keywords:
                if kw.arg in drop_members:
                    ks, ke = geometry.required_node_offsets(kw)
                    ds, de = _delete_comma_item_span(source, ks, ke, call_start, call_end - 1)
                    replacements.append(SourceTextSpanReplacement.from_offsets(start_offset=ds, end_offset=de, replacement_source=''))
                    dropped_found.add(kw.arg)
            if (fields_expr := self._fields_expr()) is not None:
                fs, fe = geometry.required_node_offsets(fields_expr)
                kept_field_srcs: list[str] = []
                removed_any = False
                for elt in fields_expr.elts:
                    fname = elt.value if isinstance(elt, ast.Constant) and isinstance(elt.value, str) else elt.elts[0].value if isinstance(elt, (ast.Tuple, ast.List)) and elt.elts and isinstance(elt.elts[0], ast.Constant) and isinstance(elt.elts[0].value, str) else None
                    if fname in drop_members:
                        dropped_found.add(fname)
                        removed_any = True
                    else:
                        es, ee = geometry.required_node_offsets(elt)
                        kept_field_srcs.append(source[es:ee])
                if removed_any:
                    open_ch, close_ch = ('[', ']') if isinstance(fields_expr, ast.List) else ('(', ')')
                    rendered = f'{open_ch}{close_ch}' if not kept_field_srcs else f'({kept_field_srcs[0]},)' if len(kept_field_srcs) == 1 and open_ch == '(' else f"{open_ch}{', '.join(kept_field_srcs)}{close_ch}"
                    replacements.append(SourceTextSpanReplacement.from_offsets(start_offset=fs, end_offset=fe, replacement_source=rendered))
            for kw in self.call.keywords:
                if kw.arg == 'namespace' and isinstance(kw.value, ast.Dict):
                    ns_s, ns_e = geometry.required_node_offsets(kw.value)
                    kept_pairs: list[str] = []
                    removed_ns = False
                    for key, val in zip(kw.value.keys, kw.value.values):
                        if isinstance(key, ast.Constant) and isinstance(key.value, str) and key.value in drop_members:
                            dropped_found.add(key.value)
                            removed_ns = True
                        elif key is not None:
                            ks2, _ = geometry.required_node_offsets(key)
                            _, ve2 = geometry.required_node_offsets(val)
                            kept_pairs.append(source[ks2:ve2])
                    if removed_ns:
                        replacements.append(SourceTextSpanReplacement.from_offsets(start_offset=ns_s, end_offset=ns_e, replacement_source='{' + ', '.join(kept_pairs) + '}'))
            if (unremovable := sorted((drop_members & self.own_member_names()) - dropped_found)):
                raise NeedsInput(f'Cannot drop dynamic-factory member(s) {unremovable} from {self.qualname!r}', NeededInput.SOURCE_CHANGE)
        return () if not replacements else geometry.physical_edits(file_path=self.file_path, replacements=replacements, rationale=rationale)

def _resolve_adopt_target(snapshot: CodemodSourceSnapshot, target: SourceRewriteTarget) -> ResolvedClassTarget | _DynamicFactoryClassTarget:
    try: return ResolvedClassTarget.from_rewrite_target(snapshot, target)
    except ValueError:
        if (dynamic := _DynamicFactoryClassTarget.from_rewrite_target(snapshot, target)) is not None: return dynamic
        raise

def _target_own_member_names(target: ResolvedClassTarget | _DynamicFactoryClassTarget) -> frozenset[str]:
    return target.own_member_names() if isinstance(target, _DynamicFactoryClassTarget) else _class_body_member_names(target.node)

def _mixin_provides_member(snapshot: CodemodSourceSnapshot, mixin_class: ResolvedClassTarget | _DynamicFactoryClassTarget, mixin_symbol: str, member_name: str) -> bool:
    if member_name in _target_own_member_names(mixin_class): return True
    verdicts = snapshot.class_overlap_verdicts
    for ancestor_symbol in snapshot.required_class_family_index.ancestor_symbols(mixin_symbol):
        if (ancestor_body := verdicts.bodies.classes_by_symbol.get(ancestor_symbol)) is not None and member_name in ancestor_body.member_binding_names: return True
    return False
MixinPlacement = declare_member('MixinPlacement', (ABC,), _annotations={'label': 'ClassVar[str]', 'rank': 'ClassVar[int]'}, placed=staticmethod(abstractmethod(lambda mixin, kept: None)), ordered=classmethod(lambda cls: tuple(sorted(cls.__subclasses__(), key=lambda member: member.rank))))
LeadingPlacement = declare_member('LeadingPlacement', (MixinPlacement,), label='leading', rank=0, placed=staticmethod(lambda mixin, kept: (mixin, *kept)))
TrailingPlacement = declare_member('TrailingPlacement', (MixinPlacement,), label='trailing', rank=1, placed=staticmethod(lambda mixin, kept: (*kept, mixin)))

class MemberResolver:
    def __init__(self, snapshot: CodemodSourceSnapshot) -> None: self._verdicts = snapshot.class_overlap_verdicts
    def own_members(self, symbol: str) -> frozenset[str]: return self._members(symbol) or frozenset()
    def _members(self, symbol: str) -> frozenset[str] | None: return None if (declared := self._verdicts.ancestor(symbol)) is None else declared.member_binding_names
    def offered_members(self, mixin_order: tuple[str, ...]) -> frozenset[str]: return frozenset((name for symbol in mixin_order if NativeMroBase.for_qualified_name(symbol) is None for name in self._members(symbol) or ()))
    def answer(self, member: str, order: tuple[str, ...], own_members: frozenset[str]) -> str | None:
        if member in own_members: return order[0]
        for symbol in order[1:]:
            if NativeMroBase.for_qualified_name(symbol) is None and ((members := self._members(symbol)) is None or member in members): return symbol
        return None
    def preserves(self, member: str, *, old_order: tuple[str, ...], new_order: tuple[str, ...], own_before: frozenset[str], own_after: frozenset[str], dropped: bool, mixin_lineage: frozenset[str]) -> bool:
        new_answer = self.answer(member, new_order, own_after)
        return new_answer is not None and new_answer in mixin_lineage and (self._members(new_answer) is not None) if dropped else new_answer is None or new_answer in mixin_lineage if (old_answer := self.answer(member, old_order, own_before)) is None else old_answer == new_answer

def _winner_reads_declarations(_snapshot: CodemodSourceSnapshot, _lineage: tuple[str, ...], member: str) -> Iterator[ast.FunctionDef | ast.AsyncFunctionDef | ast.AnnAssign | ast.Assign]:
    classes = _snapshot.required_class_family_index.classes_by_symbol
    for symbol in dict.fromkeys(_lineage):
        if symbol not in classes: continue
        try: body = ResolvedClassTarget.from_rewrite_target(_snapshot, SourceRewriteTarget.for_symbol(classes[symbol].file_path, classes[symbol].qualname)).node.body
        except ValueError: continue
        yield from (statement for statement in body if declares(statement, member))

def _winner_reads_proof(_snapshot: CodemodSourceSnapshot, _adopter: ResolvedClassTarget, _lineage: tuple[str, ...], _proofs: dict[str, tuple[MroResolvedMember, ...]], member: str) -> tuple[MroResolvedMember, ...]:
    if member not in _proofs: _proofs[member] = tuple((MroResolvedMember(_snapshot, _adopter, declaration, member) for declaration in islice(_winner_reads_declarations(_snapshot, _lineage, member), 1)))
    return _proofs[member]

def _winner_reads_resolving(_snapshot: CodemodSourceSnapshot, _adopter: ResolvedClassTarget, _lineage: tuple[str, ...], _proofs: dict[str, tuple[MroResolvedMember, ...]], _resolving: dict[str, tuple[str, ...]], member: str) -> tuple[str, ...]:
    if member not in _resolving: _resolving[member] = next((proof.resolving_reads() for proof in _winner_reads_proof(_snapshot, _adopter, _lineage, _proofs, member)), (f'no class body NRA reads declares {member!r}',))
    return _resolving[member]
_NARROW_RECEIVER_SUFFIX = '; it needs a narrowed or family-typed receiver'

def _owner_transition(before_owner: str | None, after_owner: str | None) -> str: return f'{before_owner!r} -> {after_owner!r}' if before_owner != after_owner else ''

def _winner_reads_described(_snapshot: CodemodSourceSnapshot, _adopter: ResolvedClassTarget, _lineage: tuple[str, ...], _proofs: dict[str, tuple[MroResolvedMember, ...]], _resolving: dict[str, tuple[str, ...]], member: str, dropped: bool, transition: str) -> str:
    if dropped: return f'{member!r} ({transition})' if transition else repr(member)
    reason = _winner_reads_resolving(_snapshot, _adopter, _lineage, _proofs, _resolving, member)[0]
    read_reason = reason[:-len(_NARROW_RECEIVER_SUFFIX)] if reason.endswith(_NARROW_RECEIVER_SUFFIX) else reason
    return f"{member!r} ({(f'{transition}; resolved through the MRO: {read_reason}' if transition else f'resolved through the MRO: {read_reason}')})"
_SelfAttributeRead = declare_record('_SelfAttributeRead', [('attr', 'str'), ('lineno', 'int')])
_NON_INSTANCE_METHOD_DECORATORS = frozenset({'staticmethod', 'classmethod', 'abstractmethod'})
_DYNAMIC_GETATTR_MEMBERS = frozenset({'__getattr__', '__getattribute__'})
_SELF_SETATTR_CALLEES = frozenset({'setattr', 'object.__setattr__'})
_ABSTRACT_BASE_SYMBOLS = frozenset({'abc.ABC', 'typing.Protocol', 'typing_extensions.Protocol'})

def _decorator_simple_name(decorator: ast.expr) -> str | None:
    _s_target = decorator
    match decorator:
        case ast.Call() as node: _s_target = node.func
    return qname.rsplit('.', 1)[-1] if (qname := ExpressionReference.decoded(_s_target).qualified_name) is not None else None

def _self_parameter_name(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str | None:
    for decorator in node.decorator_list:
        if _decorator_simple_name(decorator) in _NON_INSTANCE_METHOD_DECORATORS: return None
    return positional[0].arg if (positional := (*node.args.posonlyargs, *node.args.args)) else None

def _string_literals(expr: ast.expr) -> list[str]:
    if isinstance(expr, ast.Constant) and type(expr.value) is str: return [expr.value]
    if isinstance(expr, (ast.Tuple, ast.List, ast.Set)): return [s for elt in expr.elts for s in _string_literals(elt)]
    return []

def _single_string_literal(expr: ast.expr) -> str | None:
    vals = _string_literals(expr)
    return vals[0] if len(vals) == 1 else None

def _method_self_access_collector(_roots: Iterable[ast.AST], self_name: str):
    reads: list[_SelfAttributeRead] = []
    writes: set[str] = set()
    guarded: set[str] = set()
    def _visit(_node: ast.AST) -> None:
        match _node:
            case ast.FunctionDef() | ast.AsyncFunctionDef() | ast.ClassDef(): return
            case ast.Call():
                if len(_node.args) >= 2 and ExpressionReference.decoded(_node.args[0]).identifier == self_name and ((attr := _single_string_literal(_node.args[1])) is not None):
                    if (callee := ExpressionReference.decoded(_node.func).qualified_name) == 'hasattr' and len(_node.args) == 2: guarded.add(attr)
                    elif callee in _SELF_SETATTR_CALLEES: writes.add(attr)
            case ast.Attribute() if ExpressionReference.decoded(_node.value).identifier == self_name:
                if isinstance(_node.ctx, ast.Store): writes.add(_node.attr)
                elif isinstance(_node.ctx, ast.Load) and not (_node.attr.startswith('__') and _node.attr.endswith('__')): reads.append(_SelfAttributeRead(attr=_node.attr, lineno=_node.lineno))
        visit_children(_node, _visit)
    for _root_item in _roots: _visit(_root_item)
    return (guarded, reads, writes)

class _ClassBodyAttributesCollector:
    def __init__(self, excluded_members: frozenset[str]=frozenset()) -> None:
        self._excluded = excluded_members
        self.provided: set[str] = set()
        self.has_dynamic_getattr = False
        self.has_abstractmethod = False
        self.methods: dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = {}
    def visit(self, node: ast.stmt) -> None:
        match node:
            case ast.FunctionDef() | ast.AsyncFunctionDef() if node.name not in self._excluded:
                self.provided.add(node.name)
                self.methods[node.name] = node
                if node.name in _DYNAMIC_GETATTR_MEMBERS: self.has_dynamic_getattr = True
                if any((_decorator_simple_name(dec) == 'abstractmethod' for dec in node.decorator_list)): self.has_abstractmethod = True
                if (self_name := _self_parameter_name(node)) is not None:
                    self.provided.update(_method_self_access_collector(node.body, self_name)[2])
            case ast.ClassDef() if node.name not in self._excluded: self.provided.add(node.name)
            case ast.AnnAssign() if (name := ExpressionReference.decoded(node.target).identifier) is not None and name not in self._excluded: self.provided.add(name)
            case ast.Assign():
                names = tuple((ident for target in node.targets if (ident := ExpressionReference.decoded(target).identifier) is not None))
                if not (self._excluded and any((name in self._excluded for name in names))):
                    self.provided.update(names)
                    if '__slots__' in names: self.provided.update(_string_literals(node.value))

def _adopted_self_attribute_contract_class_node(_snapshot: CodemodSourceSnapshot, _class_nodes: dict[str, ast.ClassDef], symbol: str) -> ast.ClassDef | None:
    if symbol in _class_nodes: return _class_nodes[symbol]
    if (indexed := _snapshot.required_class_family_index.classes_by_symbol.get(symbol)) is None: return None
    try: node = ResolvedClassTarget.from_rewrite_target(_snapshot, SourceRewriteTarget.for_symbol(indexed.file_path, indexed.qualname)).node
    except ValueError: return None
    _class_nodes[symbol] = node
    return node

def _adopted_self_attribute_contract_collect_class(_snapshot: CodemodSourceSnapshot, _class_nodes: dict[str, ast.ClassDef], symbol: str, *, excluded_members: frozenset[str]=frozenset()) -> _ClassBodyAttributesCollector | None:
    if (node := _adopted_self_attribute_contract_class_node(_snapshot, _class_nodes, symbol)) is None: return None
    collector = _ClassBodyAttributesCollector(excluded_members)
    for stmt in node.body: collector.visit(stmt)
    return collector

def _adopted_self_attribute_contract_provided_for_order(_snapshot: CodemodSourceSnapshot, _class_nodes: dict[str, ast.ClassDef], _unscanned, _installed_cache: dict[str, InstalledAncestry | None], order: tuple[str, ...], *, adopter_symbol: str, excluded_on_adopter: frozenset[str]) -> frozenset[str] | None:
    provided: set[str] = set()
    classes = _snapshot.required_class_family_index.classes_by_symbol
    for symbol in order:
        if NativeMroBase.for_qualified_name(symbol) is not None: continue
        if symbol in classes:
            if (collected := _adopted_self_attribute_contract_collect_class(_snapshot, _class_nodes, symbol, excluded_members=excluded_on_adopter if symbol == adopter_symbol else frozenset())) is None or collected.has_dynamic_getattr:
                return None
            provided.update(collected.provided)
            continue
        if (ancestry := installed_external_ancestry(symbol, _unscanned, _installed_cache)) is None or (contract := ancestry.self_attribute_contract(_DYNAMIC_GETATTR_MEMBERS)) is None: return None
        provided.update(contract)
    return frozenset(provided)

def _adopted_self_attribute_contract_is_abstract_class(_snapshot: CodemodSourceSnapshot, _class_nodes: dict[str, ast.ClassDef], symbol: str, order: tuple[str, ...]=()) -> bool:
    return True if any((base in _ABSTRACT_BASE_SYMBOLS for base in order)) else (collected := _adopted_self_attribute_contract_collect_class(_snapshot, _class_nodes, symbol)) is not None and collected.has_abstractmethod

def _adopted_self_attribute_contract_concrete_descendants_provide(_snapshot: CodemodSourceSnapshot, _class_nodes: dict[str, ast.ClassDef], _unscanned, _installed_cache: dict[str, InstalledAncestry | None], attr: str, adopter_symbol: str, overrides: dict[str, tuple[str, ...]]) -> bool:
    family_index = _snapshot.required_class_family_index
    verdicts = _snapshot.class_overlap_verdicts
    if not (concrete_descendants := [descendant for descendant in sorted(family_index.descendant_symbols(adopter_symbol)) if descendant in family_index.classes_by_symbol and (not _adopted_self_attribute_contract_is_abstract_class(_snapshot, _class_nodes, descendant))]):
        return False
    for descendant in concrete_descendants:
        try: descendant_order = verdicts.linearized_with(descendant, overrides)
        except (NeedsInput, ValueError): return False
        if (descendant_provided := _adopted_self_attribute_contract_provided_for_order(_snapshot, _class_nodes, _unscanned, _installed_cache, descendant_order, adopter_symbol='', excluded_on_adopter=frozenset())) is not None and attr not in descendant_provided:
            return False
    return True

def _adopted_self_attribute_contract_missing_reads(_snapshot: CodemodSourceSnapshot, _class_nodes: dict[str, ast.ClassDef], _unscanned, _installed_cache: dict[str, InstalledAncestry | None], *, adopter_symbol: str, old_order: tuple[str, ...], new_order: tuple[str, ...], overrides: dict[str, tuple[str, ...]], own_before: frozenset[str], own_after: frozenset[str], excluded_on_adopter: frozenset[str], offered: frozenset[str], drop_members: frozenset[str], mixin_lineage: frozenset[str], resolver: MemberResolver) -> tuple[str, ...]:
    required_reads: list[tuple[str, str, str, str, int]] = []
    classes = _snapshot.required_class_family_index.classes_by_symbol
    for member in sorted(offered | drop_members):
        if (provider := resolver.answer(member, new_order, own_after)) is None or provider not in mixin_lineage or resolver.answer(member, old_order, own_before) == provider: continue
        provider_indexed = classes.get(provider)
        provider_collected = _adopted_self_attribute_contract_collect_class(_snapshot, _class_nodes, provider)
        if provider_indexed is None or provider_collected is None or (method_node := provider_collected.methods.get(member)) is None or ((self_name := _self_parameter_name(method_node)) is None): continue
        _access_guarded, _access_reads, _access_writes = _method_self_access_collector(method_node.body, self_name)
        required_reads.extend(((provider_indexed.qualname, provider_indexed.file_path, member, read.attr, read.lineno) for read in _access_reads if not (read.attr in _access_guarded or read.attr in _access_writes)))
    if not required_reads or (provided := _adopted_self_attribute_contract_provided_for_order(_snapshot, _class_nodes, _unscanned, _installed_cache, new_order, adopter_symbol=adopter_symbol, excluded_on_adopter=excluded_on_adopter)) is None:
        return ()
    adopter_is_abstract = _adopted_self_attribute_contract_is_abstract_class(_snapshot, _class_nodes, adopter_symbol, new_order)
    refusals: list[str] = []
    seen: set[tuple[str, str, str]] = set()
    for provider_qualname, provider_file, member, attr, lineno in required_reads:
        if attr in provided or (adopter_is_abstract and _adopted_self_attribute_contract_concrete_descendants_provide(_snapshot, _class_nodes, _unscanned, _installed_cache, attr, adopter_symbol, overrides)) or (key := (provider_qualname, member, attr)) in seen:
            continue
        seen.add(key)
        refusals.append(f'adopted `{provider_qualname}.{member}` reads `self.{attr}` ({provider_file}:{lineno}), which `{adopter_symbol}` does not declare or assign')
    return tuple(refusals)

@dataclass(frozen=True, kw_only=True)
class AdoptMixinOperation(RepositorySourceReprovedOperation):
    adopters: tuple[SourceRewriteTarget, ...]
    drop_members: tuple[str, ...] = codemod_payload_field(StringArrayPayloadValueCodec(), default=())
    replace_members: tuple[str, ...] = codemod_payload_field(StringArrayPayloadValueCodec(), default=())
    allow_dispatch_change_members: tuple[str, ...] = codemod_payload_field(StringArrayPayloadValueCodec(), default=())
    def current_source_authority_claims(self, context: CodemodSelectorContext) -> tuple[AuthorityClaim, ...]:
        snapshot = context.execution_snapshot()
        self.source_edits_from_snapshot(snapshot)
        target = _resolve_adopt_target(snapshot, self.target)
        return () if isinstance(target, _DynamicFactoryClassTarget) else (ast_target_authority_claim_from_target(target, authority_kind=SemanticAuthorityKind.CLASS_FAMILY),)
    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[NominalSourceEdit, ...]:
        if not self.adopters: raise ValueError('AdoptMixinOperation requires at least one adopter target')
        mixin_class = _resolve_adopt_target(snapshot, self.target)
        mixin_symbol = mixin_class.required_symbol(snapshot)
        if '.' in mixin_class.qualname: raise ValueError('Adopted mixin base class must be a top-level declaration')
        if mixin_symbol in BASES_READ_AT_CREATION: raise ValueError(f'Cannot adopt creation-time direct base {mixin_symbol!r}')
        drop_member_names = tuple(dict.fromkeys(self.drop_members))
        drop_member_set = frozenset(drop_member_names)
        specs = tuple(dict.fromkeys(self.replace_members))
        pairs: list[tuple[str, str]] = []
        seen_old: set[str] = set()
        for raw in specs:
            if ':' not in raw: raise ValueError(f'Invalid replace_members entry {raw!r}: expected `old:new`')
            _old_name, _new_name = (part.strip() for part in raw.split(':', 1))
            for _name in (_old_name, _new_name):
                if not _name.isidentifier() or keyword_module.iskeyword(_name): raise ValueError(f'Invalid replace_members entry {raw!r}: {_name!r} is not a Python identifier')
                if _name.startswith('__'): raise ValueError(f'Invalid replace_members entry {raw!r}: {_name!r} is a dunder or mangled name')
            if _old_name == _new_name: raise ValueError(f'Invalid replace_members entry {raw!r}: use --drop-method {_old_name!r} when old and new names match')
            if _old_name in seen_old: raise ValueError(f'Duplicate replace_members source name {_old_name!r}')
            if _old_name in drop_member_set: raise ValueError(f'Member {_old_name!r} cannot be in both drop_members and replace_members')
            seen_old.add(_old_name)
            pairs.append((_old_name, _new_name))
        replace_pairs = tuple(pairs)
        replaced_old_names = frozenset((old for old, _new in replace_pairs))
        for member_name in drop_member_names:
            if not _mixin_provides_member(snapshot, mixin_class, mixin_symbol, member_name): raise ValueError(f'Cannot drop member {member_name!r}: mixin {mixin_symbol!r} does not declare or inherit it')
        for old_name, new_name in replace_pairs:
            if not _mixin_provides_member(snapshot, mixin_class, mixin_symbol, new_name):
                raise ValueError(f'Cannot replace {old_name!r} with {new_name!r}: mixin {mixin_symbol!r} does not declare or inherit {new_name!r}')
        family_index = snapshot.required_class_family_index
        mixin_ancestors = frozenset(family_index.ancestor_symbols(mixin_symbol))
        adopter_classes: list[tuple[ResolvedClassTarget | _DynamicFactoryClassTarget, str, bool]] = []
        seen_adopter_symbols: set[str] = set()
        for adopter_target in self.adopters:
            if (adopter_symbol := (adopter_class := _resolve_adopt_target(snapshot, adopter_target)).required_symbol(snapshot)) in seen_adopter_symbols: continue
            seen_adopter_symbols.add(adopter_symbol)
            if adopter_symbol == mixin_symbol: raise ValueError(f'Cannot adopt {mixin_symbol!r} onto itself')
            if adopter_symbol in mixin_ancestors: raise ValueError(f'Adopting {mixin_symbol!r} onto its ancestor {adopter_symbol!r} would create an inheritance cycle')
            if not (already_inherits := (mixin_symbol in family_index.ancestor_symbols(adopter_symbol))) and (mixin_class.file_path == adopter_class.file_path and mixin_class.node.lineno > adopter_class.node.lineno):
                raise NeedsInput(f'Cannot adopt {mixin_class.qualname!r} (line {mixin_class.node.lineno}) onto {adopter_class.qualname!r} (line {adopter_class.node.lineno}) in {adopter_class.file_path!r} because {mixin_class.name!r} is declared below it', NeededInput.SOURCE_CHANGE)
            adopter_classes.append((adopter_class, adopter_symbol, already_inherits))
        adopters = tuple(((adopter, sym, _target_own_member_names(adopter)) for adopter, sym, already in adopter_classes if not already))
        verdicts = snapshot.class_overlap_verdicts
        _family_index = snapshot.required_class_family_index
        mixin_order = verdicts.linearized(mixin_symbol)
        mixin_lineage = frozenset(mixin_order)
        resolver = MemberResolver(snapshot)
        _self_attr_contract__class_nodes: dict[str, ast.ClassDef] = {}
        _self_attr_contract__unscanned = CompactRepositoryPublicExposureIndex(())
        _self_attr_contract__installed_cache: dict[str, InstalledAncestry | None] = {}
        offered = resolver.offered_members(mixin_order)
        if (unknown_admitted := sorted((admitted_dispatch_changes := frozenset(self.allow_dispatch_change_members)) - offered)):
            raise NeedsInput(f'allow_dispatch_change_members names member(s) not offered by {mixin_symbol!r}: ' + ', '.join((repr(_name_2) for _name_2 in unknown_admitted)), NeededInput.PROOF)
        _placements: dict[str, type[MixinPlacement]] = {}
        for _adopter_class, _adopter_symbol, own_members in adopters:
            kept_bases = tuple((base for base in verdicts.bases(_adopter_symbol) if NativeMroBase.for_qualified_name(base) is not NativeMroBase.OBJECT))
            old_order = verdicts.linearized(_adopter_symbol)
            descendant_symbols = tuple(sorted(_family_index.descendant_symbols(_adopter_symbol)))
            old_descendant_orders = tuple((verdicts.linearized(descendant) for descendant in descendant_symbols))
            _reads__lineage = (*mixin_order, *old_order)
            _reads__proofs: dict[str, tuple[MroResolvedMember, ...]] = {}
            _reads__resolving: dict[str, tuple[str, ...]] = {}
            refusals: list[str] = []
            dispatch_change_refused = False
            for placement in MixinPlacement.ordered():
                overrides = {_adopter_symbol: placement.placed(mixin_symbol, kept_bases)}
                try:
                    new_order = verdicts.linearized_with(_adopter_symbol, overrides)
                    descendant_orders = tuple((verdicts.linearized_with(descendant, overrides) for descendant in descendant_symbols))
                except (NeedsInput, ValueError) as refused:
                    refusals.append(f'{placement.label}: {refused}')
                    continue
                dropped_on_adopter = {_adopter_symbol: drop_member_set | replaced_old_names}
                dc_violation = next((violation for order in (new_order, *descendant_orders) if (violation := dataclass_mro_inheritance_violation(snapshot, order, dropped_by_symbol=dropped_on_adopter)) is not None), None)
                if dc_violation is not None:
                    refusals.append(f'{placement.label}: {dc_violation}')
                    continue
                contract_violation = next((violation for before_order, after_order in zip((old_order, *old_descendant_orders), (new_order, *descendant_orders)) if (violation := dataclass_field_contract_violation(snapshot, before_order, after_order, dropped_by_symbol=dropped_on_adopter)) is not None), None)
                if contract_violation is not None:
                    refusals.append(f'{placement.label}: {contract_violation}')
                    continue
                kept_members = own_members - drop_member_set - replaced_old_names
                moved = tuple((member for member in sorted(offered | drop_member_set) if not resolver.preserves(member, old_order=old_order, new_order=new_order, own_before=own_members, own_after=kept_members, dropped=member in drop_member_set, mixin_lineage=mixin_lineage)))
                if (observed := tuple((member for member in moved if member in drop_member_set or (member not in admitted_dispatch_changes and _winner_reads_resolving(snapshot, _adopter_class, _reads__lineage, _reads__proofs, _reads__resolving, member))))):
                    dispatch_change_refused = True
                    refusals.append(f'{placement.label}: changes which class answers ' + ', '.join((_winner_reads_described(snapshot, _adopter_class, _reads__lineage, _reads__proofs, _reads__resolving, member, member in drop_member_set, _owner_transition(resolver.answer(member, old_order, own_members), resolver.answer(member, new_order, kept_members))) for member in observed)))
                    continue
                if (missing_attrs := _adopted_self_attribute_contract_missing_reads(snapshot, _self_attr_contract__class_nodes, _self_attr_contract__unscanned, _self_attr_contract__installed_cache, adopter_symbol=_adopter_symbol, old_order=old_order, new_order=new_order, overrides=overrides, own_before=own_members, own_after=kept_members, excluded_on_adopter=drop_member_set | replaced_old_names, offered=offered, drop_members=drop_member_set, mixin_lineage=mixin_lineage, resolver=resolver)):
                    refusals.append(f'{placement.label}: ' + '; '.join(missing_attrs))
                    continue
                for member in moved:
                    if member in admitted_dispatch_changes:
                        CodemodProgress.phase(f'{member!r} changes MRO winner on {_adopter_symbol!r} ({placement.label}) and was explicitly admitted via allow_dispatch_change_members')
                        continue
                    CodemodProgress.phase(f"{member!r} changes MRO winner on {_adopter_symbol!r} ({placement.label}), but every reader reads each class's own __dict__ (not blocking): " + (', '.join(tuple((where for proof in _winner_reads_proof(snapshot, _adopter_class, _reads__lineage, _reads__proofs, member) for where in proof.own_namespace_reads()))) or 'no reader'))
                CodemodProgress.phase(f'Selected {placement.label} placement for {_adopter_symbol!r}; source-C3 lookup candidates follow (an unreadable ancestor may answer the name; native dispatch and intended winner unproved)')
                for member in sorted(offered | drop_member_set):
                    before = resolver.answer(member, old_order, own_members)
                    after = resolver.answer(member, new_order, kept_members)
                    CodemodProgress.phase(f"{_adopter_symbol}.{member}: {before!r} -> {after!r} ({('unchanged' if before == after else 'changed')}; None means no indexed source candidate)")
                _placements[_adopter_symbol] = placement
                break
            else:
                raise NeedsInput(f"Adopting {mixin_symbol!r} onto {_adopter_symbol!r} has no placement that keeps C3 and every member's owner: " + '; '.join(refusals) + (' (AdoptMixinOperation preserves existing member dispatch by default; if this dispatch change is an intentional feature change, pass allow_dispatch_change_members=(...) or edit the class directly)' if dispatch_change_refused else ''), NeededInput.PROOF)
        placements = _placements
        import_edits: list[NominalSourceEdit] = []
        header_edits: list[NominalSourceEdit] = []
        member_edits: list[NominalSourceEdit] = []
        wired_import_files: set[str] = set()
        removed_statements: list[tuple[str, ast.AST]] = []
        removed_statement_spans: dict[str, list[tuple[int, int]]] = {}
        removable_member_names = drop_member_set | replaced_old_names
        adopter_keys = frozenset(((adopter.file_path, adopter.qualname) for adopter, _, _ in adopter_classes))
        caller_spans: dict[tuple[str, int, int], str] = {}
        geometries: dict[str, SourceTextGeometry] = {}
        def _geometry(file_path: str) -> SourceTextGeometry:
            if (geom := geometries.get(file_path)) is None:
                geom = SourceTextGeometry(snapshot.sources_by_file_path[file_path])
                geometries[file_path] = geom
            return geom
        if replace_pairs:
            RenamedMember.note_receiver_typing()
            for adopter_class, adopter_symbol, _already in adopter_classes:
                if isinstance(adopter_class, _DynamicFactoryClassTarget): raise NeedsInput(f'replace_members on dynamic-factory class {adopter_class.qualname!r} requires a class statement', NeededInput.SOURCE_CHANGE)
                stmt_by_name = {name: stmt for stmt in adopter_class.node.body if (name := _class_body_member_name_probe(stmt)) is not None}
                for old_name, new_name in replace_pairs:
                    if not isinstance((declaration := stmt_by_name.get(old_name)), (ast.FunctionDef, ast.AsyncFunctionDef, ast.AnnAssign, ast.Assign)): continue
                    NeedsInput.fail_if(new_name in stmt_by_name and new_name not in drop_member_set, f'Cannot replace {adopter_symbol}.{old_name} with {new_name!r}: {adopter_class.qualname!r} already declares {new_name!r}', NeededInput.SOURCE_CHANGE)
                    renamed = RenamedMember(snapshot, adopter_class, declaration, old_name, new_name)
                    if (unadopted := tuple((f'{fp}:{body.name}' for fp, body in renamed.declaring_bodies if (fp, body.name) not in adopter_keys))):
                        raise NeedsInput(f'Replacing {adopter_symbol}.{old_name} -> {new_name!r} needs every subclass declaring it in --targets: ' + ', '.join(unadopted), NeededInput.SOURCE_CHANGE)
                    NeedsInput.every(renamed.require_dispatch_inside_family, renamed.require_no_name_strings)
                    try: uses = renamed.answering_calls()
                    except ValueError as error: raise NeedsInput(f'Replacing {adopter_symbol}.{old_name} -> {new_name!r} needs {error}', NeededInput.SOURCE_CHANGE) from error
                    for use in uses:
                        if (existing := caller_spans.get((key := (use.file_path, (end := _geometry(use.file_path).required_node_offsets(use.attribute)[1]) - len(old_name), end)))) is not None and existing != new_name:
                            raise NeedsInput(f'Conflicting replacements at {use.file_path}:{key[1]}..{key[2]}: {existing!r} vs {new_name!r}', NeededInput.SOURCE_CHANGE)
                        caller_spans[key] = new_name
        for adopter_class, adopter_symbol, already_inherits in adopter_classes:
            adopter_source = snapshot.sources_by_file_path[adopter_class.file_path]
            if isinstance(adopter_class, _DynamicFactoryClassTarget):
                if not already_inherits and adopter_class.file_path not in wired_import_files:
                    if (import_source := ClassAuthorityReferenceProof.from_context(snapshot, mixin_class, adopter_class.file_path).required_import_source(snapshot)) is not None and snapshot.module_import_graph.import_would_create_cycle(importing_file_path=adopter_class.file_path, imported_file_path=mixin_class.file_path):
                        raise ValueError(f'Adopting {mixin_symbol!r} onto {adopter_symbol!r} would create a runtime import cycle between {adopter_class.file_path!r} and {mixin_class.file_path!r}')
                    if import_source is not None: import_edits.extend(self.required_import_mutations(adopter_class.file_path, import_source=import_source, default_rationale=f'Import adopted mixin {mixin_class.name!r}.'))
                    wired_import_files.add(adopter_class.file_path)
                header_edits.extend(adopter_class.rewrite_edits(adopter_source, _geometry(adopter_class.file_path), placement=None if already_inherits else placements[adopter_symbol], mixin_name=mixin_class.name, drop_members=drop_member_set, rationale=self.rationale_text(f'Adopt mixin {mixin_class.name!r} on {adopter_class.qualname!r}.')))
                continue
            if not already_inherits:
                if not (adopter_header := ClassHeaderSpanSourceAuthority(adopter_class.node, adopter_source)).can_rewrite: raise ValueError(f'Class header for {adopter_class.qualname!r} is not reconstructible')
                if adopter_class.file_path not in wired_import_files:
                    if (import_source := ClassAuthorityReferenceProof.from_context(snapshot, mixin_class, adopter_class.file_path).required_import_source(snapshot)) is not None and snapshot.module_import_graph.import_would_create_cycle(importing_file_path=adopter_class.file_path, imported_file_path=mixin_class.file_path):
                        raise ValueError(f'Adopting {mixin_symbol!r} onto {adopter_symbol!r} would create a runtime import cycle between {adopter_class.file_path!r} and {mixin_class.file_path!r}')
                    if import_source is not None: import_edits.extend(self.required_import_mutations(adopter_class.file_path, import_source=import_source, default_rationale=f'Import adopted mixin {mixin_class.name!r}.'))
                    wired_import_files.add(adopter_class.file_path)
                kept_base_items = tuple((item for item in adopter_header.base_items if item not in _OBJECT_BASE_SPELLINGS))
                header_edits.extend(adopter_header.source_edits(adopter_header.with_base_items(placements[adopter_symbol].placed(mixin_class.name, kept_base_items)), file_path=adopter_class.file_path, rationale=self.rationale_text(f'Adopt mixin {mixin_class.name!r} on {adopter_class.qualname!r}.')))
            if not removable_member_names or not (matched_stmts := tuple((stmt for stmt in adopter_class.node.body if _class_body_member_name_probe(stmt) in removable_member_names))): continue
            leaves_empty_body = len(matched_stmts) == len(adopter_class.node.body)
            geometry = _geometry(adopter_class.file_path)
            source_lines = tuple(adopter_source.splitlines(keepends=True))
            for idx, stmt in enumerate(matched_stmts):
                removed_statements.append((adopter_class.file_path, stmt))
                stmt_offsets = geometry.required_node_offsets(stmt)
                removed_statement_spans.setdefault(adopter_class.file_path, []).append(stmt_offsets)
                member_name = _class_body_member_name_probe(stmt) or ''
                rationale = self.rationale_text(f'Drop redundant {adopter_class.qualname}.{member_name} now inherited from {mixin_class.name!r}.')
                if leaves_empty_body and idx == 0:
                    span = geometry.node_line_span(SourceNodeSpan(stmt, Include))
                    line = source_lines[stmt.lineno - 1]
                    stripped = line.lstrip(' \t')
                    member_edits.append(SourceSpanEdit.from_replacement_lines(file_path=adopter_class.file_path, start_line=span.start_line, end_line=span.end_line, replacement_lines=(f'{line[:len(line) - len(stripped)]}pass\n',), rationale=rationale))
                else: member_edits.append(SourceSpanDeletion.for_statement_node(file_path=adopter_class.file_path, source=adopter_source, statement=stmt, rationale=rationale))
        caller_edits: list[NominalSourceEdit] = []
        if caller_spans:
            replacements_by_file: dict[str, list[SourceTextSpanReplacement]] = {}
            for (file_path, start, end), new_name in sorted(caller_spans.items()):
                if not any((rem_start <= start and end <= rem_end for rem_start, rem_end in removed_statement_spans.get(file_path, ()))):
                    replacements_by_file.setdefault(file_path, []).append(SourceTextSpanReplacement.from_offsets(start_offset=start, end_offset=end, replacement_source=new_name))
            replace_rationale = self.rationale_text(f'Rewrite callers to inherited member(s) on {mixin_class.name!r}.')
            for file_path, file_replacements in sorted(replacements_by_file.items()):
                caller_edits.extend(_geometry(file_path).physical_edits(file_path=file_path, replacements=file_replacements, rationale=replace_rationale))
        if not (all_edits := (*import_edits, *header_edits, *member_edits, *caller_edits, *prune_imports_for_removed_statements(snapshot, removed_statements, skip_files=frozenset((mixin_class.file_path,)), rationale_for_name=lambda bound_name: self.rationale_text(f'Remove unused import {bound_name!r} after adopting {mixin_class.name!r} and dropping redundant overrides.')))):
            raise ValueError(f'All adopter targets already inherit {mixin_symbol!r} and have no matching members to drop')
        return all_edits
