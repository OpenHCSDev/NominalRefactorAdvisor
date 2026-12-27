from __future__ import annotations
from nominal_refactor_advisor.ast_tools import collected_family
from dataclasses import dataclass
import ast
from collections import defaultdict, deque
from collections.abc import Sequence
from nominal_refactor_advisor.ast_projection import ExpressionReference, visit_children
from nominal_refactor_advisor.ast_tools import ParsedModule
from nominal_refactor_advisor.class_index import CompactClassFamilyIndex, CompactIndexedClass
from nominal_refactor_advisor.declared_family import DeclaredFamily
from nominal_refactor_advisor.detectors._base import SingleProjectionSpecDetector, finding_spec_template
from nominal_refactor_advisor.detectors._relocation_escapes import is_test_module_path
from nominal_refactor_advisor.models import SourceLocation
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.semantic_match import is_classvar_annotation as _is_classvar_annotation
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag
import tomllib
from functools import lru_cache
from pathlib import Path

@lru_cache(maxsize=64)
def _read_non_nominal_exceptions_cached(pyproject_path: str, mtime_ns: int) -> frozenset[str]:
    del mtime_ns
    try:
        data = tomllib.loads(Path(pyproject_path).read_text(encoding='utf-8'))
    except (OSError, tomllib.TOMLDecodeError):
        return frozenset()
    raw = data.get('tool', {}).get('nra', {}).get('non_nominal_exceptions', {})
    if not isinstance(raw, dict):
        return frozenset()
    return frozenset(
        str(k).strip()
        for k, reason in raw.items()
        if isinstance(k, str) and k.strip() and isinstance(reason, str) and reason.strip()
    )

def is_non_nominal_exception_allowed(file_path: str, module_name: str, symbol: str) -> bool:
    cur = Path(file_path).resolve().parent
    while True:
        cand = cur / 'pyproject.toml'
        if cand.is_file():
            allowed = _read_non_nominal_exceptions_cached(str(cand), cand.stat().st_mtime_ns)
            colon_key = f'{module_name}:{symbol}'
            dot_key = f'{module_name}.{symbol}'
            return any(
                entry == colon_key
                or entry == dot_key
                or entry == symbol
                or entry.endswith(f'.{colon_key}')
                or entry.endswith(f'.{dot_key}')
                for entry in allowed
            )
        if cur.parent == cur:
            return False
        cur = cur.parent

def _is_pascal_case_type_name(name: str) -> bool:
    return bool(name) and name[0].isupper() and any(ch.islower() for ch in name)

_CODEC_INTERCEPTED_CONTAINER_BASES: frozenset[str] = frozenset({'Mapping', 'MutableMapping', 'dict', 'list', 'tuple', 'frozenset'})
_WIRE_REPRESENTATION_BASES: frozenset[str] = frozenset({'WireValue', 'WireForm', 'FieldRepresentation'})
_CODEC_BOUND_RECORD_BASES: frozenset[str] = frozenset({DeclaredFamily.__name__, 'ToolRequest', 'Command', 'ProducedRow', 'ServedRequest'})
_CODEC_OWNER_NAMES: frozenset[str] = frozenset({'FieldCodec'})
_CODEC_TARGET_CLASS_METHODS: frozenset[str] = frozenset({'decode', 'record_schema', 'schema_for'})
_CODEC_VALUE_METHODS: frozenset[str] = frozenset({'encode', 'project'})
_CODEC_BOUNDARY_CALLS: frozenset[str] = frozenset({'compile_decoder', 'TypedTable', 'LockedStore'})
_CODEC_KEYWORD_ARG_NAMES: frozenset[str] = frozenset({'record_type', 'record', 'model', 'schema', 'target', 'annotation'})
_CODEC_IMPORT_MARKERS: frozenset[str] = frozenset({'FieldCodec', 'compile_decoder', 'TypedTable', 'LockedStore', 'field_codec'})
_NUMBA_IMPORT_ROOTS: frozenset[str] = frozenset({'numba'})
_NUMBA_DECORATOR_NAMES: frozenset[str] = frozenset({'njit', 'jit', 'cfunc', 'vectorize', 'guvectorize'})
_EXCLUDED_RECEIVER_BASES: frozenset[str] = frozenset({'Protocol', 'TypedDict', 'BaseException', 'Exception'})
_EXCLUDED_FREE_FUNC_DECORATORS: frozenset[str] = frozenset({'overload', 'singledispatch', 'fixture', 'contextmanager', 'asynccontextmanager'})
_EXCLUDED_RECEIVER_CONTAINERS: frozenset[str] = frozenset({'Optional', 'Union', 'type', 'Sequence', 'Iterable', 'list', 'tuple', 'set', 'frozenset', 'Mapping', 'dict'})
_MUTABLE_CONTAINER_TYPES: frozenset[str] = frozenset({'dict', 'Dict', 'list', 'List', 'set', 'Set', 'MutableMapping', 'MutableSequence', 'MutableSet'})
_SKIPPED_ANNOTATION_SUBSCRIPTS: frozenset[str] = frozenset({'ClassVar', 'Literal'})
_FIRST_ARG_ANNOTATION_SUBSCRIPTS: frozenset[str] = frozenset({'Annotated'})
_MIN_NAMEDTUPLE_FIELDS = 3
_MIN_FREE_FUNCTION_RECEIVER_CLUSTER = 4
@dataclass(frozen=True)
class CodecTargetReference:
    target_name: str
    line: int
    label: str
@dataclass(frozen=True, slots=True)
class DataclassFieldTypeRef:
    class_name: str
    field_name: str
    line: int
    referenced_names: tuple[str, ...]
@dataclass(frozen=True, slots=True)
class StructuralRecordItem:
    class_name: str
    line: int
    field_count: int
@dataclass(frozen=True)
class StructuralDictRecord(StructuralRecordItem):
    is_total_false: bool
@dataclass(frozen=True)
class StructuralTupleRecord(StructuralRecordItem):
    has_mutable_field: bool
@dataclass(frozen=True)
class ReceiverFreeFuncItem:
    receiver_class: str
    func_name: str
    line: int
@dataclass(frozen=True)
class NonNominalAndCodecModuleProjection:
    file_path: str
    module_name: str
    is_test_module: bool
    uses_field_codec: bool
    uses_numba: bool
    codec_targets: tuple[CodecTargetReference, ...]
    field_type_refs: tuple[DataclassFieldTypeRef, ...]
    dict_records: tuple[StructuralDictRecord, ...]
    tuple_records: tuple[StructuralTupleRecord, ...]
    non_nominal_variants: tuple[tuple[str, int, str], ...]
    kwargs_unpacked_types: frozenset[str]
    receiver_free_funcs: tuple[ReceiverFreeFuncItem, ...]

def _leaf_name(expr: ast.expr) -> str:
    if (terminal := ExpressionReference.decoded(expr).terminal_name): return terminal
    return expr.value.strip().split('[', 1)[0].rsplit('.', 1)[-1] if isinstance(expr, ast.Constant) and isinstance(expr.value, str) else ''

def _decorator_name(expr: ast.expr) -> str: return ExpressionReference.decoded(expr).called_name

def _collect_annotation_type_names(root: ast.expr) -> tuple[str, ...]:
    names: list[str] = []
    def _visit(node: ast.AST) -> None:
        match node:
            case ast.Name(id=nid): names.append(nid)
            case ast.Attribute(attr=attr): names.append(attr)
            case ast.Subscript(value=val, slice=sl):
                if (base := _leaf_name(val)) in _SKIPPED_ANNOTATION_SUBSCRIPTS: return
                if base in _FIRST_ARG_ANNOTATION_SUBSCRIPTS: _visit(sl.elts[0] if isinstance(sl, ast.Tuple) and sl.elts else sl)
                else: _visit(val); _visit(sl)
            case ast.Constant(value=str() as raw):
                try: _visit(ast.parse(raw, mode='eval').body)
                except SyntaxError: return
            case _: visit_children(node, _visit)
    _visit(root)
    return tuple(dict.fromkeys(names))

def _class_base_names(node: ast.ClassDef) -> tuple[str, ...]: return tuple((name for base in node.bases if (name := _leaf_name(base))))

def _collect_non_nominal_and_codec(parsed_module: ParsedModule) -> NonNominalAndCodecModuleProjection:
    module = parsed_module.module
    uses_field_codec = uses_numba = False
    codec_targets: list[CodecTargetReference] = []
    field_type_refs: list[DataclassFieldTypeRef] = []
    dict_records: list[StructuralDictRecord] = []
    tuple_records: list[StructuralTupleRecord] = []
    non_nominal_variants: list[tuple[str, int, str]] = []
    kwargs_unpacked_types: set[str] = set()
    receiver_free_funcs: list[ReceiverFreeFuncItem] = []
    local_var_types: dict[str, str] = {}
    same_module_nominal_classes: set[str] = set()
    func_return_types: dict[str, str] = {}
    for stmt in module.body:
        if isinstance(stmt, ast.ClassDef):
            disc_fields = [
                ExpressionReference.decoded(it.target).identifier
                for it in stmt.body
                if isinstance(it, ast.AnnAssign)
                and (ExpressionReference.decoded(it.target).identifier in ('_variant', '_kind'))
            ]
            if disc_fields:
                cm_count = sum(
                    1 for it in stmt.body
                    if isinstance(it, ast.FunctionDef)
                    and any(_decorator_name(d) == 'classmethod' for d in it.decorator_list)
                )
                if cm_count >= 2:
                    non_nominal_variants.append((
                        stmt.name,
                        stmt.lineno,
                        f'`{parsed_module.module_name}.{stmt.name}` launders {cm_count} `@classmethod` variants through string discriminant `{disc_fields[0]}` instead of nominal subclasses or `AttributedStrEnum` members.',
                    ))
        elif isinstance(stmt, (ast.Assign, ast.AnnAssign)):
            val = stmt.value
            targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
            tname = targets[0].id if len(targets) == 1 and isinstance(targets[0], ast.Name) else ''
            if tname and isinstance(val, ast.Call):
                callee = _leaf_name(val.func) or ''
                if _is_pascal_case_type_name(tname) and (
                    callee == 'partial'
                    or callee == '_make_variant'
                    or any(kw.arg in ('_variant', '_kind') for kw in val.keywords)
                ):
                    non_nominal_variants.append((
                        tname,
                        stmt.lineno,
                        f'`{parsed_module.module_name}.{tname}` binds a non-nominal `{callee}(...)` pseudo-type alias instead of an explicit `class` or `Enum` member declaration.',
                    ))
            elif tname and tname.endswith('_SPECS') and isinstance(val, (ast.Tuple, ast.List)) and len(val.elts) >= 2:
                ctor_names = {
                    cn for el in val.elts
                    if isinstance(el, ast.Call) and (cn := (_leaf_name(el.func) or '')) and _is_pascal_case_type_name(cn)
                }
                if len(ctor_names) == 1 and all(isinstance(el, ast.Call) for el in val.elts):
                    base_cn = next(iter(ctor_names))
                    non_nominal_variants.append((
                        tname,
                        stmt.lineno,
                        f'`{parsed_module.module_name}.{tname}` flattens {len(val.elts)} `{base_cn}` variants into an anonymous spec tuple instead of nominal subclasses or `AttributedStrEnum` members.',
                    ))
    for stmt in module.body:
        if isinstance(stmt, ast.ClassDef):
            bases = _class_base_names(stmt)
            if not any((b in _EXCLUDED_RECEIVER_BASES for b in bases)): same_module_nominal_classes.add(stmt.name)
            is_dc = any((_decorator_name(d) == 'dataclass' for d in stmt.decorator_list))
            is_td, is_nt = ('TypedDict' in bases, 'NamedTuple' in bases)
            if is_dc or is_td or is_nt:
                body_fields = [(fname, item.lineno, item.annotation) for item in stmt.body if isinstance(item, ast.AnnAssign) and not _is_classvar_annotation(item.annotation) and (fname := ExpressionReference.decoded(item.target).identifier)]
                if is_dc:
                    for fname, fline, ann in body_fields:
                        if (refs := _collect_annotation_type_names(ann)): field_type_refs.append(DataclassFieldTypeRef(class_name=stmt.name, field_name=fname, line=fline, referenced_names=refs))
                if body_fields:
                    if is_td: dict_records.append(StructuralDictRecord(class_name=stmt.name, line=stmt.lineno, field_count=len(body_fields), is_total_false=any((kw.arg == 'total' and isinstance(kw.value, ast.Constant) and kw.value.value is False for kw in stmt.keywords))))
                    elif is_nt: tuple_records.append(StructuralTupleRecord(class_name=stmt.name, line=stmt.lineno, field_count=len(body_fields), has_mutable_field=any((any((n in _MUTABLE_CONTAINER_TYPES for n in _collect_annotation_type_names(ann))) for _, _, ann in body_fields))))
        elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if stmt.returns and (ret_name := _leaf_name(stmt.returns)): func_return_types[stmt.name] = ret_name
            for dec in stmt.decorator_list:
                if _decorator_name(dec) in _NUMBA_DECORATOR_NAMES: uses_numba = True
            if not stmt.name.startswith('test_') and not any((_decorator_name(d) in _EXCLUDED_FREE_FUNC_DECORATORS for d in stmt.decorator_list)) and (positional := (*stmt.args.posonlyargs, *stmt.args.args)) and (first_ann := positional[0].annotation) is not None and not (isinstance(first_ann, ast.BinOp) or (isinstance(first_ann, ast.Subscript) and _leaf_name(first_ann.value) in _EXCLUDED_RECEIVER_CONTAINERS)) and (ann_name := _leaf_name(first_ann)) in same_module_nominal_classes:
                first_arg = positional[0].arg
                if any((isinstance(n, ast.Name) and n.id == first_arg and isinstance(n.ctx, ast.Load) for s in stmt.body for n in ast.walk(s))):
                    receiver_free_funcs.append(ReceiverFreeFuncItem(receiver_class=ann_name, func_name=stmt.name, line=stmt.lineno))
    def _walk(node: ast.AST) -> None:
        nonlocal uses_field_codec, uses_numba
        match node:
            case ast.Import(names=aliases):
                for a in aliases:
                    if a.name.split('.', 1)[0] in _NUMBA_IMPORT_ROOTS: uses_numba = True
                    if any((p in _CODEC_IMPORT_MARKERS for p in a.name.split('.'))): uses_field_codec = True
                return
            case ast.ImportFrom(module=mod, names=aliases):
                mod_name = mod or ''
                if mod_name.split('.', 1)[0] in _NUMBA_IMPORT_ROOTS: uses_numba = True
                if any((p in _CODEC_IMPORT_MARKERS for p in mod_name.split('.'))): uses_field_codec = True
                for a in aliases:
                    if a.name in _CODEC_IMPORT_MARKERS: uses_field_codec = True
                    if a.name in _NUMBA_DECORATOR_NAMES: uses_numba = True
                return
            case ast.Subscript(value=val, slice=sl):
                if _leaf_name(val) == 'Unpack': kwargs_unpacked_types.update(_collect_annotation_type_names(sl))
            case ast.AnnAssign(target=target, annotation=ann):
                if (vname := ExpressionReference.decoded(target).identifier) and (aname := _leaf_name(ann)): local_var_types[vname] = aname
            case ast.FunctionDef(args=args) | ast.AsyncFunctionDef(args=args):
                for arg in (*args.posonlyargs, *args.args, *args.kwonlyargs):
                    if arg.annotation and (aname := _leaf_name(arg.annotation)): local_var_types[arg.arg] = aname
            case ast.Call(func=func, args=args, keywords=kws):
                for kw in kws:
                    if not kw.arg:
                        if isinstance(kw.value, ast.Name) and kw.value.id in local_var_types: kwargs_unpacked_types.add(local_var_types[kw.value.id])
                        elif isinstance(kw.value, ast.Call):
                            if (callee := _leaf_name(kw.value.func)) in func_return_types: kwargs_unpacked_types.add(func_return_types[callee])
                            elif callee and callee[0].isupper(): kwargs_unpacked_types.add(callee)
                codec_method = func.attr if isinstance(func, ast.Attribute) and _leaf_name(func.value) in _CODEC_OWNER_NAMES else ''
                boundary_callee = func.attr if isinstance(func, ast.Attribute) and not codec_method and func.attr in _CODEC_BOUNDARY_CALLS else func.id if isinstance(func, ast.Name) and func.id in _CODEC_BOUNDARY_CALLS else ''
                if codec_method:
                    uses_field_codec = True
                    if codec_method in _CODEC_TARGET_CLASS_METHODS and args:
                        codec_targets.extend((CodecTargetReference(tn, node.lineno, f'FieldCodec.{codec_method}') for tn in _collect_annotation_type_names(args[0])))
                    elif codec_method in _CODEC_VALUE_METHODS and args:
                        a0 = args[0]
                        val_type = (cn if (cn := _leaf_name(a0.func)) and cn[0].isupper() else '') if isinstance(a0, ast.Call) else local_var_types.get(a0.id, '') if isinstance(a0, ast.Name) else ''
                        if val_type: codec_targets.append(CodecTargetReference(val_type, node.lineno, f'FieldCodec.{codec_method}'))
                elif boundary_callee:
                    uses_field_codec = True
                    arg_idx = 0 if boundary_callee == 'compile_decoder' else 1
                    if len(args) > arg_idx: codec_targets.extend((CodecTargetReference(tn, node.lineno, boundary_callee) for tn in _collect_annotation_type_names(args[arg_idx])))
                    for kw in kws:
                        if kw.arg in _CODEC_KEYWORD_ARG_NAMES: codec_targets.extend((CodecTargetReference(tn, node.lineno, boundary_callee) for tn in _collect_annotation_type_names(kw.value)))
        visit_children(node, _walk)
    _walk(module)
    return NonNominalAndCodecModuleProjection(file_path=parsed_module.file_path, module_name=parsed_module.module_name, is_test_module=is_test_module_path(parsed_module.file_path), uses_field_codec=uses_field_codec, uses_numba=uses_numba, codec_targets=tuple(codec_targets), field_type_refs=tuple(field_type_refs), dict_records=tuple(dict_records), tuple_records=tuple(tuple_records), non_nominal_variants=tuple(non_nominal_variants), kwargs_unpacked_types=frozenset(kwargs_unpacked_types), receiver_free_funcs=tuple(receiver_free_funcs))

def _non_nominal_and_codec_module_family_collect(parsed_module: ParsedModule) -> list[NonNominalAndCodecModuleProjection]:
    return [_collect_non_nominal_and_codec(parsed_module)]
NonNominalAndCodecModuleFamily = collected_family('NonNominalAndCodecModuleFamily', _non_nominal_and_codec_module_family_collect, item_type=NonNominalAndCodecModuleProjection)

def _class_ancestor_simple_names(class_index: CompactClassFamilyIndex, symbol: str, indexed: CompactIndexedClass) -> frozenset[str]:
    names = set(indexed.declared_base_names) | {br.source_parts[-1] for br in indexed.base_references if br.source_parts}
    for anc_sym in class_index.ancestor_symbols(symbol):
        names.add(anc_sym.rsplit('.', 1)[-1])
        if (anc_cls := class_index.class_for(anc_sym)) is not None:
            names.add(anc_cls.simple_name); names.update(anc_cls.declared_base_names); names.update((ab.source_parts[-1] for ab in anc_cls.base_references if ab.source_parts))
    return frozenset(names)


class MappingDataclassCodecLandmineDetector(SingleProjectionSpecDetector[NonNominalAndCodecModuleProjection]):
    primary_projection_family = NonNominalAndCodecModuleFamily
    detector_id = 'mapping_dataclass_codec_landmine'
    finding_spec = finding_spec_template(PatternId.MAPPING_DATACLASS_CODEC_LANDMINE, 'Container-inheriting `@dataclass` is silently intercepted by `FieldCodec` (IDEN-2 / BOUND-1)', "A `@dataclass` inheriting a codec-intercepted container (`Mapping`, `MutableMapping`, `dict`, `list`, `tuple`, `frozenset`) without declaring `WireValue`/`FieldRepresentation` is matched by `FieldCodec`'s container `ValueDecoder` ahead of dataclass decoding, so round-tripping silently decodes it back as a plain `dict`/`list`/`tuple`.", 'separate the read-only container view from the serialized `@dataclass` record, or implement `WireValue` (`to_wire`/`from_wire`) on the container dataclass', 'container-inheriting `@dataclass` participating in `FieldCodec` / `TypedTable` / `LockedStore` serialization', (CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.FAIL_LOUD_CONTRACTS, CapabilityTag.MRO_ORDERING), (ObservationTag.CLASS_FAMILY,))
    def _match_specs(self, class_index: CompactClassFamilyIndex, projections: Sequence[NonNominalAndCodecModuleProjection], in_scope_paths: frozenset[str]) -> list[tuple[str, tuple[SourceLocation, ...]]]:
        if not any((p.uses_field_codec for p in projections)): return []
        vulnerable_by_name: dict[str, list[tuple[CompactIndexedClass, str]]] = defaultdict(list)
        codec_root_witness: dict[str, SourceLocation] = {}
        for symbol, indexed in sorted(class_index.classes_by_symbol.items()):
            if is_test_module_path(indexed.file_path): continue
            if (ancestors := _class_ancestor_simple_names(class_index, symbol, indexed)) & _CODEC_BOUND_RECORD_BASES:
                codec_root_witness.setdefault(indexed.simple_name, SourceLocation(indexed.file_path, indexed.line, indexed.qualname))
            if indexed.dataclass_declaration.fields and (intercepted := sorted(ancestors & _CODEC_INTERCEPTED_CONTAINER_BASES)) and not (ancestors & _WIRE_REPRESENTATION_BASES) and not ({'to_wire', 'from_wire'} <= frozenset(indexed.method_names)):
                vulnerable_by_name[indexed.simple_name].append((indexed, intercepted[0]))
        if not vulnerable_by_name: return []
        field_edges: dict[str, list[tuple[str, SourceLocation]]] = defaultdict(list)
        for proj in projections:
            if proj.is_test_module: continue
            for tref in proj.codec_targets: codec_root_witness.setdefault(tref.target_name, SourceLocation(proj.file_path, tref.line, f'{tref.label}({tref.target_name})'))
            for fref in proj.field_type_refs:
                loc = SourceLocation(proj.file_path, fref.line, f'{fref.class_name}.{fref.field_name}')
                for rn in fref.referenced_names: field_edges[fref.class_name].append((rn, loc))
        reached_witness = dict(codec_root_witness)
        queue: deque[str] = deque(codec_root_witness)
        while queue:
            for child_name, edge_loc in field_edges.get(queue.popleft(), ()):
                if child_name not in reached_witness: reached_witness[child_name] = edge_loc; queue.append(child_name)
        matches: list[tuple[str, tuple[SourceLocation, ...]]] = []
        for cls_name, entries in sorted(vulnerable_by_name.items()):
            if (witness := reached_witness.get(cls_name)) is not None:
                for indexed, container_base in entries:
                    if in_scope_paths and indexed.file_path not in in_scope_paths and witness.file_path not in in_scope_paths: continue
                    primary = SourceLocation(indexed.file_path, indexed.line, indexed.qualname)
                    matches.append((f"`{indexed.qualname}` is a `@dataclass` inheriting `{container_base}` without `WireValue`/`FieldRepresentation` while participating in `FieldCodec` serialization via `{witness.symbol}` (`FieldCodec` matches `{container_base}`'s container decoder ahead of dataclass decoding and silently decodes it back as a plain container); split the container view from the serialized record or inherit `WireValue`.", (primary,) if witness == primary else (primary, witness)))
        return matches

class NonNominalRecordDeclarationDetector(SingleProjectionSpecDetector[NonNominalAndCodecModuleProjection]):
    primary_projection_family = NonNominalAndCodecModuleFamily
    detector_id = 'non_nominal_record_declaration'
    finding_spec = finding_spec_template(PatternId.NON_NOMINAL_RECORD_DECLARATION, 'Non-nominal structural record (`TypedDict` / `NamedTuple`) excluded from nominal MRO', "Internal `TypedDict` declarations (outside PEP 692 `Unpack` / `**kwargs` typing) and non-Numba `NamedTuple` domain records cannot inherit shared concrete bases or compose capabilities through Python's C3 MRO; promote them to `@dataclass(frozen=True, slots=True)` so NRA's inheritance graph can factor shared structure.", 'a nominal `@dataclass(frozen=True, slots=True)` participating in the class hierarchy', 'internal `TypedDict` or non-Numba `NamedTuple` structural record declaration', (CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.TYPE_LINEAGE), (ObservationTag.INTERFACE_IDENTITY,))

    def _match_specs(self, class_index: CompactClassFamilyIndex, projections: Sequence[NonNominalAndCodecModuleProjection], in_scope_paths: frozenset[str]) -> list[tuple[str, tuple[SourceLocation, ...]]]:
        del class_index
        all_kwargs_unpacked = {t for p in projections for t in p.kwargs_unpacked_types}
        matches: list[tuple[str, tuple[SourceLocation, ...]]] = []
        for proj in sorted(projections, key=lambda item: item.file_path):
            if proj.is_test_module or (in_scope_paths and proj.file_path not in in_scope_paths):
                continue
            for td in proj.dict_records:
                if is_non_nominal_exception_allowed(proj.file_path, proj.module_name, td.class_name):
                    continue
                if td.class_name not in all_kwargs_unpacked and not (td.is_total_false and td.field_count < 2):
                    matches.append((
                        f'`{proj.module_name}.{td.class_name}` declares a `{td.field_count}`-field `TypedDict` not used for `Unpack[...]` kwargs typing; replace with a nominal `@dataclass` + `FieldCodec` at wire boundaries.',
                        (SourceLocation(proj.file_path, td.line, td.class_name),),
                    ))
            if not proj.uses_numba:
                for nt in proj.tuple_records:
                    if is_non_nominal_exception_allowed(proj.file_path, proj.module_name, nt.class_name):
                        continue
                    matches.append((
                        f'`{proj.module_name}.{nt.class_name}` declares a `{nt.field_count}`-field `NamedTuple` positional tuple record; replace with a nominal `@dataclass(frozen=True, slots=True)` so positional field indexing cannot silently permute.',
                        (SourceLocation(proj.file_path, nt.line, nt.class_name),),
                    ))
            for sym, line, msg in proj.non_nominal_variants:
                if is_non_nominal_exception_allowed(proj.file_path, proj.module_name, sym):
                    continue
                matches.append((msg, (SourceLocation(proj.file_path, line, sym),)))
        return matches

class FreeFunctionReceiverClusterDetector(SingleProjectionSpecDetector[NonNominalAndCodecModuleProjection]):
    primary_projection_family = NonNominalAndCodecModuleFamily
    detector_id = 'free_function_receiver_cluster'
    finding_spec = finding_spec_template(PatternId.FREE_FUNCTION_RECEIVER_CLUSTER, 'Same-module free-function cluster slices behaviour off a nominal receiver class', "Four or more top-level functions in the same module take the same module-declared nominal class as parameter 1 and read it, keeping cohesive behaviour outside that class's MRO where subclasses cannot override or inherit it (Paper1 Thm 4.6).", 'methods declared directly on the owning class in the same module', 'cluster of >= 4 top-level functions sharing a same-module nominal receiver parameter', (CapabilityTag.TYPE_LINEAGE, CapabilityTag.NOMINAL_IDENTITY), (ObservationTag.INTERFACE_IDENTITY,))
    def _match_specs(self, class_index: CompactClassFamilyIndex, projections: Sequence[NonNominalAndCodecModuleProjection], in_scope_paths: frozenset[str]) -> list[tuple[str, tuple[SourceLocation, ...]]]:
        matches: list[tuple[str, tuple[SourceLocation, ...]]] = []
        for proj in sorted(projections, key=lambda item: item.file_path):
            if proj.is_test_module or (in_scope_paths and proj.file_path not in in_scope_paths): continue
            by_receiver: dict[str, list[ReceiverFreeFuncItem]] = defaultdict(list)
            for item in proj.receiver_free_funcs: by_receiver[item.receiver_class].append(item)
            for receiver_cls, funcs in sorted(by_receiver.items()):
                if len(funcs) < _MIN_FREE_FUNCTION_RECEIVER_CLUSTER: continue
                extra = f' (+{len(funcs) - 5} more)' if len(funcs) > 5 else ''
                matches.append((f"`{proj.module_name}` defines {len(funcs)} top-level functions taking same-module `{receiver_cls}` as parameter 1 ({', '.join((f'`{f.func_name}`' for f in funcs[:5]))}{extra}); moving them onto `{receiver_cls}` is guaranteed acyclic and brings them into `{receiver_cls}`'s MRO for inheritance/override factoring (Paper1 Thm 4.6).", tuple((SourceLocation(proj.file_path, f.line, f'{proj.module_name}.{f.func_name}') for f in funcs[:6]))))
        return matches
__all__ = ('FreeFunctionReceiverClusterDetector', 'MappingDataclassCodecLandmineDetector', 'NonNominalAndCodecModuleFamily', 'NonNominalAndCodecModuleProjection', 'NonNominalRecordDeclarationDetector')
