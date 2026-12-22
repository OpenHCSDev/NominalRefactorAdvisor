from __future__ import annotations
import ast
import re
from collections import defaultdict
from collections.abc import Sequence
from nominal_refactor_advisor.ast_projection import ExpressionReference, visit_children
from nominal_refactor_advisor.ast_tools import AstFreeCollectedFamily, ParsedModule
from nominal_refactor_advisor.class_families.declarative import declare_member, declare_record
from nominal_refactor_advisor.class_index import CompactClassFamilyIndex
from nominal_refactor_advisor.detectors._base import SingleProjectionSpecDetector, finding_spec_template
from nominal_refactor_advisor.detectors._dispatch_tables import _caught_exception_names
from nominal_refactor_advisor.detectors._relocation_escapes import is_test_module_path
from nominal_refactor_advisor.models import SourceLocation
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.registration_facets import _string_constant
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag
from nominal_refactor_advisor.value_graph import FastSlottedState
_CAMEL_BOUNDARY_RE = re.compile('(?<!^)(?=[A-Z])')
_SCHEMA_KEY_RE = re.compile('^[A-Za-z_][A-Za-z0-9_.-]*$')
_DICT_READ_METHODS = frozenset({'get', 'pop'})
_DICT_WRITE_METHODS = frozenset({'setdefault', 'update'})
_IMPORT_ERROR_NAMES = frozenset({'ImportError', 'ModuleNotFoundError'})
_NON_WRITER_BUILTINS = frozenset({'getattr'})
_STUB_SKIP_FILENAMES = frozenset({'__init__.py', '__main__.py'})
_MIN_KEY_LENGTH = 2

def _root_package(module_name: str) -> str: return module_name.partition('.')[0]

def _extract_str_key(node: ast.AST) -> str:
    return '' if (text := _string_constant(node)) is None or len(text) < _MIN_KEY_LENGTH or not _SCHEMA_KEY_RE.fullmatch(text) or (text.startswith('__') and text.endswith('__')) or text.isupper() else text

def _bare_identifier(node: ast.AST) -> str: return ExpressionReference.decoded(node).identifier or ''

DictKeyReadGroupRecord = declare_record('DictKeyReadGroupRecord', [('location', 'SourceLocation'), ('var_name', 'str'), ('keys', 'tuple[tuple[str, int], ...]')], _bases=(FastSlottedState,), slots=True)
VariantBranchGroupRecord = declare_record('VariantBranchGroupRecord', [('location', 'SourceLocation'), ('subject_text', 'str'), ('literals', 'tuple[tuple[str, int], ...]')], _bases=(FastSlottedState,), slots=True)
ImportFallbackRecord = declare_record('ImportFallbackRecord', [('location', 'SourceLocation'), ('primary_module', 'str'), ('fallback_module', 'str'), ('imported_names', 'tuple[str, ...]')], _bases=(FastSlottedState,), slots=True)
ChainedFallbackLookupRecord = declare_record('ChainedFallbackLookupRecord', [('location', 'SourceLocation'), ('shim_kind', 'str'), ('receiver_text', 'str'), ('primary_key', 'str'), ('fallback_key', 'str')], _bases=(FastSlottedState,), slots=True)
UnionIsInstanceRecord = declare_record('UnionIsInstanceRecord', [('location', 'SourceLocation'), ('class_names', 'tuple[str, ...]')], _bases=(FastSlottedState,), slots=True)
ReexportStubRecord = declare_record('ReexportStubRecord', [('location', 'SourceLocation'), ('module_name', 'str'), ('target_modules', 'tuple[str, ...]'), ('exported_count', 'int')], _bases=(FastSlottedState,), slots=True)
LegacyCompatModuleProjection = declare_record('LegacyCompatModuleProjection', [('file_path', 'str'), ('module_name', 'str'), ('is_test', 'bool'), ('written_dict_keys', 'frozenset[str]'), ('written_variant_values', 'frozenset[str]'), ('dict_read_groups', 'tuple[DictKeyReadGroupRecord, ...]'), ('variant_branch_groups', 'tuple[VariantBranchGroupRecord, ...]'), ('import_fallbacks', 'tuple[ImportFallbackRecord, ...]'), ('chained_lookups', 'tuple[ChainedFallbackLookupRecord, ...]'), ('union_isinstance_checks', 'tuple[UnionIsInstanceRecord, ...]'), ('produced_type_names', 'frozenset[str]'), ('imported_modules', 'frozenset[str]'), ('reexport_stub', 'ReexportStubRecord | None')], _bases=(FastSlottedState,), slots=True)

def _decode_dict_get(node: ast.AST) -> tuple[str, str, ast.expr | None] | None:
    if not isinstance(node, ast.Call) or not (1 <= len(node.args) <= 2): return None
    ref = ExpressionReference.decoded(node.func)
    if not ref.attribute_chain or ref.terminal_name != 'get' or not (recv := ref.attribute_chain[:-1]) or not (key := _extract_str_key(node.args[0])): return None
    return ('.'.join(recv), key, node.args[1] if len(node.args) == 2 else None)

def _decode_getattr_default(node: ast.AST) -> tuple[str, str, ast.expr] | None:
    if not isinstance(node, ast.Call) or _bare_identifier(node.func) != 'getattr' or len(node.args) != 3 or not (attr := _extract_str_key(node.args[1])): return None
    return (ast.unparse(node.args[0]), attr, node.args[2])

def _union_type_names(root: ast.AST) -> tuple[list[str], bool]:
    names: list[str] = []
    saw_union = False
    def _visit(node: ast.AST) -> None:
        nonlocal saw_union
        match node:
            case ast.Tuple(elts=elts):
                if len(elts) >= 2: saw_union = True
                for e in elts: _visit(e)
            case ast.BinOp(op=ast.BitOr(), left=l, right=r):
                saw_union = True; _visit(l); _visit(r)
            case ast.Name(id=nid) if nid and nid[0].isupper(): names.append(nid)
            case ast.Attribute(attr=attr) if attr and attr[0].isupper(): names.append(attr)
            case _: visit_children(node, _visit)
    _visit(root)
    return (names, saw_union)

def _string_collection_values(node: ast.AST) -> list[str]:
    if isinstance(node, (ast.Set, ast.Tuple, ast.List)): return [text for elt in node.elts if (text := _extract_str_key(elt))]
    if isinstance(node, ast.Call) and _bare_identifier(node.func) in ('frozenset', 'set', 'tuple') and len(node.args) == 1: return _string_collection_values(node.args[0])
    return []

def _collect_imports(current_module: str, nodes: Sequence[ast.AST]) -> tuple[list[str], list[str]]:
    modules: list[str] = []
    names: list[str] = []
    for node in nodes:
        if isinstance(node, ast.ImportFrom):
            base = node.module or ''
            if node.level == 0: mod = base
            else:
                parts = current_module.split('.')
                prefix = '.'.join(parts[:max(0, len(parts) - node.level)])
                mod = f'{prefix}.{base}' if prefix and base else prefix or base
            if mod: modules.append(mod)
            names.extend((a.asname or a.name for a in node.names))
        elif isinstance(node, ast.Import):
            for a in node.names: modules.append(a.name); names.append(a.asname or a.name)
    return (modules, names)

def _match_case_strings(pat: ast.pattern) -> list[str]:
    match pat:
        case ast.MatchValue(value=val): return [t] if (t := _extract_str_key(val)) else []
        case ast.MatchOr(patterns=pats): return [t for p in pats for t in _match_case_strings(p)]
        case ast.MatchAs(pattern=inner) if inner is not None: return _match_case_strings(inner)
        case _: return []

def _detect_reexport_stub(parsed_module: ParsedModule) -> ReexportStubRecord | None:
    if is_test_module_path(parsed_module.file_path) or parsed_module.path.name in _STUB_SKIP_FILENAMES or not parsed_module.module.body: return None
    target_modules: list[str] = []
    exported_count = 0
    for stmt in parsed_module.module.body:
        if isinstance(stmt, ast.Expr) and _string_constant(stmt.value) is not None: continue
        if isinstance(stmt, ast.ImportFrom):
            if stmt.module == '__future__': continue
            mods, nms = _collect_imports(parsed_module.module_name, (stmt,))
            target_modules.extend(mods); exported_count += len(nms)
        elif isinstance(stmt, ast.Import):
            mods, nms = _collect_imports(parsed_module.module_name, (stmt,))
            target_modules.extend(mods); exported_count += len(nms)
        elif isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            if (tname := _bare_identifier(stmt.targets[0])) == '__all__': continue
            if tname and _bare_identifier(stmt.value): exported_count += 1; continue
            return None
        else: return None
    return None if not target_modules else ReexportStubRecord(location=SourceLocation(parsed_module.file_path, 1, parsed_module.module_name), module_name=parsed_module.module_name, target_modules=tuple(dict.fromkeys(target_modules)), exported_count=exported_count)

def _collect_legacy_compat(parsed_module: ParsedModule) -> LegacyCompatModuleProjection:
    is_test = is_test_module_path(parsed_module.file_path)
    class_stack: list[str] = []
    func_stack: list[tuple[str, dict[str, dict[str, int]], dict[str, dict[str, int]]]] = []
    written_dict_keys: set[str] = set()
    written_variant_values: set[str] = set()
    produced_type_names: set[str] = set()
    imported_modules: set[str] = set()
    dict_read_groups: list[DictKeyReadGroupRecord] = []
    variant_branch_groups: list[VariantBranchGroupRecord] = []
    import_fallbacks: list[ImportFallbackRecord] = []
    chained_lookups: list[ChainedFallbackLookupRecord] = []
    union_isinstance_checks: list[UnionIsInstanceRecord] = []
    in_compare_depth = 0
    def _current_symbol() -> str: return func_stack[-1][0] if func_stack else f"{parsed_module.module_name}.{'.'.join(class_stack)}" if class_stack else parsed_module.module_name
    def _record_chained(lineno: int, shim_kind: str, primary: tuple[str, str, ast.expr | None], fallback: tuple[str, str, ast.expr | None]) -> None:
        if primary[0] == fallback[0] and primary[1] != fallback[1]:
            chained_lookups.append(ChainedFallbackLookupRecord(location=SourceLocation(parsed_module.file_path, lineno, _current_symbol()), shim_kind=shim_kind, receiver_text=primary[0], primary_key=primary[1], fallback_key=fallback[1]))
    def _visit(node: ast.AST) -> None:
        nonlocal in_compare_depth
        match node:
            case ast.ImportFrom() | ast.Import():
                mods, _ = _collect_imports(parsed_module.module_name, (node,))
                imported_modules.update(mods)
            case ast.Try():
                if not is_test:
                    try_mods, try_names = _collect_imports(parsed_module.module_name, node.body)
                    if try_mods:
                        for h in node.handlers:
                            if h.type and any((n in _IMPORT_ERROR_NAMES for n in _caught_exception_names(h.type))):
                                fb_mods, _ = _collect_imports(parsed_module.module_name, h.body)
                                if fb_mods and try_mods[0] != fb_mods[0]:
                                    import_fallbacks.append(ImportFallbackRecord(location=SourceLocation(parsed_module.file_path, node.lineno, _current_symbol()), primary_module=try_mods[0], fallback_module=fb_mods[0], imported_names=tuple(dict.fromkeys(try_names))))
                visit_children(node, _visit)
            case ast.ClassDef():
                class_stack.append(node.name)
                for stmt in node.body:
                    fname = _bare_identifier(stmt.target) if isinstance(stmt, ast.AnnAssign) else _bare_identifier(stmt.targets[0]) if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 else ''
                    if fname: written_dict_keys.add(fname)
                written_variant_values.update((val for kw in node.keywords if kw.arg == 'declared_name' and (val := _extract_str_key(kw.value))))
                visit_children(node, _visit)
                class_stack.pop()
            case ast.Dict():
                for k, v in zip(node.keys, node.values, strict=True):
                    if k and (kt := _extract_str_key(k)): written_dict_keys.add(kt)
                    if (vt := _extract_str_key(v)):
                        written_variant_values.add(vt)
                        if k and _string_constant(k) == 'wire_name': written_dict_keys.add(vt)
                visit_children(node, _visit)
            case ast.Assign():
                for t in node.targets:
                    if isinstance(t, ast.Subscript) and _bare_identifier(t.value) and (k := _extract_str_key(t.slice)): written_dict_keys.add(k)
                if (vt := _extract_str_key(node.value)): written_variant_values.add(vt)
                visit_children(node, _visit)
            case ast.AnnAssign() | ast.Return():
                if node.value and (vt := _extract_str_key(node.value)): written_variant_values.add(vt)
                visit_children(node, _visit)
            case ast.Subscript():
                if not is_test:
                    if ExpressionReference.decoded(node.value).terminal_name == 'Literal':
                        if len((vals := _string_collection_values(node.slice))) >= 2:
                            variant_branch_groups.append(VariantBranchGroupRecord(location=SourceLocation(parsed_module.file_path, node.lineno, _current_symbol()), subject_text='Literal[...]', literals=tuple(((lit, node.lineno) for lit in dict.fromkeys(vals)))))
                    elif func_stack and isinstance(node.ctx, ast.Load) and (vn := _bare_identifier(node.value)) and (k := _extract_str_key(node.slice)):
                        func_stack[-1][1][vn].setdefault(k, node.lineno)
                visit_children(node, _visit)
            case ast.BoolOp():
                if not is_test and func_stack and isinstance(node.op, ast.Or) and len(node.values) >= 2 and (fg := _decode_dict_get(node.values[0])) and (sg := _decode_dict_get(node.values[1])):
                    _record_chained(node.lineno, 'chained_dict_get_or', fg, sg)
                visit_children(node, _visit)
            case ast.Compare():
                if not is_test and func_stack and len(node.ops) == 1:
                    _, dreads, vbranches = func_stack[-1]
                    op = node.ops[0]
                    is_in, is_eq = (isinstance(op, (ast.In, ast.NotIn)), isinstance(op, (ast.Eq, ast.NotEq)))
                    llit, rlit = (_extract_str_key(node.left), _extract_str_key(node.comparators[0]))
                    if is_in and llit:
                        if (vn := _bare_identifier(node.comparators[0])): dreads[vn].setdefault(llit, node.lineno)
                    elif is_eq:
                        if rlit and not llit: vbranches[ast.unparse(node.left)].setdefault(rlit, node.lineno)
                        elif llit and not rlit: vbranches[ast.unparse(node.comparators[0])].setdefault(llit, node.lineno)
                    elif is_in and not llit and (vals := _string_collection_values(node.comparators[0])):
                        subj = ast.unparse(node.left)
                        for lit in vals: vbranches[subj].setdefault(lit, node.lineno)
                in_compare_depth += 1; visit_children(node, _visit); in_compare_depth -= 1
            case ast.Match():
                if not is_test and func_stack:
                    vbranches = func_stack[-1][2]
                    subj = ast.unparse(node.subject)
                    for case in node.cases:
                        cline = case.body[0].lineno if case.body else node.lineno
                        for lit in _match_case_strings(case.pattern): vbranches[subj].setdefault(lit, cline)
                visit_children(node, _visit)
            case ast.Call():
                func_name = _bare_identifier(node.func)
                ref = ExpressionReference.decoded(node.func)
                if not is_test and func_stack:
                    sym, dreads, _ = func_stack[-1]
                    if ref.attribute_chain and ref.terminal_name in _DICT_READ_METHODS and node.args and len(ref.attribute_chain) == 2 and (k := _extract_str_key(node.args[0])): dreads[ref.attribute_chain[0]].setdefault(k, node.lineno)
                    if (og := _decode_dict_get(node)) and og[2] is not None and (ig := _decode_dict_get(og[2])): _record_chained(node.lineno, 'chained_dict_get', og, ig)
                    if (oga := _decode_getattr_default(node)) and (iga := _decode_getattr_default(oga[2])): _record_chained(node.lineno, 'chained_getattr', oga, iga)
                    if func_name == 'isinstance' and len(node.args) == 2:
                        unames, saw_u = _union_type_names(node.args[1])
                        if saw_u and len((uniq := tuple(dict.fromkeys(unames)))) >= 2: union_isinstance_checks.append(UnionIsInstanceRecord(location=SourceLocation(parsed_module.file_path, node.lineno, sym), class_names=uniq))
                if func_name and func_name[0].isupper(): produced_type_names.add(func_name)
                elif ref.attribute_chain:
                    if (fseg := ref.attribute_chain[0]) and fseg[0].isupper(): produced_type_names.add(fseg)
                    if (lseg := (ref.terminal_name or '')) and lseg[0].isupper(): produced_type_names.add(lseg)
                    if lseg in _DICT_WRITE_METHODS and node.args and (kt := _extract_str_key(node.args[0])): written_dict_keys.add(kt)
                if func_name not in ('isinstance', 'issubclass'):
                    for arg in node.args:
                        if (an := _bare_identifier(arg)) and an[0].isupper(): produced_type_names.add(an)
                        elif (at := ExpressionReference.decoded(arg).terminal_name) and at[0].isupper(): produced_type_names.add(at)
                if in_compare_depth == 0:
                    for kw in node.keywords:
                        if kw.arg: written_dict_keys.add(kw.arg)
                        if (vt := _extract_str_key(kw.value)): written_variant_values.add(vt)
                    if func_name not in _NON_WRITER_BUILTINS and (ref.terminal_name or '') not in _DICT_READ_METHODS:
                        written_variant_values.update((vt for arg in node.args if (vt := _extract_str_key(arg))))
                visit_children(node, _visit)
            case ast.FunctionDef() | ast.AsyncFunctionDef():
                sym = f"{parsed_module.module_name}.{('.'.join((*class_stack, node.name)) if class_stack else node.name)}"
                dreads: dict[str, dict[str, int]] = defaultdict(dict)
                vbranches: dict[str, dict[str, int]] = defaultdict(dict)
                func_stack.append((sym, dreads, vbranches))
                visit_children(node, _visit)
                func_stack.pop()
                if not is_test:
                    for vn, km in sorted(dreads.items()):
                        if len(km) >= 2:
                            ordered = tuple(sorted(km.items(), key=lambda i: i[1]))
                            dict_read_groups.append(DictKeyReadGroupRecord(location=SourceLocation(parsed_module.file_path, ordered[0][1], sym), var_name=vn, keys=ordered))
                    for subj, lm in sorted(vbranches.items()):
                        if len(lm) >= 2:
                            ordered = tuple(sorted(lm.items(), key=lambda i: i[1]))
                            variant_branch_groups.append(VariantBranchGroupRecord(location=SourceLocation(parsed_module.file_path, ordered[0][1], sym), subject_text=subj, literals=ordered))
            case _: visit_children(node, _visit)
    _visit(parsed_module.module)
    return LegacyCompatModuleProjection(file_path=parsed_module.file_path, module_name=parsed_module.module_name, is_test=is_test, written_dict_keys=frozenset(written_dict_keys), written_variant_values=frozenset(written_variant_values), dict_read_groups=tuple(dict_read_groups), variant_branch_groups=tuple(variant_branch_groups), import_fallbacks=tuple(import_fallbacks), chained_lookups=tuple(chained_lookups), union_isinstance_checks=tuple(union_isinstance_checks), produced_type_names=frozenset(produced_type_names), imported_modules=frozenset(imported_modules), reexport_stub=_detect_reexport_stub(parsed_module))

class LegacyCompatModuleFamily(AstFreeCollectedFamily[LegacyCompatModuleProjection]):
    item_type = LegacyCompatModuleProjection
    @classmethod
    def collect(cls, parsed_module: ParsedModule) -> list[LegacyCompatModuleProjection]: return [_collect_legacy_compat(parsed_module)]

_LegacyCompatDetector = declare_member('_LegacyCompatDetector', (SingleProjectionSpecDetector[LegacyCompatModuleProjection],), primary_projection_family=LegacyCompatModuleFamily)
def _in_scope(file_path: str, in_scope_paths: frozenset[str]) -> bool: return not in_scope_paths or file_path in in_scope_paths
def _has_peer_proof(written_peers: Sequence[str], test_only: Sequence[str]) -> bool: return len(written_peers) >= 2 or (len(written_peers) >= 1 and bool(test_only))

class ReaderWithoutWriterDetector(_LegacyCompatDetector):
    detector_id = 'reader_without_writer'
    finding_spec = finding_spec_template(PatternId.READER_WITHOUT_WRITER, 'Reader or variant branch handles a key/tag with zero production writers', 'A parser, loader, `Literal[...]` declaration, or dispatch branch on a first-party record reads a dict key or variant literal that has zero production writers across the repository (and `--with` sibling repos), while sibling keys/variants on the same subject ARE written in production. That branch is a dead legacy/compatibility path (TIME-1, TIME-2).', 'delete the unwritten compatibility key/variant branch and its test-only fixtures', 'a dict variable reading >= 2 schema keys or a subject/Literal comparing >= 2 variant literals where sibling peers have production writers (or unwritten values are written in tests only) and the flagged key/variant has zero production writers', (CapabilityTag.PROVENANCE, CapabilityTag.CLOSED_FAMILY_DISPATCH), (ObservationTag.BRANCH_DISPATCH, ObservationTag.LITERAL_BRANCH_DISPATCH))
    def _match_specs(self, class_index: CompactClassFamilyIndex, projections: Sequence[LegacyCompatModuleProjection], in_scope_paths: frozenset[str]) -> list[tuple[str, tuple[SourceLocation, ...]]]:
        prod_written_keys: set[str] = set(); test_written_keys: set[str] = set(); prod_written_vals: set[str] = set(); test_written_vals: set[str] = set()
        for proj in projections:
            (test_written_keys if proj.is_test else prod_written_keys).update(proj.written_dict_keys)
            (test_written_vals if proj.is_test else prod_written_vals).update(proj.written_variant_values)
        derived_names: set[str] = set()
        for cls in class_index.classes_by_symbol.values():
            if is_test_module_path(cls.file_path): continue
            snake = _CAMEL_BOUNDARY_RE.sub('_', cls.simple_name).lower()
            derived_names.add(snake); derived_names.add(cls.simple_name)
            if len((parts := snake.split('_'))) >= 2: derived_names.add('_'.join(parts[:-1]))
        all_prod_keys = prod_written_keys | derived_names
        all_prod_vals = prod_written_vals | prod_written_keys | derived_names
        matches: list[tuple[str, tuple[SourceLocation, ...]]] = []
        for proj in sorted(projections, key=lambda item: item.file_path):
            if proj.is_test or not _in_scope(proj.file_path, in_scope_paths): continue
            for group in proj.dict_read_groups:
                written_peers = [k for k, _ in group.keys if k in all_prod_keys]
                if not (unwritten := [(k, ln) for k, ln in group.keys if k not in all_prod_keys]) or not _has_peer_proof(written_peers, (test_only := [k for k, _ in unwritten if k in test_written_keys])): continue
                test_note = f" (written in tests only: {', '.join((f'`{k}`' for k in test_only[:3]))})" if test_only else ''
                matches.append((f"`{group.location.symbol}` reads dict key(s) {', '.join((f'`{k}`' for k, _ in unwritten[:4]))} on `{group.var_name}` with 0 production writers across scanned repos (peer keys {', '.join((f'`{k}`' for k in written_peers[:3]))} are produced in prod){test_note}; delete the dead legacy reader branch.", tuple((SourceLocation(proj.file_path, ln, group.location.symbol) for _, ln in unwritten[:6]))))
            for vgroup in proj.variant_branch_groups:
                written_peers = [v for v, _ in vgroup.literals if v in all_prod_vals]
                if not (unwritten := [(v, ln) for v, ln in vgroup.literals if v not in all_prod_vals]) or not _has_peer_proof(written_peers, (test_only := [v for v, _ in unwritten if v in test_written_vals])): continue
                test_note = f" (seen in tests only: {', '.join((f'`{v!r}`' for v in test_only[:3]))})" if test_only else ''
                matches.append((f"`{vgroup.location.symbol}` handles `{vgroup.subject_text}` variant(s) {', '.join((f'`{v!r}`' for v, _ in unwritten[:4]))} with 0 production writers across scanned repos (peer variants {', '.join((f'`{v!r}`' for v in written_peers[:3]))} are produced in prod){test_note}; remove the dead compat branch.", tuple((SourceLocation(proj.file_path, ln, vgroup.location.symbol) for _, ln in unwritten[:6]))))
        return matches

class FirstPartyDefensiveShimDetector(_LegacyCompatDetector):
    detector_id = 'first_party_defensive_shim'
    finding_spec = finding_spec_template(PatternId.FIRST_PARTY_DEFENSIVE_SHIM, 'First-party defensive compatibility shim keeps leftover migration glue alive', 'Defensive compatibility glue against your own repository or `--with` sibling packages — `try: from pkg.new ... except ImportError: from pkg.old ...`, chained `getattr`/`dict.get` key fallbacks, `isinstance(x, New | Old)` where `Old` has zero production producers, or pure re-export stub modules — preserves dead migration paths (TIME-1, TIME-2, TIME-3).', 'migrate remaining callers and delete the compatibility shim', 'a first-party ImportError fallback, chained getattr/dict.get fallback across two distinct keys, isinstance union containing an unproduced concrete class, or a pure first-party re-export stub module', (CapabilityTag.PROVENANCE, CapabilityTag.NOMINAL_IDENTITY), (ObservationTag.BRANCH_DISPATCH, ObservationTag.CLASS_FAMILY))
    def _match_specs(self, class_index: CompactClassFamilyIndex, projections: Sequence[LegacyCompatModuleProjection], in_scope_paths: frozenset[str]) -> list[tuple[str, tuple[SourceLocation, ...]]]:
        first_party_pkgs = frozenset((_root_package(p.module_name) for p in projections if not p.is_test and p.module_name))
        prod_produced_types: set[str] = set(); test_produced_types: set[str] = set()
        prod_importers_by_mod: dict[str, set[str]] = defaultdict(set)
        for proj in projections:
            if proj.is_test: test_produced_types.update(proj.produced_type_names)
            else:
                prod_produced_types.update(proj.produced_type_names)
                for imp in proj.imported_modules: prod_importers_by_mod[imp].add(proj.module_name)
        concrete_by_name: dict[str, list[str]] = defaultdict(list)
        concrete_subclasses_by_name: dict[str, int] = defaultdict(int)
        for sym, cls in class_index.classes_by_symbol.items():
            if is_test_module_path(cls.file_path) or cls.is_abstract: continue
            concrete_by_name[cls.simple_name].append(sym)
            for anc_sym in class_index.ancestor_symbols(sym):
                if (anc := class_index.classes_by_symbol.get(anc_sym)): concrete_subclasses_by_name[anc.simple_name] += 1
        matches: list[tuple[str, tuple[SourceLocation, ...]]] = []
        for proj in sorted(projections, key=lambda item: item.file_path):
            if proj.is_test or not _in_scope(proj.file_path, in_scope_paths): continue
            for fb in proj.import_fallbacks:
                if _root_package(fb.primary_module) in first_party_pkgs and _root_package(fb.fallback_module) in first_party_pkgs:
                    matches.append((f'First-party ImportError fallback in `{proj.module_name}` tries `{fb.primary_module}` then falls back to `{fb.fallback_module}`; import directly from the one canonical module and delete the shim.', (fb.location,)))
            for lk in proj.chained_lookups:
                matches.append((f'`{lk.location.symbol}` chains fallback lookup ({lk.shim_kind}) on `{lk.receiver_text}` from `{lk.primary_key}` to `{lk.fallback_key}`; migrate producers to one canonical field/key and delete the fallback.', (lk.location,)))
            for check in proj.union_isinstance_checks:
                if len((known := [n for n in check.class_names if n in concrete_by_name])) < 2: continue
                live = [n for n in known if n in prod_produced_types or concrete_subclasses_by_name.get(n, 0) > 0]
                dead = [n for n in known if n not in prod_produced_types and concrete_subclasses_by_name.get(n, 0) == 0]
                if not live or not dead: continue
                test_note = f" (instantiated in tests only: {', '.join((f'`{n}`' for n in dead if n in test_produced_types))})" if any((n in test_produced_types for n in dead)) else ''
                matches.append((f"`{check.location.symbol}` checks `isinstance` union including unproduced type(s) {', '.join((f'`{n}`' for n in dead))} beside live {', '.join((f'`{n}`' for n in live))} (0 production constructors/subclasses across scanned repos){test_note}; remove the dead compatibility type.", (check.location,)))
            if (stub := proj.reexport_stub) and all((_root_package(t) in first_party_pkgs for t in stub.target_modules)):
                importers = sorted((imp for imp in prod_importers_by_mod.get(stub.module_name, ()) if imp != stub.module_name))
                action = '0 live production importers — delete the stub module directly.' if not importers else f"{len(importers)} production importer(s) ({', '.join((f'`{imp}`' for imp in importers[:3]))}) — migrate callers to the canonical module and delete the stub."
                matches.append((f"`{stub.module_name}` is a pure first-party re-export stub aliasing {stub.exported_count} symbol(s) from {', '.join((f'`{t}`' for t in stub.target_modules[:3]))}; {action}", (stub.location,)))
        return matches
