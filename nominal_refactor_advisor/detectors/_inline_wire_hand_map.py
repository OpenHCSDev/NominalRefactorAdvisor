from __future__ import annotations
import ast
from collections import Counter
from collections.abc import Iterator, Sequence
from nominal_refactor_advisor.ast_projection import ExpressionReference
from nominal_refactor_advisor.ast_tools import ParsedModule, walk_function_body_nodes
from nominal_refactor_advisor.detectors._restated_facts import RestatedFact, SingleFamilyRestatedFactDetector
from nominal_refactor_advisor.observation_shapes import RestatingSite
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.relocation_escape_observations import FunctionNode, qualified
from nominal_refactor_advisor.restated_fact_observations import RestatingSiteFamily, RestatingSiteModule
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag
_DECODER_NAMES = frozenset({'from_wire', 'from_wire_row', 'from_dict', 'from_mapping', 'from_json', 'from_row', 'from_payload', 'decode', '_decode', 'parse', 'load', 'deserialize'})
_DECODER_PREFIXES = ('from_wire', 'from_dict', 'from_mapping', 'from_row', 'from_payload', 'decode_')
_SENTINEL_NAMES = frozenset({'_MISSING_KEY', '_require_mapping_key'})
_MIN_RAW_MAPPING_KEYS = 2

def _fast_expr_source(node: ast.expr) -> str:
    if isinstance(node, ast.Name): return node.id
    if isinstance(node, ast.Attribute):
        parts = [node.attr]
        cur = node.value
        while isinstance(cur, ast.Attribute):
            parts.append(cur.attr)
            cur = cur.value
        if isinstance(cur, ast.Name): return '.'.join(reversed((*parts, cur.id)))
    return ast.unparse(node)

def _iter_scoped_functions(node: ast.AST, prefix: str) -> Iterator[tuple[str, FunctionNode]]:
    for ch in ast.iter_child_nodes(node):
        if isinstance(ch, ast.ClassDef): yield from _iter_scoped_functions(ch, f'{prefix}.{ch.name}' if prefix else ch.name)
        elif isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef)):
            sym = qualified(prefix, ch.name)
            yield (sym, ch)
            yield from _iter_scoped_functions(ch, sym)
        elif isinstance(ch, ast.stmt) or isinstance(ch, (ast.ExceptHandler, ast.match_case)): yield from _iter_scoped_functions(ch, prefix)

class InlineWireHandMapSiteFamily(RestatingSiteFamily[RestatingSiteModule]):
    focused_report_local_only = True
    @classmethod
    def sites(cls, parsed_module: ParsedModule) -> Iterator[RestatingSite]:
        for fn_sym, fn in _iter_scoped_functions(parsed_module.module, parsed_module.module_name):
            if fn.name in _DECODER_NAMES or fn.name.startswith(_DECODER_PREFIXES): continue
            assigned: list[tuple[ast.stmt, str, ast.Call]] = []
            attr_ids: dict[str, set[int]] = {}
            load_ids: dict[str, set[int]] = {}
            for node in walk_function_body_nodes(fn.body):
                match node:
                    case ast.Assign(targets=[ast.Name(id=vn)], value=ast.Call() as c) | ast.AnnAssign(target=ast.Name(id=vn), value=ast.Call() as c): assigned.append((node, vn, c))
                    case ast.Attribute(value=ast.Name(id=vn) as v): attr_ids.setdefault(vn, set()).add(id(v))
                    case ast.Name(id=vn, ctx=ast.Load()): load_ids.setdefault(vn, set()).add(id(node))
            for stmt, vname, call in assigned:
                if call.args or not call.keywords or not (leaf := ExpressionReference.decoded(call.func).terminal_name) or not ((st := leaf.lstrip('_')) and st[0].isupper()): continue
                counts: Counter[str] = Counter()
                uses_sentinel = False
                for kw in call.keywords:
                    src, kw_sent = ('', False)
                    match kw.value:
                        case ast.Subscript(value=val, slice=ast.Constant(value=str())): src = _fast_expr_source(val)
                        case ast.Call(func=ast.Attribute(value=val, attr='get'), args=[ast.Constant(value=str()), *_]): src = _fast_expr_source(val)
                        case ast.Call(func=ast.Name(id='_require_mapping_key') | ast.Attribute(attr='_require_mapping_key'), args=[arg0, ast.Constant(value=str()), *_]): src, kw_sent = (_fast_expr_source(arg0), True)
                    if kw_sent or any((isinstance(ch, ast.Name) and ch.id in _SENTINEL_NAMES for ch in ast.walk(kw.value))): uses_sentinel = True
                    if src: counts[src] += 1
                max_keys = max(counts.values(), default=0)
                if uses_sentinel and max_keys >= 1:
                    yield cls.site(parsed_module, stmt, f'{fn_sym}.{vname}', f'{fn_sym}:{stmt.lineno}', (leaf, vname, str(max_keys), 'missing-key-sentinel'))
                elif max_keys >= _MIN_RAW_MAPPING_KEYS and (aids := attr_ids.get(vname)) and load_ids.get(vname, set()) <= aids:
                    yield cls.site(parsed_module, stmt, f'{fn_sym}.{vname}', f'{fn_sym}:{stmt.lineno}', (leaf, vname, str(max_keys), 'local-unpack'))

class InlineWireHandMapDetector(SingleFamilyRestatedFactDetector):
    module_projection_family = InlineWireHandMapSiteFamily
    restated = RestatedFact(fact="The consumer hand-constructs a local wire record from raw mapping `.get(...)`/`['key']` reads (or `_MISSING_KEY`/`_require_mapping_key`) only to unpack its fields immediately, duplicating the record's boundary schema outside its decoder.", owner='The owner is the wire record class itself (`.from_wire(...)` / `.from_mapping(...)` / `FieldCodec.decode(...)`), which should decode once at the ingestion boundary.', factoring='Move raw mapping extraction into a single `@classmethod` decoder (`from_mapping` / `from_wire`) or `FieldCodec.decode` on the record class and call it once at the boundary instead of hand-mapping keys inline.')
    finding_spec = restated.spec(PatternId.INLINE_WIRE_HAND_MAP, 'Inline raw-mapping hand-map bypasses boundary decoder', 'single boundary decoder (`.from_mapping` / `.from_wire` / `FieldCodec.decode`) on the record class', "a non-decoder function constructing a CamelCase record from raw mapping `.get(...)`/`['key']` reads with `_MISSING_KEY`/`_require_mapping_key` or >= 2 keys solely to unpack its attributes locally", (CapabilityTag.AUTHORITATIVE_MAPPING, CapabilityTag.PROVENANCE), (ObservationTag.BUILDER_CALL, ObservationTag.KEYWORD_MAPPING))
    def describe(self, sites: Sequence[RestatingSite], context: None) -> str:
        cname, vname, kcnt, kind = sites[0].detail
        return f'`{vname} = {cname}(...)` inline-maps {kcnt} raw key(s) ({kind}) outside a boundary decoder.'

__all__ = ('InlineWireHandMapDetector', 'InlineWireHandMapSiteFamily')
