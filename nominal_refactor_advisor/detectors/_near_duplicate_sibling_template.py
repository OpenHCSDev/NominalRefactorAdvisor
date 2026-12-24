from __future__ import annotations
import ast
import copy
import re
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from nominal_refactor_advisor.ast_projection import visit_children
from nominal_refactor_advisor.ast_tools import AstFreeCollectedFamily, CollectedFamilyCacheContext, ParsedModule, ParsedModuleSet, collect_family_items, is_docstring_statement, statements_without_docstring
from nominal_refactor_advisor.class_index import CompactClassFamilyIndex, CompactModuleClassProjectionFamily
from nominal_refactor_advisor.detectors._base import CompactClassIndexMultiProjectionDetector, CompactProjectionGroups, DetectorConfig, finding_spec_template
from nominal_refactor_advisor.detectors._relocation_escapes import is_test_module_path
from nominal_refactor_advisor.models import RefactorFinding, SourceLocation
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag
from nominal_refactor_advisor.value_graph import FastSlottedState
_CLAUSE_SPLIT_RE = re.compile('[\\n;}]+')
_WHITESPACE_RE = re.compile('\\s+')
_SELECTOR_ID_RE = re.compile('#[A-Za-z_][A-Za-z0-9_-]*')
_UNIT_DIM_RE = re.compile('\\b\\d+(?:\\.\\d+)?(?:px|em|rem|pt|vh|vw|%)\\b')
_SELF_ATTR_RE = re.compile('\\bself\\.[A-Za-z_][A-Za-z0-9_]*')
_WORD_TOKEN_RE = re.compile('[A-Za-z_][A-Za-z0-9_-]*')
_MIN_TEMPLATE_RAW_LEN = 120
_MIN_CLAUSE_LEN = 14
_MIN_TEMPLATE_CLAUSES = 4
_MIN_SHARED_CLAUSES = 4
_STRONG_SHARED_CLAUSES = 5
_MIN_TEMPLATE_CONTAINMENT = 0.5
_MAX_CLAUSE_DOC_FREQ = 24
_MIN_SIBLING_BODY_LINES = 6
_MIN_SIBLING_BODY_JACCARD = 0.72
_MAX_SIBLING_PAIR_SCAN = 200

@dataclass(frozen=True, slots=True)
class TemplateBlockRecord(FastSlottedState):
    location: SourceLocation
    clauses: tuple[str, ...]
    def shares_structure_with(self, other: TemplateBlockRecord) -> bool:
        if not self.clauses or not other.clauses: return False
        ls, rs = (frozenset(self.clauses), frozenset(other.clauses))
        return (sc := len(ls & rs)) >= _MIN_SHARED_CLAUSES and (sc / min(len(ls), len(rs)) >= _MIN_TEMPLATE_CONTAINMENT or sc >= _STRONG_SHARED_CLAUSES)

@dataclass(frozen=True, slots=True)
class SiblingMethodBodyRecord(FastSlottedState):
    location: SourceLocation
    normalized_lines: tuple[str, ...]
    @property
    def owner_and_method(self) -> tuple[str, str]:
        owner, _, method = self.location.symbol.rpartition('.')
        return (owner, method)

@dataclass(frozen=True, slots=True)
class NearDuplicateTemplateModuleProjection(FastSlottedState):
    file_path: str
    module_name: str
    template_blocks: tuple[TemplateBlockRecord, ...]
    sibling_methods: tuple[SiblingMethodBodyRecord, ...]

def _normalize_template_clauses(raw_template: str) -> tuple[str, ...]:
    if len(raw_template) < _MIN_TEMPLATE_RAW_LEN: return ()
    clauses: list[str] = []
    seen: set[str] = set()
    for part in _CLAUSE_SPLIT_RE.split(raw_template):
        if len((cleaned := _WHITESPACE_RE.sub(' ', part).strip())) < _MIN_CLAUSE_LEN: continue
        norm = _UNIT_DIM_RE.sub('N', _SELECTOR_ID_RE.sub('#ID', cleaned))
        if len(_WORD_TOKEN_RE.findall(norm)) >= 2 and norm not in seen:
            seen.add(norm)
            clauses.append(norm)
    return tuple(clauses)

def _meets_line_bound(stmts: Sequence[ast.stmt], limit: int) -> bool:
    count = 0
    stack: list[ast.stmt] = list(reversed(stmts))
    while stack and count < limit:
        node = stack.pop()
        match node:
            case ast.FunctionDef() | ast.AsyncFunctionDef() | ast.ClassDef(): return True
            case ast.If() | ast.For() | ast.AsyncFor() | ast.While():
                count += 1 + (1 if node.orelse else 0)
                stack.extend(reversed(node.orelse))
                stack.extend(reversed(node.body))
            case ast.With() | ast.AsyncWith():
                count += 1
                stack.extend(reversed(node.body))
            case ast.Try() | ast.TryStar():
                count += 1 + len(node.handlers) + (1 if node.orelse else 0) + (1 if node.finalbody else 0)
                for block in (node.finalbody, node.orelse, *(h.body for h in reversed(node.handlers)), node.body): stack.extend(reversed(block))
            case ast.Match():
                count += 1 + len(node.cases)
                for case in reversed(node.cases): stack.extend(reversed(case.body))
            case _: count += 1
    return count >= limit

_NON_LOCAL_BINDINGS = frozenset({'self', 'cls', '_'})

def _alpha_rename_body_stmts(stmts: Sequence[ast.stmt]) -> tuple[ast.stmt, ...]:
    local_map: dict[str, str] = {}
    def _bind(target: ast.AST) -> None:
        match target:
            case ast.Name(id=nm) if nm not in _NON_LOCAL_BINDINGS and nm not in local_map:
                local_map[nm] = f'_l{len(local_map)}'
            case ast.Tuple(elts=elts) | ast.List(elts=elts):
                for elt in elts: _bind(elt)
            case ast.Starred(value=val): _bind(val)
    for stmt in stmts:
        for node in ast.walk(stmt):
            match node:
                case ast.Assign(targets=targets):
                    for t in targets: _bind(t)
                case ast.AnnAssign(target=t) | ast.AugAssign(target=t) | ast.NamedExpr(target=t):
                    _bind(t)
                case ast.For(target=t) | ast.AsyncFor(target=t):
                    _bind(t)
                case ast.With(items=items) | ast.AsyncWith(items=items):
                    for item in items:
                        if item.optional_vars is not None: _bind(item.optional_vars)
                case ast.ExceptHandler(name=nm) if nm and nm not in _NON_LOCAL_BINDINGS and nm not in local_map:
                    local_map[nm] = f'_l{len(local_map)}'
    if not local_map:
        return tuple(stmts)
    cloned = tuple(copy.deepcopy(stmt) for stmt in stmts)
    for stmt in cloned:
        for node in ast.walk(stmt):
            if isinstance(node, ast.Name) and (rep := local_map.get(node.id)) is not None:
                node.id = rep
            elif isinstance(node, ast.ExceptHandler) and node.name and (rep := local_map.get(node.name)) is not None:
                node.name = rep
    return cloned

def _normalize_body_lines(stmts: Sequence[ast.stmt]) -> tuple[str, ...]:
    if not _meets_line_bound((eff := statements_without_docstring(stmts)), _MIN_SIBLING_BODY_LINES): return ()
    renamed = _alpha_rename_body_stmts(eff)
    return tuple(dict.fromkeys((
        _UNIT_DIM_RE.sub('N', _SELECTOR_ID_RE.sub('#ID', _SELF_ATTR_RE.sub('self._ATTR', cleaned)))
        for stmt in renamed
        for raw in ast.unparse(stmt).splitlines()
        if len((cleaned := _WHITESPACE_RE.sub(' ', raw).strip())) >= 10
    )))

def _render_template(node: ast.AST) -> str:
    match node:
        case ast.Constant(value=str() as text): return text
        case ast.FormattedValue(): return '<_>'
        case ast.JoinedStr(values=vals): return ''.join((_render_template(v) for v in vals))
    return ''

class NearDuplicateTemplateModuleFamily(AstFreeCollectedFamily[NearDuplicateTemplateModuleProjection]):
    item_type = NearDuplicateTemplateModuleProjection
    @classmethod
    def collect(cls, parsed_module: ParsedModule) -> list[NearDuplicateTemplateModuleProjection]:
        if is_test_module_path(parsed_module.file_path): return []
        class_stack: list[str] = []
        func_stack: list[str] = []
        docstring_ids: set[int] = set()
        template_blocks: list[TemplateBlockRecord] = []
        sibling_methods: list[SiblingMethodBodyRecord] = []
        def _cur_sym() -> str: return f"{parsed_module.module_name}.{'.'.join((*class_stack, *func_stack))}" if (class_stack or func_stack) else parsed_module.module_name
        def _mark_doc(body: Sequence[ast.stmt]) -> None:
            if body and is_docstring_statement(body[0]): docstring_ids.add(id(body[0]))
        def _record_tpl(node: ast.expr, rendered: str) -> None:
            if len((clauses := _normalize_template_clauses(rendered))) >= _MIN_TEMPLATE_CLAUSES:
                template_blocks.append(TemplateBlockRecord(SourceLocation(parsed_module.file_path, node.lineno, _cur_sym()), clauses))
        def _visit(node: ast.AST) -> None:
            match node:
                case ast.Module():
                    _mark_doc(node.body)
                    visit_children(node, _visit)
                case ast.ClassDef():
                    _mark_doc(node.body)
                    class_stack.append(node.name)
                    visit_children(node, _visit)
                    class_stack.pop()
                case ast.FunctionDef() | ast.AsyncFunctionDef():
                    _mark_doc(node.body)
                    if class_stack and not func_stack and not (node.name.startswith('__') and node.name.endswith('__')) and len((norm_lines := _normalize_body_lines(node.body))) >= _MIN_SIBLING_BODY_LINES:
                        sibling_methods.append(SiblingMethodBodyRecord(SourceLocation(parsed_module.file_path, node.lineno, f"{parsed_module.module_name}.{'.'.join(class_stack)}.{node.name}"), norm_lines))
                    func_stack.append(node.name)
                    visit_children(node, _visit)
                    func_stack.pop()
                case ast.Expr():
                    if id(node) not in docstring_ids: visit_children(node, _visit)
                case ast.JoinedStr():
                    if func_stack: _record_tpl(node, _render_template(node))
                case ast.Constant(value=str() as text):
                    if func_stack and len(text) >= _MIN_TEMPLATE_RAW_LEN: _record_tpl(node, text)
                case _: visit_children(node, _visit)
        _visit(parsed_module.module)
        return [] if not template_blocks and not sibling_methods else [NearDuplicateTemplateModuleProjection(parsed_module.file_path, parsed_module.module_name, tuple(template_blocks), tuple(sibling_methods))]

class NearDuplicateTemplateBlockDetector(CompactClassIndexMultiProjectionDetector):
    detector_id = 'near_duplicate_template_block'
    module_projection_families = (NearDuplicateTemplateModuleFamily, CompactModuleClassProjectionFamily)
    finding_spec = finding_spec_template(PatternId.NEAR_DUPLICATE_TEMPLATE_BLOCK, 'Near-duplicate multi-clause template string or sibling method body', 'A method repeats a multi-clause template string (such as QSS/CSS/HTML/SQL f-strings varying only selector IDs, interpolation names, or dimensions) or a near-verbatim sibling method body already written in another class (IMPL-12). Factor one parameterized helper/hook on the shared owner or base class.', 'extract one parameterized template helper or hoisted base hook and call it from every copy', 'two methods sharing >= 4 normalized structural template clauses (>= 50% containment) or two concrete sibling methods under a shared base with >= 72% normalized body overlap', (CapabilityTag.SHARED_ALGORITHM_AUTHORITY, CapabilityTag.TYPE_LINEAGE), (ObservationTag.CLASS_FAMILY,))
    def _build_all(self, class_index: CompactClassFamilyIndex, projections: Sequence[NearDuplicateTemplateModuleProjection], in_scope_paths: frozenset[str]) -> list[RefactorFinding]:
        sorted_projs = sorted(projections, key=lambda item: item.file_path)
        all_blocks = tuple((b for p in sorted_projs for b in p.template_blocks))
        all_methods = tuple((m for p in sorted_projs for m in p.sibling_methods))
        block_sets = [frozenset(b.clauses) for b in all_blocks]
        clause_to_indices: dict[str, list[int]] = defaultdict(list)
        for idx, cset in enumerate(block_sets):
            for clause in cset: clause_to_indices[clause].append(idx)
        matches: list[tuple[str, tuple[SourceLocation, ...]]] = []
        flagged: set[tuple[str, str]] = set()
        for idx, block in enumerate(all_blocks):
            if (in_scope_paths and block.location.file_path not in in_scope_paths) or (okey := (block.location.file_path, block.location.symbol)) in flagged: continue
            cand_hits: dict[int, int] = defaultdict(int)
            for clause in block_sets[idx]:
                if len((posting := clause_to_indices[clause])) <= _MAX_CLAUSE_DOC_FREQ:
                    for oi in posting:
                        if oi != idx: cand_hits[oi] += 1
            peers = [(sc, cont, oi, tuple(sorted(shared))) for oi, raw in cand_hits.items() if raw >= _MIN_SHARED_CLAUSES and all_blocks[oi].location.symbol != block.location.symbol and (sc := len((shared := block_sets[idx] & block_sets[oi]))) >= _MIN_SHARED_CLAUSES and ((cont := sc / min(len(block_sets[idx]), len(block_sets[oi]))) >= _MIN_TEMPLATE_CONTAINMENT or sc >= _STRONG_SHARED_CLAUSES)]
            if not peers: continue
            peers.sort(key=lambda item: (-item[0], -item[1], all_blocks[item[2]].location.symbol))
            top_sc, top_cont, top_oi, shared_clauses = peers[0]
            if len((sample := '; '.join(shared_clauses[:2]))) > 110: sample = sample[:107] + '...'
            peer_names = ', '.join((f'`{all_blocks[pi].location.symbol}`' for _, _, pi, _ in peers[:3]))
            matches.append((f'`{block.location.symbol}` duplicates a multi-clause template block with {peer_names} ({top_sc} shared structural clause(s), {top_cont:.0%} overlap; e.g. `{sample}`): hoist one parameterized template helper onto the shared owner/renderer and call it everywhere.', (block.location, all_blocks[top_oi].location)))
            flagged.add(okey)
        by_base_and_name: dict[tuple[str, str], list[SiblingMethodBodyRecord]] = defaultdict(list)
        for rec in all_methods:
            cls_sym, mname = rec.owner_and_method
            for anc_sym in (cls_sym, *class_index.ancestor_symbols(cls_sym)):
                if anc_sym in class_index.classes_by_symbol: by_base_and_name[anc_sym, mname].append(rec)
        for (base_sym, mname), recs in sorted(by_base_and_name.items(), key=lambda item: (len(item[1]), item[0])):
            if not 2 <= len(recs) <= _MAX_SIBLING_PAIR_SCAN or (in_scope_paths and not any((r.location.file_path in in_scope_paths for r in recs))): continue
            base_cls = class_index.classes_by_symbol.get(base_sym)
            base_label = base_cls.simple_name if base_cls else base_sym.rsplit('.', 1)[-1]
            line_sets = [frozenset(r.normalized_lines) for r in recs]
            line_lens = [len(s) for s in line_sets]
            for idx, rec in enumerate(recs):
                if (in_scope_paths and rec.location.file_path not in in_scope_paths) or (mkey := (rec.location.file_path, rec.location.symbol)) in flagged or not (rec_len := line_lens[idx]): continue
                rec_owner = rec.owner_and_method[0]
                peer_scores = [(jac, other) for oi, other in enumerate(recs) if oi != idx and other.owner_and_method[0] != rec_owner and (olen := line_lens[oi]) and min(rec_len, olen) >= _MIN_SIBLING_BODY_JACCARD * max(rec_len, olen) and (ulen := len(line_sets[idx] | line_sets[oi])) and (jac := len(line_sets[idx] & line_sets[oi]) / ulen) >= _MIN_SIBLING_BODY_JACCARD]
                if not peer_scores: continue
                best_jac, best_peer = min(peer_scores, key=lambda item: (-item[0], item[1].location.symbol))
                matches.append((f'`{rec.location.symbol}` duplicates sibling method `{best_peer.location.symbol}` under `{base_label}` ({best_jac:.0%} normalized body overlap across {len(rec.normalized_lines)} line(s)): hoist `{mname}` onto `{base_label}` and parameterize only the per-subclass difference.', (rec.location, best_peer.location)))
                flagged.add(mkey)
        return [self.build_finding(summary, evidence) for summary, evidence in matches]
    def _findings_from_compact_projection_groups_context(self, projections_by_family: CompactProjectionGroups, context: object | None, config: DetectorConfig) -> list[RefactorFinding]:
        return self._build_all(CompactClassFamilyIndex.require(context), NearDuplicateTemplateModuleFamily.modules_in(projections_by_family), frozenset())
    @classmethod
    def focused_prewarm_plan(cls, modules: ParsedModuleSet, includes_path: Callable[[Path], bool]) -> tuple[ParsedModuleSet, tuple[type[NearDuplicateTemplateModuleFamily], ...]] | None:
        return (ParsedModuleSet.of(in_scope), (NearDuplicateTemplateModuleFamily,)) if (in_scope := tuple((m for m in modules.modules if includes_path(m.path) and not is_test_module_path(m.file_path)))) else None
    def detect_focused_report_scope(self, modules: ParsedModuleSet, config: DetectorConfig, includes_path: Callable[[Path], bool]) -> list[RefactorFinding]:
        if not (in_scope_mods := tuple((m for m in modules.modules if includes_path(m.path) and not is_test_module_path(m.file_path)))): return []
        in_scope_paths = frozenset((m.file_path for m in in_scope_mods))
        CollectedFamilyCacheContext.preload_family_batches(in_scope_mods, NearDuplicateTemplateModuleFamily)
        in_scope_projs = tuple((p for m in in_scope_mods for p in collect_family_items(m, NearDuplicateTemplateModuleFamily)))
        has_blocks = any((p.template_blocks for p in in_scope_projs))
        in_scope_methods = tuple((meth for p in in_scope_projs for meth in p.sibling_methods))
        if not has_blocks and not in_scope_methods: return []
        class_index = CompactClassFamilyIndex.from_modules(modules.modules)
        needed_peer_paths: set[str] = {m.file_path for m in modules.modules if has_blocks and m.file_path not in in_scope_paths and not is_test_module_path(m.file_path) and len(m.source) >= _MIN_TEMPLATE_RAW_LEN and ('"' in m.source or "'" in m.source)}
        if in_scope_methods:
            wanted_by_anc: dict[str, set[str]] = defaultdict(set)
            for rec in in_scope_methods:
                owner_sym, mname = rec.owner_and_method
                for anc in (owner_sym, *class_index.ancestor_symbols(owner_sym)):
                    if anc in class_index.classes_by_symbol: wanted_by_anc[anc].add(mname)
            classes = class_index.classes_by_symbol
            visited = set(in_scope_paths) | needed_peer_paths
            for anc, wanted in wanted_by_anc.items():
                for peer_sym in (anc, *class_index.descendant_symbols(anc)):
                    if (dcls := classes.get(peer_sym)) is not None and (pp := dcls.file_path) not in visited and not is_test_module_path(pp) and not wanted.isdisjoint(dcls.method_names):
                        needed_peer_paths.add(pp)
                        visited.add(pp)
        if (peer_mods := tuple((m for m in modules.modules if m.file_path in needed_peer_paths))):
            CollectedFamilyCacheContext.preload_family_batches(peer_mods, NearDuplicateTemplateModuleFamily)
            all_projs = (*in_scope_projs, *(p for m in peer_mods for p in collect_family_items(m, NearDuplicateTemplateModuleFamily)))
        else: all_projs = in_scope_projs
        return self._build_all(class_index, all_projs, in_scope_paths)
