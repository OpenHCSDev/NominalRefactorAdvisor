from __future__ import annotations
import ast
import re
from collections import defaultdict
from collections.abc import Callable, Iterator, Sequence
from nominal_refactor_advisor.ast_projection import ExpressionReference, visit_children
from nominal_refactor_advisor.ast_tools import AstFreeCollectedFamily, ParsedModule, ParsedModuleSet
from nominal_refactor_advisor.class_families.declarative import declare_member, declare_record
from nominal_refactor_advisor.class_index import CompactClassFamilyIndex
from nominal_refactor_advisor.class_overlap import ClassOverlapVerdicts
from nominal_refactor_advisor.detectors._base import CandidateFindingRenderer, CompactClassRepositoryCandidateDetector, CompactClassRepositoryContext, DetectorConfig, SingleProjectionSpecDetector, finding_spec_template, path_outside_scope as _path_outside_scope
from nominal_refactor_advisor.detectors._class_overlap import _focused_header_overlap_state
from nominal_refactor_advisor.detectors._relocation_escapes import is_test_module_path
from nominal_refactor_advisor.detectors._restated_facts import RestatedFact, SingleFamilyRestatedFactDetector, _listed
from nominal_refactor_advisor.models import RefactorFinding, SiblingOverrideMetrics, SourceLocation
from nominal_refactor_advisor.needed_input import NeededInput
from nominal_refactor_advisor.observation_shapes import RestatingSite
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.refactors.collapse_mixin import _base_simple_name, _declares_open_extension_attr
from nominal_refactor_advisor.refactors.collapse_protocol import CollapseProtocolOperation, _AllExportFinder, _AnyReferenceFinder, _ContractBodyInspector, _StructuralSatisfierIndex, _is_protocol_class, _is_thin_module_boilerplate, _minimal_inheritance_roots, _mro_member_sets_for_class, _structural_satisfiers, evaluate_collapse_protocol_finding
from nominal_refactor_advisor.refactors.false_distinctions import ClassTargetFindingRecipeSynthesizer
from nominal_refactor_advisor.refactors.finding_recipes import FindingRecipeSynthesizer, PrimaryEvidenceActionKeysMixin
from nominal_refactor_advisor.refactors.prefixed_capability_class import PrefixedCapabilityClassCandidate, PrefixedCapabilityClassFindingRecipeSynthesizer, prefixed_capability_candidates
from nominal_refactor_advisor.refactors.sibling_overrides import SiblingOverrideCandidate, SiblingOverrideFindingRecipeSynthesizer, focused_sibling_override_candidates, sibling_override_candidates
from nominal_refactor_advisor.registration_facets import _string_constant
from nominal_refactor_advisor.relocation_observations import scoped_definitions
from nominal_refactor_advisor.restated_fact_observations import RestatingSiteFamily
from nominal_refactor_advisor.semantic_match import as_ast
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag
from nominal_refactor_advisor.value_graph import FastSlottedState
from pathlib import Path
from collections.abc import Iterator, Sequence
from nominal_refactor_advisor.ast_field_decoders import exception_types
from nominal_refactor_advisor.ast_tools import ParsedModule
from nominal_refactor_advisor.codemod_runtime import FindingRecipeEvaluation, RefactorRecipe
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.detectors._restated_facts import RestatedFact, SingleFamilyRestatedFactDetector
from nominal_refactor_advisor.foreign_family import FunctionDefinition
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.refactor_concepts import NominalBoundaryConcept
from nominal_refactor_advisor.refactors.dead_except_family_lookup import CatchRaisedFamilyErrorOperation
from nominal_refactor_advisor.refactors.finding_recipes import FindingRecipeSynthesizer, PrimaryEvidenceLineActionKeysMixin
from nominal_refactor_advisor.semantic_match import is_ast

_MIN_HANDLER_TABLE_ENTRIES = 3
_SAFE_CATCH_NAMES = frozenset({'ValueError', 'UnknownFamilyMember', 'Exception', 'BaseException'})
def _unwrap_dict(expr: ast.expr) -> ast.Dict | None:
    while isinstance(expr, ast.Call) and ExpressionReference.decoded(expr.func).terminal_name == 'MappingProxyType' and len(expr.args) == 1: expr = expr.args[0]
    return expr if isinstance(expr, ast.Dict) else None
def _is_handler_value(expr: ast.expr, local_funcs: frozenset[str]) -> bool:
    if isinstance(expr, ast.Lambda): return True
    name = expr.id if isinstance(expr, ast.Name) else expr.attr if isinstance(expr, ast.Attribute) else ''
    return bool(name) and (name in local_funcs or (bool((s := name.lstrip('_'))) and s[0].islower() and not name.isupper()))
def _table_lookup_name(expr: ast.expr, table_names: frozenset[str]) -> str | None:
    if isinstance(expr, ast.Call):
        chain = ExpressionReference.decoded(expr.func).attribute_chain
        return chain[-2] if chain and len(chain) >= 2 and chain[-1] == 'get' and chain[-2] in table_names else None
    if isinstance(expr, ast.Subscript):
        term = ExpressionReference.decoded(expr.value).terminal_name
        return term if term in table_names else None
    return None
def _dispatched_tables_in_body(body: Sequence[ast.stmt], table_names: frozenset[str]) -> frozenset[str]:
    bound_vars: dict[str, set[str]] = {name: set() for name in table_names}
    called_names: set[str] = set()
    dispatched: set[str] = set()
    for stmt in body:
        for node in ast.walk(stmt):
            match node:
                case ast.Assign(targets=targets, value=val):
                    if (tbl := _table_lookup_name(val, table_names)) is not None:
                        for t in targets:
                            if (tname := ExpressionReference.decoded(t).identifier) is not None: bound_vars[tbl].add(tname)
                case ast.AnnAssign(target=target, value=val) if val is not None:
                    if (tname := ExpressionReference.decoded(target).identifier) is not None and (tbl := _table_lookup_name(val, table_names)) is not None: bound_vars[tbl].add(tname)
                case ast.NamedExpr(target=target, value=val):
                    if (tbl := _table_lookup_name(val, table_names)) is not None: bound_vars[tbl].add(target.id)
                case ast.Call(func=func):
                    if (tbl := _table_lookup_name(func, table_names)) is not None: dispatched.add(tbl)
                    if (callee := ExpressionReference.decoded(func).identifier) is not None: called_names.add(callee)
    return frozenset(dispatched | {tbl for tbl, bvars in bound_vars.items() if bvars & called_names})
def _collect_handler_tables_in_scope(body: Sequence[ast.stmt], *, owner_symbol: str, local_funcs: frozenset[str]) -> list[tuple[str, int, str, tuple[str, ...], int]]:
    candidates: list[tuple[str, int, str, tuple[str, ...], int]] = []
    for stmt in body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and (name := ExpressionReference.decoded(stmt.targets[0]).identifier) is not None: val_expr: ast.expr | None = stmt.value
        elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None and (name := ExpressionReference.decoded(stmt.target).identifier) is not None: val_expr = stmt.value
        else: continue
        if (dict_node := _unwrap_dict(val_expr)) is None or len(dict_node.keys) < _MIN_HANDLER_TABLE_ENTRIES: continue
        keys: list[str] = []
        valid = True
        for k, v in zip(dict_node.keys, dict_node.values, strict=True):
            label = k.value if isinstance(k, ast.Constant) and isinstance(k.value, str) else ('.'.join(chain) if isinstance(k, ast.Attribute) and k.attr == 'declared_name' and (chain := ExpressionReference.decoded(k).attribute_chain) else None)
            if label is None or not _is_handler_value(v, local_funcs):
                valid = False
                break
            keys.append(label)
        if valid: candidates.append((name, stmt.lineno, owner_symbol, tuple(keys[:5]), len(keys)))
    if not candidates: return []
    dispatched = _dispatched_tables_in_body(body, frozenset((c[0] for c in candidates)))
    return [c for c in candidates if c[0] in dispatched]
class KindKeyedHandlerTableSiteFamily(RestatingSiteFamily):
    @classmethod
    def sites(cls, parsed_module: ParsedModule) -> Iterator[RestatingSite]:
        if is_test_module_path(parsed_module.file_path) or '{' not in parsed_module.source: return
        mod_funcs = frozenset((n.name for n in FunctionDefinition.within(parsed_module.module.body)))
        def _emit(tables: Sequence[tuple[str, int, str, tuple[str, ...], int]]) -> Iterator[RestatingSite]:
            for name, lineno, owner, samples, count in tables:
                sym = f'{owner}.{name}' if owner else name
                yield RestatingSite(file_path=parsed_module.file_path, lineno=lineno, symbol=sym, group=f'{parsed_module.file_path}:{lineno}:{sym}', detail=(str(count), *samples))
        def _walk(node: ast.AST, prefix: list[str]) -> Iterator[RestatingSite]:
            if isinstance(node, ast.ClassDef):
                prefix.append(node.name)
                yield from _emit(_collect_handler_tables_in_scope(node.body, owner_symbol='.'.join(prefix), local_funcs=mod_funcs | frozenset((n.name for n in FunctionDefinition.within(node.body)))))
                for stmt in node.body: yield from _walk(stmt, prefix)
                prefix.pop()
            else:
                for child in ast.iter_child_nodes(node): yield from _walk(child, prefix)
        yield from _emit(_collect_handler_tables_in_scope(parsed_module.module.body, owner_symbol='', local_funcs=mod_funcs))
        for stmt in parsed_module.module.body: yield from _walk(stmt, [])
class KindKeyedHandlerTableDetector(SingleFamilyRestatedFactDetector):
    module_projection_family = KindKeyedHandlerTableSiteFamily
    restated = RestatedFact(fact="A dict mapping kind strings or `*.declared_name` to handler functions and dispatched via `.get(...)` or subscript restates polymorphic family dispatch outside the family's own member classes (IMPL-1 / IMPL-6 / MEMB-1).", owner='Each declared family member owns its handler method directly on its `DeclaredFamily` subclass (decoded once at the boundary via `member_named` / `member_or_default`).', factoring='Move each handler body onto its corresponding `DeclaredFamily` member class as a method override, decode the wire kind once at the boundary, and delete the handler dispatch table.')
    finding_spec = restated.spec(PatternId.KIND_KEYED_HANDLER_TABLE, 'Kind-keyed handler dispatch table restates family polymorphism', 'declare each kind as a `DeclaredFamily` subclass owning its handler method and delete the dict table', 'dict literal with >= 3 string or `*.declared_name` keys mapping to callable handlers and dispatched via lookup', (CapabilityTag.CLOSED_FAMILY_DISPATCH, CapabilityTag.SHARED_ALGORITHM_AUTHORITY), (ObservationTag.BRANCH_DISPATCH, ObservationTag.METHOD_ROLE))
    def describe(self, sites: Sequence[RestatingSite], context: None) -> str:
        site = sites[0]
        return f"`{site.symbol}` defines a {(site.detail[0] if site.detail else '?')}-entry kind-keyed handler dispatch table ({', '.join((repr(k) for k in site.detail[1:6]))}) looked up and invoked at runtime instead of dispatching through `DeclaredFamily` member methods (IMPL-1 / IMPL-6 / MEMB-1; Paper1 Thm 4.6)."
def _caught_exception_names(expr: ast.expr) -> tuple[str, ...]:
    if isinstance(expr, ast.Tuple): return tuple((name for elt in expr.elts for name in _caught_exception_names(elt)))
    return (term,) if (term := ExpressionReference.decoded(expr).terminal_name) else ()
def _dead_key_error_handlers(try_node: ast.Try) -> tuple[tuple[int, str], ...]:
    member_named_calls: list[str] = []
    has_key_error_source = False
    def _visit(node: ast.AST) -> None:
        nonlocal has_key_error_source
        match node:
            case ast.Call():
                if (chain := ExpressionReference.decoded(node.func).attribute_chain) and len(chain) >= 2:
                    if chain[-1] == 'member_named': member_named_calls.append('.'.join(chain))
                    elif chain[-1] == 'pop' and len(node.args) < 2 and not node.keywords: has_key_error_source = True
                visit_children(node, _visit)
            case ast.Subscript():
                if not is_ast(node.slice, ast.Slice): has_key_error_source = True
                visit_children(node, _visit)
            case ast.Try(): pass
            case _: visit_children(node, _visit)
    for stmt in try_node.body: _visit(stmt)
    if not member_named_calls or has_key_error_source: return ()
    all_caught: set[str] = set()
    key_error_lines: list[int] = []
    for handler in try_node.handlers:
        if not (exc_exprs := exception_types(handler)): return ()
        caught_here = {name for exc_expr in exc_exprs for name in _caught_exception_names(exc_expr)}
        all_caught.update(caught_here)
        if 'KeyError' in caught_here: key_error_lines.append(handler.lineno)
    return () if not key_error_lines or all_caught & _SAFE_CATCH_NAMES else tuple(((line, member_named_calls[0]) for line in key_error_lines))
class DeadExceptFamilyLookupSiteFamily(RestatingSiteFamily):
    @classmethod
    def sites(cls, parsed_module: ParsedModule) -> Iterator[RestatingSite]:
        if is_test_module_path(parsed_module.file_path) or 'member_named' not in parsed_module.source or 'KeyError' not in parsed_module.source: return
        for definition in scoped_definitions(parsed_module):
            hits: list[tuple[int, str]] = []
            def _walk(node: ast.AST) -> None:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)): return
                if isinstance(node, ast.Try): hits.extend(_dead_key_error_handlers(node))
                visit_children(node, _walk)
            for stmt in definition.node.body: _walk(stmt)
            for lineno, callee in hits:
                yield RestatingSite(file_path=parsed_module.file_path, lineno=lineno, symbol=definition.qualname, group=f'{parsed_module.file_path}:{lineno}:{definition.qualname}', detail=(callee,))
class DeadExceptFamilyLookupDetector(SingleFamilyRestatedFactDetector, PrimaryEvidenceLineActionKeysMixin, FindingRecipeSynthesizer, NominalBoundaryConcept):
    module_projection_family = DeadExceptFamilyLookupSiteFamily
    restated = RestatedFact(fact='`DeclaredFamily.member_named(...)` raises `UnknownFamilyMember` (a `ValueError` subclass), never `KeyError`; catching only `KeyError` leaves a dead fallback branch that crashes uncaught on unknown inputs.', owner='`DeclaredFamily.member_or_default(name, default)` (or `UnknownFamilyMember`) owns unknown-member boundary handling.', factoring='Catch the error `member_named` raises (`UnknownFamilyMember`) instead of `KeyError`, or replace the `try` with `Family.member_or_default(name, default)`.', operations=(CatchRaisedFamilyErrorOperation,))
    finding_spec = restated.spec(PatternId.DEAD_EXCEPT_FAMILY_LOOKUP, 'Dead `except KeyError` around `DeclaredFamily.member_named`', 'use `member_or_default(...)` or catch `UnknownFamilyMember` instead of dead `except KeyError`', '`try` block calling `*.member_named(...)` whose `except` catches `KeyError` without `ValueError`/`UnknownFamilyMember`', (CapabilityTag.FAIL_LOUD_CONTRACTS, CapabilityTag.NOMINAL_IDENTITY), (ObservationTag.BRANCH_DISPATCH,))
    def describe(self, sites: Sequence[RestatingSite], context: None) -> str:
        site = sites[0]
        return f"`{site.symbol}` catches `KeyError` around `{(site.detail[0] if site.detail else 'member_named')}(...)`, which raises `UnknownFamilyMember(ValueError)` and never `KeyError` — this fallback branch is dead and crashes on unknown inputs; use `member_or_default(...)` or catch `UnknownFamilyMember`."
    def evaluate_recipe_for_finding(self, finding: RefactorFinding, context: CodemodSelectorContext | None=None) -> FindingRecipeEvaluation:
        if context is None or (evidence := finding.primary_evidence) is None: return self.rejected_evaluation("catching the raised family error needs a source context and the handler's line", (NeededInput.PROOF,))
        operation = CatchRaisedFamilyErrorOperation(target=SourceRewriteTarget.for_symbol(evidence.file_path, evidence.subject_symbol), handler_line=evidence.line, rationale='')
        try: operation.source_edits(context)
        except ValueError as refusal: return self.stopped_evaluation(refusal)
        return self.executable_evaluation(RefactorRecipe(recipe_id=f'{finding.stable_id}-catch-raised-family-error', reason=f"Catch the error `{evidence.subject_symbol}`'s family lookup raises instead of the `KeyError` it never does.").with_operation(operation))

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
class PrefixedCapabilityClassDetector(CompactClassRepositoryCandidateDetector[PrefixedCapabilityClassCandidate], PrefixedCapabilityClassFindingRecipeSynthesizer):
    finding_spec = finding_spec_template(PatternId.PREFIXED_CAPABILITY_CLASS, 'Capability class carries a concrete consumer prefix or duplicates a sibling suffix', 'A standalone capability class glues a concrete family-member prefix (`<Prefix><Core>`) onto its name despite zero prefix-specific dependencies and consumers across other hierarchies, or sibling `<PrefixA><Core>`/`<PrefixB><Core>` classes repeat identical members without one unprefixed `<Core>` base.', 'one unprefixed `<Core>` capability declaration reused across every consumer hierarchy', 'CamelCase prefix matching concrete sibling members, prefix-free capability body, and cross-prefix/multi-hierarchy inheritance (or sibling prefixed classes sharing >= 75% identical body declarations)', (CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.SHARED_ALGORITHM_AUTHORITY), (ObservationTag.CLASS_FAMILY, ObservationTag.NORMALIZED_AST))
    finding_renderer = CandidateFindingRenderer(summary=lambda candidate: candidate.summary(), evidence=lambda candidate: candidate.evidence, metrics=lambda candidate: candidate.metrics())
    supports_focused_report_scope = True
    def _candidates_from_compact_context(self, context: CompactClassRepositoryContext, config: DetectorConfig) -> tuple[PrefixedCapabilityClassCandidate, ...]:
        return (() if not context.focused_class_symbols else prefixed_capability_candidates(context.class_index, target_symbols=context.focused_class_symbols)) if context.focused_class_symbols is not None else prefixed_capability_candidates(context.class_index)
    def detect_focused_report_scope(self, modules: ParsedModuleSet, config: DetectorConfig, includes_path: Callable[[Path], bool]) -> list[RefactorFinding]:
        if (scope := CompactClassFamilyIndex.focused_scope(modules, includes_path)) is None: return []
        target_modules, target_paths, class_index, target_symbols = scope
        return self._normalize_findings([self._finding_for_candidate(candidate) for candidate in prefixed_capability_candidates(class_index, {m.file_path: m.module for m in target_modules}, target_symbols=target_symbols)], config)
_PROTOCOL_BASE_NAME = 'Protocol'
_PROTECTED_FILENAMES = frozenset({'__init__.py', '__main__.py'})
ProtocolDeclRecord = declare_record('ProtocolDeclRecord', [('qualname', 'str'), ('simple_name', 'str'), ('line', 'int'), ('required_methods', 'frozenset[str]'), ('required_attrs', 'frozenset[str]'), ('is_generic', 'bool'), ('has_same_module_ref', 'bool'), ('is_thin_contract_module', 'bool')], _bases=(FastSlottedState,), slots=True)
RedundantProtocolModuleProjection = declare_record('RedundantProtocolModuleProjection', [('file_path', 'str'), ('module_name', 'str'), ('is_test', 'bool'), ('imported_modules', 'frozenset[str]'), ('imported_names_by_module', 'tuple[tuple[str, frozenset[str]], ...]'), ('bare_imported_modules', 'frozenset[str]'), ('referenced_names', 'frozenset[str]'), ('protocols', 'tuple[ProtocolDeclRecord, ...]')], _bases=(FastSlottedState,), slots=True)
class RedundantProtocolModuleFamily(AstFreeCollectedFamily[RedundantProtocolModuleProjection]):
    item_type = RedundantProtocolModuleProjection
    @classmethod
    def collect(cls, parsed_module: ParsedModule) -> list[RedundantProtocolModuleProjection]:
        if (tree_mod := as_ast(parsed_module.module, ast.Module)) is None: return []
        mod_name = parsed_module.module_name
        imported_mods, bare_mods, ref_names = (set(), set(), set())
        imported_names: dict[str, set[str]] = {}
        parts = mod_name.split('.')
        def _visit(node: ast.AST) -> None:
            match node:
                case ast.Import(names=aliases):
                    for a in aliases:
                        imported_mods.add(a.name)
                        bare_mods.add(a.name)
                case ast.ImportFrom(level=lvl, module=mod, names=aliases):
                    base_mod = (mod or '') if lvl == 0 else '.'.join([*(parts[:-lvl] if lvl <= len(parts) else ()), *((mod,) if mod else ())])
                    if not base_mod: return
                    imported_mods.add(base_mod)
                    bucket = imported_names.setdefault(base_mod, set())
                    for a in aliases:
                        bucket.add(a.name)
                        imported_mods.add(f'{base_mod}.{a.name}')
                case ast.Name(id=nid): ref_names.add(nid)
                case ast.Attribute(attr=attr, value=val):
                    ref_names.add(attr)
                    _visit(val)
                case _: visit_children(node, _visit)
        _visit(tree_mod)
        all_excluded = _AllExportFinder.in_module(tree_mod).excluded_ids()
        top_classes = [s for s in tree_mod.body if isinstance(s, ast.ClassDef)]
        proto_classes = [c for c in top_classes if any((_base_simple_name(b) == _PROTOCOL_BASE_NAME for b in c.bases))]
        thin_module = Path(parsed_module.file_path).name not in _PROTECTED_FILENAMES and bool(top_classes) and len(proto_classes) == len(top_classes) and all((_is_thin_module_boilerplate(s) for s in tree_mod.body if not isinstance(s, ast.ClassDef)))
        protocols: list[ProtocolDeclRecord] = []
        for cls_node in proto_classes:
            inspector = _ContractBodyInspector.inspect(cls_node)
            ref_finder = _AnyReferenceFinder(cls_node.name, all_excluded | {id(cls_node)})
            ref_finder.visit(tree_mod)
            is_gen = bool(cls_node.type_params) or any((isinstance(b, ast.Subscript) and _base_simple_name(b.value) in {_PROTOCOL_BASE_NAME, 'Generic'} for b in cls_node.bases))
            protocols.append(ProtocolDeclRecord(qualname=cls_node.name, simple_name=cls_node.name, line=cls_node.lineno, required_methods=frozenset(inspector.required_methods), required_attrs=frozenset(inspector.required_attrs), is_generic=is_gen, has_same_module_ref=ref_finder.found, is_thin_contract_module=thin_module))
        return [RedundantProtocolModuleProjection(file_path=parsed_module.file_path, module_name=mod_name, is_test=is_test_module_path(parsed_module.file_path), imported_modules=frozenset(imported_mods), imported_names_by_module=tuple(((m, frozenset(ns)) for m, ns in sorted(imported_names.items()))), bare_imported_modules=frozenset(bare_mods), referenced_names=frozenset(ref_names), protocols=tuple(protocols))]
class RedundantProtocolDetector(SingleProjectionSpecDetector[RedundantProtocolModuleProjection], ClassTargetFindingRecipeSynthesizer):
    detector_id = 'redundant_protocol'
    recipe_reason = 'Collapse dead or single-owner Protocol directly onto its real owner.'
    collapse_operation_type = CollapseProtocolOperation
    primary_projection_family = RedundantProtocolModuleFamily
    finding_spec = finding_spec_template(PatternId.REDUNDANT_PROTOCOL, 'Dead or single-owner Protocol / thin contract class', 'A Protocol with zero references (dead) or exactly one minimal covering concrete/parent owner that is acyclically importable adds contract ceremony without polymorphism. Rewrite annotations directly to the real owner and delete the Protocol (and its emptied thin contract module) via `CollapseProtocolOperation`.', 'annotations rewritten to the real owner and ceremony Protocol / thin module deleted', 'a dead or single-owner acyclic Protocol class', (CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.TYPE_LINEAGE), (ObservationTag.CLASS_FAMILY,))
    def _match_specs(self, class_index: CompactClassFamilyIndex, projections: Sequence[RedundantProtocolModuleProjection], in_scope_paths: frozenset[str]) -> list[tuple[str, tuple[SourceLocation, ...]]]:
        if not (proto_projs := [p for p in projections if not p.is_test and p.protocols]): return []
        candidate_pairs: list[tuple[RedundantProtocolModuleProjection, ProtocolDeclRecord, str]] = []
        if in_scope_paths:
            in_scope_ancs: set[str] = set()
            in_scope_members: list[tuple[frozenset[str], frozenset[str]]] = []
            for sym, cdecl in class_index.classes_by_symbol.items():
                if cdecl.file_path not in in_scope_paths or is_test_module_path(cdecl.file_path): continue
                in_scope_ancs.update(class_index.ancestor_symbols(sym))
                if not _is_protocol_class(cdecl, class_index):
                    all_m, call_m = _mro_member_sets_for_class(class_index, sym)
                    if call_m: in_scope_members.append((all_m, call_m))
            for proj in proto_projs:
                in_scope = proj.file_path in in_scope_paths
                for proto in proj.protocols:
                    if (psym := class_index.symbol_for(file_path=proj.file_path, qualname=proto.qualname)) is None: continue
                    if in_scope or psym in in_scope_ancs or (not proto.is_generic and proto.required_methods and len((req_all := (proto.required_methods | proto.required_attrs))) >= 2 and any((proto.required_methods.issubset(cm) and req_all.issubset(am) for am, cm in in_scope_members))):
                        candidate_pairs.append((proj, proto, psym))
        else:
            candidate_pairs = [(p, pr, psym) for p in proto_projs for pr in p.protocols if (psym := class_index.symbol_for(file_path=p.file_path, qualname=pr.qualname)) is not None]
        if not candidate_pairs: return []
        known_mods = frozenset((p.module_name for p in projections))
        match_cache: dict[str, str] = {}
        def _match_mod(raw: str) -> str:
            if (cached := match_cache.get(raw)) is not None: return cached
            if raw in known_mods: res = raw
            else:
                res, dot = ('', raw.find('.'))
                while dot != -1:
                    if (suf := raw[dot + 1:]) in known_mods:
                        res = suf
                        break
                    dot = raw.find('.', dot + 1)
            match_cache[raw] = res
            return res
        adj = {p.module_name: frozenset((m for r in p.imported_modules if (m := _match_mod(r)))) for p in projections}
        reach_cache: dict[str, frozenset[str]] = {}
        def _reaches(start: str, target: str) -> bool:
            if start == target: return True
            if (reached := reach_cache.get(start)) is None:
                visited, stack = (set(), list(adj.get(start, ())))
                while stack:
                    if (cur := stack.pop()) not in visited:
                        visited.add(cur)
                        stack.extend(adj.get(cur, ()))
                reached = reach_cache[start] = frozenset(visited)
            return target in reached
        importers_all: dict[tuple[str, str], set[str]] = {}
        importers_prod: dict[tuple[str, str], set[str]] = {}
        bare_importers: dict[str, set[str]] = {}
        for p in projections:
            for src_mod, names in p.imported_names_by_module:
                rsrc = _match_mod(src_mod) or src_mod
                for n in names:
                    importers_all.setdefault((rsrc, n), set()).add(p.module_name)
                    if not p.is_test: importers_prod.setdefault((rsrc, n), set()).add(p.module_name)
            for bm in p.bare_imported_modules: bare_importers.setdefault(_match_mod(bm) or bm, set()).add(p.module_name)
        proj_by_mod = {p.module_name: p for p in projections}
        sat_box: list[_StructuralSatisfierIndex] = []
        def _get_sat() -> _StructuralSatisfierIndex:
            if not sat_box: sat_box.append(_StructuralSatisfierIndex(class_index))
            return sat_box[0]
        matches: list[tuple[str, tuple[SourceLocation, ...]]] = []
        for proj, proto, psym in candidate_pairs:
            if (pcls := class_index.classes_by_symbol.get(psym)) is None or any(((a := class_index.classes_by_symbol.get(s)) is not None and _declares_open_extension_attr(a) for s in (psym, *class_index.ancestor_symbols(psym)))): continue
            ref_all = set(importers_all.get((proj.module_name, proto.simple_name), ()))
            ref_all.update((bm for bm in bare_importers.get(proj.module_name, ()) if (bp := proj_by_mod.get(bm)) is not None and proto.simple_name in bp.referenced_names))
            if proto.has_same_module_ref: ref_all.add(proj.module_name)
            explicit_descs = [ds for ds in class_index.descendant_symbols(psym) if (dc := class_index.classes_by_symbol.get(ds)) is not None and not is_test_module_path(dc.file_path)]
            if not ref_all and not explicit_descs:
                if not _path_outside_scope((proj.file_path,), in_scope_paths):
                    thin = ' (deletes emptied thin contract module)' if proto.is_thin_contract_module else ''
                    matches.append((f'`{proto.qualname}` is an unreferenced dead Protocol with 0 references and 0 subclasses across scanned sources; delete it via `CollapseProtocolOperation`{thin}.', (SourceLocation(proj.file_path, proto.line, proto.qualname),)))
                continue
            if proto.is_generic or (osym := self._unique_owner_symbol(class_index, psym, proto, explicit_descs, _get_sat)) is None or _path_outside_scope((proj.file_path, (ocls := class_index.classes_by_symbol[osym]).file_path), in_scope_paths): continue
            prod_refs = set(importers_prod.get((proj.module_name, proto.simple_name), ())) | ({proj.module_name} if proto.has_same_module_ref else set())
            if any((rm != ocls.module_name and _reaches(ocls.module_name, rm) for rm in prod_refs)): continue
            thin = ' and deletes the emptied thin contract module' if proto.is_thin_contract_module and not proto.has_same_module_ref else ''
            matches.append((f'`{proto.qualname}` is a single-owner Protocol whose sole covering owner is `{ocls.qualname}` (`{ocls.module_name}`); rewrite annotations directly to `{ocls.simple_name}` and delete `{proto.qualname}` via `CollapseProtocolOperation`{thin}.', (SourceLocation(proj.file_path, proto.line, proto.qualname), SourceLocation(ocls.file_path, ocls.line, ocls.qualname))))
        return matches
    @staticmethod
    def _unique_owner_symbol(class_index: CompactClassFamilyIndex, proto_sym: str, proto: ProtocolDeclRecord, explicit_descendants: Sequence[str], get_satisfier_index: Callable[[], _StructuralSatisfierIndex]) -> str | None:
        has_struct = bool(proto.required_methods) and len(proto.required_methods | proto.required_attrs) >= 2
        if explicit_descendants:
            if len((roots := _minimal_inheritance_roots(class_index, explicit_descendants))) != 1: return None
            lineage = frozenset((roots[0], *class_index.descendant_symbols(roots[0])))
            return None if has_struct and any((s not in lineage for s in _structural_satisfiers(class_index, proto_sym, proto.required_methods, proto.required_attrs, satisfier_index=get_satisfier_index()))) else roots[0]
        return roots[0] if has_struct and len((roots := _minimal_inheritance_roots(class_index, _structural_satisfiers(class_index, proto_sym, proto.required_methods, proto.required_attrs, satisfier_index=get_satisfier_index())))) == 1 else None
RedundantProtocolFindingRecipeSynthesizer = declare_member('RedundantProtocolFindingRecipeSynthesizer', (PrimaryEvidenceActionKeysMixin, FindingRecipeSynthesizer), target_detector_types=classmethod(lambda cls: (RedundantProtocolDetector,)), evaluate_recipe_for_finding=lambda self, finding, context=None: self.rejected_evaluation('collapsing a redundant protocol requires source context', (NeededInput.PROOF,)) if context is None else evaluate_collapse_protocol_finding(self, finding, context))
class SiblingOverrideDetector(CompactClassRepositoryCandidateDetector[SiblingOverrideCandidate], SiblingOverrideFindingRecipeSynthesizer):
    finding_spec = finding_spec_template(PatternId.SIBLING_OVERRIDE, 'Classes override one inherited member with the same declaration', 'Each class answers the member its ancestor declares, and the answers are one declaration: the same syntax, bound to the same names, reading no class body. The answer exists once per class, so a change to it is made in every copy or the classes drift.', 'the answer declared once, on the ancestor or on a class these alone share beneath it', 'members whose class-body normal forms are equal, each overriding a declaration of one shared ancestor, none reading its class', (CapabilityTag.MRO_ORDERING,), (ObservationTag.CLASS_FAMILY,))
    supports_focused_report_scope = True
    def _candidates_from_compact_context(self, context: CompactClassRepositoryContext, config: DetectorConfig) -> tuple[SiblingOverrideCandidate, ...]:
        return (() if not context.focused_class_symbols else focused_sibling_override_candidates(context.cached(ClassOverlapVerdicts, lambda: ClassOverlapVerdicts(tuple(context.projections), context.class_index)), context.focused_class_symbols)) if context.focused_class_symbols is not None else sibling_override_candidates(context.cached(ClassOverlapVerdicts, lambda: ClassOverlapVerdicts(tuple(context.projections), context.class_index)))
    def detect_focused_report_scope(self, modules: ParsedModuleSet, config: DetectorConfig, includes_path: Callable[[Path], bool]) -> list[RefactorFinding]:
        if not (target_modules := tuple((m for m in modules if includes_path(m.path)))) or all(('class ' not in m.source for m in target_modules)): return []
        target_paths = frozenset((m.file_path for m in target_modules))
        light_projections, class_index, bodies, _aliases = _focused_header_overlap_state(modules)
        if not (target_symbols := frozenset((sym for sym, indexed in class_index.classes_by_symbol.items() if indexed.file_path in target_paths))): return []
        verdicts = ClassOverlapVerdicts(light_projections, class_index)
        verdicts.__dict__['bodies'] = bodies
        return self._normalize_findings([self._finding_for_candidate(candidate) for candidate in focused_sibling_override_candidates(verdicts, target_symbols)], config)
    def _finding_for_candidate(self, candidate: SiblingOverrideCandidate) -> RefactorFinding:
        classes = ', '.join((f'`{indexed.qualname}`' for indexed, _ in candidate.answering))
        declaring = candidate.declaring.qualname
        owner = f'`{declaring}.{candidate.name}` is an abstract hook, so this is the only answer they could inherit' if candidate.unanswered else f'`{declaring}.{candidate.name}` answers otherwise'
        others = f'; {candidate.answering_otherwise} other class(es) override it with another answer' if candidate.answering_otherwise else ''
        unordered = '; the lookup order of ' + ', '.join((f'`{name}`' for name in candidate.unordered)) + ' is not proved (a base has no source the scan reads), so a base outside the scan may declare the member first' if candidate.unordered else ''
        return self.build_finding(f'{classes} each override `{declaring}.{candidate.name}` with the same declaration: {owner}{others}{candidate.existing_home_note()}{unordered}.', candidate.evidence, metrics=SiblingOverrideMetrics(member_name=candidate.name, declaring_qualname=declaring, declaring_symbol=candidate.declaring.symbol, sibling_count=len(candidate.answering), parent_qualname=candidate.rebase_parent.qualname))
_MTIME_ATTRS = frozenset({'st_mtime', 'st_mtime_ns', 'st_ctime', 'st_ctime_ns'})
_MTIME_FINGERPRINT_NAME_TOKENS = ('fingerprint', 'checksum', 'cache_key', 'stat_token')
_MTIME_SAFE_NAME_TOKENS = ('manifest', 'evict', 'prune', 'gc', 'stat_index', 'digest_index', 'digest_resolver', 'file_size_and_digest', 'source_mtimes', 'mtimes')
def _name_has_any(name: str, tokens: tuple[str, ...]) -> bool:
    lowered = name.lower()
    return any((tok in lowered for tok in tokens))
class VolatileCacheFingerprintSiteFamily(RestatingSiteFamily):
    @classmethod
    def sites(cls, parsed_module: ParsedModule) -> Iterator[RestatingSite]:
        if is_test_module_path(parsed_module.file_path) or ('st_mtime' not in (source := parsed_module.source) and 'st_ctime' not in source): return
        probes: list[tuple[str, str, list[tuple[ast.Attribute, str]], list[tuple[ast.Call, str]]]] = []
        mtime_helpers: dict[str, str] = {}
        for definition in scoped_definitions(parsed_module):
            if definition.node.name.startswith('test_'): continue
            mtime_nodes: list[tuple[ast.Attribute, str]] = []
            called_names: list[tuple[ast.Call, str]] = []
            for stmt in definition.node.body:
                for node in ast.walk(stmt):
                    if isinstance(node, ast.Attribute) and node.attr in _MTIME_ATTRS: mtime_nodes.append((node, f'.{node.attr}'))
                    elif isinstance(node, ast.Call) and (ident := ExpressionReference.decoded(node.func).identifier): called_names.append((node, ident))
            probes.append((definition.qualname, definition.node.name, mtime_nodes, called_names))
            if mtime_nodes and not _name_has_any(definition.qualname, _MTIME_SAFE_NAME_TOKENS): mtime_helpers[definition.node.name] = mtime_nodes[0][1]
        for symbol, fn_name, mtime_nodes, called_names in probes:
            if not _name_has_any(symbol, _MTIME_SAFE_NAME_TOKENS) and _name_has_any(fn_name, _MTIME_FINGERPRINT_NAME_TOKENS):
                if mtime_nodes:
                    yield cls.site(parsed_module, mtime_nodes[0][0], symbol, fn_name, (mtime_nodes[0][1],))
                elif (hit := next(((cn, callee) for cn, callee in called_names if callee in mtime_helpers), None)) is not None:
                    yield cls.site(parsed_module, hit[0], symbol, fn_name, (f'{hit[1]}() reading {mtime_helpers[hit[1]]}',))
class VolatileCacheFingerprintDetector(SingleFamilyRestatedFactDetector):
    module_projection_family = VolatileCacheFingerprintSiteFamily
    restated = RestatedFact(fact='This cache key hashes filesystem mtime (`st_mtime*`): a copy or restore changes it while the content stays (unchanged work recomputed), and `cp -p` or a checkout within one clock tick keeps it while the content changes (stale entries served) (IDEN-7).', owner="Cache identity belongs to content digests: of the inputs, and of the code that produces the value (its source, or its import closure's), never to filesystem timestamps or a hand-bumped version.", factoring="Replace `st_mtime*` in the fingerprint with a content digest. Template: `key = digest_json({'producer': producer_source_digest, 'inputs': input_content_digests})` (for large files, index `(path -> size, mtime_ns, content_blake2b)` in a local stat-index cache and feed ONLY `content_blake2b` into the key).")
    finding_spec = restated.spec(PatternId.VOLATILE_CACHE_FINGERPRINT, 'Cache fingerprint hashes filesystem mtime', 'cache identity keyed on content digests of the inputs and of the producing code', 'cache or fingerprint function hashes `st_mtime*`', (CapabilityTag.PROVENANCE, CapabilityTag.NOMINAL_IDENTITY), (ObservationTag.PARTIAL_VIEW, ObservationTag.DATAFLOW_ROOT))
    def describe(self, sites: Sequence[RestatingSite], context: None) -> str: return f'`{sites[0].symbol}` hashes volatile metadata ({_listed((detail for site in sites for detail in site.detail))}) into a cache key or fingerprint — comment edits or file restores will silently bust the cache.'
