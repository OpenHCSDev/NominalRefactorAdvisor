from __future__ import annotations
import ast
import re
from collections import defaultdict
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from nominal_refactor_advisor.ast_field_decoders import optional_values
from nominal_refactor_advisor.ast_projection import visit_children
from nominal_refactor_advisor.ast_tools import CollectedFamily, ParsedModule, PythonSourcePathPolicy
from nominal_refactor_advisor.class_families.declarative import declare_record
from nominal_refactor_advisor.class_index import CompactClassFamilyIndex, CompactModuleClassProjectionFamily
from nominal_refactor_advisor.declared_receivers import DeclaredReceiverTyping
from nominal_refactor_advisor.detectors._base import CompactClassIndexMultiProjectionDetector, CompactProjectionGroups, DetectorConfig, FocusedCompactScopeContext, IssueDetector, finding_spec_template
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.observation_shapes import RestatingSite
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.probe_owner import ProbeOwner, ProbeOwnerResolver
from nominal_refactor_advisor.restated_fact_observations import RestatingSiteFamily, RestatingSiteModule, imported_module_names
from nominal_refactor_advisor.semantic_match import name_id
from nominal_refactor_advisor.source_location import SourceLocation
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag
from nominal_refactor_advisor.value_expression import CompactValueExpression
_ZERO_ARG_PUBLIC_METHOD_CALL_RE = re.compile('\\.\\s*[A-Za-z]\\w*\\s*\\(\\s*\\)')
_COLLECTION_WRAPPERS = frozenset({'list', 'tuple', 'set', 'frozenset'})
_MUTATING_COLLECTION_METHODS = frozenset({'append', 'extend'})
_GENERIC_EXTRACTION_METHODS = frozenset({'copy', 'keys', 'values', 'items', 'get', 'pop', 'to', 'cpu', 'cuda', 'detach', 'float', 'int', 'bool', 'str', 'strip', 'lower', 'upper', 'split', 'join', 'format', 'encode', 'decode'})
_STDLIB_NON_EXTRACTION_BASES = frozenset({'object', 'ABC', 'Protocol', 'Generic', 'Enum', 'StrEnum', 'IntEnum', 'Flag', 'IntFlag', 'Exception', 'BaseException', 'ValueError', 'RuntimeError', 'TypeError', 'KeyError', 'LookupError', 'NamedTuple', 'TypedDict', 'dict', 'list', 'tuple', 'set', 'frozenset'})
_MIN_CONSUMER_FUNCTIONS = 3
_MIN_CONSUMER_MODULES = 2
_MIN_SCHEMA_KEYS = 2
ConsumerDictAssemblySite = declare_record('ConsumerDictAssemblySite', [('enclosing_class_symbol', 'str'), ('owners', 'tuple[ProbeOwner, ...]'), ('target_key', 'str')], _bases=(RestatingSite,))
ConsumerDictAssemblyModule = declare_record('ConsumerDictAssemblyModule', [('sites', 'tuple[ConsumerDictAssemblySite, ...]')], _bases=(RestatingSiteModule,))

def _simple_receiver_chain(target: ast.AST) -> tuple[str, int] | None:
    steps = 0
    while isinstance(target, ast.Attribute):
        steps += 1
        target = target.value
    return (target.id, steps) if isinstance(target, ast.Name) else None

def _extract_raw_method_call(expr: ast.AST, imported: frozenset[str], self_param: str) -> tuple[ast.expr, str] | None:
    match expr:
        case ast.Call(func=ast.Attribute(value=receiver, attr=method_name), args=[], keywords=[]):
            if not method_name.startswith('_') and method_name not in _GENERIC_EXTRACTION_METHODS and (chain := _simple_receiver_chain(receiver)) is not None and chain[0] not in imported and not (self_param and chain[0] == self_param and chain[1] == 0):
                return (receiver, method_name)
        case ast.Call(func=func, args=[arg], keywords=[]) if (name_id(func) or '') in _COLLECTION_WRAPPERS:
            return _extract_raw_method_call(arg, imported, self_param)
        case ast.IfExp(body=body, orelse=orelse):
            return _extract_raw_method_call(body, imported, self_param) or _extract_raw_method_call(orelse, imported, self_param)
        case ast.List(elts=elts) | ast.Tuple(elts=elts):
            for elt in elts:
                if isinstance(elt, ast.Starred) and (found := _extract_raw_method_call(elt.value, imported, self_param)) is not None: return found
        case ast.GeneratorExp(generators=[gen]) | ast.ListComp(generators=[gen]):
            return _extract_raw_method_call(gen.iter, imported, self_param)
    return None

def _binding_target_key(node: ast.AST, self_param: str) -> tuple[str, str]:
    match node:
        case ast.Name(id=ident): return (ident, '')
        case ast.Attribute(value=val, attr=attr) if self_param and name_id(val) == self_param: return (f'{self_param}.{attr}', attr)
    return ('', '')

def _schema_dict_keys(node: ast.Dict) -> list[str] | None:
    if len(node.keys) < _MIN_SCHEMA_KEYS: return None
    keys: list[str] = []
    for key_node in node.keys:
        if key_node is None: return None
        key_text = (key_node.value if isinstance(key_node.value, str) else None) if isinstance(key_node, ast.Constant) else CompactValueExpression.project(key_node).constant_string
        if not key_text: return None
        keys.append(key_text)
    return keys if len(set(keys)) >= _MIN_SCHEMA_KEYS else None

def _has_schema_dict(stmts: Sequence[ast.stmt]) -> bool:
    stack: list[ast.AST] = list(stmts)
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)): continue
        if isinstance(node, ast.Dict) and _schema_dict_keys(node) is not None: return True
        stack.extend(ast.iter_child_nodes(node))
    return False

def _scan_function_dict_assembly(stmts: Sequence[ast.stmt], parsed_module: ParsedModule, resolver_factory: Callable[[], ProbeOwnerResolver], imported: frozenset[str], symbol: str, enclosing_class_symbol: str, self_param: str) -> list[ConsumerDictAssemblySite]:
    self_attr_rhs: dict[str, ast.expr] = {}
    extracted_vars: dict[str, tuple[ast.expr, str]] = {}
    sites: list[ConsumerDictAssemblySite] = []
    def _record_binding(target: ast.expr, value: ast.expr) -> None:
        key, self_attr = _binding_target_key(target, self_param)
        if not key: return
        if self_attr and self_attr not in self_attr_rhs: self_attr_rhs[self_attr] = value
        if (extracted := _extract_raw_method_call(value, imported, self_param)) is not None: extracted_vars[key] = extracted
    def _owners_for(receiver: ast.expr) -> tuple[ProbeOwner, ...]:
        resolver = resolver_factory()
        owners: list[ProbeOwner] = [resolver.owner(receiver)]
        _key, self_attr = _binding_target_key(receiver, self_param)
        if self_attr and self_attr in self_attr_rhs: owners.append(resolver.owner(self_attr_rhs[self_attr]))
        return tuple(owners)
    def _visit(node: ast.AST) -> None:
        match node:
            case ast.FunctionDef() | ast.AsyncFunctionDef() | ast.ClassDef(): return
            case ast.Assign():
                if len(node.targets) == 1: _record_binding(node.targets[0], node.value)
                _visit(node.value)
            case ast.AnnAssign():
                for value in optional_values(node):
                    _record_binding(node.target, value)
                    _visit(value)
            case ast.Call():
                if len(node.args) == 1 and not node.keywords and isinstance(node.func, ast.Attribute) and node.func.attr in _MUTATING_COLLECTION_METHODS:
                    key, _ = _binding_target_key(node.func.value, self_param)
                    if key and (extracted := _extract_raw_method_call(node.args[0], imported, self_param)) is not None: extracted_vars[key] = extracted
                visit_children(node, _visit)
            case ast.Dict():
                if (key_strings := _schema_dict_keys(node)) is not None:
                    schema_keys = tuple(sorted(key_strings))
                    for key_str, value_node in zip(key_strings, node.values):
                        if (extracted := _extract_raw_method_call(value_node, imported, self_param)) is None:
                            ref_key, _ = _binding_target_key(value_node, self_param)
                            extracted = extracted_vars.get(ref_key)
                        if extracted is not None:
                            receiver, method_name = extracted
                            sites.append(ConsumerDictAssemblySite(file_path=parsed_module.file_path, lineno=node.lineno, symbol=symbol, group=method_name, detail=schema_keys, enclosing_class_symbol=enclosing_class_symbol, owners=_owners_for(receiver), target_key=key_str))
                visit_children(node, _visit)
            case _: visit_children(node, _visit)
    for item in stmts: _visit(item)
    return sites

def _collect_module_dict_assembly(root: ast.AST, parsed_module: ParsedModule) -> list[ConsumerDictAssemblySite]:
    resolver: ProbeOwnerResolver | None = None
    imported: frozenset[str] | None = None
    class_stack: list[str] = []
    fn_stack: list[str] = []
    sites: list[ConsumerDictAssemblySite] = []
    def _get_resolver() -> ProbeOwnerResolver:
        nonlocal resolver
        if resolver is None: resolver = ProbeOwnerResolver.of(parsed_module)
        return resolver
    def _visit(node: ast.AST) -> None:
        nonlocal imported
        match node:
            case ast.ClassDef():
                class_stack.append(node.name)
                visit_children(node, _visit)
                class_stack.pop()
            case ast.FunctionDef() | ast.AsyncFunctionDef():
                fn_stack.append(node.name)
                if _has_schema_dict(node.body):
                    if imported is None: imported = frozenset(imported_module_names(parsed_module))
                    params = (*node.args.posonlyargs, *node.args.args)
                    sites.extend(_scan_function_dict_assembly(node.body, parsed_module, _get_resolver, imported, f"{parsed_module.module_name}.{'.'.join([*class_stack, *fn_stack])}", f"{parsed_module.module_name}.{'.'.join(class_stack)}" if class_stack else '', params[0].arg if class_stack and params else ''))
                for statement in node.body: _visit(statement)
                fn_stack.pop()
            case _: visit_children(node, _visit)
    _visit(root)
    return sites

class ConsumerDictAssemblyFamily(RestatingSiteFamily[ConsumerDictAssemblyModule]):
    item_type = ConsumerDictAssemblyModule
    focused_report_local_only = False
    @classmethod
    def sites(cls, parsed_module: ParsedModule) -> Iterator[ConsumerDictAssemblySite]:
        if PythonSourcePathPolicy.is_test_path(parsed_module.path) or '{' not in (source := parsed_module.source) or ':' not in source or '(' not in source or '.' not in source: return
        yield from _collect_module_dict_assembly(parsed_module.module, parsed_module)

def _owning_family_root(symbol: str, index: CompactClassFamilyIndex) -> str:
    return roots[0] if len((roots := [anc for anc in index.ancestor_symbols(symbol) if anc in index.classes_by_symbol and not any((parent in index.classes_by_symbol for parent in index.ancestor_symbols(anc)))])) == 1 else symbol

class RepeatedConsumerDictAssemblyDetector(CompactClassIndexMultiProjectionDetector, IssueDetector):
    supports_focused_report_scope = True
    @classmethod
    def focused_context_modules_by_family(cls, scope_context: FocusedCompactScopeContext) -> Mapping[type[CollectedFamily], frozenset[str] | None] | None:
        target_sites = tuple((site for item in scope_context.target_items_by_family.get(ConsumerDictAssemblyFamily, ()) if isinstance(item, ConsumerDictAssemblyModule) for site in item.sites))
        class_index, classes, target_paths = (scope_context.class_index, scope_context.class_index.classes_by_symbol, scope_context.target_file_paths)
        target_roots = {sym for sym, indexed in classes.items() if indexed.file_path in target_paths and _owning_family_root(sym, class_index) == sym}
        if not target_sites and not target_roots: return {}
        target_methods = {site.group for site in target_sites}
        needs_full_scan = False
        for root in target_roots:
            for sym in (root, *class_index.descendant_symbols(root)):
                if (indexed := classes.get(sym)) is None: continue
                if not indexed.base_resolution_is_complete and any((base.rpartition('.')[2] not in _STDLIB_NON_EXTRACTION_BASES for base in indexed.unresolved_base_names)):
                    needs_full_scan = True
                    break
                for anc in class_index.ancestor_symbols(sym):
                    if (anc_indexed := classes.get(anc)) is None:
                        if anc.rpartition('.')[2] not in _STDLIB_NON_EXTRACTION_BASES:
                            needs_full_scan = True
                            break
                        continue
                    target_methods.update((m for m in anc_indexed.method_names if not m.startswith('_') and m not in _GENERIC_EXTRACTION_METHODS))
                if needs_full_scan: break
                target_methods.update((m for m in indexed.method_names if not m.startswith('_') and m not in _GENERIC_EXTRACTION_METHODS))
            if needs_full_scan: break
        if not needs_full_scan and not target_methods: return {}
        call_tokens = () if needs_full_scan else tuple((f'.{method}' for method in target_methods))
        req_mods = set(scope_context.target_module_names)
        file_path_by_mod = scope_context.file_path_by_mod
        for mod_name, source in scope_context.sources_by_mod.items():
            if mod_name in req_mods or '{' not in source or ':' not in source or ((fp := file_path_by_mod.get(mod_name, '')) and PythonSourcePathPolicy.is_test_path(Path(fp))): continue
            if (_ZERO_ARG_PUBLIC_METHOD_CALL_RE.search(source) is not None) if needs_full_scan else any((token in source for token in call_tokens)): req_mods.add(mod_name)
        return {ConsumerDictAssemblyFamily: frozenset(req_mods)}
    module_projection_families = (ConsumerDictAssemblyFamily, CompactModuleClassProjectionFamily)
    finding_spec = finding_spec_template(PatternId.REPEATED_CONSUMER_DICT_ASSEMBLY, 'Consumers repeatedly extract raw state from one family and assemble identical dicts (IMPL-12)', 'Three or more consumer functions across multiple modules outside an owned class family call the same zero-argument extraction method on that family and hand-assemble dictionaries with the same multi-key literal schema. Policy changes to that assembled schema then require editing every consumer in lockstep (Paper1 Theorem 4.6 / IMPL-12 / BOUND-2).', 'one assembly method on the owning class family replacing every consumer dict literal', "three or more external consumers across at least two modules assembling the same multi-key dict schema from one family's extraction method", (CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.SHARED_ALGORITHM_AUTHORITY), (ObservationTag.CLASS_FAMILY,))
    def _findings_from_compact_projection_groups_context(self, projections_by_family: CompactProjectionGroups, context: CompactClassFamilyIndex, config: DetectorConfig) -> list[RefactorFinding]:
        modules = ConsumerDictAssemblyFamily.modules_in(projections_by_family)
        typing = DeclaredReceiverTyping.from_projections(CompactModuleClassProjectionFamily.modules_in(projections_by_family), context)
        scanned = context.classes_by_symbol
        grouped: dict[tuple[str, str, tuple[str, ...], str], dict[tuple[str, str], SourceLocation]] = defaultdict(dict)
        for mod in modules:
            for site in mod.sites:
                if not (resolved_symbols := {sym for owner in site.owners for sym in owner.instance_class_symbols(typing) if sym in scanned}) or len((family_roots := {_owning_family_root(sym, context) for sym in resolved_symbols})) != 1 or site.enclosing_class_symbol in frozenset(((family_root := next(iter(family_roots))), *context.descendant_symbols(family_root), *context.ancestor_symbols(family_root))): continue
                group_key, fn_key, loc = ((family_root, site.group, site.detail, site.target_key), (site.file_path, site.symbol), site.location)
                if (prev := grouped[group_key].get(fn_key)) is None or loc.line < prev.line: grouped[group_key][fn_key] = loc
        findings: list[RefactorFinding] = []
        for (family_root, method_name, schema_keys, target_key), consumer_map in sorted(grouped.items()):
            if len(consumer_map) < _MIN_CONSUMER_FUNCTIONS or len((distinct_modules := {fp for fp, _sym in consumer_map})) < _MIN_CONSUMER_MODULES: continue
            root_info = scanned[family_root]
            authority_loc = SourceLocation(root_info.file_path, root_info.line, root_info.qualname)
            consumers = tuple((consumer_map[k] for k in sorted(consumer_map, key=lambda item: (consumer_map[item].file_path, consumer_map[item].line))))
            findings.append(self.build_finding(f"{len(consumers)} consumer(s) across {len(distinct_modules)} module(s) extract `.{method_name}()` from `{root_info.qualname}` and assemble dict schema {{{', '.join((repr(key) for key in schema_keys))}}} (key `{target_key}`). Move this assembly onto `{root_info.qualname}` so every consumer calls one entrypoint instead of restating the dictionary layout (IMPL-12 / BOUND-2).", (*consumers, authority_loc), authority_evidence=authority_loc))
        return findings
__all__ = ('ConsumerDictAssemblyFamily', 'ConsumerDictAssemblyModule', 'ConsumerDictAssemblySite', 'RepeatedConsumerDictAssemblyDetector')
