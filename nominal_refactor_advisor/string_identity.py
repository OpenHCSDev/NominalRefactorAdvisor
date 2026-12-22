from __future__ import annotations
from typing import ClassVar
from nominal_refactor_advisor.class_families.declarative import declare_member, declare_record
import ast
import builtins
from abc import ABC, abstractmethod
from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from nominal_refactor_advisor.assignment_projection import AssignmentTargetNameProjection
from nominal_refactor_advisor.ast_tools import CollectedFamily, CollectedFamilyCacheContext, ParsedModule
from nominal_refactor_advisor.diff_gate_findings import DiffGateFinding
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.query_ast_probes import _constant_str_values
from nominal_refactor_advisor.product_flow import CompactFlowPosition, CompactFunctionFlow, CompactMutation, CompactMutationKind, CompactValueDestinationKind
from nominal_refactor_advisor.product_flow_authority import SourceProductFlowRepository
from nominal_refactor_advisor.source_geometry import SourceByteSpan
from nominal_refactor_advisor.source_location import SourceLocation
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag
from nominal_refactor_advisor.value_expression import ValueExpressionShapeABC
from nominal_refactor_advisor.semantic_match import as_ast
DECLARED_NAME_ATTRIBUTES = frozenset({'declared_name', 'family_name'})
"Attributes that answer a declaration's own identity name."
_BUILTIN_NAMES = frozenset(dir(builtins))

def _module_import_bindings(module: ParsedModule) -> tuple[frozenset[str], dict[str, set[str]], frozenset[str]]:
    defined: set[str] = set()
    by_alias: dict[str, set[str]] = defaultdict(set)
    pkg_parts = module.module_name.split('.')
    base_parts = pkg_parts if module.file_path.endswith('__init__.py') else pkg_parts[:-1]
    for node in ast.walk(module.module):
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)): defined.add(node.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                bound = alias.asname or alias.name.split('.', 1)[0]
                by_alias[bound].add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                up = node.level - 1
                prefix = base_parts[:len(base_parts) - up] if up <= len(base_parts) else []
                mod_target = '.'.join((*prefix, node.module)) if node.module else '.'.join(prefix)
            else: mod_target = node.module or ''
            for alias in node.names:
                if alias.name == '*': continue
                bound = alias.asname or alias.name
                if mod_target:
                    by_alias[bound].add(mod_target)
                    by_alias[bound].add(f'{mod_target}.{alias.name}')
    return (frozenset(defined), by_alias, frozenset(by_alias))
TextSite = declare_record('TextSite', [('path', 'str'), ('line', 'int'), ('text', 'str')], namespace={'location': lambda self, symbol: SourceLocation(self.path, self.line, symbol)})

ReturnedKeyProjection = declare_member('ReturnedKeyProjection', (ABC,), keys=classmethod(abstractmethod(lambda cls, value: None)), permits_source=classmethod(abstractmethod(lambda cls, flow, name, mutation, position: None)))
PairKeyProjection = declare_member('PairKeyProjection', (ReturnedKeyProjection,), permits_source=classmethod(lambda cls, flow, name, mutation, position: mutation.kind is CompactMutationKind.ASSIGNMENT), keys=classmethod(lambda cls, value: frozenset() if (key := value.pair_key) is None else frozenset((key,))))
IteratedKeyProjection = declare_member('IteratedKeyProjection', (ReturnedKeyProjection,), permits_source=classmethod(lambda cls, flow, name, mutation, position: flow.iteration_source_for(name, position) is mutation))
IteratedPairKeyProjection = declare_member('IteratedPairKeyProjection', (IteratedKeyProjection,), keys=classmethod(lambda cls, value: value.iterated_pair_keys))
IteratedMappingKeyProjection = declare_member('IteratedMappingKeyProjection', (IteratedKeyProjection,), keys=classmethod(lambda cls, value: value.iterated_mapping_keys))
ReturnedKeyBinding = declare_record('ReturnedKeyBinding', [('name', 'str'), ('line', 'int'), ('call_span', 'SourceByteSpan'), ('projection', 'type[ReturnedKeyProjection]')])
ComparedKeySite = declare_record('ComparedKeySite', [('literal', 'str'), ('site', 'TextSite'), ('name', 'str'), ('operand_span', 'SourceByteSpan')])

class _FlattenedName(ast.NodeVisitor):
    def __init__(self) -> None:
        self.names: list[str] = []
        self.literal_text = False
    def visit_Constant(self, node: ast.Constant) -> None: self.literal_text = self.literal_text or any(_constant_str_values(node))
    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr in DECLARED_NAME_ATTRIBUTES: self.names.append(ast.unparse(node))
        self.generic_visit(node)
    @property
    def joins_declared_name(self) -> bool: return bool(self.names) and self.literal_text
KeyedValueSite = declare_record('KeyedValueSite', [('key', 'str'), ('site', 'TextSite'), ('span', 'SourceByteSpan'), ('call_root', 'str | None', None)])
NominalKeyedValue = declare_record('NominalKeyedValue', [('value', 'KeyedValueSite'), ('value_class', 'str')])

@dataclass
class StringIdentitySites(ast.NodeVisitor):
    path: str
    lines: list[str]
    keyed: list[KeyedValueSite]
    compared: list[ComparedKeySite]
    flattened: dict[TextSite, str]
    key_bindings: dict[str, list[ReturnedKeyBinding]] = field(default_factory=dict)
    @classmethod
    def of(cls, path: str, module: ParsedModule) -> StringIdentitySites:
        sites = cls(path, module.source.splitlines(), [], [], {})
        sites.visit(module.module)
        return sites
    def site(self, node: ast.stmt | ast.expr) -> TextSite: return TextSite(self.path, node.lineno, self.lines[node.lineno - 1].strip())
    def visit_Assign(self, node: ast.Assign) -> None:
        if len(node.targets) == 1: self.record_key_binding(node.targets[0], node.value, PairKeyProjection)
        if isinstance(node.value, ast.Call):
            current: ast.expr = node.value.func
            while isinstance(current, ast.Attribute):
                current = current.value
            root = current.id if isinstance(current, ast.Name) else None
            for target in node.targets: self.keyed.extend((KeyedValueSite(key, self.site(node), SourceByteSpan.require_node(node.value), root) for key in _subscript_key_probe(target)))
        self.generic_visit(node)
    def nominal_keyed_values(self, module: ParsedModule, repository: SourceProductFlowRepository, keyed_sites: Iterable[KeyedValueSite] | None=None) -> Iterator[NominalKeyedValue]:
        if not (selected := (self.keyed if keyed_sites is None else list(keyed_sites))): return
        by_span: dict[SourceByteSpan, list[KeyedValueSite]] = defaultdict(list)
        for value in selected: by_span[value.span].append(value)
        for context in repository.source_projection(module).compact.flow_contexts:
            for call in context.flow.calls:
                if (values := by_span.get(call.source_span)) is not None and (value_class := call.target_use.resolve(repository, context).declared_result_class_symbol(repository, context, call)) is not None:
                    yield from (NominalKeyedValue(value, value_class) for value in values)
    def record_key_binding(self, target: ast.expr, value: ast.expr, projection: type[ReturnedKeyProjection]) -> None:
        if (first := AssignmentTargetNameProjection(target).pair_first_target) is not None: self.record_key_source(first, value, projection)
    def record_key_source(self, target: ast.Name, value: ast.expr, projection: type[ReturnedKeyProjection]) -> None: self.key_bindings.setdefault(target.id, []).append(ReturnedKeyBinding(target.id, target.lineno, SourceByteSpan.require_node(value), projection))
    def visit_For(self, node: ast.For) -> None:
        self.record_key_binding(node.target, node.iter, IteratedPairKeyProjection)
        if (target := AssignmentTargetNameProjection(node.target).named_target) is not None: self.record_key_source(target, node.iter, IteratedMappingKeyProjection)
        self.generic_visit(node)
    def visit_Compare(self, node: ast.Compare) -> None:
        if _equality_operator(node.ops):
            for left, operator, right in zip((node.left, *node.comparators), node.ops, node.comparators):
                if _equality_operator((operator,)):
                    for literal_operand, value_operand in ((left, right), (right, left)):
                        if (name := AssignmentTargetNameProjection(value_operand).direct_name) is not None:
                            self.compared.extend((ComparedKeySite(literal, self.site(node), name, SourceByteSpan.require_node(value_operand)) for literal in _constant_str_values(literal_operand)))
            self.flattened_into(node.left, *node.comparators)
        self.generic_visit(node)
    def returned_key_comparisons(self, module: ParsedModule, repository: SourceProductFlowRepository, comparisons: Iterable[ComparedKeySite]) -> Iterator[ComparesReturnedKey]:
        by_span: dict[SourceByteSpan, list[ComparedKeySite]] = defaultdict(list)
        for item in comparisons:
            if item.name in self.key_bindings: by_span[item.operand_span].append(item)
        if not by_span: return
        bindings_by_location: dict[tuple[str, int], list[ReturnedKeyBinding]] = defaultdict(list)
        for bindings in self.key_bindings.values():
            for source_binding in bindings: bindings_by_location[source_binding.name, source_binding.line].append(source_binding)
        unique_bindings = {location: bindings[0] for location, bindings in bindings_by_location.items() if len(bindings) == 1}
        returned: dict[tuple[str, type[ReturnedKeyProjection]], frozenset[str]] = {}
        for context in repository.source_projection(module).compact.flow_contexts:
            calls = {call.source_span: call for call in context.flow.calls}
            for use in context.flow.callable_reference_uses:
                if (items := by_span.get(use.source_span)) is None: continue
                item = items[0]
                if (mutation := repository.local_source_binding_for(context, item.name, use.position)) is None or (binding := unique_bindings.get((item.name, mutation.line))) is None or binding.call_span not in calls or (not binding.projection.permits_source(context.flow, item.name, mutation, use.position)):
                    continue
                target = calls[binding.call_span].target_use.resolve(repository, context)
                for symbol in target.possible_symbols:
                    if not target.declares_symbol(symbol): continue
                    if (keys := returned.get((key := (symbol, binding.projection)))) is None:
                        producer = repository.flow_context_for_symbol(symbol)
                        keys = frozenset((literal for result in (() if producer is None else producer.flow.evaluated_results) if result.destination.use is CompactValueDestinationKind.RETURNED if (value_use := result.value_use) is not None for literal in binding.projection.keys(value_use.value)))
                        returned[key] = keys
                    for compared in items:
                        if compared.literal in keys: yield ComparesReturnedKey(compared.site, compared.literal, (symbol,))
    def flattened_into(self, *slots: ast.expr) -> None:
        for slot in slots:
            for joined in _joined_string_probe(slot):
                probe = _FlattenedName()
                probe.visit(joined)
                if probe.joins_declared_name: self.flattened.setdefault(self.site(joined), probe.names[0])
    def visit_Dict(self, node: ast.Dict) -> None:
        self.flattened_into(*filter(None, node.keys), *node.values)
        self.generic_visit(node)
    def visit_Subscript(self, node: ast.Subscript) -> None:
        self.flattened_into(node.slice)
        self.generic_visit(node)

def _joined_string_probe(node: ast.AST) -> tuple[ast.JoinedStr, ...]: return () if (node := as_ast(node, ast.JoinedStr)) is None else (node,)

def _subscript_key_probe(node: ast.AST) -> tuple[str, ...]: return () if (node := as_ast(node, ast.Subscript)) is None else _constant_str_values(node.slice)

def _equality_operator(operators: Iterable[ast.cmpop]) -> bool:
    equality = False
    for _node in operators:
        match _node:
            case ast.Eq(): equality = True
            case ast.NotEq(): equality = True
    return equality
TextSiteFinding = declare_member('TextSiteFinding', (DiffGateFinding,), _annotations={'detector_id': 'ClassVar[str]', 'site': 'TextSite'}, capability_tags=(CapabilityTag.FAIL_LOUD_CONTRACTS,), observation_tags=(ObservationTag.PARTIAL_VIEW,), evidence=property(lambda self: (self.site.location(self.detector_id),)))
DeclaredNameFlattenedToText = declare_record('DeclaredNameFlattenedToText', [('site', 'TextSite'), ('name', 'str')], _bases=(TextSiteFinding,), namespace={'pattern_id': PatternId.DECLARED_NAME_FLATTENED_TO_TEXT, 'detector_id': 'declared_name_flattened_to_text', 'title': "Diff writes a declared member's identity into composite text", 'why': "A class's own name joined with other text is a key every consumer must split to recover the class (BOUND-8; Paper1 Thm 3.2).", 'capability_gap': 'carry the member itself (or a record holding it) instead of its name in a string', 'summary': property(lambda self: f'`{self.name}` is written into a string with other text: `{self.site.text}`. Every reader recovers the member by parsing the string; carry the member or a typed record.')})
LiteralKeyedFamily = declare_record('LiteralKeyedFamily', [('site', 'TextSite'), ('value_class', 'str'), ('key', 'str'), ('keys', 'tuple[str, ...]'), ('modules', 'tuple[str, ...]')], _bases=(TextSiteFinding,), namespace={'pattern_id': PatternId.LITERAL_KEYED_FAMILY, 'detector_id': 'literal_keyed_family', 'title': 'Diff adds a literal key to a family spelled as dict keys across modules', 'why': 'One kind of value stored under literal keys in several modules is a family no class declares: each module spells its members, and nothing lists them (MEMB-4; Paper1 Thm 3.2).', 'capability_gap': 'declare the family (one class per key) and let each member build its value', 'summary': property(lambda self: f'''`["{self.key}"]` holds declared `{self.value_class}` instances: {len(self.keys)} literal keys in {len(self.modules)} modules ({', '.join((f'`{key}`' for key in self.keys[:6]))}). Declare the family.''')})
ComparesReturnedKey = declare_record('ComparesReturnedKey', [('site', 'TextSite'), ('literal', 'str'), ('returners', 'tuple[str, ...]')], _bases=(TextSiteFinding,), namespace={'pattern_id': PatternId.COMPARES_RETURNED_KEY, 'detector_id': 'compares_returned_key', 'title': 'Diff compares against a key another function returns', 'why': "A string a function hands out as a key, tested with `==` elsewhere, is a member's identity restated as text: rename the key and the test silently stops matching (IDEN-3).", 'capability_gap': 'give the member a type and ask it, instead of comparing its key', 'summary': property(lambda self: f'''`{self.site.text}` tests `"{self.literal}"`, a key returned by {', '.join(self.returners[:3])}. Ask the member instead of comparing its key.''')})
StringIdentityModuleFacts = declare_record('StringIdentityModuleFacts', [('keyed', 'tuple[KeyedValueSite, ...]')])
StringIdentityModuleFamily = declare_member('StringIdentityModuleFamily', (CollectedFamily[StringIdentityModuleFacts],), item_type=StringIdentityModuleFacts, collect=classmethod(lambda cls, parsed_module: [StringIdentityModuleFacts(keyed=tuple(StringIdentitySites.of(parsed_module.module_name, parsed_module).keyed))]))

def _cached_module_facts(modules: Iterable[ParsedModule]) -> dict[ParsedModule, StringIdentityModuleFacts]:
    if not (module_list := list(modules)): return {}
    CollectedFamilyCacheContext.preload_family_batches(module_list, StringIdentityModuleFamily)
    return {module: module.family_batch(StringIdentityModuleFamily).items[0] for module in module_list}

def _filter_resolvable_keyed(module: ParsedModule, keyed_sites: Iterable[KeyedValueSite], scanned_by_name: Mapping[str, ParsedModule]) -> tuple[list[KeyedValueSite], set[ParsedModule]]:
    if not (sites_list := list(keyed_sites)): return ([], set())
    defined, by_alias, all_aliases = _module_import_bindings(module)
    kept: list[KeyedValueSite] = []
    needed_mods: set[ParsedModule] = {module}
    for item in sites_list:
        if (root := item.call_root) is None:
            kept.append(item)
            continue
        if root in defined:
            kept.append(item)
            continue
        if root in all_aliases:
            if (matched_scanned := [scanned_by_name[target] for target in by_alias[root] if target in scanned_by_name]):
                kept.append(item)
                needed_mods.update(matched_scanned)
            continue
        if root in _BUILTIN_NAMES: continue
        kept.append(item)
    return (kept, needed_mods)

def _scoped_repository(seed_modules: Iterable[ParsedModule], scanned_by_name: Mapping[str, ParsedModule]) -> SourceProductFlowRepository:
    selected: dict[str, ParsedModule] = {m.module_name: m for m in seed_modules}
    for mod in list(selected.values()):
        _, by_alias, _ = _module_import_bindings(mod)
        for targets in by_alias.values():
            for target in targets:
                if (imported := scanned_by_name.get(target)) is not None: selected[imported.module_name] = imported
    return SourceProductFlowRepository(tuple(selected.values()))

def string_identity_written(modules: Iterable[tuple[str, ParsedModule]], changed: frozenset[str], base_sources: Mapping[str, str]) -> tuple[DiffGateFinding, ...]:
    if not changed: return ()
    all_modules = list(modules)
    base_lines = {path: frozenset((line.strip() for line in source.splitlines())) for path, source in base_sources.items()}
    def written(site: TextSite) -> bool: return site.path in changed and site.text not in base_lines.get(site.path, frozenset())
    changed_sites = [(module, StringIdentitySites.of(path, module)) for path, module in all_modules if path in changed]
    findings: list[DiffGateFinding] = [DeclaredNameFlattenedToText(site, name) for _, sites in changed_sites for site, name in sites.flattened.items() if written(site)]
    unchanged_modules = [(path, module) for path, module in all_modules if path not in changed]
    written_keyed_by_changed = [(module, sites, [value for value in sites.keyed if written(value.site)]) for module, sites in changed_sites]
    written_keyed_by_changed = [entry for entry in written_keyed_by_changed if entry[2]]
    written_compared_by_changed = [(module, sites, [item for item in sites.compared if written(item.site)]) for module, sites in changed_sites]
    unchanged_facts: dict[ParsedModule, StringIdentityModuleFacts] | None = None
    if written_keyed_by_changed:
        scanned_by_name = {module.module_name: module for _, module in all_modules}
        changed_keyed_by_path: dict[str, tuple[NominalKeyedValue, ...]] = {}
        target_classes: set[str] = set()
        for module, sites, written_values in written_keyed_by_changed:
            resolvable, seed_mods = _filter_resolvable_keyed(module, written_values, scanned_by_name)
            if not resolvable: continue
            if (resolved := tuple(sites.nominal_keyed_values(module, _scoped_repository(seed_mods, scanned_by_name), resolvable))):
                changed_keyed_by_path[sites.path] = resolved
                target_classes.update((kv.value_class for kv in resolved))
        if target_classes:
            keys_by_class: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
            for module, sites in changed_sites:
                if not sites.keyed: continue
                resolvable, seed_mods = _filter_resolvable_keyed(module, sites.keyed, scanned_by_name)
                if not resolvable: continue
                scoped_repo = _scoped_repository(seed_mods, scanned_by_name)
                for keyed in sites.nominal_keyed_values(module, scoped_repo, resolvable):
                    if keyed.value_class in target_classes: keys_by_class[keyed.value_class][keyed.value.key].add(sites.path)
            unchanged_facts = _cached_module_facts((module for _, module in unchanged_modules))
            for path, module in unchanged_modules:
                if not (facts := unchanged_facts[module]).keyed: continue
                resolvable, seed_mods = _filter_resolvable_keyed(module, tuple((KeyedValueSite(item.key, TextSite(path, item.site.line, item.site.text), item.span, item.call_root) for item in facts.keyed)), scanned_by_name)
                if not resolvable: continue
                scoped_repo = _scoped_repository(seed_mods, scanned_by_name)
                for keyed in StringIdentitySites(path, [], resolvable, [], {}).nominal_keyed_values(module, scoped_repo, resolvable):
                    if keyed.value_class in target_classes: keys_by_class[keyed.value_class][keyed.value.key].add(path)
            for _, sites in changed_sites:
                for keyed in changed_keyed_by_path.get(sites.path, ()):
                    family = keys_by_class[keyed.value_class]
                    if len((spread := sorted({path for paths in family.values() for path in paths}))) >= 2:
                        findings.append(LiteralKeyedFamily(keyed.value.site, keyed.value_class, keyed.value.key, tuple(sorted(family)), tuple(spread)))
    scanned_by_name = {module.module_name: module for _, module in all_modules}
    for module, sites, comparisons in written_compared_by_changed:
        if (candidates := [item for item in comparisons if item.name in sites.key_bindings]): findings.extend(sites.returned_key_comparisons(module, _scoped_repository((module,), scanned_by_name), candidates))
    return tuple(findings)
