from __future__ import annotations
from nominal_refactor_advisor.ast_tools import collected_family
from typing import ClassVar
import ast
import builtins
from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from nominal_refactor_advisor.assignment_projection import AssignmentTargetNameProjection
from nominal_refactor_advisor.ast_tools import CollectedFamilyCacheContext, ParsedModule
from nominal_refactor_advisor.diff_gate_findings import DiffGateFinding
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.product_flow import CompactMutationKind, CompactValueDestinationKind
from nominal_refactor_advisor.product_flow_authority import SourceProductFlowRepository
from nominal_refactor_advisor.query_ast_probes import _constant_str_values
from nominal_refactor_advisor.source_geometry import SourceByteSpan
from nominal_refactor_advisor.source_location import SourceLocation
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag
from dataclasses import KW_ONLY

DECLARED_NAME_ATTRIBUTES = frozenset({'declared_name', 'family_name'})
"Attributes that answer a declaration's own identity name."
_BUILTIN_NAMES = frozenset(dir(builtins))

def _module_import_bindings(module: ParsedModule) -> tuple[frozenset[str], dict[str, set[str]], frozenset[str]]:
    defined: set[str] = set()
    by_alias: dict[str, set[str]] = defaultdict(set)
    pkg_parts = module.module_name.split('.')
    base_parts = pkg_parts if module.file_path.endswith('__init__.py') else pkg_parts[:-1]
    for node in ast.walk(module.module):
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            defined.add(node.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                by_alias[alias.asname or alias.name.split('.', 1)[0]].add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                up = node.level - 1
                prefix = base_parts[:len(base_parts) - up] if up <= len(base_parts) else []
                mod_target = '.'.join((*prefix, node.module)) if node.module else '.'.join(prefix)
            else:
                mod_target = node.module or ''
            for alias in node.names:
                if alias.name == '*':
                    continue
                if mod_target:
                    bound = alias.asname or alias.name
                    by_alias[bound].add(mod_target)
                    by_alias[bound].add(f'{mod_target}.{alias.name}')
    return (frozenset(defined), by_alias, frozenset(by_alias))

@dataclass(frozen=True)
class TextSite:
    path: str
    line: int
    text: str
    def location(self, symbol): return SourceLocation(self.path, self.line, symbol)
@dataclass(frozen=True)
class ReturnedKeyBinding:
    name: str
    line: int
    call_span: SourceByteSpan
    kind: int
@dataclass(frozen=True)
class ComparedKeySite:
    literal: str
    site: TextSite
    name: str
    operand_span: SourceByteSpan
@dataclass(frozen=True)
class KeyedValueSite:
    key: str
    site: TextSite
    span: SourceByteSpan
    call_root: str | None = None
@dataclass(frozen=True)
class NominalKeyedValue:
    value: KeyedValueSite
    value_class: str

# Key binding projection kinds: 0=pair assignment, 1=iterated pair, 2=iterated mapping
_BIND_PAIR, _BIND_ITER_PAIR, _BIND_ITER_MAPPING = 0, 1, 2

def _flattened_declared_name(joined: ast.JoinedStr) -> str | None:
    first_name: str | None = None
    literal_text = False
    for node in ast.walk(joined):
        if isinstance(node, ast.Constant):
            literal_text = literal_text or any(_constant_str_values(node))
        elif isinstance(node, ast.Attribute) and node.attr in DECLARED_NAME_ATTRIBUTES and first_name is None:
            first_name = ast.unparse(node)
    return first_name if first_name and literal_text else None

@dataclass
class StringIdentitySites:
    path: str
    lines: list[str]
    keyed: list[KeyedValueSite]
    compared: list[ComparedKeySite]
    flattened: dict[TextSite, str]
    key_bindings: dict[str, list[ReturnedKeyBinding]] = field(default_factory=dict)

    @classmethod
    def of(cls, path: str, module: ParsedModule) -> StringIdentitySites:
        sites = cls(path, module.source.splitlines(), [], [], {})
        for node in ast.walk(module.module):
            match node:
                case ast.Assign():
                    if len(node.targets) == 1:
                        sites.record_key_binding(node.targets[0], node.value, _BIND_PAIR)
                    if isinstance(node.value, ast.Call):
                        cur: ast.expr = node.value.func
                        while isinstance(cur, ast.Attribute):
                            cur = cur.value
                        root = cur.id if isinstance(cur, ast.Name) else None
                        for target in node.targets:
                            if isinstance(target, ast.Subscript):
                                for key in _constant_str_values(target.slice):
                                    sites.keyed.append(KeyedValueSite(key, sites.site(node), SourceByteSpan.require_node(node.value), root))
                case ast.For():
                    sites.record_key_binding(node.target, node.iter, _BIND_ITER_PAIR)
                    if (target := AssignmentTargetNameProjection(node.target).named_target) is not None:
                        sites.record_key_source(target, node.iter, _BIND_ITER_MAPPING)
                case ast.Compare():
                    if any(isinstance(op, (ast.Eq, ast.NotEq)) for op in node.ops):
                        for left, op, right in zip((node.left, *node.comparators), node.ops, node.comparators):
                            if isinstance(op, (ast.Eq, ast.NotEq)):
                                for lit_op, val_op in ((left, right), (right, left)):
                                    if (name := AssignmentTargetNameProjection(val_op).direct_name) is not None:
                                        for literal in _constant_str_values(lit_op):
                                            sites.compared.append(ComparedKeySite(literal, sites.site(node), name, SourceByteSpan.require_node(val_op)))
                        sites.flattened_into(node.left, *node.comparators)
                case ast.Dict():
                    sites.flattened_into(*filter(None, node.keys), *node.values)
                case ast.Subscript():
                    sites.flattened_into(node.slice)
        return sites

    def site(self, node: ast.stmt | ast.expr) -> TextSite:
        return TextSite(self.path, node.lineno, self.lines[node.lineno - 1].strip())

    def record_key_binding(self, target: ast.expr, value: ast.expr, kind: int) -> None:
        if (first := AssignmentTargetNameProjection(target).pair_first_target) is not None:
            self.record_key_source(first, value, kind)

    def record_key_source(self, target: ast.Name, value: ast.expr, kind: int) -> None:
        self.key_bindings.setdefault(target.id, []).append(ReturnedKeyBinding(target.id, target.lineno, SourceByteSpan.require_node(value), kind))

    def flattened_into(self, *slots: ast.expr) -> None:
        for slot in slots:
            if isinstance(slot, ast.JoinedStr) and (name := _flattened_declared_name(slot)) is not None:
                self.flattened.setdefault(self.site(slot), name)

    def nominal_keyed_values(self, module: ParsedModule, repository: SourceProductFlowRepository, keyed_sites: Iterable[KeyedValueSite] | None = None) -> Iterator[NominalKeyedValue]:
        if not (selected := (self.keyed if keyed_sites is None else list(keyed_sites))):
            return
        by_span: dict[SourceByteSpan, list[KeyedValueSite]] = defaultdict(list)
        for value in selected:
            by_span[value.span].append(value)
        for context in repository.source_projection(module).compact.flow_contexts:
            for call in context.flow.calls:
                if (values := by_span.get(call.source_span)) is not None and (value_class := call.target_use.resolve(repository, context).declared_result_class_symbol(repository, context, call)) is not None:
                    yield from (NominalKeyedValue(value, value_class) for value in values)

    def returned_key_comparisons(self, module: ParsedModule, repository: SourceProductFlowRepository, comparisons: Iterable[ComparedKeySite]) -> Iterator[ComparesReturnedKey]:
        by_span: dict[SourceByteSpan, list[ComparedKeySite]] = defaultdict(list)
        for item in comparisons:
            if item.name in self.key_bindings:
                by_span[item.operand_span].append(item)
        if not by_span:
            return
        bindings_by_location: dict[tuple[str, int], list[ReturnedKeyBinding]] = defaultdict(list)
        for bindings in self.key_bindings.values():
            for src in bindings:
                bindings_by_location[src.name, src.line].append(src)
        unique_bindings = {loc: bs[0] for loc, bs in bindings_by_location.items() if len(bs) == 1}
        returned: dict[tuple[str, int], frozenset[str]] = {}
        for context in repository.source_projection(module).compact.flow_contexts:
            calls = {call.source_span: call for call in context.flow.calls}
            for use in context.flow.callable_reference_uses:
                if (items := by_span.get(use.source_span)) is None:
                    continue
                item = items[0]
                if (mutation := repository.local_source_binding_for(context, item.name, use.position)) is None or (binding := unique_bindings.get((item.name, mutation.line))) is None or binding.call_span not in calls:
                    continue
                if binding.kind == _BIND_PAIR:
                    if mutation.kind is not CompactMutationKind.ASSIGNMENT:
                        continue
                elif context.flow.iteration_source_for(item.name, use.position) is not mutation:
                    continue
                target = calls[binding.call_span].target_use.resolve(repository, context)
                for symbol in target.possible_symbols:
                    if not target.declares_symbol(symbol):
                        continue
                    cache_key = (symbol, binding.kind)
                    if (keys := returned.get(cache_key)) is None:
                        producer = repository.flow_context_for_symbol(symbol)
                        out: set[str] = set()
                        for result in (() if producer is None else producer.flow.evaluated_results):
                            if result.destination.use is CompactValueDestinationKind.RETURNED and (vu := result.value_use) is not None:
                                if binding.kind == _BIND_PAIR:
                                    if (pk := vu.value.pair_key) is not None:
                                        out.add(pk)
                                elif binding.kind == _BIND_ITER_PAIR:
                                    out.update(vu.value.iterated_pair_keys)
                                else:
                                    out.update(vu.value.iterated_mapping_keys)
                        keys = frozenset(out)
                        returned[cache_key] = keys
                    for compared in items:
                        if compared.literal in keys:
                            yield ComparesReturnedKey(compared.site, compared.literal, (symbol,))

@dataclass(frozen=True)
class TextSiteFinding(DiffGateFinding):
    site: TextSite
    capability_tags = (CapabilityTag.FAIL_LOUD_CONTRACTS,)
    observation_tags = (ObservationTag.PARTIAL_VIEW,)
    _: KW_ONLY
    _state: tuple[object, ...] = ()
    pattern_id: object = None
    detector_id: str | None = None
    title: object = None
    why: object = None
    capability_gap: object = None
    _fn_summary: object = None
    @property
    def evidence(self): return (self.site.location(self.detector_id),)
    @property
    def summary(self):
        if self._fn_summary is not None: return self._fn_summary(self)
        raise AttributeError('summary')
@dataclass(frozen=True)
class DeclaredNameFlattenedToText(TextSiteFinding):
    site: TextSite
    name: str
    pattern_id = PatternId.DECLARED_NAME_FLATTENED_TO_TEXT
    detector_id = 'declared_name_flattened_to_text'
    title = "Diff writes a declared member's identity into composite text"
    why = "A class's own name joined with other text is a key every consumer must split to recover the class (BOUND-8; Paper1 Thm 3.2)."
    capability_gap = 'carry the member itself (or a record holding it) instead of its name in a string'
    @property
    def summary(self): return f'`{self.name}` is written into a string with other text: `{self.site.text}`. Every reader recovers the member by parsing the string; carry the member or a typed record.'
@dataclass(frozen=True)
class LiteralKeyedFamily(TextSiteFinding):
    site: TextSite
    value_class: str
    key: str
    keys: tuple[str, ...]
    modules: tuple[str, ...]
    pattern_id = PatternId.LITERAL_KEYED_FAMILY
    detector_id = 'literal_keyed_family'
    title = 'Diff adds a literal key to a family spelled as dict keys across modules'
    why = 'One kind of value stored under literal keys in several modules is a family no class declares: each module spells its members, and nothing lists them (MEMB-4; Paper1 Thm 3.2).'
    capability_gap = 'declare the family (one class per key) and let each member build its value'
    @property
    def summary(self): return f'''`["{self.key}"]` holds declared `{self.value_class}` instances: {len(self.keys)} literal keys in {len(self.modules)} modules ({', '.join((f'`{key}`' for key in self.keys[:6]))}). Declare the family.'''
@dataclass(frozen=True)
class ComparesReturnedKey(TextSiteFinding):
    site: TextSite
    literal: str
    returners: tuple[str, ...]
    pattern_id = PatternId.COMPARES_RETURNED_KEY
    detector_id = 'compares_returned_key'
    title = 'Diff compares against a key another function returns'
    why = "A string a function hands out as a key, tested with `==` elsewhere, is a member's identity restated as text: rename the key and the test silently stops matching (IDEN-3)."
    capability_gap = 'give the member a type and ask it, instead of comparing its key'
    @property
    def summary(self): return f'''`{self.site.text}` tests `"{self.literal}"`, a key returned by {', '.join(self.returners[:3])}. Ask the member instead of comparing its key.'''
@dataclass(frozen=True)
class StringIdentityModuleFacts:
    keyed: tuple[KeyedValueSite, ...]
def _string_identity_module_family_collect(parsed_module):
    return [StringIdentityModuleFacts(keyed=tuple(StringIdentitySites.of(parsed_module.module_name, parsed_module).keyed))]
StringIdentityModuleFamily = collected_family('StringIdentityModuleFamily', _string_identity_module_family_collect, item_type=StringIdentityModuleFacts)

def _cached_module_facts(modules: Iterable[ParsedModule]) -> dict[ParsedModule, StringIdentityModuleFacts]:
    if not (module_list := list(modules)):
        return {}
    CollectedFamilyCacheContext.preload_family_batches(module_list, StringIdentityModuleFamily)
    return {module: module.family_batch(StringIdentityModuleFamily).items[0] for module in module_list}

def _filter_resolvable_keyed(module: ParsedModule, keyed_sites: Iterable[KeyedValueSite], scanned_by_name: Mapping[str, ParsedModule]) -> tuple[list[KeyedValueSite], set[ParsedModule]]:
    if not (sites_list := list(keyed_sites)):
        return ([], set())
    defined, by_alias, all_aliases = _module_import_bindings(module)
    kept: list[KeyedValueSite] = []
    needed_mods: set[ParsedModule] = {module}
    for item in sites_list:
        if (root := item.call_root) is None or root in defined:
            kept.append(item)
        elif root in all_aliases:
            if (matched := [scanned_by_name[target] for target in by_alias[root] if target in scanned_by_name]):
                kept.append(item)
                needed_mods.update(matched)
        elif root not in _BUILTIN_NAMES:
            kept.append(item)
    return (kept, needed_mods)

def _scoped_repository(seed_modules: Iterable[ParsedModule], scanned_by_name: Mapping[str, ParsedModule]) -> SourceProductFlowRepository:
    selected: dict[str, ParsedModule] = {m.module_name: m for m in seed_modules}
    for mod in list(selected.values()):
        _, by_alias, _ = _module_import_bindings(mod)
        for targets in by_alias.values():
            for target in targets:
                if (imported := scanned_by_name.get(target)) is not None:
                    selected[imported.module_name] = imported
    return SourceProductFlowRepository(tuple(selected.values()))

def string_identity_written(modules: Iterable[tuple[str, ParsedModule]], changed: frozenset[str], base_sources: Mapping[str, str]) -> tuple[DiffGateFinding, ...]:
    if not changed:
        return ()
    all_modules = list(modules)
    base_lines = {path: frozenset(line.strip() for line in source.splitlines()) for path, source in base_sources.items()}
    def written(site: TextSite) -> bool:
        return site.path in changed and site.text not in base_lines.get(site.path, frozenset())
    changed_sites = [(module, StringIdentitySites.of(path, module)) for path, module in all_modules if path in changed]
    findings: list[DiffGateFinding] = [DeclaredNameFlattenedToText(site, name) for _, sites in changed_sites for site, name in sites.flattened.items() if written(site)]
    unchanged_modules = [(path, module) for path, module in all_modules if path not in changed]
    written_keyed_by_changed = [(module, sites, wks) for module, sites in changed_sites if (wks := [value for value in sites.keyed if written(value.site)])]
    written_compared_by_changed = [(module, sites, [item for item in sites.compared if written(item.site)]) for module, sites in changed_sites]
    scanned_by_name = {module.module_name: module for _, module in all_modules}
    if written_keyed_by_changed:
        changed_keyed_by_path: dict[str, tuple[NominalKeyedValue, ...]] = {}
        target_classes: set[str] = set()
        for module, sites, written_values in written_keyed_by_changed:
            resolvable, seed_mods = _filter_resolvable_keyed(module, written_values, scanned_by_name)
            if resolvable and (resolved := tuple(sites.nominal_keyed_values(module, _scoped_repository(seed_mods, scanned_by_name), resolvable))):
                changed_keyed_by_path[sites.path] = resolved
                target_classes.update(kv.value_class for kv in resolved)
        if target_classes:
            keys_by_class: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
            for module, sites in changed_sites:
                if sites.keyed:
                    resolvable, seed_mods = _filter_resolvable_keyed(module, sites.keyed, scanned_by_name)
                    if resolvable:
                        for keyed in sites.nominal_keyed_values(module, _scoped_repository(seed_mods, scanned_by_name), resolvable):
                            if keyed.value_class in target_classes:
                                keys_by_class[keyed.value_class][keyed.value.key].add(sites.path)
            unchanged_facts = _cached_module_facts(module for _, module in unchanged_modules)
            for path, module in unchanged_modules:
                if (facts := unchanged_facts[module]).keyed:
                    resolvable, seed_mods = _filter_resolvable_keyed(module, tuple(KeyedValueSite(item.key, TextSite(path, item.site.line, item.site.text), item.span, item.call_root) for item in facts.keyed), scanned_by_name)
                    if resolvable:
                        for keyed in StringIdentitySites(path, [], resolvable, [], {}).nominal_keyed_values(module, _scoped_repository(seed_mods, scanned_by_name), resolvable):
                            if keyed.value_class in target_classes:
                                keys_by_class[keyed.value_class][keyed.value.key].add(path)
            for _, sites in changed_sites:
                for keyed in changed_keyed_by_path.get(sites.path, ()):
                    family = keys_by_class[keyed.value_class]
                    if len((spread := sorted({path for paths in family.values() for path in paths}))) >= 2:
                        findings.append(LiteralKeyedFamily(keyed.value.site, keyed.value_class, keyed.value.key, tuple(sorted(family)), tuple(spread)))
    for module, sites, comparisons in written_compared_by_changed:
        if (candidates := [item for item in comparisons if item.name in sites.key_bindings]):
            findings.extend(sites.returned_key_comparisons(module, _scoped_repository((module,), scanned_by_name), candidates))
    return tuple(findings)
