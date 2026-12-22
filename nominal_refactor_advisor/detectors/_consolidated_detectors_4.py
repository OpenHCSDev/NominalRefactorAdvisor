from __future__ import annotations
import ast
import re
from collections import defaultdict
from collections.abc import Callable, Iterator, Mapping, Sequence
from nominal_refactor_advisor.ast_field_decoders import optional_values
from nominal_refactor_advisor.ast_projection import ExpressionReference, visit_children
from nominal_refactor_advisor.ast_tools import CollectedFamily, CollectedFamilyCacheContext, ParsedModule, ParsedModuleSet, PythonSourcePathPolicy, collect_family_items, suspend_cyclic_gc
from nominal_refactor_advisor.class_families.declarative import declare_record
from nominal_refactor_advisor.class_index import CompactClassFamilyIndex, CompactClassReferenceResolver, CompactIndexedClass, CompactModuleClassProjection, CompactModuleClassProjectionFamily
from nominal_refactor_advisor.class_references import ClassReferenceRole
from nominal_refactor_advisor.class_symbols import ClassSymbolResolutionAuthority
from nominal_refactor_advisor.codemod_authority_claims import ast_target_authority_claim_from_target
from nominal_refactor_advisor.codemod_runtime import FindingRecipeEvaluation, RefactorRecipe
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext, ResolvedClassTarget
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.collection_algebra import sorted_tuple
from nominal_refactor_advisor.declared_receivers import DeclaredReceiverTyping
from nominal_refactor_advisor.descriptor_algebra import AliasProperty
from nominal_refactor_advisor.detectors._base import CandidateFindingRenderer, CompactClassIndexMultiProjectionDetector, CompactClassRepositoryCandidateDetector, CompactClassRepositoryContext, CompactProjectionGroups, DetectorConfig, FocusedCompactScopeContext, IssueDetector, finding_spec_template, high_confidence_spec
from nominal_refactor_advisor.detectors._relocation_escapes import FileScopedEscapeDetector, is_test_module_path
from nominal_refactor_advisor.detectors._restated_facts import RestatedFact, SingleFamilyRestatedFactDetector, _listed
from nominal_refactor_advisor.foreign_family import FunctionDefinition
from nominal_refactor_advisor.installed_source import InstalledModule
from nominal_refactor_advisor.models import HierarchyCandidateMetrics, RefactorFinding
from nominal_refactor_advisor.needed_input import NeededInput
from nominal_refactor_advisor.observation_shapes import DetailNamedSite, RestatingSite
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.probe_owner import ProbeOwner, ProbeOwnerResolver
from nominal_refactor_advisor.refactor_concepts import NominalBoundaryConcept
from nominal_refactor_advisor.refactors.finding_recipes import FindingRecipeActionKey, FindingRecipeSynthesizer
from nominal_refactor_advisor.refactors.mapping_read_decode import dataclass_field_properties
from nominal_refactor_advisor.refactors.severed_cooperative_super import _is_abstract_method
from nominal_refactor_advisor.refactors.sibling_override_block import ExtractSiblingOverrideBlockOperation, SiblingBlockOccurrenceSpec, SiblingOverrideBlockSite, _chained_blocks_in_method, _module_global_names
from nominal_refactor_advisor.relocation_escape_observations import ScanModule, ScanSiteFamily
from nominal_refactor_advisor.restated_fact_observations import NestedClassSiteFamily, RestatingSiteFamily, RestatingSiteModule, imported_module_names
from nominal_refactor_advisor.semantic_descent import SemanticAuthorityKind
from nominal_refactor_advisor.semantic_match import iter_ast_nodes, name_id
from nominal_refactor_advisor.source_location import SourceLocation
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag
from nominal_refactor_advisor.value_expression import CompactValueExpression
from pathlib import Path

_DESCRIPTOR_DECORATORS = frozenset({'property', 'abstractmethod', 'setter', 'getter', 'deleter'})
_CLASS_LEVEL_ANNOTATIONS = frozenset({'ClassVar', 'InitVar'})
ClassBindingSite = declare_record('ClassBindingSite', [('class_symbol', 'str'), ('unbound_field', 'bool'), ('descriptor', 'bool')], _bases=(DetailNamedSite, RestatingSite))
ClassBindingModule = declare_record('ClassBindingModule', [('sites', 'tuple[ClassBindingSite, ...]')], _bases=(RestatingSiteModule,))
ShadowedFieldSite = declare_record('ShadowedFieldSite', [('field', 'ClassBindingSite'), ('descriptor', 'ClassBindingSite')])
def _decorator_called_name(dec: ast.expr) -> str:
    match dec:
        case ast.Name(id=n) | ast.Attribute(attr=n) | ast.Call(func=ast.Name(id=n) | ast.Attribute(attr=n)): return n
    return ExpressionReference.decoded(dec).called_name
def _annotation_leaf(node: ast.expr) -> str:
    while isinstance(node, ast.Subscript): node = node.value
    match node:
        case ast.Name(id=n) | ast.Attribute(attr=n): return n
        case ast.Constant(value=str(text)): return text.partition('[')[0].rpartition('.')[2]
    return ExpressionReference.decoded(node).called_name
class ClassBindingProjectionFamily(NestedClassSiteFamily[ClassBindingModule]):
    item_type = ClassBindingModule
    focused_report_local_only = False
    @classmethod
    def class_sites(cls, parsed_module: ParsedModule, node: ast.ClassDef, qualname: tuple[str, ...]) -> Iterator[ClassBindingSite]:
        cls_sym = f"{parsed_module.module_name}.{'.'.join(qualname)}"
        decs = node.decorator_list
        owns_fields = any((isinstance(d, ast.Call) and _decorator_called_name(d) == 'dataclass' and any((kw.arg == 'slots' and isinstance(kw.value, ast.Constant) and kw.value.value is True for kw in d.keywords)) for d in decs))
        deletes_fields = bool(decs) and any((_decorator_called_name(d) == 'dataclass' for d in decs)) and not owns_fields
        def _site(name: str, ln: int, *, unbound: bool=False, desc: bool=False) -> ClassBindingSite: return ClassBindingSite(file_path=parsed_module.file_path, lineno=ln, symbol=f'{cls_sym}.{name}', group=cls_sym, detail=(name,), class_symbol=cls_sym, unbound_field=unbound, descriptor=desc)
        for stmt in node.body:
            match stmt:
                case ast.AnnAssign(target=ast.Name(id=name), annotation=ann):
                    yield _site(name, stmt.lineno, unbound=_annotation_leaf(ann) not in _CLASS_LEVEL_ANNOTATIONS and deletes_fields and not dataclass_field_properties(stmt)[0])
                case ast.Assign(targets=tgts):
                    for t in tgts:
                        if isinstance(t, ast.Name): yield _site(t.id, stmt.lineno)
                case ast.FunctionDef(name=name, decorator_list=sdecs) | ast.AsyncFunctionDef(name=name, decorator_list=sdecs):
                    yield _site(name, stmt.lineno, desc=bool(sdecs) and any((_decorator_called_name(d) in _DESCRIPTOR_DECORATORS for d in sdecs)))
def _shadowed_fields(class_index: CompactClassFamilyIndex, binding_modules: Sequence[ClassBindingModule]) -> Iterator[ShadowedFieldSite]:
    bindings: dict[tuple[str, str], ClassBindingSite] = {}
    for m in binding_modules:
        for s in m.sites: bindings.setdefault((s.class_symbol, s.name), s)
    authority = class_index.declared_mro_authority
    for (cls_sym, name), fsite in sorted(bindings.items()):
        if fsite.unbound_field and cls_sym in class_index.classes_by_symbol:
            for anc in authority.lookup_prefix(cls_sym)[1:]:
                if (b := bindings.get((anc.symbol, name))) is None: continue
                if b.descriptor: yield ShadowedFieldSite(fsite, b)
                if not b.unbound_field: break
class DataclassFieldShadowedByDescriptorDetector(CompactClassIndexMultiProjectionDetector):
    detector_id = 'dataclass_field_shadowed_by_descriptor'
    supports_focused_report_scope = True
    module_projection_families = (ClassBindingProjectionFamily, CompactModuleClassProjectionFamily)
    finding_spec = finding_spec_template(PatternId.DATACLASS_FIELD_SHADOWED_BY_DESCRIPTOR, 'Dataclass field hidden by an inherited property or abstract member (FAIL-LOUD)', "A dataclass field with no default leaves no class attribute, because `@dataclass` deletes it, so an ancestor's property or abstract member under the same name is what the class carries: construction fails on a setter-less property, or the class stays abstract and cannot be instantiated.", "declare the shared fact on the base as what every member is: a field (members redeclare it as their own), or type the base's consumer by its receiver instead of declaring an abstract property", 'dataclass member redeclaring as a no-default field a name its base declares as a property or abstract member', (CapabilityTag.FAIL_LOUD_CONTRACTS, CapabilityTag.MRO_ORDERING), (ObservationTag.CLASS_FAMILY,))
    @classmethod
    def focused_context_modules_by_family(cls, scope_context: FocusedCompactScopeContext) -> dict[type[CollectedFamily], frozenset[str] | None]:
        tmods = scope_context.target_items_by_family.get(ClassBindingProjectionFamily, ())
        cands = {s.class_symbol for m in tmods for s in m.sites if s.unbound_field}  # type: ignore[attr-defined]
        ci = scope_context.class_index
        for dcls in {s.class_symbol for m in tmods for s in m.sites if s.descriptor}: cands.update(ci.descendant_symbols(dcls))  # type: ignore[attr-defined]
        if not cands: return {}
        authority = ci.declared_mro_authority
        needed = set(cands)
        for fcls in cands:
            if fcls in ci.classes_by_symbol: needed.update((a.symbol for a in authority.lookup_prefix(fcls)[1:]))
        return {ClassBindingProjectionFamily: scope_context.module_names_for_symbols(needed)}
    def _findings_from_compact_projection_groups_context(self, projections_by_family: CompactProjectionGroups, context: object | None, config: DetectorConfig) -> list[RefactorFinding]:
        return [self.build_finding(f'`{s.field.symbol}` is a dataclass field with no default, so `@dataclass` deletes its class attribute and `{s.descriptor.symbol}`, a property or abstract member, is what the class carries: construction assigns through a setter-less property or the class stays abstract.', (s.field.location, s.descriptor.location)) for s in _shadowed_fields(CompactClassFamilyIndex.require(context), ClassBindingProjectionFamily.modules_in(projections_by_family))]
def _rebound_classes(body: Sequence[ast.stmt], scope: str) -> Iterator[tuple[str, ast.ClassDef, ast.ClassDef]]:
    first_by_name: dict[str, ast.ClassDef] = {}
    for stmt in body:
        if not isinstance(stmt, ast.ClassDef): continue
        if (first := first_by_name.setdefault(stmt.name, stmt)) is not stmt: yield (scope, first, stmt)
        yield from _rebound_classes(stmt.body, f'{scope}.{stmt.name}')
class DuplicateClassDeclarationSiteFamily(RestatingSiteFamily):
    @classmethod
    def sites(cls, parsed_module: ParsedModule) -> Iterator[RestatingSite]:
        if is_test_module_path(parsed_module.file_path): return
        for scope, first, second in _rebound_classes(parsed_module.module.body, parsed_module.module_name):
            yield RestatingSite(file_path=parsed_module.file_path, lineno=second.lineno, symbol=f'{scope}.{second.name}', group=f'{parsed_module.file_path}:{second.lineno}:{second.name}', detail=(str(first.lineno), 'identical' if ast.dump(first) == ast.dump(second) else 'different'))
class DuplicateClassDeclarationDetector(SingleFamilyRestatedFactDetector):
    module_projection_family = DuplicateClassDeclarationSiteFamily
    restated = RestatedFact(fact='the class this name binds in this module or class body', owner='one `class` statement per name in a body', factoring='Delete the copy the name no longer reaches, merging any difference into the one that stays.')
    finding_spec = restated.spec(PatternId.DUPLICATE_CLASS_DECLARATION, 'Class name declared twice in one body', 'delete the shadowed copy and keep one `class` statement per name', 'a `class` statement rebinding a name an earlier `class` statement of the same body bound', (CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.FAIL_LOUD_CONTRACTS), (ObservationTag.CLASS_FAMILY,))
    def describe(self, sites: Sequence[RestatingSite], context: None) -> str:
        site = sites[0]
        first_line, sameness = site.detail
        return f'`{site.symbol}` at line {site.lineno} rebinds the class declared at line {first_line} of the same body ({sameness} body); the earlier class is unreachable by its name, so edits to it are dead. Delete one copy.'
_PARSE_METHOD_NAMES = frozenset({'parse', 'from_str', 'from_string', 'from_text', 'decode_str', 'parse_str', 'parse_string'})
_PARSE_CALL_TOKENS = tuple((f'.{name}(' for name in sorted(_PARSE_METHOD_NAMES)))
_PARSE_ARG_KEYWORDS = frozenset({'text', 'raw', 'spec', 'source', 'program', 'expr'})
_FACTORY_PREFIXES = ('sample_', 'from_', 'build_', 'create_', 'make_', 'default_')
_CALL_ASSEMBLY_LABELS: dict[str, str] = {'join': 'str.join', 'format': 'str.format'}
FormatThenParseSite = declare_record('FormatThenParseSite', [('module_name', 'str'), ('enclosing_class_symbol', 'str'), ('receiver_parts', 'tuple[str, ...]'), ('parse_method', 'str'), ('assembly_kind', 'str')], _bases=(RestatingSite,))
FormatThenParseModule = declare_record('FormatThenParseModule', [('sites', 'tuple[FormatThenParseSite, ...]')], _bases=(RestatingSiteModule,))
def _is_str_const(node: ast.AST) -> bool: return isinstance(node, ast.Constant) and isinstance(node.value, str)
def _string_assembly_kind(node: ast.AST, assembled_locals: frozenset[str]) -> str:
    match node:
        case ast.JoinedStr(): return 'f-string'
        case ast.Name(id=nid): return 'local-formatted-string' if nid in assembled_locals else ''
        case ast.BinOp(op=ast.Mod(), left=left): return '%-format' if _is_str_const(left) else ''
        case ast.BinOp(op=ast.Add(), left=left, right=right):
            ll, rl = (_is_str_const(left), _is_str_const(right))
            return '' if ll and rl else 'str-concat' if ll or rl or _string_assembly_kind(left, frozenset()) or _string_assembly_kind(right, frozenset()) else ''
        case ast.Call(func=ast.Attribute(value=val, attr=attr)) if (label := _CALL_ASSEMBLY_LABELS.get(attr)):
            return label if _is_str_const(val) or (attr == 'join' and _string_assembly_kind(val, assembled_locals)) else ''
        case _: return ''
def _scan_function_body(body: Sequence[ast.stmt], *, parsed_module: ParsedModule, scope_symbol: str, enclosing_class_symbol: str, out: list[FormatThenParseSite]) -> None:
    assembled_locals: set[str] = set()
    def _track(target: ast.expr, value: ast.expr) -> None:
        if not (ident := ExpressionReference.decoded(target).identifier): return
        if _string_assembly_kind(value, frozenset(assembled_locals)): assembled_locals.add(ident)
        else: assembled_locals.discard(ident)
    def _visit(node: ast.AST) -> None:
        match node:
            case ast.Assign(targets=targets, value=val):
                _visit(val)
                if len(targets) == 1: _track(targets[0], val)
            case ast.AnnAssign(target=target, value=val) if val is not None:
                _visit(val)
                _track(target, val)
            case ast.Call(func=ast.Attribute(value=recv, attr=attr), args=args, keywords=kws) if attr in _PARSE_METHOD_NAMES:
                arg_expr = args[0] if args else next((kw.value for kw in kws if kw.arg and kw.arg in _PARSE_ARG_KEYWORDS), None)
                if arg_expr is not None and (parts := ExpressionReference.decoded(recv).attribute_chain) and (asm := _string_assembly_kind(arg_expr, frozenset(assembled_locals))):
                    out.append(FormatThenParseSite(file_path=parsed_module.file_path, lineno=node.lineno, symbol=scope_symbol, group='.'.join((*parts, attr)), detail=(asm, attr), module_name=parsed_module.module_name, enclosing_class_symbol=enclosing_class_symbol, receiver_parts=parts, parse_method=attr, assembly_kind=asm))
                visit_children(node, _visit)
            case ast.FunctionDef() | ast.AsyncFunctionDef() | ast.ClassDef(): return
            case _: visit_children(node, _visit)
    for stmt in body: _visit(stmt)
class FormatThenParseProjectionFamily(RestatingSiteFamily[FormatThenParseModule]):
    item_type = FormatThenParseModule
    focused_report_local_only = False
    @classmethod
    def sites(cls, parsed_module: ParsedModule) -> Iterator[FormatThenParseSite]:
        if PythonSourcePathPolicy.is_test_path(Path(parsed_module.file_path)) or not any((tok in parsed_module.source for tok in _PARSE_CALL_TOKENS)): return
        out: list[FormatThenParseSite] = []
        def _walk(stmts: Sequence[ast.stmt], class_stack: list[str], scope_stack: list[str]) -> None:
            for node in stmts:
                if isinstance(node, ast.ClassDef):
                    class_stack.append(node.name); scope_stack.append(node.name)
                    _walk(node.body, class_stack, scope_stack)
                    scope_stack.pop(); class_stack.pop()
                elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    scope_stack.append(node.name)
                    _scan_function_body(node.body, parsed_module=parsed_module, scope_symbol='.'.join(scope_stack), enclosing_class_symbol=f"{parsed_module.module_name}.{'.'.join(class_stack)}" if class_stack else '', out=out)
                    _walk(node.body, class_stack, scope_stack)
                    scope_stack.pop()
                elif isinstance(node, (ast.If, ast.Try, ast.TryStar, ast.With, ast.AsyncWith, ast.For, ast.AsyncFor, ast.While, ast.Match)):
                    for child in ast.iter_child_nodes(node):
                        if isinstance(child, ast.stmt): _walk((child,), class_stack, scope_stack)
                        elif isinstance(child, (ast.ExceptHandler, ast.match_case)): _walk(child.body, class_stack, scope_stack)
        _walk(parsed_module.module.body, [], [])
        yield from out
class FormatThenParseDetector(CompactClassIndexMultiProjectionDetector, IssueDetector):
    supports_focused_report_scope = True
    @classmethod
    def focused_context_modules_by_family(cls, scope_context: FocusedCompactScopeContext) -> dict[type[CollectedFamily], frozenset[str] | None]:
        has_target_sites = any((isinstance(item, FormatThenParseModule) and bool(item.sites) for item in scope_context.target_items_by_family.get(FormatThenParseProjectionFamily, ())))
        has_target_parse_class = any((indexed.file_path in scope_context.target_file_paths and any((m in _PARSE_METHOD_NAMES for m in indexed.method_names)) for indexed in scope_context.class_index.classes_by_symbol.values()))
        return {} if not has_target_sites and not has_target_parse_class else {FormatThenParseProjectionFamily: scope_context.target_module_names} if not has_target_parse_class else {FormatThenParseProjectionFamily: scope_context.target_module_names | frozenset((mod_name for mod_name, src in scope_context.sources_by_mod.items() if any((tok in src for tok in _PARSE_CALL_TOKENS))))}
    module_projection_families = (FormatThenParseProjectionFamily, CompactModuleClassProjectionFamily)
    finding_spec = finding_spec_template(PatternId.FORMAT_THEN_PARSE, 'Structured values formatted to string solely to parse back into an owned class (BOUND-4)', "Formatting in-memory values into an f-string, `str.join`, `str.format`, or concatenation solely to pass into a same-repository `.parse`/`.from_str` decoder destroys structure and bypasses the type's structured constructors or parametric factories (Paper1 §2; BOUND-4).", 'call or declare a structured/parametric constructor on the target class directly instead of formatting and re-parsing a DSL string', 'call to `.parse`/`.from_str`/`.from_string` on a repository-indexed class with a dynamically assembled string argument', (CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.PROVENANCE), (ObservationTag.ATTRIBUTE_PROBE,))
    def _findings_from_compact_projection_groups_context(self, projections_by_family: CompactProjectionGroups, context: object | None, config: DetectorConfig) -> list[RefactorFinding]:
        class_index = CompactClassFamilyIndex.require(context)
        class_resolver = CompactClassReferenceResolver.from_index(CompactModuleClassProjectionFamily.modules_in(projections_by_family), class_index)
        findings: list[RefactorFinding] = []
        for mod in FormatThenParseProjectionFamily.modules_in(projections_by_family):
            for site in mod.sites:
                if not (resolved := class_resolver.symbol_for(module_name=site.module_name, reference_parts=site.receiver_parts)) or resolved not in class_index.classes_by_symbol or (site.enclosing_class_symbol and (resolved == site.enclosing_class_symbol or resolved in class_index.ancestor_symbols(site.enclosing_class_symbol))): continue
                target_decl = class_index.classes_by_symbol[resolved]
                structured_factories = sorted((m for m in target_decl.method_names if not m.startswith('_') and m not in _PARSE_METHOD_NAMES and m.startswith(_FACTORY_PREFIXES)))
                factory_hint = f"; `{target_decl.simple_name}` already exposes structured factories ({', '.join((f'`{name}`' for name in structured_factories[:5]))})" if structured_factories else ''
                findings.append(self.build_finding(f'`{site.symbol}` builds a {site.assembly_kind} and passes it straight into `{target_decl.qualname}.{site.parse_method}(...)` (`{resolved}`, BOUND-4){factory_hint} — construct `{target_decl.simple_name}` directly from structured values.', (SourceLocation(site.file_path, site.lineno, site.symbol), SourceLocation(target_decl.file_path, target_decl.line, target_decl.qualname))))
        return findings
_DIRECT_SYNC_ATTRS = frozenset({'item', 'tolist', 'cpu', 'numpy'})
_DEFERRED_SUFFIXES = ('_tensor', '_tensors', '_deferred')
SyncSiblingFacts = declare_record('SyncSiblingFacts', [('sibling_map', 'tuple[tuple[str, str], ...]')])
def _has_backward_call(stmts: Sequence[ast.stmt]) -> bool:
    stack: list[ast.AST] = list(stmts)
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda, ast.For, ast.AsyncFor, ast.While)): continue
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == 'backward': return True
        stack.extend(ast.iter_child_nodes(node))
    return False
def _scan_hot_loops(root: ast.AST, parsed_module: ParsedModule) -> list[RestatingSite]:
    seen_direct: set[tuple[int, str]] = set()
    seen_discarded: set[tuple[int, str]] = set()
    sites: list[RestatingSite] = []
    def _scan_body(stmts: Sequence[ast.stmt], has_backward: bool) -> None:
        def _walk(node: ast.AST) -> None:
            match node:
                case ast.If() | ast.For() | ast.AsyncFor() | ast.While() | ast.FunctionDef() | ast.AsyncFunctionDef() | ast.ClassDef(): return
                case ast.Expr(value=ast.Call(func=ast.Attribute(attr=attr)) as call) if has_backward and not attr.startswith('_'):
                    if (key := (call.lineno, attr)) not in seen_discarded:
                        seen_discarded.add(key)
                        sites.append(HotLoopDeviceSyncSiteFamily.site(parsed_module, call, attr, attr, (ast.unparse(call),)))
                    _walk(call)
                case ast.Call(func=ast.Attribute(value=recv, attr=attr)) as call:
                    tag = 'cuda.synchronize' if attr == 'synchronize' and ExpressionReference.decoded(recv).terminal_name == 'cuda' else attr if has_backward and attr in _DIRECT_SYNC_ATTRS else ''
                    if tag and (key := (call.lineno, tag)) not in seen_direct:
                        seen_direct.add(key)
                        sites.append(HotLoopDeviceSyncSiteFamily.site(parsed_module, call, tag, '', (ast.unparse(call),)))
                    visit_children(call, _walk)
                case _: visit_children(node, _walk)
        for item in stmts: _walk(item)
    def _visit(node: ast.AST) -> None:
        if isinstance(node, (ast.For, ast.AsyncFor, ast.While)): _scan_body(node.body, _has_backward_call(node.body))
        visit_children(node, _visit)
    _visit(root)
    return sites
class HotLoopDeviceSyncSiteFamily(ScanSiteFamily[RestatingSite, SyncSiblingFacts]):
    item_type = ScanModule
    @classmethod
    def facts(cls, parsed_module: ParsedModule) -> SyncSiblingFacts:
        if 'class ' not in (source := parsed_module.source) or not any((suffix in source for suffix in _DEFERRED_SUFFIXES)): return SyncSiblingFacts(())
        pairs: set[tuple[str, str]] = set()
        for node in iter_ast_nodes(parsed_module.module, ast.ClassDef):
            methods = {fn.name for fn in FunctionDefinition.within(node.body) if not fn.name.startswith('_')}
            for name in methods: pairs.update(((name, f'{node.name}.{sibling}') for suffix in _DEFERRED_SUFFIXES if (sibling := f'{name}{suffix}') in methods))
        return SyncSiblingFacts(tuple(sorted(pairs)))
    @classmethod
    def sites(cls, parsed_module: ParsedModule) -> Iterator[RestatingSite]:
        if is_test_module_path(parsed_module.file_path) or ('synchronize' not in (source := parsed_module.source) and 'backward' not in source): return
        yield from _scan_hot_loops(parsed_module.module, parsed_module)
class HotLoopDeviceSyncDetector(FileScopedEscapeDetector[RestatingSite, SyncSiblingFacts, dict[str, tuple[str, ...]]]):
    module_projection_family = HotLoopDeviceSyncSiteFamily
    supports_focused_report_scope = True
    @classmethod
    def focused_context_modules_by_family(cls, scope_context: FocusedCompactScopeContext) -> Mapping[type[CollectedFamily], frozenset[str] | None] | None:
        if not (target_sites := tuple((site for item in scope_context.target_items_by_family.get(HotLoopDeviceSyncSiteFamily, ()) if isinstance(item, ScanModule) for site in item.sites))): return {}
        if not (needed_groups := frozenset((site.group for site in target_sites if site.group))): return {HotLoopDeviceSyncSiteFamily: scope_context.target_module_names}
        req_mods = set(scope_context.target_module_names)
        for mod_name, source in scope_context.sources_by_mod.items():
            if mod_name not in req_mods and 'class ' in source and any((suffix in source for suffix in _DEFERRED_SUFFIXES)) and any((name in source for name in needed_groups)): req_mods.add(mod_name)
        return {HotLoopDeviceSyncSiteFamily: frozenset(req_mods)}
    def joined(self, modules: Sequence[ScanModule[RestatingSite, SyncSiblingFacts]]) -> dict[str, tuple[str, ...]]:
        siblings: dict[str, set[str]] = {}
        for module in modules:
            for method_name, sibling_label in module.facts.sibling_map: siblings.setdefault(method_name, set()).add(sibling_label)
        return {name: tuple(sorted(labels)) for name, labels in siblings.items()}
    def restates(self, site: RestatingSite, context: dict[str, tuple[str, ...]]) -> bool: return not site.group or site.group in context
    restated = RestatedFact(fact='This training/step loop stalls the accelerator every iteration with an unguarded host-device synchronization (`.item()`, `.tolist()`, `.cpu()`, `.numpy()`, `cuda.synchronize()`, or a discarded sync call whose class already provides a `*_tensor`/`*_deferred` sibling), starving the GPU pipeline (IMPL-13).', owner="Deferred metric accumulation belongs on-device in scalar GPU tensors (or the class's `*_tensor`/`*_deferred` method) with one batched flush on logging cadence or post-step.", factoring='Keep scalar tensors on device inside the hot loop, call the `*_tensor`/`*_deferred` sibling instead of discarding the sync call, and flush once behind the logging cadence. Template: `step_sum = step_sum + loss.detach().float(); grad_norm_t = descent.end_tensor()` inside the loop, then `if step % report_every == 0: vals = torch.stack((step_sum, grad_norm_t)).tolist()`.')
    finding_spec = restated.spec(PatternId.HOT_LOOP_DEVICE_SYNC, 'Unguarded host-device sync inside training or step loop', 'on-device tensor accumulation with cadence-gated host flush', 'training loop calls `.item()`/`.tolist()`/`.cpu()`/`cuda.synchronize()` or discards a sync call with a `*_tensor`/`*_deferred` sibling', (CapabilityTag.PROVENANCE, CapabilityTag.FAIL_LOUD_CONTRACTS), (ObservationTag.PARTIAL_VIEW, ObservationTag.DATAFLOW_ROOT))
    def describe(self, sites: Sequence[RestatingSite], context: dict[str, tuple[str, ...]]) -> str:
        return f"{len(sites)} unguarded host-device sync(s) inside training/step loop: {_listed((f'`{site.detail[0]}` (use `{"/".join(alts)}`)' if (alts := context.get(site.group, ())[:2]) else f'`{site.detail[0]}`' for site in sites))} — stalls the GPU every step."
ClassContractSite = declare_record('ClassContractSite', [('abstract', 'tuple[str, ...]'), ('declared', 'tuple[str, ...]'), ('read', 'tuple[str, ...]')], _bases=(RestatingSite,), namespace={'class_symbol': AliasProperty[str]('group'), 'name': property(lambda self: self.group.rpartition('.')[2]), 'states': property(lambda self: frozenset((*self.abstract, *self.declared, *self.read)))})
DispatchCopySite = declare_record('DispatchCopySite', [('owner_module', 'str'), ('owner', 'str'), ('method', 'str'), ('arms', 'int')], _bases=(RestatingSite,), namespace={'foreign_owner': lambda self: f'{self.owner_module}.{self.owner}.{self.method}'})
ClassContractModule = declare_record('ClassContractModule', [('sites', 'tuple[ClassContractSite, ...]'), ('imported_modules', 'tuple[str, ...]', ()), ('dispatch_copies', 'tuple[DispatchCopySite, ...]', ())], _bases=(RestatingSiteModule,))
_MIN_LADDER_ARMS = 3
class ClassContractProjectionFamily(NestedClassSiteFamily[ClassContractModule]):
    item_type = ClassContractModule
    focused_report_local_only = False
    @classmethod
    def build_module(cls, parsed_module: ParsedModule, sites: tuple[ClassContractSite, ...]) -> ClassContractModule:
        return ClassContractModule(module_name=parsed_module.module_name, sites=sites, imported_modules=tuple(sorted({node.module for node in ast.walk(parsed_module.module) if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module})), dispatch_copies=tuple(cls._dispatch_copies(parsed_module)))
    @staticmethod
    def _dispatch_copies(parsed_module: ParsedModule) -> Iterator[DispatchCopySite]:
        imported_from = {alias.asname or alias.name: node.module for node in parsed_module.module.body if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module for alias in node.names}
        for function in parsed_module.module.body:
            if not isinstance(function, ast.FunctionDef) or (arms := sum((1 for statement in function.body if isinstance(statement, ast.If) and isinstance(statement.body[-1], ast.Return)))) < _MIN_LADDER_ARMS: continue
            words = frozenset(function.name.strip('_').split('_'))
            for node in ast.walk(function):
                match node:
                    case ast.Call(func=ast.Attribute(value=ast.Name(id=owner), attr=method)) if owner in imported_from and method in words:
                        symbol = f'{parsed_module.module_name}.{function.name}'
                        yield DispatchCopySite(file_path=parsed_module.file_path, lineno=function.lineno, symbol=symbol, group=symbol, detail=(owner, method), owner_module=imported_from[owner], owner=owner, method=method, arms=arms)
                        break
    @classmethod
    def class_sites(cls, parsed_module: ParsedModule, node: ast.ClassDef, qualname: tuple[str, ...]) -> Iterator[ClassContractSite]:
        symbol = f"{parsed_module.module_name}.{'.'.join(qualname)}"
        functions = [member for member in node.body if isinstance(member, ast.FunctionDef | ast.AsyncFunctionDef)]
        yield ClassContractSite(file_path=parsed_module.file_path, lineno=node.lineno, symbol=symbol, group=symbol, detail=(node.name,), abstract=tuple(sorted({f.name for f in functions if _is_abstract_method(f)})), declared=tuple(sorted({f.name for f in functions if not _is_abstract_method(f)})), read=tuple(sorted({attribute.attr for attribute in ast.walk(node) if isinstance(attribute, ast.Attribute) and isinstance(attribute.ctx, ast.Load)})))
ParallelContractSite = declare_record('ParallelContractSite', [('repo', 'ClassContractSite'), ('foreign', 'ClassContractSite')])
def _foreign_classes(module_name: str) -> tuple[ClassContractSite, ...]: return () if (found := InstalledModule.family_items(module_name, ClassContractProjectionFamily)) is None else tuple((site for module in found for site in module.sites))
def _parallel_contracts(class_index: CompactClassFamilyIndex, contract_modules: Sequence[ClassContractModule]) -> Iterator[ParallelContractSite]:
    scanned = frozenset((module.module_name for module in contract_modules))
    repo_sites = {site.class_symbol: site for module in contract_modules for site in module.sites}
    authority = class_index.declared_mro_authority
    abstract_by_imported: dict[str, tuple[ClassContractSite, ...]] = {}
    for module in contract_modules:
        if not module.sites: continue
        foreign_by_name: dict[str, list[ClassContractSite]] = {}
        for imported in module.imported_modules:
            if imported in scanned: continue
            if (abstract_foreign := abstract_by_imported.get(imported)) is None:
                abstract_foreign = tuple((foreign for foreign in _foreign_classes(imported) if foreign.abstract))
                abstract_by_imported[imported] = abstract_foreign
            for foreign in abstract_foreign: foreign_by_name.setdefault(foreign.name, []).append(foreign)
        if not foreign_by_name: continue
        for site in module.sites:
            if site.name not in foreign_by_name: continue
            family = (site.class_symbol, *class_index.descendant_symbols(site.class_symbol))
            stated = frozenset().union(*(repo_sites[symbol].states for symbol in family if symbol in repo_sites))
            ancestors = frozenset((declaration.symbol for declaration in authority.lookup_prefix(site.class_symbol)))
            for foreign in foreign_by_name[site.name]:
                if foreign.class_symbol not in ancestors and frozenset(foreign.abstract) <= stated: yield ParallelContractSite(site, foreign)
def _dispatch_copies(contract_modules: Sequence[ClassContractModule]) -> Iterator[DispatchCopySite]:
    scanned = frozenset((module.module_name for module in contract_modules))
    for module in contract_modules:
        for copy in module.dispatch_copies:
            if copy.owner_module not in scanned: yield copy
class ParallelForeignContractDetector(CompactClassIndexMultiProjectionDetector):
    detector_id = "parallel_foreign_contract"
    module_projection_families = (ClassContractProjectionFamily, CompactModuleClassProjectionFamily)
    supports_focused_report_scope = True
    @classmethod
    def focused_context_modules_by_family(
        cls,
        scope_context: FocusedCompactScopeContext,
    ) -> dict[type[CollectedFamily], frozenset[str] | None]:
        target_contracts = scope_context.target_items_by_family.get(
            ClassContractProjectionFamily, ()
        )
        if not target_contracts: return {}
        scanned = frozenset(scope_context.sources_by_mod)
        class_index = scope_context.class_index
        classes = class_index.classes_by_symbol
        extra_mods: set[str] = set()
        has_match = False
        for module in target_contracts:
            if any(
                copy.owner_module not in scanned
                for copy in module.dispatch_copies  # type: ignore[attr-defined]
            ):
                has_match = True
            foreign_names: set[str] = set()
            for imported in module.imported_modules:  # type: ignore[attr-defined]
                if imported in scanned: continue
                for foreign in _foreign_classes(imported):
                    if foreign.abstract: foreign_names.add(foreign.name)
            if not foreign_names: continue
            for site in module.sites:  # type: ignore[attr-defined]
                if site.name not in foreign_names: continue
                has_match = True
                for desc in class_index.descendant_symbols(site.class_symbol):
                    desc_cls = classes.get(desc)
                    if desc_cls is not None: extra_mods.add(desc_cls.module_name)
        if not has_match: return {}
        return {
            ClassContractProjectionFamily: scope_context.target_module_names | extra_mods
        }
    finding_spec = finding_spec_template(PatternId.PARALLEL_FOREIGN_CONTRACT, 'Repo class re-declares a contract an imported package owns (IDEN-3)', "A class takes the name of a class in a package its module imports and states that class's whole abstract contract, by defining it, leaving it to subclasses or calling it, without inheriting it. Two declarations of one contract mean two codecs, two registries and hand-written conversions between them.", 'inherit the imported class and delete the repo declaration, rebasing its subclasses onto the owner', 'repo class with the name and abstract-member contract of a class in an imported package', (CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.MRO_ORDERING), (ObservationTag.CLASS_FAMILY,))
    def _findings_from_compact_projection_groups_context(self, projections_by_family: CompactProjectionGroups, context: object | None, config: DetectorConfig) -> list[RefactorFinding]:
        class_index = CompactClassFamilyIndex.require(context)
        contract_modules = ClassContractProjectionFamily.modules_in(projections_by_family)
        return [self.build_finding(f"`{site.repo.class_symbol}` takes the name of `{site.foreign.class_symbol}`, which its module imports from, and states its whole abstract contract ({', '.join((f'`{name}`' for name in site.foreign.abstract))}) without inheriting it: one contract, two declarations.", (site.repo.location, site.foreign.location)) for site in _parallel_contracts(class_index, contract_modules)] + [self.build_finding(f'`{copy.symbol}` dispatches on the type of its argument in {copy.arms} arms and hands one of them to `{copy.foreign_owner()}`, the imported owner of that dispatch: the other arms restate cases the owner already encodes.', (copy.location,)) for copy in _dispatch_copies(contract_modules)]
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
CompactChainedBlockSummary = declare_record('CompactChainedBlockSummary', [('ordered_params', 'tuple[str, ...]'), ('key_dump', 'tuple[str, str]')], _bases=(RestatingSite,))
CompactMethodBlocksSite = declare_record('CompactMethodBlocksSite', [('class_qualname', 'str'), ('method_name', 'str'), ('blocks', 'tuple[CompactChainedBlockSummary, ...]')], _bases=(RestatingSite,))
CompactMethodBlocksModule = declare_record('CompactMethodBlocksModule', [('sites', 'tuple[CompactMethodBlocksSite, ...]')], _bases=(RestatingSiteModule,))
class SiblingOverrideBlockProjectionFamily(RestatingSiteFamily[CompactMethodBlocksModule]):
    item_type = CompactMethodBlocksModule
    focused_report_local_only = False
    @classmethod
    def sites(cls, parsed_module: ParsedModule) -> Iterator[CompactMethodBlocksSite]:
        if 'class ' not in parsed_module.source: return
        mod_globals = _module_global_names(parsed_module.module)
        def _walk(stmts: Sequence[ast.stmt], class_stack: list[str]) -> Iterator[CompactMethodBlocksSite]:
            for node in stmts:
                if isinstance(node, ast.ClassDef):
                    class_stack.append(node.name)
                    yield from _walk(node.body, class_stack)
                    class_stack.pop()
                elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and class_stack:
                    qual = '.'.join(class_stack)
                    msym = f'{parsed_module.module_name}.{qual}.{node.name}'
                    blocks = tuple((CompactChainedBlockSummary(file_path=parsed_module.file_path, lineno=blk.s1.lineno, symbol=msym, group=blk.output_var, detail=blk.key_dump, ordered_params=blk.input_params, key_dump=blk.key_dump) for blk in _chained_blocks_in_method(node, mod_globals)))
                    yield CompactMethodBlocksSite(file_path=parsed_module.file_path, lineno=node.lineno, symbol=msym, group=f'{parsed_module.module_name}.{qual}', detail=(node.name,), class_qualname=qual, method_name=node.name, blocks=blocks)
                elif isinstance(node, (ast.If, ast.Try, ast.TryStar, ast.With, ast.AsyncWith, ast.For, ast.AsyncFor, ast.While, ast.Match)):
                    for child in ast.iter_child_nodes(node):
                        if isinstance(child, ast.stmt): yield from _walk((child,), class_stack)
                        elif isinstance(child, (ast.ExceptHandler, ast.match_case)): yield from _walk(child.body, class_stack)
        yield from _walk(parsed_module.module.body, [])
class SiblingOverrideBlockDetector(FindingRecipeSynthesizer, NominalBoundaryConcept, CompactClassIndexMultiProjectionDetector, IssueDetector):
    supports_focused_report_scope = True
    @classmethod
    def focused_context_modules_by_family(cls, scope_context: FocusedCompactScopeContext) -> dict[type[CollectedFamily], frozenset[str] | None]:
        class_index = scope_context.class_index
        classes = class_index.classes_by_symbol
        if not (target_symbols := frozenset((sym for sym, indexed in classes.items() if indexed.file_path in scope_context.target_file_paths))): return {}
        descendants_by_symbol: dict[str, list[str]] = defaultdict(list)
        for sym in classes:
            for anc in class_index.ancestor_symbols(sym): descendants_by_symbol[anc].append(sym)
        target_syms_with_blocks = {site_sym for mod in scope_context.target_items_by_family.get(SiblingOverrideBlockProjectionFamily, ()) if isinstance(mod, CompactMethodBlocksModule) for site in mod.sites if site.blocks and (site_sym := class_index.symbol_for(file_path=site.file_path, qualname=site.class_qualname))}
        relevant_ancestors = {sym for sym in target_symbols if len(descendants_by_symbol.get(sym, ())) >= 2} | {anc for sym in target_syms_with_blocks for anc in class_index.ancestor_symbols(sym)}
        if not relevant_ancestors: return {}
        needed_symbols = set(relevant_ancestors)
        for anc in relevant_ancestors:
            for sub in descendants_by_symbol.get(anc, ()): needed_symbols.add(sub); needed_symbols.update(class_index.ancestor_symbols(sub))
        return {SiblingOverrideBlockProjectionFamily: scope_context.module_names_for_symbols(needed_symbols)}
    module_projection_families = (SiblingOverrideBlockProjectionFamily, CompactModuleClassProjectionFamily)
    finding_spec = finding_spec_template(PatternId.SIBLING_OVERRIDE_BLOCK, 'Sibling overrides repeat identical chained computation block (IMPL-12)', 'Two or more independent subclasses overriding the same inherited method repeat an identical chained multi-statement computation producing one local output from method parameters — a missing shared helper or capability mixin (Paper1 Theorem 4.6).', 'extract the repeated computation once onto the declaring ancestor or a shared capability mixin', 'independent sibling overrides of one ancestor method containing an identical chained 2-statement assignment block', (CapabilityTag.MRO_ORDERING, CapabilityTag.PROVENANCE), (ObservationTag.CLASS_FAMILY,))
    def _findings_from_compact_projection_groups_context(self, projections_by_family: CompactProjectionGroups, context: object | None, config: DetectorConfig) -> list[RefactorFinding]:
        class_index = CompactClassFamilyIndex.require(context)
        methods_by_symbol: dict[str, dict[str, CompactMethodBlocksSite]] = defaultdict(dict)
        for mod in SiblingOverrideBlockProjectionFamily.modules_in(projections_by_family):
            for site in mod.sites:
                if (sym := class_index.symbol_for(file_path=site.file_path, qualname=site.class_qualname)): methods_by_symbol[sym][site.method_name] = site
        groups: dict[tuple[str, str], list[tuple[CompactIndexedClass, CompactMethodBlocksSite]]] = defaultdict(list)
        for sym, methods in sorted(methods_by_symbol.items()):
            if not any((ms.blocks for ms in methods.values())) or not (indexed := class_index.class_for(sym)): continue
            ancestors = class_index.ancestor_symbols(sym)
            for method_name, method_site in sorted(methods.items()):
                if method_site.blocks and not method_name.startswith('__'):
                    for anc_sym in ancestors:
                        if method_name in methods_by_symbol.get(anc_sym, {}):
                            groups[anc_sym, method_name].append((indexed, method_site))
                            break
        sites: list[SiblingOverrideBlockSite] = []
        for (anc_sym, method_name), members in sorted(groups.items()):
            if len(members) < 2 or not (anc_class := class_index.class_for(anc_sym)): continue
            anc_method = methods_by_symbol.get(anc_sym, {}).get(method_name)
            anc_line = anc_method.lineno if anc_method else anc_class.line
            by_dump: dict[tuple[str, str], list[tuple[CompactIndexedClass, CompactChainedBlockSummary]]] = defaultdict(list)
            for indexed, method_site in members:
                for block in method_site.blocks: by_dump[block.key_dump].append((indexed, block))
            for _dump, occs in sorted(by_dump.items()):
                occ_symbols = frozenset((idx.symbol for idx, _ in occs))
                per_class: dict[str, tuple[CompactIndexedClass, CompactChainedBlockSummary]] = {}
                for idx, blk in sorted(((idx, blk) for idx, blk in occs if occ_symbols.isdisjoint(class_index.ancestor_symbols(idx.symbol))), key=lambda item: (item[0].file_path, item[1].lineno)):
                    per_class.setdefault(idx.symbol, (idx, blk))
                if len(per_class) < 2: continue
                ordered = sorted(per_class.values(), key=lambda item: (item[0].file_path, item[1].lineno))
                first_blk = ordered[0][1]
                sites.append(SiblingOverrideBlockSite(ancestor_file_path=anc_class.file_path, ancestor_qualname=anc_class.qualname, ancestor_line=anc_line, method_name=method_name, output_var=first_blk.group, input_params=first_blk.ordered_params, occurrences=tuple((SiblingBlockOccurrenceSpec(file_path=idx.file_path, class_qualname=idx.qualname, method_name=method_name, first_stmt_line=blk.lineno) for idx, blk in ordered))))
        sites.sort(key=lambda s: (s.occurrences[0].file_path, s.occurrences[0].first_stmt_line, s.output_var))
        return [self.build_finding(f"{', '.join((f'`{occ.class_qualname}`' for occ in site.occurrences))} each repeat the same chained `{site.output_var}` computation inside `{site.ancestor_qualname}.{site.method_name}` (IMPL-12); extract it once onto `{site.ancestor_qualname}` or a shared capability mixin.", (*(SourceLocation(occ.file_path, occ.first_stmt_line, f'{occ.class_qualname}.{occ.method_name}') for occ in site.occurrences), SourceLocation(site.ancestor_file_path, site.ancestor_line, f'{site.ancestor_qualname}.{site.method_name}'))) for site in sites]
    def action_keys_for_finding(self, finding: RefactorFinding) -> tuple[FindingRecipeActionKey, ...]: return FindingRecipeActionKey.from_finding_file_subjects(finding, tuple(((loc.file_path, f'{loc.symbol}@{loc.line}') for loc in finding.evidence[:-1])))
    def evaluate_recipe_for_finding(self, finding: RefactorFinding, context: CodemodSelectorContext | None=None) -> FindingRecipeEvaluation:
        if context is None or len(finding.evidence) < 3: return self.rejected_evaluation('extracting a sibling override block requires at least 2 sibling sites and the declaring ancestor', (NeededInput.PROOF,))
        if '.' not in (ancestor_loc := finding.evidence[-1]).symbol: return self.rejected_evaluation('ancestor evidence must name `Ancestor.method`', (NeededInput.PROOF,))
        ancestor_qualname, method_name = ancestor_loc.symbol.rsplit('.', 1)
        snapshot = context.execution_snapshot()
        try: anc_resolved = context.resolve_source_paths((ancestor_loc.file_path,))
        except ValueError: return self.rejected_evaluation('ancestor source path could not be resolved', (NeededInput.PROOF,))
        if len(anc_resolved) != 1: return self.rejected_evaluation('ancestor source path did not resolve uniquely', (NeededInput.PROOF,))
        occ_specs: list[SiblingBlockOccurrenceSpec] = []
        for loc in finding.evidence[:-1]:
            if '.' not in loc.symbol: return self.rejected_evaluation(f'sibling evidence `{loc.symbol}` must name `Class.method`', (NeededInput.PROOF,))
            sib_qual, sib_method = loc.symbol.rsplit('.', 1)
            try: resolved = context.resolve_source_paths((loc.file_path,))
            except ValueError: return self.rejected_evaluation(f'sibling source path `{loc.file_path}` could not be resolved', (NeededInput.PROOF,))
            if len(resolved) != 1: return self.rejected_evaluation(f'sibling source path `{loc.file_path}` did not resolve uniquely', (NeededInput.PROOF,))
            occ_specs.append(SiblingBlockOccurrenceSpec(file_path=next(iter(resolved)), class_qualname=sib_qual, method_name=sib_method, first_stmt_line=loc.line))
        ancestor_target = SourceRewriteTarget.for_symbol(next(iter(anc_resolved)), ancestor_qualname)
        operation = ExtractSiblingOverrideBlockOperation(target=ancestor_target, occurrences=tuple(occ_specs))
        try:
            recipe = RefactorRecipe(recipe_id=f'{finding.stable_id}-{operation.operation_key()}', reason=f'Extract repeated chained block in sibling overrides of `{ancestor_qualname}.{method_name}` into one shared helper.').with_authority_claim(ast_target_authority_claim_from_target(ResolvedClassTarget.from_rewrite_target(snapshot, ancestor_target), authority_kind=SemanticAuthorityKind.CLASS_FAMILY)).with_proved_operation(operation, snapshot)
        except ValueError as error: return self.stopped_evaluation(error)
        return self.executable_evaluation(recipe)
UnderHoistedCapabilityCandidate = declare_record('UnderHoistedCapabilityCandidate', [('base_symbol', 'str'), ('base_name', 'str'), ('capability_symbol', 'str'), ('capability_name', 'str'), ('capability_file_path', 'str'), ('capability_line', 'int'), ('inheriting_names', 'tuple[str, ...]'), ('hand_wired_leaves', 'tuple[tuple[str, str, int], ...]')], namespace={'summary': lambda self: f"Under `{self.base_name}`, sibling(s) `{', '.join(self.inheriting_names[:5])}` inherit `{self.capability_name}` while peer(s) `{', '.join((name for name, _, _ in self.hand_wired_leaves[:5]))}` wire/reference `{self.capability_name}` by hand instead of inheriting it. Template: `class {self.hand_wired_leaves[0][0]}({self.capability_name}, {self.base_name}): ...` (or hoist `{self.capability_name}` onto `{self.base_name}`) and delete the manual wiring.", 'evidence': property(lambda self: tuple((SourceLocation(fp, ln, f'{name} (hand-wires {self.capability_name})') for name, fp, ln in self.hand_wired_leaves[:5])) + (SourceLocation(self.capability_file_path, self.capability_line, self.capability_name),)), 'metrics': lambda self: HierarchyCandidateMetrics(duplicate_group_count=1, class_count=len(self.inheriting_names) + len(self.hand_wired_leaves))})
def _body_referenced_classes_by_owner(projections: Sequence[CompactModuleClassProjection], index: CompactClassFamilyIndex, *, allowed_owners: frozenset[str] | None=None) -> dict[str, set[str]]:
    classes = index.classes_by_symbol
    scoped = tuple((p for p in projections if p.file_path in {classes[s].file_path for s in allowed_owners if s in classes})) if allowed_owners is not None else projections
    if not scoped: return {}
    resolver = CompactClassReferenceResolver.from_index(scoped, index)
    referenced: dict[str, set[str]] = defaultdict(set)
    for proj in scoped:
        if is_test_module_path(proj.file_path): continue
        for ref in proj.class_references:
            if not ref.consumer or ref.role is not ClassReferenceRole.CONSTRUCTION: continue
            owner_sym = f"{proj.module_name}.{ref.consumer.split('.', 1)[0]}"
            if (allowed_owners is not None and owner_sym not in allowed_owners) or (ocls := classes.get(owner_sym)) is None or ref.line <= ocls.line: continue
            if (tsym := resolver.symbol_for(module_name=proj.module_name, reference_parts=ref.reference_parts, allow_unique_unqualified=False)) and tsym != owner_sym: referenced[owner_sym].add(tsym)
    return referenced
def _competes_on_shared_other_family(index: CompactClassFamilyIndex, cap_sym: str, leaf_sym: str, base_ancs: frozenset[str]) -> bool:
    classes = index.classes_by_symbol
    cap_ancs = {a for a in index.ancestor_symbols(cap_sym) if a in classes}
    leaf_ancs = {a for a in index.ancestor_symbols(leaf_sym) if a in classes}
    if not (shared := (cap_ancs & leaf_ancs) - base_ancs): return False
    cap_m = {n for s in ({cap_sym} | cap_ancs) - shared if (c := classes.get(s)) is not None for n in c.method_names if not n.startswith('__')}
    leaf_m = {n for s in ({leaf_sym} | leaf_ancs) - shared if (c := classes.get(s)) is not None for n in c.method_names if not n.startswith('__')}
    return not cap_m.isdisjoint(leaf_m)
def _under_hoisted_capability_candidates_for_index(index: CompactClassFamilyIndex, projections_loader: Callable[[frozenset[str]], Sequence[CompactModuleClassProjection]], *, target_class_symbols: frozenset[str] | None=None) -> tuple[UnderHoistedCapabilityCandidate, ...]:
    classes = index.classes_by_symbol
    relevant_bases: set[str] | None = None
    if target_class_symbols is not None:
        if not target_class_symbols: return ()
        relevant_bases = {a for s in target_class_symbols if s in classes for x in (s, *(d for d in index.descendant_symbols(s) if d in classes)) for a in index.ancestor_symbols(x)}
        if not relevant_bases: return ()
    concrete_descs: dict[str, list[str]] = defaultdict(list)
    direct_children: dict[str, list[str]] = defaultdict(list)
    for sym, idx in classes.items():
        for b in idx.resolved_base_symbols:
            if b in classes: direct_children[b].append(sym)
        if not idx.is_abstract and not is_test_module_path(idx.file_path):
            for a in index.ancestor_symbols(sym):
                if a in classes: concrete_descs[a].append(sym)
    leaves_by_base = {b: ls for b, ds in concrete_descs.items() if len((ls := tuple(sorted((s for s in ds if not concrete_descs.get(s)))))) >= 2}
    base_items = [(b, leaves_by_base[b]) for b in sorted(relevant_bases) if b in leaves_by_base] if relevant_bases is not None else sorted(leaves_by_base.items())
    if not base_items: return ()
    framework_roots = frozenset((a for sym, idx in classes.items() if (idx.declares_autoregister_meta or idx.has_class_creation_hook) and len((subs := [c for c in direct_children.get(sym, ()) if direct_children.get(c)])) >= 3 and len({classes[c].module_name.rsplit('.', 1)[0] for c in subs}) >= 2 for a in (sym, *(x for x in index.ancestor_symbols(sym) if x in classes))))
    planned: list[tuple[str, frozenset[str], tuple[str, ...], list[tuple[str, tuple[str, ...]]]]] = []
    cand_owners: set[str] = set()
    for base_sym, leaves in base_items:
        if base_sym in framework_roots: continue
        base_ancs = frozenset({base_sym, *index.ancestor_symbols(base_sym)})
        by_cap: dict[str, list[str]] = defaultdict(list)
        for leaf in leaves:
            for a in index.ancestor_symbols(leaf):
                if a in classes and a not in base_ancs: by_cap[a].append(leaf)
        cap_entries: list[tuple[str, tuple[str, ...]]] = []
        for cap_sym, inh_leaves in sorted(by_cap.items()):
            ccls = classes[cap_sym]
            if base_sym in index.ancestor_symbols(cap_sym) or ccls.dataclass_declaration.fields or ccls.direct_enum_member_names or ccls.simple_name.startswith('_') or not (ccls.method_names or ccls.abstract_method_names or ccls.body_declarations): continue
            inh_set = frozenset(inh_leaves)
            if not (non_inh := [l for l in leaves if l not in inh_set]) or (target_class_symbols is not None and cap_sym not in target_class_symbols and not any((l in target_class_symbols for l in non_inh))): continue
            cap_entries.append((cap_sym, tuple(inh_leaves)))
            cand_owners.update(non_inh)
        if cap_entries: planned.append((base_sym, base_ancs, leaves, cap_entries))
    if not planned or not (referenced := _body_referenced_classes_by_owner(projections_loader((owner_set := frozenset(cand_owners))), index, allowed_owners=owner_set)): return ()
    ext_cache: dict[str, frozenset[str]] = {}
    def _ext_bases(sym: str) -> frozenset[str]:
        if (cached := ext_cache.get(sym)) is not None: return cached
        ext: set[str] = set()
        for cur in (sym, *index.ancestor_symbols(sym)):
            if (idx := classes.get(cur)) is None: continue
            res = set(idx.resolved_base_symbols)
            res_simple = {classes[b].simple_name for b in res if b in classes}
            ext.update((q for r in idx.base_references if ClassSymbolResolutionAuthority.establishes_nominal_family((q := (r.qualified_name or '.'.join(r.source_parts)))) and q not in classes and q not in res and r.source_parts[-1] not in res_simple))
        ext_cache[sym] = frozenset(ext)
        return ext_cache[sym]
    seen: set[tuple[str, frozenset[str], frozenset[str]]] = set()
    cands: list[UnderHoistedCapabilityCandidate] = []
    for base_sym, base_ancs, leaves, cap_entries in planned:
        bcls = classes[base_sym]
        for cap_sym, inh_leaves in cap_entries:
            ccls, cext, inh_set = (classes[cap_sym], _ext_bases(cap_sym), frozenset(inh_leaves))
            hw = [(classes[l].simple_name, classes[l].file_path, classes[l].line) for l in leaves if l not in inh_set and cap_sym in referenced.get(l, ()) and not (cext - _ext_bases(l)) and not _competes_on_shared_other_family(index, cap_sym, l, base_ancs)]
            hw_syms = frozenset((l for l in leaves if l not in inh_set and cap_sym in referenced.get(l, ()) and not (cext - _ext_bases(l)) and not _competes_on_shared_other_family(index, cap_sym, l, base_ancs)))
            if not hw or (dkey := (cap_sym, inh_set, hw_syms)) in seen: continue
            seen.add(dkey)
            cands.append(UnderHoistedCapabilityCandidate(base_symbol=base_sym, base_name=bcls.simple_name, capability_symbol=cap_sym, capability_name=ccls.simple_name, capability_file_path=ccls.file_path, capability_line=ccls.line, inheriting_names=sorted_tuple((classes[l].simple_name for l in inh_leaves)), hand_wired_leaves=tuple(sorted(hw))))
    return tuple(cands)
class UnderHoistedCapabilityDetector(CompactClassRepositoryCandidateDetector[UnderHoistedCapabilityCandidate]):
    candidate_type = UnderHoistedCapabilityCandidate
    supports_focused_report_scope = True
    finding_spec = high_confidence_spec(PatternId.UNDER_HOISTED_CAPABILITY, 'Capability inherited by some family siblings and hand-wired by peers', "Concrete siblings of one family inherit a capability class in their MRO while peer siblings of the exact same base construct or reference it by hand in their class bodies. Hand-wiring splits the lattice so peers restate wiring and silently drift (Paper 1 Thm 4.3, Thm 4.6; MEMB-2). Template: add the capability to the peer's base list (`class Peer(Capability, Base): ...`) or hoist it onto `Base` if every leaf needs it, and delete the manual wiring.", 'every sibling needing the capability inherits it via the MRO instead of hand-wiring it', 'base family with >= 2 concrete leaves where >= 1 leaf inherits a capability class and >= 1 peer leaf references it in its body without inheriting it', (CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.PROVENANCE), (ObservationTag.PARTIAL_VIEW, ObservationTag.DATAFLOW_ROOT))
    finding_renderer = CandidateFindingRenderer(summary=lambda c: c.summary(), evidence=lambda c: c.evidence, metrics=lambda c: c.metrics())
    def _candidates_from_compact_context(self, context: CompactClassRepositoryContext, config: DetectorConfig) -> Sequence[UnderHoistedCapabilityCandidate]: return _under_hoisted_capability_candidates_for_index(context.class_index, lambda _: context.projections)
    def detect_focused_report_scope(self, modules: ParsedModuleSet, config: DetectorConfig, includes_path: Callable[[Path], bool]) -> list[RefactorFinding]:
        if not (tmods := tuple((m for m in modules if includes_path(m.path)))) or all(('class ' not in m.source for m in tmods)): return []
        ci = CompactClassFamilyIndex.from_modules(tuple(modules))
        if not (tsyms := frozenset((sym for sym, idx in ci.classes_by_symbol.items() if includes_path(Path(idx.file_path))))): return []
        mod_by_path = {m.file_path: m for m in modules}
        def _load(owners: frozenset[str]) -> tuple[CompactModuleClassProjection, ...]:
            needed = tuple((mod for fp in sorted({ci.classes_by_symbol[s].file_path for s in owners if s in ci.classes_by_symbol}) if (mod := mod_by_path.get(fp)) is not None))
            with suspend_cyclic_gc():
                if needed: CollectedFamilyCacheContext.preload_family_batches(needed, CompactModuleClassProjectionFamily)
                return tuple((p for m in needed for p in collect_family_items(m, CompactModuleClassProjectionFamily)))
        return self._normalize_findings([self._finding_for_candidate(c) for c in _under_hoisted_capability_candidates_for_index(ci, _load, target_class_symbols=tsyms) if any((includes_path(Path(loc.file_path)) for loc in c.evidence))], config)
