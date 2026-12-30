from __future__ import annotations
from nominal_refactor_advisor.class_index import CompactIndexedClass
from nominal_refactor_advisor.class_index import PER_CLASS_NAMES, ClassBodyModuleScope, CompactClassFamilyIndex, CompactModuleClassProjection, reads_class_cell_or_private_name
import ast
import copy
from nominal_refactor_advisor.semantic_match import is_load_context
from nominal_refactor_advisor.semantic_match import as_ast, is_ast, name_id
import keyword as keyword_module
import textwrap
from abc import ABC, abstractmethod
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from nominal_refactor_advisor.ast_field_decoders import statement_start_line, declared_annotations, kwarg_parameters, optional_values, variadic_parameters
from nominal_refactor_advisor.ast_projection import LOOP_CONTROL_BOUNDARY_NODES, LOOP_CONTROL_NODES, EXIT_STATEMENT_NODES, YIELD_EXPRESSION_NODES, CallKeywords
from nominal_refactor_advisor.ast_tools import PythonSourcePathPolicy
from nominal_refactor_advisor.scan_cache import ScanCache
from nominal_refactor_advisor.class_method_facets import CompactClassMethod
from nominal_refactor_advisor.class_overlap import ClassOverlapVerdicts
from nominal_refactor_advisor.class_references import ClassReferenceRole
from nominal_refactor_advisor.class_syntax_facets import _trim_leading_docstring
from nominal_refactor_advisor.codemod_declaration_source import ClassBodySourceAuthority
from nominal_refactor_advisor.codemod_import_scopes import ModuleImportScope
from nominal_refactor_advisor.codemod_imports import ModuleImportMutation
from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_source_edits import Include, NominalSourceEdit, SourceNodeSpan, SourceTextGeometry, SourceTextSpanReplacement
from nominal_refactor_advisor.codemod_statement_source import StatementDeletionSource
from nominal_refactor_advisor.declaration_dependencies import ModuleLexicalDependencyProjection
from nominal_refactor_advisor.lexical_bindings import LEXICAL_SCOPE_BINDING_AUTHORITY
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.refactors.class_creation import MroWalk, declared_names
from nominal_refactor_advisor.refactors.class_overlap import ClassReferenceSites, OverlapClass, obsolete_import_edits, require_static_c3, required_name_imports
from nominal_refactor_advisor.refactors.restated_overrides import MemberDeletionCreationProof, NamespaceReaders, RestatedOverrideDeletion, next_binder
from nominal_refactor_advisor.source_location import SourceLocation
from dataclasses import KW_ONLY
FunctionNode = ast.FunctionDef | ast.AsyncFunctionDef
_ALLOWED_SIBLING_DECORATORS = frozenset(('override',))
_ABSTRACT_DECORATORS = frozenset(('abstractmethod',))
_KIND_DECORATORS = frozenset(('classmethod', 'property', 'cached_property'))
@dataclass(frozen=True)
class OmittedStep:
    call: str
    omitting: CompactIndexedClass
@dataclass(frozen=True)
class SiblingOverrideStepCandidate:
    declaring: CompactIndexedClass
    name: str
    overriding: tuple[tuple[CompactIndexedClass, int], ...]
    restated: tuple[str, ...]
    omitted: tuple[OmittedStep, ...]
    method_owner: CompactIndexedClass | None = None
    @property
    def effective_method_owner(self) -> CompactIndexedClass: return self.method_owner or self.declaring
    @property
    def inherits_declaration(self) -> bool: return self.effective_method_owner.symbol != self.declaring.symbol
    @property
    def unanswered(self): return self.name in self.effective_method_owner.abstract_method_names
    @property
    def evidence(self): return tuple((SourceLocation(indexed.file_path, line, f'{indexed.qualname}.{self.name}') for indexed, line in self.overriding))

def _members_read(index, methods: dict[str, dict[str, CompactClassMethod]], symbol: str, read: dict[str, frozenset[str]]) -> frozenset[str]:
    if symbol not in read: read[symbol] = frozenset((member for owner in (symbol, *index.ancestor_symbols(symbol)) for method in methods.get(owner, {}).values() for member in method.receiver_steps.members))
    return read[symbol]

@dataclass(frozen=True)
class _SiblingOverrideStepsBaseline:
    by_path: dict[str, CompactModuleClassProjection]
    class_index: CompactClassFamilyIndex
    methods_by_symbol: dict[str, dict[str, CompactClassMethod]]
    overriding_by_symbol: dict[str, tuple[tuple[str, str], ...]]
    candidates_by_declaring: dict[str, tuple[tuple[tuple[str, frozenset[str]], SiblingOverrideStepCandidate], ...]]
    declared_names: frozenset[str]

@ScanCache.cached
def _base_sibling_override_steps_slots() -> dict[bool, _SiblingOverrideStepsBaseline]: return {}

def _symbol_step_overrides(verdicts: ClassOverlapVerdicts, methods: dict[str, dict[str, CompactClassMethod]], symbol: str) -> tuple[tuple[str, str], ...]:
    index, bodies = (verdicts.class_index, verdicts.bodies)
    if not (mine := methods.get(symbol)) or not (indexed_self := index.class_for(symbol)) or (not (ancestors := tuple((ancestor for ancestor in index.ancestor_symbols(symbol) if ancestor in bodies.declarations_by_symbol)))):
        return ()
    ancestor_decls = tuple(((ancestor, bodies.declarations_of(ancestor), frozenset(index.ancestor_symbols(ancestor))) for ancestor in ancestors))
    abstract = indexed_self.abstract_method_names
    pairs: list[tuple[str, str]] = []
    for name, declaration in bodies.declarations_of(symbol).items():
        if name in PER_CLASS_NAMES or name in abstract: continue
        if name not in mine or not declaration.kind.is_method: continue
        if not (direct := frozenset((anc for anc, decls, _ancs in ancestor_decls if name in decls))): continue
        for ancestor, decls, anc_set in ancestor_decls:
            if name in decls or bool(direct & anc_set):
                pairs.append((ancestor, name))
    return tuple(pairs)

def _intermediate_hoist_can_reduce_lines(
    methods: dict[str, dict[str, CompactClassMethod]],
    independent: list[str],
    name: str,
    omitted: tuple[OmittedStep, ...],
) -> bool:
    kept_overrides = len(independent) - (1 if omitted else 0)
    min_rendered_lines = 6 + 2 * kept_overrides
    return sum(methods[symbol][name].line_count for symbol in independent) > min_rendered_lines


def _step_candidates_for_declaring(verdicts: ClassOverlapVerdicts, methods: dict[str, dict[str, CompactClassMethod]], declared: frozenset[str], read: dict[str, frozenset[str]], declaring: str, by_name: dict[str, list[str]]) -> tuple[tuple[tuple[str, frozenset[str]], SiblingOverrideStepCandidate], ...]:
    index, bodies = (verdicts.class_index, verdicts.bodies)
    declaring_class = index.classes_by_symbol[declaring]
    declaring_decls = bodies.declarations_of(declaring) if declaring in bodies.declarations_by_symbol else {}
    declaring_mro: tuple[str, ...] | None = None
    emitted: list[tuple[tuple[str, frozenset[str]], SiblingOverrideStepCandidate]] = []
    for name, symbols in by_name.items():
        symbol_set = frozenset(symbols)
        if len((independent := [symbol for symbol in symbols if symbol_set.isdisjoint(index.ancestor_symbols(symbol))])) < 2: continue
        if name in declaring_decls:
            method_owner_class = declaring_class
        else:
            if not declaring_mro:
                try: declaring_mro = verdicts.linearized(declaring)
                except ValueError: declaring_mro = (declaring, *index.ancestor_symbols(declaring))
            if not (binder := next_binder(verdicts, declaring_mro[1:], name)) or binder not in index.classes_by_symbol: continue
            method_owner_class = index.classes_by_symbol[binder]
        declarations = [bodies.declarations_of(symbol)[name] for symbol in independent]
        if all((declaration.same_declaration_as(declarations[0]) for declaration in declarations[1:])): continue
        steps = {symbol: frozenset(methods[symbol][name].receiver_steps.calls) - {name} for symbol in independent}
        restated = frozenset.intersection(*steps.values())
        omitted = tuple((OmittedStep(call, index.classes_by_symbol[symbol]) for symbol in sorted(independent) for call in sorted(frozenset.intersection(*[calls for other, calls in steps.items() if other != symbol]) - steps[symbol]) if '.' in call and call.rsplit('.', 1)[1] in declared and ((member := call.split('.', 1)[0]) not in {made.split('.', 1)[0] for made in steps[symbol]}) and (member in _members_read(index, methods, symbol, read)))) if restated or len(independent) >= 3 else ()
        if not restated and (not omitted): continue
        if method_owner_class.symbol != declaring:
            if not _intermediate_hoist_can_reduce_lines(methods, independent, name, omitted):
                continue
            if not declaring_mro:
                try: declaring_mro = verdicts.linearized(declaring)
                except ValueError: declaring_mro = (declaring, *index.ancestor_symbols(declaring))
            step_roots = {call.split('.', 1)[0] for call in (*restated, *(item.call for item in omitted))}
            if not all((any((root in bodies.declarations_of(anc) for anc in declaring_mro if anc in bodies.declarations_by_symbol)) for root in step_roots)):
                continue
        emitted.append(((name, frozenset(independent)), SiblingOverrideStepCandidate(declaring=declaring_class, name=name, overriding=tuple(sorted(((index.classes_by_symbol[symbol], methods[symbol][name].line) for symbol in independent), key=lambda found: (found[0].file_path, found[1]))), restated=tuple(sorted(restated)), omitted=omitted, method_owner=method_owner_class)))
    return tuple(emitted)

def _candidate_owns_any_step_directly(candidate: SiblingOverrideStepCandidate) -> bool:
    owned = candidate.declaring.direct_declared_member_names | frozenset(candidate.declaring.method_names)
    return any((call.split('.', 1)[0] in owned for call in (*candidate.restated, *(item.call for item in candidate.omitted))))

def _prefer_nearer_same_group_candidate(higher: SiblingOverrideStepCandidate, nearer: SiblingOverrideStepCandidate) -> bool:
    if not nearer.inherits_declaration or higher.inherits_declaration:
        return True
    return _candidate_owns_any_step_directly(nearer)

def _merge_nearest_step_candidates(index: CompactClassFamilyIndex, candidates_by_declaring: dict[str, tuple[tuple[tuple[str, frozenset[str]], SiblingOverrideStepCandidate], ...]]) -> tuple[SiblingOverrideStepCandidate, ...]:
    nearest: dict[tuple[str, frozenset[str]], SiblingOverrideStepCandidate] = {}
    for declaring, entries in candidates_by_declaring.items():
        declaring_ancestors: tuple[str, ...] = ()
        loaded_ancs = False
        for key, candidate in entries:
            if not (held := nearest.get(key)):
                nearest[key] = candidate
            else:
                if not loaded_ancs:
                    declaring_ancestors = index.ancestor_symbols(declaring)
                    loaded_ancs = True
                if held.declaring.symbol in declaring_ancestors:
                    if _prefer_nearer_same_group_candidate(held, candidate):
                        nearest[key] = candidate
                elif declaring in index.ancestor_symbols(held.declaring.symbol):
                    if not _prefer_nearer_same_group_candidate(candidate, held):
                        nearest[key] = candidate
    return tuple(sorted(nearest.values(), key=lambda candidate: (candidate.evidence[0].file_path, candidate.evidence[0].line, candidate.name)))

def sibling_override_step_candidates(verdicts: ClassOverlapVerdicts, projections: Sequence[CompactModuleClassProjection]) -> tuple[SiblingOverrideStepCandidate, ...]:
    index, bodies = (verdicts.class_index, verdicts.bodies)
    cur_projs = tuple(projections)
    settled_key = not any((p.has_unsettled_field_declarations for p in cur_projs))
    if ScanCache.active() is not None and (base := _base_sibling_override_steps_slots().get(settled_key)) is not None:
        base_by_path = base.by_path
        cur_by_path = {p.file_path: p for p in cur_projs}
        changed = tuple((p for p in cur_projs if base_by_path.get(p.file_path) is not p))
        removed = tuple((p for path, p in base_by_path.items() if path not in cur_by_path))
        if not changed and (not removed): return _merge_nearest_step_candidates(index, base.candidates_by_declaring)
        if len(changed) + len(removed) <= 64:
            methods: dict[str, dict[str, CompactClassMethod]] = dict(base.methods_by_symbol)
            affected_direct: set[str] = set()
            for p in removed:
                for c in p.classes:
                    affected_direct.add(c.symbol)
                    methods.pop(c.symbol, None)
                for m in p.class_methods:
                    affected_direct.add(m.class_symbol)
                    methods.pop(m.class_symbol, None)
            for p in changed:
                if (old_p := base_by_path.get(p.file_path)) is not None:
                    for c in old_p.classes:
                        affected_direct.add(c.symbol)
                        methods.pop(c.symbol, None)
                    for m in old_p.class_methods:
                        affected_direct.add(m.class_symbol)
                        methods.pop(m.class_symbol, None)
                affected_direct.update((c.symbol for c in p.classes))
                for m in p.class_methods:
                    affected_direct.add(m.class_symbol)
                    methods.setdefault(m.class_symbol, {})[m.method_name] = m
            declared = frozenset((name for owned in methods.values() for name in owned))
            affected_symbols: set[str] = set(affected_direct)
            for sym in affected_direct:
                affected_symbols.update(base.class_index.descendant_symbols(sym))
                affected_symbols.update(index.descendant_symbols(sym))
            overriding_by_symbol = dict(base.overriding_by_symbol)
            dirty_declaring: set[str] = set()
            if declared != base.declared_names: dirty_declaring.update(base.candidates_by_declaring)
            for sym in affected_symbols:
                dirty_declaring.update((anc for anc, _name in overriding_by_symbol.pop(sym, ())))
                if sym in bodies.declarations_by_symbol and (new_pairs := _symbol_step_overrides(verdicts, methods, sym)):
                    overriding_by_symbol[sym] = new_pairs
                    dirty_declaring.update((anc for anc, _name in new_pairs))
            dirty_declaring.update(affected_symbols)
            for sym in affected_symbols: dirty_declaring.update((anc for anc in index.ancestor_symbols(sym) if anc in base.candidates_by_declaring))
            dirty_by_declaring: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
            for sym, pairs in overriding_by_symbol.items():
                for anc, name in pairs:
                    if anc in dirty_declaring: dirty_by_declaring[anc][name].append(sym)
            candidates_by_declaring = dict(base.candidates_by_declaring)
            read: dict[str, frozenset[str]] = {}
            for declaring in dirty_declaring:
                if (by_name := dirty_by_declaring.get(declaring)) and declaring in index.classes_by_symbol:
                    if (cands := _step_candidates_for_declaring(verdicts, methods, declared, read, declaring, by_name)): candidates_by_declaring[declaring] = cands
                    else: candidates_by_declaring.pop(declaring, None)
                else: candidates_by_declaring.pop(declaring, None)
            return _merge_nearest_step_candidates(index, candidates_by_declaring)
    methods_full: dict[str, dict[str, CompactClassMethod]] = defaultdict(dict)
    for projection in cur_projs:
        for method in projection.class_methods: methods_full[method.class_symbol][method.method_name] = method
    declared_full = frozenset((name for owned in methods_full.values() for name in owned))
    overriding_by_sym_full: dict[str, tuple[tuple[str, str], ...]] = {}
    by_declaring_full: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for symbol in bodies.declarations_by_symbol:
        if (pairs := _symbol_step_overrides(verdicts, methods_full, symbol)):
            overriding_by_sym_full[symbol] = pairs
            for anc, name in pairs: by_declaring_full[anc][name].append(symbol)
    read_full: dict[str, frozenset[str]] = {}
    candidates_by_decl_full: dict[str, tuple[tuple[tuple[str, frozenset[str]], SiblingOverrideStepCandidate], ...]] = {declaring: cands for declaring, by_name in by_declaring_full.items() if (cands := _step_candidates_for_declaring(verdicts, methods_full, declared_full, read_full, declaring, by_name))}
    if ScanCache.active() is not None and len(cur_projs) >= 20 and (settled_key not in (slots := _base_sibling_override_steps_slots())):
        slots[settled_key] = _SiblingOverrideStepsBaseline(by_path={p.file_path: p for p in cur_projs}, class_index=index, methods_by_symbol=dict(methods_full), overriding_by_symbol=overriding_by_sym_full, candidates_by_declaring=candidates_by_decl_full, declared_names=declared_full)
    return _merge_nearest_step_candidates(index, candidates_by_decl_full)

def focused_sibling_override_step_candidates(verdicts: ClassOverlapVerdicts, projections_by_path: Callable[[frozenset[str]], Sequence[CompactModuleClassProjection]], target_symbols: frozenset[str]) -> tuple[SiblingOverrideStepCandidate, ...]:
    index, bodies = (verdicts.class_index, verdicts.bodies)
    if not (target_declarers := frozenset((ancestor for sym in target_symbols if sym in bodies.declarations_by_symbol for ancestor in index.ancestor_symbols(sym) if ancestor in bodies.declarations_by_symbol))): return ()
    relevant_descendants: set[str] = {_item for decl in target_declarers for _item in index.descendant_symbols(decl)}
    candidate_by_decl: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for sym in relevant_descendants:
        if sym not in bodies.declarations_by_symbol or (indexed_self := index.class_for(sym)) is None: continue
        sym_decls = bodies.declarations_of(sym)
        if not (sym_ancs := tuple((anc for anc in index.ancestor_symbols(sym) if anc in target_declarers))): continue
        excluded_names = PER_CLASS_NAMES | frozenset(indexed_self.abstract_method_names)
        for name, decl_item in sym_decls.items():
            if decl_item.kind.is_method and name not in excluded_names:
                if (direct_ancs := frozenset((anc for anc in sym_ancs if name in bodies.declarations_of(anc)))):
                    for anc in sym_ancs:
                        if anc in direct_ancs or (name not in bodies.declarations_of(anc) and bool(direct_ancs & frozenset(index.ancestor_symbols(anc)))):
                            candidate_by_decl[anc][name].append(sym)
    active_by_decl: dict[str, dict[str, list[str]]] = {}
    needed_symbols: set[str] = set()
    for decl, by_name in candidate_by_decl.items():
        if (kept := {name: syms for name, syms in by_name.items() if len(syms) >= 2 and any((s in target_symbols for s in syms))}):
            active_by_decl[decl] = kept
            needed_symbols.add(decl)
            for syms in kept.values():
                for sym in syms:
                    needed_symbols.add(sym)
                    needed_symbols.update(index.ancestor_symbols(sym))
    if not active_by_decl: return ()
    needed_paths = frozenset((indexed.file_path for sym in needed_symbols if (indexed := index.class_for(sym)) is not None))
    methods: dict[str, dict[str, CompactClassMethod]] = defaultdict(dict)
    for projection in projections_by_path(needed_paths):
        for method in projection.class_methods: methods[method.class_symbol][method.method_name] = method
    declared_full = frozenset((name for indexed in index.classes_by_symbol.values() for name in indexed.method_names))
    read: dict[str, frozenset[str]] = {}
    candidates_by_declaring: dict[str, tuple[tuple[tuple[str, frozenset[str]], SiblingOverrideStepCandidate], ...]] = {}
    for declaring, by_name in active_by_decl.items():
        verified_by_name = {name: [sym for sym in syms if name in methods.get(sym, ())] for name, syms in by_name.items()}
        if not (verified_by_name := {name: syms for name, syms in verified_by_name.items() if len(syms) >= 2}): continue
        if (cands := _step_candidates_for_declaring(verdicts, methods, declared_full, read, declaring, verified_by_name)): candidates_by_declaring[declaring] = cands
    return () if not candidates_by_declaring else tuple((candidate for candidate in _merge_nearest_step_candidates(index, candidates_by_declaring) if any((indexed.symbol in target_symbols for indexed, _line in candidate.overriding))))

def _decorator_terminal_name(decorator: ast.expr) -> str | None: return decorator.id if isinstance(decorator, ast.Name) else decorator.attr if isinstance(decorator, ast.Attribute) else None

def _statement_source_block(source_lines: Sequence[str], statement: ast.stmt, indent: str) -> str:
    start_line = statement_start_line(statement)
    rendered_lines = [f'{indent}{line}' if line.strip() else line for line in textwrap.dedent(''.join(source_lines[start_line - 1:statement.end_lineno or statement.lineno])).splitlines(keepends=True)]
    return text if (text := ''.join(rendered_lines)).endswith('\n') else f'{text}\n'

def _leading_docstring_stmt(method: FunctionNode) -> ast.Expr | None:
    if not method.body: return None
    match method.body[0]:
        case ast.Expr(value=ast.Constant(value=str())) as doc_stmt: return doc_stmt
    return None

@dataclass(frozen=True)
class ExtraHookParams:
    names: tuple[str, ...] = ()
    keyword_only: bool = False
    annotations: tuple[tuple[str, ast.expr], ...] = ()
    @classmethod
    def for_method(
        cls,
        method: FunctionNode,
        names: Sequence[str],
        annotations: Mapping[str, ast.expr] = (),  # type: ignore[assignment]
    ) -> ExtraHookParams | None:
        if not (ordered := tuple(dict.fromkeys(names))): return cls()
        existing = _all_parameter_names(method)
        for name in ordered:
            if (
                not name.isidentifier()
                or keyword_module.iskeyword(name)
                or name in existing
            ):
                return None
        args = method.args
        if (keyword_only := bool(args.defaults or args.vararg or args.kwonlyargs)) and kwarg_parameters(args): return None
        ann_map = dict(annotations) if annotations else {}
        return cls(names=ordered, keyword_only=keyword_only, annotations=tuple((n, ann_map[n]) for n in ordered if n in ann_map))
    def with_arguments(self, args: ast.arguments) -> ast.arguments:
        if not self.names: return args
        ann_by_name = dict(self.annotations)
        added = [ast.arg(arg=name, annotation=ann_by_name.get(name)) for name in self.names]
        return ast.arguments(posonlyargs=list(args.posonlyargs), args=list(args.args), vararg=args.vararg, kwonlyargs=[*args.kwonlyargs, *added], kw_defaults=[*args.kw_defaults, *(None for _ in added)], kwarg=args.kwarg, defaults=list(args.defaults)) if self.keyword_only else ast.arguments(posonlyargs=list(args.posonlyargs), args=[*args.args, *added], vararg=args.vararg, kwonlyargs=list(args.kwonlyargs), kw_defaults=list(args.kw_defaults), kwarg=args.kwarg, defaults=list(args.defaults))
    def forwarded_call_args(self) -> tuple[str, ...]: return tuple((f'{name}={name}' for name in self.names)) if self.keyword_only else self.names

def _method_header_signature(method: FunctionNode, name: str, source_lines: Sequence[str] | None=None, *, extra_params: ExtraHookParams=ExtraHookParams(), preserve_return_annotation: bool=True) -> str:
    if not extra_params.names and preserve_return_annotation and (source_lines is not None) and method.body and ((body_start_line := statement_start_line(method.body[0])) > method.lineno) and (header_stripped := textwrap.dedent(''.join(source_lines[method.lineno - 1:body_start_line - 1])).rstrip()).endswith(':') and ((marker := f'def {method.name}') in header_stripped):
        return header_stripped.replace(marker, f'def {name}', 1)
    prefix = 'async def' if isinstance(method, ast.AsyncFunctionDef) else 'def'
    args_src = ast.unparse(extra_params.with_arguments(method.args))
    returns_annotations = tuple(declared_annotations(method)) if preserve_return_annotation else ()
    return f"{prefix} {name}({args_src}){(f' -> {ast.unparse(returns_annotations[0])}' if returns_annotations else '')}:"

@dataclass(frozen=True, kw_only=True)
class MethodKind(ABC):
    def template_decorators(self, method: FunctionNode) -> tuple[str, ...]: return self._fn_template_decorators(self, method) if self._fn_template_decorators is not None else tuple((ast.unparse(dec) for dec in method.decorator_list if _decorator_terminal_name(dec) not in _ABSTRACT_DECORATORS))
    _fn_sibling_hook_decorators: object = None
    _fn_template_decorators: object = None
    _fn_append_template_imports: object = None
    _fn_effective_for_siblings: object = None
    def hook_decorators(self, abstract_decorators: tuple[str, ...]) -> tuple[str, ...]: return abstract_decorators
    def sibling_hook_decorators(self, method: FunctionNode) -> tuple[str, ...]:
        if self._fn_sibling_hook_decorators is not None: return self._fn_sibling_hook_decorators(method)
        return tuple((ast.unparse(dec) for dec in method.decorator_list))
    @classmethod
    def of(cls, owner: OverlapClass, method: FunctionNode, *, allow_abstract: bool) -> MethodKind:
        allowed = _ALLOWED_SIBLING_DECORATORS | _ABSTRACT_DECORATORS | _KIND_DECORATORS if allow_abstract else _ALLOWED_SIBLING_DECORATORS | _KIND_DECORATORS
        found_kinds: list[str] = []
        for decorator in method.decorator_list:
            if (name := _decorator_terminal_name(decorator)) not in allowed: raise NeedsInput(f'`{owner.qualname}.{method.name}` has decorator `@{ast.unparse(decorator)}`', NeededInput.PROOF)
            if name in _KIND_DECORATORS: found_kinds.append(name)
        NeedsInput.fail_if(len(found_kinds) > 1, f'`{owner.qualname}.{method.name}` combines multiple method descriptors', NeededInput.PROOF)
        return ClassMethodKind() if found_kinds == ['classmethod'] else PropertyMethodKind() if found_kinds == ['property'] else CachedPropertyMethodKind() if found_kinds == ['cached_property'] else PlainMethodKind()
    def effective_for_siblings(self, sibling_kinds: Sequence[MethodKind], *, unanswered: bool) -> MethodKind: return self._fn_effective_for_siblings(self, sibling_kinds, unanswered=unanswered) if self._fn_effective_for_siblings is not None else self
    def append_template_imports(self, edits: list[NominalSourceEdit], snapshot: CodemodSourceSnapshot, declaring: OverlapClass, declaring_method: FunctionNode, rationale: str) -> None:
        if self._fn_append_template_imports is not None: return self._fn_append_template_imports(self, edits, snapshot, declaring, declaring_method, rationale)
        """Append any extra imports the hoisted template method needs on `declaring`."""
    def sibling_receipt_kind(self, expected_kind: MethodKind | None=None) -> MethodKind | None: return None
    def __call__(self): return self

@dataclass(frozen=True)
class PlainMethodKind(MethodKind):
    def sibling_receipt_kind(self, expected_kind=None): return None if expected_kind is not None and self != expected_kind else self
@dataclass(frozen=True)
class ClassMethodKind(MethodKind):
    def hook_decorators(self, abstract_decorators): return ('classmethod', *abstract_decorators)

    def sibling_receipt_kind(self, expected_kind=None): return None if expected_kind is not None and self != expected_kind else self

def _propertymethodkind_effective_for_siblings(self, sibling_kinds: Sequence[MethodKind], *, unanswered: bool) -> MethodKind:
    cached = CachedPropertyMethodKind
    return cached if unanswered and sibling_kinds and all((kind == cached for kind in sibling_kinds)) else self
PropertyMethodKind = MethodKind(_fn_sibling_hook_decorators=lambda method: tuple((ast.unparse(dec) for dec in method.decorator_list if _decorator_terminal_name(dec) != 'property')), _fn_effective_for_siblings=_propertymethodkind_effective_for_siblings)
def _cachedpropertymethodkind_template_decorators(self, method: FunctionNode) -> tuple[str, ...]:
    kept = tuple((ast.unparse(dec) for dec in method.decorator_list if _decorator_terminal_name(dec) not in _ABSTRACT_DECORATORS | {'property'}))
    return kept if any((_decorator_terminal_name(dec) == 'cached_property' for dec in method.decorator_list)) else ('cached_property', *kept)
def _cachedpropertymethodkind_append_template_imports(self, edits: list[NominalSourceEdit], snapshot: CodemodSourceSnapshot, declaring: OverlapClass, declaring_method: FunctionNode, rationale: str) -> None:
    if any((_decorator_terminal_name(dec) == 'cached_property' for dec in declaring_method.decorator_list)) or ClassBodyModuleScope.for_lines(snapshot.parsed_module_for_source_path(declaring.file_path), (declaring.node.lineno,))[declaring.node.lineno].witness_for('cached_property') is not None:
        return
    edits.append(ModuleImportMutation.from_source(file_path=declaring.file_path, import_source='from functools import cached_property\n', scope=ModuleImportScope.RUNTIME, rationale=rationale))
CachedPropertyMethodKind = MethodKind(_fn_sibling_hook_decorators=lambda method: tuple((ast.unparse(dec) for dec in method.decorator_list if _decorator_terminal_name(dec) != 'cached_property')), _fn_template_decorators=_cachedpropertymethodkind_template_decorators, _fn_append_template_imports=_cachedpropertymethodkind_append_template_imports)
def _forwarded_hook_call(method: FunctionNode, hook_name: str, *, extra_params: ExtraHookParams=ExtraHookParams()) -> str:
    args = method.args
    positional = (*args.posonlyargs, *args.args)
    call_args: list[str] = [param.arg for param in positional[1:]]
    if not extra_params.keyword_only: call_args.extend(extra_params.forwarded_call_args())
    match args:
        case ast.arguments(vararg=ast.arg(arg=vararg_name)): call_args.append(f'*{vararg_name}')
    call_args.extend((f'{kw_param.arg}={kw_param.arg}' for kw_param in args.kwonlyargs))
    if extra_params.keyword_only: call_args.extend(extra_params.forwarded_call_args())
    match args:
        case ast.arguments(kwarg=ast.arg(arg=kwarg_name)): call_args.append(f'**{kwarg_name}')
    call = f"{positional[0].arg}.{hook_name}({', '.join(call_args)})"
    return f'await {call}' if isinstance(method, ast.AsyncFunctionDef) else call

def _parameter_signature_key(method: FunctionNode) -> tuple[object, ...]:
    args = method.args
    vararg_key: tuple[str, ...] = ()
    kwarg_key: tuple[str, ...] = ()
    match args:
        case ast.arguments(vararg=ast.arg(arg=vararg_name)): vararg_key = (vararg_name,)
    match args:
        case ast.arguments(kwarg=ast.arg(arg=kwarg_name)): kwarg_key = (kwarg_name,)
    return (type(method), tuple((p.arg for p in args.posonlyargs)), tuple((p.arg for p in args.args)), vararg_key, tuple((p.arg for p in args.kwonlyargs)), kwarg_key, tuple((ast.dump(d, include_attributes=False) for d in args.defaults)), tuple((None if d is None else ast.dump(d, include_attributes=False) for d in args.kw_defaults)))

def _all_parameter_names(method: FunctionNode) -> frozenset[str]:
    args = method.args
    return frozenset((p.arg for p in (*args.posonlyargs, *args.args, *args.kwonlyargs, *variadic_parameters(args))))

def _contains_node_type(statements: Sequence[ast.stmt], node_types: tuple[type[ast.AST], ...]) -> bool: return any((isinstance(node, node_types) for statement in statements for node in ast.walk(statement)))

def _has_return_statement(statements: Sequence[ast.stmt]) -> bool: return any((isinstance(node, ast.Return) for statement in statements for node in ast.walk(statement)))
def _read_names(statements: Sequence[ast.stmt]) -> frozenset[str]: return frozenset((node.id for statement in statements for node in ast.walk(statement) if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)))

def _receiver_call_path(callee: ast.expr, receiver_name: str) -> str | None:
    parts: list[str] = []
    current = callee
    while isinstance(current, ast.Attribute):
        parts.append(current.attr)
        current = current.value
    if not parts: return None
    match current:
        case ast.Name(id=name) if name == receiver_name: return '.'.join(reversed(parts))
    return None

def _statement_calls_any_step(statements: Sequence[ast.stmt], receiver_name: str, restated_calls: frozenset[str]) -> bool: return any((isinstance(node, ast.Call) and _receiver_call_path(node.func, receiver_name) in restated_calls for statement in statements for node in ast.walk(statement)))

def _returns_none_annotation(method: FunctionNode) -> bool:
    for annotation in declared_annotations(method):
        match annotation:
            case ast.Constant(value=None): return True
    return False

def _calls_super_member(node: ast.AST, member_name: str) -> bool:
    for subnode in ast.walk(node):
        match subnode:
            case ast.Attribute(value=ast.Call(func=ast.Name(id='super')), attr=attr) if attr == member_name: return True
    return False

def _ordered_definite_bindings(statements: Sequence[ast.stmt]) -> tuple[tuple[str, ...], dict[str, ast.expr]]:
    names: list[str] = []
    annotations: dict[str, ast.expr] = {}
    def record_target(target: ast.expr) -> None:
        match target:
            case ast.Name(id=bound):
                if bound not in names: names.append(bound)
            case ast.Tuple(elts=elts) | ast.List(elts=elts):
                for elt in elts: record_target(elt)
            case ast.Starred(value=inner): record_target(inner)
    for statement in statements:
        match statement:
            case ast.Assign(targets=targets):
                for target in targets: record_target(target)
            case ast.AnnAssign(target=ast.Name(id=bound), value=value, annotation=ann) if value is not None:
                if bound not in names: names.append(bound)
                annotations[bound] = ann
            case ast.AugAssign(target=ast.Name(id=bound)):
                if bound not in names: names.append(bound)
    return (tuple(names), annotations)

_PURE_BUILTINS: frozenset[str] = frozenset({'abs', 'all', 'any', 'bool', 'dict', 'float', 'frozenset', 'int', 'len', 'list', 'max', 'min', 'repr', 'set', 'sorted', 'str', 'sum', 'tuple'})
def _is_pure_builtin_call(call: ast.Call) -> bool: return isinstance(call.func, ast.Name) and call.func.id in _PURE_BUILTINS
_DIVISION_OPS = (ast.Div, ast.FloorDiv, ast.Mod)
_SHORT_CIRCUIT_OR_DEFERRED_EXPRS = (ast.BoolOp, ast.IfExp, ast.Lambda, ast.NamedExpr)
_UNHOISTABLE_GUARD_EXPRS = (ast.NamedExpr, ast.Yield, ast.YieldFrom)

def _is_pure_expr(expr: ast.expr) -> bool:
    match expr:
        case ast.Constant() | ast.Name(): return True
        case ast.Attribute(value=inner): return _is_pure_expr(inner)
        case ast.UnaryOp(operand=operand): return _is_pure_expr(operand)
        case ast.BinOp(left=left, op=op, right=right): return not isinstance(op, _DIVISION_OPS) and _is_pure_expr(left) and _is_pure_expr(right)
        case ast.Tuple(elts=elts) | ast.List(elts=elts) | ast.Set(elts=elts): return all((_is_pure_expr(elt) for elt in elts))
        case ast.Starred(value=inner): return _is_pure_expr(inner)
        case ast.Dict(keys=keys, values=values): return all(((key is None or _is_pure_expr(key)) and _is_pure_expr(value) for key, value in zip(keys, values, strict=True)))
        case ast.JoinedStr(values=values): return all((_is_pure_expr(part) for part in values))
        case ast.FormattedValue(value=value, format_spec=spec): return _is_pure_expr(value) and (spec is None or _is_pure_expr(spec))
        case ast.GeneratorExp(elt=elt, generators=generators) | ast.ListComp(elt=elt, generators=generators) | ast.SetComp(elt=elt, generators=generators):
            return _is_pure_expr(elt) and all((not gen.is_async and _is_pure_expr(gen.iter) and all((_is_pure_expr(cond) for cond in gen.ifs)) for gen in generators))
        case ast.Call(func=func, args=args, keywords=keywords):
            is_str_join = isinstance(func, ast.Attribute) and func.attr == 'join' and isinstance(func.value, ast.Constant) and isinstance(func.value.value, str) and (len(args) == 1) and (not keywords)
            return False if not (_is_pure_builtin_call(expr) or is_str_join) else all((_is_pure_expr(arg) for arg in args)) and all((_is_pure_expr(kw.value) for kw in keywords))
    return False

def _is_pure_prep_stmt(stmt: ast.stmt) -> bool:
    match stmt:
        case ast.Assign(targets=[ast.Name()], value=value): return _is_pure_expr(value)
        case ast.AnnAssign(target=ast.Name(), value=value) if value is not None: return _is_pure_expr(value)
    return False

def _leading_unconditional_step_expr(
    statement: ast.stmt,
    receiver_name: str,
    restated_calls: frozenset[str],
    *,
    scope_statements: Sequence[ast.stmt] | None = None,
) -> ast.expr | None:
    found: ast.expr | None = None
    barrier_hit = False
    def walk(node: ast.AST | None) -> None:
        nonlocal found, barrier_hit
        if barrier_hit or node is None: return
        call_node: ast.Call | None = None
        if isinstance(node, ast.Await) and isinstance(node.value, ast.Call): call_node = node.value
        elif isinstance(node, ast.Call): call_node = node
        if (
            call_node is not None
            and _receiver_call_path(call_node.func, receiver_name) in restated_calls
        ):
            found = node  # type: ignore[assignment]
            barrier_hit = True
            return
        match node:
            case ast.Constant() | ast.Name(): return
            case ast.Attribute(value=inner): walk(inner)
            case ast.Subscript(value=value, slice=slice_expr):
                walk(value)
                walk(slice_expr)
                barrier_hit = True
            case ast.Slice(lower=lower, upper=upper, step=step):
                walk(lower)
                walk(upper)
                walk(step)
            case ast.UnaryOp(operand=operand): walk(operand)
            case ast.BinOp(left=left, op=op, right=right):
                walk(left)
                if isinstance(op, _DIVISION_OPS):
                    barrier_hit = True
                    return
                walk(right)
            case ast.Tuple(elts=elts) | ast.List(elts=elts) | ast.Set(elts=elts):
                for elt in elts: walk(elt)
            case ast.Starred(value=inner): walk(inner)
            case ast.Dict(keys=keys, values=values):
                for key, value in zip(keys, values, strict=True):
                    if key is not None: walk(key)
                    walk(value)
            case ast.JoinedStr(values=values):
                for part in values: walk(part)
            case ast.FormattedValue(value=value, format_spec=spec):
                walk(value)
                if spec is not None: walk(spec)
            case ast.Call(func=func, args=args, keywords=keywords):
                walk(func)
                for arg in args: walk(arg)
                for kw in keywords: walk(kw.value)
                if not _is_pure_builtin_call(node): barrier_hit = True
            case ast.Return(value=value) | ast.Expr(value=value) | ast.Assign(value=value): walk(value)
            case ast.AnnAssign(value=value): walk(value)
            case ast.Yield(value=value) | ast.YieldFrom(value=value):
                walk(value)
                barrier_hit = True
            case ast.If(test=test) | ast.IfExp(test=test):
                walk(test)
                barrier_hit = True
            case ast.BoolOp(values=values) if values:
                walk(values[0])
                barrier_hit = True
            case ast.Compare(left=left, comparators=comparators):
                walk(left)
                if comparators: walk(comparators[0])
                barrier_hit = True
            case (
                ast.GeneratorExp(generators=generators)
                | ast.ListComp(generators=generators)
                | ast.SetComp(generators=generators)
                | ast.DictComp(generators=generators)
            ) if generators:
                walk(generators[0].iter)
                barrier_hit = True
            case _: barrier_hit = True
    walk(statement)
    if found is None: return None
    if _contains_node_type(
        (ast.Expr(value=found),),
        (
            ast.Yield,
            ast.YieldFrom,
            ast.NamedExpr,
            ast.Lambda,
            ast.ListComp,
            ast.SetComp,
            ast.DictComp,
            ast.GeneratorExp,
        ),
    ):
        return None
    target_dump = ast.dump(found, include_attributes=False)
    occurrences = sum(
        1
        for root in (scope_statements if scope_statements is not None else (statement,))
        for subnode in ast.walk(root)
        if isinstance(subnode, type(found))
        and ast.dump(subnode, include_attributes=False) == target_dump
    )
    return None if occurrences != 1 else found

def _render_statement_with_expr_replaced(source: str, statement: ast.stmt, target_expr: ast.expr, replacement_text: str, indent: str) -> str:
    geometry = SourceTextGeometry(source)
    stmt_start, stmt_end = geometry.line_span_offsets(statement.lineno, statement.end_lineno or statement.lineno)
    expr_start, expr_end = geometry.required_node_offsets(target_expr)
    raw = source[stmt_start:stmt_end]
    rendered_lines = [f'{indent}{line}' if line.strip() else line for line in textwrap.dedent(f'{raw[:expr_start - stmt_start]}{replacement_text}{raw[expr_end - stmt_start:]}').splitlines(keepends=True)]
    return text if (text := ''.join(rendered_lines)).endswith('\n') else f'{text}\n'

def _render_expr_source(source: str, expr: ast.expr) -> str:
    start, end = SourceTextGeometry(source).required_node_offsets(expr)
    return source[start:end]

def _render_safe_expr(source: str, expr: ast.expr) -> str: return f'({text})' if '\n' in (text := _render_expr_source(source, expr)) else text

def _join_boolop_sources(source: str, op: ast.boolop, operands: Sequence[ast.expr]) -> str:
    parts: list[str] = []
    for operand in operands:
        text = _render_expr_source(source, operand)
        if isinstance(operand, _SHORT_CIRCUIT_OR_DEFERRED_EXPRS) or '\n' in text: text = f'({text})'
        parts.append(text)
    return f'({joined})' if '\n' in (joined := (' and ' if isinstance(op, ast.And) else ' or ').join(parts)) else joined

def _render_boolop_atom(source: str, operand: ast.expr) -> str:
    text = _render_expr_source(source, operand)
    return f'({text})' if isinstance(operand, _SHORT_CIRCUIT_OR_DEFERRED_EXPRS) or '\n' in text else text

def _default_hook_declaration_render(
    self: HookDeclaration,
    method: FunctionNode,
    hook_name: str,
    indent: str,
    method_kind: MethodKind,
    source_lines: Sequence[str],
    *,
    extra_params: ExtraHookParams = ExtraHookParams(),
    preserve_return_annotation: bool = True,
) -> str:
    header = _method_header_signature(method, hook_name, source_lines, extra_params=extra_params, preserve_return_annotation=preserve_return_annotation)
    dec_prefix = ''.join((f'{indent}@{dec}\n' for dec in method_kind.hook_decorators(self.abstract_decorators())))
    indented_header = '\n'.join((f'{indent}{line}' if line.strip() else line for line in header.splitlines()))
    return f'{dec_prefix}{indented_header}\n{indent}    {self.body_line}\n'

@dataclass(frozen=True)
class HookDeclaration:
    body_line: str
    is_abstract: bool = False
    decorator_source: str | None = None
    _: KW_ONLY
    _state: tuple[object, ...] = ()
    _fn_render: Callable[..., str] = _default_hook_declaration_render
    def abstract_decorators(self) -> tuple[str, ...]: return (self.decorator_source,) if self.decorator_source is not None else ()
    def obsolete_declaring_decorators(self, declaring_method: FunctionNode) -> tuple[ast.expr, ...]:
        return () if self.is_abstract else tuple((decorator for decorator in declaring_method.decorator_list if _decorator_terminal_name(decorator) in _ABSTRACT_DECORATORS))
    def render(self, method: FunctionNode, hook_name: str, indent: str, method_kind: MethodKind, source_lines: Sequence[str], *, extra_params: ExtraHookParams=ExtraHookParams(), preserve_return_annotation: bool=True) -> str: return self._fn_render(self, method, hook_name, indent, method_kind, source_lines, extra_params=extra_params, preserve_return_annotation=preserve_return_annotation)

def AbstractHookDeclaration(decorator_source: str) -> HookDeclaration: return HookDeclaration('...', is_abstract=True, decorator_source=decorator_source)
NO_OP_HOOK = HookDeclaration('pass')
EMPTY_GENERATOR_HOOK = HookDeclaration('yield from ()')
NOT_IMPLEMENTED_HOOK = HookDeclaration('raise NotImplementedError')
RETURN_TRUE_HOOK = HookDeclaration('return True')
RETURN_FALSE_HOOK = HookDeclaration('return False')

def _concretemiddlehookdeclaration_render(self, method: FunctionNode, hook_name: str, indent: str, method_kind: MethodKind, source_lines: Sequence[str], *, extra_params: ExtraHookParams = ExtraHookParams(), preserve_return_annotation: bool = True) -> str:
    header = _method_header_signature(method, hook_name, source_lines, extra_params=extra_params, preserve_return_annotation=preserve_return_annotation)
    indented_header = '\n'.join((f'{indent}{line}' if line.strip() else line for line in header.splitlines()))
    dec_prefix = ''.join((f'{indent}@{dec}\n' for dec in method_kind.hook_decorators(self.abstract_decorators())))
    inner_indent = f'{indent}    '
    pieces: list[str] = [f'{dec_prefix}{indented_header}\n']
    for index, statement in enumerate(self._state[0]):
        if self._state[2] is not None and index == self._state[2][0]:
            _idx, target_expr, var_name = self._state[2]
            pieces.append(_render_statement_with_expr_replaced(self._state[1], statement, target_expr, var_name, inner_indent))
        else: pieces.append(_statement_source_block(source_lines, statement, inner_indent))
    return ''.join(pieces)
def ConcreteMiddleHookDeclaration(body_line='pass', is_abstract=False, decorator_source=None, middle: tuple[ast.stmt, ...] = (), source: str = '', expr_replacement: tuple[int, ast.expr, str] | None = None) -> HookDeclaration: return HookDeclaration(body_line=body_line, is_abstract=is_abstract, decorator_source=decorator_source, _state=(middle, source, expr_replacement), _fn_render=_concretemiddlehookdeclaration_render)
@dataclass(frozen=True)
class HoistedStepExpression:
    var_name: str
    expr: ast.expr

@dataclass(frozen=True, kw_only=True)
class SiblingHookBody(ABC):
    preserve_return_annotation = False
    _state: tuple[object, ...] = ()
    _fn_render_body: object = None
    required_runtime_imports: tuple[tuple[str, str], ...] = ()
    def render_header(self, method, hook_name, source_lines, *, extra_params): return _method_header_signature(method, hook_name, source_lines, extra_params=extra_params, preserve_return_annotation=self.preserve_return_annotation)
    def render_body(self, source, source_lines, inner_indent): return self._fn_render_body(self, source, source_lines, inner_indent)

@dataclass(frozen=True)
class DirectMiddleHookBody(SiblingHookBody):
    middle: tuple[ast.stmt, ...]
    leading_expr_replacement: tuple[int, ast.expr, str] | None = None
    preserve_return_annotation: bool = True
    def render_body(self, source: str, source_lines: Sequence[str], inner_indent: str) -> list[str]:
        pieces: list[str] = []
        for index, statement in enumerate(self.middle):
            if self.leading_expr_replacement is not None and index == self.leading_expr_replacement[0]:
                _idx, target_expr, var_name = self.leading_expr_replacement
                pieces.append(_render_statement_with_expr_replaced(source, statement, target_expr, var_name, inner_indent))
            else: pieces.append(_statement_source_block(source_lines, statement, inner_indent))
        return pieces

def _outer_loop_continues(statements: Sequence[ast.stmt]) -> tuple[ast.Continue, ...]:
    found: list[ast.Continue] = []
    def walk(node: ast.AST) -> None:
        if isinstance(node, LOOP_CONTROL_BOUNDARY_NODES): return
        if isinstance(node, ast.Continue):
            found.append(node)
            return
        for child in ast.iter_child_nodes(node): walk(child)
    for stmt in statements: walk(stmt)
    return tuple(found)

def _has_outer_loop_break(statements: Sequence[ast.stmt]) -> bool:
    def walk(node: ast.AST) -> bool: return False if isinstance(node, LOOP_CONTROL_BOUNDARY_NODES) else True if isinstance(node, ast.Break) else any((walk(child) for child in ast.iter_child_nodes(node)))
    return any((walk(stmt) for stmt in statements))

def _render_statement_with_continues_as_returns(source: str, statement: ast.stmt, continues: Sequence[ast.Continue], indent: str) -> str:
    geometry = SourceTextGeometry(source)
    stmt_start, stmt_end = geometry.line_span_offsets(statement.lineno, statement.end_lineno or statement.lineno)
    spans: list[tuple[int, int]] = []
    for cont in continues:
        c_start, c_end = geometry.required_node_offsets(cont)
        if stmt_start <= c_start and c_end <= stmt_end: spans.append((c_start - stmt_start, c_end - stmt_start))
    spliced = source[stmt_start:stmt_end]
    for rel_start, rel_end in sorted(spans, reverse=True): spliced = f'{spliced[:rel_start]}return{spliced[rel_end:]}'
    return text if (text := ''.join([f'{indent}{line}' if line.strip() else line for line in textwrap.dedent(spliced).splitlines(keepends=True)])).endswith('\n') else f'{text}\n'

def _loopbodyhookbody_render_body(self, source: str, source_lines: Sequence[str], inner_indent: str) -> list[str]:
    pieces: list[str] = []
    for statement in self._state[0]:
        if (continues := _outer_loop_continues((statement,))): pieces.append(_render_statement_with_continues_as_returns(source, statement, continues, inner_indent))
        else: pieces.append(_statement_source_block(source_lines, statement, inner_indent))
    return pieces
def LoopBodyHookBody(body: tuple[ast.stmt, ...]) -> SiblingHookBody: return SiblingHookBody(_state=(body,), _fn_render_body=_loopbodyhookbody_render_body)
@dataclass(frozen=True)
class ReturningExprHookBody(SiblingHookBody):
    prep: tuple[ast.stmt, ...]
    return_expr: ast.expr
    @classmethod
    def from_pairs(cls, preps: Sequence[tuple[ast.stmt, ...]], exprs: Sequence[ast.expr]) -> tuple[ReturningExprHookBody, ...]: return tuple((cls(prep=prep, return_expr=expr) for prep, expr in zip(preps, exprs, strict=True)))
    def render_body(self, source: str, source_lines: Sequence[str], inner_indent: str) -> list[str]:
        pieces = [_statement_source_block(source_lines, statement, inner_indent) for statement in self.prep]
        pieces.append(f'{inner_indent}return {_render_safe_expr(source, self.return_expr)}\n')
        return pieces

@dataclass(frozen=True)
class ReturningTupleHookBody(SiblingHookBody):
    prep: tuple[ast.stmt, ...]
    args: tuple[ast.expr, ...]
    def render_body(self, source: str, source_lines: Sequence[str], inner_indent: str) -> list[str]:
        pieces = [_statement_source_block(source_lines, statement, inner_indent) for statement in self.prep]
        pieces.append(f"""{inner_indent}return {('()' if not self.args else f'({_render_safe_expr(source, self.args[0])},)' if len(self.args) == 1 else f"({', '.join((_render_safe_expr(source, arg) for arg in self.args))})")}\n""")
        return pieces

@dataclass(frozen=True)
class ReturningBoolOpHookBody(SiblingHookBody):
    prep: tuple[ast.stmt, ...]
    op: ast.boolop
    operands: tuple[ast.expr, ...]
    def render_body(self, source: str, source_lines: Sequence[str], inner_indent: str) -> list[str]:
        pieces = [_statement_source_block(source_lines, statement, inner_indent) for statement in self.prep]
        pieces.append(f'{inner_indent}return {(_render_safe_expr(source, self.operands[0]) if len(self.operands) == 1 else _join_boolop_sources(source, self.op, self.operands))}\n')
        return pieces

@dataclass(frozen=True, kw_only=True)
class SiblingBodyTemplate(ABC):
    def render_hook_declaration(self, hook_declaration, declaring_method, hook_name, indent, method_kind, source_lines, *, extra_params):
        if self._fn_render_hook_declaration is not None: return self._fn_render_hook_declaration(self, hook_declaration, declaring_method, hook_name, indent, method_kind, source_lines, extra_params=extra_params)
        return hook_declaration.render(declaring_method, hook_name, indent, method_kind, source_lines, extra_params=extra_params, preserve_return_annotation=False)
    _state: tuple[object, ...] = ()
    _fn_render_template_call: object = None
    _fn_import_checked_statements: object = None
    _fn_concrete_default_hook_for: object = None
    _fn_render_hook_declaration: object = None
    def render_template_call(self, hoist_source, hoist_source_lines, hook_call, inner_indent):
        if self._fn_render_template_call is not None: return self._fn_render_template_call(self, hoist_source, hoist_source_lines, hook_call, inner_indent)
        raise NotImplementedError
    def import_checked_statements(self):
        if self._fn_import_checked_statements is not None: return self._fn_import_checked_statements(self)
        raise NotImplementedError
    def concrete_default_hook_for(self, declaring_sibling, first_sibling, prefix_locals):
        if self._fn_concrete_default_hook_for is not None: return self._fn_concrete_default_hook_for(self, declaring_sibling, first_sibling, prefix_locals)
        return None

def _directhooktemplate_render_template_call(self, hoist_source, hoist_source_lines, hook_call, inner_indent): return (f'{inner_indent}return (yield from {hook_call})\n' if self._state[0] else f'{inner_indent}yield from {hook_call}\n') if self._state[1] else f'{inner_indent}return {hook_call}\n' if self._state[0] else f'{inner_indent}{hook_call}\n'
def DirectHookTemplate(forward_return: bool, is_generator: bool) -> SiblingBodyTemplate: return SiblingBodyTemplate(_state=(forward_return, is_generator), _fn_render_template_call=_directhooktemplate_render_template_call, _fn_import_checked_statements=lambda self: (), _fn_render_hook_declaration=lambda self, hook_declaration, declaring_method, hook_name, indent, method_kind, source_lines, *, extra_params: hook_declaration.render(declaring_method, hook_name, indent, method_kind, source_lines, extra_params=extra_params, preserve_return_annotation=True))
def ReturnCallTemplate(import_checked_stmt: ast.stmt, template_stmt: ast.stmt, template_call: ast.Call, varying_slot_expr: ast.expr, hoist_var_name: str | None = None) -> SiblingBodyTemplate: return SiblingBodyTemplate(_state=(template_stmt, template_call, varying_slot_expr, hoist_var_name, import_checked_stmt), _fn_import_checked_statements=lambda self: (self._state[4],), _fn_render_template_call=lambda self, hoist_source, hoist_source_lines, hook_call, inner_indent: f'{inner_indent}{self._state[3]} = {hook_call}\n{_render_statement_with_expr_replaced(hoist_source, self._state[0], self._state[2], self._state[3], inner_indent)}' if self._state[3] is not None else _render_statement_with_expr_replaced(hoist_source, self._state[0], self._state[2], hook_call, inner_indent))

def _variadicreturncalltemplate_render_template_call(self, hoist_source: str, hoist_source_lines: Sequence[str], hook_call: str, inner_indent: str) -> str:
    func_src = _render_expr_source(hoist_source, self._state[0].func)
    all_args = ', '.join((f'*{self._state[4]}' if self._state[4] is not None else f'*{hook_call}', *[f'{kw.name}={_render_safe_expr(hoist_source, kw.value)}' for kw in CallKeywords.of(self._state[3]).named]))
    call_text = f'await {func_src}({all_args})' if self._state[2] else f'{func_src}({all_args})'
    stmt_text = f'return {call_text}' if self._state[1] else call_text
    return f'{inner_indent}{self._state[4]} = {hook_call}\n{inner_indent}{stmt_text}\n' if self._state[4] is not None else f'{inner_indent}{stmt_text}\n'
def VariadicReturnCallTemplate(import_checked_stmt: ast.stmt, template_call: ast.Call, is_return: bool, is_await: bool, fixed_keywords: tuple[ast.keyword, ...], hoist_var_name: str | None = None) -> SiblingBodyTemplate: return SiblingBodyTemplate(_state=(template_call, is_return, is_await, fixed_keywords, hoist_var_name, import_checked_stmt), _fn_import_checked_statements=lambda self: (self._state[5],), _fn_render_template_call=_variadicreturncalltemplate_render_template_call)

def _multislotreturncalltemplate_render_template_call(self, hoist_source: str, hoist_source_lines: Sequence[str], hook_call: str, inner_indent: str) -> str:
    template_call, is_return, is_await, pos_vars, kw_vars, slot_vars = self._state[:6]
    func_src = _render_expr_source(hoist_source, template_call.func)
    rendered_args: list[str] = [pos_vars[idx] if idx in pos_vars else _render_safe_expr(hoist_source, arg) for idx, arg in enumerate(template_call.args)]
    for idx, kw in enumerate(template_call.keywords):
        if kw.arg:
            val_text = kw_vars[idx] if idx in kw_vars else _render_safe_expr(hoist_source, kw.value)
            rendered_args.append(f'{kw.arg}={val_text}')
    call_text = f"await {func_src}({', '.join(rendered_args)})" if is_await else f"{func_src}({', '.join(rendered_args)})"
    stmt_text = f'return {call_text}' if is_return else call_text
    lhs = ', '.join(slot_vars)
    return f'{inner_indent}{lhs} = {hook_call}\n{inner_indent}{stmt_text}\n'

def MultiSlotReturnCallTemplate(import_checked_stmt: ast.stmt, template_call: ast.Call, is_return: bool, is_await: bool, pos_vars: Mapping[int, str], kw_vars: Mapping[int, str], slot_vars: tuple[str, ...]) -> SiblingBodyTemplate:
    return SiblingBodyTemplate(_state=(template_call, is_return, is_await, dict(pos_vars), dict(kw_vars), slot_vars, import_checked_stmt), _fn_import_checked_statements=lambda self: (self._state[6],), _fn_render_template_call=_multislotreturncalltemplate_render_template_call)

def _render_partial_hook_item(
    source: str, func_expr: ast.expr, extra_kws: tuple[ast.keyword, ...]
) -> str:
    func_text = _render_safe_expr(source, func_expr)
    kw_parts = [f"{kw.arg}={_render_safe_expr(source, kw.value)}" for kw in extra_kws if kw.arg]
    return f"partial({func_text}, {', '.join(kw_parts)})"


def _trailingchainhookbody_render_body(self, source, source_lines, inner_indent):
    prep, item_renderers = self._state[:2]
    pieces = [_statement_source_block(source_lines, stmt, inner_indent) for stmt in prep]
    rendered = [fn(source) for fn in item_renderers]
    if not rendered:
        ret_val = "()"
    elif len(rendered) == 1:
        ret_val = f"({rendered[0]},)"
    else:
        ret_val = f"({', '.join(rendered)})"
    pieces.append(f"{inner_indent}return {ret_val}\n")
    return pieces


def TrailingChainHookBody(
    prep: tuple[ast.stmt, ...],
    item_renderers: tuple[Callable[[str], str], ...],
    needs_partial: bool,
) -> SiblingHookBody:
    req = (("partial", "from functools import partial\n"),) if needs_partial else ()
    return SiblingHookBody(
        _state=(prep, item_renderers),
        _fn_render_body=_trailingchainhookbody_render_body,
        required_runtime_imports=req,
    )


def _render_parameterized_call(
    hoist_source: str,
    template_call: ast.Call,
    func_override: str,
    pos_vars: Mapping[int, str],
    kw_vars: Mapping[int, str],
    allowed_kw_names: frozenset[str],
) -> str:
    func_src = func_override if func_override else _render_expr_source(hoist_source, template_call.func)
    rendered_args: list[str] = [
        pos_vars[idx] if idx in pos_vars else _render_safe_expr(hoist_source, arg)
        for idx, arg in enumerate(template_call.args)
    ]
    for idx, kw in enumerate(template_call.keywords):
        if not kw.arg or kw.arg not in allowed_kw_names:
            continue
        val_text = kw_vars[idx] if idx in kw_vars else _render_safe_expr(hoist_source, kw.value)
        rendered_args.append(f"{kw.arg}={val_text}")
    return f"{func_src}({', '.join(rendered_args)})"


def _trailingcallchaintemplate_render_template_call(
    self,
    hoist_source,
    hoist_source_lines,
    hook_call,
    inner_indent,
):
    (
        slot_vars,
        commuted_stmt,
        builder_var,
        builder_call,
        factory_var,
        common_kw_names,
        b_pos_vars,
        b_kw_vars,
        final_call,
        is_return,
        f_pos_vars,
        f_kw_vars,
        _checked,
    ) = self._state
    lhs = f"{slot_vars[0]}," if len(slot_vars) == 1 else ", ".join(slot_vars)
    pieces: list[str] = [f"{inner_indent}{lhs} = {hook_call}\n"]
    if commuted_stmt:
        pieces.append(_statement_source_block(hoist_source_lines, commuted_stmt, inner_indent))
    b_text = _render_parameterized_call(
        hoist_source,
        builder_call,
        factory_var,
        b_pos_vars,
        b_kw_vars,
        frozenset(common_kw_names),
    )
    pieces.append(f"{inner_indent}{builder_var} = {b_text}\n")
    f_text = _render_parameterized_call(
        hoist_source,
        final_call,
        "",
        f_pos_vars,
        f_kw_vars,
        frozenset(kw.arg for kw in final_call.keywords if kw.arg),
    )
    f_stmt = f"return {f_text}" if is_return else f_text
    pieces.append(f"{inner_indent}{f_stmt}\n")
    return "".join(pieces)


def TrailingCallChainTemplate(
    *,
    slot_vars: tuple[str, ...],
    commuted_stmt: ast.stmt | None,
    builder_var: str,
    builder_call: ast.Call,
    factory_var: str,
    common_kw_names: tuple[str, ...],
    b_pos_vars: Mapping[int, str],
    b_kw_vars: Mapping[int, str],
    final_call: ast.Call,
    is_return: bool,
    f_pos_vars: Mapping[int, str],
    f_kw_vars: Mapping[int, str],
    import_checked_stmts: tuple[ast.stmt, ...],
) -> SiblingBodyTemplate:
    return SiblingBodyTemplate(
        _state=(
            slot_vars,
            commuted_stmt,
            builder_var,
            builder_call,
            factory_var,
            common_kw_names,
            dict(b_pos_vars),
            dict(b_kw_vars),
            final_call,
            is_return,
            dict(f_pos_vars),
            dict(f_kw_vars),
            import_checked_stmts,
        ),
        _fn_import_checked_statements=lambda self: self._state[12],
        _fn_render_template_call=_trailingcallchaintemplate_render_template_call,
    )


_UNSAFE_CLOSURE_EXPR_NODES = (ast.Lambda, *YIELD_EXPRESSION_NODES)


def _block_always_exits(statements: Sequence[ast.stmt]) -> bool:
    return bool(statements) and (is_ast(statements[-1], ast.Return) or is_ast(statements[-1], ast.Raise))


def _definite_prep_bound_names(statements: Sequence[ast.stmt]) -> tuple[str, ...]:
    names: list[str] = []

    def _add(nm: str) -> None:
        if nm and nm not in names:
            names.append(nm)

    for stmt in statements:
        if assign_node := as_ast(stmt, ast.Assign):
            for tgt in assign_node.targets:
                for nm in _ordered_target_names(tgt) or ():
                    _add(nm)
        elif (ann_node := as_ast(stmt, ast.AnnAssign)) and as_ast(ann_node.value, ast.expr):
            _add(name_id(ann_node.target) or "")
        elif aug_node := as_ast(stmt, ast.AugAssign):
            _add(name_id(aug_node.target) or "")
        elif (if_node := as_ast(stmt, ast.If)) and if_node.orelse:
            if_exits = _block_always_exits(if_node.body)
            else_exits = _block_always_exits(if_node.orelse)
            if if_exits and not else_exits:
                for nm in _definite_prep_bound_names(if_node.orelse):
                    _add(nm)
            elif else_exits and not if_exits:
                for nm in _definite_prep_bound_names(if_node.body):
                    _add(nm)
            elif not (if_exits or else_exits):
                else_set = set(_definite_prep_bound_names(if_node.orelse))
                for nm in _definite_prep_bound_names(if_node.body):
                    if nm in else_set:
                        _add(nm)
    return tuple(names)


def _extract_builder_assign(stmt: ast.stmt) -> tuple[str, ast.Call] | None:
    if (assign_node := as_ast(stmt, ast.Assign)) and len(assign_node.targets) == 1:
        var_nm = name_id(assign_node.targets[0])
        call_node = as_ast(assign_node.value, ast.Call)
        return (var_nm, call_node) if (var_nm and call_node) else None
    if ann_node := as_ast(stmt, ast.AnnAssign):
        var_nm = name_id(ann_node.target)
        call_node = as_ast(ann_node.value, ast.Call)
        return (var_nm, call_node) if (var_nm and call_node) else None
    return None


def _call_has_splats(call_node: ast.Call) -> bool:
    if CallKeywords.of(call_node.keywords).splats:
        return True
    return any(is_ast(arg, ast.Starred) for arg in call_node.args)


def _assigned_call_node(stmt: ast.stmt) -> ast.Call | None:
    if assign_node := as_ast(stmt, ast.Assign):
        return as_ast(assign_node.value, ast.Call)
    if ann_node := as_ast(stmt, ast.AnnAssign):
        return as_ast(ann_node.value, ast.Call)
    return None


def _trailing_stmt_call_node(stmt: ast.stmt) -> tuple[bool, ast.Call] | None:
    if (ret_node := as_ast(stmt, ast.Return)) and (ret_call := as_ast(ret_node.value, ast.Call)):
        return (True, ret_call)
    if (expr_node := as_ast(stmt, ast.Expr)) and (expr_call := as_ast(expr_node.value, ast.Call)):
        return (False, expr_call)
    return None


def _sanitize_template_locals(stmt: ast.stmt, local_names: frozenset[str], *, mask_call_func: bool = False) -> ast.stmt:
    cloned = copy.deepcopy(stmt)
    if mask_call_func and (c := _assigned_call_node(cloned)):
        c.func = ast.copy_location(ast.Constant(value=None), c.func)
    for node in ast.walk(cloned):
        if (name_node := as_ast(node, ast.Name)) and is_load_context(name_node.ctx):
            if name_node.id in local_names:
                name_node.id = "object"
    return cloned

@dataclass(frozen=True)
class BoolOpTemplate(SiblingBodyTemplate):
    op: ast.boolop
    shared_operands: tuple[ast.expr, ...]
    hook_first: bool
    def render_template_call(self, hoist_source: str, hoist_source_lines: Sequence[str], hook_call: str, inner_indent: str) -> str:
        shared_parts = [_render_boolop_atom(hoist_source, expr) for expr in self.shared_operands]
        joined = (' and ' if isinstance(self.op, ast.And) else ' or ').join([hook_call, *shared_parts] if self.hook_first else [*shared_parts, hook_call])
        return f"{inner_indent}return {(f'({joined})' if '\n' in joined else joined)}\n"
    def import_checked_statements(self) -> tuple[ast.stmt, ...]: return tuple((ast.Expr(value=expr) for expr in self.shared_operands))

def _trailingguardedsteptemplate_render_template_call(self, hoist_source: str, hoist_source_lines: Sequence[str], hook_call: str, inner_indent: str) -> str:
    body_indent = f'{inner_indent}    '
    pieces = [f'{inner_indent}if {hook_call}:\n']
    pieces.extend((_statement_source_block(hoist_source_lines, statement, body_indent) for statement in self._state[0]))
    return ''.join(pieces)
def _trailingguardedsteptemplate_import_checked_statements(self) -> tuple[ast.stmt, ...]: return self._state[0]
def _trailingguardedsteptemplate_concrete_default_hook_for(self, declaring_sibling: _SiblingMethod, first_sibling: _SiblingMethod, prefix_locals: frozenset[str]) -> HookDeclaration | None: return RETURN_FALSE_HOOK if _is_noop_statements((stmts := declaring_sibling.statements)) else RETURN_TRUE_HOOK if _statement_blocks_semantically_equal(first_sibling, declaring_sibling, self._state[0], stmts, prefix_locals) else None
def TrailingGuardedStepTemplate(guarded_body: tuple[ast.stmt, ...]) -> SiblingBodyTemplate: return SiblingBodyTemplate(_state=(guarded_body,), _fn_render_template_call=_trailingguardedsteptemplate_render_template_call, _fn_import_checked_statements=_trailingguardedsteptemplate_import_checked_statements, _fn_concrete_default_hook_for=_trailingguardedsteptemplate_concrete_default_hook_for)
def _guardedearlyreturnsuffixtemplate_render_template_call(self, hoist_source: str, hoist_source_lines: Sequence[str], hook_call: str, inner_indent: str) -> str:
    body_indent = f'{inner_indent}    '
    pieces = [f'{inner_indent}if {hook_call}:\n']
    pieces.extend((_statement_source_block(hoist_source_lines, statement, body_indent) for statement in self._state[0]))
    pieces.extend((_statement_source_block(hoist_source_lines, statement, inner_indent) for statement in self._state[1]))
    return ''.join(pieces)
def _guardedearlyreturnsuffixtemplate_import_checked_statements(self) -> tuple[ast.stmt, ...]: return (*self._state[0], *self._state[1])
def _guardedearlyreturnsuffixtemplate_concrete_default_hook_for(self, declaring_sibling: _SiblingMethod, first_sibling: _SiblingMethod, prefix_locals: frozenset[str]) -> HookDeclaration | None:
    stmts = declaring_sibling.statements
    return RETURN_TRUE_HOOK if _statement_blocks_semantically_equal(first_sibling, declaring_sibling, self._state[0], stmts, prefix_locals) else RETURN_FALSE_HOOK if _statement_blocks_semantically_equal(first_sibling, declaring_sibling, self._state[1], stmts, prefix_locals) else None
def GuardedEarlyReturnSuffixTemplate(early_return_body: tuple[ast.stmt, ...], shared_tail: tuple[ast.stmt, ...]) -> SiblingBodyTemplate: return SiblingBodyTemplate(_state=(early_return_body, shared_tail), _fn_render_template_call=_guardedearlyreturnsuffixtemplate_render_template_call, _fn_import_checked_statements=_guardedearlyreturnsuffixtemplate_import_checked_statements, _fn_concrete_default_hook_for=_guardedearlyreturnsuffixtemplate_concrete_default_hook_for)
def _sharedifguardtemplate_render_template_call(self, hoist_source: str, hoist_source_lines: Sequence[str], hook_call: str, inner_indent: str) -> str:
    test_src = _render_expr_source(hoist_source, self._state[0])
    if isinstance(self._state[0], ast.NamedExpr) and (not (test_src.startswith('(') and test_src.endswith(')'))): test_src = f'({test_src})'
    body_indent = f'{inner_indent}    '
    return f"{inner_indent}if {test_src}:\n{(f'{body_indent}return {hook_call}\n' if self._state[1] else f'{body_indent}{hook_call}\n')}"
def _sharedifguardtemplate_import_checked_statements(self) -> tuple[ast.stmt, ...]: return (ast.Expr(value=self._state[0]),)
def _sharedifguardtemplate_render_hook_declaration(self, hook_declaration: HookDeclaration, declaring_method: FunctionNode, hook_name: str, indent: str, method_kind: MethodKind, source_lines: Sequence[str], *, extra_params: ExtraHookParams) -> str: return hook_declaration.render(declaring_method, hook_name, indent, method_kind, source_lines, extra_params=extra_params, preserve_return_annotation=self._state[1])
def SharedIfGuardTemplate(test: ast.expr, forward_return: bool) -> SiblingBodyTemplate: return SiblingBodyTemplate(_state=(test, forward_return), _fn_render_template_call=_sharedifguardtemplate_render_template_call, _fn_import_checked_statements=_sharedifguardtemplate_import_checked_statements, _fn_render_hook_declaration=_sharedifguardtemplate_render_hook_declaration)
def _sharedforlooptemplate_render_template_call(self, hoist_source, hoist_source_lines, hook_call, inner_indent): return f'{inner_indent}for {_render_expr_source(hoist_source, self._state[0])} in {_render_safe_expr(hoist_source, self._state[1])}:\n{inner_indent}    {hook_call}\n'
def _sharedforlooptemplate_import_checked_statements(self): return (ast.Expr(value=self._state[1]),)
def SharedForLoopTemplate(target: ast.expr, iter_expr: ast.expr) -> SiblingBodyTemplate: return SiblingBodyTemplate(_state=(target, iter_expr), _fn_render_template_call=_sharedforlooptemplate_render_template_call, _fn_import_checked_statements=_sharedforlooptemplate_import_checked_statements)
def _is_noop_statements(statements: Sequence[ast.stmt]) -> bool:
    if not statements: return True
    if len(statements) != 1: return False
    match statements[0]:
        case ast.Pass(): return True
        case ast.Expr(value=ast.Constant(value=value)) if value is Ellipsis: return True
        case ast.Return(value=None): return True
        case ast.Return(value=ast.Constant(value=None)): return True
    return False

def _statement_blocks_semantically_equal(first: _SiblingMethod, other: _SiblingMethod, block_a: Sequence[ast.stmt], block_b: Sequence[ast.stmt], prefix_locals: frozenset[str]) -> bool:
    if len(block_a) != len(block_b): return False
    local_names = set(prefix_locals)
    for stmt_a, stmt_b in zip(block_a, block_b, strict=True):
        if not SiblingOverrideStepHoist._statements_semantically_equal(first, other, stmt_a, stmt_b, frozenset(local_names)): return False
        local_names.update(LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names((stmt_a,)))
    return True

def _ordered_target_names(target: ast.expr) -> tuple[str, ...] | None:
    names: list[str] = []
    def walk(node: ast.expr) -> bool:
        match node:
            case ast.Name(id=bound):
                if bound not in names: names.append(bound)
                return True
            case ast.Tuple(elts=elts) | ast.List(elts=elts): return all((walk(elt) for elt in elts))
            case ast.Starred(value=inner): return walk(inner)
        return False
    return tuple(names) if walk(target) and names else None

def _ordered_named_expr_targets(expr: ast.expr) -> tuple[str, ...]:
    names: list[str] = []
    for node in ast.walk(expr):
        if isinstance(node, ast.NamedExpr) and node.target.id not in names: names.append(node.target.id)
    return tuple(names)

@dataclass(frozen=True)
class SiblingRewrite(ABC):
    child: OverlapClass
    method: FunctionNode
    _state: tuple[object, ...] = ()
    _fn_edits: object = None
    required_runtime_imports: tuple[tuple[str, str], ...] = ()
    def edits(self, snapshot: CodemodSourceSnapshot, declaring_file_path: str, rationale: str) -> tuple[NominalSourceEdit, ...]: return self._fn_edits(self, snapshot, declaring_file_path, rationale)

def _deleteemptysiblingoverride_edits(self, snapshot: CodemodSourceSnapshot, declaring_file_path: str, rationale: str) -> tuple[NominalSourceEdit, ...]:
    deletion = StatementDeletionSource(source=snapshot.sources_by_file_path[self.child.file_path], node=self.child.node, file_path=self.child.file_path)
    result: list[NominalSourceEdit] = list(deletion.physical_edits(file_path=self.child.file_path, replacements=deletion.replacements_for_statements((self.method,)), rationale=rationale))
    if self.child.file_path != declaring_file_path: result.extend(obsolete_import_edits(snapshot, self.child.file_path, (self.method,), rationale))
    return tuple(result)
def DeleteEmptySiblingOverride(child: OverlapClass, method: FunctionNode) -> SiblingRewrite: return SiblingRewrite(child=child, method=method, _fn_edits=_deleteemptysiblingoverride_edits)
def _rewritesiblingtohook_edits(self, snapshot: CodemodSourceSnapshot, declaring_file_path: str, rationale: str) -> tuple[NominalSourceEdit, ...]:
    source = snapshot.sources_by_file_path[self.child.file_path]
    source_lines = source.splitlines(keepends=True)
    body = ClassBodySourceAuthority(self.child.node, source)
    indent = body.indentation
    inner_indent = f'{indent}    '
    start, end = body.geometry.node_span_offsets(SourceNodeSpan(self.method, Include))
    pieces: list[str] = [f'{indent}@{dec}\n' for dec in self._state[3].sibling_hook_decorators(self.method)]
    pieces.extend((f'{indent}{line}\n' if line.strip() else '\n' for line in self._state[0].render_header(self.method, self._state[2], source_lines, extra_params=self._state[4]).splitlines()))
    if (docstring := _leading_docstring_stmt(self.method)) is not None: pieces.append(_statement_source_block(source_lines, docstring, inner_indent))
    pieces.extend(self._state[0].render_body(source, source_lines, inner_indent))
    replacement = SourceTextSpanReplacement.from_offsets(start_offset=start, end_offset=end, replacement_source=''.join(pieces))
    result: list[NominalSourceEdit] = list(body.geometry.physical_edits(file_path=self.child.file_path, replacements=(replacement,), rationale=rationale))
    if self.child.file_path != declaring_file_path and self._state[1]: result.extend(obsolete_import_edits(snapshot, self.child.file_path, self._state[1], rationale))
    return tuple(result)
def RewriteSiblingToHook(child: OverlapClass, method: FunctionNode, hook_body: SiblingHookBody, dropped: tuple[ast.stmt, ...], hook_name: str, method_kind: MethodKind, extra_params: ExtraHookParams = ExtraHookParams()) -> SiblingRewrite: return SiblingRewrite(child=child, method=method, _state=(hook_body, dropped, hook_name, method_kind, extra_params), _fn_edits=_rewritesiblingtohook_edits, required_runtime_imports=hook_body.required_runtime_imports)
@dataclass(frozen=True)
class _SiblingMethod:
    owner: OverlapClass
    method: FunctionNode
    statements: tuple[ast.stmt, ...]
    scope: ClassBodyModuleScope
    class_bound_names: frozenset[str]

def _snapshot_sibling_override_step_candidates(snapshot: CodemodSourceSnapshot) -> tuple[SiblingOverrideStepCandidate, ...]: return snapshot.retained_operation_derivation((SiblingOverrideStepCandidate,), lambda: sibling_override_step_candidates(snapshot.class_overlap_verdicts, snapshot.compact_class_projections))

def _snapshot_sibling_override_step_by_evidence(snapshot: CodemodSourceSnapshot) -> dict[frozenset[tuple[str, str]], SiblingOverrideStepCandidate]:
    return snapshot.retained_operation_derivation((SiblingOverrideStepCandidate, 'by_evidence'), lambda: {frozenset(((indexed.file_path, f'{indexed.qualname}.{cand.name}') for indexed, _line in cand.overriding)): cand for cand in _snapshot_sibling_override_step_candidates(snapshot)})

@dataclass(frozen=True)
class SiblingOverrideStepHoist:
    candidate: SiblingOverrideStepCandidate
    declaring: OverlapClass
    declaring_method: FunctionNode
    method_kind: MethodKind
    hook_name: str
    hook_declaration: HookDeclaration
    prefix: tuple[ast.stmt, ...]
    suffix: tuple[ast.stmt, ...]
    hoist_source_owner: OverlapClass
    rewrites: tuple[SiblingRewrite, ...]
    body_template: SiblingBodyTemplate
    extra_params: ExtraHookParams = ExtraHookParams()
    hoisted_step_expr: HoistedStepExpression | None = None
    method_owner: OverlapClass | None = None
    @property
    def effective_method_owner(self) -> OverlapClass: return self.method_owner or self.declaring
    @property
    def replaces_declaring_method(self) -> bool: return self.effective_method_owner.symbol == self.declaring.symbol
    @classmethod
    def _direct_candidate_for_declaring(cls, snapshot: CodemodSourceSnapshot, declaring_symbol: str, member_name: str) -> list[SiblingOverrideStepCandidate]:
        verdicts = snapshot.class_overlap_verdicts
        index, bodies = (verdicts.class_index, verdicts.bodies)
        methods: dict[str, dict[str, CompactClassMethod]] = defaultdict(dict)
        for projection in snapshot.compact_class_projections:
            for method in projection.class_methods:
                methods[method.class_symbol][method.method_name] = method
        overriders = [sym for sym in index.descendant_symbols(declaring_symbol) if sym in bodies.declarations_by_symbol and member_name in methods.get(sym, ()) and (idx_sym := index.class_for(sym)) and member_name not in idx_sym.abstract_method_names]
        if len(overriders) < 2: return []
        declared_full = frozenset((nm for owned in methods.values() for nm in owned))
        cands = _step_candidates_for_declaring(verdicts, methods, declared_full, {}, declaring_symbol, {member_name: overriders})
        return [cand for _key, cand in cands if cand.name == member_name]
    @classmethod
    def proved(cls, snapshot: CodemodSourceSnapshot, declaring_target, member_name: str, hook_name: str) -> SiblingOverrideStepHoist:
        declaring = OverlapClass.require(snapshot, declaring_target)
        NeedsInput.fail_if(member_name.startswith('__') and member_name.endswith('__'), f'`{declaring.qualname}.{member_name}` is a dunder method; NRA needs a proof that splitting it into a template method leaves class creation and callers unchanged', NeededInput.PROOF)
        verdicts = snapshot.class_overlap_verdicts
        matches = [candidate for candidate in _snapshot_sibling_override_step_candidates(snapshot) if candidate.declaring.symbol == declaring.symbol and candidate.name == member_name]
        if not matches:
            matches = cls._direct_candidate_for_declaring(snapshot, declaring.symbol, member_name)
        if len(matches) != 1:
            raise NeedsInput(f'expected one sibling-override-step group for `{declaring.qualname}.{member_name}`, found {len(matches)}', NeededInput.SOURCE_CHANGE)
        candidate, = matches
        NeedsInput.fail_if(not candidate.restated, f'`{declaring.qualname}.{member_name}` has only omitted steps and no shared step across every override', NeededInput.SOURCE_CHANGE)
        declaring_ancestry = require_static_c3(snapshot, declaring.facts)
        if any((member_name in declared_names(statement) for statement in declaring.node.body)):
            method_owner = declaring
        else:
            binder_symbol = NeedsInput.require_some(next_binder(verdicts, verdicts.linearized(declaring.symbol)[1:], member_name), f'`{declaring.qualname}` neither declares nor inherits `{member_name}`', NeededInput.PROOF)
            method_owner = OverlapClass.for_symbol(snapshot, binder_symbol)
        declaring_method, declaring_kind = cls._require_single_method(method_owner, member_name, allow_abstract=True)
        declaring_sig = _parameter_signature_key(declaring_method)
        NeedsInput.fail_if(not (positional := (*declaring_method.args.posonlyargs, *declaring_method.args.args)), f'`{declaring.qualname}.{member_name}` takes no receiver parameter', NeededInput.PROOF)
        receiver_name = positional[0].arg
        param_names = _all_parameter_names(declaring_method)
        _siblings: list[_SiblingMethod] = []
        sibling_kinds: list[MethodKind] = []
        for indexed, _line in candidate.overriding:
            _child = OverlapClass.for_symbol(snapshot, indexed.symbol)
            method, child_kind = cls._require_single_method(_child, member_name, allow_abstract=False)
            sibling_kinds.append(child_kind)
            NeedsInput.fail_if(_parameter_signature_key(method) != declaring_sig, f'`{_child.qualname}.{member_name}` has a different parameter signature from `{candidate.declaring.qualname}.{member_name}`', NeededInput.PROOF)
            scope = ClassBodyModuleScope.for_lines(snapshot.parsed_module_for_source_path(_child.file_path), (_child.node.lineno,))[_child.node.lineno]
            class_bound = LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names(_child.node.body)
            _siblings.append(_SiblingMethod(_child, method, tuple(_trim_leading_docstring(list(method.body))), scope, class_bound))
        effective_kind = declaring_kind.effective_for_siblings(sibling_kinds, unanswered=candidate.unanswered)
        for _sibling, child_kind in zip(_siblings, sibling_kinds, strict=True):
            NeedsInput.fail_if(child_kind != effective_kind, f'`{_sibling.owner.qualname}.{member_name}` has a different descriptor kind from `{candidate.declaring.qualname}.{member_name}`', NeededInput.PROOF)
        siblings, method_kind = (tuple(_siblings), effective_kind)
        for sibling in siblings:
            NeedsInput.fail_if(PythonSourcePathPolicy.crosses_test_to_production_boundary(sibling.owner.file_path, declaring.file_path), f'test-module subclass `{sibling.owner.qualname}` in {sibling.owner.file_path} cannot hoist `{member_name}` into production class `{declaring.qualname}` in {declaring.file_path}', NeededInput.SOURCE_CHANGE)
        NeedsInput.fail_if((is_generator := any((_contains_node_type(sibling.statements, YIELD_EXPRESSION_NODES) for sibling in siblings))) and isinstance(declaring_method, ast.AsyncFunctionDef), f'`{declaring.qualname}.{member_name}` is an async generator method; NRA needs an async-generator delegation proof before splitting it', NeededInput.PROOF)
        restated_calls = frozenset(candidate.restated)
        declaring_sibling: _SiblingMethod | None = _SiblingMethod(declaring, declaring_method, tuple(_trim_leading_docstring(list(declaring_method.body))), ClassBodyModuleScope.for_lines(snapshot.parsed_module_for_source_path(declaring.file_path), (declaring.node.lineno,))[declaring.node.lineno], LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names(declaring.node.body)) if method_owner.symbol == declaring.symbol and not candidate.unanswered and (not _calls_super_member(declaring_method, member_name)) and cls._has_live_base_method_callers(snapshot, verdicts, declaring, tuple((sibling.owner for sibling in siblings)), member_name) else None
        if (declaring_is_generator := (declaring_sibling is not None and _contains_node_type(declaring_sibling.statements, YIELD_EXPRESSION_NODES))) and isinstance(declaring_method, ast.AsyncFunctionDef):
            declaring_sibling = None
        hoist_source_owner = siblings[0].owner
        concrete_default_hook: HookDeclaration | None = None
        declaring_middle: tuple[ast.stmt, ...] = ()
        hoisted_step_expr: HoistedStepExpression | None = None
        sibling_step_matches: tuple[tuple[int, ast.expr], ...] = ()
        declaring_step_match: tuple[int, ast.expr] | None = None
        matched_body_template: SiblingBodyTemplate | None = None
        matched_hook_bodies: tuple[SiblingHookBody, ...] = ()
        extra_names: list[str] = []
        extra_annotations: dict[str, ast.expr] = {}
        if declaring_sibling is not None:
            combined_siblings = (declaring_sibling, *siblings)
            c_prefix_len, c_suffix_len, c_extra_names, c_extra_annotations = cls._shared_prefix_and_suffix(declaring_method, combined_siblings, param_names)
            c_prefix = declaring_sibling.statements[:c_prefix_len]
            c_suffix = declaring_sibling.statements[len(declaring_sibling.statements) - c_suffix_len:] if c_suffix_len else ()
            c_raw_middles = tuple((sibling.statements[c_prefix_len:len(sibling.statements) - c_suffix_len] for sibling in combined_siblings))
            c_has_edge = bool((*c_prefix, *c_suffix)) and _statement_calls_any_step((*c_prefix, *c_suffix), receiver_name, restated_calls)
            c_prefix_locals = frozenset((*param_names, *LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names(c_prefix)))
            c_step_match = None if c_has_edge else cls._detect_hoisted_step_expr(combined_siblings, c_raw_middles, c_prefix_locals, receiver_name, restated_calls)
            if (c_has_edge or c_step_match is not None) and any(c_raw_middles[1:]):
                prefix_len = c_prefix_len
                suffix_len = c_suffix_len
                prefix = c_prefix
                suffix = c_suffix
                raw_middles = c_raw_middles[1:]
                declaring_raw_middle = c_raw_middles[0]
                has_edge_step = c_has_edge
                extra_names = list(c_extra_names)
                extra_annotations = dict(c_extra_annotations)
                hoist_source_owner = declaring
                is_generator = is_generator or declaring_is_generator
                if c_step_match is not None:
                    hoisted_step_expr, all_step_matches = c_step_match
                    declaring_step_match = all_step_matches[0]
                    sibling_step_matches = all_step_matches[1:]
                    extra_names.append(hoisted_step_expr.var_name)
                else: declaring_step_match = None
                declaring_middle = declaring_raw_middle
                if hoisted_step_expr is not None and declaring_step_match is not None:
                    d_idx, d_expr = declaring_step_match
                    step_var = hoisted_step_expr.var_name
                    match declaring_raw_middle[d_idx]:
                        case ast.Assign(targets=[ast.Name(id=bound)], value=val) if d_idx == 0 and bound == step_var and (val is d_expr):
                            declaring_middle = declaring_raw_middle[1:]
                            decl_expr_repl = None
                        case ast.Expr(value=val) if d_idx == 0 and val is d_expr:
                            declaring_middle = declaring_raw_middle[1:]
                            decl_expr_repl = None
                        case _: decl_expr_repl = (d_idx, d_expr, step_var)
                else: decl_expr_repl = None
                concrete_default_hook = (EMPTY_GENERATOR_HOOK if is_generator else NO_OP_HOOK) if not declaring_middle else ConcreteMiddleHookDeclaration(middle=declaring_middle, source=snapshot.sources_by_file_path[declaring.file_path], expr_replacement=decl_expr_repl)
        if concrete_default_hook is None:
            prefix_len, suffix_len, prefix_extra_names, prefix_extra_annotations = cls._shared_prefix_and_suffix(declaring_method, siblings, param_names)
            prefix = siblings[0].statements[:prefix_len]
            suffix = siblings[0].statements[len(siblings[0].statements) - suffix_len:] if suffix_len else ()
            NeedsInput.fail_if(not any((raw_middles := tuple((sibling.statements[prefix_len:len(sibling.statements) - suffix_len] for sibling in siblings)))), f'every override of `{declaring.qualname}.{member_name}` is identical; lift the whole method instead', NeededInput.SOURCE_CHANGE)
            hoisted_edges = (*prefix, *suffix)
            has_edge_step = bool(hoisted_edges) and _statement_calls_any_step(hoisted_edges, receiver_name, restated_calls)
            extra_names = list(prefix_extra_names)
            extra_annotations = dict(prefix_extra_annotations)
            prefix_locals = frozenset((*param_names, *LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names(prefix)))
            if has_edge_step and not suffix and (not is_generator):
                if (call_match := cls._detect_trailing_call_template_only(siblings, raw_middles, prefix_locals, receiver_name, restated_calls)):
                    matched_body_template, matched_hook_bodies = call_match
            elif not has_edge_step:
                if (step_match := cls._detect_hoisted_step_expr(siblings, raw_middles, prefix_locals, receiver_name, restated_calls)):
                    hoisted_step_expr, sibling_step_matches = step_match
                    extra_names.append(hoisted_step_expr.var_name)
                elif not suffix and (not is_generator) and (template_match := cls._detect_body_template(siblings, raw_middles, prefix_locals, receiver_name, restated_calls)):
                    matched_body_template, matched_hook_bodies, template_extra_names = template_match
                    extra_names.extend(template_extra_names)
                    if declaring_sibling and not (prefix or suffix):
                        if not template_extra_names:
                            concrete_default_hook = matched_body_template.concrete_default_hook_for(declaring_sibling, siblings[0], prefix_locals)
        NeedsInput.fail_if(not has_edge_step and hoisted_step_expr is None and (matched_body_template is None), f'shared step(s) in `{siblings[0].owner.qualname}` and its siblings are not independent leading or trailing statements safe to hoist into a template method', NeededInput.SOURCE_CHANGE)
        NeedsInput.fail_if((extra_params := ExtraHookParams.for_method(declaring_method, extra_names, extra_annotations)) is None, f'shared step(s) in `{siblings[0].owner.qualname}` and its siblings bind locals that cannot be forwarded safely into the hook signature', NeededInput.SOURCE_CHANGE)
        effective_middles: list[tuple[ast.stmt, ...]] = []
        leading_replacements: list[tuple[int, ast.expr, str] | None] = []
        extra_dropped: list[tuple[ast.stmt, ...]] = []
        if hoisted_step_expr is not None:
            step_var = hoisted_step_expr.var_name
            for middle, (stmt_idx, step_expr) in zip(raw_middles, sibling_step_matches, strict=True):
                match (target_stmt := middle[stmt_idx]):
                    case ast.Assign(targets=[ast.Name(id=bound)], value=val) if stmt_idx == 0 and bound == step_var and (val is step_expr):
                        effective_middles.append(middle[1:])
                        leading_replacements.append(None)
                        extra_dropped.append((target_stmt,))
                    case ast.Expr(value=val) if stmt_idx == 0 and val is step_expr:
                        effective_middles.append(middle[1:])
                        leading_replacements.append(None)
                        extra_dropped.append((target_stmt,))
                    case _:
                        effective_middles.append(middle)
                        leading_replacements.append((stmt_idx, step_expr, step_var))
                        extra_dropped.append((ast.Expr(value=step_expr),))
        else:
            for middle in raw_middles:
                effective_middles.append(middle)
                leading_replacements.append(None)
                extra_dropped.append(())
        NeedsInput.fail_if(not any((middles := tuple(effective_middles))), f'every override of `{declaring.qualname}.{member_name}` is identical; lift the whole method instead', NeededInput.SOURCE_CHANGE)
        checked_middles = (declaring_middle, *middles) if declaring_middle else middles
        NeedsInput.fail_if(_contains_node_type(prefix, LOOP_CONTROL_NODES), f'leading step in `{declaring.qualname}.{member_name}` contains loop control flow', NeededInput.PROOF)
        NeedsInput.fail_if(suffix and any((_has_return_statement(_middle) for _middle in checked_middles)), f'an override of `{declaring.qualname}.{member_name}` returns early before the trailing step', NeededInput.PROOF)
        hook_declaration = concrete_default_hook if concrete_default_hook is not None else cls._select_hook_declaration(declaring_method, has_empty_middle=any((not middle for middle in middles)), is_generator=is_generator)
        children = tuple((sibling.owner for sibling in siblings))
        preserves_base_behavior = concrete_default_hook is not None
        class_index = verdicts.class_index
        for ancestor_symbol in verdicts.linearized(declaring.symbol):
            if (ancestor := class_index.class_for(ancestor_symbol)) is not None and (hook_name in ancestor.direct_declared_member_names or hook_name in ancestor.method_names):
                raise NeedsInput(f'`{ancestor.qualname}` already binds hook name `{hook_name}`', NeededInput.SOURCE_CHANGE)
        if not candidate.unanswered and (not preserves_base_behavior): cls._require_declaring_not_directly_used(snapshot, declaring, member_name)
        overriding_symbols = frozenset((_child_2.symbol for _child_2 in children))
        for _child_2 in children:
            if declaring.symbol not in (_order := verdicts.linearized(_child_2.symbol)): raise NeedsInput(f"`{declaring.qualname}` is not in `{_child_2.qualname}`'s MRO", NeededInput.PROOF)
            if (intervening := next_binder(verdicts, _order[1:_order.index(declaring.symbol)], member_name)) is not None:
                raise NeedsInput(f'`{intervening}` binds `{member_name}` between `{_child_2.qualname}` and `{declaring.qualname}`', NeededInput.PROOF)
        for desc_symbol in class_index.descendant_symbols(declaring.symbol):
            desc = OverlapClass.for_symbol(snapshot, desc_symbol)
            require_static_c3(snapshot, desc.facts)
            _order = verdicts.linearized(desc_symbol)
            NeedsInput.fail_if(hook_name in desc.bound_names, f'`{desc.qualname}` already binds hook name `{hook_name}`', NeededInput.SOURCE_CHANGE)
            if _calls_super_member(desc.node, member_name): raise NeedsInput(f'`{desc.qualname}` calls `super().{member_name}()`, which hoisting onto `{declaring.qualname}` would change', NeededInput.PROOF)
            if desc_symbol in overriding_symbols or declaring.symbol not in _order: continue
            before_declaring = _order[:_order.index(declaring.symbol)]
            if any((symbol in overriding_symbols for symbol in before_declaring)): continue
            if not next_binder(verdicts, before_declaring, member_name):
                if preserves_base_behavior or cls._remains_abstract(verdicts, _order, member_name, hook_is_abstract=hook_declaration.is_abstract and not next_binder(verdicts, before_declaring, hook_name)): continue
                if all((site.is_base or site.is_annotation or site.role == ClassReferenceRole.TYPE_TEST for site in ClassReferenceSites(snapshot, frozenset((desc.symbol,))).sites)): continue
                raise NeedsInput(f'`{desc.qualname}` inherits `{declaring.qualname}.{member_name}` without overriding it', NeededInput.PROOF)
        for sibling in siblings:
            child = sibling.owner
            ancestry = require_static_c3(snapshot, child.facts)
            order = verdicts.linearized(child.symbol)
            names = frozenset((member_name, hook_name))
            proof = MemberDeletionCreationProof(snapshot, child.facts, ancestry, f'`{child.qualname}.{member_name}`', names, frozenset(), MroWalk(order, order, child.symbol, names))
            RestatedOverrideDeletion.require_once_per_class(proof, child, sibling.method)
            RestatedOverrideDeletion.require_plain_decorators(proof, child)
            proof.require_unchanged()
            NamespaceReaders(snapshot).require_unread(child.facts, names)
        declaring_order = verdicts.linearized(declaring.symbol)
        declaring_names = frozenset((member_name, hook_name))
        declaring_proof = MemberDeletionCreationProof(snapshot, declaring.facts, declaring_ancestry, f'`{declaring.qualname}.{member_name}`', declaring_names, frozenset(), MroWalk(declaring_order, declaring_order, declaring.symbol, declaring_names))
        RestatedOverrideDeletion.require_plain_decorators(declaring_proof, declaring)
        declaring_proof.require_unchanged()
        NamespaceReaders(snapshot).require_unread(declaring.facts, declaring_names)
        if matched_body_template is not None:
            body_template: SiblingBodyTemplate = matched_body_template
        else:
            if is_generator: forward_return = not suffix and any((any((isinstance(node, ast.Return) and optional_values(node) for statement in middle for node in ast.walk(statement))) for middle in checked_middles))
            else:
                any_middle_returns = any((_has_return_statement(middle) for middle in checked_middles))
                forward_return = not suffix and (any_middle_returns or not _returns_none_annotation(declaring_method))
            body_template = DirectHookTemplate(forward_return=forward_return, is_generator=is_generator)
        rewrites_list: list[SiblingRewrite] = []
        for idx, (sibling, middle) in enumerate(zip(siblings, middles, strict=True)):
            if not middle: rewrites_list.append(DeleteEmptySiblingOverride(sibling.owner, sibling.method))
            else:
                hook_body: SiblingHookBody = matched_hook_bodies[idx] if matched_body_template is not None else DirectMiddleHookBody(middle=middle, leading_expr_replacement=leading_replacements[idx])
                rewrites_list.append(RewriteSiblingToHook(sibling.owner, sibling.method, hook_body, (*sibling.statements[:prefix_len], *(sibling.statements[len(sibling.statements) - suffix_len:] if suffix_len else ()), *extra_dropped[idx]), hook_name, method_kind, extra_params=extra_params))
        hoist = cls(candidate=candidate, declaring=declaring, declaring_method=declaring_method, method_kind=method_kind, hook_name=hook_name, hook_declaration=hook_declaration, prefix=prefix, suffix=suffix, hoist_source_owner=hoist_source_owner, rewrites=tuple(rewrites_list), body_template=body_template, extra_params=extra_params, hoisted_step_expr=hoisted_step_expr, method_owner=method_owner)
        if candidate.inherits_declaration:
            net_lines = hoist._net_line_delta(snapshot)
            NeedsInput.fail_if(net_lines >= 0, f'hoisting `{member_name}` onto intermediate base `{declaring.qualname}` does not compress source ({net_lines:+d} LOC; negative MDL)', NeededInput.SOURCE_CHANGE)
        return hoist
    @staticmethod
    def _require_single_method(owner: OverlapClass, member_name: str, *, allow_abstract: bool) -> tuple[FunctionNode, MethodKind]:
        if len((statements := [statement for statement in owner.node.body if member_name in declared_names(statement)])) != 1 or not isinstance(statements[0], ast.FunctionDef | ast.AsyncFunctionDef):
            raise NeedsInput(f'`{owner.qualname}.{member_name}` is not a single method definition', NeededInput.PROOF)
        return ((method := statements[0]), MethodKind.of(owner, method, allow_abstract=allow_abstract))
    @classmethod
    def _statements_semantically_equal(cls, first: _SiblingMethod, other: _SiblingMethod, stmt_a: ast.stmt, stmt_b: ast.stmt, local_names: frozenset[str]) -> bool:
        if ast.dump(stmt_a, include_attributes=False) != ast.dump(stmt_b, include_attributes=False) or reads_class_cell_or_private_name(stmt_a) or reads_class_cell_or_private_name(stmt_b) or _contains_node_type((stmt_a,), (ast.Global, ast.Nonlocal, ast.Yield, ast.YieldFrom)):
            return False
        for name in sorted({reference.id for reference in ModuleLexicalDependencyProjection.from_module(ast.Module(body=[stmt_a], type_ignores=[])).external_name_references if reference.id not in local_names}):
            if name in first.class_bound_names or name in other.class_bound_names: return False
            witness_a = first.scope.witness_for(name)
            witness_b = other.scope.witness_for(name)
            if witness_a is not None or witness_b is not None:
                if witness_a != witness_b: return False
            elif first.scope.deferred_for(name) is not None or other.scope.deferred_for(name) is not None: return False
        return True
    @classmethod
    def _shared_prefix_and_suffix(cls, declaring_method: FunctionNode, siblings: tuple[_SiblingMethod, ...], param_names: frozenset[str]) -> tuple[int, int, tuple[str, ...], dict[str, ast.expr]]:
        first = siblings[0]
        min_len = min((len(sibling.statements) for sibling in siblings))
        prefix_len = 0
        prefix_locals = set(param_names)
        while prefix_len < min_len:
            stmt_0 = first.statements[prefix_len]
            if all((cls._statements_semantically_equal(first, sibling, stmt_0, sibling.statements[prefix_len], frozenset(prefix_locals)) for sibling in siblings[1:])):
                prefix_locals.update(LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names((stmt_0,)))
                prefix_len += 1
            else: break
        max_suffix = min_len - prefix_len
        suffix_len = 0
        while suffix_len < max_suffix:
            stmt_0 = first.statements[len(first.statements) - 1 - suffix_len]
            if all((cls._statements_semantically_equal(first, sibling, stmt_0, sibling.statements[len(sibling.statements) - 1 - suffix_len], param_names) for sibling in siblings[1:])): suffix_len += 1
            else: break
        if suffix_len > 0:
            suffix_reads = _read_names(first.statements[len(first.statements) - suffix_len:])
            middles = tuple((sibling.statements[prefix_len:len(sibling.statements) - suffix_len] for sibling in siblings))
            if any((_has_return_statement(middle) or bool(suffix_reads & LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names(middle)) for middle in middles)): suffix_len = 0
        forwarded_names: tuple[str, ...] = ()
        forwarded_annotations: dict[str, ast.expr] = {}
        if prefix_len > 0 and (prefix_bound := LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names((candidate_prefix := first.statements[:prefix_len]))):
            middles = tuple((sibling.statements[prefix_len:len(sibling.statements) - suffix_len] for sibling in siblings))
            if (needed_from_prefix := (prefix_bound & {_item for middle in middles for _item in _read_names(middle)})):
                definite_names, definite_annotations = _ordered_definite_bindings(candidate_prefix)
                if not needed_from_prefix <= set(definite_names) or (extra_names := tuple((name for name in definite_names if name in needed_from_prefix and name not in param_names))) and ExtraHookParams.for_method(declaring_method, extra_names, definite_annotations) is None: prefix_len = 0
                else:
                    forwarded_names = extra_names
                    forwarded_annotations = {name: definite_annotations[name] for name in extra_names if name in definite_annotations}
        return (prefix_len, suffix_len, forwarded_names, forwarded_annotations)
    @classmethod
    def _detect_hoisted_step_expr(cls, siblings: tuple[_SiblingMethod, ...], raw_middles: tuple[tuple[ast.stmt, ...], ...], prefix_locals: frozenset[str], receiver_name: str, restated_calls: frozenset[str]) -> tuple[HoistedStepExpression, tuple[tuple[int, ast.expr], ...]] | None:
        if any((not middle for middle in raw_middles)): return None
        matches: list[tuple[int, ast.expr]] = []
        for middle in raw_middles:
            found_match: tuple[int, ast.expr] | None = None
            prep_bound: set[str] = set()
            for idx, stmt in enumerate(middle):
                if (found := _leading_unconditional_step_expr(stmt, receiver_name, restated_calls, scope_statements=middle)) is not None:
                    if _read_names((ast.Expr(value=found),)).isdisjoint(prep_bound): found_match = (idx, found)
                    break
                if not _is_pure_prep_stmt(stmt): break
                prep_bound.update(LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names((stmt,)))
            if found_match is None: return None
            matches.append(found_match)
        first = siblings[0]
        first_expr = matches[0][1]
        first_stmt = ast.Expr(value=first_expr)
        for sibling, (_idx, expr) in zip(siblings[1:], matches[1:], strict=True):
            if not cls._statements_semantically_equal(first, sibling, first_stmt, ast.Expr(value=expr), prefix_locals): return None
        assigned_names: set[str] = set()
        for middle, (stmt_idx, expr) in zip(raw_middles, matches, strict=True):
            if stmt_idx == 0:
                match middle[0]:
                    case ast.Assign(targets=[ast.Name(id=bound)], value=val) if val is expr: assigned_names.add(bound)
        forbidden: set[str] = set(prefix_locals)
        for middle, (stmt_idx, expr) in zip(raw_middles, matches, strict=True):
            match middle[stmt_idx]:
                case ast.Assign(targets=[ast.Name(id=bound)], value=val) if stmt_idx == 0 and val is expr and (len(assigned_names) == 1): rest = middle[1:]
                case _: rest = middle
            forbidden.update(_read_names(rest))
            forbidden.update(LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names(rest))
        if len(assigned_names) == 1 and (preferred := next(iter(assigned_names))).isidentifier() and (not keyword_module.iskeyword(preferred)) and (preferred not in prefix_locals):
            conflict = False
            for middle, (stmt_idx, expr) in zip(raw_middles, matches, strict=True):
                match middle[stmt_idx]:
                    case ast.Assign(targets=[ast.Name(id=bound)], value=val) if stmt_idx == 0 and bound == preferred and (val is expr): continue
                if preferred in _read_names(middle) or preferred in LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names(middle):
                    conflict = True
                    break
            if not conflict: return (HoistedStepExpression(var_name=preferred, expr=first_expr), tuple(matches))
        call_node = first_expr.value if isinstance(first_expr, ast.Await) and isinstance(first_expr.value, ast.Call) else first_expr
        raw_base = ((_receiver_call_path(call_node.func, receiver_name) if isinstance(call_node, ast.Call) else None) or 'step').rsplit('.', maxsplit=1)[-1].lstrip('_') or 'step'
        return None if (var_name := next((cand for cand in (raw_base, f'{raw_base}_value', f'_{raw_base}', f'_{raw_base}_value') if cand.isidentifier() and (not keyword_module.iskeyword(cand)) and (cand not in forbidden)), None)) is None else (HoistedStepExpression(var_name=var_name, expr=first_expr), tuple(matches))
    @classmethod
    def _detect_trailing_call_template_only(cls, siblings: tuple[_SiblingMethod, ...], raw_middles: tuple[tuple[ast.stmt, ...], ...], prefix_locals: frozenset[str], receiver_name: str, restated_calls: frozenset[str]) -> tuple[SiblingBodyTemplate, tuple[SiblingHookBody, ...]] | None:
        for detector in (cls._detect_trailing_call_chain_template, cls._detect_return_call_template, cls._detect_multi_slot_return_call_template, cls._detect_variadic_return_call_template):
            if (matched := detector(siblings, raw_middles, prefix_locals, receiver_name, restated_calls)): return matched
        return None
    @classmethod
    def _detect_body_template(cls, siblings: tuple[_SiblingMethod, ...], raw_middles: tuple[tuple[ast.stmt, ...], ...], prefix_locals: frozenset[str], receiver_name: str, restated_calls: frozenset[str]) -> tuple[SiblingBodyTemplate, tuple[SiblingHookBody, ...], tuple[str, ...]] | None:
        if (call_matched := cls._detect_trailing_call_template_only(siblings, raw_middles, prefix_locals, receiver_name, restated_calls)): return (*call_matched, ())
        for detector in (cls._detect_boolop_template, cls._detect_trailing_guarded_step_template, cls._detect_guarded_early_return_suffix_template):
            if (matched := detector(siblings, raw_middles, prefix_locals, receiver_name, restated_calls)): return (*matched, ())
        for extra_detector in (cls._detect_shared_if_guard_template, cls._detect_shared_for_loop_template):
            if (matched_extra := extra_detector(siblings, raw_middles, prefix_locals, receiver_name, restated_calls)): return matched_extra
        return None
    @classmethod
    def _detect_shared_if_guard_template(cls, siblings: tuple[_SiblingMethod, ...], raw_middles: tuple[tuple[ast.stmt, ...], ...], prefix_locals: frozenset[str], receiver_name: str, restated_calls: frozenset[str]) -> tuple[SiblingBodyTemplate, tuple[SiblingHookBody, ...], tuple[str, ...]] | None:
        tests: list[ast.expr] = []
        bodies: list[tuple[ast.stmt, ...]] = []
        for middle in raw_middles:
            if len(middle) != 1: return None
            match middle[0]:
                case ast.If(test=test, body=if_body, orelse=[]) if if_body:
                    if _contains_node_type(if_body, (ast.Break, ast.Continue, ast.Yield, ast.YieldFrom)): return None
                    tests.append(test)
                    bodies.append(tuple(if_body))
                case _: return None
        if not _statement_calls_any_step((ast.Expr(value=(first_test := tests[0])),), receiver_name, restated_calls): return None
        first = siblings[0]
        for sibling, other_test in zip(siblings[1:], tests[1:], strict=True):
            if not cls._statements_semantically_equal(first, sibling, ast.Expr(value=first_test), ast.Expr(value=other_test), prefix_locals): return None
        return (SharedIfGuardTemplate(test=first_test, forward_return=(forward_return := any((_has_return_statement(body) for body in bodies)))), tuple((DirectMiddleHookBody(middle=body, preserve_return_annotation=forward_return) for body in bodies)), tuple((name for name in _ordered_named_expr_targets(first_test) if name not in prefix_locals and any((name in _read_names(body) for body in bodies)))))
    @classmethod
    def _detect_shared_for_loop_template(cls, siblings: tuple[_SiblingMethod, ...], raw_middles: tuple[tuple[ast.stmt, ...], ...], prefix_locals: frozenset[str], receiver_name: str, restated_calls: frozenset[str]) -> tuple[SiblingBodyTemplate, tuple[SiblingHookBody, ...], tuple[str, ...]] | None:
        targets: list[ast.expr] = []
        iters: list[ast.expr] = []
        bodies: list[tuple[ast.stmt, ...]] = []
        for middle in raw_middles:
            if len(middle) != 1: return None
            match middle[0]:
                case ast.For(target=target, iter=iter_expr, body=loop_body, orelse=[]) if loop_body:
                    if _has_return_statement(loop_body) or _has_outer_loop_break(loop_body) or _contains_node_type(loop_body, YIELD_EXPRESSION_NODES): return None
                    targets.append(target)
                    iters.append(iter_expr)
                    bodies.append(tuple(loop_body))
                case _: return None
        if (target_names := _ordered_target_names((first_target := targets[0]))) is None or not _statement_calls_any_step((ast.Expr(value=(first_iter := iters[0])),), receiver_name, restated_calls): return None
        first_target_dump = ast.dump(first_target, include_attributes=False)
        first = siblings[0]
        for sibling, other_target, other_iter in zip(siblings[1:], targets[1:], iters[1:], strict=True):
            if ast.dump(other_target, include_attributes=False) != first_target_dump or not cls._statements_semantically_equal(first, sibling, ast.Expr(value=first_iter), ast.Expr(value=other_iter), prefix_locals):
                return None
        return (SharedForLoopTemplate(target=first_target, iter_expr=first_iter), tuple((LoopBodyHookBody(body=body) for body in bodies)), tuple((name for name in target_names if name not in prefix_locals and any((name in _read_names(body) for body in bodies)))))
    @staticmethod
    def _extract_uniform_call_middles(raw_middles: tuple[tuple[ast.stmt, ...], ...]) -> tuple[list[ast.Call], list[tuple[ast.stmt, ...]], type[ast.stmt], bool] | None:
        calls: list[ast.Call] = []
        wrappers: list[tuple[type[ast.stmt], bool]] = []
        preps: list[tuple[ast.stmt, ...]] = []
        for middle in raw_middles:
            if not middle or _has_return_statement((prep := middle[:-1])) or _contains_node_type(prep, YIELD_EXPRESSION_NODES): return None
            preps.append(prep)
            match middle[-1]:
                case ast.Return(value=ast.Await(value=ast.Call() as call)):
                    calls.append(call)
                    wrappers.append((ast.Return, True))
                case ast.Return(value=ast.Call() as call):
                    calls.append(call)
                    wrappers.append((ast.Return, False))
                case ast.Expr(value=ast.Await(value=ast.Call() as call)):
                    calls.append(call)
                    wrappers.append((ast.Expr, True))
                case ast.Expr(value=ast.Call() as call):
                    calls.append(call)
                    wrappers.append((ast.Expr, False))
                case _: return None
        if len(set(wrappers)) != 1: return None
        wrapper_cls, is_await = wrappers[0]
        return (calls, preps, wrapper_cls, is_await)
    @classmethod
    def _detect_return_call_template(cls, siblings: tuple[_SiblingMethod, ...], raw_middles: tuple[tuple[ast.stmt, ...], ...], prefix_locals: frozenset[str], receiver_name: str, restated_calls: frozenset[str]) -> tuple[SiblingBodyTemplate, tuple[SiblingHookBody, ...]] | None:
        if (extracted := cls._extract_uniform_call_middles(raw_middles)) is None: return None
        calls, preps, _, _ = extracted
        if _receiver_call_path((first_call := calls[0]).func, receiver_name) not in restated_calls or any((isinstance(arg, ast.Starred) for arg in first_call.args)) or CallKeywords.of(first_call.keywords).splats:
            return None
        kw_names = tuple((kw.arg for kw in first_call.keywords))
        first = siblings[0]
        for sibling, call in zip(siblings[1:], calls[1:], strict=True):
            if len(call.args) != len(first_call.args) or tuple((kw.arg for kw in call.keywords)) != kw_names or any((isinstance(arg, ast.Starred) for arg in call.args)) or (not cls._statements_semantically_equal(first, sibling, ast.Expr(value=first_call.func), ast.Expr(value=call.func), prefix_locals)):
                return None
        diff_pos: list[int] = [i for i in range(len(first_call.args)) if not all((cls._statements_semantically_equal(first, sibling, ast.Expr(value=first_call.args[i]), ast.Expr(value=call.args[i]), prefix_locals) for sibling, call in zip(siblings[1:], calls[1:], strict=True)))]
        diff_kw: list[int] = [j for j in range(len(first_call.keywords)) if not all((cls._statements_semantically_equal(first, sibling, ast.Expr(value=first_call.keywords[j].value), ast.Expr(value=call.keywords[j].value), prefix_locals) for sibling, call in zip(siblings[1:], calls[1:], strict=True)))]
        if len(diff_pos) + len(diff_kw) != 1: return None
        prep_bound = frozenset().union(*(LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names(prep) for prep in preps))
        if diff_pos:
            slot_index = diff_pos[0]
            slot_exprs = tuple((call.args[slot_index] for call in calls))
            fixed_exprs: list[ast.expr] = [*(arg for idx, arg in enumerate(first_call.args) if idx != slot_index), *(kw.value for kw in first_call.keywords)]
            has_earlier_args = slot_index > 0
            sanitized_call = ast.Call(func=first_call.func, args=[ast.Constant(value=None) if idx == slot_index else arg for idx, arg in enumerate(first_call.args)], keywords=list(first_call.keywords))
        else:
            kw_index = diff_kw[0]
            slot_exprs = tuple((call.keywords[kw_index].value for call in calls))
            fixed_exprs = [*first_call.args, *(kw.value for idx, kw in enumerate(first_call.keywords) if idx != kw_index)]
            has_earlier_args = bool(first_call.args) or kw_index > 0
            sanitized_keywords = [ast.keyword(arg=kw.arg, value=ast.Constant(value=None)) if idx == kw_index else kw for idx, kw in enumerate(first_call.keywords)]
            sanitized_call = ast.Call(func=first_call.func, args=list(first_call.args), keywords=sanitized_keywords)
        if prep_bound and _read_names(tuple((ast.Expr(value=expr) for expr in (first_call.func, *fixed_exprs)))) & prep_bound: return None
        has_prep = any((bool(prep) for prep in preps))
        hoist_var_name: str | None = None
        if has_prep:
            if has_earlier_args and not all((_is_pure_expr(expr) for expr in (first_call.func, *fixed_exprs))): return None
            forbidden = prefix_locals | _read_names((raw_middles[0][-1],))
            if not (hoist_var_name := next((name for name in ('_step_value', '_step_arg', '_hook_value') if name not in forbidden), None)): return None
        return (ReturnCallTemplate(template_stmt=raw_middles[0][-1], template_call=first_call, varying_slot_expr=slot_exprs[0], import_checked_stmt=ast.Expr(value=sanitized_call), hoist_var_name=hoist_var_name), ReturningExprHookBody.from_pairs(preps, slot_exprs))
    @staticmethod
    def _is_usable_slot_identifier(candidate_name: str, forbidden: set[str]) -> bool:
        if not candidate_name or candidate_name in forbidden:
            return False
        return candidate_name.isidentifier() and not keyword_module.iskeyword(candidate_name)
    @classmethod
    def _slot_expr_is_fixed(cls, first: _SiblingMethod, siblings: tuple[_SiblingMethod, ...], expr0: ast.expr, peer_exprs: Sequence[ast.expr], prep_bounds: Sequence[frozenset[str]], prefix_locals: frozenset[str]) -> bool:
        if not _is_pure_expr(expr0):
            return False
        if not all((_read_names((ast.Expr(value=pe),)).isdisjoint(pb) for pe, pb in zip(peer_exprs, prep_bounds, strict=True))):
            return False
        return all((cls._statements_semantically_equal(first, sib, ast.Expr(value=expr0), ast.Expr(value=pe), prefix_locals) for sib, pe in zip(siblings[1:], peer_exprs[1:], strict=True)))
    @classmethod
    def _try_extract_commuted_step(
        cls,
        preps_list: list[list[ast.stmt]],
        prefix_locals: frozenset[str],
        builder_var: str,
        receiver_name: str,
        restated_calls: frozenset[str],
    ) -> tuple[ast.stmt | None, frozenset[str]]:
        if any(not p for p in preps_list):
            return (None, frozenset())
        forbidden_targets = prefix_locals | frozenset({builder_var})
        found_indices: list[int] = []
        first_stmt: ast.stmt | None = None
        step_vars: tuple[str, ...] = ()
        for s_idx, p in enumerate(preps_list):
            match_at = -1
            for idx in range(len(p) - 1, -1, -1):
                st = p[idx]
                assign_st = as_ast(st, ast.Assign)
                if not assign_st or len(assign_st.targets) != 1:
                    continue
                call_st = as_ast(assign_st.value, ast.Call)
                if not call_st:
                    continue
                if _receiver_call_path(call_st.func, receiver_name) not in restated_calls:
                    continue
                t_names = _ordered_target_names(assign_st.targets[0])
                if not t_names or (set(t_names) & forbidden_targets):
                    continue
                tail = p[idx + 1 :]
                tail_bound = LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names(tail)
                tail_touched = tail_bound | _read_names(tail)
                if tail_touched & set(t_names):
                    continue
                if tail_bound & _read_names((st,)):
                    continue
                if not all(_is_pure_prep_stmt(ts) for ts in tail):
                    continue
                if s_idx == 0:
                    first_stmt = st
                    step_vars = t_names
                    match_at = idx
                    break
                if first_stmt and t_names == step_vars:
                    if ast.dump(st, include_attributes=False) == ast.dump(first_stmt, include_attributes=False):
                        match_at = idx
                        break
            if match_at < 0:
                return (None, frozenset())
            found_indices.append(match_at)
        for p, idx in zip(preps_list, found_indices, strict=True):
            p.pop(idx)
        return (first_stmt, frozenset(step_vars))

    @classmethod
    def _detect_trailing_call_chain_template(
        cls,
        siblings: tuple[_SiblingMethod, ...],
        raw_middles: tuple[tuple[ast.stmt, ...], ...],
        prefix_locals: frozenset[str],
        receiver_name: str,
        restated_calls: frozenset[str],
    ) -> tuple[SiblingBodyTemplate, tuple[SiblingHookBody, ...]] | None:
        if any(len(m) < 2 for m in raw_middles):
            return None
        final_calls: list[ast.Call] = []
        builder_calls: list[ast.Call] = []
        is_returns: list[bool] = []
        builder_var = ""
        for idx, m in enumerate(raw_middles):
            t_pair = _trailing_stmt_call_node(m[-1])
            if not t_pair:
                return None
            t_is_ret, f_call = t_pair
            is_returns.append(t_is_ret)
            if _call_has_splats(f_call):
                return None
            b_pair = _extract_builder_assign(m[-2])
            if not b_pair:
                return None
            b_var, b_call = b_pair
            if _call_has_splats(b_call):
                return None
            if idx == 0:
                builder_var = b_var
            elif b_var != builder_var:
                return None
            builder_calls.append(b_call)
            final_calls.append(f_call)
        if len(set(is_returns)) != 1:
            return None
        is_return = is_returns[0]
        first_final = final_calls[0]
        first_builder = builder_calls[0]
        if builder_var in prefix_locals:
            return None
        if builder_var not in _read_names((ast.Expr(value=first_final),)):
            return None
        if _receiver_call_path(first_final.func, receiver_name) not in restated_calls:
            return None
        if _contains_node_type((ast.Expr(value=first_final.func),), _UNSAFE_CLOSURE_EXPR_NODES):
            return None
        first = siblings[0]
        f_kw_names = tuple(kw.arg for kw in first_final.keywords)
        for sib, fc, bc in zip(siblings[1:], final_calls[1:], builder_calls[1:], strict=True):
            if len(fc.args) != len(first_final.args) or tuple(kw.arg for kw in fc.keywords) != f_kw_names:
                return None
            if len(bc.args) != len(first_builder.args):
                return None
            if not cls._statements_semantically_equal(first, sib, ast.Expr(value=first_final.func), ast.Expr(value=fc.func), prefix_locals):
                return None

        preps_mut = [list(m[:-2]) for m in raw_middles]
        for p in preps_mut:
            if builder_var in LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names(p):
                return None
            if _contains_node_type(p, (ast.Return, *YIELD_EXPRESSION_NODES)):
                return None
        commuted_stmt, commuted_vars = cls._try_extract_commuted_step(
            preps_mut, prefix_locals, builder_var, receiver_name, restated_calls
        )
        preps = tuple(tuple(p) for p in preps_mut)
        def_lists = [_definite_prep_bound_names(p) for p in preps]
        def_sets = [set(dl) for dl in def_lists]
        excluded_def = prefix_locals | frozenset({builder_var}) | commuted_vars
        common_def = [
            nm
            for nm in def_lists[0]
            if nm not in excluded_def and all(nm in ds for ds in def_sets[1:])
        ]
        cand_locals = prefix_locals | frozenset(common_def) | commuted_vars
        if commuted_stmt:
            if not all(cls._statements_semantically_equal(first, sib, commuted_stmt, commuted_stmt, cand_locals) for sib in siblings[1:]):
                return None

        common_kw_names = tuple(
            kw.arg
            for kw in first_builder.keywords
            if kw.arg and all(any(k2.arg == kw.arg for k2 in bc.keywords) for bc in builder_calls[1:])
        )
        if len(first_builder.args) + len(common_kw_names) < 2:
            return None

        def _expr_fixed(exprs: Sequence[ast.expr], loc: frozenset[str]) -> bool:
            e0 = exprs[0]
            if _contains_node_type((ast.Expr(value=e0),), _UNSAFE_CLOSURE_EXPR_NODES):
                return False
            for idx_s, (sib, ei) in enumerate(zip(siblings, exprs, strict=True)):
                p_bound = LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names(preps[idx_s]) - loc
                if _read_names((ast.Expr(value=ei),)) & p_bound:
                    return False
                if idx_s > 0 and not cls._statements_semantically_equal(first, sib, ast.Expr(value=e0), ast.Expr(value=ei), loc):
                    return False
            return True

        tentative_fixed: list[ast.expr] = []
        for idx in range(len(first_builder.args)):
            if _expr_fixed([bc.args[idx] for bc in builder_calls], cand_locals):
                tentative_fixed.append(first_builder.args[idx])
        for kw_nm in common_kw_names:
            kw_vals = [next(k.value for k in bc.keywords if k.arg == kw_nm) for bc in builder_calls]
            if _expr_fixed(kw_vals, cand_locals):
                tentative_fixed.append(kw_vals[0])
        final_cand_locals = cand_locals | frozenset({builder_var})
        for idx in range(len(first_final.args)):
            if _expr_fixed([fc.args[idx] for fc in final_calls], final_cand_locals):
                tentative_fixed.append(first_final.args[idx])
        for idx in range(len(first_final.keywords)):
            if _expr_fixed([fc.keywords[idx].value for fc in final_calls], final_cand_locals):
                tentative_fixed.append(first_final.keywords[idx].value)

        extra_stmts = (commuted_stmt,) if commuted_stmt else ()
        read_in_fixed = _read_names(tuple(ast.Expr(value=e) for e in tentative_fixed) + extra_stmts)
        exported_vars = [nm for nm in common_def if nm in read_in_fixed]
        base_locals = prefix_locals | frozenset(exported_vars) | commuted_vars
        final_locals = base_locals | frozenset({builder_var})

        b_varying_pos: list[int] = []
        b_fixed_count = 0
        fixed_exprs_all: list[ast.expr] = [first_final.func]
        for idx in range(len(first_builder.args)):
            if _expr_fixed([bc.args[idx] for bc in builder_calls], base_locals):
                b_fixed_count += 1
                fixed_exprs_all.append(first_builder.args[idx])
            else:
                b_varying_pos.append(idx)
        b_varying_kw: list[int] = []
        for idx, kw0 in enumerate(first_builder.keywords):
            if not kw0.arg or kw0.arg not in common_kw_names:
                continue
            kw_vals = [next(k.value for k in bc.keywords if k.arg == kw0.arg) for bc in builder_calls]
            if _expr_fixed(kw_vals, base_locals):
                b_fixed_count += 1
                fixed_exprs_all.append(kw0.value)
            else:
                b_varying_kw.append(idx)
        if b_fixed_count < 2:
            return None

        same_b_func = _expr_fixed([bc.func for bc in builder_calls], base_locals)
        has_extra_kws = any(len(bc.keywords) != len(common_kw_names) for bc in builder_calls)
        needs_factory_slot = (not same_b_func) or has_extra_kws
        if not needs_factory_slot:
            fixed_exprs_all.append(first_builder.func)

        f_varying_pos: list[int] = []
        for idx in range(len(first_final.args)):
            if _expr_fixed([fc.args[idx] for fc in final_calls], final_locals):
                fixed_exprs_all.append(first_final.args[idx])
            else:
                f_varying_pos.append(idx)
        f_varying_kw: list[int] = []
        for idx in range(len(first_final.keywords)):
            if _expr_fixed([fc.keywords[idx].value for fc in final_calls], final_locals):
                fixed_exprs_all.append(first_final.keywords[idx].value)
            else:
                f_varying_kw.append(idx)

        forbidden: set[str] = (
            set(prefix_locals)
            | set(exported_vars)
            | set(commuted_vars)
            | {builder_var}
            | set(_read_names(tuple(ast.Expr(value=e) for e in fixed_exprs_all)))
        )
        slot_vars: list[str] = list(exported_vars)
        factory_var = ""
        if needs_factory_slot:
            pref_f = f"{builder_var}_factory"
            if cls._is_usable_slot_identifier(pref_f, forbidden):
                factory_var = pref_f
            else:
                factory_var = next((c for c in ("_step_factory", "_builder_fn") if c not in forbidden), "")
                if not factory_var:
                    return None
            forbidden.add(factory_var)
            slot_vars.append(factory_var)

        def _alloc_slot(preferred_name: str) -> str:
            if cls._is_usable_slot_identifier(preferred_name, forbidden):
                chosen_nm = preferred_name
            elif preferred_name and cls._is_usable_slot_identifier(f"_{preferred_name}", forbidden):
                chosen_nm = f"_{preferred_name}"
            else:
                seq_n = len(slot_vars) + 1
                chosen_nm = next((c for c in (f"_step_slot_{seq_n}", f"_hook_slot_{seq_n}") if c not in forbidden), "")
            if chosen_nm:
                forbidden.add(chosen_nm)
                slot_vars.append(chosen_nm)
            return chosen_nm

        b_pos_vars: dict[int, str] = {}
        for idx in b_varying_pos:
            nm = _alloc_slot(name_id(first_builder.args[idx]) or "")
            if not nm:
                return None
            b_pos_vars[idx] = nm
        b_kw_vars: dict[int, str] = {}
        for idx in b_varying_kw:
            nm = _alloc_slot(first_builder.keywords[idx].arg or "")
            if not nm:
                return None
            b_kw_vars[idx] = nm
        f_pos_vars: dict[int, str] = {}
        for idx in f_varying_pos:
            nm = _alloc_slot(name_id(first_final.args[idx]) or "")
            if not nm:
                return None
            f_pos_vars[idx] = nm
        f_kw_vars: dict[int, str] = {}
        for idx in f_varying_kw:
            nm = _alloc_slot(first_final.keywords[idx].arg or "")
            if not nm:
                return None
            f_kw_vars[idx] = nm

        if not slot_vars or len(slot_vars) > 6:
            return None

        common_kw_set = frozenset(common_kw_names)
        def _var_renderer(nm: str) -> Callable[[str], str]:
            return lambda _src: nm

        def _expr_renderer(expr_node: ast.expr) -> Callable[[str], str]:
            return lambda src: _render_safe_expr(src, expr_node)

        def _partial_renderer(f_expr: ast.expr, kws: tuple[ast.keyword, ...]) -> Callable[[str], str]:
            return lambda src: _render_partial_hook_item(src, f_expr, kws)

        hook_bodies: list[SiblingHookBody] = []
        for prep, bc, fc in zip(preps, builder_calls, final_calls, strict=True):
            renderers: list[Callable[[str], str]] = [_var_renderer(nm) for nm in exported_vars]
            extra_kws = tuple(kw for kw in bc.keywords if kw.arg and kw.arg not in common_kw_set)
            needs_partial = False
            if needs_factory_slot:
                if extra_kws:
                    renderers.append(_partial_renderer(bc.func, extra_kws))
                    needs_partial = True
                else:
                    renderers.append(_expr_renderer(bc.func))
            for idx in b_varying_pos:
                renderers.append(_expr_renderer(bc.args[idx]))
            for idx in b_varying_kw:
                b_kw_arg = first_builder.keywords[idx].arg
                renderers.append(_expr_renderer(next(k.value for k in bc.keywords if k.arg == b_kw_arg)))
            for idx in f_varying_pos:
                renderers.append(_expr_renderer(fc.args[idx]))
            for idx in f_varying_kw:
                renderers.append(_expr_renderer(fc.keywords[idx].value))
            hook_bodies.append(
                TrailingChainHookBody(prep=prep, item_renderers=tuple(renderers), needs_partial=needs_partial)
            )

        masked_names = frozenset(slot_vars) | {builder_var} | commuted_vars
        b_clone = copy.deepcopy(raw_middles[0][-2])
        if c := _assigned_call_node(b_clone):
            c.keywords = [kw for kw in c.keywords if kw.arg in common_kw_set]
            for idx, vn in b_pos_vars.items():
                c.args[idx] = ast.copy_location(ast.Name(id=vn, ctx=ast.Load()), c.args[idx])
            for kw in c.keywords:
                for idx, vn in b_kw_vars.items():
                    if kw.arg == first_builder.keywords[idx].arg:
                        kw.value = ast.copy_location(ast.Name(id=vn, ctx=ast.Load()), kw.value)
        f_clone = copy.deepcopy(raw_middles[0][-1])
        if f_pair := _trailing_stmt_call_node(f_clone):
            _f_ret, fc_c = f_pair
            for idx, vn in f_pos_vars.items():
                fc_c.args[idx] = ast.copy_location(ast.Name(id=vn, ctx=ast.Load()), fc_c.args[idx])
            for idx, vn in f_kw_vars.items():
                fc_c.keywords[idx].value = ast.copy_location(ast.Name(id=vn, ctx=ast.Load()), fc_c.keywords[idx].value)
        checked_list: list[ast.stmt] = []
        if commuted_stmt:
            checked_list.append(_sanitize_template_locals(commuted_stmt, masked_names))
        checked_list.append(_sanitize_template_locals(b_clone, masked_names, mask_call_func=needs_factory_slot))
        checked_list.append(_sanitize_template_locals(f_clone, masked_names))
        tpl = TrailingCallChainTemplate(
            slot_vars=tuple(slot_vars),
            commuted_stmt=commuted_stmt,
            builder_var=builder_var,
            builder_call=first_builder,
            factory_var=factory_var,
            common_kw_names=common_kw_names,
            b_pos_vars=b_pos_vars,
            b_kw_vars=b_kw_vars,
            final_call=first_final,
            is_return=is_return,
            f_pos_vars=f_pos_vars,
            f_kw_vars=f_kw_vars,
            import_checked_stmts=tuple(checked_list),
        )
        return (tpl, tuple(hook_bodies))

    @classmethod
    def _detect_multi_slot_return_call_template(cls, siblings: tuple[_SiblingMethod, ...], raw_middles: tuple[tuple[ast.stmt, ...], ...], prefix_locals: frozenset[str], receiver_name: str, restated_calls: frozenset[str]) -> tuple[SiblingBodyTemplate, tuple[SiblingHookBody, ...]] | None:
        if not (extracted := cls._extract_uniform_call_middles(raw_middles)): return None
        calls, preps, wrapper_cls, is_await = extracted
        first_call = calls[0]
        if _receiver_call_path(first_call.func, receiver_name) not in restated_calls or not _is_pure_expr(first_call.func): return None
        for _c in calls:
            if CallKeywords.of(_c.keywords).splats or any((is_ast(_a, ast.Starred) for _a in _c.args)):
                return None
        kw_names = tuple((kw.arg for kw in first_call.keywords))
        first = siblings[0]
        for sibling, call in zip(siblings[1:], calls[1:], strict=True):
            if len(call.args) != len(first_call.args) or tuple((kw.arg for kw in call.keywords)) != kw_names:
                return None
            if not cls._statements_semantically_equal(first, sibling, ast.Expr(value=first_call.func), ast.Expr(value=call.func), prefix_locals):
                return None
        prep_bounds = tuple((LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names(prep) for prep in preps))
        varying_pos: list[int] = []
        fixed_exprs: list[ast.expr] = [first_call.func]
        for idx, arg0 in enumerate(first_call.args):
            if cls._slot_expr_is_fixed(first, siblings, arg0, tuple((c.args[idx] for c in calls)), prep_bounds, prefix_locals):
                fixed_exprs.append(arg0)
            else:
                varying_pos.append(idx)
        varying_kw: list[int] = []
        for idx, kw0 in enumerate(first_call.keywords):
            if cls._slot_expr_is_fixed(first, siblings, kw0.value, tuple((c.keywords[idx].value for c in calls)), prep_bounds, prefix_locals):
                fixed_exprs.append(kw0.value)
            else:
                varying_kw.append(idx)
        total_varying = len(varying_pos) + len(varying_kw)
        if total_varying < 1 or total_varying > 4: return None
        forbidden: set[str] = set(prefix_locals) | set(_read_names(tuple((ast.Expr(value=expr) for expr in fixed_exprs))))
        pos_vars: dict[int, str] = {}
        kw_vars: dict[int, str] = {}
        slot_vars: list[str] = []
        for idx in varying_pos:
            arg_names = [name_id(call.args[idx]) for call in calls]
            shared_names = {nm for nm in arg_names if nm}
            preferred = next(iter(shared_names)) if (all(arg_names) and len(shared_names) == 1) else ''
            if cls._is_usable_slot_identifier(preferred, forbidden):
                chosen = preferred
            else:
                seq_n = len(slot_vars) + 1
                chosen = next((cand for cand in (f'_step_arg_{seq_n}', f'_hook_arg_{seq_n}') if cand not in forbidden), '')
                if not chosen: return None
            forbidden.add(chosen)
            pos_vars[idx] = chosen
            slot_vars.append(chosen)
        for idx in varying_kw:
            kw_nm = first_call.keywords[idx].arg or ''
            if cls._is_usable_slot_identifier(kw_nm, forbidden):
                chosen = kw_nm
            elif kw_nm and cls._is_usable_slot_identifier(f'_{kw_nm}', forbidden):
                chosen = f'_{kw_nm}'
            else:
                seq_n = len(slot_vars) + 1
                chosen = next((cand for cand in (f'_step_kw_{seq_n}', f'_hook_kw_{seq_n}') if cand not in forbidden), '')
                if not chosen: return None
            forbidden.add(chosen)
            kw_vars[idx] = chosen
            slot_vars.append(chosen)
        sanitized_args = [ast.Constant(value=None) if idx in pos_vars else arg for idx, arg in enumerate(first_call.args)]
        sanitized_kws = [ast.keyword(arg=kw.arg, value=ast.Constant(value=None)) if idx in kw_vars else kw for idx, kw in enumerate(first_call.keywords)]
        sanitized_stmt = ast.Expr(value=ast.Call(func=first_call.func, args=sanitized_args, keywords=sanitized_kws))
        if total_varying == 1:
            single_exprs = tuple((call.args[varying_pos[0]] if varying_pos else call.keywords[varying_kw[0]].value for call in calls))
            hook_bodies: tuple[SiblingHookBody, ...] = ReturningExprHookBody.from_pairs(preps, single_exprs)
        else:
            hook_bodies = tuple((ReturningTupleHookBody(prep=prep, args=tuple([*(call.args[i] for i in varying_pos), *(call.keywords[j].value for j in varying_kw)])) for prep, call in zip(preps, calls, strict=True)))
        return (MultiSlotReturnCallTemplate(import_checked_stmt=sanitized_stmt, template_call=first_call, is_return=wrapper_cls is ast.Return, is_await=is_await, pos_vars=pos_vars, kw_vars=kw_vars, slot_vars=tuple(slot_vars)), hook_bodies)
    @classmethod
    def _detect_variadic_return_call_template(cls, siblings: tuple[_SiblingMethod, ...], raw_middles: tuple[tuple[ast.stmt, ...], ...], prefix_locals: frozenset[str], receiver_name: str, restated_calls: frozenset[str]) -> tuple[SiblingBodyTemplate, tuple[SiblingHookBody, ...]] | None:
        if (extracted := cls._extract_uniform_call_middles(raw_middles)) is None: return None
        calls, preps, wrapper_cls, is_await = extracted
        if _receiver_call_path((first_call := calls[0]).func, receiver_name) not in restated_calls or any((any((isinstance(arg, ast.Starred) for arg in call.args)) or CallKeywords.of(call.keywords).splats for call in calls)):
            return None
        kw_names = tuple((kw.arg for kw in first_call.keywords))
        first = siblings[0]
        for sibling, call in zip(siblings[1:], calls[1:], strict=True):
            if tuple((kw.arg for kw in call.keywords)) != kw_names or not cls._statements_semantically_equal(first, sibling, ast.Expr(value=first_call.func), ast.Expr(value=call.func), prefix_locals): return None
            for kw_a, kw_b in zip(first_call.keywords, call.keywords, strict=True):
                if not cls._statements_semantically_equal(first, sibling, ast.Expr(value=kw_a.value), ast.Expr(value=kw_b.value), prefix_locals): return None
        if len({len(call.args) for call in calls}) == 1 and len(first_call.args) < 2: return None
        prep_bound = frozenset().union(*(LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names(prep) for prep in preps))
        fixed_exprs = (first_call.func, *(kw.value for kw in first_call.keywords))
        if prep_bound and _read_names(tuple((ast.Expr(value=expr) for expr in fixed_exprs))) & prep_bound: return None
        has_prep = any((bool(prep) for prep in preps))
        hoist_var_name: str | None = None
        if has_prep:
            forbidden = prefix_locals | _read_names((raw_middles[0][-1],))
            if (hoist_var_name := next((name for name in ('_step_args', '_step_values', '_hook_args') if name not in forbidden), None)) is None: return None
        return (VariadicReturnCallTemplate(template_call=first_call, is_return=wrapper_cls is ast.Return, is_await=is_await, fixed_keywords=tuple(first_call.keywords), import_checked_stmt=ast.Expr(value=ast.Call(func=first_call.func, args=[], keywords=list(first_call.keywords))), hoist_var_name=hoist_var_name), tuple((ReturningTupleHookBody(prep=prep, args=tuple(call.args)) for prep, call in zip(preps, calls, strict=True))))
    @classmethod
    def _detect_boolop_template(cls, siblings: tuple[_SiblingMethod, ...], raw_middles: tuple[tuple[ast.stmt, ...], ...], prefix_locals: frozenset[str], receiver_name: str, restated_calls: frozenset[str]) -> tuple[BoolOpTemplate, tuple[SiblingHookBody, ...]] | None:
        boolops: list[ast.BoolOp] = []
        preps: list[tuple[ast.stmt, ...]] = []
        for middle in raw_middles:
            if not middle or _has_return_statement((prep := middle[:-1])) or _contains_node_type(prep, YIELD_EXPRESSION_NODES): return None
            match middle[-1]:
                case ast.Return(value=ast.BoolOp() as boolop) if len(boolop.values) >= 2:
                    boolops.append(boolop)
                    preps.append(prep)
                case _: return None
        op_type = type(boolops[0].op)
        if any((type(b.op) is not op_type for b in boolops[1:])): return None
        first = siblings[0]
        first_values = boolops[0].values
        min_operands = min((len(b.values) for b in boolops))
        prep_bound = frozenset().union(*(LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names(prep) for prep in preps))
        tail_len = 0
        while tail_len < min_operands - 1:
            if _read_names((ast.Expr(value=(expr_0 := first_values[len(first_values) - 1 - tail_len])),)) & prep_bound: break
            if all((cls._statements_semantically_equal(first, sibling, ast.Expr(value=expr_0), ast.Expr(value=b.values[len(b.values) - 1 - tail_len]), prefix_locals) for sibling, b in zip(siblings[1:], boolops[1:], strict=True))):
                tail_len += 1
            else: break
        if tail_len > 0:
            shared_tail = tuple(first_values[len(first_values) - tail_len:])
            if _statement_calls_any_step(tuple((ast.Expr(value=e) for e in shared_tail)), receiver_name, restated_calls):
                return (BoolOpTemplate(op=boolops[0].op, shared_operands=shared_tail, hook_first=True), tuple((ReturningBoolOpHookBody(prep=prep, op=b.op, operands=tuple(b.values[:len(b.values) - tail_len])) for prep, b in zip(preps, boolops, strict=True))))
        if any((bool(prep) for prep in preps)): return None
        head_len = 0
        while head_len < min_operands - 1:
            expr_0 = first_values[head_len]
            if all((cls._statements_semantically_equal(first, sibling, ast.Expr(value=expr_0), ast.Expr(value=b.values[head_len]), prefix_locals) for sibling, b in zip(siblings[1:], boolops[1:], strict=True))):
                head_len += 1
            else: break
        if head_len > 0:
            shared_head = tuple(first_values[:head_len])
            if _statement_calls_any_step(tuple((ast.Expr(value=e) for e in shared_head)), receiver_name, restated_calls):
                return (BoolOpTemplate(op=boolops[0].op, shared_operands=shared_head, hook_first=False), tuple((ReturningBoolOpHookBody(prep=(), op=b.op, operands=tuple(b.values[head_len:])) for b in boolops)))
        return None
    @classmethod
    def _detect_trailing_guarded_step_template(cls, siblings: tuple[_SiblingMethod, ...], raw_middles: tuple[tuple[ast.stmt, ...], ...], prefix_locals: frozenset[str], receiver_name: str, restated_calls: frozenset[str]) -> tuple[SiblingBodyTemplate, tuple[SiblingHookBody, ...]] | None:
        preps: list[tuple[ast.stmt, ...]] = []
        conditions: list[ast.expr] = []
        bodies: list[tuple[ast.stmt, ...]] = []
        for middle in raw_middles:
            if not middle or _has_return_statement((prep := middle[:-1])) or _contains_node_type(prep, YIELD_EXPRESSION_NODES): return None
            match middle[-1]:
                case ast.If(test=cond, body=if_body, orelse=[]) if if_body and (not _contains_node_type((ast.Expr(value=cond),), _UNHOISTABLE_GUARD_EXPRS)):
                    preps.append(prep)
                    conditions.append(cond)
                    bodies.append(tuple(if_body))
                case _: return None
        if _contains_node_type((first_body := bodies[0]), LOOP_CONTROL_NODES) or not _statement_calls_any_step(first_body, receiver_name, restated_calls): return None
        if _read_names(first_body) & frozenset().union(*(LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names(prep) for prep in preps)): return None
        first = siblings[0]
        for sibling, other_body in zip(siblings[1:], bodies[1:], strict=True):
            if len(other_body) != len(first_body): return None
            local_names = set(prefix_locals)
            for stmt_a, stmt_b in zip(first_body, other_body, strict=True):
                if not cls._statements_semantically_equal(first, sibling, stmt_a, stmt_b, frozenset(local_names)): return None
                local_names.update(LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names((stmt_a,)))
        return (TrailingGuardedStepTemplate(guarded_body=first_body), ReturningExprHookBody.from_pairs(preps, conditions))
    @classmethod
    def _detect_guarded_early_return_suffix_template(cls, siblings: tuple[_SiblingMethod, ...], raw_middles: tuple[tuple[ast.stmt, ...], ...], prefix_locals: frozenset[str], receiver_name: str, restated_calls: frozenset[str]) -> tuple[SiblingBodyTemplate, tuple[SiblingHookBody, ...]] | None:
        if (min_len := min((len(middle) for middle in raw_middles))) < 2: return None
        first = siblings[0]
        first_middle = raw_middles[0]
        tail_len = 0
        while tail_len < min_len - 1:
            stmt_0 = first_middle[len(first_middle) - 1 - tail_len]
            if all((cls._statements_semantically_equal(first, sibling, stmt_0, middle[len(middle) - 1 - tail_len], prefix_locals) for sibling, middle in zip(siblings[1:], raw_middles[1:], strict=True))): tail_len += 1
            else: break
        if tail_len == 0 or _contains_node_type((shared_tail := first_middle[len(first_middle) - tail_len:]), LOOP_CONTROL_NODES) or (not _statement_calls_any_step(shared_tail, receiver_name, restated_calls)):
            return None
        preps: list[tuple[ast.stmt, ...]] = []
        conditions: list[ast.expr] = []
        early_bodies: list[tuple[ast.stmt, ...]] = []
        for middle in raw_middles:
            if not (before_tail := middle[:len(middle) - tail_len]) or _has_return_statement((prep := before_tail[:-1])) or _contains_node_type(prep, YIELD_EXPRESSION_NODES): return None
            match before_tail[-1]:
                case ast.If(test=cond, body=if_body, orelse=[]) if len(if_body) == 1 and isinstance(if_body[0], ast.Return) and (not _contains_node_type((ast.Expr(value=cond),), _UNHOISTABLE_GUARD_EXPRS)):
                    preps.append(prep)
                    conditions.append(cond)
                    early_bodies.append(tuple(if_body))
                case _: return None
        first_early = early_bodies[0]
        if (_read_names(first_early) | _read_names(shared_tail)) & frozenset().union(*(LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names(prep) for prep in preps)): return None
        for sibling, other_early in zip(siblings[1:], early_bodies[1:], strict=True):
            if not cls._statements_semantically_equal(first, sibling, first_early[0], other_early[0], prefix_locals): return None
        return (GuardedEarlyReturnSuffixTemplate(early_return_body=first_early, shared_tail=shared_tail), ReturningExprHookBody.from_pairs(preps, conditions))
    @classmethod
    def _has_live_base_method_callers(cls, snapshot: CodemodSourceSnapshot, verdicts: ClassOverlapVerdicts, declaring: OverlapClass, children: tuple[OverlapClass, ...], member_name: str) -> bool:
        if not cls._remains_abstract(verdicts, verdicts.linearized(declaring.symbol), member_name): return True
        overriding_symbols = frozenset((child.symbol for child in children))
        for desc_symbol in verdicts.class_index.descendant_symbols(declaring.symbol):
            if desc_symbol in overriding_symbols or declaring.symbol not in (order := verdicts.linearized(desc_symbol)): continue
            before_declaring = order[:order.index(declaring.symbol)]
            if any((symbol in overriding_symbols for symbol in before_declaring)): continue
            if next_binder(verdicts, before_declaring, member_name) is None and (not cls._remains_abstract(verdicts, order, member_name)): return True
        return False
    @staticmethod
    def _require_declaring_not_directly_used(snapshot: CodemodSourceSnapshot, declaring: OverlapClass, member_name: str) -> None:
        if declaring.facts.abstract_method_names: return
        allowed_roles = frozenset((ClassReferenceRole.TYPE_TEST,))
        for site in ClassReferenceSites(snapshot, frozenset((declaring.symbol,))).sites:
            if not (site.is_base or site.is_annotation or site.role in allowed_roles):
                raise NeedsInput(f'{site.source.file_path}:{site.node.lineno} uses `{declaring.qualname}` directly, which currently answers `{member_name}` itself', NeededInput.PROOF)
    @staticmethod
    def _remains_abstract(verdicts: ClassOverlapVerdicts, order: tuple[str, ...], hoisted_member: str, *, hook_is_abstract: bool=False) -> bool:
        class_index = verdicts.class_index
        if not any((symbol in ('abc.ABC', 'abc.ABCMeta') or bool((indexed := class_index.class_for(symbol)) and (indexed.abstract_method_names or any((meta in ('abc.ABCMeta', 'ABCMeta') for meta in indexed.metaclass_names)))) for symbol in order)):
            return False
        if hook_is_abstract: return True
        abstract_names: set[str] = set()
        for symbol in order:
            if (indexed := class_index.class_for(symbol)) is not None: abstract_names.update(indexed.abstract_method_names)
        abstract_names.discard(hoisted_member)
        for abstract_name in abstract_names:
            if (first := next_binder(verdicts, order, abstract_name)) is not None and (owner := class_index.class_for(first)) is not None and (abstract_name in owner.abstract_method_names): return True
        return False
    @staticmethod
    def _select_hook_declaration(declaring_method: FunctionNode, *, has_empty_middle: bool, is_generator: bool=False) -> HookDeclaration:
        if has_empty_middle: return EMPTY_GENERATOR_HOOK if is_generator else NO_OP_HOOK
        for decorator in declaring_method.decorator_list:
            if _decorator_terminal_name(decorator) in _ABSTRACT_DECORATORS: return AbstractHookDeclaration(ast.unparse(decorator))
        return NOT_IMPLEMENTED_HOOK
    def edits(self, snapshot: CodemodSourceSnapshot, rationale: str) -> tuple[NominalSourceEdit, ...]:
        declaring = self.declaring
        owner = self.effective_method_owner
        replaces_existing = self.replaces_declaring_method
        declaring_source = snapshot.sources_by_file_path[declaring.file_path]
        owner_lines = snapshot.sources_by_file_path[owner.file_path].splitlines(keepends=True)
        hoist_source = snapshot.sources_by_file_path[self.hoist_source_owner.file_path]
        hoist_source_lines = hoist_source.splitlines(keepends=True)
        body = ClassBodySourceAuthority(declaring.node, declaring_source)
        indent = body.indentation
        inner_indent = f'{indent}    '
        template_pieces: list[str] = [f'{indent}@{dec}\n' for dec in self.method_kind.template_decorators(self.declaring_method)]
        template_pieces.extend((f'{indent}{line}\n' if line.strip() else '\n' for line in _method_header_signature(self.declaring_method, self.candidate.name, owner_lines).splitlines()))
        if replaces_existing and (docstring := _leading_docstring_stmt(self.declaring_method)): template_pieces.append(_statement_source_block(owner_lines, docstring, inner_indent))
        template_pieces.extend((_statement_source_block(hoist_source_lines, statement, inner_indent) for statement in self.prefix))
        if self.hoisted_step_expr:
            template_pieces.append(f'{inner_indent}{self.hoisted_step_expr.var_name} = {_render_expr_source(hoist_source, self.hoisted_step_expr.expr)}\n')
        template_pieces.append(self.body_template.render_template_call(hoist_source, hoist_source_lines, _forwarded_hook_call(self.declaring_method, self.hook_name, extra_params=self.extra_params), inner_indent))
        template_pieces.extend((_statement_source_block(hoist_source_lines, statement, inner_indent) for statement in self.suffix))
        template_pieces.append('\n')
        template_pieces.append(self.body_template.render_hook_declaration(self.hook_declaration, self.declaring_method, self.hook_name, indent, self.method_kind, owner_lines, extra_params=self.extra_params))
        rendered_block = ''.join(template_pieces)
        if replaces_existing:
            start, end = body.geometry.node_span_offsets(SourceNodeSpan(self.declaring_method, Include))
            replacement = SourceTextSpanReplacement.from_offsets(start_offset=start, end_offset=end, replacement_source=rendered_block)
        else:
            last_stmt = declaring.node.body[-1]
            stub_fn = ast.FunctionDef(name='_', args=ast.arguments(posonlyargs=[], args=[], kwonlyargs=[], kw_defaults=[], defaults=[]), body=list(declaring.node.body), decorator_list=[], type_params=[])
            only_header_and_last = len(declaring.node.body) == 1 or (len(declaring.node.body) == 2 and bool(_leading_docstring_stmt(stub_fn)))
            is_pass_only = is_ast(last_stmt, ast.Pass) and only_header_and_last
            if is_pass_only:
                start, end = body.geometry.node_span_offsets(SourceNodeSpan(last_stmt, Include))
                replacement = SourceTextSpanReplacement.from_offsets(start_offset=start, end_offset=end, replacement_source=rendered_block)
            else:
                _s, end = body.geometry.node_span_offsets(SourceNodeSpan(last_stmt, Include))
                lead_nl = '\n' if declaring_source[:end].endswith('\n') else '\n\n'
                replacement = SourceTextSpanReplacement.from_offsets(start_offset=end, end_offset=end, replacement_source=f'{lead_nl}{rendered_block}')
        hoisted_statements: list[ast.stmt] = [*self.prefix, *self.suffix]
        if self.hoisted_step_expr: hoisted_statements.append(ast.Expr(value=self.hoisted_step_expr.expr))
        hoisted_statements.extend(self.body_template.import_checked_statements())
        all_edits: list[NominalSourceEdit] = [*body.geometry.physical_edits(file_path=declaring.file_path, replacements=(replacement,), rationale=rationale), *required_name_imports(snapshot, tuple(hoisted_statements), self.hoist_source_owner, declaring, rationale)]
        if not replaces_existing:
            if owner.file_path != declaring.file_path:
                sig_stub: ast.stmt = ast.FunctionDef(name=self.candidate.name, args=self.declaring_method.args, body=[ast.Pass()], decorator_list=[], returns=self.declaring_method.returns, type_params=[])
                all_edits.extend(required_name_imports(snapshot, (sig_stub,), owner, declaring, rationale))
            if self.hook_declaration.is_abstract and self.hook_declaration.decorator_source == 'abstractmethod':
                if not ClassBodyModuleScope.for_lines(snapshot.parsed_module_for_source_path(declaring.file_path), (declaring.node.lineno,))[declaring.node.lineno].witness_for('abstractmethod'):
                    all_edits.append(ModuleImportMutation.from_source(file_path=declaring.file_path, import_source='from abc import abstractmethod\n', scope=ModuleImportScope.RUNTIME, rationale=rationale))
        self.method_kind.append_template_imports(all_edits, snapshot, declaring, self.declaring_method, rationale)
        if replaces_existing and (dropped_abstract := self.hook_declaration.obsolete_declaring_decorators(self.declaring_method)): all_edits.extend(obsolete_import_edits(snapshot, declaring.file_path, dropped_abstract, rationale))
        seen_hook_imports: set[tuple[str, str]] = set()
        for rewrite in self.rewrites:
            all_edits.extend(rewrite.edits(snapshot, declaring.file_path, rationale))
            for sym_name, imp_src in rewrite.required_runtime_imports:
                key = (rewrite.child.file_path, sym_name)
                if key in seen_hook_imports:
                    continue
                seen_hook_imports.add(key)
                c_parsed = snapshot.parsed_module_for_source_path(rewrite.child.file_path)
                c_scope = ClassBodyModuleScope.for_lines(c_parsed, (rewrite.child.node.lineno,))[rewrite.child.node.lineno]
                if not c_scope.witness_for(sym_name):
                    all_edits.append(
                        ModuleImportMutation.from_source(
                            file_path=rewrite.child.file_path,
                            import_source=imp_src,
                            scope=ModuleImportScope.RUNTIME,
                            rationale=rationale,
                        )
                    )
        return tuple(all_edits)
    def _net_line_delta(self, snapshot: CodemodSourceSnapshot) -> int:
        delta = 0
        for edit in self.edits(snapshot, ''):
            for window in edit.resolved_windows(snapshot):
                phys = window.physical_edit
                src = snapshot.sources_by_file_path[phys.file_path]
                span = window.original_span(SourceTextGeometry(src))
                rep_nl = sum((line.count('\n') for line in phys.replacement_lines))
                delta += rep_nl - src[span.start_offset:span.end_offset].count('\n')
        return delta
    def rationale(self) -> str: return f"Hoists shared step(s) of `{self.candidate.name}` into template method `{self.declaring.qualname}.{self.candidate.name}` calling `{self.hook_name}` across {', '.join((f'`{rewrite.child.qualname}`' for rewrite in self.rewrites))}."

def _require_identifier(value: str, label: str) -> None:
    if not value.isidentifier() or keyword_module.iskeyword(value): raise ValueError(f'{label} must be a Python identifier')

@dataclass(frozen=True, kw_only=True)
class HoistSiblingOverrideStepOperation(RepositorySourceReprovedOperation):
    member_name: str
    hook_name: str
    def __post_init__(self) -> None:
        _require_identifier(self.member_name, 'member_name')
        _require_identifier(self.hook_name, 'hook_name')
    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[NominalSourceEdit, ...]: return (hoist := SiblingOverrideStepHoist.proved(snapshot, self.target, self.member_name, self.hook_name)).edits(snapshot, self.rationale_text(hoist.rationale()))

__all__ = ('AbstractHookDeclaration', 'BoolOpTemplate', 'CachedPropertyMethodKind', 'ClassMethodKind', 'ConcreteMiddleHookDeclaration', 'DeleteEmptySiblingOverride', 'DirectHookTemplate', 'DirectMiddleHookBody', 'EMPTY_GENERATOR_HOOK', 'ExtraHookParams', 'GuardedEarlyReturnSuffixTemplate', 'HoistSiblingOverrideStepOperation', 'HoistedStepExpression', 'HookDeclaration', 'LoopBodyHookBody', 'MethodKind', 'NO_OP_HOOK', 'NOT_IMPLEMENTED_HOOK', 'OmittedStep', 'PlainMethodKind', 'PropertyMethodKind', 'RETURN_FALSE_HOOK', 'RETURN_TRUE_HOOK', 'ReturnCallTemplate', 'ReturningBoolOpHookBody', 'ReturningExprHookBody', 'ReturningTupleHookBody', 'RewriteSiblingToHook', 'SharedForLoopTemplate', 'SharedIfGuardTemplate', 'SiblingBodyTemplate', 'SiblingHookBody', 'SiblingOverrideStepCandidate', 'SiblingOverrideStepFindingRecipeSynthesizer', 'SiblingOverrideStepHoist', 'SiblingRewrite', 'TrailingGuardedStepTemplate', 'VariadicReturnCallTemplate', 'sibling_override_step_candidates')
