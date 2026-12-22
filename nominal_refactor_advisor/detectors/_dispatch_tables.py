from __future__ import annotations
import ast
from collections.abc import Iterator, Sequence
from nominal_refactor_advisor.ast_field_decoders import exception_types, optional_values
from nominal_refactor_advisor.ast_projection import ExpressionReference, visit_children
from nominal_refactor_advisor.ast_tools import ParsedModule
from nominal_refactor_advisor.codemod_runtime import FindingRecipeEvaluation, RefactorRecipe
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.detectors._relocation_escapes import is_test_module_path
from nominal_refactor_advisor.detectors._restated_facts import RestatedFact, SingleFamilyRestatedFactDetector
from nominal_refactor_advisor.foreign_family import FunctionDefinition
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.needed_input import NeededInput
from nominal_refactor_advisor.observation_shapes import RestatingSite
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.refactor_concepts import NominalBoundaryConcept
from nominal_refactor_advisor.refactors.dead_except_family_lookup import CatchRaisedFamilyErrorOperation
from nominal_refactor_advisor.refactors.finding_recipes import FindingRecipeSynthesizer, PrimaryEvidenceLineActionKeysMixin
from nominal_refactor_advisor.relocation_observations import scoped_definitions
from nominal_refactor_advisor.restated_fact_observations import RestatingSiteFamily
from nominal_refactor_advisor.semantic_match import is_ast
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag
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
