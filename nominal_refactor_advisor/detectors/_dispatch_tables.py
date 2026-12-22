from __future__ import annotations
from nominal_refactor_advisor.ast_projection import visit_children, ExpressionReference, ShallowAstNodeProbe
from nominal_refactor_advisor.class_families.declarative import declare_record
import ast
from collections.abc import Iterator, Sequence
from nominal_refactor_advisor.ast_field_decoders import exception_types, optional_values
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
from nominal_refactor_advisor.refactors.dead_except_family_lookup import CatchRaisedFamilyErrorOperation
from nominal_refactor_advisor.refactors.finding_recipes import FindingRecipeSynthesizer, PrimaryEvidenceLineActionKeysMixin
from nominal_refactor_advisor.relocation_observations import scoped_definitions
from nominal_refactor_advisor.restated_fact_observations import RestatingSiteFamily
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag
from nominal_refactor_advisor.refactor_concepts import NominalBoundaryConcept
from nominal_refactor_advisor.semantic_match import is_ast
_MIN_HANDLER_TABLE_ENTRIES = 3
_SAFE_CATCH_NAMES = frozenset({'ValueError', 'UnknownFamilyMember', 'Exception', 'BaseException'})

def _dict_literal_unwrap_probe(expr: ast.expr) -> ast.Dict | None:
    (dict_node): ast.Dict | None = None
    def _visit(_node):
        nonlocal dict_node
        match _node:
            case ast.Dict() as node: dict_node = node
            case ast.Call() as node:
                if ExpressionReference.decoded(node.func).terminal_name == 'MappingProxyType' and len(node.args) == 1: _visit(node.args[0])
    _visit(expr)
    return dict_node

def _kind_key_label_probe(node: ast.AST) -> str | None:
    match node:
        case ast.Constant():
            _result: str | None = None
            if isinstance(node.value, str): _result = node.value
            return _result
        case ast.Attribute():
            _result: str | None = None
            if node.attr == 'declared_name' and (chain := ExpressionReference.decoded(node).attribute_chain): _result = '.'.join(chain)
            return _result
        case _: return None

def _handler_value_probe(expr: ast.expr, local_function_names: frozenset[str]) -> bool:
    _local_function_names = local_function_names
    is_handler = False
    def _is_callable_identifier(name: str) -> bool: return True if name in _local_function_names else bool((stripped := name.lstrip('_'))) and stripped[0].islower() and (not name.isupper())
    def _visit(_node):
        nonlocal is_handler
        match _node:
            case ast.Lambda(): is_handler = True
            case ast.Name() as node: is_handler = _is_callable_identifier(node.id)
            case ast.Attribute() as node: is_handler = _is_callable_identifier(node.attr)
    _visit(expr)
    return is_handler

def _table_assignment_probe(node: ast.AST) -> tuple[str, ast.expr] | None:
    match node:
        case ast.AnnAssign():
            _result: tuple[str, ast.expr] | None = None
            if (target_name := ExpressionReference.decoded(node.target).identifier) is None: return _result
            for val in optional_values(node): _result = (target_name, val)
            return _result
        case ast.Assign():
            _result: tuple[str, ast.expr] | None = None
            if len(node.targets) != 1: return _result
            if (target_name := ExpressionReference.decoded(node.targets[0]).identifier) is not None: _result = (target_name, node.value)
            return _result
        case _: return None

def _table_lookup_probe(expr: ast.expr, table_names: frozenset[str]) -> str | None:
    _table_names = table_names
    matched_table: str | None = None
    def _match_receiver(receiver: ast.expr) -> None:
        nonlocal matched_table
        if (term := ExpressionReference.decoded(receiver).terminal_name) is not None and term in _table_names: matched_table = term
    match expr:
        case ast.Call():
            if (chain := ExpressionReference.decoded(expr.func).attribute_chain) and len(chain) >= 2 and (chain[-1] == 'get') and (chain[-2] in _table_names): matched_table = chain[-2]
        case ast.Subscript(): _match_receiver(expr.value)
    return matched_table

class _TableDispatchUseScanner(ast.NodeVisitor):
    def __init__(self, table_names: frozenset[str]) -> None:
        self._table_names = table_names
        self._bound_vars_by_table: dict[str, set[str]] = {name: set() for name in table_names}
        self._called_names: set[str] = set()
        self.dispatched_tables: set[str] = set()
    def _record_binding(self, target_name: str, value: ast.expr) -> None:
        if (matched := _table_lookup_probe(value, self._table_names)) is not None: self._bound_vars_by_table[matched].add(target_name)
    def visit_Assign(self, node: ast.Assign) -> None:
        for target in node.targets:
            if (target_name := ExpressionReference.decoded(target).identifier) is not None: self._record_binding(target_name, node.value)
        self.generic_visit(node)
    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if (target_name := ExpressionReference.decoded(node.target).identifier) is not None:
            for val in optional_values(node): self._record_binding(target_name, val)
        self.generic_visit(node)
    def visit_NamedExpr(self, node: ast.NamedExpr) -> None:
        self._record_binding(node.target.id, node.value)
        self.generic_visit(node)
    def visit_Call(self, node: ast.Call) -> None:
        if (direct_table := _table_lookup_probe(node.func, self._table_names)) is not None: self.dispatched_tables.add(direct_table)
        if (callee := ExpressionReference.decoded(node.func).identifier) is not None: self._called_names.add(callee)
        self.generic_visit(node)
    def finalize(self) -> frozenset[str]:
        matched = set(self.dispatched_tables)
        matched.update((table_name for table_name, bound_vars in self._bound_vars_by_table.items() if bound_vars & self._called_names))
        return frozenset(matched)

_CandidateHandlerTable = declare_record('_CandidateHandlerTable', [('name', 'str'), ('lineno', 'int'), ('owner_symbol', 'str'), ('key_samples', 'tuple[str, ...]'), ('entry_count', 'int')])

def _collect_handler_tables_in_scope(body: Sequence[ast.stmt], *, owner_symbol: str, local_function_names: frozenset[str]) -> tuple[_CandidateHandlerTable, ...]:
    candidates: list[_CandidateHandlerTable] = []
    for stmt in body:
        if (assigned := _table_assignment_probe(stmt)) is None: continue
        name, val_expr = assigned
        if (dict_node := _dict_literal_unwrap_probe(val_expr)) is None or len(dict_node.keys) < _MIN_HANDLER_TABLE_ENTRIES: continue
        keys: list[str] = []
        valid = True
        for key_expr, entry_val in zip(dict_node.keys, dict_node.values, strict=True):
            if key_expr is None:
                valid = False
                break
            if (label := _kind_key_label_probe(key_expr)) is None or not _handler_value_probe(entry_val, local_function_names):
                valid = False
                break
            keys.append(label)
        if not valid: continue
        candidates.append(_CandidateHandlerTable(name=name, lineno=stmt.lineno, owner_symbol=owner_symbol, key_samples=tuple(keys[:5]), entry_count=len(keys)))
    if not candidates: return ()
    scanner = _TableDispatchUseScanner(frozenset((c.name for c in candidates)))
    for stmt in body: scanner.visit(stmt)
    dispatched = scanner.finalize()
    return tuple((c for c in candidates if c.name in dispatched))

def _function_names_in_body(body: Sequence[ast.stmt]) -> frozenset[str]: return frozenset((node.name for node in FunctionDefinition.within(body)))

class _KindKeyedHandlerTableCollector(ast.NodeVisitor):
    def __init__(self, parsed_module: ParsedModule) -> None:
        self._module = parsed_module
        self._module_funcs = _function_names_in_body(parsed_module.module.body)
        self._class_prefix: list[str] = []
        self.sites: list[RestatingSite] = []
    def _emit_tables(self, tables: Sequence[_CandidateHandlerTable]) -> None:
        for table in tables:
            symbol = f'{table.owner_symbol}.{table.name}' if table.owner_symbol else table.name
            self.sites.append(RestatingSite(file_path=self._module.file_path, lineno=table.lineno, symbol=symbol, group=f'{self._module.file_path}:{table.lineno}:{symbol}', detail=(str(table.entry_count), *table.key_samples)))
    def collect_module(self) -> None:
        self._emit_tables(_collect_handler_tables_in_scope(self._module.module.body, owner_symbol='', local_function_names=self._module_funcs))
        for stmt in self._module.module.body: self.visit(stmt)
    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._class_prefix.append(node.name)
        self._emit_tables(_collect_handler_tables_in_scope(node.body, owner_symbol='.'.join(self._class_prefix), local_function_names=self._module_funcs | _function_names_in_body(node.body)))
        for stmt in node.body: self.visit(stmt)
        self._class_prefix.pop()

class KindKeyedHandlerTableSiteFamily(RestatingSiteFamily):
    @classmethod
    def sites(cls, parsed_module: ParsedModule) -> Iterator[RestatingSite]:
        if is_test_module_path(parsed_module.file_path) or '{' not in parsed_module.source: return
        collector = _KindKeyedHandlerTableCollector(parsed_module)
        collector.collect_module()
        yield from collector.sites

class KindKeyedHandlerTableDetector(SingleFamilyRestatedFactDetector):
    module_projection_family = KindKeyedHandlerTableSiteFamily
    restated = RestatedFact(fact="A dict mapping kind strings or `*.declared_name` to handler functions and dispatched via `.get(...)` or subscript restates polymorphic family dispatch outside the family's own member classes (IMPL-1 / IMPL-6 / MEMB-1).", owner='Each declared family member owns its handler method directly on its `DeclaredFamily` subclass (decoded once at the boundary via `member_named` / `member_or_default`).', factoring='Move each handler body onto its corresponding `DeclaredFamily` member class as a method override, decode the wire kind once at the boundary, and delete the handler dispatch table.')
    finding_spec = restated.spec(PatternId.KIND_KEYED_HANDLER_TABLE, 'Kind-keyed handler dispatch table restates family polymorphism', 'declare each kind as a `DeclaredFamily` subclass owning its handler method and delete the dict table', 'dict literal with >= 3 string or `*.declared_name` keys mapping to callable handlers and dispatched via lookup', (CapabilityTag.CLOSED_FAMILY_DISPATCH, CapabilityTag.SHARED_ALGORITHM_AUTHORITY), (ObservationTag.BRANCH_DISPATCH, ObservationTag.METHOD_ROLE))
    def describe(self, sites: Sequence[RestatingSite], context: None) -> str:
        site = sites[0]
        return f"`{site.symbol}` defines a {(site.detail[0] if site.detail else '?')}-entry kind-keyed handler dispatch table ({', '.join((repr(k) for k in site.detail[1:6]))}) looked up and invoked at runtime instead of dispatching through `DeclaredFamily` member methods (IMPL-1 / IMPL-6 / MEMB-1; Paper1 Thm 4.6)."

# ---------------------------------------------------------------------------
# Pattern 116: DeadExceptFamilyLookupDetector
# ---------------------------------------------------------------------------

class _CaughtExceptionNamesProbe(ShallowAstNodeProbe):
    def __init__(self) -> None: self.names: list[str] = []
    def visit_Tuple(self, node: ast.Tuple) -> None:
        for elt in node.elts: self.visit(elt)
    def generic_visit(self, node: ast.AST) -> None:
        if (term := ExpressionReference.decoded(node).terminal_name): self.names.append(term)
    @classmethod
    def names_of(cls, expr: ast.expr) -> tuple[str, ...]:
        probe = cls()
        probe.visit(expr)
        return tuple(probe.names)

def _try_body_family_lookup_scanner(_roots):
    (member_named_calls): list[str] = []
    has_key_error_source = False
    def _visit(_node):
        nonlocal has_key_error_source
        match _node:
            case ast.Call() as node:
                if (chain := ExpressionReference.decoded(node.func).attribute_chain) and len(chain) >= 2:
                    if chain[-1] == 'member_named': member_named_calls.append('.'.join(chain))
                    elif chain[-1] == 'pop' and (len(node.args) < 2 and (not node.keywords)): has_key_error_source = True
                visit_children(node, _visit)
            case ast.Subscript() as node:
                if not is_ast(node.slice, ast.Slice): has_key_error_source = True
                visit_children(node, _visit)
            case ast.Try(): pass
            case _: visit_children(_node, _visit)
    for _item in _roots: _visit(_item)
    return (member_named_calls, has_key_error_source)

def _dead_key_error_handlers(try_node: ast.Try) -> tuple[tuple[int, str], ...]:
    _body_scanner_member_named_calls, _body_scanner_has_key_error_source = _try_body_family_lookup_scanner(try_node.body)
    if not _body_scanner_member_named_calls or _body_scanner_has_key_error_source: return ()
    all_caught: set[str] = set()
    key_error_lines: list[int] = []
    for handler in try_node.handlers:
        if not (exc_exprs := exception_types(handler)): return ()
        caught_here: set[str] = {_item for exc_expr in exc_exprs for _item in _CaughtExceptionNamesProbe.names_of(exc_expr)}
        all_caught.update(caught_here)
        if 'KeyError' in caught_here: key_error_lines.append(handler.lineno)
    if not key_error_lines or all_caught & _SAFE_CATCH_NAMES: return ()
    callee = _body_scanner_member_named_calls[0]
    return tuple(((line, callee) for line in key_error_lines))

def _dead_except_family_lookup_visitor(_roots):
    (hits): list[tuple[int, str]] = []
    def _visit(_node):
        match _node:
            case ast.Try() as node:
                hits.extend(_dead_key_error_handlers(node))
                visit_children(node, _visit)
            case ast.FunctionDef() | ast.AsyncFunctionDef(): pass
            case _: visit_children(_node, _visit)
    for _item in _roots: _visit(_item)
    return hits

class DeadExceptFamilyLookupSiteFamily(RestatingSiteFamily):
    @classmethod
    def sites(cls, parsed_module: ParsedModule) -> Iterator[RestatingSite]:
        if is_test_module_path(parsed_module.file_path) or 'member_named' not in parsed_module.source or 'KeyError' not in parsed_module.source: return
        for definition in scoped_definitions(parsed_module):
            for lineno, callee in _dead_except_family_lookup_visitor(definition.node.body):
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
