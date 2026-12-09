"""Kind-keyed handler dispatch tables and dead `except KeyError` family lookups (Patterns 115-116).

Both detectors are 100% compact-context (`AST_RETAINING = 0`):

- Pattern 115 (`KIND_KEYED_HANDLER_TABLE`): a class-body or module-level dict literal
  with `>= 3` entries whose keys are all string literals or `*.declared_name` reads
  and whose values are all callable handlers (functions, methods, or lambdas), looked
  up via `.get(...)` or subscript and called in the same class or module (IMPL-1 /
  IMPL-6 / MEMB-1; Paper1 Thm 4.6).
- Pattern 116 (`DEAD_EXCEPT_FAMILY_LOOKUP`): a `try` block calling `*.member_named(...)`
  with no dict-subscript / `.pop()` KeyError source whose `except` catches `KeyError`
  without `ValueError`, `UnknownFamilyMember`, `Exception`, or `BaseException` —
  provably dead error handling because `DeclaredFamily.member_named` raises
  `UnknownFamilyMember(ValueError)` (never `KeyError`).
"""

from __future__ import annotations

import ast
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

from nominal_refactor_advisor.ast_field_decoders import exception_types, optional_values
from nominal_refactor_advisor.ast_projection import (
    ExpressionReference,
    ShallowAstNodeProbe,
)
from nominal_refactor_advisor.ast_tools import ParsedModule
from nominal_refactor_advisor.codemod_runtime import (
    FindingRecipeEvaluation,
    RefactorRecipe,
)
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.detectors._relocation_escapes import is_test_module_path
from nominal_refactor_advisor.detectors._restated_facts import (
    RestatedFact,
    SingleFamilyRestatedFactDetector,
)
from nominal_refactor_advisor.foreign_family import FunctionDefinition
from nominal_refactor_advisor.finding_recipe_actions import FindingRecipeActionKey
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.needed_input import NeededInput
from nominal_refactor_advisor.observation_shapes import RestatingSite
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.refactor_concepts import CatchRaisedFamilyErrorConcept
from nominal_refactor_advisor.refactors.dead_except_family_lookup import (
    CatchRaisedFamilyErrorOperation,
)
from nominal_refactor_advisor.refactors.finding_recipes import FindingRecipeSynthesizer
from nominal_refactor_advisor.relocation_observations import scoped_definitions
from nominal_refactor_advisor.restated_fact_observations import (
    RestatingSiteFamily,
    RestatingSiteModule,
)
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag

_MIN_HANDLER_TABLE_ENTRIES = 3
_SAFE_CATCH_NAMES = frozenset(
    {"ValueError", "UnknownFamilyMember", "Exception", "BaseException"}
)


class _DictLiteralUnwrapProbe(ShallowAstNodeProbe):
    """Extract an `ast.Dict` directly or wrapped in `MappingProxyType({...})`."""

    def __init__(self) -> None:
        self.dict_node: ast.Dict | None = None

    def visit_Dict(self, node: ast.Dict) -> None:
        self.dict_node = node

    def visit_Call(self, node: ast.Call) -> None:
        callee = ExpressionReference.decoded(node.func).terminal_name
        if callee == "MappingProxyType" and len(node.args) == 1:
            self.visit(node.args[0])

    @classmethod
    def unwrap(cls, expr: ast.expr) -> ast.Dict | None:
        probe = cls()
        probe.visit(expr)
        return probe.dict_node


class _KindKeyLabelProbe(ShallowAstNodeProbe):
    """Extract a string key label from a string literal or `<Member>.declared_name`."""

    def __init__(self) -> None:
        self.label: str | None = None

    def visit_Constant(self, node: ast.Constant) -> None:
        if isinstance(node.value, str):
            self.label = node.value

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr == "declared_name":
            chain = ExpressionReference.decoded(node).attribute_chain
            if chain:
                self.label = ".".join(chain)

    @classmethod
    def extract(cls, expr: ast.expr) -> str | None:
        probe = cls()
        probe.visit(expr)
        return probe.label


class _HandlerValueProbe(ShallowAstNodeProbe):
    """Check whether an expression names a callable handler function/method rather than data or a class."""

    def __init__(self, local_function_names: frozenset[str]) -> None:
        self._local_function_names = local_function_names
        self.is_handler = False

    def _is_callable_identifier(self, name: str) -> bool:
        if name in self._local_function_names:
            return True
        stripped = name.lstrip("_")
        return bool(stripped) and stripped[0].islower() and not name.isupper()

    def visit_Lambda(self, node: ast.Lambda) -> None:
        del node
        self.is_handler = True

    def visit_Name(self, node: ast.Name) -> None:
        self.is_handler = self._is_callable_identifier(node.id)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        self.is_handler = self._is_callable_identifier(node.attr)

    @classmethod
    def matches(cls, expr: ast.expr, local_function_names: frozenset[str]) -> bool:
        probe = cls(local_function_names)
        probe.visit(expr)
        return probe.is_handler


class _TableAssignmentProbe(ShallowAstNodeProbe):
    """Extract `(target_name, value_expr)` from a simple name assignment or annotated assignment."""

    def __init__(self) -> None:
        self.result: tuple[str, ast.expr] | None = None

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        target_name = ExpressionReference.decoded(node.target).identifier
        if target_name is None:
            return
        for val in optional_values(node):
            self.result = (target_name, val)

    def visit_Assign(self, node: ast.Assign) -> None:
        if len(node.targets) != 1:
            return
        target_name = ExpressionReference.decoded(node.targets[0]).identifier
        if target_name is not None:
            self.result = (target_name, node.value)

    @classmethod
    def extract(cls, stmt: ast.stmt) -> tuple[str, ast.expr] | None:
        probe = cls()
        probe.visit(stmt)
        return probe.result


class _TableLookupProbe(ShallowAstNodeProbe):
    """Match `<table_name>.get(...)` / `self.<table_name>.get(...)` / `<table_name>[...]`."""

    def __init__(self, table_names: frozenset[str]) -> None:
        self._table_names = table_names
        self.matched_table: str | None = None

    def _match_receiver(self, receiver: ast.expr) -> None:
        term = ExpressionReference.decoded(receiver).terminal_name
        if term is not None and term in self._table_names:
            self.matched_table = term

    def visit_Call(self, node: ast.Call) -> None:
        chain = ExpressionReference.decoded(node.func).attribute_chain
        if chain and len(chain) >= 2:
            if chain[-1] == "get" and chain[-2] in self._table_names:
                self.matched_table = chain[-2]

    def visit_Subscript(self, node: ast.Subscript) -> None:
        self._match_receiver(node.value)

    @classmethod
    def lookup_table(
        cls, expr: ast.expr, table_names: frozenset[str]
    ) -> str | None:
        probe = cls(table_names)
        probe.visit(expr)
        return probe.matched_table


class _TableDispatchUseScanner(ast.NodeVisitor):
    """Check whether `table_name` is looked up via `.get(...)`/`[...]` and the result is called."""

    def __init__(self, table_names: frozenset[str]) -> None:
        self._table_names = table_names
        self._bound_vars_by_table: dict[str, set[str]] = {
            name: set() for name in table_names
        }
        self._called_names: set[str] = set()
        self.dispatched_tables: set[str] = set()

    def _record_binding(self, target_name: str, value: ast.expr) -> None:
        matched = _TableLookupProbe.lookup_table(value, self._table_names)
        if matched is not None:
            self._bound_vars_by_table[matched].add(target_name)

    def visit_Assign(self, node: ast.Assign) -> None:
        for target in node.targets:
            target_name = ExpressionReference.decoded(target).identifier
            if target_name is not None:
                self._record_binding(target_name, node.value)
        self.generic_visit(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        target_name = ExpressionReference.decoded(node.target).identifier
        if target_name is not None:
            for val in optional_values(node):
                self._record_binding(target_name, val)
        self.generic_visit(node)

    def visit_NamedExpr(self, node: ast.NamedExpr) -> None:
        self._record_binding(node.target.id, node.value)
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        direct_table = _TableLookupProbe.lookup_table(node.func, self._table_names)
        if direct_table is not None:
            self.dispatched_tables.add(direct_table)
        callee = ExpressionReference.decoded(node.func).identifier
        if callee is not None:
            self._called_names.add(callee)
        self.generic_visit(node)

    def finalize(self) -> frozenset[str]:
        matched = set(self.dispatched_tables)
        for table_name, bound_vars in self._bound_vars_by_table.items():
            if bound_vars & self._called_names:
                matched.add(table_name)
        return frozenset(matched)


@dataclass(frozen=True)
class _CandidateHandlerTable:
    name: str
    lineno: int
    owner_symbol: str
    key_samples: tuple[str, ...]
    entry_count: int


def _collect_handler_tables_in_scope(
    body: Sequence[ast.stmt],
    *,
    owner_symbol: str,
    local_function_names: frozenset[str],
) -> tuple[_CandidateHandlerTable, ...]:
    candidates: list[_CandidateHandlerTable] = []
    for stmt in body:
        assigned = _TableAssignmentProbe.extract(stmt)
        if assigned is None:
            continue
        name, val_expr = assigned
        dict_node = _DictLiteralUnwrapProbe.unwrap(val_expr)
        if dict_node is None or len(dict_node.keys) < _MIN_HANDLER_TABLE_ENTRIES:
            continue
        keys: list[str] = []
        valid = True
        for key_expr, entry_val in zip(dict_node.keys, dict_node.values, strict=True):
            if key_expr is None:
                valid = False
                break
            label = _KindKeyLabelProbe.extract(key_expr)
            if label is None or not _HandlerValueProbe.matches(
                entry_val, local_function_names
            ):
                valid = False
                break
            keys.append(label)
        if not valid:
            continue
        candidates.append(
            _CandidateHandlerTable(
                name=name,
                lineno=stmt.lineno,
                owner_symbol=owner_symbol,
                key_samples=tuple(keys[:5]),
                entry_count=len(keys),
            )
        )
    if not candidates:
        return ()
    scanner = _TableDispatchUseScanner(frozenset(c.name for c in candidates))
    for stmt in body:
        scanner.visit(stmt)
    dispatched = scanner.finalize()
    return tuple(c for c in candidates if c.name in dispatched)


def _function_names_in_body(body: Sequence[ast.stmt]) -> frozenset[str]:
    return frozenset(node.name for node in FunctionDefinition.within(body))


class _KindKeyedHandlerTableCollector(ast.NodeVisitor):
    """Collect class-level and module-level kind-keyed handler dispatch tables."""

    def __init__(self, parsed_module: ParsedModule) -> None:
        self._module = parsed_module
        self._module_funcs = _function_names_in_body(parsed_module.module.body)
        self._class_prefix: list[str] = []
        self.sites: list[RestatingSite] = []

    def _emit_tables(self, tables: Sequence[_CandidateHandlerTable]) -> None:
        for table in tables:
            symbol = (
                f"{table.owner_symbol}.{table.name}"
                if table.owner_symbol
                else table.name
            )
            self.sites.append(
                RestatingSite(
                    file_path=self._module.file_path,
                    lineno=table.lineno,
                    symbol=symbol,
                    group=f"{self._module.file_path}:{table.lineno}:{symbol}",
                    detail=(str(table.entry_count), *table.key_samples),
                )
            )

    def collect_module(self) -> None:
        self._emit_tables(
            _collect_handler_tables_in_scope(
                self._module.module.body,
                owner_symbol="",
                local_function_names=self._module_funcs,
            )
        )
        for stmt in self._module.module.body:
            self.visit(stmt)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._class_prefix.append(node.name)
        qualname = ".".join(self._class_prefix)
        scope_funcs = self._module_funcs | _function_names_in_body(node.body)
        self._emit_tables(
            _collect_handler_tables_in_scope(
                node.body,
                owner_symbol=qualname,
                local_function_names=scope_funcs,
            )
        )
        for stmt in node.body:
            self.visit(stmt)
        self._class_prefix.pop()


class KindKeyedHandlerTableSiteFamily(RestatingSiteFamily):
    """Collect kind-keyed handler dispatch tables dispatched via `.get(...)` or subscript."""

    item_type = RestatingSiteModule

    @classmethod
    def sites(cls, parsed_module: ParsedModule) -> Iterator[RestatingSite]:
        if is_test_module_path(parsed_module.file_path):
            return
        if "{" not in parsed_module.source:
            return
        collector = _KindKeyedHandlerTableCollector(parsed_module)
        collector.collect_module()
        yield from collector.sites


class KindKeyedHandlerTableDetector(SingleFamilyRestatedFactDetector):
    """Flag dict tables keyed by kind strings / `*.declared_name` dispatching to handler functions."""

    module_projection_family = KindKeyedHandlerTableSiteFamily
    restated = RestatedFact(
        fact=(
            "A dict mapping kind strings or `*.declared_name` to handler functions "
            "and dispatched via `.get(...)` or subscript restates polymorphic family "
            "dispatch outside the family's own member classes (IMPL-1 / IMPL-6 / MEMB-1)."
        ),
        owner=(
            "Each declared family member owns its handler method directly on its "
            "`DeclaredFamily` subclass (decoded once at the boundary via `member_named` / "
            "`member_or_default`)."
        ),
        factoring=(
            "Move each handler body onto its corresponding `DeclaredFamily` member "
            "class as a method override, decode the wire kind once at the boundary, "
            "and delete the handler dispatch table."
        ),
    )
    finding_spec = restated.spec(
        PatternId.KIND_KEYED_HANDLER_TABLE,
        "Kind-keyed handler dispatch table restates family polymorphism",
        "declare each kind as a `DeclaredFamily` subclass owning its handler method and delete the dict table",
        "dict literal with >= 3 string or `*.declared_name` keys mapping to callable handlers and dispatched via lookup",
        (CapabilityTag.CLOSED_FAMILY_DISPATCH, CapabilityTag.SHARED_ALGORITHM_AUTHORITY),
        (ObservationTag.BRANCH_DISPATCH, ObservationTag.METHOD_ROLE),
    )

    def describe(self, sites: Sequence[RestatingSite], context: None) -> str:
        del context
        site = sites[0]
        count = site.detail[0] if site.detail else "?"
        keys = ", ".join(repr(k) for k in site.detail[1:6])
        return (
            f"`{site.symbol}` defines a {count}-entry kind-keyed handler dispatch table "
            f"({keys}) looked up and invoked at runtime instead of dispatching through "
            "`DeclaredFamily` member methods (IMPL-1 / IMPL-6 / MEMB-1; Paper1 Thm 4.6)."
        )


# ---------------------------------------------------------------------------
# Pattern 116: DeadExceptFamilyLookupDetector
# ---------------------------------------------------------------------------


class _CaughtExceptionNamesProbe(ShallowAstNodeProbe):
    """Collect exception class terminal names listed on an `except` clause."""

    def __init__(self) -> None:
        self.names: list[str] = []

    def visit_Tuple(self, node: ast.Tuple) -> None:
        for elt in node.elts:
            self.visit(elt)

    def generic_visit(self, node: ast.AST) -> None:
        term = ExpressionReference.decoded(node).terminal_name
        if term:
            self.names.append(term)

    @classmethod
    def names_of(cls, expr: ast.expr) -> tuple[str, ...]:
        probe = cls()
        probe.visit(expr)
        return tuple(probe.names)


class _SlicePredicateProbe(ShallowAstNodeProbe):
    """Return True only for `ast.Slice` nodes."""

    def __init__(self) -> None:
        self.is_slice = False

    def visit_Slice(self, node: ast.Slice) -> None:
        del node
        self.is_slice = True

    @classmethod
    def matches(cls, node: ast.AST) -> bool:
        probe = cls()
        probe.visit(node)
        return probe.is_slice


def _is_unchecked_pop_call(node: ast.Call) -> bool:
    return len(node.args) < 2 and not node.keywords


class _TryBodyFamilyLookupScanner(ast.NodeVisitor):
    """Scan a `try` body for `*.member_named(...)` calls and genuine `KeyError` sources."""

    def __init__(self) -> None:
        self.member_named_calls: list[str] = []
        self.has_key_error_source = False

    def _record_key_error_call(self, attr_name: str, node: ast.Call) -> None:
        if attr_name == "pop" and _is_unchecked_pop_call(node):
            self.has_key_error_source = True

    def visit_Call(self, node: ast.Call) -> None:
        chain = ExpressionReference.decoded(node.func).attribute_chain
        if chain and len(chain) >= 2:
            if chain[-1] == "member_named":
                self.member_named_calls.append(".".join(chain))
            else:
                self._record_key_error_call(chain[-1], node)
        self.generic_visit(node)

    def visit_Subscript(self, node: ast.Subscript) -> None:
        if not _SlicePredicateProbe.matches(node.slice):
            self.has_key_error_source = True
        self.generic_visit(node)

    def visit_Try(self, node: ast.Try) -> None:
        del node


def _dead_key_error_handlers(try_node: ast.Try) -> tuple[tuple[int, str], ...]:
    body_scanner = _TryBodyFamilyLookupScanner()
    for stmt in try_node.body:
        body_scanner.visit(stmt)
    if not body_scanner.member_named_calls or body_scanner.has_key_error_source:
        return ()

    all_caught: set[str] = set()
    key_error_lines: list[int] = []
    for handler in try_node.handlers:
        exc_exprs = exception_types(handler)
        if not exc_exprs:
            return ()
        caught_here: set[str] = set()
        for exc_expr in exc_exprs:
            caught_here.update(_CaughtExceptionNamesProbe.names_of(exc_expr))
        all_caught.update(caught_here)
        if "KeyError" in caught_here:
            key_error_lines.append(handler.lineno)

    if not key_error_lines or (all_caught & _SAFE_CATCH_NAMES):
        return ()
    callee = body_scanner.member_named_calls[0]
    return tuple((line, callee) for line in key_error_lines)


class _DeadExceptFamilyLookupVisitor(ast.NodeVisitor):
    def __init__(self) -> None:
        self.hits: list[tuple[int, str]] = []

    def visit_Try(self, node: ast.Try) -> None:
        self.hits.extend(_dead_key_error_handlers(node))
        self.generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        del node

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        del node


class DeadExceptFamilyLookupSiteFamily(RestatingSiteFamily):
    """Collect dead `except KeyError:` handlers guarding `DeclaredFamily.member_named(...)`."""

    item_type = RestatingSiteModule

    @classmethod
    def sites(cls, parsed_module: ParsedModule) -> Iterator[RestatingSite]:
        if is_test_module_path(parsed_module.file_path):
            return
        if "member_named" not in parsed_module.source or "KeyError" not in parsed_module.source:
            return
        for definition in scoped_definitions(parsed_module):
            visitor = _DeadExceptFamilyLookupVisitor()
            for stmt in definition.node.body:
                visitor.visit(stmt)
            for lineno, callee in visitor.hits:
                yield RestatingSite(
                    file_path=parsed_module.file_path,
                    lineno=lineno,
                    symbol=definition.qualname,
                    group=f"{parsed_module.file_path}:{lineno}:{definition.qualname}",
                    detail=(callee,),
                )


class DeadExceptFamilyLookupRecipeSynthesizer(
    FindingRecipeSynthesizer,
    CatchRaisedFamilyErrorConcept,
):
    """Catch the error `member_named` raises in place of the dead `KeyError`."""

    def action_keys_for_finding(
        self,
        finding: RefactorFinding,
    ) -> tuple[FindingRecipeActionKey, ...]:
        evidence = finding.primary_evidence
        if evidence is None:
            return ()
        return FindingRecipeActionKey.from_finding_file_subjects(
            finding,
            ((evidence.file_path, f"{evidence.subject_symbol}:{evidence.line}"),),
        )

    def evaluate_recipe_for_finding(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext | None = None,
    ) -> FindingRecipeEvaluation:
        evidence = finding.primary_evidence
        if context is None or evidence is None:
            return self.rejected_evaluation(
                "catching the raised family error needs a source context and the handler's line",
                (NeededInput.PROOF,),
            )
        operation = CatchRaisedFamilyErrorOperation(
            target=SourceRewriteTarget.for_symbol(evidence.file_path, evidence.subject_symbol),
            handler_line=evidence.line,
            rationale="",
        )
        try:
            operation.source_edits(context)
        except ValueError as refusal:
            return self.stopped_evaluation(refusal)
        return self.executable_evaluation(
            RefactorRecipe(
                recipe_id=f"{finding.stable_id}-catch-raised-family-error",
                reason=(
                    f"Catch the error `{evidence.subject_symbol}`'s family lookup raises "
                    "instead of the `KeyError` it never does."
                ),
            ).with_operation(operation)
        )


class DeadExceptFamilyLookupDetector(
    SingleFamilyRestatedFactDetector,
    DeadExceptFamilyLookupRecipeSynthesizer,
):
    """Flag dead `except KeyError` handlers guarding `DeclaredFamily.member_named(...)`."""

    module_projection_family = DeadExceptFamilyLookupSiteFamily
    restated = RestatedFact(
        fact=(
            "`DeclaredFamily.member_named(...)` raises `UnknownFamilyMember` "
            "(a `ValueError` subclass), never `KeyError`; catching only `KeyError` "
            "leaves a dead fallback branch that crashes uncaught on unknown inputs."
        ),
        owner=(
            "`DeclaredFamily.member_or_default(name, default)` (or `UnknownFamilyMember`) "
            "owns unknown-member boundary handling."
        ),
        factoring=(
            "Catch the error `member_named` raises (`UnknownFamilyMember`) instead of "
            "`KeyError`, or replace the `try` with `Family.member_or_default(name, default)`."
        ),
        operations=(CatchRaisedFamilyErrorOperation,),
    )
    finding_spec = restated.spec(
        PatternId.DEAD_EXCEPT_FAMILY_LOOKUP,
        "Dead `except KeyError` around `DeclaredFamily.member_named`",
        "use `member_or_default(...)` or catch `UnknownFamilyMember` instead of dead `except KeyError`",
        "`try` block calling `*.member_named(...)` whose `except` catches `KeyError` without `ValueError`/`UnknownFamilyMember`",
        (CapabilityTag.FAIL_LOUD_CONTRACTS, CapabilityTag.NOMINAL_IDENTITY),
        (ObservationTag.BRANCH_DISPATCH,),
    )

    def describe(self, sites: Sequence[RestatingSite], context: None) -> str:
        del context
        site = sites[0]
        callee = site.detail[0] if site.detail else "member_named"
        return (
            f"`{site.symbol}` catches `KeyError` around `{callee}(...)`, which raises "
            "`UnknownFamilyMember(ValueError)` and never `KeyError` — this fallback branch "
            "is dead and crashes on unknown inputs; use `member_or_default(...)` or catch "
            "`UnknownFamilyMember`."
        )
