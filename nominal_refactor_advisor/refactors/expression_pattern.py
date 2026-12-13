"""AST-template expression pattern rewriting with metavariables and automatic import management.

Supports value-object and idiom migrations across one or many modules, e.g.:
- `time.perf_counter()` -> `PassClock.stopwatch()`
- `round(max(0.0, (time.perf_counter() - $X) * 1000.0), 4)` -> `$X.elapsed_ms()`
- `(time.perf_counter() - $X) * 1000.0` -> `$X.elapsed_ms()`

Matches are structural AST matches (never regex text replacements), applied outermost-first,
with optional `bound_from_source` scoping, companion `add_import`, and automatic pruning of
imports whose last module reference was eliminated by the rewrite.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Iterator
from dataclasses import dataclass
from typing import cast

from nominal_refactor_advisor.ast_field_decoders import optional_values
from nominal_refactor_advisor.ast_projection import (
    ExpressionReference,
    LoadContextProbe,
    ShallowAstNodeProbe,
)
from nominal_refactor_advisor.ast_tools import ParsedModule
from nominal_refactor_advisor.codemod_import_scopes import ModuleImportScope
from nominal_refactor_advisor.codemod_imports import ModuleImportMutation
from nominal_refactor_advisor.codemod_payload import (
    BooleanPayloadValueCodec,
    OptionalStringArrayPayloadValueCodec,
    OptionalStringPayloadValueCodec,
    RequiredStringPayloadValueCodec,
    codemod_payload_field,
)
from nominal_refactor_advisor.codemod_preflight import CodemodOperationPreflightReport
from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import (
    CodemodPlanDocumentSimulation,
    CodemodSourceSnapshot,
)
from nominal_refactor_advisor.codemod_selector_models import (
    SourcePathResolutionAuthority,
)
from nominal_refactor_advisor.codemod_source_edits import (
    NominalSourceEdit,
    SourceTextGeometry,
    SourceTextSpanReplacement,
)
from nominal_refactor_advisor.declared_family import ForeignAdapter
from nominal_refactor_advisor.foreign_family import DeleteStatement, EagerComprehension, NameExpression
from nominal_refactor_advisor.module_node_index import ModuleNodeIndex
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.refactors.require_param import StatementBlocks

_METAVAR_RE = re.compile(r"\$([A-Za-z_][A-Za-z0-9_]*)")
_METAVAR_PREFIX = "__nra_pat_"
_METAVAR_SUFFIX = "__"


def _encode_metavars(source: str) -> tuple[str, tuple[str, ...]]:
    names: list[str] = []

    def _replace(match: re.Match[str]) -> str:
        var = match.group(1)
        if var not in names:
            names.append(var)
        return f"{_METAVAR_PREFIX}{var}{_METAVAR_SUFFIX}"

    encoded = _METAVAR_RE.sub(_replace, source)
    return encoded, tuple(names)


def _decode_metavar_token(identifier: str) -> str | None:
    if identifier.startswith(_METAVAR_PREFIX) and identifier.endswith(_METAVAR_SUFFIX):
        inner = identifier[len(_METAVAR_PREFIX) : -len(_METAVAR_SUFFIX)]
        if inner:
            return inner
    return None


class _AtomExprProbe(ShallowAstNodeProbe):
    """Whether an expression renders safely as an attribute/call receiver without parentheses."""

    def __init__(self) -> None:
        self.is_atom = False

    def _mark(self, node: ast.AST) -> None:
        del node
        self.is_atom = True

    visit_Name = _mark
    visit_Attribute = _mark
    visit_Subscript = _mark
    visit_Call = _mark
    visit_Constant = _mark


def _is_atom_expr(node: ast.expr) -> bool:
    probe = _AtomExprProbe()
    probe.visit(node)
    return probe.is_atom


class _ReplacementTemplateVisitor(ast.NodeVisitor):
    """Extracts receiver metavariables and introduced names from a replacement AST template."""

    def __init__(self) -> None:
        self.receiver_vars: set[str] = set()
        self.introduced: set[str] = set()

    def _check_receiver(self, receiver: ast.expr) -> None:
        ident = ExpressionReference.decoded(receiver).identifier
        if ident is not None:
            decoded = _decode_metavar_token(ident)
            if decoded is not None:
                self.receiver_vars.add(decoded)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        self._check_receiver(node.value)
        self.generic_visit(node)

    def visit_Subscript(self, node: ast.Subscript) -> None:
        self._check_receiver(node.value)
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        self._check_receiver(node.func)
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if _decode_metavar_token(node.id) is None:
            self.introduced.add(node.id)


class _AstFieldValueAdapter(ForeignAdapter):
    """Nominal adapter over AST field values (`ast.AST`, `list`, or scalar)."""

    __registry_key__ = "adapts"

    def matches_candidate(
        self,
        candidate_val: object,
        bindings: dict[str, ast.expr],
    ) -> bool:
        return self.node == candidate_val

    def equals_ignoring_ctx(self, candidate_val: object) -> bool:
        return self.node == candidate_val


class _AstNodeFieldAdapter(_AstFieldValueAdapter):
    adapts = ast.AST

    def matches_candidate(
        self,
        candidate_val: object,
        bindings: dict[str, ast.expr],
    ) -> bool:
        other = _AstNodeFieldAdapter.decoded(candidate_val)
        if other is None:
            return False
        return _match_ast(
            cast(ast.AST, self.node),
            cast(ast.AST, other.node),
            bindings,
        )

    def equals_ignoring_ctx(self, candidate_val: object) -> bool:
        other = _AstNodeFieldAdapter.decoded(candidate_val)
        if other is None:
            return False
        left = cast(ast.AST, self.node)
        right = cast(ast.AST, other.node)
        if type(left) is not type(right):
            return False
        right_fields = dict(ast.iter_fields(right))
        for field_name, left_val in ast.iter_fields(left):
            if field_name == "ctx":
                continue
            adapter = _AstFieldValueAdapter.decoded(left_val)
            if adapter is None or not adapter.equals_ignoring_ctx(
                right_fields.get(field_name)
            ):
                return False
        return True


class _AstListFieldAdapter(_AstFieldValueAdapter):
    adapts = list

    def matches_candidate(
        self,
        candidate_val: object,
        bindings: dict[str, ast.expr],
    ) -> bool:
        other = _AstListFieldAdapter.decoded(candidate_val)
        if other is None:
            return False
        t_items = cast(list[object], self.node)
        c_items = cast(list[object], other.node)
        if len(t_items) != len(c_items):
            return False
        for t_item, c_item in zip(t_items, c_items, strict=True):
            adapter = _AstFieldValueAdapter.decoded(t_item)
            if adapter is None or not adapter.matches_candidate(c_item, bindings):
                return False
        return True

    def equals_ignoring_ctx(self, candidate_val: object) -> bool:
        other = _AstListFieldAdapter.decoded(candidate_val)
        if other is None:
            return False
        l_items = cast(list[object], self.node)
        r_items = cast(list[object], other.node)
        if len(l_items) != len(r_items):
            return False
        for l_item, r_item in zip(l_items, r_items, strict=True):
            adapter = _AstFieldValueAdapter.decoded(l_item)
            if adapter is None or not adapter.equals_ignoring_ctx(r_item):
                return False
        return True


class _AstScalarFieldAdapter(_AstFieldValueAdapter):
    adapts = object


class _ExprNodeAdapter(ForeignAdapter):
    """Narrows any AST node to `ast.expr` via nominal adapter lookup."""

    __registry_key__ = "adapts"
    adapts = ast.expr


def _ast_values_equal_ignoring_ctx(left: object, right: object) -> bool:
    adapter = _AstFieldValueAdapter.decoded(left)
    return adapter is not None and adapter.equals_ignoring_ctx(right)


def _match_ast(
    template: ast.AST,
    candidate: ast.AST,
    bindings: dict[str, ast.expr],
) -> bool:
    ident = ExpressionReference.decoded(template).identifier
    if ident is not None:
        var = _decode_metavar_token(ident)
        if var is not None:
            adapted_expr = _ExprNodeAdapter.decoded(candidate)
            if adapted_expr is None:
                return False
            candidate_expr = cast(ast.expr, adapted_expr.node)
            existing = bindings.get(var)
            if existing is not None:
                return _ast_values_equal_ignoring_ctx(existing, candidate_expr)
            bindings[var] = candidate_expr
            return True

    if type(template) is not type(candidate):
        return False

    candidate_fields = dict(ast.iter_fields(candidate))
    for field_name, template_val in ast.iter_fields(template):
        if field_name == "ctx":
            continue
        adapter = _AstFieldValueAdapter.decoded(template_val)
        if adapter is None or not adapter.matches_candidate(
            candidate_fields.get(field_name), bindings
        ):
            return False
    return True


@dataclass(frozen=True)
class _CompiledExpressionPattern:
    pattern_ast: ast.expr
    metavars: tuple[str, ...]
    replacement_source: str
    replacement_ast: ast.expr
    receiver_metavars: frozenset[str]
    introduced_names: frozenset[str]

    @classmethod
    def compile(
        cls,
        pattern_source: str,
        replacement_source: str,
    ) -> _CompiledExpressionPattern:
        encoded_pattern, pattern_vars = _encode_metavars(pattern_source.strip())
        try:
            pattern_expr = ast.parse(encoded_pattern, mode="eval").body
        except SyntaxError as error:
            raise NeedsInput(
                f"pattern_source {pattern_source!r} is not a valid Python expression: {error}",
                NeededInput.SOURCE_CHANGE,
            ) from error

        encoded_replacement, replacement_vars = _encode_metavars(replacement_source.strip())
        try:
            replacement_expr = ast.parse(encoded_replacement, mode="eval").body
        except SyntaxError as error:
            raise NeedsInput(
                f"replacement_source {replacement_source!r} is not a valid Python expression: {error}",
                NeededInput.SOURCE_CHANGE,
            ) from error

        unknown_vars = tuple(v for v in replacement_vars if v not in pattern_vars)
        if unknown_vars:
            raise NeedsInput(
                f"replacement_source references unbound metavariable(s): {', '.join('$' + v for v in unknown_vars)}",
                NeededInput.SOURCE_CHANGE,
            )

        visitor = _ReplacementTemplateVisitor()
        visitor.visit(replacement_expr)
        return cls(
            pattern_ast=pattern_expr,
            metavars=pattern_vars,
            replacement_source=replacement_source.strip(),
            replacement_ast=replacement_expr,
            receiver_metavars=frozenset(visitor.receiver_vars),
            introduced_names=frozenset(visitor.introduced),
        )

    def render(
        self,
        geometry: SourceTextGeometry,
        bindings: dict[str, ast.expr],
    ) -> str:
        def _substitute(match: re.Match[str]) -> str:
            var = match.group(1)
            bound_node = bindings[var]
            start, end = geometry.required_node_offsets(bound_node)
            snippet = geometry.source[start:end]
            if var in self.receiver_metavars and not _is_atom_expr(bound_node):
                return f"({snippet})"
            return snippet

        return _METAVAR_RE.sub(_substitute, self.replacement_source)


class _LocalBindingVisitor(ast.NodeVisitor):
    """Collects local names assigned from expressions matching `producer_ast`."""

    def __init__(self, producer_ast: ast.expr) -> None:
        self.producer_ast = producer_ast
        self.matched_names: set[str] = set()

    def visit_Assign(self, node: ast.Assign) -> None:
        if len(node.targets) == 1:
            ident = ExpressionReference.decoded(node.targets[0]).identifier
            if ident is not None and _match_ast(self.producer_ast, node.value, {}):
                self.matched_names.add(ident)
        self.generic_visit(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        ident = ExpressionReference.decoded(node.target).identifier
        if ident is not None:
            for val in optional_values(node):
                if _match_ast(self.producer_ast, val, {}):
                    self.matched_names.add(ident)
        self.generic_visit(node)


def _local_names_bound_from(
    body: list[ast.stmt],
    producer_ast: ast.expr,
) -> frozenset[str]:
    visitor = _LocalBindingVisitor(producer_ast)
    for stmt in body:
        visitor.visit(stmt)
    return frozenset(visitor.matched_names)


class _PatternScanner(ast.NodeVisitor):
    """Walks an AST top-down collecting outermost non-overlapping expression matches."""

    def __init__(self, compiled: _CompiledExpressionPattern) -> None:
        self.compiled = compiled
        self.bound_locals: frozenset[str] = frozenset()
        self.matches: list[tuple[ast.expr, dict[str, ast.expr]]] = []

    def scope_for_body(self, body: list[ast.stmt]) -> frozenset[str]:
        del body
        return frozenset()

    def accepts(
        self,
        bindings: dict[str, ast.expr],
        bound_locals: frozenset[str],
    ) -> bool:
        del bindings, bound_locals
        return True

    def visit(self, node: ast.AST) -> None:
        adapted_expr = _ExprNodeAdapter.decoded(node)
        if adapted_expr is not None:
            expr = cast(ast.expr, adapted_expr.node)
            bindings: dict[str, ast.expr] = {}
            if _match_ast(self.compiled.pattern_ast, expr, bindings) and self.accepts(
                bindings, self.bound_locals
            ):
                self.matches.append((expr, bindings))
                return
        super().visit(node)

    def _visit_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        previous = self.bound_locals
        self.bound_locals = self.scope_for_body(node.body)
        try:
            self.generic_visit(node)
        finally:
            self.bound_locals = previous

    visit_FunctionDef = _visit_function
    visit_AsyncFunctionDef = _visit_function


class _ProducerScopedPatternScanner(_PatternScanner):
    """Restricts matches so `$X` is a local assigned from `producer_ast` in the enclosing scope."""

    def __init__(
        self,
        compiled: _CompiledExpressionPattern,
        producer_ast: ast.expr,
    ) -> None:
        super().__init__(compiled)
        self.producer_ast = producer_ast

    def scope_for_body(self, body: list[ast.stmt]) -> frozenset[str]:
        return _local_names_bound_from(body, self.producer_ast)

    def accepts(
        self,
        bindings: dict[str, ast.expr],
        bound_locals: frozenset[str],
    ) -> bool:
        if not self.compiled.metavars:
            return True
        primary = bindings.get(self.compiled.metavars[0])
        if primary is None:
            return False
        ident = ExpressionReference.decoded(primary).identifier
        return ident is not None and ident in bound_locals


class _NameNodeCollector(ast.NodeVisitor):
    """Collects all `ast.Name` nodes inside a subtree."""

    def __init__(self) -> None:
        self.nodes: list[ast.Name] = []

    def visit_Name(self, node: ast.Name) -> None:
        self.nodes.append(node)


def _prune_unused_imports_for_matches(
    parsed: ParsedModule,
    matches: list[tuple[ast.expr, dict[str, ast.expr]]],
    introduced_names: frozenset[str],
    rationale: str,
) -> list[ModuleImportMutation]:
    replaced_node_ids: set[int] = set()
    kept_capture_ids: set[int] = set()
    removed_names: set[str] = set()

    for matched_expr, bindings in matches:
        for sub in ast.walk(matched_expr):
            replaced_node_ids.add(id(sub))
        for bound_expr in bindings.values():
            for sub in ast.walk(bound_expr):
                kept_capture_ids.add(id(sub))

    collector = _NameNodeCollector()
    collector.visit(parsed.module)
    outside_names: set[str] = set(introduced_names)
    for node in collector.nodes:
        node_id = id(node)
        if node_id in replaced_node_ids and node_id not in kept_capture_ids:
            removed_names.add(node.id)
        else:
            outside_names.add(node.id)

    obsolete = removed_names - outside_names
    if not obsolete:
        return []
    return [
        ModuleImportMutation.remove_bound_names(
            file_path=parsed.file_path,
            names=names,
            scope=scope,
            rationale=rationale,
        )
        for scope, names in ModuleImportScope.bound_in(parsed.module, obsolete)
    ]


type _Match = tuple[ast.expr, dict[str, ast.expr]]


def _position(node: ast.expr | ast.stmt) -> tuple[int, int]:
    return node.lineno, node.col_offset


def _end_position(node: ast.stmt) -> tuple[int, int]:
    return node.end_lineno or node.lineno, node.end_col_offset or 0


@dataclass(frozen=True)
class _DeadDeletes:
    """The `del name` statements a rewrite makes dead: a `del` of one name the replacement
    reads later in the same scope, which no original code reads after the `del` and nothing
    rebinds before the replacement reads it. Each one is removed with the rewrite (`pass`
    where it is its block's only statement); any other `del` stays."""

    parsed: ParsedModule
    geometry: SourceTextGeometry
    matches: list[_Match]
    read_names: frozenset[str]

    @property
    def index(self) -> ModuleNodeIndex:
        return self.parsed.fact(ModuleNodeIndex)

    def reading_scope(self, expression: ast.expr) -> ast.AST | None:
        """The scope whose variables the replacement at `expression` reads: its own, past
        any comprehension that runs where it is written."""

        scope = self.index.scope_of(expression)
        while scope is not None and next(EagerComprehension.within((scope,)), None) is not None:
            scope = self.index.scope_of(scope)
        return scope

    def deletes_of_read_names(self) -> Iterator[tuple[ast.Delete, str]]:
        """Each `del name` of one name alone, the name one the replacement reads."""

        for deleted in DeleteStatement.within(ast.walk(self.parsed.module)):
            statement = cast(ast.Delete, deleted)
            names = [target.id for target in NameExpression.within(statement.targets)]
            if len(statement.targets) == len(names) == 1 and names[0] in self.read_names:
                yield statement, names[0]

    def removals(self) -> list[SourceTextSpanReplacement]:
        replaced: set[int] = set()
        kept: set[int] = set()
        for matched, bindings in self.matches:
            replaced.update(id(sub) for sub in ast.walk(matched))
            for bound in bindings.values():
                kept.update(id(sub) for sub in ast.walk(bound))
        blocks = StatementBlocks.of(self.parsed.module)
        found: list[SourceTextSpanReplacement] = []
        for statement, name in self.deletes_of_read_names():
            scope = self.index.scope_of(statement)
            after = _end_position(statement)
            reads = sorted(
                _position(matched)
                for matched, _bindings in self.matches
                if self.reading_scope(matched) is scope and _position(matched) >= after
            )
            if not reads:
                continue
            original = [
                node
                for node in self.index.names(name)
                if _position(node) > after
                and (id(node) not in replaced or id(node) in kept)
                and self.index.binder_of(node, name) is scope
            ]
            if any(
                _position(node) < reads[0] or LoadContextProbe.is_load_context(node.ctx)
                for node in original
            ):
                continue
            removal = self.removal(statement, blocks)
            if removal is not None:
                found.append(removal)
        return found

    def removal(self, statement: ast.stmt, blocks: StatementBlocks) -> SourceTextSpanReplacement | None:
        """The statement's line removed, when the statement is all its line holds."""

        line = self.geometry.source.splitlines()[statement.lineno - 1]
        if statement.lineno != statement.end_lineno or line.strip() != ast.get_source_segment(
            self.geometry.source, statement
        ):
            return None
        start, end = self.geometry.line_span_offsets(statement.lineno, statement.lineno)
        return SourceTextSpanReplacement.from_offsets(
            start_offset=start, end_offset=end, replacement_source="".join(blocks.emptied(statement)),
        )


def _imported_binding_names(import_source: str) -> tuple[frozenset[str], bool]:
    """Return `(bound_names, is_star)` introduced by an import statement."""

    parsed = ast.parse(import_source)
    names: set[str] = set()
    is_star = False
    for stmt in parsed.body:
        if isinstance(stmt, ast.Import):
            for alias in stmt.names:
                names.add(alias.asname or alias.name.split(".", 1)[0])
        elif isinstance(stmt, ast.ImportFrom):
            for alias in stmt.names:
                if alias.name == "*":
                    is_star = True
                else:
                    names.add(alias.asname or alias.name)
    return frozenset(names), is_star


@dataclass(frozen=True, kw_only=True)
class ReplaceExpressionPatternOperation(RepositorySourceReprovedOperation):
    """Structurally match a Python expression template (`$X` metavariables) across selected
    modules (or the whole snapshot), replace each outermost match with `replacement_source`,
    optionally add `add_import`, and prune imports whose last module reference was removed."""

    pattern_source: str = codemod_payload_field(RequiredStringPayloadValueCodec())
    replacement_source: str = codemod_payload_field(RequiredStringPayloadValueCodec())
    bound_from_source: str | None = codemod_payload_field(
        OptionalStringPayloadValueCodec(), default=None
    )
    add_import: str | None = codemod_payload_field(
        OptionalStringPayloadValueCodec(), default=None
    )
    prune_unused_imports: bool = codemod_payload_field(
        BooleanPayloadValueCodec(), default=True
    )
    file_paths: tuple[str, ...] = codemod_payload_field(
        OptionalStringArrayPayloadValueCodec(), default=()
    )
    drop_dead_del: bool = codemod_payload_field(
        BooleanPayloadValueCodec(), default=False
    )
    """Remove each `del name` the rewrite makes dead (`_DeadDeletes`) in the same edit."""

    def reproved_simulation_reports(
        self, simulation: CodemodPlanDocumentSimulation
    ) -> tuple[CodemodOperationPreflightReport, ...]:
        if self.add_import is not None:
            edited_paths = frozenset(
                edit.file_path for edit in simulation.edit_batch.physical_edits
            )
            if edited_paths:
                added_names, is_star = _imported_binding_names(self.add_import)
                snapshot = simulation.required_after_snapshot
                verdicts = snapshot.class_overlap_verdicts
                family_index = snapshot.required_class_family_index
                affected = {
                    descendant
                    for symbol, indexed in verdicts.bodies.classes_by_symbol.items()
                    if indexed.file_path in edited_paths
                    and (
                        is_star
                        or any(
                            base.split(".", 1)[0] in added_names
                            for base in indexed.declared_base_names
                        )
                    )
                    for descendant in (symbol, *family_index.descendant_symbols(symbol))
                }
                for symbol in sorted(affected):
                    verdicts.linearized(symbol)
        return super().reproved_simulation_reports(simulation)

    def _selected_modules(
        self,
        snapshot: CodemodSourceSnapshot,
    ) -> tuple[ParsedModule, ...]:
        explicit: list[str] = []
        target_path = self.target.optional_file_path(snapshot.source_index)
        if target_path is not None:
            explicit.append(target_path)
        for raw_path in self.file_paths:
            resolved = SourcePathResolutionAuthority.from_source_index(
                raw_path, snapshot.source_index
            ).required_path()
            if resolved not in explicit:
                explicit.append(resolved)
        if not explicit:
            return snapshot.parsed_modules
        selected_set = frozenset(explicit)
        return tuple(
            parsed for parsed in snapshot.parsed_modules if parsed.file_path in selected_set
        )

    def source_edits_from_snapshot(
        self,
        snapshot: CodemodSourceSnapshot,
    ) -> tuple[NominalSourceEdit, ...]:
        compiled = _CompiledExpressionPattern.compile(
            self.pattern_source,
            self.replacement_source,
        )
        producer_ast: ast.expr | None = None
        if self.bound_from_source is not None:
            encoded_producer, _ = _encode_metavars(self.bound_from_source.strip())
            try:
                producer_ast = ast.parse(encoded_producer, mode="eval").body
            except SyntaxError as error:
                raise NeedsInput(
                    f"bound_from_source {self.bound_from_source!r} is not valid Python: {error}",
                    NeededInput.SOURCE_CHANGE,
                ) from error

        rationale = self.rationale or (
            f"Rewrite `{self.pattern_source}` to `{self.replacement_source}`."
        )
        edits: list[NominalSourceEdit] = []
        total_matches = 0
        for parsed in self._selected_modules(snapshot):
            scanner: _PatternScanner = (
                _ProducerScopedPatternScanner(compiled, producer_ast)
                if producer_ast is not None
                else _PatternScanner(compiled)
            )
            scanner.bound_locals = scanner.scope_for_body(parsed.module.body)
            scanner.visit(parsed.module)
            matches = scanner.matches
            if not matches:
                continue
            total_matches += len(matches)
            geometry = SourceTextGeometry(snapshot.sources_by_file_path[parsed.file_path])
            replacements = [
                SourceTextSpanReplacement.from_offsets(
                    start_offset=start,
                    end_offset=end,
                    replacement_source=compiled.render(geometry, bindings),
                )
                for expr, bindings in matches
                for start, end in (geometry.required_node_offsets(expr),)
            ]
            if self.drop_dead_del:
                replacements.extend(
                    _DeadDeletes(parsed, geometry, matches, compiled.introduced_names).removals()
                )
            ordered = sorted(replacements, key=lambda item: (item.start_offset, item.end_offset))
            edits.append(
                geometry.nominal_edit(
                    file_path=parsed.file_path,
                    replacements=tuple(ordered),
                    rationale=rationale,
                )
            )
            if self.add_import is not None:
                edits.append(
                    ModuleImportMutation.from_source(
                        file_path=parsed.file_path,
                        import_source=self.add_import,
                        rationale=rationale,
                    )
                )
            if self.prune_unused_imports:
                edits.extend(
                    _prune_unused_imports_for_matches(
                        parsed,
                        matches,
                        compiled.introduced_names,
                        rationale,
                    )
                )

        if total_matches == 0:
            raise NeedsInput(
                f"No expressions matched pattern `{self.pattern_source}`",
                NeededInput.PROOF,
            )
        return tuple(edits)
