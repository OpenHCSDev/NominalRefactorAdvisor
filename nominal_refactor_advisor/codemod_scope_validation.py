"""Post-edit AST lexical-scope proof gate for codemod simulations.

Compares undefined names (`F821`), unbound-before-assignment locals (`F823`),
and read-after-`del` references in a rewritten module against its pre-edit
source so no codemod can write a newly broken scope to disk.

All Python lexical-scope resolution queries the single shared authority
(`ModuleNodeIndex`, `ModuleLexicalDependencyProjection`, `ScopeBindingCollector`,
`LEXICAL_SCOPE_BINDING_AUTHORITY`, and `TypeCheckingGuardProjection`).
"""

from __future__ import annotations

import ast
import builtins
import io
from collections import Counter
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, replace
from functools import cached_property
from pathlib import Path

from nominal_refactor_advisor.ast_field_decoders import capture_names
from nominal_refactor_advisor.ast_tools import (
    AstParentIndex,
    ParsedModule,
    SourceModule,
    is_docstring_statement,
)
from nominal_refactor_advisor.codemod_import_scopes import (
    TypeCheckingGuardProjection,
    TypeCheckingGuardReference,
)
from nominal_refactor_advisor.codemod_source_edits import Include
from nominal_refactor_advisor.declaration_dependencies import (
    ModuleLexicalDependencyProjection,
    ModuleNameReferenceSurface,
)
from nominal_refactor_advisor.lexical_bindings import (
    AsyncCompoundStatementVisitor,
    FunctionDefaultVisitor,
    ImportBoundNameProjection,
    LEXICAL_SCOPE_BINDING_AUTHORITY,
    ScopeBindingCollector,
)
from nominal_refactor_advisor.lexical_scopes import (
    LexicalNameResolution,
    ScopeBindingProjection,
)
from nominal_refactor_advisor.local_dataflow import (
    pattern_bound_names,
    target_binding_names,
)
from nominal_refactor_advisor.module_node_index import ModuleImportStatements, ModuleNodeIndex
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.scan_cache import ScanCache

_BUILTIN_AND_MODULE_NAMES: frozenset[str] = frozenset(builtins.__dict__) | frozenset(
    {
        "__annotations__",
        "__builtins__",
        "__cached__",
        "__class__",
        "__doc__",
        "__file__",
        "__loader__",
        "__name__",
        "__package__",
        "__spec__",
    }
)


class CodemodLexicalScopeError(NeedsInput):
    """Raised when a simulated codemod introduces a new lexical-scope error."""

    def __init__(
        self,
        message: str,
        *needs: NeededInput,
        issues: tuple[tuple[str, LexicalScopeIssue], ...] = (),
    ) -> None:
        super().__init__(message, *(needs or (NeededInput.OPERATION,)))
        self.issues = issues

    @property
    def undefined_names(self) -> tuple[str, ...]:
        return tuple(
            dict.fromkeys(
                issue.name
                for _file_path, issue in self.issues
                if issue.kind == "undefined_name"
            )
        )


@dataclass(frozen=True)
class LexicalScopeIssue:
    """One static lexical-scope issue in a Python module."""

    scope: str
    kind: str
    name: str
    line: int

    @property
    def identity(self) -> tuple[str, str, str]:
        return (self.scope, self.kind, self.name)


class _RuntimeModuleBindingCollector(ScopeBindingCollector):
    """Collect module bindings while skipping `if TYPE_CHECKING:` bodies."""

    def __init__(self, references: tuple[TypeCheckingGuardReference, ...]) -> None:
        super().__init__()
        self._references = references

    def visit_If(self, node: ast.If) -> None:
        self.visit(node.test)
        if not any(reference.matches(node.test) for reference in self._references):
            for stmt in node.body:
                self.visit(stmt)
        for stmt in node.orelse:
            self.visit(stmt)


def _has_future_annotations(module: ast.Module) -> bool:
    for stmt in module.body:
        if is_docstring_statement(stmt):
            continue
        match stmt:
            case ast.ImportFrom(module="__future__", names=aliases):
                if any(alias.name == "annotations" for alias in aliases):
                    return True
            case _:
                break
    return False


def _type_checking_guards(
    parsed: ParsedModule, references: tuple[TypeCheckingGuardReference, ...]
) -> frozenset[ast.If]:
    if not references:
        return frozenset()
    return frozenset(
        node
        for _, node in parsed.syntax_index.indexed_nodes_of_type(ast.If)
        if any(reference.matches(node.test) for reference in references)
    )


def _branch_always_exits(stmts: Sequence[ast.stmt]) -> bool:
    if not stmts:
        return False
    match stmts[-1]:
        case ast.Return() | ast.Raise() | ast.Break() | ast.Continue():
            return True
    return False


def _scope_qualname(parents: AstParentIndex, node: ast.AST) -> str:
    """Qualified enclosing class/function scope name for `node`, or `<module>`."""

    parts: list[str] = []
    current: ast.AST | None = node
    while current is not None:
        match current:
            case (
                ast.FunctionDef(name=name)
                | ast.AsyncFunctionDef(name=name)
                | ast.ClassDef(name=name)
            ):
                parts.append(name)
        current = parents.get(current)
    if not parts:
        return "<module>"
    return ".".join(reversed(parts))


def _is_deferred_annotation_surface(
    surface: ModuleNameReferenceSurface,
    parents: AstParentIndex,
    *,
    future_annotations: bool,
) -> bool:
    """Whether a direct-source annotation surface is evaluated lazily."""

    if not surface.use.is_direct_annotation:
        return False
    if future_annotations:
        return True
    current: ast.AST | None = parents.get(surface.reference)
    in_ann_assign = False
    while current is not None:
        match current:
            case ast.TypeAlias():
                return True
            case ast.AnnAssign():
                in_ann_assign = True
            case ast.FunctionDef() | ast.AsyncFunctionDef():
                return in_ann_assign
            case ast.ClassDef():
                return False
        current = parents.get(current)
    return False


class _FunctionLocalFlowChecker(FunctionDefaultVisitor, AsyncCompoundStatementVisitor):
    """Intraprocedural definite-assignment and read-after-delete checker for one function.

    All scope membership (`local_vars`, `binder_of`, parameter names, nested
    bindings) is queried from `ModuleNodeIndex` and `LEXICAL_SCOPE_BINDING_AUTHORITY`.
    """

    def __init__(
        self,
        fn: ast.FunctionDef | ast.AsyncFunctionDef,
        *,
        scope_name: str,
        node_index: ModuleNodeIndex,
        type_checking_guards: frozenset[ast.If],
        future_annotations: bool,
        issues: list[LexicalScopeIssue],
    ) -> None:
        self._fn = fn
        self._scope_name = scope_name
        self._node_index = node_index
        self._local_vars = node_index.local_names(fn)
        self._type_checking_guards = type_checking_guards
        self._future_annotations = future_annotations
        self._issues = issues
        self._assigned: set[str] = set(LEXICAL_SCOPE_BINDING_AUTHORITY.argument_names(fn))
        self._deleted: set[str] = set()
        self._loop_break_assigned: list[set[str]] = []

    def check(self) -> None:
        if not self._local_vars:
            return
        self._visit_block(self._fn.body)

    def _mark_assigned(self, names: Iterable[str]) -> None:
        for name in names:
            self._assigned.add(name)
            self._deleted.discard(name)

    def _check_local_read(self, node: ast.Name) -> None:
        name = node.id
        if name not in self._local_vars:
            return
        if self._node_index.binder_of(node, name) is not self._fn:
            return
        if name in self._deleted:
            self._issues.append(
                LexicalScopeIssue(
                    scope=self._scope_name,
                    kind="read_after_delete",
                    name=name,
                    line=node.lineno,
                )
            )
        elif name not in self._assigned:
            self._issues.append(
                LexicalScopeIssue(
                    scope=self._scope_name,
                    kind="unbound_local",
                    name=name,
                    line=node.lineno,
                )
            )

    def _visit_block(self, stmts: Sequence[ast.stmt]) -> None:
        for stmt in stmts:
            self.visit(stmt)

    def visit_Name(self, node: ast.Name) -> None:
        if isinstance(node.ctx, ast.Load):
            self._check_local_read(node)

    def visit_NamedExpr(self, node: ast.NamedExpr) -> None:
        self.visit(node.value)
        self._mark_assigned((node.target.id,))

    def visit_GeneratorExp(self, node: ast.GeneratorExp) -> None:
        self.visit(node.generators[0].iter)

    def visit_ListComp(self, node: ast.ListComp) -> None:
        for gen in node.generators:
            self.visit(gen.iter)
            for cond in gen.ifs:
                self.visit(cond)
        self.visit(node.elt)

    def visit_SetComp(self, node: ast.SetComp) -> None:
        for gen in node.generators:
            self.visit(gen.iter)
            for cond in gen.ifs:
                self.visit(cond)
        self.visit(node.elt)

    def visit_DictComp(self, node: ast.DictComp) -> None:
        for gen in node.generators:
            self.visit(gen.iter)
            for cond in gen.ifs:
                self.visit(cond)
        self.visit(node.key)
        self.visit(node.value)

    def visit_FunctionDef(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        for dec in node.decorator_list:
            self.visit(dec)
        for default in FunctionDefaultVisitor.default_roots(node.args):
            self.visit(default)
        if not self._future_annotations:
            for arg in (
                *node.args.posonlyargs,
                *node.args.args,
                *node.args.kwonlyargs,
                *(arg for arg in (node.args.vararg, node.args.kwarg) if arg is not None),
            ):
                match arg.annotation:
                    case ast.expr() as ann:
                        self.visit(ann)
            match node.returns:
                case ast.expr() as ret:
                    self.visit(ret)
        self._mark_assigned((node.name,))

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        for expr in (*node.decorator_list, *node.bases, *(kw.value for kw in node.keywords)):
            self.visit(expr)
        self._mark_assigned((node.name,))

    def visit_Import(self, node: ast.Import) -> None:
        self._mark_assigned(ImportBoundNameProjection(node).names())

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        self._mark_assigned(ImportBoundNameProjection(node).names())

    def visit_TypeAlias(self, node: ast.TypeAlias) -> None:
        self._mark_assigned((node.name.id,))

    def visit_Global(self, node: ast.Global) -> None:
        return

    def visit_Nonlocal(self, node: ast.Nonlocal) -> None:
        return

    def visit_Break(self, node: ast.Break) -> None:
        if self._loop_break_assigned:
            self._loop_break_assigned[-1].update(self._assigned)

    def _visit_non_name_target(self, target: ast.expr) -> None:
        if not isinstance(target, ast.Name):
            self.visit(target)

    def visit_Assign(self, node: ast.Assign) -> None:
        self.visit(node.value)
        for target in node.targets:
            self._visit_non_name_target(target)
            self._mark_assigned(target_binding_names(target))

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        match node.value:
            case ast.expr() as val:
                self.visit(val)
                self._visit_non_name_target(node.target)
                self._mark_assigned(target_binding_names(node.target))

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        if isinstance(node.target, ast.Name):
            self._check_local_read(node.target)
        else:
            self.visit(node.target)
        self.visit(node.value)
        self._mark_assigned(target_binding_names(node.target))

    def visit_Delete(self, node: ast.Delete) -> None:
        for target in node.targets:
            if isinstance(target, ast.Name):
                if target.id in self._local_vars:
                    self._deleted.add(target.id)
                    self._assigned.discard(target.id)
            else:
                self.visit(target)

    def visit_If(self, node: ast.If) -> None:
        self.visit(node.test)
        if node in self._type_checking_guards:
            return
        saved_assigned = set(self._assigned)
        saved_deleted = set(self._deleted)

        self._visit_block(node.body)
        then_assigned = set(self._assigned)
        then_deleted = set(self._deleted)

        self._assigned = set(saved_assigned)
        self._deleted = set(saved_deleted)
        self._visit_block(node.orelse)
        else_assigned = set(self._assigned)
        else_deleted = set(self._deleted)

        then_exits = _branch_always_exits(node.body)
        else_exits = _branch_always_exits(node.orelse)
        if then_exits and not else_exits:
            self._assigned = else_assigned
            self._deleted = else_deleted
        elif else_exits and not then_exits:
            self._assigned = then_assigned
            self._deleted = then_deleted
        elif not then_exits and not else_exits:
            self._assigned = saved_assigned | then_assigned | else_assigned
            self._deleted = saved_deleted & then_deleted & else_deleted

    def _visit_loop(
        self,
        body: Sequence[ast.stmt],
        orelse: Sequence[ast.stmt],
        *,
        target_names: Iterable[str] = (),
    ) -> None:
        saved_assigned = set(self._assigned)
        saved_deleted = set(self._deleted)
        self._loop_break_assigned.append(set())
        self._mark_assigned(target_names)
        self._visit_block(body)
        break_assigned = self._loop_break_assigned.pop()
        self._assigned = saved_assigned | self._assigned | break_assigned
        self._deleted = saved_deleted & self._deleted
        if orelse:
            self._visit_block(orelse)
            if _branch_always_exits(orelse):
                self._mark_assigned(LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names(body))

    def visit_For(self, node: ast.For | ast.AsyncFor) -> None:
        self.visit(node.iter)
        self._visit_non_name_target(node.target)
        self._visit_loop(
            node.body,
            node.orelse,
            target_names=target_binding_names(node.target),
        )

    def visit_While(self, node: ast.While) -> None:
        self.visit(node.test)
        self._visit_loop(node.body, node.orelse)

    def visit_With(self, node: ast.With | ast.AsyncWith) -> None:
        for item in node.items:
            self.visit(item.context_expr)
            match item.optional_vars:
                case ast.expr() as vars_target:
                    self._visit_non_name_target(vars_target)
                    self._mark_assigned(target_binding_names(vars_target))
        self._visit_block(node.body)

    def visit_Try(self, node: ast.Try | ast.TryStar) -> None:
        saved_assigned = set(self._assigned)
        saved_deleted = set(self._deleted)

        self._visit_block(node.body)
        try_assigned = set(self._assigned)
        try_deleted = set(self._deleted)
        after_assigned = set(try_assigned)

        for handler in node.handlers:
            match handler.type:
                case ast.expr() as exc_type:
                    self._assigned = set(try_assigned)
                    self._deleted = set(try_deleted)
                    self.visit(exc_type)
            self._assigned = set(try_assigned)
            self._deleted = set(try_deleted)
            self._mark_assigned(capture_names(handler))
            self._visit_block(handler.body)
            after_assigned.update(self._assigned)

        if node.orelse:
            self._assigned = set(try_assigned)
            self._deleted = set(try_deleted)
            self._visit_block(node.orelse)
            after_assigned.update(self._assigned)

        self._assigned = saved_assigned | after_assigned
        self._deleted = saved_deleted
        if node.finalbody:
            self._visit_block(node.finalbody)

    def visit_Match(self, node: ast.Match) -> None:
        self.visit(node.subject)
        saved_assigned = set(self._assigned)
        saved_deleted = set(self._deleted)
        union_assigned = set(saved_assigned)
        for case in node.cases:
            self._assigned = set(saved_assigned)
            self._deleted = set(saved_deleted)
            self._mark_assigned(pattern_bound_names(case.pattern))
            match case.guard:
                case ast.expr() as guard:
                    self.visit(guard)
            self._visit_block(case.body)
            union_assigned.update(self._assigned)
        self._assigned = union_assigned
        self._deleted = saved_deleted


@dataclass(frozen=True)
class _ModuleScopeContext:
    """What one top-level statement's lexical-scope issues depend on outside its own
    text: the module's bindings, its `__future__` annotations and its
    `TYPE_CHECKING` spellings. Every module-scope read resolves EXTERNAL whichever
    statement binds it, so a statement analysed alone, against this context, reports
    exactly what it reports inside its module."""

    runtime_globals: frozenset[str]
    annotation_globals: frozenset[str]
    names_checked: bool
    future_annotations: bool
    type_checking_guard_sources: frozenset[str]

    @classmethod
    def of(cls, parsed: ParsedModule) -> _ModuleScopeContext:
        tree = parsed.module
        references = TypeCheckingGuardProjection.from_module(tree).references
        runtime_collector = _RuntimeModuleBindingCollector(references)
        for stmt in tree.body:
            runtime_collector.visit(stmt)
        return cls(
            runtime_globals=frozenset(runtime_collector.bound_names) | _BUILTIN_AND_MODULE_NAMES,
            annotation_globals=ScopeBindingProjection.from_nodes(tree.body, node=tree).local_names
            | _BUILTIN_AND_MODULE_NAMES,
            names_checked=not any(
                alias.name == "*"
                for node in parsed.fact(ModuleImportStatements).imports
                for alias in node.names
            ),
            future_annotations=_has_future_annotations(tree),
            type_checking_guard_sources=frozenset(reference.source for reference in references),
        )

    @cached_property
    def type_checking_references(self) -> tuple[TypeCheckingGuardReference, ...]:
        return tuple(
            TypeCheckingGuardReference(ast.parse(source, mode="eval").body)
            for source in sorted(self.type_checking_guard_sources)
        )

    def issues_in(self, parsed: ParsedModule) -> tuple[LexicalScopeIssue, ...]:
        """Undefined-name, unbound-local and read-after-del issues in `parsed`'s
        statements, judged against this module context."""

        tree = parsed.module
        node_index = parsed.fact(ModuleNodeIndex)
        tc_guards = _type_checking_guards(parsed, self.type_checking_references)
        skipped_node_ids = frozenset(
            id(descendant)
            for guard in tc_guards
            for stmt in guard.body
            for descendant in ast.walk(stmt)
        )
        issues: list[LexicalScopeIssue] = []

        if self.names_checked:
            projection = ModuleLexicalDependencyProjection.from_module(tree)
            for surface in projection.name_bindings:
                if (
                    not surface.use.is_direct_source
                    or surface.resolution is not LexicalNameResolution.EXTERNAL
                    or id(surface.reference) in skipped_node_ids
                ):
                    continue
                if _is_deferred_annotation_surface(
                    surface, node_index.parents, future_annotations=self.future_annotations
                ):
                    allowed = self.annotation_globals | frozenset(
                        owner.name for owner in surface.owner_classes
                    )
                else:
                    allowed = self.runtime_globals
                if surface.reference.id not in allowed:
                    issues.append(
                        LexicalScopeIssue(
                            scope=_scope_qualname(node_index.parents, surface.reference),
                            kind="undefined_name",
                            name=surface.reference.id,
                            line=surface.reference.lineno,
                        )
                    )

        for _, fn in (
            *parsed.syntax_index.indexed_nodes_of_type(ast.FunctionDef),
            *parsed.syntax_index.indexed_nodes_of_type(ast.AsyncFunctionDef),
        ):
            if id(fn) in skipped_node_ids:
                continue
            _FunctionLocalFlowChecker(
                fn,
                scope_name=_scope_qualname(node_index.parents, fn),
                node_index=node_index,
                type_checking_guards=tc_guards,
                future_annotations=self.future_annotations,
                issues=issues,
            ).check()

        return tuple(issues)


@dataclass(frozen=True)
class _StatementRun:
    """A maximal run of top-level statements sharing no line with a statement outside
    it, decorators included. Equal text means equal issues at the same offsets, so
    the text alone is the run's identity in `_RUN_ISSUES`."""

    text: str
    first_line: int
    last_line: int
    statements: tuple[ast.stmt, ...]

    @classmethod
    def all_in(cls, parsed: ParsedModule) -> Iterator[_StatementRun]:
        lines = io.StringIO(parsed.source, newline="").readlines()
        run: list[ast.stmt] = []
        run_start = run_end = 0
        for stmt in parsed.module.body:
            start = Include.start_line(stmt)
            if run and start > run_end:
                yield cls("".join(lines[run_start - 1 : run_end]), run_start, run_end, tuple(run))
                run = []
            if not run:
                run_start = start
            run.append(stmt)
            run_end = max(run_end, stmt.end_lineno or stmt.lineno)
        if run:
            yield cls("".join(lines[run_start - 1 : run_end]), run_start, run_end, tuple(run))

    def own(self, issues: Iterable[LexicalScopeIssue]) -> tuple[LexicalScopeIssue, ...]:
        """The issues on this run's lines, counted from its first line."""

        return tuple(
            replace(issue, line=issue.line - self.first_line + 1)
            for issue in issues
            if self.first_line <= issue.line <= self.last_line
        )


_RUN_ISSUES: dict[tuple[_ModuleScopeContext, str], tuple[LexicalScopeIssue, ...]] = {}
"""Issues of each statement run already analysed, by module context and run text,
oldest first; a rewrite leaves most runs unchanged, so each is analysed once."""

_RUN_ISSUES_LIMIT = 16384


def _collect_lexical_scope_issues_for_parsed(
    parsed: ParsedModule,
) -> tuple[LexicalScopeIssue, ...]:
    """Collect undefined-name, unbound-local, and read-after-del issues. Runs seen
    before under the same module context are looked up; all the others are analysed
    together in one pass, as the module would be."""

    context = _ModuleScopeContext.of(parsed)
    runs = tuple(_StatementRun.all_in(parsed))
    known = {
        run.text: issues
        for run in runs
        if (issues := _RUN_ISSUES.get((context, run.text))) is not None
    }
    missed = tuple(run for run in runs if run.text not in known)
    if missed:
        found = context.issues_in(
            ParsedModule(
                path=parsed.path,
                module_name=parsed.module_name,
                module=ast.Module(
                    body=[stmt for run in missed for stmt in run.statements], type_ignores=[]
                ),
                source="",
            )
        )
        for run in missed:
            known[run.text] = _RUN_ISSUES[(context, run.text)] = run.own(found)
        while len(_RUN_ISSUES) > _RUN_ISSUES_LIMIT:
            del _RUN_ISSUES[next(iter(_RUN_ISSUES))]
    return tuple(
        replace(issue, line=issue.line + run.first_line - 1)
        for run in runs
        for issue in known[run.text]
    )


@ScanCache.cached
def _lexical_scope_issues_for_source(
    source: str,
    file_path: str,
) -> tuple[LexicalScopeIssue, ...]:
    parsed = SourceModule.from_source_path(Path(file_path), source).parse()
    return _collect_lexical_scope_issues_for_parsed(parsed)


def _before_lexical_scope_issues(
    before_source: str,
    file_path: str,
) -> tuple[LexicalScopeIssue, ...]:
    if not before_source:
        return ()
    try:
        return _lexical_scope_issues_for_source(before_source, file_path)
    except SyntaxError:
        return ()


def validate_rewritten_lexical_scopes_batch(
    file_pairs: Sequence[tuple[str, str, str]],
) -> None:
    """Refuse any rewrite batch that introduces new lexical-scope errors.

    Issues whose `(scope, kind, name)` identity was retired from another file
    in the same rewrite batch (e.g. a class with a pre-existing deferred
    annotation moved into a newly created module) are accounted for 1-for-1
    instead of reported as newly introduced.
    """

    after_by_path: list[tuple[str, str, tuple[LexicalScopeIssue, ...]]] = []
    any_after_issues = False
    for file_path, before_source, after_source in file_pairs:
        after_issues = _lexical_scope_issues_for_source(after_source, file_path)
        if after_issues:
            any_after_issues = True
        after_by_path.append((file_path, before_source, after_issues))
    if not any_after_issues:
        return

    before_by_path: dict[str, tuple[LexicalScopeIssue, ...]] = {
        file_path: _before_lexical_scope_issues(before_source, file_path)
        for file_path, before_source, _ in after_by_path
    }
    retired_pool: Counter[tuple[str, str, str]] = Counter()
    for file_path, _, after_issues in after_by_path:
        before_counts = Counter(issue.identity for issue in before_by_path[file_path])
        after_counts = Counter(issue.identity for issue in after_issues)
        for identity, before_count in before_counts.items():
            retired = before_count - after_counts[identity]
            if retired > 0:
                retired_pool[identity] += retired

    unmatched_entries: list[tuple[str, LexicalScopeIssue]] = []
    for file_path, _, after_issues in after_by_path:
        if not after_issues:
            continue
        before_identities = frozenset(
            issue.identity for issue in before_by_path[file_path]
        )
        for issue in after_issues:
            if issue.identity in before_identities:
                continue
            if retired_pool[issue.identity] > 0:
                retired_pool[issue.identity] -= 1
                continue
            unmatched_entries.append((file_path, issue))
    if not unmatched_entries:
        return
    retired_undefined_names: Counter[str] = Counter()
    for (_scope, kind, name), count in retired_pool.items():
        if kind == "undefined_name" and count > 0:
            retired_undefined_names[name] += count
    new_entries: list[tuple[str, LexicalScopeIssue]] = []
    for file_path, issue in unmatched_entries:
        if issue.kind == "undefined_name" and retired_undefined_names[issue.name] > 0:
            retired_undefined_names[issue.name] -= 1
            continue
        new_entries.append((file_path, issue))
    if not new_entries:
        return
    details = "; ".join(
        f"{file_path}:{issue.line} in `{issue.scope}`: {issue.kind} `{issue.name}`"
        for file_path, issue in new_entries[:6]
    )
    extra = f" (+{len(new_entries) - 6} more)" if len(new_entries) > 6 else ""
    raise CodemodLexicalScopeError(
        f"rewritten module introduces {len(new_entries)} lexical-scope error(s): {details}{extra}",
        issues=tuple(new_entries),
    )


def validate_rewritten_lexical_scopes(
    before_source: str,
    after_source: str,
    file_path: str,
) -> None:
    """Refuse any rewrite that introduces new undefined/unbound-local/read-after-del names."""

    validate_rewritten_lexical_scopes_batch(((file_path, before_source, after_source),))
