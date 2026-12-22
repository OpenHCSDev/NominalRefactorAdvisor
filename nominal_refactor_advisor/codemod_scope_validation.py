"""Post-edit AST lexical-scope proof gate for codemod simulations.

Compares undefined names (`F821`), unbound-before-assignment locals (`F823`),
and read-after-`del` references in a rewritten module against its pre-edit
source so no codemod can write a newly broken scope to disk.

All Python lexical-scope resolution queries the single shared authority
(`ModuleNodeIndex`, `ModuleLexicalDependencyProjection`, `ScopeBindingCollector`,
`LEXICAL_SCOPE_BINDING_AUTHORITY`, and `TypeCheckingGuardProjection`).
"""
from __future__ import annotations
from nominal_refactor_advisor.class_families.declarative import declare_record
import ast
import builtins
import io
from collections import Counter
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, replace
from functools import cached_property
from pathlib import Path
from nominal_refactor_advisor.ast_field_decoders import capture_names
from nominal_refactor_advisor.ast_tools import AstParentIndex, ParsedModule, SourceModule
from nominal_refactor_advisor.codemod_import_scopes import TypeCheckingGuardProjection, TypeCheckingGuardReference
from nominal_refactor_advisor.codemod_source_edits import Include
from nominal_refactor_advisor.declaration_dependencies import ModuleLexicalDependencyProjection, ModuleNameReferenceSurface
from nominal_refactor_advisor.lexical_bindings import ImportBoundNameProjection, LEXICAL_SCOPE_BINDING_AUTHORITY, _collect_scope_bindings
from nominal_refactor_advisor.lexical_scopes import ScopeBindingProjection
from nominal_refactor_advisor.local_dataflow import pattern_bound_names, target_binding_names
from nominal_refactor_advisor.module_node_index import ModuleImportStatements, ModuleNodeIndex
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.scan_cache import ScanCache
from nominal_refactor_advisor.semantic_match import has_future_annotations as _has_future_annotations
_BUILTIN_AND_MODULE_NAMES: frozenset[str] = frozenset(builtins.__dict__) | frozenset({'__annotations__', '__builtins__', '__cached__', '__class__', '__doc__', '__file__', '__loader__', '__name__', '__package__', '__spec__'})

class CodemodLexicalScopeError(NeedsInput):
    def __init__(self, message: str, *needs: NeededInput, issues: tuple[tuple[str, LexicalScopeIssue], ...]=()) -> None:
        super().__init__(message, *(needs or (NeededInput.OPERATION,)))
        self.issues = issues
    @property
    def undefined_names(self) -> tuple[str, ...]: return tuple(dict.fromkeys((issue.name for _file_path, issue in self.issues if issue.kind == 'undefined_name')))
LexicalScopeIssue = declare_record('LexicalScopeIssue', [('scope', 'str'), ('kind', 'str'), ('name', 'str'), ('line', 'int')], namespace={'identity': property(lambda self: (self.scope, self.kind, self.name))})

def _type_checking_guards(parsed: ParsedModule, references: tuple[TypeCheckingGuardReference, ...]) -> frozenset[ast.If]: return frozenset() if not references else frozenset((node for _, node in parsed.syntax_index.indexed_nodes_of_type(ast.If) if any((reference.matches(node.test) for reference in references))))

def _branch_always_exits(stmts: Sequence[ast.stmt]) -> bool:
    if not stmts: return False
    if isinstance(stmts[-1], (ast.Return, ast.Raise, ast.Break, ast.Continue)): return True
    return False

def _scope_qualname(parents: AstParentIndex, node: ast.AST) -> str:
    parts: list[str] = []
    current: ast.AST | None = node
    while current is not None:
        match current:
            case ast.FunctionDef(name=name) | ast.AsyncFunctionDef(name=name) | ast.ClassDef(name=name): parts.append(name)
        current = parents.get(current)
    return '<module>' if not parts else '.'.join(reversed(parts))

def _is_deferred_annotation_surface(surface: ModuleNameReferenceSurface, parents: AstParentIndex, *, future_annotations: bool) -> bool:
    if not surface.use.is_direct_annotation: return False
    if future_annotations: return True
    current: ast.AST | None = parents.get(surface.reference)
    in_ann_assign = False
    while current is not None:
        match current:
            case ast.TypeAlias(): return True
            case ast.AnnAssign(): in_ann_assign = True
            case ast.FunctionDef() | ast.AsyncFunctionDef(): return in_ann_assign
            case ast.ClassDef(): return False
        current = parents.get(current)
    return False

def _check_function_local_flow(fn: ast.FunctionDef | ast.AsyncFunctionDef, *, scope_name: str, node_index: ModuleNodeIndex, type_checking_guards: frozenset[ast.If], future_annotations: bool, issues: list[LexicalScopeIssue]) -> None:
    if not (local_vars := node_index.local_names(fn)): return
    assigned: set[str] = set(LEXICAL_SCOPE_BINDING_AUTHORITY.argument_names(fn))
    deleted: set[str] = set()
    loop_breaks: list[set[str]] = []
    def mark(names: Iterable[str]) -> None:
        assigned.update(names); deleted.difference_update(names)
    def check_read(node: ast.Name) -> None:
        if (name := node.id) not in local_vars or node_index.binder_of(node, name) is not fn: return
        if name in deleted: issues.append(LexicalScopeIssue(scope=scope_name, kind='read_after_delete', name=name, line=node.lineno))
        elif name not in assigned: issues.append(LexicalScopeIssue(scope=scope_name, kind='unbound_local', name=name, line=node.lineno))
    def walk_block(stmts: Sequence[ast.stmt]) -> None:
        for s in stmts: walk(s)
    def walk_target(target: ast.expr) -> None:
        if not isinstance(target, ast.Name): walk(target)
    def walk_loop(body: Sequence[ast.stmt], orelse: Sequence[ast.stmt], target_names: Iterable[str]=()) -> None:
        nonlocal assigned, deleted
        sa, sd = set(assigned), set(deleted)
        loop_breaks.append(set()); mark(target_names); walk_block(body)
        assigned, deleted = sa | assigned | loop_breaks.pop(), sd & deleted
        if orelse:
            walk_block(orelse)
            if _branch_always_exits(orelse): mark(LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names(body))
    def walk(node: ast.AST) -> None:
        nonlocal assigned, deleted
        match node:
            case ast.Name(ctx=ast.Load()): check_read(node)
            case ast.NamedExpr(value=val, target=tgt): walk(val); mark((tgt.id,))
            case ast.GeneratorExp(generators=[first, *_]): walk(first.iter)
            case ast.ListComp(generators=gens, elt=elt) | ast.SetComp(generators=gens, elt=elt):
                for g in gens:
                    walk(g.iter)
                    for c in g.ifs: walk(c)
                walk(elt)
            case ast.DictComp(generators=gens, key=k, value=v):
                for g in gens:
                    walk(g.iter)
                    for c in g.ifs: walk(c)
                walk(k); walk(v)
            case ast.Lambda(args=args):
                for d in (*args.defaults, *args.kw_defaults):
                    if d is not None: walk(d)
            case ast.FunctionDef() | ast.AsyncFunctionDef():
                for e in (*node.decorator_list, *(d for d in (*node.args.defaults, *node.args.kw_defaults) if d is not None)): walk(e)
                if not future_annotations:
                    for a in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs, *(x for x in (node.args.vararg, node.args.kwarg) if x is not None)):
                        if a.annotation is not None: walk(a.annotation)
                    if node.returns is not None: walk(node.returns)
                mark((node.name,))
            case ast.ClassDef():
                for e in (*node.decorator_list, *node.bases, *(kw.value for kw in node.keywords)): walk(e)
                mark((node.name,))
            case ast.Import() | ast.ImportFrom(): mark(ImportBoundNameProjection(node).names())
            case ast.TypeAlias(name=nm): mark((nm.id,))
            case ast.Global() | ast.Nonlocal(): return
            case ast.Break():
                if loop_breaks: loop_breaks[-1].update(assigned)
            case ast.Assign(targets=tgts, value=val):
                walk(val)
                for t in tgts: walk_target(t); mark(target_binding_names(t))
            case ast.AnnAssign(target=tgt, value=ast.expr() as val):
                walk(val); walk_target(tgt); mark(target_binding_names(tgt))
            case ast.AnnAssign(): return
            case ast.AugAssign(target=tgt, value=val):
                if isinstance(tgt, ast.Name): check_read(tgt)
                else: walk(tgt)
                walk(val); mark(target_binding_names(tgt))
            case ast.Delete(targets=tgts):
                for t in tgts:
                    if isinstance(t, ast.Name):
                        if t.id in local_vars: deleted.add(t.id); assigned.discard(t.id)
                    else: walk(t)
            case ast.If(test=test, body=body, orelse=orelse):
                walk(test)
                if node in type_checking_guards: return
                sa, sd = set(assigned), set(deleted)
                walk_block(body); ta, td = set(assigned), set(deleted)
                assigned, deleted = set(sa), set(sd)
                walk_block(orelse); ea, ed = set(assigned), set(deleted)
                te, ee = _branch_always_exits(body), _branch_always_exits(orelse)
                if te and not ee: assigned, deleted = ea, ed
                elif ee and not te: assigned, deleted = ta, td
                elif not te and not ee: assigned, deleted = sa | ta | ea, sd & td & ed
            case ast.For(iter=it, target=tgt, body=body, orelse=orelse) | ast.AsyncFor(iter=it, target=tgt, body=body, orelse=orelse):
                walk(it); walk_target(tgt); walk_loop(body, orelse, target_binding_names(tgt))
            case ast.While(test=test, body=body, orelse=orelse):
                walk(test); walk_loop(body, orelse)
            case ast.With(items=items, body=body) | ast.AsyncWith(items=items, body=body):
                for item in items:
                    walk(item.context_expr)
                    if item.optional_vars is not None: walk_target(item.optional_vars); mark(target_binding_names(item.optional_vars))
                walk_block(body)
            case ast.Try(body=body, handlers=handlers, orelse=orelse, finalbody=finalbody) | ast.TryStar(body=body, handlers=handlers, orelse=orelse, finalbody=finalbody):
                sa, sd = set(assigned), set(deleted)
                walk_block(body); ta, td = set(assigned), set(deleted); aa = set(ta)
                for h in handlers:
                    if h.type is not None: assigned, deleted = set(ta), set(td); walk(h.type)
                    assigned, deleted = set(ta), set(td); mark(capture_names(h)); walk_block(h.body); aa.update(assigned)
                if orelse: assigned, deleted = set(ta), set(td); walk_block(orelse); aa.update(assigned)
                assigned, deleted = sa | aa, sd
                if finalbody: walk_block(finalbody)
            case ast.Match(subject=subj, cases=cases):
                walk(subj); sa, sd = set(assigned), set(deleted); ua = set(sa)
                for c in cases:
                    assigned, deleted = set(sa), set(sd); mark(pattern_bound_names(c.pattern))
                    if c.guard is not None: walk(c.guard)
                    walk_block(c.body); ua.update(assigned)
                assigned, deleted = ua, sd
            case _:
                for child in ast.iter_child_nodes(node): walk(child)
    walk_block(fn.body)

@dataclass(frozen=True)
class _ModuleScopeContext:
    runtime_globals: frozenset[str]
    annotation_globals: frozenset[str]
    names_checked: bool
    future_annotations: bool
    type_checking_guard_sources: frozenset[str]
    @classmethod
    def of(cls, parsed: ParsedModule) -> _ModuleScopeContext:
        tree = parsed.module
        references = TypeCheckingGuardProjection.from_module(tree).references
        runtime_bound: set[str] = set()
        _collect_scope_bindings(tree.body, runtime_bound, skip_if_body=(lambda test: any((ref.matches(test) for ref in references))) if references else None)
        return cls(runtime_globals=frozenset(runtime_bound) | _BUILTIN_AND_MODULE_NAMES, annotation_globals=ScopeBindingProjection.from_nodes(tree.body, node=tree).local_names | _BUILTIN_AND_MODULE_NAMES, names_checked=not any((alias.name == '*' for node in parsed.fact(ModuleImportStatements).imports for alias in node.names)), future_annotations=_has_future_annotations(tree), type_checking_guard_sources=frozenset((reference.source for reference in references)))
    @cached_property
    def type_checking_references(self) -> tuple[TypeCheckingGuardReference, ...]: return tuple((TypeCheckingGuardReference(ast.parse(source, mode='eval').body) for source in sorted(self.type_checking_guard_sources)))
    def issues_in(self, parsed: ParsedModule) -> tuple[LexicalScopeIssue, ...]:
        tree = parsed.module
        node_index = parsed.fact(ModuleNodeIndex)
        tc_guards = _type_checking_guards(parsed, self.type_checking_references)
        skipped_node_ids = frozenset((id(descendant) for guard in tc_guards for stmt in guard.body for descendant in ast.walk(stmt)))
        issues: list[LexicalScopeIssue] = []
        if self.names_checked:
            issues.extend((LexicalScopeIssue(scope=_scope_qualname(node_index.parents, surface.reference), kind='undefined_name', name=surface.reference.id, line=surface.reference.lineno) for surface in ModuleLexicalDependencyProjection.from_module(tree).direct_external_bindings if id(surface.reference) not in skipped_node_ids if surface.reference.id not in (self.annotation_globals | frozenset((owner.name for owner in surface.owner_classes)) if _is_deferred_annotation_surface(surface, node_index.parents, future_annotations=self.future_annotations) else self.runtime_globals)))
        for _, fn in (*parsed.syntax_index.indexed_nodes_of_type(ast.FunctionDef), *parsed.syntax_index.indexed_nodes_of_type(ast.AsyncFunctionDef)):
            if id(fn) not in skipped_node_ids:
                _check_function_local_flow(fn, scope_name=_scope_qualname(node_index.parents, fn), node_index=node_index, type_checking_guards=tc_guards, future_annotations=self.future_annotations, issues=issues)
        return tuple(issues)

@dataclass(frozen=True)
class _StatementRun:
    text: str
    first_line: int
    last_line: int
    statements: tuple[ast.stmt, ...]
    @classmethod
    def all_in(cls, parsed: ParsedModule) -> Iterator[_StatementRun]:
        lines = io.StringIO(parsed.source, newline='').readlines()
        run: list[ast.stmt] = []
        run_start = run_end = 0
        for stmt in parsed.module.body:
            start = Include.start_line(stmt)
            if run and start > run_end:
                yield cls(''.join(lines[run_start - 1:run_end]), run_start, run_end, tuple(run))
                run = []
            if not run: run_start = start
            run.append(stmt)
            run_end = max(run_end, stmt.end_lineno or stmt.lineno)
        if run: yield cls(''.join(lines[run_start - 1:run_end]), run_start, run_end, tuple(run))
    def own(self, issues: Iterable[LexicalScopeIssue]) -> tuple[LexicalScopeIssue, ...]: return tuple((replace(issue, line=issue.line - self.first_line + 1) for issue in issues if self.first_line <= issue.line <= self.last_line))
_RUN_ISSUES: dict[tuple[_ModuleScopeContext, str], tuple[LexicalScopeIssue, ...]] = {}
'Issues of each statement run already analysed, by module context and run text,\noldest first; a rewrite leaves most runs unchanged, so each is analysed once.'
_RUN_ISSUES_LIMIT = 16384

@ScanCache.cached
def _lexical_scope_issues_for_source(source: str, file_path: str) -> tuple[LexicalScopeIssue, ...]:
    parsed = SourceModule.from_source_path(Path(file_path), source).parse()
    context = _ModuleScopeContext.of(parsed)
    runs = tuple(_StatementRun.all_in(parsed))
    known = {run.text: _RUN_ISSUES[context, run.text] for run in runs if (context, run.text) in _RUN_ISSUES}
    if (missed := tuple((run for run in runs if run.text not in known))):
        found = context.issues_in(ParsedModule(path=parsed.path, module_name=parsed.module_name, module=ast.Module(body=[stmt for run in missed for stmt in run.statements], type_ignores=[]), source=''))
        for run in missed: known[run.text] = _RUN_ISSUES[context, run.text] = run.own(found)
        while len(_RUN_ISSUES) > _RUN_ISSUES_LIMIT:
            del _RUN_ISSUES[next(iter(_RUN_ISSUES))]
    return tuple((replace(issue, line=issue.line + run.first_line - 1) for run in runs for issue in known[run.text]))

def _before_lexical_scope_issues(before_source: str, file_path: str) -> tuple[LexicalScopeIssue, ...]:
    if not before_source: return ()
    try: return _lexical_scope_issues_for_source(before_source, file_path)
    except SyntaxError: return ()

def validate_rewritten_lexical_scopes_batch(file_pairs: Sequence[tuple[str, str, str]]) -> None:
    after_by_path: list[tuple[str, str, tuple[LexicalScopeIssue, ...]]] = []
    any_after_issues = False
    for file_path, before_source, after_source in file_pairs:
        if (after_issues := _lexical_scope_issues_for_source(after_source, file_path)): any_after_issues = True
        after_by_path.append((file_path, before_source, after_issues))
    if not any_after_issues: return
    before_by_path: dict[str, tuple[LexicalScopeIssue, ...]] = {file_path: _before_lexical_scope_issues(before_source, file_path) for file_path, before_source, _ in after_by_path}
    retired_pool: Counter[tuple[str, str, str]] = Counter()
    for file_path, _, after_issues in after_by_path:
        before_counts = Counter((issue.identity for issue in before_by_path[file_path]))
        after_counts = Counter((issue.identity for issue in after_issues))
        for identity, before_count in before_counts.items():
            if (retired := (before_count - after_counts[identity])) > 0: retired_pool[identity] += retired
    unmatched_entries: list[tuple[str, LexicalScopeIssue]] = []
    for file_path, _, after_issues in after_by_path:
        if not after_issues: continue
        before_identities = frozenset((issue.identity for issue in before_by_path[file_path]))
        for issue in after_issues:
            if issue.identity in before_identities: continue
            if retired_pool[issue.identity] > 0:
                retired_pool[issue.identity] -= 1
                continue
            unmatched_entries.append((file_path, issue))
    if not unmatched_entries: return
    retired_undefined_names: Counter[str] = Counter()
    for (_scope, kind, name), count in retired_pool.items():
        if kind == 'undefined_name' and count > 0: retired_undefined_names[name] += count
    new_entries: list[tuple[str, LexicalScopeIssue]] = []
    for file_path, issue in unmatched_entries:
        if issue.kind == 'undefined_name' and retired_undefined_names[issue.name] > 0:
            retired_undefined_names[issue.name] -= 1
            continue
        new_entries.append((file_path, issue))
    if not new_entries: return
    raise CodemodLexicalScopeError(f"rewritten module introduces {len(new_entries)} lexical-scope error(s): {'; '.join((f'{file_path}:{issue.line} in `{issue.scope}`: {issue.kind} `{issue.name}`' for file_path, issue in new_entries[:6]))}{(f' (+{len(new_entries) - 6} more)' if len(new_entries) > 6 else '')}", issues=tuple(new_entries))

