from __future__ import annotations
import ast
from collections import defaultdict
from collections.abc import Callable, Sequence
from pathlib import Path
from nominal_refactor_advisor.ast_field_decoders import optional_values
from nominal_refactor_advisor.ast_tools import ParsedModule, ParsedModuleSet
from nominal_refactor_advisor.class_families.declarative import declare_record
from nominal_refactor_advisor.class_index import CompactClassFamilyIndex, CompactIndexedClass
from nominal_refactor_advisor.codemod_runtime import FindingRecipeEvaluation, RefactorRecipe
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.detectors._base import CompactClassRepositoryCandidateDetector, CompactClassRepositoryContext, DetectorConfig, PerModuleIssueDetector, finding_spec_template
from nominal_refactor_advisor.foreign_family import StatementBlock
from nominal_refactor_advisor.models import RefactorFinding, SilentExceptionFallbackMetrics
from nominal_refactor_advisor.needed_input import NeededInput
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.refactor_concepts import NominalBoundaryConcept
from nominal_refactor_advisor.refactors.finding_recipes import FindingEvidenceActionKeysMixin, SourceContextFindingRecipeSynthesizer, SourceDesignLeadRecipeSynthesizer
from nominal_refactor_advisor.refactors.manual_wire_codec import DeriveWireRecordOperation, _PureFromPayloadRepair, _PureFromWireRepair, _PureToWireRepair, _RedundantCoerceWireFieldRepair, _SUMMARY_SYMBOL_RE, _prove_manual_wire_codec
from nominal_refactor_advisor.refactors.silent_exception_fallback import SilentExceptionFallbackFindingRecipeSynthesizer, caught_exception_names
from nominal_refactor_advisor.refactors.subclass_lookup_family import SubclassLookupFamilyFindingRecipeSynthesizer
from nominal_refactor_advisor.restated_fact_observations import PathJoinMethod
from nominal_refactor_advisor.semantic_match import is_dataclass_class as _is_dataclass_class
from nominal_refactor_advisor.source_location import SourceLocation
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag
_FOREIGN_CODE_LANGUAGES: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...] = (
    ('HTML/CSS/JS', ('<html', '<script', '<style', 'document.queryselector', 'document.getelementbyid', 'addeventlistener(', 'innerhtml', 'window.'), ('<!doctype html',)),
    ('JavaScript', ('await import(', 'process.stdout', 'json.stringify(', 'export default', 'const ', 'function '), ()),
    ('Shell', ('#!/bin/bash', '#!/usr/bin/env bash', 'set -euo pipefail', 'set -eo pipefail'), ()),
    ('SQL', ('create table', 'alter table', 'primary key', 'foreign key'), ()),
)
_EMBEDDED_CODE_MIN_LINES = 20
_EMBEDDED_CODE_MIN_CHARS = 1500
_EXISTENCE_METHODS = frozenset({'is_file', 'exists', 'is_dir'})
_FILESYSTEM_DISCOVERY_SOURCES = frozenset({'iterdir', 'glob', 'rglob', 'parents', 'scandir', 'walk'})
_EMPTY_CONTAINER_CALLS = frozenset({'set', 'frozenset', 'list', 'tuple', 'dict'})
_DEFAULT_CONSTRUCTOR_PREFIXES = ('Default', 'Fallback')
_BROAD_EXCEPTION_NAMES = frozenset({'Exception', 'BaseException'})
_EAFP_ATTRIBUTE_COMPANIONS = frozenset({'AttributeError', 'TypeError', 'IndexError', 'KeyError', 'ValueError'})
_OPTIONAL_PATH_READ_METHODS = frozenset({'read_text', 'read_bytes'})
_TRACEBACK_CAPTURE_ATTRS = frozenset({'format_exc', 'format_exception', 'exc_info'})
_DECLARED_FAMILY_CLASS_NAME = 'DeclaredFamily'
_LOGGING_CALL_METHODS = frozenset({'debug', 'info', 'warning', 'warn', 'error', 'critical', 'exception', 'log'})
_LOGGING_RECEIVER_NAMES = frozenset({'logger', 'logging', 'log', '_logger', '_log', 'warnings'})
_WIRE_CODEC_OWNER_NAMES = frozenset({'FieldCodec', 'WireRecord', 'StrictWireRecord', 'CoercedWireRecord'})

def _string_literal_text(node: ast.AST) -> str | None:
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else (''.join(parts) if (parts := [p.value for p in node.values if isinstance(p, ast.Constant) and isinstance(p.value, str)]) else None) if isinstance(node, ast.JoinedStr) else None

def _embedded_code_language(text: str) -> tuple[str, int, int] | None:
    line_count, char_count = (text.count('\n') + 1, len(text))
    if line_count < _EMBEDDED_CODE_MIN_LINES and char_count < _EMBEDDED_CODE_MIN_CHARS: return None
    lowered = text.lower()
    return next(((label, line_count, char_count) for label, markers, strong in _FOREIGN_CODE_LANGUAGES if any((m in lowered for m in strong)) or sum((1 for m in markers if m in lowered)) >= 2), None)

def _positive_existence_call_node(node: ast.AST) -> ast.Call | None:
    match node:
        case ast.UnaryOp(op=ast.Not()): return None
        case ast.Call(func=ast.Attribute(attr=attr), args=[], keywords=[]) if attr in _EXISTENCE_METHODS: return node
        case ast.BoolOp(values=values): return next((hit for v in values if (hit := _positive_existence_call_node(v)) is not None), None)
        case _: return None

def _is_derived_child_path_expr(node: ast.AST) -> bool:
    match node:
        case ast.BinOp(op=ast.Div()): return True
        case ast.NamedExpr(value=val): return _is_derived_child_path_expr(val)
        case ast.Call(func=ast.Attribute(attr=attr) as fn, args=args) if args: return (h := PathJoinMethod.__registry__.get(attr)) is not None and h.matches(fn, len(args))
        case _: return False

def _is_derived_child_path_probe(call: ast.Call, derived_path_names: frozenset[str]=frozenset()) -> bool:
    if not isinstance(call.func, ast.Attribute): return False
    recv = call.func.value
    return _is_derived_child_path_expr(recv) or (isinstance(recv, ast.Name) and recv.id in derived_path_names)

def _is_explicit_optional_path_read(existence_call: ast.Call, ifexp: ast.IfExp) -> bool:
    if not (isinstance(ifexp.orelse, ast.Constant) and ifexp.orelse.value is None and isinstance(existence_call.func, ast.Attribute)): return False
    tested_source = ast.unparse(existence_call.func.value)
    current: ast.expr = ifexp.body
    while isinstance(current, ast.Call):
        if not isinstance(current.func, ast.Attribute): return False
        if current.func.attr in _OPTIONAL_PATH_READ_METHODS and ast.unparse(current.func.value) == tested_source: return True
        current = current.func.value
    return False

def _is_empty_or_sentinel_fallback(expr: ast.expr) -> bool:
    return (isinstance(expr, ast.Constant) and expr.value in (None, '', False, 0)) or (isinstance(expr, (ast.Tuple, ast.List, ast.Set)) and not expr.elts) or (isinstance(expr, ast.Dict) and not expr.keys) or (isinstance(expr, ast.Call) and isinstance(expr.func, ast.Name) and expr.func.id in _EMPTY_CONTAINER_CALLS and not expr.args and not expr.keywords)

def _default_fallback_constructor_name(expr: ast.expr) -> str | None:
    current: ast.expr = expr
    while isinstance(current, ast.Call):
        if isinstance((func := current.func), ast.Name) and func.id.startswith(_DEFAULT_CONSTRUCTOR_PREFIXES): return func.id
        if isinstance(func, ast.Attribute):
            if func.attr.startswith(_DEFAULT_CONSTRUCTOR_PREFIXES): return func.attr
            current = func.value
            continue
        break
    return None

def _is_silent_fallback_statement(statement: ast.stmt, caught_name: str | None) -> bool:
    if isinstance(statement, (ast.Pass, ast.Continue)): return True
    if isinstance(statement, ast.Return): return True if (v := statement.value) is None else v.id != caught_name if isinstance(v, ast.Name) else isinstance(v, ast.Constant) or _is_empty_or_sentinel_fallback(v)
    if isinstance(statement, ast.Assign): return (v := statement.value).id != caught_name if isinstance(v, ast.Name) else isinstance(v, ast.Constant) or _is_empty_or_sentinel_fallback(v)
    return False

def _always_raises(statements: list[ast.stmt]) -> bool:
    return any((isinstance(s, ast.Raise) or (isinstance(s, ast.If) and s.orelse and _always_raises(s.body) and _always_raises(s.orelse)) or (isinstance(s, ast.Try) and (_always_raises(s.finalbody) or (_always_raises(s.body) and all((_always_raises(h.body) for h in s.handlers))))) for s in statements))

def _expr_references_any_name(expr: ast.expr, names: frozenset[str]) -> bool: return any((isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id in names for n in ast.walk(expr)))

def _call_func_kind(func: ast.AST) -> tuple[bool, bool]:
    if isinstance(func, ast.Name): return (func.id == 'print', False)
    if isinstance(func, ast.Attribute):
        is_exc = func.attr == 'exception'
        if func.attr not in _LOGGING_CALL_METHODS: return (False, is_exc)
        val = func.value
        return ((isinstance(val, ast.Name) and val.id in _LOGGING_RECEIVER_NAMES) or ast.unparse(val).startswith('logging.getLogger(') or (isinstance(val, ast.Attribute) and ast.unparse(val).rsplit('.', 1)[-1] in _LOGGING_RECEIVER_NAMES), is_exc)
    return (False, False)

def _call_passes_any_name(call: ast.Call, names: frozenset[str]) -> bool: return any((_expr_references_any_name(a, names) for a in call.args)) or any((_expr_references_any_name(kw.value, names) for kw in call.keywords))

def _is_exception_boundary(handler: ast.ExceptHandler) -> bool:
    if not (caught_name := handler.name) or not handler.body: return False
    last = handler.body[-1]
    is_return, returned = (True, last.value) if isinstance(last, ast.Return) else (False, None)
    prefix = handler.body[:-1]
    carried: set[str] = {caught_name}
    calls: list[ast.Call] = []
    def _visit(node: ast.AST) -> None:
        match node:
            case ast.Assign(targets=[ast.Name(id=tid)], value=val) if _expr_references_any_name(val, frozenset(carried)): carried.add(tid)
            case ast.AnnAssign(target=ast.Name(id=tid)):
                for av in optional_values(node):
                    if _expr_references_any_name(av, frozenset(carried)): carried.add(tid)
            case ast.Expr(value=v) | ast.Await(value=v): _visit(v)
            case ast.Call(): calls.append(node)
            case ast.If(body=b, orelse=o) | ast.For(body=b, orelse=o) | ast.While(body=b, orelse=o) | ast.Try(body=b, orelse=o):
                for s in (*b, *o): _visit(s)
            case ast.With(body=b) | ast.AsyncWith(body=b):
                for s in b: _visit(s)
    for stmt in prefix: _visit(stmt)
    fc = frozenset(carried)
    if any((not _call_func_kind(c.func)[0] and _call_passes_any_name(c, fc) for c in calls)): return True
    if not is_return or returned is None: return False
    if (rendered := ast.unparse(returned)).isdigit() and int(rendered) > 0: return bool(prefix) and any((_call_passes_any_name(c, fc) or _call_func_kind(c.func)[1] for c in calls))
    return not _is_empty_or_sentinel_fallback(returned) and _expr_references_any_name(returned, fc)

def _is_broad_swallow_body(handler: ast.ExceptHandler) -> bool:
    if not handler.body or _always_raises(handler.body) or any((isinstance(n, ast.Attribute) and n.attr in _TRACEBACK_CAPTURE_ATTRS for n in ast.walk(handler))) or _is_exception_boundary(handler): return False
    return (_is_silent_fallback_statement(handler.body[0], handler.name) or isinstance(handler.body[0], ast.Return)) if len(handler.body) == 1 else isinstance(handler.body[-1], (ast.Return, ast.Continue, ast.Pass))

def _silent_exception_description(handler: ast.ExceptHandler) -> str | None:
    if not (names := caught_exception_names(handler)): return None
    name_set = set(names)
    if 'bare except' in name_set or bool(name_set & _BROAD_EXCEPTION_NAMES):
        if not _is_broad_swallow_body(handler): return None
        rendered = ast.unparse(handler.body[-1])
        prefix = f'{len(handler.body)}-stmt ' if len(handler.body) > 1 else ''
        return f"broad {prefix}`except ({', '.join(names)}): {'... ' if prefix else ''}{rendered}`"
    if len(handler.body) == 1 and _is_silent_fallback_statement(handler.body[0], handler.name) and 'AttributeError' in name_set and name_set <= _EAFP_ATTRIBUTE_COMPANIONS:
        return f"EAFP `except ({', '.join(names)}): {ast.unparse(handler.body[0])}`"
    return None

class EmbeddedCodeLiteralDetector(PerModuleIssueDetector, SourceDesignLeadRecipeSynthesizer):
    source_change_reason = 'extract this embedded foreign code literal into an owned source asset file and loader'
    finding_spec = finding_spec_template(PatternId.EMBEDDED_CODE_LITERAL, 'Embedded foreign code literal belongs in an owned source file (BOUND-5)', 'Non-Python code inside a large Python string literal is invisible to linters, syntax checkers, and static analysis, and duplicates Python domain labels/contracts by hand.', 'a checked asset file (`.html`, `.mjs`, `.sh`, `.sql`) loaded from package data', 'non-docstring multiline string literal with >= 20 lines or >= 1500 characters containing foreign code markers', (CapabilityTag.PROVENANCE,), (ObservationTag.SEMANTIC_STRING_LITERAL,))
    def _findings_for_module(self, module: ParsedModule, config: DetectorConfig) -> list[RefactorFinding]:
        index = module.syntax_index
        docstrings = frozenset((id(first.value) for node in ast.walk(module.module) for first in (s for b in StatementBlock.within((node,)) for s in b.body[:1]) if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str)))
        joined_child_ids = {id(part) for _ni, joined in index.indexed_nodes_of_type(ast.JoinedStr) for part in joined.values}
        findings: list[RefactorFinding] = []
        for ni, node in sorted((*index.indexed_nodes_of_type(ast.Constant), *index.indexed_nodes_of_type(ast.JoinedStr))):
            if id(node) in docstrings or id(node) in joined_child_ids or (text := _string_literal_text(node)) is None or (det := _embedded_code_language(text)) is None: continue
            symbol = index.lexical_symbol(ni)
            findings.append(self.build_finding(f'`{symbol}` embeds {det[1]} lines ({det[2]:,} chars) of {det[0]} code in a Python string literal (BOUND-5); move it to an owned source asset.', (SourceLocation(module.file_path, node.lineno, symbol),)))
        return findings

class SilentMissingPathFallbackDetector(PerModuleIssueDetector, SourceDesignLeadRecipeSynthesizer):
    source_change_reason = 'choose the missing-path contract in source (fail loud or declare an explicit optional boundary)'
    finding_spec = finding_spec_template(PatternId.SILENT_MISSING_PATH_FALLBACK, 'Path existence guard silently drops missing inputs or falls back to a default', 'Filtering a declared path list by `.is_file()`/`.exists()`/`.is_dir()`, or returning an empty container / `Default*` fallback when a path is absent, hides missing artifacts and typos behind exit code 0.', 'fail-loud path validation at the boundary, raising `FileNotFoundError` when a declared input is absent', 'comprehension filtering a non-discovery iterable by a positive existence check, or ternary/`or` falling back to empty/`Default*`', (CapabilityTag.FAIL_LOUD_CONTRACTS,), (ObservationTag.BRANCH_DISPATCH,))
    def _findings_for_module(self, module: ParsedModule, config: DetectorConfig) -> list[RefactorFinding]:
        if not any((m in module.source for m in _EXISTENCE_METHODS)): return []
        index = module.syntax_index
        findings: list[RefactorFinding] = []
        for ni, node in sorted((*index.indexed_nodes_of_type(ast.ListComp), *index.indexed_nodes_of_type(ast.SetComp), *index.indexed_nodes_of_type(ast.GeneratorExp))):
            derived_path_names: set[str] = set()
            for gen in node.generators:
                if isinstance(gen.target, ast.Name):
                    if isinstance(gen.iter, (ast.Tuple, ast.List)) and gen.iter.elts and all((_is_derived_child_path_expr(e) for e in gen.iter.elts)): derived_path_names.add(gen.target.id)
                    else: derived_path_names.discard(gen.target.id)
                if any(((isinstance(n, ast.Attribute) and n.attr in _FILESYSTEM_DISCOVERY_SOURCES) or (isinstance(n, ast.Name) and n.id in {'os', 'glob'}) for n in ast.walk(gen.iter))): continue
                frozen_derived = frozenset(derived_path_names)
                if (ec := next((hit for cond in gen.ifs if (hit := _positive_existence_call_node(cond)) is not None and not _is_derived_child_path_probe(hit, frozen_derived)), None)) is not None:
                    symbol = index.lexical_symbol(ni)
                    findings.append(self.build_finding(f'`{symbol}` filters a path collection with `{ast.unparse(ec)}`, silently dropping missing inputs instead of failing loud.', (SourceLocation(module.file_path, node.lineno, symbol),)))
                    break
        for ni, ifexp in index.indexed_nodes_of_type(ast.IfExp):
            if (ec := _positive_existence_call_node(ifexp.test)) is None: continue
            existence, symbol = (ast.unparse(ec), index.lexical_symbol(ni))
            if (ctor := _default_fallback_constructor_name(ifexp.orelse)) is not None: findings.append(self.build_finding(f'`{symbol}` guards `{existence}` with silent fallback to `{ctor}`, masking a missing input path.', (SourceLocation(module.file_path, ifexp.lineno, symbol),)))
            elif isinstance(ifexp.body, ast.Call) and _is_empty_or_sentinel_fallback(ifexp.orelse) and not _is_explicit_optional_path_read(ec, ifexp): findings.append(self.build_finding(f'`{symbol}` wraps a call in `if {existence} else {ast.unparse(ifexp.orelse)}`, silently swallowing missing input.', (SourceLocation(module.file_path, ifexp.lineno, symbol),)))
        for ni, boolop in index.indexed_nodes_of_type(ast.BoolOp):
            if isinstance(boolop.op, ast.Or) and len(boolop.values) >= 2 and (ctor := _default_fallback_constructor_name(boolop.values[-1])) is not None:
                symbol = index.lexical_symbol(ni)
                findings.append(self.build_finding(f'`{symbol}` falls back via `or` to `{ctor}`, silently substituting default data when the requested input is empty.', (SourceLocation(module.file_path, boolop.lineno, symbol),)))
        return findings

class SilentExceptionFallbackDetector(SilentExceptionFallbackFindingRecipeSynthesizer, PerModuleIssueDetector):
    finding_spec = finding_spec_template(PatternId.SILENT_EXCEPTION_FALLBACK, 'Exception handler silently swallows attribute or runtime errors into a default', 'Catching `AttributeError` to return/assign a default is `getattr(..., default)` (BOUND-7) in an EAFP disguise, and broad `except Exception` silent returns mask real bugs behind degraded defaults.', 'a declared nominal contract on the receiver or fail-loud error propagation', 'single-statement silent `except` handler catching `AttributeError` (non-I/O) or broad `Exception`/`BaseException`/bare `except`', (CapabilityTag.FAIL_LOUD_CONTRACTS,), (ObservationTag.ATTRIBUTE_PROBE,))
    def _findings_for_module(self, module: ParsedModule, config: DetectorConfig) -> list[RefactorFinding]:
        if 'except' not in module.source: return []
        index = module.syntax_index
        return [self.build_finding(f'`{(sym := index.lexical_symbol(ni))}` silently swallows failures via {desc}; declare the capability or let the error fail loud.', (SourceLocation(module.file_path, handler.lineno, sym),), metrics=SilentExceptionFallbackMetrics(handler_signature=desc)) for ni, handler in index.indexed_nodes_of_type(ast.ExceptHandler) if (desc := _silent_exception_description(handler)) is not None]

ClonedDeclaredFamilyCandidate = declare_record('ClonedDeclaredFamilyCandidate', [('family_name', 'str'), ('roots', 'tuple[CompactIndexedClass, ...]')], namespace={'evidence': property(lambda self: tuple((SourceLocation(r.file_path, r.line, r.qualname) for r in self.roots)))})

class ClonedDeclaredFamilyDetector(CompactClassRepositoryCandidateDetector[ClonedDeclaredFamilyCandidate], SourceDesignLeadRecipeSynthesizer):
    source_change_reason = 'consolidate the parallel `DeclaredFamily` roots onto one authoritative declaration and import it from every consumer module'
    finding_spec = finding_spec_template(PatternId.CLONED_DECLARED_FAMILY, 'Parallel DeclaredFamily roots with the same name split one family across modules', 'Declaring a second `DeclaredFamily` root with the same name in another module creates a drifting copy of its members and metadata (MEMB-1 / TIME-1). Import the owning family instead.', 'one `DeclaredFamily` root imported by every consumer module', 'two or more unrelated classes directly inheriting `DeclaredFamily` with the same class name', (CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.ENUMERATION), (ObservationTag.CLASS_FAMILY,))
    supports_focused_report_scope = True
    def _candidates_for_class_index(self, index: CompactClassFamilyIndex, *, in_scope_paths: frozenset[str] | None=None) -> tuple[ClonedDeclaredFamilyCandidate, ...]:
        roots_by_name: dict[str, list[CompactIndexedClass]] = defaultdict(list)
        for indexed in index.classes_by_symbol.values():
            if any((base.rsplit('.', 1)[-1] == _DECLARED_FAMILY_CLASS_NAME for base in indexed.declared_base_names)): roots_by_name[indexed.simple_name].append(indexed)
        return tuple((ClonedDeclaredFamilyCandidate(family_name=fn, roots=ind) for fn, grp in sorted(roots_by_name.items()) if len(grp) >= 2 and (in_scope_paths is None or any((r.file_path in in_scope_paths for r in grp))) and len((ind := tuple(sorted((r for r in grp if not any((o.symbol in index.ancestor_symbols(r.symbol) for o in grp if o.symbol != r.symbol))), key=lambda r: (r.file_path, r.line))))) >= 2))
    def detect_focused_report_scope(self, modules: ParsedModuleSet, config: DetectorConfig, includes_path: Callable[[Path], bool]) -> list[RefactorFinding]:
        return [] if not (in_scope_paths := frozenset((m.file_path for m in modules if includes_path(m.path)))) else [self._finding_for_candidate(c) for c in self._candidates_for_class_index(CompactClassFamilyIndex.from_modules(modules.modules), in_scope_paths=in_scope_paths)]
    def _candidates_from_compact_context(self, context: CompactClassRepositoryContext, config: DetectorConfig) -> tuple[ClonedDeclaredFamilyCandidate, ...]: return self._candidates_for_class_index(context.class_index)
    def _finding_for_candidate(self, candidate: ClonedDeclaredFamilyCandidate) -> RefactorFinding:
        return self.build_finding(f"`{candidate.family_name}` is declared as {len(candidate.roots)} independent `DeclaredFamily` roots ({', '.join((f'`{r.symbol}` ({r.file_path}:{r.line})' for r in candidate.roots))}): consolidate onto one owning declaration.", candidate.evidence)

def _has_classmethod_decorator(func: ast.FunctionDef) -> bool: return any((isinstance(d, ast.Name) and d.id == 'classmethod' for d in func.decorator_list))

def _method_scans_subclasses_by_key(func: ast.FunctionDef) -> str | None:
    if not _has_classmethod_decorator(func) or len(func.args.args) < 2: return None
    param_names = {a.arg for a in (*func.args.args[1:], *func.args.kwonlyargs)}
    if not any((isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == '__subclasses__' and not n.args for n in ast.walk(func))): return None
    for node in ast.walk(func):
        match node:
            case ast.Compare(left=ast.Attribute(value=ast.Name(id=mv), attr=attr), ops=[ast.Eq() | ast.Is()], comparators=[ast.Name(id=rhs)]) if rhs in param_names and mv not in param_names and not attr.startswith('__'): return attr
            case ast.Compare(left=ast.Name(id=lhs), ops=[ast.Eq() | ast.Is()], comparators=[ast.Attribute(value=ast.Name(id=mv), attr=attr)]) if lhs in param_names and mv not in param_names and not attr.startswith('__'): return attr
    return None

class SubclassLookupFamilyDetector(SubclassLookupFamilyFindingRecipeSynthesizer, PerModuleIssueDetector):
    finding_spec = finding_spec_template(PatternId.SUBCLASS_LOOKUP_FAMILY, 'Class scans __subclasses__() by key instead of inheriting DeclaredFamily (MEMB-1 / MEMB-4)', 'Iterating `cls.__subclasses__()` to match a key attribute reinvents `DeclaredFamily` by hand, misses transitive subclasses, and skips collision checks.', 'a `DeclaredFamily` base using `member_named(...)`', 'non-`DeclaredFamily` class with a `@classmethod` calling `__subclasses__()` and comparing a subclass attribute against a lookup parameter', (CapabilityTag.CLASS_LEVEL_REGISTRATION, CapabilityTag.NOMINAL_IDENTITY), (ObservationTag.MANUAL_REGISTRATION,))
    def _findings_for_module(self, module: ParsedModule, config: DetectorConfig) -> list[RefactorFinding]:
        if any((tok not in module.source for tok in ('class ', '__subclasses__', 'classmethod'))): return []
        findings: list[RefactorFinding] = []
        for _ni, cn in module.syntax_index.indexed_nodes_of_type(ast.ClassDef):
            if cn.name != _DECLARED_FAMILY_CLASS_NAME and _DECLARED_FAMILY_CLASS_NAME not in {ast.unparse(b).rsplit('.', 1)[-1] for b in cn.bases}:
                for item in cn.body:
                    if isinstance(item, ast.FunctionDef) and (key_attr := _method_scans_subclasses_by_key(item)) is not None:
                        sym = f'{cn.name}.{item.name}'
                        findings.append(self.build_finding(f'`{sym}` scans `cls.__subclasses__()` comparing `.{key_attr}` by hand instead of inheriting `DeclaredFamily` (MEMB-1 / MEMB-4).', (SourceLocation(module.file_path, cn.lineno, cn.name), SourceLocation(module.file_path, item.lineno, sym))))
        return findings

def _describe_manual_wire_method(item: ast.FunctionDef, symbol: str, declared_fields: frozenset[str]) -> str | None:
    if item.name == _PureToWireRepair.method_name:
        calls_fields = any((isinstance(n, ast.Call) and ((isinstance(n.func, ast.Name) and n.func.id == 'fields') or (isinstance(n.func, ast.Attribute) and n.func.attr == 'fields')) for n in ast.walk(item)))
        if calls_fields and any((isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == 'isinstance' for n in ast.walk(item))): return f'`{symbol}` loops `dataclasses.fields(self)` with `isinstance` chains to serialize wire fields by hand (IMPL-3 / BOUND-2); derive from `WireRecord` / `FieldCodec`.'
    elif item.name == _RedundantCoerceWireFieldRepair.method_name:
        switched = sorted({fn for n in ast.walk(item) if isinstance(n, ast.Compare) for c in n.comparators for fn in ((c.value,) if isinstance(c, ast.Constant) and isinstance(c.value, str) else tuple((e.value for e in c.elts if isinstance(e, ast.Constant) and isinstance(e.value, str))) if isinstance(c, (ast.Tuple, ast.Set, ast.List)) else ()) if not declared_fields or fn in declared_fields})
        if switched: return f"`{symbol}` dispatches on field name strings ({', '.join((repr(f) for f in switched))}) instead of letting each field's declared type own its wire form (IMPL-1 / TIME-9)."
    elif item.name in (_PureFromPayloadRepair.method_name, _PureFromWireRepair.method_name) and _has_classmethod_decorator(item) and len(declared_fields) >= 3:
        read_keys = {k for n in ast.walk(item) for k in ((n.slice.value,) if isinstance(n, ast.Subscript) and isinstance(n.slice, ast.Constant) and isinstance(n.slice.value, str) else (n.args[0].value,) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == 'get' and n.args and isinstance(n.args[0], ast.Constant) and isinstance(n.args[0].value, str) else ())}
        if len((matched := sorted(read_keys & declared_fields))) >= 3: return f"`{symbol}` manually unpacks {len(matched)} declared dataclass fields ({', '.join((repr(k) for k in matched[:6]))}) from a raw mapping (BOUND-2 / MEMB-5); derive decoding via `FieldCodec` / `WireRecord`."
    return None

class ManualWireCodecDetector(FindingEvidenceActionKeysMixin, SourceContextFindingRecipeSynthesizer, NominalBoundaryConcept, PerModuleIssueDetector):
    finding_spec = finding_spec_template(PatternId.MANUAL_WIRE_CODEC, 'Dataclass hand-rolls wire codec instead of deriving from WireRecord / FieldCodec (BOUND-2 / IMPL-3)', 'Looping `dataclasses.fields(self)` with `isinstance` chains in `to_wire`, switching on field names in `_coerce_wire_field`, or manually unpacking >=3 declared field keys in `from_payload`/`from_wire` restates the dataclass schema by hand.', 'a `WireRecord` / `FieldCodec` dataclass whose fields derive wire encoding and decoding once', 'dataclass defining manual `to_wire` (`fields` + `isinstance`), field-name switch in `_coerce_wire_field`, or `from_payload`/`from_wire` unpacking >=3 declared fields', (CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.PROVENANCE), (ObservationTag.BRANCH_DISPATCH,))
    def _findings_for_module(self, module: ParsedModule, config: DetectorConfig) -> list[RefactorFinding]:
        if any((tok not in module.source for tok in ('class ', 'dataclass'))): return []
        findings: list[RefactorFinding] = []
        for _ni, cn in module.syntax_index.indexed_nodes_of_type(ast.ClassDef):
            if cn.name in _WIRE_CODEC_OWNER_NAMES or not _is_dataclass_class(cn): continue
            declared_fields = frozenset((s.target.id for s in cn.body if isinstance(s, ast.AnnAssign) and isinstance(s.target, ast.Name)))
            for item in cn.body:
                if isinstance(item, ast.FunctionDef) and (msg := _describe_manual_wire_method(item, (sym := f'{cn.name}.{item.name}'), declared_fields)) is not None:
                    findings.append(self.build_finding(msg, (SourceLocation(module.file_path, item.lineno, sym),)))
        return findings
    requires_evidence = True
    def synthesize_recipe_for_finding(self, finding: RefactorFinding, context: CodemodSelectorContext) -> FindingRecipeEvaluation:
        if (m := _SUMMARY_SYMBOL_RE.match(finding.summary)) is None: return self.rejected_evaluation('could not extract class and method name from manual_wire_codec summary', (NeededInput.PROOF,))
        snapshot = context.execution_snapshot()
        target = SourceRewriteTarget.from_evidence(snapshot.source_index, finding.evidence[0])
        proof = _prove_manual_wire_codec(snapshot, target, m.group(2))
        op = DeriveWireRecordOperation(target=target, method_name=m.group(2))
        return self.executable_evaluation(RefactorRecipe(recipe_id=f'{finding.stable_id}-{op.operation_key()}', reason=proof.rationale()).with_proved_operation(op, snapshot))
__all__ = ('ClonedDeclaredFamilyCandidate', 'ClonedDeclaredFamilyDetector', 'EmbeddedCodeLiteralDetector', 'ManualWireCodecDetector', 'SilentExceptionFallbackDetector', 'SilentMissingPathFallbackDetector', 'SubclassLookupFamilyDetector')
