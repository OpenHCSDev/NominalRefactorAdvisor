from __future__ import annotations
import ast
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from nominal_refactor_advisor.ast_field_decoders import declared_annotations
from nominal_refactor_advisor.ast_projection import CallKeywords, ExpressionReference, StatementValues, visit_children
from nominal_refactor_advisor.ast_tools import CollectedFamily, ParsedModule, ParsedModuleSet, SourceModule, collect_family_items, is_docstring_statement, walk_function_body_nodes
from nominal_refactor_advisor.builtin_calls import BuiltinCallName
from nominal_refactor_advisor.class_families.declarative import declare_member, declare_record
from nominal_refactor_advisor.codemod_runtime import FindingRecipeEvaluation, FindingRecipeEvaluator
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.detectors._base import CompactModuleProjectionDetectorMixin, DetectorConfig, SemanticMirrorIssueDetector, high_confidence_spec
from nominal_refactor_advisor.lexical_bindings import ImportBoundNameProjection
from nominal_refactor_advisor.models import EnvironmentBooleanDriftMetrics, EnvironmentReadKind, FixedKeyEnvironmentAuthorityWrapperMetrics, LocalEnvironmentBooleanParserMetrics, RefactorFinding
from nominal_refactor_advisor.name_algebra import CLASS_NAME_ALGEBRA
from nominal_refactor_advisor.native_syntax import NativePythonSyntaxIndex
from nominal_refactor_advisor.needed_input import NeededInput
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.refactors.finding_recipes import PrimaryEvidenceActionKeysMixin
from nominal_refactor_advisor.semantic_match import single_item
from nominal_refactor_advisor.source_location import SourceLocation
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag
from nominal_refactor_advisor.value_expression import CompactValueExpression
_BOOLEAN_TOKEN_VOCABULARY = frozenset(('', '0', '1', 'disable', 'disabled', 'enable', 'enabled', 'f', 'false', 'n', 'no', 'none', 'off', 'on', 't', 'true', 'y', 'yes'))
_ENVIRONMENT_KEY_PARAMETER_TOKENS = frozenset(('env', 'environment', 'flag', 'key', 'name', 'variable'))
_DECLARED_AUTHORITY_TOKENS = frozenset(('authority', 'contract', 'declared', 'decision', 'policy', 'resolver'))
_DECLARED_AUTHORITY_CALL_TOKENS = frozenset(('declared', 'decision'))
_ENVIRONMENT_BOOLEAN_TOKENS = frozenset(('boolean', 'decision', 'enabled', 'flag'))
_INSTANCE_PARAMETER_NAMES = frozenset(('cls', 'self'))
_VALUE_NORMALIZERS: dict[str, Callable[[str], str]] = {'casefold': str.casefold, 'lower': str.lower, 'strip': str.strip, 'upper': str.upper}
FunctionNode = ast.FunctionDef | ast.AsyncFunctionDef
_ImportAliases = tuple[frozenset[str], dict[str, frozenset[str]]]

def _import_aliases_from_module(module: ast.Module) -> _ImportAliases:
    os_modules: set[str] = set()
    imported_members: dict[str, set[str]] = {}
    for statement in module.body:
        if isinstance(statement, ast.Import): os_modules.update((ImportBoundNameProjection(statement).alias_bound_name(alias) for alias in statement.names if alias.name == 'os'))
        elif isinstance(statement, ast.ImportFrom) and statement.module == 'os':
            for alias in statement.names: imported_members.setdefault(alias.name, set()).add(ImportBoundNameProjection(statement).alias_bound_name(alias))
    return (frozenset(os_modules), {k: frozenset(v) for k, v in imported_members.items()})

def _aliases_read_names(aliases: _ImportAliases) -> frozenset[str]:
    return aliases[0] | frozenset((name for read_kind in EnvironmentReadKind for name in aliases[1].get(read_kind.os_member_name, frozenset())))

def _assignment_nodes(nodes: Iterable[ast.AST]) -> tuple[ast.Assign | ast.AnnAssign, ...]:
    return tuple((node for node, _supplied in StatementValues.keyed(((node, node) for node in nodes if isinstance(node, (ast.Assign, ast.AnnAssign)))).supplied))

def _assignment_target_names(node: ast.Assign | ast.AnnAssign) -> tuple[str, ...]:
    return tuple((t.id for t in ((node.target,) if isinstance(node, ast.AnnAssign) else tuple(node.targets)) if isinstance(t, ast.Name)))

@dataclass(frozen=True)
class _FunctionScope:
    module: ParsedModule
    node: FunctionNode
    class_node: ast.ClassDef | None = None
    class_method_count: int = 0
    @property
    def symbol(self) -> str: return f'{self.class_node.name}.{self.node.name}' if self.class_node is not None else self.node.name
    @property
    def authority_selectors(self) -> tuple[str, ...]: return (self.node.name, f'{self.class_node.name}.{self.node.name}') if self.class_node is not None else (self.node.name,)
    @property
    def returns_bool(self) -> bool: return any((ExpressionReference.decoded(annotation).terminal_name == 'bool' for annotation in declared_annotations(self.node)))
    def scope_assignment_nodes(self) -> tuple[ast.Assign | ast.AnnAssign, ...]:
        return (*_assignment_nodes(self.module.module.body), *(_assignment_nodes(self.class_node.body) if self.class_node is not None else ()), *_assignment_nodes(self.nodes))
    @property
    def parameter_names(self) -> frozenset[str]:
        a = self.node.args
        return frozenset((arg.arg for arg in (*a.posonlyargs, *a.args, *a.kwonlyargs)))
    @cached_property
    def nodes(self) -> tuple[ast.AST, ...]: return walk_function_body_nodes(self.node.body)

def _function_scopes(module: ParsedModule) -> tuple[_FunctionScope, ...]:
    class_stack: list[ast.ClassDef] = []
    scopes: list[_FunctionScope] = []
    def _visit(node: ast.AST) -> None:
        match node:
            case ast.ClassDef():
                class_stack.append(node)
                for stmt in node.body: _visit(stmt)
                class_stack.pop()
            case ast.FunctionDef() | ast.AsyncFunctionDef():
                if class_stack:
                    cls_node = class_stack[-1]
                    scopes.append(_FunctionScope(module, node, cls_node, sum((isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef)) for s in cls_node.body))))
                else: scopes.append(_FunctionScope(module, node))
            case _: visit_children(node, _visit)
    _visit(module.module)
    return tuple(scopes)

@dataclass(frozen=True)
class _LiteralResolver:
    values_by_name: dict[str, ast.AST]
    @classmethod
    def for_scope(cls, scope: _FunctionScope) -> _LiteralResolver:
        return cls({name: value for assignment in scope.scope_assignment_nodes() if (value := assignment.value) is not None for name in _assignment_target_names(assignment)})
    def string(self, node: ast.AST, seen: frozenset[str] = frozenset()) -> str | None:
        if isinstance(node, ast.Constant) and isinstance(node.value, str): return node.value
        name = ExpressionReference.decoded(node).terminal_name
        return None if name is None or name in seen or name not in self.values_by_name else self.string(self.values_by_name[name], seen | {name})
    def boolean_tokens(self, node: ast.AST, seen: frozenset[str] = frozenset()) -> tuple[str, ...] | None:
        elements: Sequence[ast.AST] | None = node.elts if isinstance(node, (ast.List, ast.Set, ast.Tuple)) else None
        if isinstance(node, ast.Call) and ExpressionReference.decoded(node.func).terminal_name in BuiltinCallName.collection_factory_names() and len(node.args) == 1 and not node.keywords:
            return self.boolean_tokens(node.args[0], seen)
        if elements is not None:
            values = tuple((self.string(element, seen) for element in elements))
            if any((v is None for v in values)): return None
            raw_values = tuple(dict.fromkeys((str(v) for v in values)))
            return raw_values if len((normalized := tuple((v.strip().lower() for v in raw_values)))) >= 2 and all((v in _BOOLEAN_TOKEN_VOCABULARY for v in normalized)) else None
        name = ExpressionReference.decoded(node).terminal_name
        return None if name is None or name in seen or name not in self.values_by_name else self.boolean_tokens(self.values_by_name[name], seen | {name})

_EnvironmentRead = declare_record('_EnvironmentRead', [('line', 'int'), ('column', 'int'), ('kind', 'EnvironmentReadKind'), ('key', 'str'), ('missing_mode', 'str'), ('missing_literal', 'str | None', None)])

def _recognize_environment_read(node: ast.AST, aliases: _ImportAliases, resolver: _LiteralResolver) -> _EnvironmentRead | None:
    os_modules, imported_members = aliases
    kind: EnvironmentReadKind | None = None
    key_node: ast.AST | None = None
    default_node: ast.AST | None = None
    missing_mode = 'implicit None'
    if isinstance(node, ast.Call):
        chain = ExpressionReference.decoded(node.func).attribute_chain
        if (chain is not None and len(chain) == 2 and chain[0] in os_modules and chain[1] == EnvironmentReadKind.GETENV.os_member_name) or (isinstance(node.func, ast.Name) and node.func.id in imported_members.get(EnvironmentReadKind.GETENV.os_member_name, frozenset())):
            kind = EnvironmentReadKind.GETENV
        elif chain is not None and chain[-1] == EnvironmentReadKind.ENVIRON_GET.method_name:
            owner = chain[:-1]
            if (len(owner) == 2 and owner[0] in os_modules and owner[1] == EnvironmentReadKind.ENVIRON_GET.os_member_name) or (len(owner) == 1 and owner[0] in imported_members.get(EnvironmentReadKind.ENVIRON_GET.os_member_name, frozenset())):
                kind = EnvironmentReadKind.ENVIRON_GET
        if kind is None: return None
        kw = dict(CallKeywords.of(node.keywords).by_name)
        if (key_node := (node.args[0] if node.args else kw.get('key'))) is None: return None
        default_node = node.args[1] if len(node.args) >= 2 else kw.get('default')
        missing_mode = 'unresolved' if default_node is not None else 'implicit None'
    elif isinstance(node, ast.Subscript):
        chain = ExpressionReference.decoded(node.value).attribute_chain
        if chain is None or not ((len(chain) == 2 and chain[0] in os_modules and chain[1] == EnvironmentReadKind.ENVIRON_SUBSCRIPT.os_member_name) or (len(chain) == 1 and chain[0] in imported_members.get(EnvironmentReadKind.ENVIRON_SUBSCRIPT.os_member_name, frozenset()))):
            return None
        kind, key_node, missing_mode = (EnvironmentReadKind.ENVIRON_SUBSCRIPT, node.slice, 'raises')
    else: return None
    key_literal = resolver.string(key_node)
    key = key_literal if key_literal is not None else ast.unparse(key_node)
    missing_literal = None if default_node is None else resolver.string(default_node)
    if missing_literal is not None: missing_mode = 'literal'
    return _EnvironmentRead(node.lineno, node.col_offset, kind, key, missing_mode, missing_literal)

def _reads_in_expression(aliases: _ImportAliases, resolver: _LiteralResolver, node: ast.AST) -> tuple[_EnvironmentRead, ...]:
    return tuple({(r.line, r.column, r.kind): r for d in ast.walk(node) if (r := _recognize_environment_read(d, aliases, resolver)) is not None}.values())

def _with_expression_fallback(aliases: _ImportAliases, resolver: _LiteralResolver, read: _EnvironmentRead, node: ast.AST, lineage: dict[str, _EnvironmentRead]) -> _EnvironmentRead:
    if read.missing_mode not in {'implicit None', 'literal'} or (read.missing_mode == 'literal' and read.missing_literal not in {None, ''}): return read
    read_id = (read.line, read.column, read.kind)
    for d in ast.walk(node):
        if not isinstance(d, ast.BoolOp) or not isinstance(d.op, ast.Or): continue
        src_val, *fallbacks = d.values
        if not any(((s.line, s.column, s.kind) == read_id for s in (*_reads_in_expression(aliases, resolver, src_val), *(lineage[n.id] for n in ast.walk(src_val) if isinstance(n, ast.Name) and n.id in lineage)))):
            continue
        for fb in fallbacks:
            if (literal := resolver.string(fb)) is not None: return _EnvironmentRead(read.line, read.column, read.kind, read.key, 'literal', literal)
    return read

def _unique_read(reads: Iterable[_EnvironmentRead]) -> _EnvironmentRead | None:
    by_id = {(r.line, r.column, r.kind): r for r in reads}
    return next(iter(by_id.values())) if len(by_id) == 1 else None

def _method_chain(node: ast.AST, source_names: frozenset[str], read: _EnvironmentRead) -> tuple[Callable[[str], str], ...] | None:
    if (isinstance(node, ast.Name) and node.id in source_names) or (isinstance(node, (ast.Call, ast.Subscript)) and node.lineno == read.line and node.col_offset == read.column): return ()
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and not node.args and not node.keywords and (norm := _VALUE_NORMALIZERS.get(node.func.attr)) is not None and (parent := _method_chain(node.func.value, source_names, read)) is not None:
        return (*parent, norm)
    return next((chain for value in node.values if (chain := _method_chain(value, source_names, read)) is not None), None) if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or) else None

def _decision_for_literal(literal: str, chain: tuple[Callable[[str], str], ...], token_values: tuple[str, ...], matched_decision: bool) -> bool:
    val = literal
    for norm in chain: val = norm(val)
    return matched_decision if val in token_values else not matched_decision

def _resolve_absent_semantics(read: _EnvironmentRead, source_names: tuple[str, ...], value_expr: ast.AST, overrides: dict[str, tuple[str | None, bool | None]], token_values: tuple[str, ...], matched_decision: bool) -> tuple[bool | None, str | None]:
    chain = _method_chain(value_expr, frozenset(source_names), read)
    for src_name in source_names:
        if (ov := overrides.get(src_name)) is None: continue
        ov_lit, ov_dec = ov
        if ov_dec is not None: return (ov_dec, f'explicit `{src_name} is None` return')
        if chain is not None and ov_lit is not None: return (_decision_for_literal(ov_lit, chain, token_values, matched_decision), f'`{src_name} is None` fallback {ov_lit!r}')
    if read.missing_mode == 'literal' and read.missing_literal is not None and chain is not None:
        return (_decision_for_literal(read.missing_literal, chain, token_values, matched_decision), f'environment-read default {read.missing_literal!r}')
    if read.missing_mode == 'implicit None' and chain == ():
        return (not matched_decision, 'implicit missing `None` value')
    return (None, None)

_EnvironmentBooleanParserSite = declare_record('_EnvironmentBooleanParserSite', [('read_kind', 'EnvironmentReadKind'), ('environment_key', 'str'), ('token_values', 'tuple[str, ...]'), ('matched_decision', 'bool'), ('absent_decision', 'bool | None'), ('absent_source', 'str | None')], _bases=(SourceLocation,))
_DeclaredEnvironmentFlagAuthority = declare_record('_DeclaredEnvironmentFlagAuthority', [('selectors', 'tuple[str, ...]')], _bases=(SourceLocation,))
_FixedKeyAuthorityWrapperFact = declare_record('_FixedKeyAuthorityWrapperFact', [('environment_key', 'str'), ('selector_chain', 'tuple[str, ...]')], _bases=(SourceLocation,))

def _semantic_name_tokens(value: str) -> frozenset[str]:
    return frozenset(('environment' if tok == 'env' else tok for tok in CLASS_NAME_ALGEBRA.token_set(value)))

def _environment_boolean_parser_sites(scope: _FunctionScope, aliases: _ImportAliases) -> tuple[_EnvironmentBooleanParserSite, ...]:
    resolver = _LiteralResolver.for_scope(scope)
    lineage: dict[str, _EnvironmentRead] = {}
    for assignment in sorted(_assignment_nodes(scope.nodes), key=lambda n: (n.lineno, n.col_offset)):
        if (val := assignment.value) is None: continue
        if (src_read := _unique_read((*_reads_in_expression(aliases, resolver, val), *(lineage[n.id] for n in ast.walk(val) if isinstance(n, ast.Name) and n.id in lineage)))) is None: continue
        src_read = _with_expression_fallback(aliases, resolver, src_read, val, lineage)
        for tname in _assignment_target_names(assignment): lineage[tname] = src_read
    overrides: dict[str, tuple[str | None, bool | None]] = {}
    for node in scope.nodes:
        if isinstance(node, ast.If) and isinstance(node.test, ast.Compare) and len(node.test.ops) == 1 and isinstance(node.test.ops[0], ast.Is):
            operands = (node.test.left, node.test.comparators[0])
            if any((CompactValueExpression.project(op).value_is_none_literal for op in operands)):
                for checked in (op.id for op in operands if isinstance(op, ast.Name)):
                    for stmt in node.body:
                        if isinstance(stmt, (ast.Assign, ast.AnnAssign)) and checked in _assignment_target_names(stmt) and stmt.value is not None and (lit := resolver.string(stmt.value)) is not None:
                            overrides[checked] = (lit, None)
                        elif isinstance(stmt, ast.Return) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, bool):
                            overrides[checked] = (None, stmt.value.value)
    sites: list[_EnvironmentBooleanParserSite] = []
    seen: set[tuple[int, int]] = set()
    for node in scope.nodes:
        if not isinstance(node, ast.Compare) or len(node.ops) != 1 or not isinstance((op := node.ops[0]), (ast.In, ast.NotIn)) or (token_values := resolver.boolean_tokens(node.comparators[0])) is None: continue
        raw_read = _unique_read((*_reads_in_expression(aliases, resolver, node.left), *(lineage[n.id] for n in ast.walk(node.left) if isinstance(n, ast.Name) and n.id in lineage)))
        if raw_read is None or (ident := (node.lineno, node.col_offset)) in seen: continue
        seen.add(ident)
        read = _with_expression_fallback(aliases, resolver, raw_read, node.left, lineage)
        matched_decision = isinstance(op, ast.In)
        read_id = (read.line, read.column, read.kind)
        src_names = tuple(dict.fromkeys((n.id for n in ast.walk(node.left) if isinstance(n, ast.Name) and n.id in lineage and (lineage[n.id].line, lineage[n.id].column, lineage[n.id].kind) == read_id)))
        abs_dec, abs_src = _resolve_absent_semantics(read, src_names, node.left, overrides, token_values, matched_decision)
        sites.append(_EnvironmentBooleanParserSite(scope.module.file_path, node.lineno, scope.symbol, read.kind, read.key, token_values, matched_decision, abs_dec, abs_src))
    return tuple(sites)

def _scope_has_declared_authority_shape(scope: _FunctionScope) -> bool:
    if 'environment' not in (tokens := _semantic_name_tokens(scope.symbol)) or not (tokens & _ENVIRONMENT_BOOLEAN_TOKENS) or not (tokens & _DECLARED_AUTHORITY_TOKENS): return False
    if not any((_semantic_name_tokens(p) & _ENVIRONMENT_KEY_PARAMETER_TOKENS for p in scope.parameter_names - _INSTANCE_PARAMETER_NAMES)) or (not scope.returns_bool and not (tokens & frozenset(('decision', 'enabled')))): return False
    return any((isinstance(n, ast.Raise) for n in scope.nodes)) or any((not _semantic_name_tokens(ast.unparse(c.func)).isdisjoint(_DECLARED_AUTHORITY_CALL_TOKENS) for c in scope.nodes if isinstance(c, ast.Call)))

def _fixed_key_wrapper_fact(scope: _FunctionScope) -> _FixedKeyAuthorityWrapperFact | None:
    if scope.class_node is None or scope.class_method_count > 2: return None
    body = tuple((s for s in scope.node.body if not is_docstring_statement(s)))
    if len(body) != 1 or not isinstance(body[0], ast.Return) or not isinstance((call := body[0].value), ast.Call): return None
    if (selector_chain := ExpressionReference.decoded(call.func).attribute_chain) is None: return None
    key_expr = call.args[0] if call.args else next((kw.value for kw in CallKeywords.of(call.keywords).named if _semantic_name_tokens(kw.name) & _ENVIRONMENT_KEY_PARAMETER_TOKENS), None)
    if key_expr is None or any((isinstance(d, ast.Name) and d.id in scope.parameter_names - _INSTANCE_PARAMETER_NAMES for d in ast.walk(key_expr))): return None
    return None if (env_key := _LiteralResolver.for_scope(scope).string(key_expr)) is None else _FixedKeyAuthorityWrapperFact(scope.module.file_path, scope.node.lineno, scope.symbol, env_key, selector_chain)

@dataclass(frozen=True)
class _EnvironmentBooleanModuleProjection:
    parser_sites: tuple[_EnvironmentBooleanParserSite, ...]
    authorities: tuple[_DeclaredEnvironmentFlagAuthority, ...]
    wrapper_facts: tuple[_FixedKeyAuthorityWrapperFact, ...]
    @classmethod
    def from_scopes(cls, scopes: tuple[_FunctionScope, ...], aliases: _ImportAliases) -> _EnvironmentBooleanModuleProjection:
        read_names = _aliases_read_names(aliases)
        return cls(
            parser_sites=tuple((site for scope in scopes if any((isinstance(n, ast.Name) and n.id in read_names for n in scope.nodes)) for site in _environment_boolean_parser_sites(scope, aliases))) if read_names else (),
            authorities=tuple((_DeclaredEnvironmentFlagAuthority(scope.module.file_path, scope.node.lineno, scope.symbol, scope.authority_selectors) for scope in scopes if _scope_has_declared_authority_shape(scope))),
            wrapper_facts=tuple((fact for scope in scopes if (fact := _fixed_key_wrapper_fact(scope)) is not None)),
        )

def _native_environment_module_projection(source_module: SourceModule, syntax_index: NativePythonSyntaxIndex) -> list[_EnvironmentBooleanModuleProjection] | None:
    if not syntax_index.is_complete: return None
    try:
        imports = [syntax_index.statement_for(n) for n in syntax_index.tree.root_node.named_children if n.type in {'import_from_statement', 'import_statement'}]
        aliases = _import_aliases_from_module(ast.Module(body=imports, type_ignores=[]))
        parsed_module = source_module.parsed_module(ast.Module(body=[*imports, *[syntax_index.statement_for(n) for n in syntax_index.top_level_assignment_statements()]], type_ignores=[]))
        captures = syntax_index.common_captures()
        functions = tuple(sorted(captures.functions, key=lambda n: (n.start_byte, -n.end_byte)))
        direct_method_counts: dict[object, int] = defaultdict(int)
        for fn_node in functions:
            if (cls_node := syntax_index.direct_enclosing_class(fn_node)) is not None: direct_method_counts[cls_node] += 1
        class_assignments: dict[object, list[ast.stmt]] = defaultdict(list)
        for assignment in captures.assignments:
            if (stmt_node := assignment.parent) is not None and stmt_node.type == 'expression_statement' and (block := stmt_node.parent) is not None and block.type == 'block' and (cls_node := block.parent) is not None and cls_node.type == 'class_definition' and (stmt := syntax_index.statement_for(stmt_node)) not in class_assignments[cls_node]:
                class_assignments[cls_node].append(stmt)
        imported_read_names = frozenset((name for rk in EnvironmentReadKind for name in aliases[1].get(rk.os_member_name, frozenset())))
        scopes: list[_FunctionScope] = []
        for fn_node in functions:
            lexical_scopes = syntax_index.named_scope_nodes(fn_node)
            if any((s.type == 'function_definition' for s in lexical_scopes)): continue
            cls_node = next((s for s in reversed(lexical_scopes) if s.type == 'class_definition'), None)
            cls_method_count = 0 if cls_node is None else direct_method_counts.get(cls_node, 0)
            fn_name = syntax_index.declared_name(fn_node)
            fn_symbol = fn_name if cls_node is None else f'{syntax_index.declared_name(cls_node)}.{fn_name}'
            fn_source = syntax_index.source_for(fn_node)
            may_read_env = b'getenv' in fn_source or b'environ' in fn_source or any((name.encode('utf-8') in fn_source for name in imported_read_names))
            may_declare_auth = 'environment' in (tokens := _semantic_name_tokens(fn_symbol)) and bool(tokens & _ENVIRONMENT_BOOLEAN_TOKENS) and bool(tokens & _DECLARED_AUTHORITY_TOKENS)
            if not (may_read_env or may_declare_auth or (cls_node is not None and cls_method_count <= 2)): continue
            synthetic_cls = ast.ClassDef(name=syntax_index.declared_name(cls_node), bases=[], keywords=[], body=list(class_assignments.get(cls_node, ())), decorator_list=[]) if cls_node is not None else None
            scopes.append(_FunctionScope(parsed_module, syntax_index.function_for(fn_node), synthetic_cls, cls_method_count))
        return [_EnvironmentBooleanModuleProjection.from_scopes(tuple(scopes), aliases)]
    except (SyntaxError, UnicodeDecodeError, ValueError, TypeError): return None

_EnvironmentBooleanModuleProjectionFamily = declare_member('_EnvironmentBooleanModuleProjectionFamily', (CollectedFamily[_EnvironmentBooleanModuleProjection],), item_type=_EnvironmentBooleanModuleProjection, report_presence_predicate=staticmethod(lambda items, config: any((item.parser_sites or item.authorities or item.wrapper_facts for item in items if isinstance(item, _EnvironmentBooleanModuleProjection)))), source_collector=staticmethod(_native_environment_module_projection), collect=classmethod(lambda cls, parsed_module: [_EnvironmentBooleanModuleProjection.from_scopes(_function_scopes(parsed_module), _import_aliases_from_module(parsed_module.module))]))

class EnvironmentBooleanAuthorityDriftDetector(CompactModuleProjectionDetectorMixin[_EnvironmentBooleanModuleProjection], SemanticMirrorIssueDetector, PrimaryEvidenceActionKeysMixin, FindingRecipeEvaluator):
    module_projection_family = _EnvironmentBooleanModuleProjectionFamily
    supports_focused_report_scope = True
    def detect_focused_report_scope(self, modules: ParsedModuleSet, config: DetectorConfig, includes_path: Callable[[Path], bool]) -> list[RefactorFinding]:
        if not (target_modules := tuple((m for m in modules if includes_path(m.path)))): return []
        target_projs = tuple((p for m in target_modules for p in collect_family_items(m, _EnvironmentBooleanModuleProjectionFamily)))
        if not any((p.parser_sites or p.authorities or p.wrapper_facts for p in target_projs)): return []
        has_target_auth = any((p.authorities for p in target_projs))
        collected = list(target_projs)
        for m in modules:
            if not includes_path(m.path) and (has_target_auth or 'environ' in m.source or 'getenv' in m.source):
                collected.extend(collect_family_items(m, _EnvironmentBooleanModuleProjectionFamily))
        return self._normalize_findings([f for f in self._findings_from_compact_projections(collected, config) if any((includes_path(Path(loc.file_path)) for loc in f.evidence))], config)
    finding_spec = high_confidence_spec(PatternId.AUTHORITATIVE_CONTEXT, 'Environment booleans should have one declared fail-loud authority', 'Local environment reads coupled to ad hoc true/false token collections create independent enabled-state semantics. Missing-value defaults can invert that state, and fixed-key authority wrappers preserve multiple parsing entry points even when a parameterized declared authority already exists.', 'one process-boundary environment flag authority that owns declared tokens and absent decisions, followed by typed immutable configuration', 'direct environment reads or fixed-key wrappers repeat boolean flag semantics outside the declared authority boundary', (CapabilityTag.AUTHORITATIVE_MAPPING, CapabilityTag.FAIL_LOUD_CONTRACTS, CapabilityTag.PROVENANCE, CapabilityTag.SHARED_ALGORITHM_AUTHORITY), (ObservationTag.BRANCH_DISPATCH, ObservationTag.DATAFLOW_ROOT, ObservationTag.NORMALIZED_AST, ObservationTag.PARTIAL_VIEW))
    def _findings_from_compact_projections(self, projections: Sequence[_EnvironmentBooleanModuleProjection], config: DetectorConfig) -> list[RefactorFinding]:
        authorities = tuple((auth for proj in projections for auth in proj.authorities))
        authority_symbols = {auth.symbol for auth in authorities}
        rows: list[tuple[str, int, str, str, EnvironmentBooleanDriftMetrics, str, _DeclaredEnvironmentFlagAuthority | None]] = []
        for proj in projections:
            for site in proj.parser_sites:
                parser_tokens = _semantic_name_tokens(site.symbol)
                scored = sorted(((len(parser_tokens & _semantic_name_tokens(a.symbol)), a) for a in authorities if a.symbol != site.symbol), key=lambda r: (-r[0], r[1].file_path, r[1].line, r[1].symbol))
                auth = None if not scored or scored[0][0] < 2 else scored[0][1]
                abs_suffix = '' if site.absent_decision is None else f"; {site.absent_source} makes absence {'enabled' if site.absent_decision else 'disabled'}"
                detail = f'interprets `{site.read_kind.value}` through local {str(site.matched_decision).lower()}-token values {site.token_values}{abs_suffix}'
                if auth is not None: detail += f' despite existing declared authority `{auth.symbol}`'
                rows.append((site.file_path, site.line, site.symbol, site.environment_key, LocalEnvironmentBooleanParserMetrics(environment_key=site.environment_key, read_kind=site.read_kind, token_values=site.token_values, matched_decision=site.matched_decision, absent_decision=site.absent_decision, absent_source=site.absent_source), detail, auth))
            for fact in proj.wrapper_facts:
                if fact.symbol in authority_symbols: continue
                q_sel = '.'.join(fact.selector_chain[-2:])
                auth = single_item(tuple((a for a in authorities if q_sel in a.selectors))) or single_item(tuple((a for a in authorities if fact.selector_chain[-1] in a.selectors)))
                if auth is not None:
                    rows.append((fact.file_path, fact.line, fact.symbol, fact.environment_key, FixedKeyEnvironmentAuthorityWrapperMetrics(environment_key=fact.environment_key), f'is a one-return fixed-key wrapper around existing declared authority `{auth.symbol}`', auth))
        findings: list[RefactorFinding] = []
        for fp, line, sym, env_key, metrics, detail, auth in sorted(rows, key=lambda r: (r[0], r[1], r[2], r[3])):
            proj_ev = SourceLocation(fp, line, f'{sym}:{env_key}')
            auth_ev = None if auth is None else SourceLocation(auth.file_path, auth.line, auth.symbol)
            findings.append(self.build_finding(f'`{sym}` {detail} for `{env_key}`.', (proj_ev,) if auth_ev is None else (proj_ev, auth_ev), relation_context='AST dataflow links a direct Python environment read or fixed-key wrapper to independently owned boolean flag semantics', metrics=metrics, projection_evidence=proj_ev, authority_evidence=auth_ev))
        return findings
    def evaluate_recipe_for_finding(self, finding: RefactorFinding, context: CodemodSelectorContext | None = None) -> FindingRecipeEvaluation:
        if not isinstance((metrics := finding.metrics), EnvironmentBooleanDriftMetrics): return self.rejected_evaluation('environment-boolean drift finding lacks typed drift evidence', (NeededInput.PROOF,))
        return self.rejected_evaluation(metrics.recipe_rejection_reason(None), (NeededInput.SOURCE_CHANGE,)) if (auth_loc := finding.authority_evidence) is None else self.rejected_evaluation(metrics.recipe_rejection_reason(auth_loc.symbol), (metrics.proven_authority_need,))
__all__ = ('EnvironmentBooleanAuthorityDriftDetector',)
