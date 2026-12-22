from __future__ import annotations
import ast
from collections.abc import Iterator, Sequence
from pathlib import Path
from nominal_refactor_advisor.ast_projection import ExpressionReference, visit_children
from nominal_refactor_advisor.ast_tools import CollectedFamily, ParsedModule, PythonSourcePathPolicy
from nominal_refactor_advisor.class_families.declarative import declare_record
from nominal_refactor_advisor.class_index import CompactClassFamilyIndex, CompactClassReferenceResolver, CompactModuleClassProjectionFamily
from nominal_refactor_advisor.detectors._base import CompactClassIndexMultiProjectionDetector, CompactProjectionGroups, DetectorConfig, FocusedCompactScopeContext, IssueDetector, finding_spec_template
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.observation_shapes import RestatingSite
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.restated_fact_observations import RestatingSiteFamily, RestatingSiteModule
from nominal_refactor_advisor.source_location import SourceLocation
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag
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
__all__ = ('FormatThenParseDetector', 'FormatThenParseModule', 'FormatThenParseProjectionFamily', 'FormatThenParseSite')
