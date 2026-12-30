from __future__ import annotations
import ast
from functools import singledispatch
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from nominal_refactor_advisor.semantic_match import as_ast, constant_bool, is_none_constant
from nominal_refactor_advisor.ast_tools import ParsedModuleSet, statements_without_docstring
from nominal_refactor_advisor.detectors._base import DetectorConfig, IssueDetector, finding_spec_template
from nominal_refactor_advisor.models import CapabilityTag, ObservationTag, RefactorFinding, SourceLocation
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.relocation_hints import member_reader_index_from_modules_for_names, member_reader_index_relocation_hint_for_members, package_of_module
_ENUM_BASE_NAMES = frozenset({'Enum', 'StrEnum', 'IntEnum', 'Flag', 'IntFlag'})
_IGNORED_DUNDERS = frozenset({'__str__', '__repr__', '__format__', '__hash__', '__bool__'})
_SCALAR_LITERAL_TYPES = (str, int, float, bytes)
type _ScalarLiteral = str | int | float | bytes
type _CoercionHit = tuple[SourceLocation, str, _ScalarLiteral, str]

def _simple_name(node: ast.AST) -> str:
    return node.id if isinstance(node, ast.Name) else node.attr if isinstance(node, ast.Attribute) else ''

def _is_none_const(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and node.value is None

def _self_attr(node: ast.AST) -> str:
    return node.attr if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == 'self' else ''

def _domain_literal(node: ast.AST) -> tuple[bool, _ScalarLiteral]:
    if isinstance(node, ast.Constant) and type(node.value) in _SCALAR_LITERAL_TYPES: return (True, node.value)
    return (True, -node.operand.value) if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub) and isinstance(node.operand, ast.Constant) and (type(node.operand.value) in (int, float)) else (False, '')

def _is_optional_annotation(node: ast.AST) -> bool:
    for n in ast.walk(node):
        if isinstance(n, ast.BinOp) and isinstance(n.op, ast.BitOr) and (_is_none_const(n.left) or _is_none_const(n.right)): return True
        if isinstance(n, ast.Subscript):
            if (base := _simple_name(n.value)) == 'Optional' or (base == 'Union' and isinstance(n.slice, ast.Tuple) and any((_is_none_const(e) for e in n.slice.elts))): return True
    return False

def _none_compare(node: ast.AST) -> tuple[str, bool]:
    if not isinstance(node, ast.Compare) or len(node.ops) != 1 or len(node.comparators) != 1 or not isinstance(node.ops[0], (ast.Is, ast.IsNot)): return ('', False)
    is_pos = isinstance(node.ops[0], ast.Is)
    if (la := _self_attr(node.left)) and _is_none_const(node.comparators[0]): return (la, is_pos)
    if (ra := _self_attr(node.comparators[0])) and _is_none_const(node.left): return (ra, is_pos)
    return ('', False)

def _match_coercion_in_body(body: list[ast.stmt], optional_attrs: frozenset[str]) -> tuple[str, _ScalarLiteral, int] | None:
    if len((stmts := statements_without_docstring(body))) == 1 and isinstance((ret := stmts[0]), ast.Return) and (ret.value is not None):
        if isinstance((val := ret.value), ast.IfExp):
            attr, is_none_branch = _none_compare(val.test)
            if attr and _self_attr(val.orelse if is_none_branch else val.body) == attr:
                ok, lit = _domain_literal(val.body if is_none_branch else val.orelse)
                if ok: return (attr, lit, ret.lineno)
        elif isinstance(val, ast.BoolOp) and isinstance(val.op, ast.Or) and len(val.values) == 2 and (attr := _self_attr(val.values[0])) in optional_attrs:
            ok, lit = _domain_literal(val.values[1])
            if ok: return (attr, lit, ret.lineno)
    elif len(stmts) == 2 and isinstance((guard := stmts[0]), ast.If) and len(guard.body) == 1 and isinstance((bret := guard.body[0]), ast.Return) and bret.value is not None and isinstance((tret := stmts[1]), ast.Return) and tret.value is not None:
        attr, is_none_branch = _none_compare(guard.test)
        if attr and _self_attr(tret.value if is_none_branch else bret.value) == attr:
            ok, lit = _domain_literal(bret.value if is_none_branch else tret.value)
            if ok: return (attr, lit, guard.lineno)
    return None

def _body_bool_return(body: list[ast.stmt]) -> tuple[bool, bool]:
    stmts = statements_without_docstring(body)
    ret = as_ast(stmts[0], ast.Return) if len(stmts) == 1 else None
    val = constant_bool(ret.value) if ret else None
    return (True, bool(val)) if val in (True, False) else (False, False)


@singledispatch
def _callee_parts(node: ast.AST) -> tuple[str, str]:
    del node
    return ('', '')


@_callee_parts.register(ast.Name)
def _(node: ast.Name) -> tuple[str, str]:
    return ('', node.id)


@_callee_parts.register(ast.Attribute)
def _(node: ast.Attribute) -> tuple[str, str]:
    return (_simple_name(node.value), node.attr)


def _call_shape(node: ast.AST) -> tuple[str, str, tuple[ast.expr, ...]]:
    if call := as_ast(node, ast.Call):
        recv, fn = _callee_parts(call.func)
        return (recv, fn, tuple(call.args))
    return ('', '', ())


def _is_nonetype_expr(arg: ast.expr) -> bool:
    if _simple_name(arg) == 'NoneType':
        return True
    _, fn_name, args = _call_shape(arg)
    return fn_name == 'type' and len(args) == 1 and is_none_constant(args[0])


def _nonetype_register_base(dec: ast.expr) -> str:
    recv, fn_name, args = _call_shape(dec)
    if fn_name != 'register' or len(args) != 1:
        return ''
    return recv if _is_nonetype_expr(args[0]) else ''


class _SingledispatchBoolCollector(ast.NodeVisitor):
    def __init__(self) -> None:
        self.defaults: dict[str, tuple[bool, int]] = {}
        self.none_arms: dict[str, bool] = {}

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        del node

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        ok, ret_bool = _body_bool_return(node.body)
        if not ok:
            return
        for dec in node.decorator_list:
            if _simple_name(dec) == 'singledispatch':
                self.defaults[node.name] = (ret_bool, node.lineno)
            elif (target := _nonetype_register_base(dec)):
                self.none_arms[target] = ret_bool


def _module_has_sd_nonetype(mod_source: str) -> bool:
    if 'singledispatch' not in mod_source:
        return False
    return 'NoneType' in mod_source or 'type(None)' in mod_source


def _collect_singledispatch_bool_laundering(tree: ast.AST, file_path: str) -> list[tuple[str, SourceLocation]]:
    collector = _SingledispatchBoolCollector()
    collector.visit(tree)
    return [
        (fn_name, SourceLocation(file_path, lineno, fn_name))
        for fn_name, (def_val, lineno) in collector.defaults.items()
        if fn_name in collector.none_arms and collector.none_arms[fn_name] != def_val
    ]


class LiteralSentinelCoercionDetector(IssueDetector):
    detector_id = 'literal_sentinel_coercion'
    finding_spec = finding_spec_template(PatternId.LITERAL_SENTINEL_COERCION, 'Method or property coerces optional field (`None`) to hardcoded domain literal', 'relocate the optional field to its owning layer or model the absent state nominally instead of collapsing `None` to a literal sentinel', 'a property or method mapping `self.<attr> is None` (or `self.<attr> or <literal>` on an `X | None` field) onto a hardcoded scalar literal', 'Coercing an optional `X | None` attribute onto a hardcoded domain literal hides an upper-layer default inside a lower-layer record and erases the distinction between absent and explicit values.', (CapabilityTag.CLOSED_FAMILY_DISPATCH, CapabilityTag.PROVENANCE), (ObservationTag.ATTRIBUTE_PROBE, ObservationTag.BRANCH_DISPATCH))
    def _collect_findings(self, modules: ParsedModuleSet, config: DetectorConfig) -> list[RefactorFinding]: return self._scan_modules(modules, lambda _p: True)
    def detect_focused_report_scope(self, modules: ParsedModuleSet, config: DetectorConfig, includes_path: Callable[[Path], bool]) -> list[RefactorFinding]: return self._scan_modules(modules, includes_path)
    def _scan_modules(self, modules: ParsedModuleSet, includes_path: Callable[[Path], bool]) -> list[RefactorFinding]:
        launder_findings: list[RefactorFinding] = []
        for mod in modules:
            if includes_path(mod.path) and _module_has_sd_nonetype(mod.source):
                with mod.transient_ast() as tree:
                    for fn_name, loc in _collect_singledispatch_bool_laundering(tree, str(mod.path)):
                        launder_findings.append(self.build_finding(f"`{fn_name}` launders `is None` / `is not None` behind a boolean-returning `@singledispatch` predicate over `NoneType`. Dispatch behavioral actions directly per type without returning a boolean presence flag, or model the absent state nominally.", (loc,)))
        hits: list[_CoercionHit] = []
        for mod in modules:
            if not includes_path(mod.path) or any((tok not in mod.source for tok in ('class ', 'self.'))) or ('None' not in mod.source and 'Optional' not in mod.source): continue
            file_path = str(mod.path)
            with mod.transient_ast() as tree:
                for cls_node in (n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)):
                    opt_attrs = frozenset((n.target.id for n in ast.walk(cls_node) if isinstance(n, ast.AnnAssign) and n.simple and isinstance(n.target, ast.Name) and _is_optional_annotation(n.annotation)))
                    for fn in (n for stmt in cls_node.body for n in ast.walk(stmt) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))):
                        if fn.name in _IGNORED_DUNDERS or len(fn.args.posonlyargs) + len(fn.args.args) != 1 or fn.args.kwonlyargs or fn.args.vararg or fn.args.kwarg: continue
                        if (matched := _match_coercion_in_body(fn.body, opt_attrs)) is not None:
                            hits.append((SourceLocation(file_path, matched[2], f'{cls_node.name}.{fn.name}'), matched[0], matched[1], mod.module_name))
        if not hits: return launder_findings
        enum_values: dict[_ScalarLiteral, list[tuple[str, str]]] = defaultdict(list)
        for mod in modules:
            if 'class ' not in mod.source or not any((base in mod.source for base in _ENUM_BASE_NAMES)): continue
            with mod.transient_ast() as tree:
                for cls_node in (n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and any((_simple_name(b) in _ENUM_BASE_NAMES for b in n.bases))):
                    for node in (n for stmt in cls_node.body for n in ast.walk(stmt) if isinstance(n, ast.Assign) and len(n.targets) == 1 and _simple_name(n.targets[0])):
                        ok, lit = _domain_literal(node.value)
                        if ok: enum_values[lit].append((f'{cls_node.name}.{_simple_name(node.targets[0])}', mod.module_name))
        reader_index = member_reader_index_from_modules_for_names(modules, frozenset((name for loc, attr_name, _, _ in hits for name in (attr_name, loc.symbol.rpartition('.')[2]) if name and not name.startswith('_'))))
        findings: list[RefactorFinding] = []
        for loc, attr_name, lit_val, mod_name in hits:
            owner_pkg = package_of_module(mod_name)
            cross_enum = [f'`{esym}` in `{emod}`' for esym, emod in enum_values.get(lit_val, ()) if emod != mod_name and (not owner_pkg or package_of_module(emod) != owner_pkg)]
            enum_note = f" (matches cross-stratum enum member {', '.join(cross_enum[:3])})" if cross_enum else ''
            hint = member_reader_index_relocation_hint_for_members(reader_index, (attr_name, loc.symbol.rpartition('.')[2]), mod_name, local_fix_label='collapsing `None` into a hardcoded sentinel literal')
            findings.append(self.build_finding(f"`{loc.symbol}` coerces `self.{attr_name}` from `None` to hardcoded literal `{lit_val!r}`{enum_note}. Do not collapse `None` into a hardcoded domain sentinel; relocate the field to its owning layer or model the absent state nominally.{(f' {hint}' if hint else '')}", (loc,)))
        return launder_findings + findings
__all__ = ('LiteralSentinelCoercionDetector',)
