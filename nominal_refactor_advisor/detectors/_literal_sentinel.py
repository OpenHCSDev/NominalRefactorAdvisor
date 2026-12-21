"""Detector for P157 (`literal_sentinel_coercion`): coercing `X | None` attributes to literals."""

from __future__ import annotations

import ast
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path

from nominal_refactor_advisor.ast_tools import ParsedModuleSet
from nominal_refactor_advisor.detectors._base import (
    DetectorConfig,
    IssueDetector,
    finding_spec_template,
)
from nominal_refactor_advisor.models import (
    CapabilityTag,
    ObservationTag,
    RefactorFinding,
    SourceLocation,
)
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.relocation_hints import MemberReaderIndex, package_of_module
from nominal_refactor_advisor.ast_projection import FunctionDefVisitorMixin
from nominal_refactor_advisor.semantic_match import iter_ast_nodes

_ENUM_BASE_NAMES = frozenset({"Enum", "StrEnum", "IntEnum", "Flag", "IntFlag"})
_IGNORED_DUNDERS = frozenset({"__str__", "__repr__", "__format__", "__hash__", "__bool__"})
_OPTIONAL_SUBSCRIPT_NAMES = frozenset({"Optional"})
_UNION_SUBSCRIPT_NAMES = frozenset({"Union"})
_SCALAR_LITERAL_TYPES = frozenset({str, int, float, bytes})
_NUMERIC_LITERAL_TYPES = frozenset({int, float})
_STR_LITERAL_TYPES = frozenset({str})

type _ScalarLiteral = str | int | float | bytes
type _CoercionHit = tuple[SourceLocation, str, _ScalarLiteral, str]


def _simple_name_extractor_fn(_target: ast.AST):
    name = ''
    match _target:
        case ast.Name() as node:
            name = node.id
        case ast.Attribute() as node:
            name = node.attr
    return name


def _is_none_constant(node: ast.AST) -> bool:
    return ast.dump(node) == "Constant(value=None)"


def _self_attr_extractor_fn(_target: ast.AST):
    attr = ''
    match _target:
        case ast.Attribute() as node:
            _base_name = _simple_name_extractor_fn(node.value)
            if _base_name == 'self':
                attr = node.attr
    return attr


def _self_attr(node: ast.AST) -> str:
    _extractor_attr = _self_attr_extractor_fn(node)
    return _extractor_attr


def _domain_literal_extractor_fn(_target: ast.AST):
    found = False
    value: _ScalarLiteral = ''
    match _target:
        case ast.Constant() as node:
            val = node.value
            if type(val) in _SCALAR_LITERAL_TYPES:
                found = True
                value = val
        case ast.UnaryOp() as node:
            _neg_is_usub = _negation_probe_fn(node.op)
            if not _neg_is_usub:
                return (found, value)
            _inner_found, _inner_value = _numeric_constant_extractor(node.operand)
            if _inner_found:
                found = True
                value = -_inner_value
    return (found, value)


def _negation_probe_fn(_target: ast.AST):
    is_usub = False
    match _target:
        case ast.USub() as node:
            del node
            is_usub = True
    return is_usub


def _numeric_constant_extractor(root: ast.AST):
    _r_found = False
    _r_value: int | float = 0
    for node in iter_ast_nodes(root, ast.Constant):
        val = node.value
        if type(val) in _NUMERIC_LITERAL_TYPES:
            _r_found = True
            _r_value = val
    return (_r_found, _r_value)


def _extract_domain_literal(node: ast.AST) -> tuple[bool, _ScalarLiteral]:
    _extractor_found, _extractor_value = _domain_literal_extractor_fn(node)
    return _extractor_found, _extractor_value


class _OptionalAnnotationProbe(ast.NodeVisitor):
    """Detect `X | None`, `None | X`, `Optional[X]`, or `Union[X, None]`."""

    def __init__(self) -> None:
        self.is_optional = False

    def visit_BinOp(self, node: ast.BinOp) -> None:
        if ast.dump(node.op) != "BitOr()":
            return
        if _is_none_constant(node.left) or _is_none_constant(node.right):
            self.is_optional = True
            return
        self.visit(node.left)
        if not self.is_optional:
            self.visit(node.right)

    def visit_Subscript(self, node: ast.Subscript) -> None:
        _base_name = _simple_name_extractor_fn(node.value)
        if _base_name in _OPTIONAL_SUBSCRIPT_NAMES:
            self.is_optional = True
            return
        if _base_name in _UNION_SUBSCRIPT_NAMES:
            _tuple_probe_contains_none = _tuple_contains_none_probe_fn(node.slice)
            self.is_optional = _tuple_probe_contains_none


def _tuple_contains_none_probe_fn(_target: ast.AST):
    contains_none = False
    match _target:
        case ast.Tuple() as node:
            for elt in node.elts:
                if _is_none_constant(elt):
                    contains_none = True
                    return contains_none
    return contains_none


def _none_compare_extractor_fn(_target: ast.AST):
    attr = ''
    is_none_branch = False
    match _target:
        case ast.Compare() as node:
            if len(node.ops) != 1:
                return (attr, is_none_branch)
            if len(node.comparators) != 1:
                return (attr, is_none_branch)
            _op_probe_matched, _op_probe_is_positive = _is_op_probe_fn(node.ops[0])
            if not _op_probe_matched:
                return (attr, is_none_branch)
            left_attr = _self_attr(node.left)
            if left_attr and _is_none_constant(node.comparators[0]):
                attr = left_attr
                is_none_branch = _op_probe_is_positive
                return (attr, is_none_branch)
            right_attr = _self_attr(node.comparators[0])
            if right_attr and _is_none_constant(node.left):
                attr = right_attr
                is_none_branch = _op_probe_is_positive
    return (attr, is_none_branch)


def _is_op_probe_fn(_target: ast.AST):
    matched = False
    is_positive = False
    match _target:
        case ast.Is() as node:
            del node
            matched = True
            is_positive = True
        case ast.IsNot() as node:
            del node
            matched = True
            is_positive = False
    return (matched, is_positive)


class _OrOpProbe(ast.NodeVisitor):
    def __init__(self) -> None:
        self.is_or = False

    def visit_Or(self, node: ast.Or) -> None:
        del node
        self.is_or = True


def _docstring_probe_fn(_target: ast.AST):
    is_docstring = False
    match _target:
        case ast.Expr() as node:
            is_docstring = _str_constant_probe(node.value)
    return is_docstring


def _str_constant_probe(root: ast.AST):
    _result = False
    for node in iter_ast_nodes(root, ast.Constant):
        _result = type(node.value) in _STR_LITERAL_TYPES
    return _result


def _strip_docstring(body: list[ast.stmt]) -> list[ast.stmt]:
    if not body:
        return body
    _probe_is_docstring = _docstring_probe_fn(body[0])
    return body[1:] if _probe_is_docstring else body


def _return_expr_extractor_fn(_target: ast.AST):
    exprs: list[ast.AST] = []
    lineno = 0
    match _target:
        case ast.Return() as node:
            exprs.extend(ast.iter_child_nodes(node))
            lineno = node.lineno
    return (exprs, lineno)


def _single_return_coercion_matcher_fn(_target: ast.AST, optional_attrs: frozenset[str], lineno: int) -> tuple[str, _ScalarLiteral, int] | None:
    hit: tuple[str, _ScalarLiteral, int] | None = None
    match _target:
        case ast.IfExp() as node:
            _cmp_probe_attr, _cmp_probe_is_none_branch = _none_compare_extractor_fn(node.test)
            if not _cmp_probe_attr:
                return hit
            none_expr = node.body if _cmp_probe_is_none_branch else node.orelse
            present_expr = node.orelse if _cmp_probe_is_none_branch else node.body
            ok, lit = _extract_domain_literal(none_expr)
            if ok and _self_attr(present_expr) == _cmp_probe_attr:
                hit = (_cmp_probe_attr, lit, lineno)
        case ast.BoolOp() as node:
            op_probe = _OrOpProbe()
            op_probe.visit(node.op)
            if not op_probe.is_or or len(node.values) != 2:
                return hit
            attr = _self_attr(node.values[0])
            if attr not in optional_attrs:
                return hit
            ok, lit = _extract_domain_literal(node.values[1])
            if ok:
                hit = (attr, lit, lineno)
    return hit


def _guard_return_coercion_matcher_fn(_target: ast.AST, fallback_expr: ast.AST) -> tuple[str, _ScalarLiteral, int] | None:
    hit: tuple[str, _ScalarLiteral, int] | None = None
    match _target:
        case ast.If() as node:
            if len(node.body) != 1:
                return hit
            _cmp_probe_attr, _cmp_probe_is_none_branch = _none_compare_extractor_fn(node.test)
            if not _cmp_probe_attr:
                return hit
            _branch_ret_exprs, _branch_ret_lineno = _return_expr_extractor_fn(node.body[0])
            if not _branch_ret_exprs:
                return hit
            branch_expr = _branch_ret_exprs[0]
            none_expr = branch_expr if _cmp_probe_is_none_branch else fallback_expr
            present_expr = fallback_expr if _cmp_probe_is_none_branch else branch_expr
            ok, lit = _extract_domain_literal(none_expr)
            if ok and _self_attr(present_expr) == _cmp_probe_attr:
                hit = (_cmp_probe_attr, lit, node.lineno)
    return hit


def _match_coercion_in_body(
    body: list[ast.stmt],
    optional_attrs: frozenset[str],
) -> tuple[str, _ScalarLiteral, int] | None:
    stmts = _strip_docstring(body)
    if len(stmts) == 1:
        _ret_exprs, _ret_lineno = _return_expr_extractor_fn(stmts[0])
        if not _ret_exprs:
            return None
        _matcher_hit = _single_return_coercion_matcher_fn(_ret_exprs[0], optional_attrs, _ret_lineno)
        return _matcher_hit
    if len(stmts) == 2:
        _tail_ret_exprs, _tail_ret_lineno = _return_expr_extractor_fn(stmts[1])
        if not _tail_ret_exprs:
            return None
        _guard_hit = _guard_return_coercion_matcher_fn(stmts[0], _tail_ret_exprs[0])
        return _guard_hit
    return None


class _OptionalFieldCollector(ast.NodeVisitor):
    """Collect optional-annotated field names declared directly in a class body."""

    def __init__(self) -> None:
        self.attrs: set[str] = set()

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if not node.simple:
            return
        _target_name = _simple_name_extractor_fn(node.target)
        if not _target_name:
            return
        opt = _OptionalAnnotationProbe()
        opt.visit(node.annotation)
        if opt.is_optional:
            self.attrs.add(_target_name)


class _ClassCoercionScanner(ast.NodeVisitor):
    """Scan top-level classes in one module for literal sentinel coercions."""

    def __init__(self, module_name: str, file_path: str) -> None:
        self._module_name = module_name
        self._file_path = file_path
        self.hits: list[_CoercionHit] = []

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        opt_collector = _OptionalFieldCollector()
        for stmt in node.body:
            opt_collector.visit(stmt)
        optional_attrs = frozenset(opt_collector.attrs)
        method_scanner = _MethodCoercionScanner(
            class_name=node.name,
            optional_attrs=optional_attrs,
            module_name=self._module_name,
            file_path=self._file_path,
        )
        for stmt in node.body:
            method_scanner.visit(stmt)
        self.hits.extend(method_scanner.hits)


class _MethodCoercionScanner(FunctionDefVisitorMixin, ast.NodeVisitor):
    """Scan direct methods of one class for literal sentinel coercions."""

    def __init__(
        self,
        *,
        class_name: str,
        optional_attrs: frozenset[str],
        module_name: str,
        file_path: str,
    ) -> None:
        self._class_name = class_name
        self._optional_attrs = optional_attrs
        self._module_name = module_name
        self._file_path = file_path
        self.hits: list[_CoercionHit] = []

    def _inspect_fn(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        if node.name in _IGNORED_DUNDERS:
            return
        pos_count = len(node.args.posonlyargs) + len(node.args.args)
        if pos_count != 1:
            return
        if node.args.kwonlyargs:
            return
        if node.args.vararg or node.args.kwarg:
            return
        matched = _match_coercion_in_body(node.body, self._optional_attrs)
        if matched is None:
            return
        attr_name, lit_val, lineno = matched
        loc = SourceLocation(self._file_path, lineno, f"{self._class_name}.{node.name}")
        self.hits.append((loc, attr_name, lit_val, self._module_name))

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._inspect_fn(node)


class _EnumAssignCollector(ast.NodeVisitor):
    """Collect scalar enum member assignments inside an Enum class body."""

    def __init__(self, enum_name: str, module_name: str, sink: dict[_ScalarLiteral, list[tuple[str, str]]]) -> None:
        self._enum_name = enum_name
        self._module_name = module_name
        self._sink = sink

    def visit_Assign(self, node: ast.Assign) -> None:
        if len(node.targets) != 1:
            return
        _target_name = _simple_name_extractor_fn(node.targets[0])
        if not _target_name:
            return
        ok, lit = _extract_domain_literal(node.value)
        if ok:
            self._sink[lit].append((f"{self._enum_name}.{_target_name}", self._module_name))


class _ModuleEnumCollector(ast.NodeVisitor):
    """Collect Enum/StrEnum/IntEnum scalar member values from top-level classes."""

    def __init__(self, module_name: str, sink: dict[_ScalarLiteral, list[tuple[str, str]]]) -> None:
        self._module_name = module_name
        self._sink = sink

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        for base in node.bases:
            _extractor_name = _simple_name_extractor_fn(base)
            if _extractor_name in _ENUM_BASE_NAMES:
                assign_col = _EnumAssignCollector(node.name, self._module_name, self._sink)
                for stmt in node.body:
                    assign_col.visit(stmt)
                return


def _collect_enum_member_values(
    modules: ParsedModuleSet,
) -> dict[_ScalarLiteral, list[tuple[str, str]]]:
    enum_values: dict[_ScalarLiteral, list[tuple[str, str]]] = defaultdict(list)
    for mod in modules:
        source = mod.source
        if "class " not in source or not any(base in source for base in _ENUM_BASE_NAMES):
            continue
        collector = _ModuleEnumCollector(mod.module_name, enum_values)
        with mod.transient_ast() as tree:
            for stmt in tree.body:
                collector.visit(stmt)
    return enum_values


class LiteralSentinelCoercionDetector(IssueDetector):
    """Flag methods/properties coercing an optional `self.<attr>` (`None`) to a hardcoded literal."""

    detector_id = "literal_sentinel_coercion"
    finding_spec = finding_spec_template(
        PatternId.LITERAL_SENTINEL_COERCION,
        "Method or property coerces optional field (`None`) to hardcoded domain literal",
        "relocate the optional field to its owning layer or model the absent state nominally instead of collapsing `None` to a literal sentinel",
        "a property or method mapping `self.<attr> is None` (or `self.<attr> or <literal>` on an `X | None` field) onto a hardcoded scalar literal",
        "Coercing an optional `X | None` attribute onto a hardcoded domain literal hides an upper-layer default inside a lower-layer record and erases the distinction between absent and explicit values.",
        (CapabilityTag.CLOSED_FAMILY_DISPATCH, CapabilityTag.PROVENANCE),
        (ObservationTag.ATTRIBUTE_PROBE, ObservationTag.BRANCH_DISPATCH),
    )

    def _collect_findings(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
    ) -> list[RefactorFinding]:
        del config
        return self._scan_modules(modules, lambda _p: True)

    def detect_focused_report_scope(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
        includes_path: Callable[[Path], bool],
    ) -> list[RefactorFinding]:
        del config
        return self._scan_modules(modules, includes_path)

    def _scan_modules(
        self,
        modules: ParsedModuleSet,
        includes_path: Callable[[Path], bool],
    ) -> list[RefactorFinding]:
        hits: list[_CoercionHit] = []
        for mod in modules:
            if not includes_path(mod.path):
                continue
            source = mod.source
            if any(token not in source for token in ("class ", "self.")):
                continue
            if "None" not in source and "Optional" not in source:
                continue
            scanner = _ClassCoercionScanner(mod.module_name, str(mod.path))
            with mod.transient_ast() as tree:
                for stmt in tree.body:
                    scanner.visit(stmt)
            hits.extend(scanner.hits)
        if not hits:
            return []

        enum_values = _collect_enum_member_values(modules)
        wanted_member_names = frozenset(
            name
            for loc, attr_name, _lit_val, _mod_name in hits
            for name in (attr_name, loc.symbol.rpartition(".")[2])
            if name and not name.startswith("_")
        )
        reader_index = MemberReaderIndex.from_modules_for_names(
            modules,
            wanted_member_names,
        )
        findings: list[RefactorFinding] = []
        for loc, attr_name, lit_val, mod_name in hits:
            owner_pkg = package_of_module(mod_name)
            cross_enum_matches = [
                f"`{enum_sym}` in `{enum_mod}`"
                for enum_sym, enum_mod in enum_values.get(lit_val, ())
                if enum_mod != mod_name
                and (not owner_pkg or package_of_module(enum_mod) != owner_pkg)
            ]
            enum_note = ""
            if cross_enum_matches:
                preview = ", ".join(cross_enum_matches[:3])
                enum_note = f" (matches cross-stratum enum member {preview})"
            method_name = loc.symbol.rpartition(".")[2]
            relocation_hint = reader_index.relocation_hint_for_members(
                (attr_name, method_name),
                mod_name,
                local_fix_label="collapsing `None` into a hardcoded sentinel literal",
            )
            reloc_suffix = f" {relocation_hint}" if relocation_hint else ""
            summary = (
                f"`{loc.symbol}` coerces `self.{attr_name}` from "
                f"`None` to hardcoded literal `{lit_val!r}`{enum_note}. "
                "Do not collapse `None` into a hardcoded domain sentinel; relocate the field to "
                "its owning layer or model the absent state nominally."
                f"{reloc_suffix}"
            )
            findings.append(self.build_finding(summary, (loc,)))
        return findings


__all__ = ("LiteralSentinelCoercionDetector",)
