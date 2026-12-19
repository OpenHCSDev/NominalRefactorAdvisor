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

_ENUM_BASE_NAMES = frozenset({"Enum", "StrEnum", "IntEnum", "Flag", "IntFlag"})
_IGNORED_DUNDERS = frozenset({"__str__", "__repr__", "__format__", "__hash__", "__bool__"})
_OPTIONAL_SUBSCRIPT_NAMES = frozenset({"Optional"})
_UNION_SUBSCRIPT_NAMES = frozenset({"Union"})
_SCALAR_LITERAL_TYPES = frozenset({str, int, float, bytes})
_NUMERIC_LITERAL_TYPES = frozenset({int, float})
_STR_LITERAL_TYPES = frozenset({str})

type _ScalarLiteral = str | int | float | bytes
type _CoercionHit = tuple[SourceLocation, str, _ScalarLiteral, str]


class _SimpleNameExtractor(ast.NodeVisitor):
    """Extract a bare identifier from a Name or Attribute node."""

    def __init__(self) -> None:
        self.name = ""

    def visit_Name(self, node: ast.Name) -> None:
        self.name = node.id

    def visit_Attribute(self, node: ast.Attribute) -> None:
        self.name = node.attr


def _is_none_constant(node: ast.AST) -> bool:
    return ast.dump(node) == "Constant(value=None)"


class _SelfAttrExtractor(ast.NodeVisitor):
    """Extract `<attr>` from `self.<attr>`."""

    def __init__(self) -> None:
        self.attr = ""

    def visit_Attribute(self, node: ast.Attribute) -> None:
        base = _SimpleNameExtractor()
        base.visit(node.value)
        if base.name == "self":
            self.attr = node.attr


def _self_attr(node: ast.AST) -> str:
    extractor = _SelfAttrExtractor()
    extractor.visit(node)
    return extractor.attr


class _DomainLiteralExtractor(ast.NodeVisitor):
    """Extract a hardcoded non-None, non-bool scalar literal (including negated numbers)."""

    def __init__(self) -> None:
        self.found = False
        self.value: _ScalarLiteral = ""

    def visit_Constant(self, node: ast.Constant) -> None:
        val = node.value
        if type(val) in _SCALAR_LITERAL_TYPES:
            self.found = True
            self.value = val  # type: ignore[assignment]

    def visit_UnaryOp(self, node: ast.UnaryOp) -> None:
        neg = _NegationProbe()
        neg.visit(node.op)
        if not neg.is_usub:
            return
        inner = _NumericConstantExtractor()
        inner.visit(node.operand)
        if inner.found:
            self.found = True
            self.value = -inner.value


class _NegationProbe(ast.NodeVisitor):
    def __init__(self) -> None:
        self.is_usub = False

    def visit_USub(self, node: ast.USub) -> None:
        del node
        self.is_usub = True


class _NumericConstantExtractor(ast.NodeVisitor):
    def __init__(self) -> None:
        self.found = False
        self.value: int | float = 0

    def visit_Constant(self, node: ast.Constant) -> None:
        val = node.value
        if type(val) in _NUMERIC_LITERAL_TYPES:
            self.found = True
            self.value = val  # type: ignore[assignment]


def _extract_domain_literal(node: ast.AST) -> tuple[bool, _ScalarLiteral]:
    extractor = _DomainLiteralExtractor()
    extractor.visit(node)
    return extractor.found, extractor.value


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
        base = _SimpleNameExtractor()
        base.visit(node.value)
        if base.name in _OPTIONAL_SUBSCRIPT_NAMES:
            self.is_optional = True
            return
        if base.name in _UNION_SUBSCRIPT_NAMES:
            tuple_probe = _TupleContainsNoneProbe()
            tuple_probe.visit(node.slice)
            self.is_optional = tuple_probe.contains_none


class _TupleContainsNoneProbe(ast.NodeVisitor):
    def __init__(self) -> None:
        self.contains_none = False

    def visit_Tuple(self, node: ast.Tuple) -> None:
        for elt in node.elts:
            if _is_none_constant(elt):
                self.contains_none = True
                return


class _NoneCompareExtractor(ast.NodeVisitor):
    """Match `self.<attr> is None` or `self.<attr> is not None`."""

    def __init__(self) -> None:
        self.attr = ""
        self.is_none_branch = False

    def visit_Compare(self, node: ast.Compare) -> None:
        if len(node.ops) != 1:
            return
        if len(node.comparators) != 1:
            return
        op_probe = _IsOpProbe()
        op_probe.visit(node.ops[0])
        if not op_probe.matched:
            return
        left_attr = _self_attr(node.left)
        if left_attr and _is_none_constant(node.comparators[0]):
            self.attr = left_attr
            self.is_none_branch = op_probe.is_positive
            return
        right_attr = _self_attr(node.comparators[0])
        if right_attr and _is_none_constant(node.left):
            self.attr = right_attr
            self.is_none_branch = op_probe.is_positive


class _IsOpProbe(ast.NodeVisitor):
    def __init__(self) -> None:
        self.matched = False
        self.is_positive = False

    def visit_Is(self, node: ast.Is) -> None:
        del node
        self.matched = True
        self.is_positive = True

    def visit_IsNot(self, node: ast.IsNot) -> None:
        del node
        self.matched = True
        self.is_positive = False


class _OrOpProbe(ast.NodeVisitor):
    def __init__(self) -> None:
        self.is_or = False

    def visit_Or(self, node: ast.Or) -> None:
        del node
        self.is_or = True


class _DocstringProbe(ast.NodeVisitor):
    def __init__(self) -> None:
        self.is_docstring = False

    def visit_Expr(self, node: ast.Expr) -> None:
        str_probe = _StrConstantProbe()
        str_probe.visit(node.value)
        self.is_docstring = str_probe.is_str


class _StrConstantProbe(ast.NodeVisitor):
    def __init__(self) -> None:
        self.is_str = False

    def visit_Constant(self, node: ast.Constant) -> None:
        self.is_str = type(node.value) in _STR_LITERAL_TYPES


def _strip_docstring(body: list[ast.stmt]) -> list[ast.stmt]:
    if not body:
        return body
    probe = _DocstringProbe()
    probe.visit(body[0])
    return body[1:] if probe.is_docstring else body


class _ReturnExprExtractor(ast.NodeVisitor):
    """Extract the returned expression from a single `return <expr>` statement."""

    def __init__(self) -> None:
        self.exprs: list[ast.AST] = []
        self.lineno = 0

    def visit_Return(self, node: ast.Return) -> None:
        self.exprs.extend(ast.iter_child_nodes(node))
        self.lineno = node.lineno


class _SingleReturnCoercionMatcher(ast.NodeVisitor):
    """Match ternary or `self.<attr> or <literal>` inside a single-return method."""

    def __init__(self, optional_attrs: frozenset[str], lineno: int) -> None:
        self._optional_attrs = optional_attrs
        self._lineno = lineno
        self.hit: tuple[str, _ScalarLiteral, int] | None = None

    def visit_IfExp(self, node: ast.IfExp) -> None:
        cmp_probe = _NoneCompareExtractor()
        cmp_probe.visit(node.test)
        if not cmp_probe.attr:
            return
        none_expr = node.body if cmp_probe.is_none_branch else node.orelse
        present_expr = node.orelse if cmp_probe.is_none_branch else node.body
        ok, lit = _extract_domain_literal(none_expr)
        if ok and _self_attr(present_expr) == cmp_probe.attr:
            self.hit = (cmp_probe.attr, lit, self._lineno)

    def visit_BoolOp(self, node: ast.BoolOp) -> None:
        op_probe = _OrOpProbe()
        op_probe.visit(node.op)
        if not op_probe.is_or or len(node.values) != 2:
            return
        attr = _self_attr(node.values[0])
        if attr not in self._optional_attrs:
            return
        ok, lit = _extract_domain_literal(node.values[1])
        if ok:
            self.hit = (attr, lit, self._lineno)


class _GuardReturnCoercionMatcher(ast.NodeVisitor):
    """Match `if self.<attr> is [not] None: return ...` followed by `return ...`."""

    def __init__(self, fallback_expr: ast.AST) -> None:
        self._fallback_expr = fallback_expr
        self.hit: tuple[str, _ScalarLiteral, int] | None = None

    def visit_If(self, node: ast.If) -> None:
        if len(node.body) != 1:
            return
        cmp_probe = _NoneCompareExtractor()
        cmp_probe.visit(node.test)
        if not cmp_probe.attr:
            return
        branch_ret = _ReturnExprExtractor()
        branch_ret.visit(node.body[0])
        if not branch_ret.exprs:
            return
        branch_expr = branch_ret.exprs[0]
        none_expr = branch_expr if cmp_probe.is_none_branch else self._fallback_expr
        present_expr = self._fallback_expr if cmp_probe.is_none_branch else branch_expr
        ok, lit = _extract_domain_literal(none_expr)
        if ok and _self_attr(present_expr) == cmp_probe.attr:
            self.hit = (cmp_probe.attr, lit, node.lineno)


def _match_coercion_in_body(
    body: list[ast.stmt],
    optional_attrs: frozenset[str],
) -> tuple[str, _ScalarLiteral, int] | None:
    stmts = _strip_docstring(body)
    if len(stmts) == 1:
        ret = _ReturnExprExtractor()
        ret.visit(stmts[0])
        if not ret.exprs:
            return None
        matcher = _SingleReturnCoercionMatcher(optional_attrs, ret.lineno)
        matcher.visit(ret.exprs[0])
        return matcher.hit
    if len(stmts) == 2:
        tail_ret = _ReturnExprExtractor()
        tail_ret.visit(stmts[1])
        if not tail_ret.exprs:
            return None
        guard = _GuardReturnCoercionMatcher(tail_ret.exprs[0])
        guard.visit(stmts[0])
        return guard.hit
    return None


class _OptionalFieldCollector(ast.NodeVisitor):
    """Collect optional-annotated field names declared directly in a class body."""

    def __init__(self) -> None:
        self.attrs: set[str] = set()

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if not node.simple:
            return
        target = _SimpleNameExtractor()
        target.visit(node.target)
        if not target.name:
            return
        opt = _OptionalAnnotationProbe()
        opt.visit(node.annotation)
        if opt.is_optional:
            self.attrs.add(target.name)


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


class _MethodCoercionScanner(ast.NodeVisitor):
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

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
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
        target = _SimpleNameExtractor()
        target.visit(node.targets[0])
        if not target.name:
            return
        ok, lit = _extract_domain_literal(node.value)
        if ok:
            self._sink[lit].append((f"{self._enum_name}.{target.name}", self._module_name))


class _ModuleEnumCollector(ast.NodeVisitor):
    """Collect Enum/StrEnum/IntEnum scalar member values from top-level classes."""

    def __init__(self, module_name: str, sink: dict[_ScalarLiteral, list[tuple[str, str]]]) -> None:
        self._module_name = module_name
        self._sink = sink

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        for base in node.bases:
            extractor = _SimpleNameExtractor()
            extractor.visit(base)
            if extractor.name in _ENUM_BASE_NAMES:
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
