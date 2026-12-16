"""Detect `BOUND-4` string-assembly roundtrips into same-repo `.parse`/`.from_str` decoders.

When code formats in-memory Python values into an f-string, `"".join(...)`, `.format(...)`,
`%`-format, or string concatenation solely to pass them immediately to an owned class's
`.parse(...)` / `.from_str(...)` / `.from_string(...)` decoder, it flattens structured data
to text and parses it back instead of calling the type's structured constructors or
parametric factories (Paper 1 §2; `BOUND-4`).
"""

from __future__ import annotations

import ast
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

from nominal_refactor_advisor.ast_projection import ExpressionReference
from nominal_refactor_advisor.ast_tools import (
    CollectedFamily,
    NonNestedScopeVisitor,
    ParsedModule,
    ParsedModuleSet,
    PythonSourcePathPolicy,
    collect_family_items,
)
from nominal_refactor_advisor.class_index import (
    CompactClassFamilyIndex,
    CompactClassReferenceResolver,
    CompactModuleClassHeader,
    CompactModuleClassProjectionFamily,
)
from nominal_refactor_advisor.detectors._base import (
    CallAttributeProbe,
    CompactClassIndexMultiProjectionDetector,
    CompactProjectionGroups,
    DetectorConfig,
    FocusedCompactScopeContext,
    IssueDetector,
    ShallowMethodVisitor,
    finding_spec_template,
)
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.observation_shapes import RestatingSite
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.restated_fact_observations import (
    RestatingSiteFamily,
    RestatingSiteModule,
)
from nominal_refactor_advisor.source_location import SourceLocation
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag

_PARSE_METHOD_NAMES = frozenset(
    {
        "parse",
        "from_str",
        "from_string",
        "from_text",
        "decode_str",
        "parse_str",
        "parse_string",
    }
)
_PARSE_CALL_TOKENS = tuple(f".{name}(" for name in sorted(_PARSE_METHOD_NAMES))
_PARSE_ARG_KEYWORDS = frozenset({"text", "raw", "spec", "source", "program", "expr"})
_FACTORY_PREFIXES = ("sample_", "from_", "build_", "create_", "make_", "default_")


@dataclass(frozen=True)
class FormatThenParseSite(RestatingSite):
    """One `OwnedClass.parse(<assembled string>)` roundtrip collected from a module."""

    module_name: str
    enclosing_class_symbol: str
    receiver_parts: tuple[str, ...]
    parse_method: str
    assembly_kind: str


@dataclass(frozen=True)
class FormatThenParseModule(RestatingSiteModule):
    """All `format_then_parse` sites collected from one module."""

    sites: tuple[FormatThenParseSite, ...]


class _IsStringLiteralProbe(ast.NodeVisitor):
    """True iff the expression is a `str` constant literal."""

    def __init__(self) -> None:
        self.is_str_literal = False

    def generic_visit(self, node: ast.AST) -> None:
        return

    def visit_Constant(self, node: ast.Constant) -> None:
        self.is_str_literal = ast.unparse(node).startswith(("'", '"'))


class _BinOpAssemblyProbe(ast.NodeVisitor):
    """Classify `%`-formatting or string `+` concatenation with dynamic parts."""

    def __init__(self, left: ast.expr, right: ast.expr) -> None:
        self._left = left
        self._right = right
        self.kind = ""

    def generic_visit(self, node: ast.AST) -> None:
        return

    def visit_Mod(self, node: ast.Mod) -> None:
        left_probe = _IsStringLiteralProbe()
        left_probe.visit(self._left)
        if left_probe.is_str_literal:
            self.kind = "%-format"

    def visit_Add(self, node: ast.Add) -> None:
        left_lit = _IsStringLiteralProbe()
        left_lit.visit(self._left)
        right_lit = _IsStringLiteralProbe()
        right_lit.visit(self._right)
        if left_lit.is_str_literal and right_lit.is_str_literal:
            return
        if left_lit.is_str_literal or right_lit.is_str_literal:
            self.kind = "str-concat"
            return
        left_asm = _StringAssemblyProbe(frozenset())
        left_asm.visit(self._left)
        if left_asm.kind:
            self.kind = "str-concat"
            return
        right_asm = _StringAssemblyProbe(frozenset())
        right_asm.visit(self._right)
        if right_asm.kind:
            self.kind = "str-concat"


class _StringAssemblyProbe(ast.NodeVisitor):
    """Classify whether an expression dynamically assembles a string from in-memory values."""

    def __init__(self, assembled_locals: frozenset[str]) -> None:
        self._assembled_locals = assembled_locals
        self.kind = ""

    def generic_visit(self, node: ast.AST) -> None:
        return

    def visit_JoinedStr(self, node: ast.JoinedStr) -> None:
        self.kind = "f-string"

    def visit_Name(self, node: ast.Name) -> None:
        if node.id in self._assembled_locals:
            self.kind = "local-formatted-string"

    def visit_BinOp(self, node: ast.BinOp) -> None:
        op_probe = _BinOpAssemblyProbe(node.left, node.right)
        op_probe.visit(node.op)
        self.kind = op_probe.kind

    def visit_Call(self, node: ast.Call) -> None:
        attr_probe = CallAttributeProbe()
        attr_probe.visit(node.func)
        receiver = attr_probe.receiver
        if not receiver:
            return
        assembly_label = _CALL_ASSEMBLY_LABELS.get(attr_probe.attr)
        if not assembly_label:
            return
        lit_probe = _IsStringLiteralProbe()
        lit_probe.visit(receiver)
        if lit_probe.is_str_literal:
            self.kind = assembly_label
            return
        if attr_probe.attr == "join":
            asm_probe = _StringAssemblyProbe(self._assembled_locals)
            asm_probe.visit(receiver)
            if asm_probe.kind:
                self.kind = assembly_label


_CALL_ASSEMBLY_LABELS: dict[str, str] = {
    "join": "str.join",
    "format": "str.format",
}


class _FunctionBodyScanner(NonNestedScopeVisitor):
    """Scan one function body tracking locals assigned from string-assembly expressions."""

    def __init__(
        self,
        *,
        parsed_module: ParsedModule,
        scope_symbol: str,
        enclosing_class_symbol: str,
        out: list[FormatThenParseSite],
    ) -> None:
        self._module = parsed_module
        self._scope_symbol = scope_symbol
        self._enclosing_class_symbol = enclosing_class_symbol
        self._assembled_locals: set[str] = set()
        self._out = out

    def _track_binding(self, target: ast.expr, value: ast.expr) -> None:
        ident = ExpressionReference.decoded(target).identifier
        if not ident:
            return
        asm = _StringAssemblyProbe(frozenset(self._assembled_locals))
        asm.visit(value)
        if asm.kind:
            self._assembled_locals.add(ident)
        else:
            self._assembled_locals.discard(ident)

    def visit_Assign(self, node: ast.Assign) -> None:
        self.visit(node.value)
        if len(node.targets) == 1:
            self._track_binding(node.targets[0], node.value)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if node.value:
            self.visit(node.value)
            self._track_binding(node.target, node.value)

    def visit_Call(self, node: ast.Call) -> None:
        attr_probe = CallAttributeProbe()
        attr_probe.visit(node.func)
        if attr_probe.attr in _PARSE_METHOD_NAMES and attr_probe.receiver:
            parts = ExpressionReference.decoded(attr_probe.receiver).attribute_chain
            if parts:
                arg_expr = self._first_parse_argument(node)
                if arg_expr:
                    asm = _StringAssemblyProbe(frozenset(self._assembled_locals))
                    asm.visit(arg_expr)
                    if asm.kind:
                        self._out.append(
                            FormatThenParseSite(
                                file_path=self._module.file_path,
                                lineno=node.lineno,
                                symbol=self._scope_symbol,
                                group=".".join((*parts, attr_probe.attr)),
                                detail=(asm.kind, attr_probe.attr),
                                module_name=self._module.module_name,
                                enclosing_class_symbol=self._enclosing_class_symbol,
                                receiver_parts=parts,
                                parse_method=attr_probe.attr,
                                assembly_kind=asm.kind,
                            )
                        )
        self.generic_visit(node)

    @staticmethod
    def _first_parse_argument(node: ast.Call) -> ast.expr | None:
        if node.args:
            return node.args[0]
        for kw in node.keywords:
            if kw.arg and kw.arg in _PARSE_ARG_KEYWORDS:
                return kw.value
        return None


class _FormatThenParseCollector(ShallowMethodVisitor):
    """Collect `BOUND-4` format-then-parse sites from every function/method in one module."""

    def __init__(self, parsed_module: ParsedModule) -> None:
        self._module = parsed_module
        self._class_stack: list[str] = []
        self._scope_stack: list[str] = []
        self.sites: list[FormatThenParseSite] = []

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._class_stack.append(node.name)
        self._scope_stack.append(node.name)
        for stmt in node.body:
            self.visit(stmt)
        self._scope_stack.pop()
        self._class_stack.pop()

    def _visit_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        self._scope_stack.append(node.name)
        enclosing_class_symbol = (
            f"{self._module.module_name}.{'.'.join(self._class_stack)}"
            if self._class_stack
            else ""
        )
        scope_symbol = ".".join(self._scope_stack)
        scanner = _FunctionBodyScanner(
            parsed_module=self._module,
            scope_symbol=scope_symbol,
            enclosing_class_symbol=enclosing_class_symbol,
            out=self.sites,
        )
        for stmt in node.body:
            scanner.visit(stmt)
        for stmt in node.body:
            self.visit(stmt)
        self._scope_stack.pop()


class FormatThenParseProjectionFamily(RestatingSiteFamily[FormatThenParseModule]):
    """Per-module compact projection for `BOUND-4` format-then-parse sites."""

    item_type = FormatThenParseModule
    focused_report_local_only = False

    @classmethod
    def sites(cls, parsed_module: ParsedModule) -> Iterator[FormatThenParseSite]:
        if PythonSourcePathPolicy.is_test_path(Path(parsed_module.file_path)):
            return
        if not any(token in parsed_module.source for token in _PARSE_CALL_TOKENS):
            return
        collector = _FormatThenParseCollector(parsed_module)
        collector.visit(parsed_module.module)
        yield from collector.sites


class FormatThenParseDetector(
    CompactClassIndexMultiProjectionDetector,
    IssueDetector,
):
    """Detect `OwnedClass.parse(f"...")` / `.parse("...".join(...))` string roundtrips (BOUND-4)."""

    supports_focused_report_scope = True

    @classmethod
    def focused_context_modules_by_family(
        cls,
        scope_context: FocusedCompactScopeContext,
    ) -> dict[type[CollectedFamily], frozenset[str] | None]:
        has_target_sites = any(
            isinstance(item, FormatThenParseModule) and bool(item.sites)
            for item in scope_context.target_items_by_family.get(
                FormatThenParseProjectionFamily, ()
            )
        )
        has_target_parse_class = any(
            indexed.file_path in scope_context.target_file_paths
            and any(method in _PARSE_METHOD_NAMES for method in indexed.method_names)
            for indexed in scope_context.class_index.classes_by_symbol.values()
        )
        if not has_target_sites and not has_target_parse_class:
            return {}
        if not has_target_parse_class:
            return {FormatThenParseProjectionFamily: scope_context.target_module_names}
        matching = scope_context.target_module_names | frozenset(
            mod_name
            for mod_name, src in scope_context.sources_by_mod.items()
            if any(token in src for token in _PARSE_CALL_TOKENS)
        )
        return {FormatThenParseProjectionFamily: matching}

    module_projection_families = (
        FormatThenParseProjectionFamily,
        CompactModuleClassProjectionFamily,
    )
    finding_spec = finding_spec_template(
        PatternId.FORMAT_THEN_PARSE,
        "Structured values formatted to string solely to parse back into an owned class (BOUND-4)",
        "Formatting in-memory values into an f-string, `str.join`, `str.format`, or concatenation "
        "solely to pass into a same-repository `.parse`/`.from_str` decoder destroys structure "
        "and bypasses the type's structured constructors or parametric factories (Paper1 §2; BOUND-4).",
        "call or declare a structured/parametric constructor on the target class directly instead of formatting and re-parsing a DSL string",
        "call to `.parse`/`.from_str`/`.from_string` on a repository-indexed class with a dynamically assembled string argument",
        (CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.PROVENANCE),
        (ObservationTag.ATTRIBUTE_PROBE,),
    )

    def _findings_from_sites(
        self,
        site_modules: Sequence[FormatThenParseModule],
        headers: Sequence[CompactModuleClassHeader],
        class_index: CompactClassFamilyIndex,
    ) -> list[RefactorFinding]:
        class_resolver = CompactClassReferenceResolver.from_index(
            headers, class_index
        )
        findings: list[RefactorFinding] = []
        for mod in site_modules:
            for site in mod.sites:
                resolved = class_resolver.symbol_for(
                    module_name=site.module_name,
                    reference_parts=site.receiver_parts,
                )
                if not resolved or resolved not in class_index.classes_by_symbol:
                    continue
                if site.enclosing_class_symbol and (
                    resolved == site.enclosing_class_symbol
                    or resolved
                    in class_index.ancestor_symbols(site.enclosing_class_symbol)
                ):
                    continue
                target_decl = class_index.classes_by_symbol[resolved]
                structured_factories = sorted(
                    m
                    for m in target_decl.method_names
                    if not m.startswith("_")
                    and m not in _PARSE_METHOD_NAMES
                    and m.startswith(_FACTORY_PREFIXES)
                )
                factory_hint = (
                    f"; `{target_decl.simple_name}` already exposes structured factories "
                    f"({', '.join(f'`{name}`' for name in structured_factories[:5])})"
                    if structured_factories
                    else ""
                )
                findings.append(
                    self.build_finding(
                        f"`{site.symbol}` builds a {site.assembly_kind} and passes it straight into "
                        f"`{target_decl.qualname}.{site.parse_method}(...)` (`{resolved}`, BOUND-4)"
                        f"{factory_hint} — construct `{target_decl.simple_name}` directly from structured values.",
                        (
                            SourceLocation(
                                site.file_path,
                                site.lineno,
                                site.symbol,
                            ),
                            SourceLocation(
                                target_decl.file_path,
                                target_decl.line,
                                target_decl.qualname,
                            ),
                        ),
                    )
                )
        return findings

    def _findings_from_compact_projection_groups_context(
        self,
        projections_by_family: CompactProjectionGroups,
        context: object | None,
        config: DetectorConfig,
    ) -> list[RefactorFinding]:
        del config
        class_projections = CompactModuleClassProjectionFamily.modules_in(
            projections_by_family
        )
        class_index = CompactClassFamilyIndex.require(context)
        site_modules = FormatThenParseProjectionFamily.modules_in(projections_by_family)
        return self._findings_from_sites(site_modules, class_projections, class_index)

    def detect_focused_report_scope(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
        includes_path: Callable[[Path], bool],
    ) -> list[RefactorFinding]:
        target_modules = tuple(m for m in modules if includes_path(m.path))
        if not target_modules:
            return []
        target_paths = frozenset(m.file_path for m in target_modules)
        has_target_classes = any("class " in m.source for m in target_modules)
        class_index: CompactClassFamilyIndex | None = None
        target_name_tokens: tuple[str, ...] = ()
        if has_target_classes:
            class_index = CompactClassFamilyIndex.from_modules(tuple(modules))
            target_class_names = {
                indexed.simple_name
                for indexed in class_index.classes_by_symbol.values()
                if indexed.file_path in target_paths
            }
            if target_class_names:
                target_name_tokens = tuple(
                    sorted(
                        target_class_names
                        | {
                            m.module_name.rsplit(".", 1)[-1]
                            for m in target_modules
                            if m.module_name
                        }
                    )
                )
        candidate_parsed: list[ParsedModule] = []
        site_modules: list[FormatThenParseModule] = []
        for module in modules:
            is_target = module.file_path in target_paths
            if not is_target and not target_name_tokens:
                continue
            if not any(token in module.source for token in _PARSE_CALL_TOKENS):
                continue
            if not is_target and not any(
                tok in module.source for tok in target_name_tokens
            ):
                continue
            items = tuple(
                item
                for item in collect_family_items(module, FormatThenParseProjectionFamily)
                if item.sites
            )
            if items:
                candidate_parsed.append(module)
                site_modules.extend(items)
        if not site_modules:
            return []
        if class_index is None:
            class_index = CompactClassFamilyIndex.from_modules(tuple(modules))
        headers = CompactModuleClassHeader.from_modules(tuple(candidate_parsed))
        findings = [
            finding
            for finding in self._findings_from_sites(site_modules, headers, class_index)
            if any(loc.file_path in target_paths for loc in finding.evidence)
        ]
        return self._normalize_findings(findings, config)


__all__ = (
    "FormatThenParseDetector",
    "FormatThenParseModule",
    "FormatThenParseProjectionFamily",
    "FormatThenParseSite",
)
