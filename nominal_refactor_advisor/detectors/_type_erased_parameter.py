"""Detector for type-erased `object`/`Any` parameters immediately narrowed by `assert isinstance`."""

from __future__ import annotations

import ast
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

from nominal_refactor_advisor.ast_tools import (
    ParsedModule,
    ParsedModuleSet,
    collect_family_items,
)
from nominal_refactor_advisor.class_index import (
    CompactClassFamilyIndex,
    CompactClassReferenceResolver,
    CompactModuleClassProjection,
    CompactModuleClassProjectionFamily,
)
from nominal_refactor_advisor.detectors._base import (
    CompactClassIndexMultiProjectionDetector,
    CompactProjectionGroups,
    DetectorConfig,
    IssueDetector,
    ShallowMethodVisitor,
    finding_spec_template,
)
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.observation_shapes import RestatingSite
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.refactors.type_erased_parameter import (
    TypeErasedParameterFindingRecipeSynthesizer,
    _function_erased_parameters,
    _is_dunder_name,
    _leading_narrowing_asserts,
)
from nominal_refactor_advisor.restated_fact_observations import (
    RestatingSiteFamily,
    RestatingSiteModule,
)
from nominal_refactor_advisor.source_location import SourceLocation
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag


@dataclass(frozen=True)
class CompactTypeErasedParamSite(RestatingSite):
    """Per-module compact projection of one erased param narrowed at entry by `assert isinstance`."""

    module_name: str
    param_name: str
    annotation_name: str
    assert_line: int
    asserted_type_source: str


@dataclass(frozen=True)
class CompactTypeErasedParamModule(RestatingSiteModule):
    """All erased-parameter narrowing sites collected from one module."""

    sites: tuple[CompactTypeErasedParamSite, ...]


class _AnnotationNameProbe(ast.NodeVisitor):
    """Extract bare annotation `Name.id` without type-checking AST nodes."""

    def __init__(self) -> None:
        self.name = "object"

    def generic_visit(self, node: ast.AST) -> None:
        return

    def visit_Name(self, node: ast.Name) -> None:
        self.name = node.id


class _TypeErasedParamCollector(ShallowMethodVisitor):
    """Collect erased-parameter narrowing asserts from one module without retaining AST nodes."""

    def __init__(self, parsed_module: ParsedModule) -> None:
        self._module = parsed_module
        self._prefix_stack: list[str] = []
        self.sites: list[CompactTypeErasedParamSite] = []

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._prefix_stack.append(node.name)
        for stmt in node.body:
            self.visit(stmt)
        self._prefix_stack.pop()

    def _visit_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        prefix = "".join(f"{part}." for part in self._prefix_stack)
        func_symbol = f"{prefix}{node.name}"
        if not _is_dunder_name(node.name):
            erased = _function_erased_parameters(node)
            if erased:
                for (
                    param_arg,
                    assert_stmt,
                    class_expr,
                ) in _leading_narrowing_asserts(node, erased):
                    ann = param_arg.annotation
                    if ann is None:
                        continue
                    probe = _AnnotationNameProbe()
                    probe.visit(ann)
                    expr_source = ast.unparse(class_expr)
                    self.sites.append(
                        CompactTypeErasedParamSite(
                            file_path=self._module.file_path,
                            lineno=ann.lineno,
                            symbol=f"{func_symbol}.{param_arg.arg}",
                            group=func_symbol,
                            detail=(param_arg.arg, expr_source),
                            module_name=self._module.module_name,
                            param_name=param_arg.arg,
                            annotation_name=probe.name,
                            assert_line=assert_stmt.lineno,
                            asserted_type_source=expr_source,
                        )
                    )
        self._prefix_stack.append(node.name)
        for stmt in node.body:
            self.visit(stmt)
        self._prefix_stack.pop()


class TypeErasedParameterProjectionFamily(
    RestatingSiteFamily[CompactTypeErasedParamModule]
):
    """Per-module compact projection for type-erased parameter narrowing asserts."""

    item_type = CompactTypeErasedParamModule

    @classmethod
    def sites(cls, parsed_module: ParsedModule) -> Iterator[CompactTypeErasedParamSite]:
        source = parsed_module.source
        if "assert" not in source or "isinstance" not in source:
            return
        collector = _TypeErasedParamCollector(parsed_module)
        collector.visit(parsed_module.module)
        yield from collector.sites


class TypeErasedParameterDetector(
    TypeErasedParameterFindingRecipeSynthesizer,
    CompactClassIndexMultiProjectionDetector,
    IssueDetector,
):
    """Detect `param: object|Any` parameters immediately narrowed by `assert isinstance(p, OwnClass)`."""

    supports_focused_report_scope = True
    module_projection_families = (
        TypeErasedParameterProjectionFamily,
        CompactModuleClassProjectionFamily,
    )
    finding_spec = finding_spec_template(
        PatternId.TYPE_ERASED_PARAMETER,
        "Parameter erases its nominal type to object/Any then narrows with assert isinstance (BOUND-1)",
        "Declaring a parameter as `object` or `Any` and immediately asserting `isinstance(param, OwnClass)` hides the real contract from callers and static analysis.",
        "a parameter annotated directly with its declared nominal class and no narrowing assert",
        "non-dunder, non-override function parameter annotated `object`/`Any` narrowed at entry by `assert isinstance(..., OwnClass)`",
        (CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.PROVENANCE),
        (ObservationTag.BRANCH_DISPATCH,),
    )

    def _findings_from_param_modules(
        self,
        param_modules: Sequence[CompactTypeErasedParamModule],
        class_projections: Sequence[CompactModuleClassProjection],
        class_index: CompactClassFamilyIndex,
    ) -> list[RefactorFinding]:
        if not any(mod.sites for mod in param_modules):
            return []
        class_resolver = CompactClassReferenceResolver.from_index(
            class_projections, class_index
        )
        findings: list[RefactorFinding] = []
        for mod in param_modules:
            for site in mod.sites:
                resolved = class_resolver.symbol_for(
                    module_name=site.module_name,
                    reference_parts=tuple(site.asserted_type_source.split(".")),
                )
                if not resolved or resolved not in class_index.classes_by_symbol:
                    continue
                findings.append(
                    self.build_finding(
                        f"`{site.group}` erases parameter `{site.param_name}: "
                        f"{site.annotation_name}` "
                        f"and narrows it with `assert isinstance(..., {site.asserted_type_source})` "
                        f"(`{resolved}`, BOUND-1); declare the nominal type on the signature.",
                        (
                            SourceLocation(
                                site.file_path,
                                site.lineno,
                                site.symbol,
                            ),
                            SourceLocation(
                                site.file_path,
                                site.assert_line,
                                site.group,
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
        param_modules = TypeErasedParameterProjectionFamily.modules_in(
            projections_by_family
        )
        if not any(mod.sites for mod in param_modules):
            return []
        class_projections = CompactModuleClassProjectionFamily.modules_in(
            projections_by_family
        )
        class_index = CompactClassFamilyIndex.require(context)
        return self._findings_from_param_modules(
            param_modules, class_projections, class_index
        )

    def detect_focused_report_scope(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
        includes_path: Callable[[Path], bool],
    ) -> list[RefactorFinding]:
        target_modules = [module for module in modules if includes_path(module.path)]
        if not target_modules:
            return []
        param_modules = tuple(
            projection
            for module in target_modules
            for projection in collect_family_items(
                module, TypeErasedParameterProjectionFamily
            )
        )
        if not any(mod.sites for mod in param_modules):
            return []
        class_projections = tuple(
            projection
            for module in target_modules
            for projection in collect_family_items(
                module, CompactModuleClassProjectionFamily
            )
        )
        class_index = CompactClassFamilyIndex.from_modules(tuple(modules))
        findings = self._findings_from_param_modules(
            param_modules, class_projections, class_index
        )
        return self._normalize_findings(findings, config)


__all__ = (
    "CompactTypeErasedParamModule",
    "CompactTypeErasedParamSite",
    "TypeErasedParameterDetector",
    "TypeErasedParameterProjectionFamily",
)
