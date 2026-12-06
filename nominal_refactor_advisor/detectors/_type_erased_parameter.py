"""Detector for type-erased `object`/`Any` parameters immediately narrowed by `assert isinstance`."""

from __future__ import annotations

import ast

from nominal_refactor_advisor.ast_tools import ParsedModuleSet
from nominal_refactor_advisor.class_index import (
    CompactClassFamilyIndex,
    CompactClassReferenceResolver,
    CompactModuleClassHeader,
)
from nominal_refactor_advisor.detectors._base import (
    DetectorConfig,
    IssueDetector,
    finding_spec_template,
)
from nominal_refactor_advisor.models import RefactorFinding, SourceLocation
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.refactors.type_erased_parameter import (
    TypeErasedParameterFindingRecipeSynthesizer,
    find_type_erased_parameters_in_module,
)
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag


class TypeErasedParameterDetector(
    TypeErasedParameterFindingRecipeSynthesizer,
    IssueDetector,
):
    """Detect `param: object|Any` parameters immediately narrowed by `assert isinstance(p, OwnClass)`."""

    finding_spec = finding_spec_template(
        PatternId.TYPE_ERASED_PARAMETER,
        "Parameter erases its nominal type to object/Any then narrows with assert isinstance (BOUND-1)",
        "Declaring a parameter as `object` or `Any` and immediately asserting `isinstance(param, OwnClass)` hides the real contract from callers and static analysis.",
        "a parameter annotated directly with its declared nominal class and no narrowing assert",
        "non-dunder, non-override function parameter annotated `object`/`Any` narrowed at entry by `assert isinstance(..., OwnClass)`",
        (CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.PROVENANCE),
        (ObservationTag.BRANCH_DISPATCH,),
    )

    def _collect_findings(
        self, modules: ParsedModuleSet, config: DetectorConfig
    ) -> list[RefactorFinding]:
        del config
        parsed_tuple = tuple(modules)
        headers = CompactModuleClassHeader.from_modules(parsed_tuple)
        class_index = CompactClassFamilyIndex.from_modules(parsed_tuple)
        class_resolver = CompactClassReferenceResolver.from_index(headers, class_index)
        findings: list[RefactorFinding] = []
        for module in parsed_tuple:
            for site in find_type_erased_parameters_in_module(
                module, class_index, class_resolver
            ):
                findings.append(
                    self.build_finding(
                        f"`{site.function_symbol}` erases parameter `{site.param_name}: "
                        f"{site.annotation.id if isinstance(site.annotation, ast.Name) else 'object'}` "
                        f"and narrows it with `assert isinstance(..., {site.asserted_type_source})` "
                        f"(`{site.resolved_class_symbol}`, BOUND-1); declare the nominal type on the signature.",
                        (
                            SourceLocation(
                                site.file_path,
                                site.annotation.lineno,
                                f"{site.function_symbol}.{site.param_name}",
                            ),
                            SourceLocation(
                                site.file_path,
                                site.assert_stmt.lineno,
                                site.function_symbol,
                            ),
                        ),
                    )
                )
        return findings


__all__ = ("TypeErasedParameterDetector",)
