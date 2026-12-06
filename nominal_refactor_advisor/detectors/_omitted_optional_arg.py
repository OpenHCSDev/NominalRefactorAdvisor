"""Detector for class/static capability helper calls omitting an already-bound `= None` kwarg."""

from __future__ import annotations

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
from nominal_refactor_advisor.refactors.omitted_optional_arg import (
    OmittedOptionalArgFindingRecipeSynthesizer,
    OptionalKwargMethodCatalog,
    find_omitted_optional_args_in_module,
)
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag


class OmittedOptionalCapabilityArgDetector(
    OmittedOptionalArgFindingRecipeSynthesizer,
    IssueDetector,
):
    """Detect calls to class/static helpers that omit an already-bound `*, param=None` kwarg."""

    finding_spec = finding_spec_template(
        PatternId.OMITTED_OPTIONAL_CAPABILITY_ARG,
        "Class capability call omits optional kwarg already bound in caller scope (IMPL-12)",
        "Calling a class/static capability helper without forwarding an optional `= None` keyword argument that is already bound locally or on `self` silently degrades behavior to the fallback path.",
        "either pass the already-bound argument explicitly or derive the capability on the receiver base class",
        "class-resolved `@classmethod`/`@staticmethod` call omitting a keyword-only `= None` parameter already definitely bound in the caller",
        (CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.PROVENANCE),
        (ObservationTag.METHOD_ROLE,),
    )

    def _collect_findings(
        self, modules: ParsedModuleSet, config: DetectorConfig
    ) -> list[RefactorFinding]:
        del config
        parsed_tuple = tuple(modules)
        headers = CompactModuleClassHeader.from_modules(parsed_tuple)
        class_index = CompactClassFamilyIndex.from_modules(parsed_tuple)
        class_resolver = CompactClassReferenceResolver.from_index(headers, class_index)
        catalog = OptionalKwargMethodCatalog.from_modules(parsed_tuple)
        findings: list[RefactorFinding] = []
        for module in parsed_tuple:
            for site in find_omitted_optional_args_in_module(
                module, catalog, class_index, class_resolver
            ):
                findings.append(
                    self.build_finding(
                        f"`{site.caller_symbol}` calls `{site.callee.method_name}` on "
                        f"`{site.callee.owner_symbol}` without `{site.omitted_param}={site.binding_source}` "
                        f"even though `{site.binding_source}` is already bound in scope (IMPL-12); "
                        f"forward `{site.omitted_param}={site.binding_source}` or derive it on the receiver.",
                        (
                            SourceLocation(
                                site.caller_file_path,
                                site.call_line,
                                f"{site.caller_symbol}.{site.omitted_param}",
                            ),
                            SourceLocation(
                                site.callee.owner_file_path,
                                site.callee.owner_line,
                                f"{site.callee.owner_symbol}.{site.callee.method_name}",
                            ),
                        ),
                    )
                )
        return findings


__all__ = ("OmittedOptionalCapabilityArgDetector",)
