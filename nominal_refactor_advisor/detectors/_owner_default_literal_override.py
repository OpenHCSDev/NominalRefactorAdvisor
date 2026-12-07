"""Detector for bare-literal call-site overrides of owner class default constants."""

from __future__ import annotations

from nominal_refactor_advisor.ast_tools import ParsedModuleSet
from nominal_refactor_advisor.detectors._base import (
    DetectorConfig,
    IssueDetector,
    finding_spec_template,
)
from nominal_refactor_advisor.models import RefactorFinding, SourceLocation
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.refactors.owner_default_literal_override import (
    OwnerDefaultLiteralOverrideFindingRecipeSynthesizer,
    find_owner_default_literal_overrides,
)
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag


class OwnerDefaultLiteralOverrideDetector(
    OwnerDefaultLiteralOverrideFindingRecipeSynthesizer,
    IssueDetector,
):
    """Detect consumer constructor calls passing bare scalar literals for owner-defaulted kwargs."""

    finding_spec = finding_spec_template(
        PatternId.OWNER_DEFAULT_LITERAL_OVERRIDE,
        "Call site passes bare scalar literal for owner-defaulted parameter (TIME-7)",
        "Passing a bare scalar literal for a parameter whose default is owned by an `ALL_CAPS` "
        "class constant either copies the owner default or silently overrides the owner's "
        "invariant from a consumer call site (TIME-7 / Paper1 Theorem 4.13).",
        "drop the redundant literal or declare a named constant/policy on the owning class",
        "constructor call passing a bare scalar literal for a keyword parameter bound to an owner `ALL_CAPS` class constant",
        (CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.PROVENANCE),
        (ObservationTag.METHOD_ROLE,),
    )

    def _collect_findings(
        self, modules: ParsedModuleSet, config: DetectorConfig
    ) -> list[RefactorFinding]:
        del config
        findings: list[RefactorFinding] = []
        for site in find_owner_default_literal_overrides(tuple(modules)):
            owner = site.owner_default
            if site.matches_owner_default:
                message = (
                    f"`{site.caller_symbol}` passes redundant `{owner.param_name}={site.arg_repr}` "
                    f"duplicating `{owner.owner_qualname}.{owner.constant_name} = {owner.literal_repr}` "
                    f"(TIME-7); drop the argument so the caller inherits the owner's default."
                )
            else:
                message = (
                    f"`{site.caller_symbol}` passes bare literal `{owner.param_name}={site.arg_repr}` "
                    f"silently overriding `{owner.owner_qualname}.{owner.constant_name} = {owner.literal_repr}` "
                    f"(TIME-7 / Paper1 Thm 4.13); inherit the owner's default or declare a named constant/policy on `{owner.owner_qualname}`."
                )
            findings.append(
                self.build_finding(
                    message,
                    (
                        SourceLocation(
                            site.call_file_path,
                            site.call_line,
                            f"{site.caller_symbol}:{owner.param_name}",
                        ),
                        SourceLocation(
                            owner.owner_file_path,
                            owner.constant_line,
                            f"{owner.owner_qualname}.{owner.constant_name}",
                        ),
                    ),
                )
            )
        return findings


__all__ = ("OwnerDefaultLiteralOverrideDetector",)
