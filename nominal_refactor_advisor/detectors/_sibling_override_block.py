"""Detector for repeated chained 2-statement computation blocks across sibling method overrides."""

from __future__ import annotations

from nominal_refactor_advisor.ast_tools import ParsedModuleSet
from nominal_refactor_advisor.detectors._base import (
    DetectorConfig,
    IssueDetector,
    finding_spec_template,
)
from nominal_refactor_advisor.models import RefactorFinding, SourceLocation
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.refactors.sibling_override_block import (
    SiblingOverrideBlockFindingRecipeSynthesizer,
    find_sibling_override_blocks,
)
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag


class SiblingOverrideBlockDetector(
    SiblingOverrideBlockFindingRecipeSynthesizer,
    IssueDetector,
):
    """Detect >=2 sibling overrides repeating an identical chained 2-statement computation block."""

    finding_spec = finding_spec_template(
        PatternId.SIBLING_OVERRIDE_BLOCK,
        "Sibling overrides repeat identical chained computation block (IMPL-12)",
        "Two or more independent subclasses overriding the same inherited method repeat an "
        "identical chained multi-statement computation producing one local output from method "
        "parameters — a missing shared helper or capability mixin (Paper1 Theorem 4.6).",
        "extract the repeated computation once onto the declaring ancestor or a shared capability mixin",
        "independent sibling overrides of one ancestor method containing an identical chained 2-statement assignment block",
        (CapabilityTag.MRO_ORDERING, CapabilityTag.PROVENANCE),
        (ObservationTag.CLASS_FAMILY,),
    )

    def _collect_findings(
        self, modules: ParsedModuleSet, config: DetectorConfig
    ) -> list[RefactorFinding]:
        del config
        findings: list[RefactorFinding] = []
        for site in find_sibling_override_blocks(tuple(modules)):
            siblings_str = ", ".join(f"`{occ.class_qualname}`" for occ in site.occurrences)
            evidence = (
                *(
                    SourceLocation(
                        occ.file_path,
                        occ.first_stmt_line,
                        f"{occ.class_qualname}.{occ.method_name}",
                    )
                    for occ in site.occurrences
                ),
                SourceLocation(
                    site.ancestor_file_path,
                    site.ancestor_line,
                    f"{site.ancestor_qualname}.{site.method_name}",
                ),
            )
            findings.append(
                self.build_finding(
                    f"{siblings_str} each repeat the same chained `{site.output_var}` computation "
                    f"inside `{site.ancestor_qualname}.{site.method_name}` (IMPL-12); extract it "
                    f"once onto `{site.ancestor_qualname}` or a shared capability mixin.",
                    evidence,
                )
            )
        return findings


__all__ = ("SiblingOverrideBlockDetector",)
