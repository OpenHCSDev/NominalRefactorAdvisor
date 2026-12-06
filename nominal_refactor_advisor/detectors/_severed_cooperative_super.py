"""Detector for subclass overrides that silently sever an inherited cooperative mixin `super()` chain."""

from __future__ import annotations

from nominal_refactor_advisor.ast_tools import ParsedModuleSet
from nominal_refactor_advisor.detectors._base import (
    DetectorConfig,
    IssueDetector,
    finding_spec_template,
)
from nominal_refactor_advisor.models import RefactorFinding, SourceLocation
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.refactors.severed_cooperative_super import (
    SeveredCooperativeSuperFindingRecipeSynthesizer,
    find_severed_cooperative_supers,
)
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag


class SeveredCooperativeSuperDetector(
    SeveredCooperativeSuperFindingRecipeSynthesizer,
    IssueDetector,
):
    """Detect concrete subclass overrides that sever an inherited pure cooperative mixin `super()` chain."""

    finding_spec = finding_spec_template(
        PatternId.SEVERED_COOPERATIVE_SUPER,
        "Subclass override severs inherited cooperative mixin `super()` chain (IMPL-12)",
        "A class inherits a pure cooperative capability mixin whose method chains through `super()`, "
        "yet overrides that method without invoking `super()` (directly or through a helper) or "
        "delegating to the mixin — silently turning the inherited mixin method into dead code in C3 MRO.",
        "restore cooperative `super()` chaining or move the subclass specialization to a dedicated hook",
        "concrete subclass overriding a method implemented by an inherited cooperative MI mixin without reaching `super()`",
        (CapabilityTag.MRO_ORDERING, CapabilityTag.PROVENANCE),
        (ObservationTag.CLASS_FAMILY,),
    )

    def _collect_findings(
        self, modules: ParsedModuleSet, config: DetectorConfig
    ) -> list[RefactorFinding]:
        del config
        findings: list[RefactorFinding] = []
        for site in find_severed_cooperative_supers(tuple(modules)):
            spec = site.spec
            findings.append(
                self.build_finding(
                    f"`{spec.subclass_qualname}.{spec.method_name}` overrides `{spec.method_name}` "
                    f"without calling `super().{spec.method_name}()` or `{spec.mixin_qualname}.{spec.method_name}()`, "
                    f"silently severing inherited cooperative mixin `{spec.mixin_qualname}` from C3 MRO (IMPL-12).",
                    (
                        SourceLocation(
                            spec.file_path,
                            spec.line,
                            f"{spec.subclass_qualname}.{spec.method_name}",
                        ),
                        SourceLocation(
                            site.mixin_file_path,
                            site.mixin_method_line,
                            f"{spec.mixin_qualname}.{spec.method_name}",
                        ),
                    ),
                )
            )
        return findings


__all__ = ("SeveredCooperativeSuperDetector",)
