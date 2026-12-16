"""Declarations a composition root's layering places above the code reading them."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from nominal_refactor_advisor.ast_tools import (
    CollectedFamily,
    CollectedFamilyCacheContext,
    ParsedModuleSet,
    ScanCache,
)
from nominal_refactor_advisor.source_identity import ModuleNameSite
from nominal_refactor_advisor.composition_layering import (
    CompositionLayeringModuleFacts,
    CompositionLayeringModuleFamily,
    CompositionRootLayering,
    LayerRead,
)
from nominal_refactor_advisor.declared_root import DeclaredRoot
from nominal_refactor_advisor.detectors._base import (
    CompactProjectionCandidateDetector,
    DetectorConfig,
    FocusedCompactScopeContext,
    finding_spec_template,
)
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.refactors.hidden_import_cuts import LayeringViolationFindingRecipeSynthesizer
from nominal_refactor_advisor.source_location import SourceLocation
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag


@dataclass(frozen=True)
class LayeringViolationCandidate(ModuleNameSite):
    """One misplaced declaration, where it is declared, each read of it from
    below, and the lowest layer holding every reader."""

    reads: tuple[LayerRead, ...]
    home: str | None

    def home_layer_sentence(self):
        """Describe the home layer for this layering candidate."""
        return f'; its home is the `{self.home}` layer.' if self.home is not None else '; no layer below every reader loads every one of them.'


@ScanCache.cached
def _layering_projections(
    modules: ParsedModuleSet,
) -> tuple[CompositionLayeringModuleFacts, ...]:
    CollectedFamilyCacheContext.preload_family_batches(
        modules.modules, CompositionLayeringModuleFamily
    )
    return tuple(
        fact
        for module in modules
        for fact in module.family_batch(CompositionLayeringModuleFamily).items
    )


class LayeringViolationDetector(
    LayeringViolationFindingRecipeSynthesizer,
    CompactProjectionCandidateDetector[
        CompositionLayeringModuleFacts,
        LayeringViolationCandidate,
    ],
):
    """A declaration only a higher service loads, read by code a lower one loads."""

    module_projection_family = CompositionLayeringModuleFamily
    candidate_type = LayeringViolationCandidate
    supports_focused_report_scope = True

    @classmethod
    def focused_context_modules_by_family(
        cls,
        scope_context: FocusedCompactScopeContext,
    ) -> dict[type[CollectedFamily], frozenset[str] | None] | None:
        if not scope_context.roots or not DeclaredRoot.composition_roots_for(
            scope_context.roots[0]
        ):
            return {}
        return None
    finding_spec = finding_spec_template(
        PatternId.LAYERING_VIOLATION,
        "A declaration sits above the composition-root layer that reads it",
        "The composition root builds this service from the services it hands it, and code a service it is built on loads reads this declaration: through a hidden import, or because the declaration shares the higher service's module.",
        "the declaration in a module of the lowest layer that loads every module reading it",
        "a declared composition root's constructor arguments and each service's load closure",
        (CapabilityTag.PROVENANCE,),
        (ObservationTag.PARTIAL_VIEW,),
    )

    def detect(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
    ) -> list[RefactorFinding]:
        if not modules or not DeclaredRoot.composition_roots_for(modules[0].path):
            return []
        projections = _layering_projections(modules)
        return self._normalize_findings(
            self._findings_from_compact_projections(projections, config),
            config,
        )

    def detect_focused_report_scope(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
        includes_path: Callable[[Path], bool],
    ) -> list[RefactorFinding]:
        if not modules or not DeclaredRoot.composition_roots_for(modules[0].path):
            return []
        findings = self.detect(modules, config)
        return [
            finding
            for finding in findings
            if any(includes_path(Path(ev.file_path)) for ev in finding.evidence)
        ]

    def _candidates_from_compact_projections(
        self,
        projections: Sequence[CompositionLayeringModuleFacts],
        config: DetectorConfig,
    ) -> tuple[LayeringViolationCandidate, ...]:
        del config
        layering = CompositionRootLayering.from_module_facts(projections)
        if not layering.reads:
            return ()
        paths = {projection.module_name: projection.file_path for projection in projections}
        named = {(read.location, read.declaration[0]) for read in layering.reads if read.declaration[1] is not None}
        candidates: list[LayeringViolationCandidate] = []
        for (module, name), reads in sorted(layering.by_declaration.items(), key=lambda item: (item[0][0], item[0][1] or "")):
            if name is None and all((read.location, module) in named for read in reads):
                continue
            file_path = paths.get(module)
            if file_path is None:
                continue
            home = layering.home((module, name))
            candidates.append(
                LayeringViolationCandidate(
                    module,
                    name or module,
                    file_path,
                    1 if name is None or (line := layering.bindings.lineno((module, name))) is None else line,
                    reads,
                    None if home is None else home[1],
                )
            )
        return tuple(candidates)

    def _finding_for_candidate(self, candidate: LayeringViolationCandidate) -> RefactorFinding:
        layers = sorted({f"`{read.lower}` (below `{read.higher}`)" for read in candidate.reads})
        return self.build_finding(
            f"`{candidate.module if candidate.name == candidate.module else f'{candidate.module}.{candidate.name}'}` is read from {', '.join(layers)} at "
            + ", ".join(f"{read.location} {read.symbol}".rstrip() for read in candidate.reads)
            + (
                candidate.home_layer_sentence()
            ),
            (
                SourceLocation(candidate.file_path, candidate.lineno, candidate.name),
                *(SourceLocation(read.file_path, read.lineno, read.symbol or read.reader) for read in candidate.reads),
            ),
        )


__all__ = ("LayeringViolationCandidate", "LayeringViolationDetector")
