"""Extract named members from one anchor and any identical peers into a new mixin.

The verdict-driven `CreateMixinOperation` creates a mixin from a block the
class-overlap scan found and composes it into the classes the scan picked.
`ExtractMixinOperation` is the same three proved steps with the block and the
classes named by the caller: the mixin is declared beside the first class
(`MixinCreation`, which picks its dataclass options and `kw_only`), moved to the
named module when that is another one (`relocation_to`), then each class
composes it (`ComposeExistingClassOperation`: C3 order, every member's owner,
field order and keyword construction proved per class). Before any step the
members must be one declaration in every class (`RestatedDeclarations`), which
refuses naming the first member that differs. A mixin moved to another module
carries the declarations of the first class's module it reads (`MovedClosure`),
so it never imports back from the module that composes it; whatever else the
move must import, the move proves acyclic or refuses naming the cycle.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Self

from nominal_refactor_advisor.codemod_payload import (
    PayloadRecordArrayValueCodec,
    codemod_payload_field,
)
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.refactors.class_overlap import (
    CreateMixinOperation,
    MixinCreation,
    MovedClosure,
    OverlapClass,
)


@dataclass(frozen=True, kw_only=True)
class ExtractMixinOperation(CreateMixinOperation):
    """Declare selected members on a new mixin and compose it into their sources.

    One source needs member-movement and composition proofs, not a second copy.
    Additional sources must declare the selected members identically.

    `target` is the first class: the mixin's copy of each member is its copy.
    `extracted_from` holds every class, `target` included, and fixes the
    mixin's dataclass shape even on the first step, which composes nobody yet.
    """

    extracted_from: tuple[SourceRewriteTarget, ...] = codemod_payload_field(
        PayloadRecordArrayValueCodec(SourceRewriteTarget)
    )

    @classmethod
    def from_sources(
        cls,
        *,
        sources: tuple[SourceRewriteTarget, ...],
        member_names: tuple[str, ...],
        mixin_name: str,
        docstring: str,
        home_module: str | None = None,
        kwargify_callers: bool = False,
        partial: bool = False,
    ) -> Self:
        """Select the real anchor and every composer once, for CLI and SDK calls."""

        if not sources:
            raise ValueError("extract-mixin needs at least one source class")
        return cls(
            target=sources[0],
            member_names=member_names,
            mixin_name=mixin_name,
            docstring=docstring,
            composers=sources,
            extracted_from=sources,
            home_module=home_module,
            kwargify_callers=kwargify_callers,
            partial=partial,
        )

    def _partial_candidates(self) -> tuple[SourceRewriteTarget, ...]:
        return self.extracted_from

    def _with_partial_subset(
        self, subset: tuple[SourceRewriteTarget, ...]
    ) -> ExtractMixinOperation:
        return ExtractMixinOperation.from_sources(
            sources=subset,
            member_names=self.member_names,
            mixin_name=self.mixin_name,
            docstring=self.docstring,
            home_module=self.home_module,
            kwargify_callers=self.kwargify_callers,
            partial=False,
        )

    def creation(self, snapshot: CodemodSourceSnapshot) -> MixinCreation:
        return snapshot.retained_operation_derivation(
            (self, ExtractMixinOperation.creation),
            lambda: self.proved_creation(snapshot),
        )

    def proved_creation(self, snapshot: CodemodSourceSnapshot) -> MixinCreation:
        """Prove the anchor's movement and every additional source's equivalence."""

        if self.target not in self.extracted_from:
            raise NeedsInput(
                "extract-mixin sources must include its anchor", NeededInput.OPERATION
            )
        classes = tuple(OverlapClass.require(snapshot, target) for target in self.extracted_from)
        return MixinCreation.require_for_composers(
            snapshot,
            self.target,
            self.member_names,
            self.mixin_name,
            self.docstring,
            tuple(each.symbol for each in classes),
        )

    def moved_with(
        self, snapshot: CodemodSourceSnapshot, mixin: SourceRewriteTarget
    ) -> tuple[str, ...]:
        """The mixin and every declaration of the first class's module it reads."""

        del mixin
        return snapshot.retained_operation_derivation(
            (self, ExtractMixinOperation.moved_with),
            lambda: MovedClosure.of_roots(
                self.relocation_state(snapshot),
                OverlapClass.require(snapshot, self.target).file_path,
                (self.mixin_name,),
            ).qualnames,
        )
