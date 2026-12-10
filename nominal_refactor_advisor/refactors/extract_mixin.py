"""Extract named members several classes declare identically into a new mixin.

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
    RestatedDeclarations,
)


@dataclass(frozen=True, kw_only=True)
class ExtractMixinOperation(CreateMixinOperation):
    """Declare `member_names` once on a new mixin and make every class in
    `extracted_from` compose it in place of its own copies.

    `target` is the first class: the mixin's copy of each member is its copy.
    `extracted_from` holds every class, `target` included, and fixes the
    mixin's dataclass shape even on the first step, which composes nobody yet.
    """

    extracted_from: tuple[SourceRewriteTarget, ...] = codemod_payload_field(
        PayloadRecordArrayValueCodec(SourceRewriteTarget)
    )

    def creation(self, snapshot: CodemodSourceSnapshot) -> MixinCreation:
        return snapshot.retained_operation_derivation(
            (self, ExtractMixinOperation.creation),
            lambda: self.proved_creation(snapshot),
        )

    def proved_creation(self, snapshot: CodemodSourceSnapshot) -> MixinCreation:
        """The mixin, once every class declares each member as the first does."""

        classes = tuple(OverlapClass.require(snapshot, target) for target in self.extracted_from)
        anchor = OverlapClass.require(snapshot, self.target)
        if len({each.symbol for each in classes}) < 2:
            raise NeedsInput(
                "extract-mixin needs at least two classes in --from", NeededInput.OPERATION
            )
        NeedsInput.every(
            *(
                lambda restating=restating: RestatedDeclarations.require(
                    snapshot, anchor, restating, self.member_names
                )
                for restating in classes
            )
        )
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
