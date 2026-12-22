from __future__ import annotations
from dataclasses import dataclass
from typing import Self
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.refactors.class_overlap import CreateMixinOperation, MixinCreation, MovedClosure, OverlapClass

@dataclass(frozen=True, kw_only=True)
class ExtractMixinOperation(CreateMixinOperation):
    extracted_from: tuple[SourceRewriteTarget, ...]
    @classmethod
    def from_sources(cls, *, sources: tuple[SourceRewriteTarget, ...], member_names: tuple[str, ...], mixin_name: str, docstring: str, home_module: str | None=None, kwargify_callers: bool=False, partial: bool=False) -> Self:
        if not sources: raise ValueError('extract-mixin needs at least one source class')
        return cls(target=sources[0], member_names=member_names, mixin_name=mixin_name, docstring=docstring, composers=sources, extracted_from=sources, home_module=home_module, kwargify_callers=kwargify_callers, partial=partial)
    def _partial_candidates(self) -> tuple[SourceRewriteTarget, ...]: return self.extracted_from
    def _with_partial_subset(self, subset: tuple[SourceRewriteTarget, ...]) -> ExtractMixinOperation: return ExtractMixinOperation.from_sources(sources=subset, member_names=self.member_names, mixin_name=self.mixin_name, docstring=self.docstring, home_module=self.home_module, kwargify_callers=self.kwargify_callers, partial=False)
    def creation(self, snapshot: CodemodSourceSnapshot) -> MixinCreation: return snapshot.retained_operation_derivation((self, ExtractMixinOperation.creation), lambda: self.proved_creation(snapshot))
    def proved_creation(self, snapshot: CodemodSourceSnapshot) -> MixinCreation:
        NeedsInput.fail_if(self.target not in self.extracted_from, 'extract-mixin sources must include its anchor', NeededInput.OPERATION)
        return MixinCreation.require_for_composers(snapshot, self.target, self.member_names, self.mixin_name, self.docstring, tuple((each.symbol for each in tuple((OverlapClass.require(snapshot, target) for target in self.extracted_from)))))
    def moved_with(self, snapshot: CodemodSourceSnapshot, mixin: SourceRewriteTarget) -> tuple[str, ...]:
        return snapshot.retained_operation_derivation((self, ExtractMixinOperation.moved_with), lambda: MovedClosure.of_roots(self.relocation_state(snapshot), OverlapClass.require(snapshot, self.target).file_path, (self.mixin_name,)).qualnames)
