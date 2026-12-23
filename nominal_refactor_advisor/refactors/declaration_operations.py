from __future__ import annotations
from abc import abstractmethod
from dataclasses import dataclass
from typing import ClassVar
from nominal_refactor_advisor.codemod_declaration_source import DeclarationDecoratorsSourceAuthority, DeclarationRegionSourceAuthority
from nominal_refactor_advisor.codemod_payload import EmptyDefaultStringPayloadValueCodec, codemod_payload_field
from nominal_refactor_advisor.codemod_reproof import SourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_source_edits import PhysicalSourceEdit
from nominal_refactor_advisor.descriptor_algebra import AliasProperty

@dataclass(frozen=True, kw_only=True)
class DeclarationMutationOperationABC(SourceReprovedOperation):
    source_authority: ClassVar[type[DeclarationRegionSourceAuthority]]
    @property
    @abstractmethod
    def replacement_source(self) -> str: raise NotImplementedError
    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[PhysicalSourceEdit, ...]:
        _target_identifier, target, node = self.target_node_from_context(snapshot)
        return (authority := type(self).source_authority(node=node, source=snapshot.sources_by_file_path[target.file_path])).geometry.physical_edits(file_path=target.file_path, replacements=(authority.replacement(self.replacement_source),), rationale=self.rationale or f'{self.operation_key()} on {target.qualname!r}.')

@dataclass(frozen=True, kw_only=True)
class DeclarationDecoratorsPayload:
    decorators_source: str = codemod_payload_field(EmptyDefaultStringPayloadValueCodec(), default='')
    replacement_source = AliasProperty[str]('decorators_source')
@dataclass(frozen=True, kw_only=True)
class ReplaceDeclarationDecoratorsOperation(DeclarationDecoratorsPayload, DeclarationMutationOperationABC):
    source_authority = DeclarationDecoratorsSourceAuthority
