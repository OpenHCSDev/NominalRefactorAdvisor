from __future__ import annotations
from nominal_refactor_advisor.class_families.declarative import declare_record

from abc import abstractmethod
from dataclasses import dataclass
from typing import ClassVar

from nominal_refactor_advisor.codemod_declaration_source import (
    DeclarationDecoratorsSourceAuthority,
    DeclarationRegionSourceAuthority,
)
from nominal_refactor_advisor.codemod_payload import (
    EmptyDefaultStringPayloadValueCodec,
    codemod_payload_field,
)
from nominal_refactor_advisor.codemod_reproof import SourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_source_edits import PhysicalSourceEdit
from nominal_refactor_advisor.descriptor_algebra import AliasProperty


@dataclass(frozen=True, kw_only=True)
class DeclarationMutationOperationABC(SourceReprovedOperation):
    """Source-proved mutation of one named declaration's source region."""

    source_authority: ClassVar[type[DeclarationRegionSourceAuthority]]

    @property
    @abstractmethod
    def replacement_source(self) -> str:
        """Project the leaf operation's declared replacement payload."""

        raise NotImplementedError

    def source_edits_from_snapshot(
        self,
        snapshot: CodemodSourceSnapshot,
    ) -> tuple[PhysicalSourceEdit, ...]:
        _target_identifier, target, node = self.target_node_from_context(snapshot)
        authority = type(self).source_authority(
            node=node,
            source=snapshot.sources_by_file_path[target.file_path],
        )
        return authority.geometry.physical_edits(
            file_path=target.file_path,
            replacements=(authority.replacement(self.replacement_source),),
            rationale=self.rationale
            or f"{self.operation_key()} on {target.qualname!r}.",
        )


DeclarationDecoratorsPayload = declare_record('DeclarationDecoratorsPayload', [('decorators_source', 'str', codemod_payload_field(EmptyDefaultStringPayloadValueCodec(), default=''))], kw_only=True, namespace={'replacement_source': AliasProperty[str]('decorators_source')})


ReplaceDeclarationDecoratorsOperation = declare_record('ReplaceDeclarationDecoratorsOperation', _bases=(DeclarationDecoratorsPayload, DeclarationMutationOperationABC), kw_only=True, namespace={'source_authority': DeclarationDecoratorsSourceAuthority})
