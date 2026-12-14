from __future__ import annotations

from abc import abstractmethod
from dataclasses import dataclass
from typing import ClassVar

from nominal_refactor_advisor.codemod_declaration_source import (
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
from nominal_refactor_advisor.codemod_declaration_source import FunctionDecoratorsSourceAuthority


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


@dataclass(frozen=True, kw_only=True)
class DeclarationDecoratorsPayload:
    """Authored decorators shared independently of the declaration target family."""

    decorators_source: str = codemod_payload_field(
        EmptyDefaultStringPayloadValueCodec(), default=""
    )

    replacement_source = AliasProperty[str]("decorators_source")


@dataclass(frozen=True, kw_only=True)
class ReplaceDeclarationDecoratorsOperation(
    DeclarationDecoratorsPayload, DeclarationMutationOperationABC
):
    """Replace class or function decorators while retaining the header and suite."""

    source_authority = FunctionDecoratorsSourceAuthority
