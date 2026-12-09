from __future__ import annotations

import ast
import re
from dataclasses import dataclass

from nominal_refactor_advisor.codemod_imports import ModuleImportMutation
from nominal_refactor_advisor.codemod_payload import (
    RequiredStringPayloadValueCodec,
    codemod_payload_field,
)
from nominal_refactor_advisor.codemod_reproof import SourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_source_edits import (
    NominalSourceEdit,
    SourceTextGeometry,
    SourceTextSpanReplacement,
)
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.refactors.source_insertion import DeclaredNameImport


@dataclass(frozen=True, kw_only=True)
class InheritDeclaredContractOperation(SourceReprovedOperation, DeclaredNameImport):
    """Add a stateless production ABC base class onto a conforming test class."""

    contract_file_path: str = codemod_payload_field(RequiredStringPayloadValueCodec())
    contract_name: str = codemod_payload_field(RequiredStringPayloadValueCodec())

    def source_edits_from_snapshot(
        self,
        snapshot: CodemodSourceSnapshot,
    ) -> tuple[NominalSourceEdit, ...]:
        _target_identifier, target_digest, node = self.target_node_from_context(
            snapshot
        )
        if not isinstance(node, ast.ClassDef):
            raise NeedsInput(
                f"target {target_digest.qualname!r} is not a class declaration",
                NeededInput.PROOF,
            )
        if node.bases or node.keywords:
            raise NeedsInput(
                f"class {node.name!r} already declares bases or class keywords",
                NeededInput.SOURCE_CHANGE,
            )
        source_path = target_digest.file_path
        import_edits = self._import_edits(snapshot, source_path)
        header_edit = self._class_header_edit(snapshot, source_path, node)
        return (*import_edits, header_edit)

    def _import_edits(
        self,
        snapshot: CodemodSourceSnapshot,
        source_path: str,
    ) -> tuple[ModuleImportMutation, ...]:
        if source_path == self.contract_file_path:
            return ()
        return self.declared_name_import_edits(
            snapshot,
            source_path,
            self.contract_name,
            self.scanned_import_source(
                snapshot, source_path, self.contract_file_path, self.contract_name
            ),
            self.rationale_text(f"Import declared contract `{self.contract_name}`."),
        )

    def _class_header_edit(
        self,
        snapshot: CodemodSourceSnapshot,
        source_path: str,
        node: ast.ClassDef,
    ) -> NominalSourceEdit:
        source_text = snapshot.sources_by_file_path[source_path]
        geometry = SourceTextGeometry(source_text)
        line_start, line_end = geometry.line_span_offsets(node.lineno, node.lineno)
        line_text = source_text[line_start:line_end]
        pattern = re.compile(rf"^(\s*class\s+{re.escape(node.name)})(?:\(\s*\))?:")
        matched = pattern.match(line_text)
        if matched is None:
            raise NeedsInput(
                f"could not locate single-line class header for `{node.name}` at "
                f"{source_path}:{node.lineno}",
                NeededInput.PROOF,
            )
        replacement = SourceTextSpanReplacement.from_offsets(
            start_offset=line_start,
            end_offset=line_start + matched.end(),
            replacement_source=f"{matched.group(1)}({self.contract_name}):",
        )
        return geometry.nominal_edit(
            file_path=source_path,
            replacements=(replacement,),
            rationale=self.rationale_text(
                f"Inherit declared production contract `{self.contract_name}` on `{node.name}`."
            ),
        )
