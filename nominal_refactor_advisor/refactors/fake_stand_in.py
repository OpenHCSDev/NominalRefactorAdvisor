from __future__ import annotations

import ast
import re
from dataclasses import dataclass

from nominal_refactor_advisor.codemod_imports import (
    ImportBoundNameProjection,
    ModuleImportMutation,
)
from nominal_refactor_advisor.codemod_payload import (
    RequiredStringPayloadValueCodec,
    codemod_payload_field,
)
from nominal_refactor_advisor.codemod_reproof import SourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.codemod_source_edits import (
    NominalSourceEdit,
    SourceTextGeometry,
    SourceTextSpanReplacement,
)
from nominal_refactor_advisor.lexical_bindings import LEXICAL_SCOPE_BINDING_AUTHORITY
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.refactors.source_insertion import EnsureImportOperation


@dataclass(frozen=True, kw_only=True)
class InheritDeclaredContractOperation(SourceReprovedOperation):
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
        module_node = snapshot.module_nodes_by_file_path[source_path]
        import_edits = self._import_edits(snapshot, source_path, module_node)
        header_edit = self._class_header_edit(snapshot, source_path, node)
        return (*import_edits, header_edit)

    def _import_edits(
        self,
        snapshot: CodemodSourceSnapshot,
        source_path: str,
        module_node: ast.Module,
    ) -> tuple[ModuleImportMutation, ...]:
        if source_path == self.contract_file_path:
            return ()
        import_source = snapshot.module_import_graph.import_source(
            importing_file_path=source_path,
            imported_file_path=self.contract_file_path,
            imported_name=self.contract_name,
        )
        if import_source is None:
            raise NeedsInput(
                f"cannot derive a clean import for `{self.contract_name}` from "
                f"{self.contract_file_path}",
                NeededInput.SOURCE_CHANGE,
            )
        if snapshot.module_import_graph.import_would_create_cycle(
            importing_file_path=source_path,
            imported_file_path=self.contract_file_path,
        ):
            raise NeedsInput(
                f"importing `{self.contract_name}` into {source_path} would create an import cycle",
                NeededInput.SOURCE_CHANGE,
            )
        if self._already_imported_identically(module_node, source_path, import_source):
            return ()
        return EnsureImportOperation(
            target=SourceRewriteTarget(file_path=source_path),
            import_source=import_source,
            rationale=self.rationale_text(
                f"Import declared contract `{self.contract_name}`."
            ),
        ).source_edits(snapshot)

    def _already_imported_identically(
        self,
        module_node: ast.Module,
        source_path: str,
        expected_import_source: str,
    ) -> bool:
        for statement in module_node.body:
            if isinstance(statement, (ast.Import, ast.ImportFrom)):
                if any(alias.name == "*" for alias in statement.names):
                    raise NeedsInput(
                        f"star import in {source_path} prevents proving `{self.contract_name}` binding",
                        NeededInput.SOURCE_CHANGE,
                    )
                for name, source in ImportBoundNameProjection(statement).name_sources():
                    if name == self.contract_name:
                        if source == expected_import_source:
                            return True
                        raise NeedsInput(
                            f"`{self.contract_name}` already has an incompatible binding in {source_path}",
                            NeededInput.SOURCE_CHANGE,
                        )
            elif self.contract_name in LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names(
                (statement,)
            ):
                raise NeedsInput(
                    f"`{self.contract_name}` already has a local binding in {source_path}",
                    NeededInput.SOURCE_CHANGE,
                )
        return False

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
