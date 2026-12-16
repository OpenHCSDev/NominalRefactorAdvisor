"""Document-bound correspondence of actual source reads, not execution equivalence."""

from __future__ import annotations

import ast
from collections.abc import Iterable
from dataclasses import dataclass
from functools import cached_property
from typing import cast


from nominal_refactor_advisor.codemod_runtime import CodemodDocumentSimulationCarrier
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget

from nominal_refactor_advisor.codemod_source_edits import (
    SourceRetainedSpanIndex,
    SourceTargetEditor,
    SourceTextGeometry,
    SourceTextSpan,
)
from nominal_refactor_advisor.collection_algebra import UniqueIdentityIndexAuthority
from nominal_refactor_advisor.product_flow import (
    SourceFlowOperation,
    SourceProductFlowProjection,
)
from nominal_refactor_advisor.source_geometry import SourceByteSpan




@dataclass(frozen=True)
class SourceReadCorrespondence(CodemodDocumentSimulationCarrier):
    """Join retained reads and calls without transferring execution admission."""

    before: SourceProductFlowProjection
    after: SourceProductFlowProjection
    def corresponding_calls(
        self,
        operations: Iterable[SourceFlowOperation],
    ) -> tuple[SourceFlowOperation, ...]:
        """Retain whole original calls without transferring execution admission."""
        operations = tuple(operations)
        for operation in operations:
            if (
                not isinstance(operation.node, ast.Call)
                or self.before.call_operation(
                    SourceByteSpan.require_node(operation.node)
                )
                is not operation
            ):
                raise ValueError(
                    "Call correspondence requires an original canonical call"
                )
        spans = self.retained_span_index.project(
            SourceTextSpan(*self.before_geometry.required_node_offsets(operation.node))
            for operation in operations
        )
        corresponding = []
        for span in spans:
            operation = self.after_calls_by_span.get(span)
            if operation is None:
                raise ValueError("Retained text has no unique corresponding call")
            canonical = self.after.call_operation(
                SourceByteSpan.require_node(operation.node)
            )
            if canonical is not operation:
                raise ValueError("Retained call has no original operation association")
            corresponding.append(operation)
        return tuple(corresponding)

    @cached_property
    def after_calls_by_span(self) -> dict[SourceTextSpan, SourceFlowOperation]:
        return UniqueIdentityIndexAuthority.unambiguous_declarations_by_handle(
            self.after.call_operations_by_span.values(),
            lambda operation: SourceTextSpan(
                *self.after_geometry.required_node_offsets(operation.node)
            ),
        )

    @cached_property
    def after_reads_by_span(self) -> dict[SourceTextSpan, ast.AST]:
        return UniqueIdentityIndexAuthority.unambiguous_declarations_by_handle(
            self.after.reference_reads_by_node,
            lambda node: SourceTextSpan(
                *self.after_geometry.required_node_offsets(node)
            ),
        )

    def corresponding_reads(self, nodes: Iterable[ast.expr]) -> tuple[ast.expr, ...]:
        """Project an ordered batch without substituting coordinate lookalikes."""
        nodes = tuple(nodes)
        for node in nodes:
            if node not in self.before.reference_reads_by_node:
                raise ValueError(
                    "Read correspondence requires an original canonical read"
                )
            read = self.before.reference_reads_by_node[node]
            self.before.source_operation(read.context, read.use)
        spans = self.retained_span_index.project(
            (
                SourceTextSpan(*self.before_geometry.required_node_offsets(node))
                for node in nodes
            ),
        )
        corresponding = []
        for original, span in zip(nodes, spans, strict=True):
            node = self.after_reads_by_span.get(span)
            if node is None or type(node) is not type(original):
                raise ValueError("Retained text has no unique corresponding read")
            read = self.after.reference_reads_by_node[node]
            self.after.source_operation(read.context, read.use)
            corresponding.append(cast(ast.expr, node))
        return tuple(corresponding)

    @cached_property
    def retained_span_index(self) -> SourceRetainedSpanIndex:
        """Retain actual module windows in the renderer's declared order once."""
        batch = self.document_simulation.edit_batch
        compiler = batch.compiler
        path = self.before.module.file_path
        target = SourceRewriteTarget(file_path=path)
        digest = compiler.source_index.target_by_id[
            target.required_target_id(compiler.source_index)
        ]
        editor = SourceTargetEditor(compiler.sources_by_file_path, digest)
        windows = editor.ordered_windows(
            window for window in batch.windows if window.physical_edit.file_path == path
        )
        return SourceRetainedSpanIndex(self.before_geometry, windows)

    def __post_init__(self) -> None:
        original = self.before.module
        rewritten = self.after.module
        if original.module_path_identity != rewritten.module_path_identity:
            raise ValueError("Read correspondence requires the same module identity")
        document = self.document_simulation
        if not document.simulation.parse_validation.parse_valid:
            raise ValueError("Read correspondence requires a parsed rendering")
        revision = document.simulation.base_revision_by_file_path[original.file_path]
        if not revision.matches_source(original.source):
            raise ValueError(
                "Read correspondence requires the original document revision"
            )
        expected = document.required_after_snapshot.sources_by_file_path[
            rewritten.file_path
        ]
        if rewritten.source != expected:
            raise ValueError("Read correspondence requires the exact rewritten source")

    @cached_property
    def before_geometry(self) -> SourceTextGeometry:
        return SourceTextGeometry(self.before.module.source)

    @cached_property
    def after_geometry(self) -> SourceTextGeometry:
        return SourceTextGeometry(self.after.module.source)
