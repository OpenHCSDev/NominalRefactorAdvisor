from __future__ import annotations
from nominal_refactor_advisor.class_families.declarative import declare_record
import ast
from dataclasses import dataclass
from nominal_refactor_advisor.refactors.function_projection_targets import ResolvedFunctionProjectionTarget
from nominal_refactor_advisor.refactors.dataclass_projection import DataclassAuthorityMappingRecipeBuilder, DataclassFieldNameCollectionProjectionTarget, DataclassPayloadAuthorityTarget, DataclassProjectionBoundary, DataclassesModuleReference, SourceDerivedDataclassProjection, SourceDerivedDataclassProjectionOperation, SourceDerivedDataclassProjectionRecipeParts
from nominal_refactor_advisor.refactors.semantic_mirror import SemanticMirrorRecipeSeedLocations
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.codemod_source_edits import SourceTextGeometry, SourceTextReplacement, SourceTextSpan
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.refactor_concepts import DataclassPayloadProjectionConcept

DataclassFieldNameCollectionProjectionDerivation = declare_record('DataclassFieldNameCollectionProjectionDerivation', [('dataclasses_reference', 'DataclassesModuleReference')], _bases=(SourceDerivedDataclassProjection[DataclassFieldNameCollectionProjectionTarget],), namespace={'from_context': classmethod(lambda cls, context, authority_reference, projection_reference: DataclassProjectionBoundary.from_context(context, authority_reference, projection_reference).require_existing_runtime_authority(context, cls)), 'projection_replacement': staticmethod(lambda context, authority, projection, dataclasses_reference: None if (offsets := SourceTextGeometry((source := context.sources_by_file_path[projection.source_path])).node_offsets(projection.collection_node)) is None else None if (replacement_span := SourceTextSpan.from_offsets(offsets)).contains_comment(source) else replacement_span.replacement(source, projection.derived_source(dataclasses_reference, authority)))})
DeriveDataclassFieldNameCollectionProjectionOperation = declare_record('DeriveDataclassFieldNameCollectionProjectionOperation', _bases=(SourceDerivedDataclassProjectionOperation[DataclassFieldNameCollectionProjectionTarget],), kw_only=True, namespace={'derivation_cls': DataclassFieldNameCollectionProjectionDerivation})

@dataclass(frozen=True, kw_only=True)
class DataclassFieldNameCollectionProjectionMappingRecipeBuilder(DataclassAuthorityMappingRecipeBuilder[DataclassFieldNameCollectionProjectionTarget, SourceDerivedDataclassProjectionRecipeParts[DataclassFieldNameCollectionProjectionTarget]], DataclassPayloadProjectionConcept):
    finding: RefactorFinding
    projection_label = 'dataclass field-name projection'
    rejection_requirement = 'one local tuple or list that exhaustively names direct dataclass fields in declaration order, with the authority already available at runtime'
    operation_cls = DeriveDataclassFieldNameCollectionProjectionOperation
    def projection_shape_is_applicable(self, seed: SemanticMirrorRecipeSeedLocations, source_path: str) -> bool:
        function = ResolvedFunctionProjectionTarget.from_source_line(self, source_path=source_path, line=seed.projection.line)
        return function is not None and any((DataclassFieldNameCollectionProjectionTarget.bound_collection(statement, seed.projection.subject_symbol, seed.projection.line) for statement in ast.walk(function.node)))
    def projection_target(self, seed: SemanticMirrorRecipeSeedLocations, source_path: str) -> DataclassFieldNameCollectionProjectionTarget | None:
        return DataclassFieldNameCollectionProjectionTarget.from_binding_location(self, source_path=source_path, binding_name=seed.projection.subject_symbol, line=seed.projection.line, field_names=frozenset(self.finding.metrics.plan_field_names))
