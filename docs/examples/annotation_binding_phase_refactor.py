"""Use the shared evaluation-phase policy at a declaration-resolved call."""
import json
from nominal_refactor_advisor.codemod import CodemodPlanSequence, ReplaceDeclaredCallArgumentsOperation, SelectionCountExpectation, SourceRewriteTarget
PLAN = CodemodPlanSequence.from_operations((ReplaceDeclaredCallArgumentsOperation(target=SourceRewriteTarget(file_path='nominal_refactor_advisor/declaration_authority_rename.py', qualname='DeclarationAuthorityModuleReferenceProof.proves_qualified_reference'), callee=SourceRewriteTarget(file_path='nominal_refactor_advisor/class_index.py', qualname='ModuleNominalBindingAuthority.qualified_name_at'), arguments_source='reference,\n                line=root_surface.use.binding_phase(\n                    root_surface.binding_phase,\n                    eager_annotations=self.annotation_mode.annotations_execute_at_declaration,\n                ).snapshot_line_for(root_surface.reference),', selection_count=SelectionCountExpectation(exact=1)),))
if __name__ == '__main__':
    print(json.dumps(json_report_object(PLAN), indent=2))
