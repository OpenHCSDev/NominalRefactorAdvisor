"""Retain receiver evaluation through the shared AST flow collector."""
import json
from textwrap import dedent
from nominal_refactor_advisor.refactors.target_deletion import DeleteClassAssignmentsOperation
from nominal_refactor_advisor.codemod import CodemodPlanSequence, ReplaceFunctionBodyOperation, SourceRewriteTarget
PLAN = CodemodPlanSequence.from_operations((ReplaceFunctionBodyOperation(target=SourceRewriteTarget(file_path='nominal_refactor_advisor/product_flow.py', qualname='_CompactFlowCollector._visit_call_target_evaluation'), body_source=dedent('                """Retain receiver reads; the call itself owns its terminal lookup."""\n                if isinstance(expression, ast.Attribute):\n                    self.visit(expression.value)\n                elif not isinstance(expression, ast.Name):\n                    self.visit(expression)\n            ')), DeleteClassAssignmentsOperation(target=SourceRewriteTarget(file_path='nominal_refactor_advisor/product_flow.py', qualname='CompactValueOriginViolation'), assignment_names=('CONTROL_FLOW_JOIN',))))
if __name__ == '__main__':
    print(json.dumps(json_report_object(PLAN), indent=2))
