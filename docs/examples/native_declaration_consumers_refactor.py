"""Route native identity and source consumers through NativeDeclaration."""
from dataclasses import replace
import json
from nominal_refactor_advisor.refactors.source_insertion import EnsureImportOperation, RemoveImportNamesOperation
from nominal_refactor_advisor.codemod import CodemodPlanSequence, ReplaceFunctionBodyOperation, ReplaceScopeAssignmentOperation, PatchTargetOperation, SourceRewriteTarget, SourceTextReplacement
forwarding = SourceRewriteTarget(file_path='nominal_refactor_advisor/positional_forwarding.py')
bindings = SourceRewriteTarget(file_path='nominal_refactor_advisor/class_index.py')
PLAN = CodemodPlanSequence.from_operations((*(EnsureImportOperation(target=target, import_source='from .native_declarations import NativeDeclaration') for target in (forwarding, bindings)), ReplaceFunctionBodyOperation(target=replace(forwarding, qualname='PositionalForwardingCall.from_callable'), body_source='"""Project native source through the same positional-call contract."""\nnode = NativeDeclaration(function).node\nif not isinstance(node, ast.FunctionDef):\n    return None\nreturn cls.from_function(node)\n'), ReplaceScopeAssignmentOperation(target=replace(bindings, qualname='ModuleNominalBindingView.require_native_type_in_class'), assignment_name='qualified_name', source='qualified_name = NativeDeclaration(declaration).qualified_name'), RemoveImportNamesOperation(target=forwarding, module_name='textwrap', import_names=('dedent',)), PatchTargetOperation(target=forwarding, replacements=(SourceTextReplacement(old_source='import inspect\n', new_source=''),))))
if __name__ == '__main__':
    print(json.dumps(json_report_object(PLAN), indent=2))
