"""Retain the native preview diff, not just its execution summary."""
from nominal_refactor_advisor.codemod import replace_expression_pattern_operation, run_codemod
operation = replace_expression_pattern_operation(
    '$PATH.resolve()', 'PythonModuleInputs.current().normalized_path($PATH)',
)
result = run_codemod(operation, paths=('nominal_refactor_advisor/analysis.py',), apply=False, auto_context=False)
print(result, flush=True)
print(result.unified_diff(), flush=True)
