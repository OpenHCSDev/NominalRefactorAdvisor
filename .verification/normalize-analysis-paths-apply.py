"""Apply the read native source-path projection preview."""
from nominal_refactor_advisor.codemod import replace_expression_pattern_operation, run_codemod
operation = replace_expression_pattern_operation(
    '$PATH.resolve()', 'PythonModuleInputs.current().normalized_path($PATH)',
)
result = run_codemod(operation, paths=('nominal_refactor_advisor/analysis.py',), apply=True, auto_context=False)
print(result, flush=True)
print(result.unified_diff(), flush=True)
