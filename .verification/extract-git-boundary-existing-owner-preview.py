"""Preview the existing Git boundary into the existing submitted-input owner."""
from nominal_refactor_advisor.codemod import extract_symbol_closure_operation, run_codemod
files = tuple('nominal_refactor_advisor/' + name for name in (
    'diff_base.py', 'submission_inputs.py', 'heavy_run_messages.py', 'cli.py',
))
operation = extract_symbol_closure_operation(
    files[0], files[1],
    ('capture_diff_ref', '_GitPythonDiffChanges', '_GitAddedStatus', '_GitDeletedStatus', '_GitModifiedStatus'),
    existing_destination_owner=True, preserve_exports=False,
    rationale='Keep the existing Git decoder, complete status family and ref resolver beside their submitted records, below request reconstruction.',
)
result = run_codemod(operation, paths=files, apply=False, auto_context=False)
print(result, flush=True)
print(result.unified_diff(), flush=True)
