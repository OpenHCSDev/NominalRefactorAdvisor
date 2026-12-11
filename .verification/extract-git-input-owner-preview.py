"""Preview moving the existing Git boundary below request reconstruction."""
from nominal_refactor_advisor.codemod import extract_symbol_closure_operation, run_codemod
files = tuple('nominal_refactor_advisor/' + name for name in (
    'submission_inputs.py', 'diff_base.py', 'heavy_run_messages.py', 'cli.py',
))
target = 'nominal_refactor_advisor/git_inputs.py'
operations = (
    extract_symbol_closure_operation(
        files[0], target, ('SubmittedGitRef',), preserve_exports=False,
        rationale='The original Git identity record belongs beside its Git boundary, below heavy request reconstruction.',
    ),
    extract_symbol_closure_operation(
        files[1], target,
        ('capture_diff_ref', '_GitPythonDiffChanges', '_GitAddedStatus', '_GitDeletedStatus', '_GitModifiedStatus'),
        existing_destination_owner=True, preserve_exports=False,
        rationale='Move the existing decoder and its complete registered status family; do not create another Git resolver.',
    ),
)
result = run_codemod(operations, paths=files, apply=False, auto_context=False)
print(result, flush=True)
print(result.unified_diff(), flush=True)
