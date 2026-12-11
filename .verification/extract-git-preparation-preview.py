"""Move the existing Git preparation closure below request reconstruction."""
from nominal_refactor_advisor.codemod import extract_symbol_closure_operation, run_codemod
files = tuple('nominal_refactor_advisor/' + name for name in ('diff_base.py', 'submission_inputs.py', 'heavy_run_messages.py', 'cli.py'))
operation = extract_symbol_closure_operation(files[0], files[1], ('_discover_diff_scope', '_git_untracked_python_paths', '_git_changed_lines_by_file'), existing_destination_owner=True, preserve_exports=False, rationale='Capture the existing Git scope and line decoder before enqueue without duplicating their algorithms.')
result = run_codemod(operation, paths=files, apply=False, auto_context=False)
print(result, flush=True)
print(result.unified_diff(), flush=True)
