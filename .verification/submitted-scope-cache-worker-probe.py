"""Fresh native CLI/worker scope control: root aliases move and all inputs disappear."""
import json
import pickle
import shutil
import subprocess
import sys
from pathlib import Path
from uuid import uuid4

from nominal_refactor_advisor.ast_tools import SourceModule
from nominal_refactor_advisor.cli import CliArguments
from nominal_refactor_advisor.heavy_run_messages import HeavyRequest
from nominal_refactor_advisor.heavy_run_server import _run_in_this_process
from nominal_refactor_advisor.operation_journal import OperationJournal
from nominal_refactor_advisor.source_identity import PythonSourcePathPolicy

base = Path('/home/ts/.cache/agent-scratch/sol-nra-diff-receipt') / ('scope-cache-' + uuid4().hex)
base.mkdir()
# Own the entire reader domain; do not inherit a host/home repository.
subprocess.run(('git', 'init', '-q', str(base)), check=True)
original, context, decoy = (base / name for name in ('original', 'context', 'decoy'))
for root in (original, context, decoy):
    root.mkdir()
source = b'class Original:\r\n    value: int = 1\r\n'
(original / 'sample.py').write_bytes(source)
(context / 'reader.py').write_text('class Context:\n    pass\n')
alias = base / 'selected'
alias.symlink_to(original, target_is_directory=True)
argv = (str(alias), '--context-root', str(context), '--json', '--cache-dir', str(base / 'isolated-parse-cache'), '--no-auto-context-root', '--analysis-workers', '1')
request = CliArguments.from_argv(argv).heavy_request
original_scope = request.scope
assert original_scope.analysis_roots == (alias, context)
assert original_scope.resolved_report_roots == (original,)
assert original_scope.includes_report_path(alias / 'sample.py')
assert not original_scope.includes_report_path(context / 'reader.py')
journal = OperationJournal.default()
journal.prepare(request)
retained = journal.read_inputs(request.operation)
assert retained.read_bytes(alias / 'sample.py') == source
original_identities = tuple((m.module_path_identity.path, m.module_path_identity.import_name, m.module_path_identity.resolved_path, m.module_path_identity.declared_import_root, m.module_path_identity.declared_resolved_path) for m in retained.modules)
assert retained.receipt.source_bytes == len(source) + len((context / 'reader.py').read_bytes())
(decoy / 'invalid.py').write_text('this is invalid live Python !!!\n')
shutil.rmtree(original)
shutil.rmtree(context)
alias.unlink()
alias.symlink_to(decoy, target_is_directory=True)
# Actual request-source reconstruction must not re-canonicalize its report boundary.
rebuilt = HeavyRequest.from_source(request.source())
assert rebuilt == request
assert rebuilt.scope.resolved_report_roots == (original,)
restored_modules = pickle.loads(pickle.dumps(retained.modules))
restored_identities = tuple((m.module_path_identity.path, m.module_path_identity.import_name, m.module_path_identity.resolved_path, m.module_path_identity.declared_import_root, m.module_path_identity.declared_resolved_path) for m in restored_modules)
assert restored_identities == original_identities
with retained.activated(), rebuilt.scope.activated():
    invocation = CliArguments.from_argv(argv)
    assert invocation.path_scope == original_scope
    assert rebuilt.scope.includes_report_path(alias / 'sample.py')
    assert not rebuilt.scope.includes_report_path(context / 'reader.py')
    parse_calls = []
    def record_parse(frame, event, arg):
        if event == 'call' and frame.f_code is SourceModule.parse.__code__:
            parse_calls.append(frame.f_code.co_name)
    sys.setprofile(record_parse)
    try:
        parsed = retained.selected_modules(retained.roots, PythonSourcePathPolicy())
    finally:
        sys.setprofile(None)
    assert len(parsed) == len(parse_calls) == 2, parse_calls
    print('SELECTED_PARSE_CALLS', len(parse_calls), 'READER_ROOTS', len(retained.roots), flush=True)
    assert next(module.source for module in parsed if module.module_path_identity.path.name == 'sample.py') == source.decode()
answer = _run_in_this_process(rebuilt)
journal.change(request.operation, lambda receipt: receipt.local_completed(answer))
(base / 'answer.json').write_text(json.dumps({'operation': request.operation.hex, 'exit_code': answer.exit_code, 'stdout': answer.stdout, 'stderr': answer.stderr}, indent=2))
print('SCOPE_ALIAS_WORKER_OPERATION', request.operation.hex, 'FIXTURE', base, 'NATIVE_EXIT', answer.exit_code, flush=True)
print(answer.stdout, flush=True)
print(answer.stderr, flush=True)
assert answer.exit_code == 0
print('SUBMITTED_SCOPE_ALIAS_WORKER_PASS: direct worker entry only; no zygote/index/apply/universal freeze claim', flush=True)
