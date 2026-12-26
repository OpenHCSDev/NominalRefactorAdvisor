"""Actual native codemod CLI request reconstruction and worker, with its owned options."""
import json
import subprocess
from pathlib import Path
from uuid import uuid4
from nominal_refactor_advisor.codemod_cli import CodemodInvocation, _build_codemod_parser, _registered_codemod_verbs
from nominal_refactor_advisor.heavy_run_messages import HeavyRequest
from nominal_refactor_advisor.heavy_run_server import _run_in_this_process
from nominal_refactor_advisor.operation_journal import OperationJournal

root = Path(__file__).parent / ('native-options-' + uuid4().hex)
root.mkdir()
subprocess.run(('git', 'init', '-q', str(root)), check=True)
source_file = root / 'model.py'
original = 'class Demo:\n    def value(self):\n        return 1\n'
source_file.write_text(original)
argv = ('rename-member', '--root', str(root), str(source_file), 'Demo', 'value', 'renamed', '--no-auto-context', '--json')
args = _build_codemod_parser().parse_args(argv)
invocation = CodemodInvocation(('codemod', *argv), args, _registered_codemod_verbs()[args.verb])
request = invocation.heavy_request
journal = OperationJournal.default()
journal.prepare(request)
rebuilt = HeavyRequest.from_source(request.source())
assert rebuilt == request
answer = _run_in_this_process(rebuilt)
(root / 'stdout.json').write_text(answer.stdout)
(root / 'stderr.txt').write_text(answer.stderr)
print('NATIVE_OPTIONS_WORKER', request.operation.value, 'NATIVE_EXIT', answer.exit_code, 'ROOT', root, flush=True)
print(answer.stdout, answer.stderr, flush=True)
assert answer.exit_code == 0
assert json.loads(answer.stdout)['applied'] is False
assert source_file.read_text() == original
print('SUBMITTED_NATIVE_OPTIONS_WORKER_PASS', request.execution_options, flush=True)
