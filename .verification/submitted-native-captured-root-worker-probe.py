"""Actual native rename-member uses retained root metadata and both source files."""
import json
import subprocess
from pathlib import Path
from uuid import uuid4
from nominal_refactor_advisor.codemod_cli import CodemodInvocation, _build_codemod_parser, _registered_codemod_verbs
from nominal_refactor_advisor.heavy_run_messages import HeavyRequest
from nominal_refactor_advisor.heavy_run_server import _run_in_this_process
from nominal_refactor_advisor.operation_journal import OperationJournal

root = Path(__file__).parent / ('native-captured-root-'  + uuid4().hex)
root.mkdir()
subprocess.run(('git', 'init', '-q', str(root)), check=True)
source_file = root / 'model.py'
original = 'class Demo:\n    def value(self):\n        return 1\n'
source_file.write_text(original)
reader = root / 'reader.py'
reader_original = 'from model import Demo\n\ndef read(demo: Demo):\n    return demo.value()\n'
reader.write_text(reader_original)
argv = ('rename-member', '--root', str(root), str(source_file), 'Demo', 'value', 'renamed', '--no-auto-context', '--json')
args = _build_codemod_parser().parse_args(argv)
invocation = CodemodInvocation(('codemod', *argv), args, _registered_codemod_verbs()[args.verb])
request = invocation.heavy_request
journal = OperationJournal.default()
journal.prepare(request)
rebuilt = HeavyRequest.from_source(request.source())
assert rebuilt == request
retained = root.with_name(root.name + '-retained')
root.rename(retained)
answer = _run_in_this_process(rebuilt)
journal.change(request.operation, lambda current: current.local_completed(answer))
(retained / 'stdout.json').write_text(answer.stdout)
(retained / 'stderr.txt').write_text(answer.stderr)
print('NATIVE_OPTIONS_WORKER', request.operation.value, 'NATIVE_EXIT', answer.exit_code, 'ROOT', root, flush=True)
print(answer.stdout, answer.stderr, flush=True)
assert answer.exit_code == 0
report = json.loads(answer.stdout)
assert report['applied'] is False
assert set(report['modified_files']) == {str(source_file), str(reader)}
assert not root.exists()
assert (retained / 'model.py').read_text() == original
assert (retained / 'reader.py').read_text() == reader_original
print('SUBMITTED_NATIVE_CAPTURED_ROOT_WORKER_PASS', request.operation.hex, request.execution_options, flush=True)
