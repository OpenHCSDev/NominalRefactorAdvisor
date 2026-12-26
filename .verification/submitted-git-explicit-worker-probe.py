"""Fresh CLI/request/worker control with changed ref and retired Git metadata."""
import json
import subprocess
from pathlib import Path
from uuid import uuid4
from nominal_refactor_advisor.cli import CliArguments
from nominal_refactor_advisor.heavy_run_messages import DiffAnalysisRequest, HeavyRequest
from nominal_refactor_advisor.heavy_run_server import _run_in_this_process
from nominal_refactor_advisor.operation_journal import OperationJournal

base = Path('/home/ts/.cache/agent-scratch/sol-nra-diff-receipt') / ('git-worker-' + uuid4().hex)
base.mkdir()
root = base / 'consumer'
root.mkdir()
def git(*args):
    return subprocess.run(('git', '-C', str(root), *args), check=True, capture_output=True).stdout

git('init', '-q')
original = b'def original():\r\n    return 1\r\n'
(root / 'modified.py').write_bytes(original)
(root / 'removed.py').write_text('def removed():\n    return 4\n')
(root / 'unchanged.py').write_text('def unchanged():\n    return missing_name\n')
git('add', '.')
git('-c', 'user.name=Input Probe', '-c', 'user.email=probe@example.invalid', 'commit', '-qm', 'fresh baseline')
git('branch', 'baseline')
(root / 'modified.py').write_text('def original():\n    return 2\n')
(root / 'removed.py').unlink()
(root / 'added.py').write_text('def added():\n    return 3\n')
git('add', '.')
git('-c', 'user.name=Input Probe', '-c', 'user.email=probe@example.invalid', 'commit', '-qm', 'fresh head')
(root / 'untracked.py').write_text('def untracked():\n    return 5\n')
argv = (str(root / 'unchanged.py'), '--diff-base', 'baseline', '--json', '--no-auto-context-root', '--analysis-workers', '1', '--no-cache')
request = CliArguments.from_argv(argv).heavy_request
assert isinstance(request, DiffAnalysisRequest)
assert request.diff_inputs.base_sources['modified.py'].encode('utf-8') == original
assert request.diff_inputs.submitted_ref.head_commit != request.diff_inputs.submitted_ref.requested_tip
journal = OperationJournal.default()
journal.prepare(request)
rebuilt = HeavyRequest.from_source(request.source())
assert rebuilt == request
# Ref motion and metadata retirement happen only AFTER the actual CLI captured its inputs.
git('branch', '-f', 'baseline', 'HEAD')
(root / '.git').rename(base / 'retained-git')
answer = _run_in_this_process(rebuilt)
journal.change(request.operation, lambda receipt: receipt.local_completed(answer))
(base / 'answer.json').write_text(json.dumps({'operation': request.operation.hex, 'exit_code': answer.exit_code, 'stdout': answer.stdout, 'stderr': answer.stderr}, indent=2))
print('GIT_WORKER_OPERATION', request.operation.hex, 'FIXTURE', base, 'NATIVE_EXIT', answer.exit_code, flush=True)
print(answer.stderr, flush=True)
print(answer.stdout, flush=True)
assert answer.exit_code == 0
report = json.loads(answer.stdout)
assert set(report['changed_files']) == {'unchanged.py'}
assert report['new_findings'] == [], report['new_findings']
assert report['inputs']['submitted_git_ref']['requested_tip'] == request.diff_inputs.submitted_ref.requested_tip
assert report['inputs']['submitted_git_ref']['head_commit'] == request.diff_inputs.submitted_ref.head_commit
assert {Path(module['file_path']).name for module in report['inputs']['base']['modules']} == {'unchanged.py'}
assert {Path(module['file_path']).name for module in report['inputs']['head']['modules']} == {'unchanged.py'}
try:
    request.diff_inputs.resolve(request.diff_inputs.invocation, 'HEAD', request.diff_inputs.source_policy)
except ValueError as error:
    print('MISMATCHED_SELECTOR_FAILS_LOUD', str(error), flush=True)
else:
    raise AssertionError('A different requested ref used retained inputs')
print('CLI_GIT_WORKER_PASS: retained ref/change/base/line/scope facts, request reconstruction, actual worker and JSON; no deleted-consumer/index/compiler/apply/universal-freeze claim', flush=True)
