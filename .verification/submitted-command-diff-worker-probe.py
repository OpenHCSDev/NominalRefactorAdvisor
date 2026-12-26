"""Fresh CLI/request/worker control with changed ref and retired Git metadata."""
import json
import subprocess
import shutil
import sys
from nominal_refactor_advisor.query_index import RepositoryQueryIndex
from pathlib import Path
from uuid import uuid4
from nominal_refactor_advisor.cli import CliArguments
from nominal_refactor_advisor.heavy_run_messages import DiffAnalysisRequest, HeavyRequest
from nominal_refactor_advisor.heavy_run_server import _run_in_this_process
from nominal_refactor_advisor.operation_journal import OperationJournal
from nominal_refactor_advisor.query_summary_cache import _DiskQuerySource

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
(root / 'ambient.py').write_text('def ambient():\n    return 6\n')
context, vendor = base / 'context', base / 'vendor'
context.mkdir()
subprocess.run(('git', 'init', '-q', str(context)), check=True)
(vendor / 'src/vendor_pkg').mkdir(parents=True)
(context / 'reader.py').write_text('def context_reader():\n    return 7\n')
(vendor / 'src/vendor_pkg/__init__.py').write_text('')
(vendor / 'src/vendor_pkg/model.py').write_text('def vendor_value():\n    return 8\n')
(root / 'pyproject.toml').write_text('[project]\nname = "fixture"\nversion = "0"\ndependencies = ["vendor-pkg"]\n[tool.uv.sources]\nvendor-pkg = {path = "../vendor"}\n')
(vendor / 'pyproject.toml').write_text('[project]\nname = "vendor-pkg"\nversion = "0"\n')
git('add', '.')
git('-c', 'user.name=Input Probe', '-c', 'user.email=probe@example.invalid', 'commit', '-qm', 'fresh baseline')
git('branch', 'baseline')
(root / 'modified.py').write_text('def original():\n    return 2\n')
(root / 'removed.py').unlink()
(root / 'added.py').write_text('def added():\n    return 3\n')
git('add', '.')
git('-c', 'user.name=Input Probe', '-c', 'user.email=probe@example.invalid', 'commit', '-qm', 'fresh head')
(root / 'untracked.py').write_text('def untracked():\n    return 5\n')
argv = (str(root), '--context-root', str(context), '--diff-base', 'baseline', '--json', '--no-auto-context-root', '--analysis-workers', '1', '--no-cache')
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
(root / 'ambient.py').unlink()
shutil.rmtree(context)
shutil.rmtree(vendor)
snapshot_calls = []
disk_calls = []
def record_query(frame, event, arg):
    if event == 'call' and frame.f_code is RepositoryQueryIndex.from_reader_snapshot.__func__.__code__:
        snapshot_calls.append(tuple(module.module_name for module in frame.f_locals['modules']))
    if event == 'call' and frame.f_code is _DiskQuerySource.compile.__code__:
        disk_calls.append(frame.f_locals['self'].source_path)
sys.setprofile(record_query)
try:
    answer = _run_in_this_process(rebuilt)
finally:
    sys.setprofile(None)
print('REAL_QUERY_READER_CALLS', snapshot_calls, 'LIVE_DISK_COMPILES', disk_calls, flush=True)
assert snapshot_calls and {'ambient', 'reader', 'vendor_pkg', 'vendor_pkg.model'} <= set(snapshot_calls[0])
assert not disk_calls
journal.change(request.operation, lambda receipt: receipt.local_completed(answer))
(base / 'answer.json').write_text(json.dumps({'operation': request.operation.hex, 'exit_code': answer.exit_code, 'stdout': answer.stdout, 'stderr': answer.stderr}, indent=2))
print('GIT_WORKER_OPERATION', request.operation.hex, 'FIXTURE', base, 'NATIVE_EXIT', answer.exit_code, flush=True)
print(answer.stderr, flush=True)
print(answer.stdout, flush=True)
assert answer.exit_code == 0
report = json.loads(answer.stdout)
assert set(report['changed_files']) == {'modified.py', 'removed.py', 'added.py', 'untracked.py'}
assert report['inputs']['submitted_git_ref']['requested_tip'] == request.diff_inputs.submitted_ref.requested_tip
assert report['inputs']['submitted_git_ref']['head_commit'] == request.diff_inputs.submitted_ref.head_commit
assert {'modified.py', 'removed.py', 'reader.py'} <= {Path(module['file_path']).name for module in report['inputs']['base']['modules']}
assert {'modified.py', 'added.py', 'untracked.py', 'reader.py'} <= {Path(module['file_path']).name for module in report['inputs']['head']['modules']}
try:
    request.diff_inputs.resolve(request.diff_inputs.invocation, 'HEAD', request.diff_inputs.source_policy)
except ValueError as error:
    print('MISMATCHED_SELECTOR_FAILS_LOUD', str(error), flush=True)
else:
    raise AssertionError('A different requested ref used retained inputs')
print('CLI_GIT_WORKER_PASS: retained ref/change/base/line/scope facts, request reconstruction, actual worker and JSON; no deleted-consumer/index/compiler/apply/universal-freeze claim', flush=True)
