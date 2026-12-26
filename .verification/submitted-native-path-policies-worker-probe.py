"""Actual native worker retains aliased roots, split-subtree and exclusion choices."""
import json
import subprocess
from pathlib import Path
from uuid import uuid4
from nominal_refactor_advisor.codemod_cli import CodemodInvocation, _build_codemod_parser, _registered_codemod_verbs
from nominal_refactor_advisor.heavy_run_messages import HeavyRequest
from nominal_refactor_advisor.heavy_run_server import _run_in_this_process
from nominal_refactor_advisor.operation_journal import OperationJournal

root = Path(__file__).parent / ('native-path-policies-' + uuid4().hex)
root.mkdir()
subprocess.run(('git', 'init', '-q', str(root)), check=True)
source = root / 'src'
benchmark = root / 'benchmark'
ignored = source / 'ignored'
ignored.mkdir(parents=True)
(benchmark / 'unrequested').mkdir(parents=True)
source_file = source / 'model.py'
source_file.write_text('class Demo:\n    def value(self):\n        return 1\n')
reader = source / 'reader.py'
reader.write_text('from model import Demo\n\ndef read(demo: Demo):\n    return demo.value()\n')
(ignored / 'extra.py').write_text('class Excluded:\n    pass\n')
selected = benchmark / 'only.py'
selected.write_text('class Selected:\n    pass\n')
(benchmark / 'unrequested' / 'extra.py').write_text('class NotSelected:\n    pass\n')
source_alias = root / 'source-link'
exclude_alias = root / 'exclude-link'
source_alias.symlink_to(source, target_is_directory=True)
exclude_alias.symlink_to(ignored, target_is_directory=True)
argv = ('rename-member', '--root', str(source_alias), '--root', str(selected), '--exclude-path', str(exclude_alias), str(source_file), 'Demo', 'value', 'renamed', '--json')
args = _build_codemod_parser().parse_args(argv)
invocation = CodemodInvocation(('codemod', *argv), args, _registered_codemod_verbs()[args.verb])
request = invocation.heavy_request
assert request.execution_options.roots == (str(source), str(selected))
assert request.execution_options.exclude_paths == (str(ignored),)
assert set(request.scope.analysis_roots) == {source, benchmark}, request.scope
journal = OperationJournal.default()
journal.prepare(request)
rebuilt = HeavyRequest.from_source(request.source())
assert rebuilt == request
retained_source = root / 'src-retained'
retained_benchmark = root / 'benchmark-retained'
source.rename(retained_source)
benchmark.rename(retained_benchmark)
decoy = root / 'decoy'
decoy.mkdir()
(decoy / 'model.py').write_text('invalid Python decoy!\n')
source_alias.unlink()
source_alias.symlink_to(decoy, target_is_directory=True)
exclude_alias.unlink()
exclude_alias.symlink_to(decoy, target_is_directory=True)
answer = _run_in_this_process(rebuilt)
journal.change(request.operation, lambda current: current.local_completed(answer))
(root / 'stdout.json').write_text(answer.stdout)
(root / 'stderr.txt').write_text(answer.stderr)
print('NATIVE_PATH_POLICIES_WORKER', request.operation.hex, 'NATIVE_EXIT', answer.exit_code, 'ROOT', root, flush=True)
print(answer.stdout, answer.stderr, flush=True)
assert answer.exit_code == 0
report = json.loads(answer.stdout)
assert report['applied'] is False
assert set(report['modified_files']) == {str(source_file), str(reader)}
assert 'parsed 3 modules;' in answer.stderr
assert not source.exists() and not benchmark.exists()
assert (decoy / 'model.py').read_text() == 'invalid Python decoy!\n'
assert 'def value' in (retained_source / 'model.py').read_text()
assert 'demo.value()' in (retained_source / 'reader.py').read_text()
print('SUBMITTED_NATIVE_PATH_POLICIES_PASS', request.operation.hex, request.execution_options, flush=True)
