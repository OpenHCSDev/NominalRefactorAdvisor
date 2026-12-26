"""Run the actual exact-plan worker after both plan and Python source disappear."""
import json
import subprocess
from pathlib import Path
from uuid import uuid4
from nominal_refactor_advisor.cli import CliArguments
from nominal_refactor_advisor.codemod import CodemodPlanSequence, PatchTargetOperation, SourceRewriteTarget, SourceTextReplacement
from nominal_refactor_advisor.json_reports import json_report_object
from nominal_refactor_advisor.heavy_run_messages import HeavyRequest
from nominal_refactor_advisor.heavy_run_server import _run_in_this_process
from nominal_refactor_advisor.operation_journal import OperationJournal

base = Path(__file__).parent / ('fast-plan-deleted-source-' + uuid4().hex)
base.mkdir()
subprocess.run(('git', 'init', '-q', str(base)), check=True)
target = base / 'model.py'
original = 'def value():\n    return 1\n'
target.write_text(original)
sequence = CodemodPlanSequence.from_operations((PatchTargetOperation(
    target=SourceRewriteTarget(file_path=str(target), qualname='value'),
    replacements=(SourceTextReplacement(old_source=original.rstrip('\n'), new_source='def value():\n    return 2'),),
),))
plan = base / 'plan.json'
plan.write_text(json.dumps(json_report_object(sequence)))
argv = (str(base), '--codemod-plan', str(plan), '--codemod-simulate', '--json', '--json-payload', 'loop', '--no-cache', '--analysis-workers', '1')
request = CliArguments.from_argv(argv).heavy_request
assert request.execution_options.codemod_plan_sequence.has_recipes
journal = OperationJournal.default()
journal.prepare(request)
source = request.source()
(base / 'request.py.txt').write_text(source)
rebuilt = HeavyRequest.from_source(source)
assert rebuilt == request
plan.rename(base / 'retained-plan.json')
target.rename(base / 'retained-model.py.txt')
answer = _run_in_this_process(rebuilt)
journal.change(request.operation, lambda current: current.local_completed(answer))
(base / 'stdout.json').write_text(answer.stdout)
(base / 'stderr.txt').write_text(answer.stderr)
print('PLAN_WORKER', request.operation.value, 'NATIVE_EXIT', answer.exit_code, 'FIXTURE', base, flush=True)
print(answer.stdout, answer.stderr, flush=True)
assert answer.exit_code == 0
assert not plan.exists()
assert not target.exists()
assert (base / 'retained-model.py.txt').read_text() == original
report = json.loads(answer.stdout)
assert report['applied'] is False
assert 'return 2' in report['unified_diff']
print('SUBMITTED_FAST_PLAN_DELETED_SOURCE_WORKER_PASS', flush=True)
