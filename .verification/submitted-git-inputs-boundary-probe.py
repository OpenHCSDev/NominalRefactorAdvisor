"""Fresh real diff control after Git metadata is retired, retaining all inputs."""
import subprocess
import json
from nominal_refactor_advisor.json_reports import json_report_object
from pathlib import Path
from uuid import uuid4
from nominal_refactor_advisor.analysis_scope import AnalysisPathScope, SubmittedAnalysisPathScope
from nominal_refactor_advisor.detectors._base import DetectorConfig
from nominal_refactor_advisor.diff_base import run_diff_base_analysis
from nominal_refactor_advisor.heavy_run_messages import DiffAnalysisRequest, HeavyRequest
from nominal_refactor_advisor.source_identity import PythonSourcePathPolicy
from nominal_refactor_advisor.submission_inputs import DiffInvocation, DiffInputSelection, SubmittedDiffInputs, SubmittedSourceCorpus

root = Path(__file__).resolve().parent / ('git-inputs-' + uuid4().hex)
root.mkdir()
def git(*args):
    return subprocess.run(('git', '-C', str(root), *args), check=True, capture_output=True).stdout

git('init', '-q')
original = b'def original():\r\n    return 1\r\n'
(root / 'modified.py').write_bytes(original)
(root / 'removed.py').write_text('def removed():\n    return 4\n')
git('add', '.')
git('-c', 'user.name=Input Probe', '-c', 'user.email=probe@example.invalid', 'commit', '-qm', 'fresh baseline')
git('branch', 'baseline')
(root / 'modified.py').write_text('def original():\n    return 2\n')
(root / 'removed.py').unlink()
(root / 'added.py').write_text('def added():\n    return 3\n')
git('add', '.')
git('-c', 'user.name=Input Probe', '-c', 'user.email=probe@example.invalid', 'commit', '-qm', 'fresh head')
(root / 'untracked.py').write_text('def untracked():\n    return 5\n')
policy = PythonSourcePathPolicy()
invocation = DiffInvocation(
    requested_paths=(str(root),), working_directory=str(Path.cwd()), context_roots=(),
    auto_context_root=False, class_complete=False, class_complete_allow=(),
    target_class_tokens=(), use_parse_cache=False, cache_dir=None, analysis_workers=1,
)
prepared = SubmittedDiffInputs.capture(invocation, 'baseline', policy)
print('CAPTURED_GIT_INPUTS', prepared, flush=True)
assert prepared.base_sources['modified.py'].encode('utf-8') == original
assert prepared.untracked_paths == ('untracked.py',)
assert prepared.whole_files == frozenset({'untracked.py'})
assert prepared.changed_lines['modified.py']
request = DiffAnalysisRequest(
    argv=(str(root), '--diff-base', 'baseline', '--no-auto-context', '--no-parse-cache'),
    scope=SubmittedAnalysisPathScope.capture(AnalysisPathScope.from_requested_roots((root,), auto_context=False)),
    reader_roots=(root,), diff_inputs=prepared,
)
rebuilt = HeavyRequest.from_source(request.source())
assert isinstance(rebuilt, DiffAnalysisRequest)
assert rebuilt.diff_inputs == prepared
corpus = request.capture_inputs()
assert prepared.submitted_ref.head_commit != prepared.submitted_ref.requested_tip
git('branch', '-f', 'baseline', 'HEAD')
retained_git = root.with_name(root.name + '-retained-git')
(root / '.git').rename(retained_git)
print('REQUEST_ROUNDTRIP_PASS', request.operation, 'ROOT', root, 'RETAINED_GIT', retained_git, flush=True)
with rebuilt.diff_inputs.activated(), corpus.activated():
    assert DiffInputSelection.current().resolve(invocation, 'baseline', policy) == prepared
    report = run_diff_base_analysis(
        (root,), base_ref='baseline', config=DetectorConfig(), source_policy=policy,
        cache_dir=None, use_parse_cache=False, analysis_workers=1, auto_context_root=False,
    )
print('ACTUAL_DIFF_CHANGED_FILES', report.changed_files, flush=True)
assert report.inputs is not None
payload = json_report_object(report.inputs)
(root / 'retained-report-inputs.json').write_text(json.dumps(payload, indent=2))
assert payload['submitted_git_ref']['head_commit'] == prepared.submitted_ref.head_commit
assert payload['submitted_git_ref']['requested_tip'] == prepared.submitted_ref.requested_tip
print('REPORT_GIT_IDENTITIES_JSON_PASS', payload['submitted_git_ref'], flush=True)
assert set(report.changed_files) == {'modified.py', 'removed.py', 'added.py', 'untracked.py'}
assert report.base_commit == prepared.submitted_ref.merge_base
print('REAL_DIFF_WITHOUT_GIT_PASS', report.changed_files, 'HEAD', report.head_finding_count, 'BASE', report.base_finding_count, flush=True)
