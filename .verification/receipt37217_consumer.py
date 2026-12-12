"""Run the real diff report and JSON projection on a newly authored Git consumer."""
from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import sys

from nominal_refactor_advisor.analysis import default_detector_types_for_analysis
from nominal_refactor_advisor.detectors._base import DetectorConfig
from nominal_refactor_advisor.diff_base import run_diff_base_analysis
from nominal_refactor_advisor.json_reports import json_report_object
from nominal_refactor_advisor.source_identity import PythonSourcePathPolicy

out = Path(__file__).resolve().parent / 'receipt37217-consumer-v1'
out.mkdir()
repo = out / 'consumer'
repo.mkdir()

def git(*args):
    return subprocess.check_output(('git', '-C', str(repo), *args), text=True).strip()

def write(name, text):
    path = repo / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)

write('src/model.py', 'VALUE = 1\n')
git('init', '-q')
git('add', 'src/model.py')
git('-c', 'user.name=Receipt qualification', '-c', 'user.email=receipt@example.invalid',
    'commit', '-qm', 'Authored receipt consumer baseline')
base = git('rev-parse', 'HEAD')
write('tests/test_extra.py', 'TEST_VALUE = 3\n')
write('outside/other.py', 'OUTSIDE_VALUE = 4\n')
os.chdir(repo)
selected = default_detector_types_for_analysis()[0].detector_id
config = DetectorConfig(included_detector_ids=(selected,), min_duplicate_statements=7)
print('SELECTED_SINGLE_DETECTOR', selected, flush=True)

def run(label, paths, include_tests, settings):
    observed_keys = []

    def observe(frame, event, argument):
        if frame.f_code is run_diff_base_analysis.__code__ and event == 'return':
            if 'report_key' in frame.f_locals:
                observed_keys.append(frame.f_locals['report_key'])

    sys.setprofile(observe)
    try:
        report = run_diff_base_analysis(
            paths, base_ref=base, config=settings,
            source_policy=PythonSourcePathPolicy(include_tests=include_tests),
            cache_dir=out / 'cache', use_parse_cache=False, analysis_workers=1,
            auto_context_root=False,
        )
    finally:
        sys.setprofile(None)
    payload = json_report_object(report)
    encoded = json.dumps(payload, indent=2, sort_keys=True)
    (out / f'{label}.json').write_text(encoded + '\n')
    receipt = json.loads(encoded)['inputs']
    assert receipt['source_policy']['include_tests'] is include_tests
    assert receipt['config']['included_detector_ids'] == [selected]
    assert receipt['config']['min_duplicate_statements'] == settings.min_duplicate_statements
    assert receipt['invocation']['requested_paths'] == [str(path) for path in paths]
    assert receipt['submitted_git_ref']['head_commit'] == base
    for key in observed_keys:
        assert key.config is settings
        assert receipt['config'] == json.loads(json.dumps(json_report_object(key.config)))
        assert receipt['source_policy'] == json_report_object(key.source_policy)
        assert receipt['untracked_paths'] == list(key.untracked_paths)
        assert receipt['head_files'] == list(key.head_files)
        assert receipt['base_files'] == list(key.base_files)
        assert receipt['invocation'] == json.loads(json.dumps(json_report_object(key.invocation)))
    assert len(observed_keys) == bool(report.changed_files)
    print(label, 'ACTUAL_REUSE_KEYS', len(observed_keys), flush=True)
    assert set(receipt['selected_untracked_paths']).isdisjoint(receipt['excluded_untracked_paths'])
    assert set(receipt['untracked_paths']) == (
        set(receipt['selected_untracked_paths']) | set(receipt['excluded_untracked_paths'])
    )
    print(label, 'FILES', report.changed_files, 'UNTRACKED', receipt['untracked_paths'],
          'SELECTED', receipt['selected_untracked_paths'],
          'EXCLUDED', receipt['excluded_untracked_paths'], flush=True)
    return receipt

empty = run('empty', (repo / 'src',), False, config)
assert empty['head'] is None and empty['base'] is None
assert empty['selected_untracked_paths'] == []
assert set(empty['excluded_untracked_paths']) == {'outside/other.py', 'tests/test_extra.py'}
write('src/model.py', 'VALUE = 2\n')
write('src/new.py', 'NEW_VALUE = 5\n')
restricted = run('restricted', (repo / 'src',), False, config)
assert restricted['selected_untracked_paths'] == ['src/new.py']
assert set(restricted['excluded_untracked_paths']) == {'outside/other.py', 'tests/test_extra.py'}
assert restricted['head_files'] == ['src/model.py', 'src/new.py']
assert restricted['base_files'] == ['src/model.py']
expanded = run('expanded', (repo,), True, replace(config, min_duplicate_statements=9))
assert expanded['excluded_untracked_paths'] == []
assert set(expanded['selected_untracked_paths']) == {
    'outside/other.py', 'src/new.py', 'tests/test_extra.py',
}
assert restricted['config'] != expanded['config']
print('REAL_EMPTY_NONEMPTY_EXPANDED_REPORT_SERIALIZATION_OK', flush=True)
