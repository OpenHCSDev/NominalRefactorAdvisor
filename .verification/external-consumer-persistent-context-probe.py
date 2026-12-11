"""Actual dead-module adjudication uses retained external bytes across context changes."""
from pathlib import Path
import subprocess
import sys
from nominal_refactor_advisor.ast_tools import CollectedFamilyCacheContext
from nominal_refactor_advisor.installed_source import InstalledModule
from nominal_refactor_advisor.detectors._base import DetectorConfig
from nominal_refactor_advisor.detectors._restated_facts import DeadModuleDetector
from uuid import uuid4
from nominal_refactor_advisor.ast_tools import PythonSourcePathPolicy
from nominal_refactor_advisor.restated_fact_observations import ModuleReferenceFamily, UnreachedModules
from nominal_refactor_advisor.submission_inputs import SubmittedSourceCorpus

fixture = Path(__file__).parent / ('external-consumer-persistent-context-' + uuid4().hex)
lib, core = fixture / 'library', fixture / 'core'
for root in (lib, core):
    root.mkdir(parents=True)
    subprocess.run(('git', 'init', '-q', str(root)), check=True)
    (root / 'pyproject.toml').write_text('[project]\nname = "' + root.name + '"\nversion = "0.0.0"\n')
package = lib / 'src/objectstate'
package.mkdir(parents=True)
(package / 'scope_state.py').write_text('class ScopeState:\n    pass\n')
(package / 'support.py').write_text('VALUE = 1\n')
(package / 'entry.py').write_text('from objectstate.support import VALUE\nif __name__ == "__main__":\n    print(VALUE)\n')
consumer = core / 'src/registry/agent_settings.py'
consumer.parent.mkdir(parents=True)
consumer.write_text('from objectstate.scope_state import ScopeState\nstate = ScopeState()\n')
corpus = SubmittedSourceCorpus.capture((lib / 'src', core / 'src', lib, core))
policy = PythonSourcePathPolicy(include_tests=True)
modules = corpus.selected_modules((lib / 'src',), policy)
facts = tuple(fact for module in modules for fact in ModuleReferenceFamily.collect(module))
print('FIXTURE', fixture, 'ROOTS', corpus.roots, 'PRIMARY_MODULES', tuple(m.module_name for m in modules), flush=True)
consumer.rename(consumer.with_suffix('.py.retained'))
cache_returns = []
def observe_cache(frame, event, value):
    if event == 'return' and frame.f_code is CollectedFamilyCacheContext.load_items.__code__:
        cache_returns.append(value is not None)
with InstalledModule.cached_for_parse_cache(
    parse_cache_dir=fixture / 'cache', use_parse_cache=True, scanned=lib / 'src',
):
    print('ACTIVE_FAMILY_CACHE_DIRECTORY', InstalledModule.current_family_cache_dir(), flush=True)
    sys.setprofile(observe_cache)
    try:
        with corpus.activated():
            first = UnreachedModules.from_facts(facts)
            repeated = UnreachedModules.from_facts(facts)
        assert 'objectstate.scope_state' not in first.module_names
        assert repeated == first
        consumer.write_text('# objectstate.scope_state is not imported\nstate = None\n')
        changed = SubmittedSourceCorpus.capture((lib / 'src', core / 'src', lib, core))
        consumer.rename(consumer.with_suffix('.changed.retained'))
        with changed.activated():
            changed_result = UnreachedModules.from_facts(facts)
        assert 'objectstate.scope_state' in changed_result.module_names
        with corpus.activated():
            original_again = UnreachedModules.from_facts(facts)
        assert original_again == first
    finally:
        sys.setprofile(None)
    with corpus.activated():
        imported_findings = DeadModuleDetector().detect(modules, DetectorConfig())
    with changed.activated():
        unimported_findings = DeadModuleDetector().detect(modules, DetectorConfig())
    target = str(package / 'scope_state.py')
    assert not any(e.file_path == target for finding in imported_findings for e in finding.evidence)
    assert any(e.file_path == target for finding in unimported_findings for e in finding.evidence)
    print('ACTUAL_DETECTOR_FINDING_COUNTS', len(imported_findings), len(unimported_findings), flush=True)
assert cache_returns == [False, True, False, True], cache_returns
assert not consumer.exists()
print('ACTUAL_FOCUSED_CONTEXT_RESULTS', sorted(first.module_names), sorted(changed_result.module_names), sorted(original_again.module_names), flush=True)
print('FAMILY_CACHE_DIRECTORY', InstalledModule.current_family_cache_dir(), 'CACHE_LOAD_RETURN_HITS', cache_returns, flush=True)
print('RETAINED_EXTERNAL_CONSUMER_CONTEXT_PASS: original/repeated/changed/original scopes; no live external Python files or global-deadness claim', flush=True)
