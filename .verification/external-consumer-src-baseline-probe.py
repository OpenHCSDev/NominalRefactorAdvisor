"""Retain the actual focused-adjudication counterexample, without a historical scan."""
from pathlib import Path
import subprocess
from uuid import uuid4
from nominal_refactor_advisor.ast_tools import PythonSourcePathPolicy
from nominal_refactor_advisor.restated_fact_observations import ModuleReferenceFamily, UnreachedModules
from nominal_refactor_advisor.submission_inputs import SubmittedSourceCorpus

fixture = Path(__file__).parent / ('external-consumer-src-baseline-' + uuid4().hex)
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
with corpus.activated():
    unreached = UnreachedModules.from_facts(facts)
print('ACTUAL_FOCUSED_UNREACHED', sorted(unreached.module_names), flush=True)
assert 'objectstate.scope_state' in unreached.module_names
print('BASELINE_COUNTEREXAMPLE_CONFIRMED: admitted retained external import was omitted', flush=True)
