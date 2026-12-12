"""Probe overlapping and repeated original owners through native source snapshots."""
from dataclasses import replace
import importlib.util
from pathlib import Path
import sys
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_call_binding import ChangedCallBindingProof

root=Path(__file__).parent.resolve()
spec=importlib.util.spec_from_file_location('baseline_binding',root/'baseline_binding.py')
baseline=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=baseline
spec.loader.exec_module(baseline)
fixture=root/'ownership'
fixture.mkdir(exist_ok=True)
sources={str(fixture/'a.py'):'class b:\n    def target(self, *, value=7):\n        return value\n',
         str(fixture/'a'/'b.py'):'def target(*, value=7):\n    return value\n',
         str(fixture/'unrelated.py'):'def other():\n    return 4\n'}
changed=dict(sources)
changed[str(fixture/'a'/'b.py')]='def target(*, renamed=7):\n    return renamed\n'
before=CodemodSourceSnapshot.from_source_mapping(sources,analysis_roots=(fixture,))
after=CodemodSourceSnapshot.from_source_mapping(changed,analysis_roots=(fixture,))
for label,producer in [('baseline',baseline.ChangedCallBindingProof),('candidate',ChangedCallBindingProof)]:
    proof=producer(before.product_flow_repository,after.product_flow_repository,
                   tuple(after.parsed_modules),tuple(before.parsed_modules))
    changes=proof.parameter_changes
    observed=tuple((change.symbol,len(change.before),len(change.after)) for change in changes)
    print(label,'overlapping owners',observed,flush=True)
    if observed != (('a.b.target',2,2),):
        raise RuntimeError('An overlapping original owner was lost')
    try:
        changes[0].require_unique_declarations()
    except ValueError as error:
        print('OPEN',str(error),flush=True)
    else:
        raise RuntimeError('Ambiguous ownership was admitted')

# The same retained original occurrence supplied twice must remain two rows.
old_sources={str(fixture/'single.py'):'def target(*, value=7):\n    return value\n'}
new_sources={str(fixture/'single.py'):'def target(*, renamed=7):\n    return renamed\n'}
old=CodemodSourceSnapshot.from_source_mapping(old_sources,analysis_roots=(fixture,))
new=CodemodSourceSnapshot.from_source_mapping(new_sources,analysis_roots=(fixture,))
old_module=tuple(old.parsed_modules)[0]
new_module=tuple(new.parsed_modules)[0]
old_repo=replace(old.product_flow_repository,modules=(old_module,old_module))
new_repo=replace(new.product_flow_repository,modules=(new_module,new_module))
proof=ChangedCallBindingProof(old_repo,new_repo,new_repo.modules,old_repo.modules)
observed=tuple((change.symbol,len(change.before),len(change.after)) for change in proof.parameter_changes)
print('candidate repeated originals',observed,flush=True)
if observed != (('single.target',2,2),):
    raise RuntimeError('Repeated original occurrences were collapsed')

selected=tuple(before.product_flow_repository.projections_for_symbol('a.b.target','unrelated.other'))
print('batch module owners',tuple(projection.module_name for projection in selected),flush=True)
if tuple(projection.module_name for projection in selected) != ('a','a.b','unrelated'):
    raise RuntimeError('Batch owner order or coverage changed')
print('EXIT0 original owner order/multiplicity preserved',flush=True)
