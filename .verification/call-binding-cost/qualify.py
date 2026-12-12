"""Compare real source snapshots under exact baseline and scoped binding producers."""
import importlib.util
import json
from pathlib import Path
import sys
import time

from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
import nominal_refactor_advisor.codemod_call_binding as candidate

root = Path(__file__).parent.resolve()
variant = sys.argv[1]
case = sys.argv[2]
if variant == 'baseline':
    spec = importlib.util.spec_from_file_location('baseline_binding', root / 'baseline_binding.py')
    producer = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = producer
    spec.loader.exec_module(producer)
else:
    producer = candidate

fixture = root / 'fixture'
fixture.mkdir(exist_ok=True)
sources = {
    str(fixture / f'module_{index:03d}.py'): '\n'.join(
        f'def function_{number}(*, value=7):\n    return value\n'
        for number in range(30)
    )
    for index in range(40)
}
target = str(fixture / 'module_000.py')
after_sources = dict(sources)
if case == 'delete':
    after_sources[target] = sources[target].replace('def function_0(*, value=7):\n    return value\n', '')
elif case == 'keyword':
    after_sources[target] = sources[target].replace('function_0(*, value=7)', 'function_0(*, renamed=7)').replace('    return value\n', '    return renamed\n', 1)
elif case == 'annotation':
    after_sources[target] = sources[target].replace('function_0(*, value=7)', 'function_0(*, value: int=7)')
elif case == 'decorator':
    after_sources[target] = sources[target].replace('def function_0(', '@opaque\ndef function_0(', 1)
elif case != 'unchanged':
    raise ValueError(case)

before = CodemodSourceSnapshot.from_source_mapping(sources, analysis_roots=(fixture,))
after = CodemodSourceSnapshot.from_source_mapping(after_sources, analysis_roots=(fixture,))
proof = producer.ChangedCallBindingProof(
    before.product_flow_repository, after.product_flow_repository,
    tuple(after.parsed_modules), tuple(before.parsed_modules),
)
comparisons = 0
code = producer.ChangedSourceSignature.unchanged.fget.__code__
def observe(frame, event, argument):
    global comparisons
    if event == 'call' and frame.f_code is code:
        comparisons += 1

profile = len(sys.argv) > 3 and sys.argv[3] == 'profile'
if profile:
    sys.setprofile(observe)
start = time.perf_counter()
changes = proof.parameter_changes
elapsed = time.perf_counter() - start
if profile:
    sys.setprofile(None)
summary = tuple((change.symbol, len(change.before), len(change.after),
                 tuple(row.signature.binding_interface for row in change.before),
                 tuple(row.signature.binding_interface for row in change.after))
                for change in changes)
print(json.dumps({'variant': variant, 'case': case, 'profiled': profile,
                  'modules': len(sources), 'functions': 1200,
                  'comparisons': comparisons if profile else None,
                  'retained_module_projections': sum(len(repository._source_projections) for repository in (proof.before,proof.after)),
                  'seconds': elapsed, 'changes': summary}, sort_keys=True), flush=True)
if case in ('unchanged','delete') and changes:
    raise RuntimeError('Unchanged surviving interfaces gained an obligation')
if case in ('keyword','annotation','decorator') and len(changes) != 1:
    raise RuntimeError('Changed callable obligation was lost or expanded')
