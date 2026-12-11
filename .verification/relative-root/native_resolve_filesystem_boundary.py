"""Native pathlib witness: loader text alone cannot determine resolve across states.

Only this driver's generated filesystem and standard-library Path are exercised.
No repository/consumer module is imported or executed. Both link states and the
result record remain in the named scratch directory for inspection.
"""

import json
from pathlib import Path
from tempfile import mkdtemp

scratch = Path('/home/ts/.cache/agent-scratch/sol-nra-namespace-proof/native-domain')
scratch.mkdir(parents=True, exist_ok=True)
root = Path(mkdtemp(prefix='resolve-boundary-', dir=scratch))
first = root / 'first'
second = root / 'second'
for target in (first, second):
    (target / 'tests/guards').mkdir(parents=True)
alias = root / 'source'
alias.symlink_to(first, target_is_directory=True)
filename = str(alias / 'tests/guards/probe.py')
before = Path(filename).resolve()
alias.unlink()
alias.symlink_to(second, target_is_directory=True)
after = Path(filename).resolve()
assert before != after
before_root = before.parents[2] / 'src/comms_client'
after_root = after.parents[2] / 'src/comms_client'
assert before_root != after_root
report = {
    'loader_filename_unchanged': filename,
    'resolved_before': str(before),
    'resolved_after': str(after),
    'root_before': str(before_root),
    'root_after': str(after_root),
    'boundary': 'Immutable filename contents do not establish filesystem resolution stability',
    'consumer_execution': False,
}
(root / 'result.json').write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps(report, indent=2))
