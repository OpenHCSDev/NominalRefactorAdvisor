"""Run a new native deletion batch and execute its resulting real application."""
from pathlib import Path
import subprocess
import sys
import time

from nominal_refactor_advisor.codemod import (
    DeleteTargetOperation, SourceRewriteTarget, run_codemod,
)

root = Path(__file__).parent.resolve() / 'application'
root.mkdir(exist_ok=True)
for index in range(20):
    (root / f'helper_{index:02d}.py').write_text(
        '\n'.join(f'def helper_{number}(*, value=7):\n    return value\n'
                  for number in range(20))
    )
target = root / 'target.py'
target.write_text('def retired():\n    return 0\n\ndef answer():\n    return 7\n')
(root / 'app.py').write_text('from target import answer\nprint(answer())\n')
start = time.perf_counter()
result = run_codemod(
    DeleteTargetOperation(target=SourceRewriteTarget(file_path=str(target),qualname='retired')),
    root, apply=True, auto_context=False,
)
print('native_seconds',time.perf_counter()-start, flush=True)
print('native_result_type',type(result).__name__,flush=True)
print('rewritten_source',target.read_text(),flush=True)
if 'def retired' in target.read_text():
    raise RuntimeError('Native operation did not apply the deletion')
completed = subprocess.run([sys.executable,str(root/'app.py')],cwd=root,
                           capture_output=True,text=True,check=True,timeout=15)
print('application_stdout',repr(completed.stdout),flush=True)
if completed.stdout != '7\n':
    raise RuntimeError('Application result changed')
