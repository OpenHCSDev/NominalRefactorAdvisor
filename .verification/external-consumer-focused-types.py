"""Compare actual a43 main files with the continuing capture head, no fake modules."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys

root = Path.cwd()
base = root / '.verification/type-base-a43'
logs = Path('/home/ts/.cache/agent-scratch/sol-nra-diff-receipt')
paths = subprocess.check_output(('git', 'diff', '--name-only', 'a43c31282d891b8962ef684ad2cfb08433c37a6f', '--', 'nominal_refactor_advisor'), text=True).splitlines()
paths = tuple(path for path in paths if path.endswith('.py'))
results = {}
for role, directory in (('base', base), ('head', root)):
    files = tuple(path for path in paths if (directory / path).is_file())
    environment = os.environ.copy()
    environment['PYTHONPATH'] = str(directory)
    answer = subprocess.run((sys.executable, '-m', 'mypy', '--follow-imports=silent', *files), cwd=directory, env=environment, capture_output=True, text=True)
    (logs / ('external-consumer-focused-types-' + role + '.log')).write_text(answer.stdout + answer.stderr)
    messages = []
    for line in answer.stdout.splitlines():
        match = re.match(r'(.+?):\d+(?::\d+)?: error: (.*)', line)
        if match:
            messages.append((match[1], match[2]))
    results[role] = {'exit': answer.returncode, 'file_count': len(files), 'files': files, 'messages': messages}
    print(role.upper(), 'EXIT', answer.returncode, 'FILES', len(files), 'DIAGNOSTICS', len(messages), flush=True)
introduced = sorted(set(map(tuple, results['head']['messages'])) - set(map(tuple, results['base']['messages'])))
summary = {'results': results, 'introduced': introduced}
(logs / 'external-consumer-focused-types-summary.json').write_text(json.dumps(summary, indent=2))
print('INTRODUCED_FILE_MESSAGE_DIAGNOSTICS', len(introduced), flush=True)
for item in introduced:
    print(item, flush=True)
