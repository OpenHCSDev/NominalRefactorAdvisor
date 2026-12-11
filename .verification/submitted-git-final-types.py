"""Recheck the exact recorded head file manifest against its unchanged actual base."""
import json
from pathlib import Path
import re
import subprocess
import sys
logs = Path('/home/ts/.cache/agent-scratch/sol-nra-diff-receipt')
previous = json.loads((logs / 'git-focused-types-summary.json').read_text())
files = previous['results']['head']['files']
answer = subprocess.run((sys.executable, '-m', 'mypy', '--follow-imports=silent', *files), capture_output=True, text=True)
(logs / 'git-focused-types-exact-final-head.log').write_text(answer.stdout + answer.stderr)
messages = []
for line in answer.stdout.splitlines():
    match = re.match(r'(.+?):\d+(?::\d+)?: error: (.*)', line)
    if match:
        messages.append((match[1], match[2]))
introduced = sorted(set(messages) - set(map(tuple, previous['results']['base']['messages'])))
summary = {'base': previous['results']['base'], 'head': {'exit': answer.returncode, 'files': files, 'messages': messages}, 'introduced': introduced}
(logs / 'git-focused-types-exact-final-summary.json').write_text(json.dumps(summary, indent=2))
print('ACTUAL_BASE', len(previous['results']['base']['files']), len(previous['results']['base']['messages']), 'EXIT', previous['results']['base']['exit'])
print('EXACT_HEAD', len(files), len(messages), 'EXIT', answer.returncode)
print('INTRODUCED_FILE_MESSAGE', len(introduced))
for item in introduced:
    print(item)
