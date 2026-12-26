"""Actual fresh SDK child uses its declared relative alias after original-root retirement."""
import json
import sys
from pathlib import Path
from uuid import uuid4
from nominal_refactor_advisor.heavy_run_server import _run_in_this_process
from nominal_refactor_advisor.operation_journal import OperationJournal
from nominal_refactor_advisor.sdk import SdkScriptRequest
from nominal_refactor_advisor.sdk_environment import SdkEnvironment

root = Path(__file__).parent / ('sdk-relative-alias-worker-' + uuid4().hex)
root.mkdir()
consumer = root / 'consumer'
consumer.mkdir()
(consumer / 'original.py').write_bytes(b'value: int = 7\r\n')
alias = root / 'reader-link'
alias.symlink_to(consumer, target_is_directory=True)
relative_alias = alias.relative_to(Path.cwd())
script = root / 'reader.py'
program = '''import json, sys
from pathlib import Path
from nominal_refactor_advisor.ast_tools import parse_python_module_roots
modules = parse_python_module_roots((Path(sys.argv[1]),), use_parse_cache=False)
print(json.dumps({'modules': [(m.file_path, m.module_name, m.source) for m in modules]}))
'''
script.write_text(program)
(root / 'program.py.retained').write_text(program)
environment = SdkEnvironment.capture(Path(sys.executable), timeout=15)
request = SdkScriptRequest.capture(script, (str(relative_alias),), environment, timeout=25, reader_roots=(relative_alias,))
journal = OperationJournal.default()
journal.prepare(request)
corpus = journal.read_inputs(request.operation)
assert request.reader_roots == (alias,)
assert corpus.root_sources[0].root == alias
assert corpus.root_sources[0].resolved_root == consumer
expected_name = corpus.root_sources[0].identities[0].import_name
consumer.rename(root / 'consumer-retained')
decoy = root / 'decoy'
decoy.mkdir()
(decoy / 'original.py').write_text('invalid Python decoy!\n')
alias.unlink()
alias.symlink_to(decoy, target_is_directory=True)
script.write_text("raise RuntimeError('live program must not run')\n")
answer = _run_in_this_process(request)
journal.change(request.operation, lambda current: current.local_completed(answer))
(root / 'answer.json').write_text(json.dumps({'operation': request.operation.hex, 'exit_code': answer.exit_code, 'stdout': answer.stdout, 'stderr': answer.stderr}, indent=2))
print('SDK_RELATIVE_ALIAS_WORKER', request.operation.hex, 'NATIVE_EXIT', answer.exit_code, 'ROOT', root, 'READER_ROOTS', request.reader_roots, flush=True)
print(answer.stdout, answer.stderr, flush=True)
assert answer.exit_code == 0
result = json.loads(answer.stdout)
assert result['modules'] == [[str(alias / 'original.py'), expected_name, 'value: int = 7\r\n']]
assert (decoy / 'original.py').read_text() == 'invalid Python decoy!\n'
assert (root / 'consumer-retained' / 'original.py').read_bytes() == b'value: int = 7\r\n'
print('SDK_RELATIVE_ALIAS_FRESH_CHILD_PASS', request.operation.hex, flush=True)
