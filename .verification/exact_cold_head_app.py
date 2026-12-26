"""Fresh actual App diagnostics against retained complete cold message controls."""
from collections import Counter
from dataclasses import asdict
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys
from time import perf_counter

from nominal_refactor_advisor.fork_point_types import _cold_head
from nominal_refactor_advisor.operation_identity import OperationIdentity
from nominal_refactor_advisor.operation_journal import OperationJournal
from nominal_refactor_advisor.type_checker_session import SourceTexts, TypeErrors

out = Path(sys.argv[1]).resolve()
out.mkdir(parents=True, exist_ok=False)
reference = Path('/home/ts/wt/sol-nra-diff-receipt--20128675fcbd4f86aa6860a4615312a4--nominalrefactoradvisor/.verification/property-fork-53831/control-v2')
journal = OperationJournal.default()
operation = OperationIdentity.parse('725621d69ec74e41bf197306257424e8')
retained = journal.read(operation)
assert type(retained).__name__ == 'ReapedRun' and retained.execution_reaped
request = retained.request
corpus = journal.read_inputs(operation)
submitted = request.diff_inputs
product = Path(inspect.getfile(TypeErrors))
print('PRODUCT',product,'SHA256',hashlib.sha256(product.read_bytes()).hexdigest(),flush=True)
os.chdir(request.cwd)
with corpus.activated(), submitted.activated():
    scope = submitted.head_scope or submitted.base_scope
    assert scope is not None
    modules = corpus.selected_modules(scope.analysis_roots, submitted.source_policy)
    started = perf_counter()
    errors = _cold_head(SourceTexts(tuple(modules)))
    actual = {path:Counter(messages) for path,messages in errors.by_file.items() if messages}
    expected = {path:Counter(messages) for path,messages in json.loads((reference/'cold-head-errors.json').read_text()).items() if messages}
    assert actual == expected
    print('COMPLETE_MESSAGE_MULTISETS_EQUAL_RETAINED_COLD',flush=True)
    baseline = TypeErrors({path:tuple(messages) for path,messages in json.loads((reference/'base-errors.json').read_text()).items()})
    introduced = tuple(asdict(error) for error in errors.introduced_since(baseline))
    assert len(introduced)==4
    assert not any(error['path'].endswith('/workspace_sessions.py') for error in introduced)
    print('FOUR_REAL_INTRODUCED_NO_FALSE_PROPERTY_ERRORS',json.dumps(introduced,sort_keys=True),flush=True)
    (out/'result.json').write_text(json.dumps({'operation_read_only':operation.hex,
        'complete_message_multisets_match':True,'introduced':introduced,
        'seconds':perf_counter()-started},indent=2)+'\n')
assert type(journal.read(operation)).__name__=='ReapedRun'
print('APP_APPLICATION_COMPLETE',flush=True)
