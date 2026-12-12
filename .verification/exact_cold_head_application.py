"""Actual retained Core compiler consumer and baseline-child lifecycle, no audit replay."""
from collections import Counter
from dataclasses import replace
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys
from time import perf_counter

from nominal_refactor_advisor.diff_base import _project_base_modules
from nominal_refactor_advisor.fork_point_types import (
    ForkPointKey, ForkPointSeed, NeverWarm, NoWarmBuild, ReadyWarmBuild,
)
from nominal_refactor_advisor.operation_identity import OperationIdentity
from nominal_refactor_advisor.operation_receipts import ReceiptJournal
from nominal_refactor_advisor.scan_cache import ScanCache
from nominal_refactor_advisor.type_checker_session import SourceTexts, TextState, TypeErrors

out = Path(sys.argv[1]).resolve()
out.mkdir(parents=True, exist_ok=False)
reference = Path('/home/ts/wt/sol-nra-forge--82124df2d269480aa92af12d12ffb1da--agent-comms/.verification/retained-review-cold-v1')

def messages(mapping):
    return {path: Counter(values) for path, values in mapping.items() if values}

journal = ReceiptJournal.default()
operation = OperationIdentity.parse('0daaed7a7410438b922809191c781271')
receipt = journal.read(operation)
assert type(receipt).__name__ == 'ReapedRun' and receipt.execution_reaped
request = receipt.request
submitted = request.diff_inputs
corpus = journal.read_inputs(operation)
print('PRODUCT', inspect.getfile(TypeErrors), 'PYTHON', sys.executable, flush=True)
print('PRODUCT_HASHES', json.dumps({str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in (
    Path(inspect.getfile(TypeErrors)), Path(inspect.getfile(ReadyWarmBuild)),
)}), flush=True)
os.chdir(request.cwd)

with corpus.activated(), submitted.activated(), ScanCache.isolated_scope():
    scope = submitted.head_scope or submitted.base_scope
    assert scope is not None
    head_modules = corpus.selected_modules(scope.analysis_roots, submitted.source_policy)
    base_modules = _project_base_modules(
        submitted.submitted_ref.repo_root, head_modules,
        (submitted.base_scope or scope).analysis_roots, submitted.source_policy,
        git_changes=submitted.changes, untracked_paths=submitted.untracked_paths,
        base_sources=submitted.base_sources,
    )
    head, base = SourceTexts(tuple(head_modules)), SourceTexts(tuple(base_modules))
    expected_base = messages(json.loads((reference/'base-errors.json').read_text()))
    expected_head = messages(json.loads((reference/'head-errors.json').read_text()))
    # Private lifecycle key from these actual retained inputs, never a live admission.
    key = ForkPointKey.of(repo_root=str(submitted.submitted_ref.repo_root),
        fork_point=submitted.submitted_ref.merge_base,
        base_sources=hashlib.sha256(repr(base.state).encode()).hexdigest(), code=request.code)
    seed = ForkPointSeed(key, TextState(base.state))
    started = perf_counter()
    seeding = NoWarmBuild().seeded_for(seed)
    child_pid = seeding.pid
    if not seeding.ready_pipe.poll(120):
        seeding.dropped('qualification deadline before readiness')
        raise AssertionError('Actual baseline child did not answer')
    ready = seeding.advance_ready()
    assert isinstance(ready, ReadyWarmBuild)
    try:
        os.waitpid(child_pid, os.WNOHANG)
    except ChildProcessError:
        pass
    else:
        raise AssertionError('Ready baseline retained an unreaped child')
    assert ready.memory_kib() == 0
    assert messages(ready.base_errors.by_file) == expected_base
    print('BASELINE_READY_REAPED', child_pid, 'SECONDS', perf_counter()-started, flush=True)
    for field in ('repo_root','fork_point','base_sources','code','mypy_options'):
        wrong = replace(key, **{field: getattr(key,field)+'-wrong'})
        try:
            ready.compared(wrong, head, base)
        except ValueError:
            pass
        else:
            raise AssertionError('Wrong baseline key accepted: '+field)
    print('FIVE_KEY_CONTROLS_PASS', flush=True)
    current, previous, next_seed = ready.compared(key, head, base)
    assert next_seed is None
    assert messages(current.by_file) == expected_head
    assert messages(previous.by_file) == expected_base
    assert not current.introduced_since(previous)
    print('CACHED_BASE_FRESH_HEAD_COMPLETE_MESSAGES_MATCH', flush=True)
    current, previous, next_seed = NeverWarm().compared(key, head, base)
    assert next_seed is None
    assert messages(current.by_file) == expected_head
    assert messages(previous.by_file) == expected_base
    assert not current.introduced_since(previous)
    print('TWO_STATE_CHILD_COMPLETE_MESSAGES_MATCH', flush=True)
    cached = TypeErrors.of(head)
    assert messages(cached.by_file) == expected_head
    assert TypeErrors.of(TextState(head.state)) is cached
    print('EXACT_STATE_MEMO_REUSES_COMPLETE_REAL_ERRORS', flush=True)
    (out/'result.json').write_text(json.dumps({
        'operation_read_only':operation.hex, 'baseline_child_reaped':True,
        'baseline_retained_process_kib':ready.memory_kib(), 'key_controls':5,
        'cached_and_uncached_complete_messages_match':True,
        'source_state_second_build_is_fresh':True, 'exact_state_memo_identity':True,
        'diagnostic_options_key':key.mypy_options,
    },indent=2)+'\n')
assert type(journal.read(operation)).__name__ == 'ReapedRun'
print('APPLICATION_COMPLETE', flush=True)
