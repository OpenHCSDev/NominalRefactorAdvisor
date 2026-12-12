"""Exercise cancellation and unexpected EOF on owned real baseline children."""
import hashlib
import os
import signal

from nominal_refactor_advisor.fork_point_types import (
    FailedWarmBuild,
    ForkPointKey,
    ForkPointSeed,
    NoWarmBuild,
)
from nominal_refactor_advisor.operation_identity import OperationIdentity
from nominal_refactor_advisor.operation_receipts import ReceiptJournal
from nominal_refactor_advisor.scan_cache import ScanCache
from nominal_refactor_advisor.type_checker_session import SourceTexts, TextState

journal = ReceiptJournal.default()
operation = OperationIdentity.parse("0daaed7a7410438b922809191c781271")
receipt = journal.read(operation)
request = receipt.request
submitted = request.diff_inputs
corpus = journal.read_inputs(operation)
os.chdir(request.cwd)

with corpus.activated(), submitted.activated(), ScanCache.isolated_scope():
    scope = submitted.head_scope or submitted.base_scope
    sources = SourceTexts(tuple(corpus.selected_modules(scope.analysis_roots, submitted.source_policy)))
    key = ForkPointKey.of(
        repo_root=str(submitted.submitted_ref.repo_root),
        fork_point=submitted.submitted_ref.merge_base,
        base_sources=hashlib.sha256(repr(sources.state).encode()).hexdigest(),
        code=request.code,
    )
    seed = ForkPointSeed(key, TextState(sources.state))
    cancelled = NoWarmBuild().seeded_for(seed)
    cancelled_pid = cancelled.pid
    assert isinstance(cancelled.dropped("actual consumer cancellation"), NoWarmBuild)
    try:
        os.waitpid(cancelled_pid, os.WNOHANG)
    except ChildProcessError:
        print("CANCELLED_CHILD_REAPED", cancelled_pid, flush=True)
    else:
        raise AssertionError("Cancelled baseline child was not reaped")

    broken = NoWarmBuild().seeded_for(seed)
    broken_pid = broken.pid
    os.kill(broken_pid, signal.SIGKILL)
    assert broken.ready_pipe.poll(10)
    failure = broken.advance_ready()
    assert isinstance(failure, FailedWarmBuild)
    try:
        failure.compared(key, sources, sources)
    except RuntimeError as error:
        assert "before signalling ready" in str(error)
        print("EOF_PROPAGATES_WITHOUT_COLD_FALLBACK", str(error), flush=True)
    else:
        raise AssertionError("Failed baseline pretended to compare")
    try:
        os.waitpid(broken_pid, os.WNOHANG)
    except ChildProcessError:
        print("EOF_CHILD_REAPED", broken_pid, flush=True)
    else:
        raise AssertionError("Failed baseline child was not reaped")
print("LIFECYCLE_COMPLETE", flush=True)
