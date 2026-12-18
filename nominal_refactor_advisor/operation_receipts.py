"""Full operation receipt journal returning typed SubmittedSourceCorpus inputs.

Leaf-light callers (such as `heavy_run_client`) import `OperationJournal` and
`HeavyOutcome` from `operation_journal` directly without pulling
`submission_inputs` or analysis/parser modules.
"""

from __future__ import annotations

from nominal_refactor_advisor.operation_identity import OperationIdentity
from nominal_refactor_advisor.operation_journal import (
    AdmittedExecution as AdmittedExecution,
    AdmittedRun as AdmittedRun,
    AnsweredRun as AnsweredRun,
    HeavyOutcome as HeavyOutcome,
    InterruptedOutcome as InterruptedOutcome,
    LocalCompletedRun as LocalCompletedRun,
    NoRemoteWork as NoRemoteWork,
    OperationJournal as OperationJournal,
    OriginalCapacity as OriginalCapacity,
    PreparedRun as PreparedRun,
    ReapedRun as ReapedRun,
    RetainedPreviewPatch as RetainedPreviewPatch,
    RunReceipt as RunReceipt,
    ServerAnswered as ServerAnswered,
    ServerCancelled as ServerCancelled,
    SubmittedRun as SubmittedRun,
    TerminalRun as TerminalRun,
    WaitInterrupted as WaitInterrupted,
)
from nominal_refactor_advisor.submission_inputs import SubmittedSourceCorpus


class ReceiptJournal(OperationJournal):
    """Operation journal whose `read_inputs` returns the full SubmittedSourceCorpus."""

    def read_inputs(self, operation: OperationIdentity) -> SubmittedSourceCorpus:
        """Load the one immutable consumer corpus belonging to this operation."""
        corpus = self.read_activated_inputs(operation)
        if not isinstance(corpus, SubmittedSourceCorpus):
            raise ValueError('The operation input artifact is not a submitted source corpus')
        return corpus
