from __future__ import annotations
from nominal_refactor_advisor.operation_identity import OperationIdentity
from nominal_refactor_advisor.operation_journal import AdmittedExecution as AdmittedExecution, AdmittedRun as AdmittedRun, AnsweredRun as AnsweredRun, HeavyOutcome as HeavyOutcome, InterruptedOutcome as InterruptedOutcome, LocalCompletedRun as LocalCompletedRun, NoRemoteWork as NoRemoteWork, OperationJournal as OperationJournal, OriginalCapacity as OriginalCapacity, PreparedRun as PreparedRun, ReapedRun as ReapedRun, RetainedPreviewPatch as RetainedPreviewPatch, RunReceipt as RunReceipt, ServerAnswered as ServerAnswered, ServerCancelled as ServerCancelled, SubmittedRun as SubmittedRun, TerminalRun as TerminalRun, WaitInterrupted as WaitInterrupted
from nominal_refactor_advisor.submission_inputs import SubmittedSourceCorpus

class ReceiptJournal(OperationJournal):
    def read_inputs(self, operation: OperationIdentity) -> SubmittedSourceCorpus:
        if not isinstance((corpus := self.read_activated_inputs(operation)), SubmittedSourceCorpus): raise ValueError('The operation input artifact is not a submitted source corpus')
        return corpus
