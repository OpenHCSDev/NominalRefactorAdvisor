"""Exercise receipt construction/inspection only; no server reap is claimed."""
from pathlib import Path
from zmqruntime.messages import ExecutionRecord, ExecutionStatus
from nominal_refactor_advisor.analysis_scope import AnalysisPathScope, SubmittedAnalysisPathScope
from nominal_refactor_advisor.heavy_run_messages import AnalysisRequest
from nominal_refactor_advisor.operation_receipts import PreparedRun
from nominal_refactor_advisor.submission_inputs import SubmittedInputReceipt

request = AnalysisRequest(
    argv=(), scope=SubmittedAnalysisPathScope.capture(
        AnalysisPathScope.from_requested_roots((Path.cwd(),), auto_context=False)
    ), reader_roots=(),
)
inputs = SubmittedInputReceipt((), 0, 0)
prepared = PreparedRun(request, inputs)
admitted = prepared.admitted('in-memory-transition-probe')
active = lambda execution_id: ('active', execution_id)
terminal = lambda record: ('terminal', record)
assert admitted.inspect_execution(active, terminal) == ('active', admitted.execution_id)
for status in (ExecutionStatus.COMPLETE, ExecutionStatus.CANCELLED):
    record = ExecutionRecord(admitted.execution_id, request.operation.hex, status.value)
    completed = admitted.completed(record)
    assert completed.inputs is inputs
    assert completed.inspect_execution(active, terminal) == ('terminal', record)
    assert not completed.summary()['execution_reaped']
    reaped = completed.reaped(record)
    assert reaped.inputs is inputs
    assert reaped.inspect_execution(active, terminal) == ('terminal', record)
    assert reaped.summary()['execution_reaped']
    reaped.require_reaped()
    print('MODEL_TRANSITION', status.value, type(completed).__name__, type(reaped).__name__)
print('RECEIPT_CONSTRUCTION_AND_INSPECTION_PASS: no submission, no original mutation, no server-reap claim')
