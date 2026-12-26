"""Record already-retained synchronous answers; never re-execute either request."""
from pathlib import Path
from nominal_refactor_advisor.heavy_run_messages import HeavyAnswer
from nominal_refactor_advisor.operation_identity import OperationIdentity
from nominal_refactor_advisor.operation_journal import OperationJournal

journal = OperationJournal.default()
for value, name in (
    (1288243664552699514043370137473453198, 'options-plan-81c41537ee084044862de17a142959ac'),
    (291493338991842082904387148915934527044, 'native-options-7f420455cf424b2089218b8b8e5ab1e5'),
):
    root = Path(__file__).parent / name
    operation = OperationIdentity(value=value)
    answer = HeavyAnswer(0, (root / 'stdout.json').read_text(), (root / 'stderr.txt').read_text())
    receipt = journal.change(operation, lambda current: current.local_completed(answer))
    print('RECORDED_ORIGINAL_LOCAL_COMPLETION', operation.hex, receipt, flush=True)
