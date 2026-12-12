"""Render a retained receipt under its recorded runtime and source declarations."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from zmqruntime.messages import ExecutionRecord, ExecutionStatus

from nominal_refactor_advisor.child_search_path import ChildSearchPath
from nominal_refactor_advisor.operation_identity import OperationIdentity
from nominal_refactor_advisor.operation_receipts import ReceiptJournal
from nominal_refactor_advisor.runtime_layout import RuntimeRef


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation', type=OperationIdentity.parse)
    parser.add_argument('--receipt-home', type=Path, required=True)
    args = parser.parse_args(argv)
    journal = ReceiptJournal(args.receipt_home)
    if journal.owner(args.operation) != RuntimeRef.running():
        raise RuntimeError('Receipt rendering requires its recorded interpreter')
    if journal.source(args.operation) != ChildSearchPath.package_directory():
        raise RuntimeError('Receipt rendering requires its recorded source declarations')
    receipt = journal.read(args.operation)
    observed = json.load(sys.stdin)
    if observed is not None:
        record = ExecutionRecord.from_dict(observed)
        if record.subject_id != args.operation.hex:
            raise ValueError('The observed result belongs to another operation')
        if not ExecutionStatus(record.status).is_terminal:
            raise ValueError('The observed result is not terminal')
        receipt = receipt.completed(record)
    sys.stdout.write(json.dumps(receipt.summary(), sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
