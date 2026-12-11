"""Read an existing operation with its owning runtime. Never resubmit it."""

from __future__ import annotations

import argparse
import json
import subprocess
from collections.abc import Sequence
from pathlib import Path

from nominal_refactor_advisor.child_search_path import ChildSearchPath
from nominal_refactor_advisor.operation_identity import OperationIdentity
from nominal_refactor_advisor.operation_receipts import ReceiptJournal
from nominal_refactor_advisor.runtime_layout import RuntimeRef


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation', type=OperationIdentity.parse)
    parser.add_argument('--receipt-home', type=Path, default=ReceiptJournal.default().home)
    parser.add_argument('--show-output', action='store_true', help='Print the recorded CLI output and return its exit code; execute nothing')
    args = parser.parse_args(argv)
    journal = ReceiptJournal(args.receipt_home)
    owner = journal.owner(args.operation)
    source = journal.source(args.operation)
    if owner != RuntimeRef.running() or source != ChildSearchPath.package_directory():
        arguments = [args.operation.hex, '--receipt-home', str(args.receipt_home)]
        if args.show_output:
            arguments.append('--show-output')
        entry = (
            f'import sys; sys.path.insert(0, {str(source.parent)!r}); '
            f'from {main.__module__} import {main.__name__}; raise SystemExit({main.__name__}())'
        )
        return subprocess.run([str(owner.python), '-I', '-c', entry, *arguments]).returncode
    receipt = journal.read(args.operation)
    if args.show_output:
        return receipt.answer().replay()
    print(json.dumps({**receipt.summary(), 'runtime': str(owner.root)}, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
