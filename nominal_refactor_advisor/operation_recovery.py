"""Read an existing operation with its owning runtime. Never resubmit it."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from collections.abc import Iterator, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import asdict
from pathlib import Path
from typing import ClassVar

from zmqruntime.execution.responses import WireResponse
from zmqruntime.messages import (
    ProcessIdentity,
    ExecutionRecord,
    ExecutionStatus,
    ExecutionStatusSnapshot,
    PongResponse,
    ResponseType,
)
from zmqruntime.timeouts import OperationDeadline

from nominal_refactor_advisor.child_search_path import ChildSearchPath
from nominal_refactor_advisor.heavy_run_messages import HeavyAnswer, HeavyRequest
from nominal_refactor_advisor.heavy_run_client import HeavyRunClient, HeavyRunConfig
from nominal_refactor_advisor.operation_identity import OperationIdentity
from nominal_refactor_advisor.operation_receipts import (
    RetainedPreviewPatch,
    OriginalCapacity,
    ReceiptJournal,
    RunReceipt,
)
from nominal_refactor_advisor.runtime_layout import RuntimeRef


class OriginalOperationClient(HeavyRunClient):
    """Observe an existing execution; even SDK reconnects may never start a server."""

    def connect(
        self,
        timeout: float = HeavyRunClient.connect_seconds,
        *,
        operation_deadline: OperationDeadline | None = None,
    ) -> bool:
        if operation_deadline is not None:
            timeout = operation_deadline.cap_seconds(timeout)
        return self.connect_existing(timeout=timeout)

    @staticmethod
    def original_record(response: WireResponse, execution_id: str) -> ExecutionRecord:
        snapshot = ExecutionStatusSnapshot.from_dict(response)
        if snapshot.status is not ResponseType.OK or snapshot.execution is None:
            raise RuntimeError(f'Cannot observe original execution {execution_id}: {response}')
        if snapshot.execution.execution_id != execution_id:
            raise ValueError('The observer received another execution identity')
        return snapshot.execution

    def terminal_record(self, execution_id: str, deadline: OperationDeadline) -> ExecutionRecord:
        if not self.connect(timeout=deadline.remaining_seconds(), operation_deadline=deadline):
            raise ConnectionError(f'The original server for execution {execution_id} is unavailable; not starting one')
        # Subscribe before the single status read, closing the completion/registration race.
        self._ensure_progress_subscription(timeout_ms=deadline.remaining_milliseconds())
        record = self.original_record(
            self.poll_status(execution_id, timeout_ms=deadline.remaining_milliseconds()), execution_id,
        )
        if ExecutionStatus(record.status).is_terminal:
            return record
        print(
            f'nra: observing original execution {execution_id}; server status {record.status}',
            file=sys.stderr,
            flush=True,
        )
        response = self._wait_for_terminal(execution_id, deadline.remaining_seconds())
        if response is None:
            raise TimeoutError(
                f'No terminal notification for original execution {execution_id} before the observation deadline; '
                'this is an observation timeout, not a source-check verdict'
            )
        return self.original_record(response, execution_id)

    _endpoint_scan_timeout_ms: ClassVar[int] = 2_000

    @classmethod
    @contextmanager
    def at_original_endpoint(
        cls, request: HeavyRequest, deadline: OperationDeadline,
    ) -> Iterator[OriginalOperationClient]:
        # Old requests retain the endpoint fingerprint but not the original launch root.
        # One read of that endpoint supplies the root; cwd and the source archive do not.
        config = HeavyRunConfig(code=request.code)
        if not config.socket_root().exists():
            raise ConnectionError(
                f'The original endpoint for operation {request.operation.hex} has no readable launch root; '
                'its outcome remains UNKNOWN and no server will be started'
            )
        endpoints: list[PongResponse] = cls.scan_servers(
            (config.default_port,),
            config=config,
            timeout_ms=min(deadline.remaining_milliseconds(), cls._endpoint_scan_timeout_ms),
        )
        if len(endpoints) != 1 or endpoints[0].launch is None:
            raise ConnectionError(
                f'The original endpoint for operation {request.operation.hex} has no readable launch root; '
                'its outcome remains UNKNOWN and no server will be started'
            )
        client = cls.for_operation(request, code_root=Path(endpoints[0].launch.code_root))
        try:
            yield client
        finally:
            client.disconnect()

    @classmethod
    def read_capacity(cls, request: HeavyRequest, seconds: float, execution_id: str) -> OriginalCapacity:
        deadline = OperationDeadline.from_remaining_seconds(seconds, operation=f'inspect original capacity {execution_id}')
        with cls.at_original_endpoint(request, deadline) as client:
            if not client.connect(timeout=deadline.remaining_seconds(), operation_deadline=deadline):
                raise ConnectionError('The original capacity endpoint is unavailable; no server will be started')
            endpoint = client.get_server_info_snapshot()
            if endpoint.process_identity is None:
                raise RuntimeError('The original endpoint supplied no process identity')
            record = client.original_record(client.poll_status(
                execution_id, timeout_ms=deadline.remaining_milliseconds(),
            ), execution_id)
            return OriginalCapacity.observed(request, record, endpoint.process_identity)

    @classmethod
    @contextmanager
    def read_terminal(cls, request: HeavyRequest, seconds: float, execution_id: str) -> Iterator[ExecutionRecord]:
        deadline = OperationDeadline.from_remaining_seconds(seconds, operation=f'observe original execution {execution_id}')
        with cls.at_original_endpoint(request, deadline) as client:
            yield client.terminal_record(execution_id, deadline)

    @classmethod
    def cancel_original(
        cls, request: HeavyRequest, journal: ReceiptJournal, seconds: float, execution_id: str,
    ) -> RunReceipt:
        deadline = OperationDeadline.from_remaining_seconds(seconds, operation=f'cancel original execution {execution_id}')
        with cls.at_original_endpoint(request, deadline) as client:
            if not client.connect(timeout=deadline.remaining_seconds(), operation_deadline=deadline):
                raise ConnectionError('The original cancellation endpoint is unavailable; no server will be started')
            response = client.cancel_execution_reply(
                execution_id,
                timeout_ms=deadline.remaining_milliseconds(),
            )
            if response.status is not ResponseType.OK:
                raise RuntimeError(f'The original cancellation failed: {response.error}')
            retained = journal.read(request.operation)
            retained.require_reaped()
            return retained

    @classmethod
    def cancel_local(
        cls,
        request: HeavyRequest,
        journal: ReceiptJournal,
        seconds: float,
        owner: ProcessIdentity,
    ) -> RunReceipt:
        if not owner.terminate(timeout=seconds):
            raise TimeoutError(
                f'Local operation {request.operation.hex} (pid {owner.pid}) did not exit within {seconds:g}s'
            )
        return journal.change(request.operation, lambda receipt: receipt.local_cancelled())


def _wait_seconds(value: str) -> float:
    seconds = float(value)
    if not math.isfinite(seconds) or seconds <= 0:
        raise argparse.ArgumentTypeError('wait seconds must be finite and positive')
    return seconds


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation', type=OperationIdentity.parse)
    parser.add_argument('--receipt-home', type=Path, default=ReceiptJournal.default().home)
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--show-output', action='store_true', help='Print the recorded CLI output and return its exit code; execute nothing')
    action.add_argument('--show-request', action='store_true', help='Print source generated from the retained request; execute nothing')
    action.add_argument('--show-diff', action='store_true', help='Print the retained validated preview unified diff; execute nothing')
    action.add_argument('--apply', action='store_true', help='Apply the retained validated preview patch after verifying every file sha256; execute no proof')
    action.add_argument('--cancel', action='store_true', help='Cancel the original execution and return only with removal/reaping proof; never resubmit')
    action.add_argument('--capacity', action='store_true', help='Read the original endpoint, memory forecast and host reservations; execute nothing')
    parser.add_argument('--wait', type=_wait_seconds, metavar='SECONDS', help='Bound original observation or cancellation to SECONDS; never submit a request')
    args = parser.parse_args(argv)
    journal = ReceiptJournal(args.receipt_home)
    binding = journal.recorded_runtime(args.operation)
    if binding.needs_reexec():
        arguments = [args.operation.hex, '--receipt-home', str(args.receipt_home)]
        if args.show_output:
            arguments.append('--show-output')
        if args.show_request:
            arguments.append('--show-request')
        if args.show_diff:
            arguments.append('--show-diff')
        if args.apply:
            arguments.append('--apply')
        if args.cancel:
            arguments.append('--cancel')
        if args.capacity:
            arguments.append('--capacity')
        if args.wait is not None:
            arguments.extend(('--wait', str(args.wait)))
        # Keep the current observer, but use the interpreter that owns the original receipt.
        # No receipt fields or original request/source artifacts are rewritten.
        return binding.run_recovery_subprocess(main.__module__, main.__name__, arguments)
    if args.show_diff:
        try:
            patch = RetainedPreviewPatch.load(journal.preview_patch_path(args.operation))
        except (FileNotFoundError, ValueError, OSError) as error:
            print(f'nra: {error}', file=sys.stderr, flush=True)
            return 1
        if patch.unified_diff:
            print(
                patch.unified_diff,
                end='' if patch.unified_diff.endswith('\n') else '\n',
                flush=True,
            )
        return 0
    if args.apply:
        try:
            patch = RetainedPreviewPatch.load(journal.preview_patch_path(args.operation))
            created, modified, deleted = patch.apply()
        except (FileNotFoundError, ValueError, OSError) as error:
            print(f'nra: {error}', file=sys.stderr, flush=True)
            return 1
        print(
            f'APPLIED retained preview patch from operation {args.operation.hex} '
            f'({patch.operation_label}): {len(created)} created, '
            f'{len(modified)} modified, {len(deleted)} deleted',
            flush=True,
        )
        return 0
    with ExitStack() as observation:
        observer_exit = 0
        capacity: OriginalCapacity | None = None
        observed: ExecutionRecord | None = None
        if args.capacity or args.cancel or args.wait is not None or args.show_output:
            receipt = journal.read(args.operation)
            try:
                if args.capacity:
                    capacity = receipt.read_capacity(
                        lambda execution_id: OriginalOperationClient.read_capacity(
                            receipt.request,
                            args.wait if args.wait is not None else HeavyRunClient.connect_seconds,
                            execution_id,
                        ),
                    )
                elif args.cancel:
                    wait_seconds = args.wait if args.wait is not None else HeavyRunClient.connect_seconds
                    receipt = receipt.cancel(
                        lambda execution_id: OriginalOperationClient.cancel_original(
                            receipt.request,
                            journal,
                            wait_seconds,
                            execution_id,
                        ),
                        cancel_local=lambda owner: OriginalOperationClient.cancel_local(
                            receipt.request,
                            journal,
                            wait_seconds,
                            owner,
                        ),
                    )
                elif args.wait is not None:
                    observed = receipt.wait_for_terminal(
                        lambda execution_id: observation.enter_context(
                            OriginalOperationClient.read_terminal(receipt.request, args.wait, execution_id)
                        ),
                    )
            except TimeoutError as error:
                print(f'nra: {error}', file=sys.stderr, flush=True)
                observer_exit = 124
            # A remote terminal record remains authoritative if observer cleanup fails.
            # Present that record first; cleanup errors still fail this observer command.
            if args.show_output and observer_exit == 0:
                if observed is not None:
                    return HeavyAnswer.of(observed).replay()
                return receipt.answer().replay()
        summary = journal.summary(args.operation, observed)
        request_source = summary.pop('request_source')
        if args.show_request:
            print(request_source, end='', flush=True)
            return observer_exit
        print(json.dumps({
            **summary,
            'operation': args.operation.hex,
            **({'capacity': asdict(capacity)} if capacity is not None else {}),
            **binding.metadata_fields(),
            'observer_source_directory': str(ChildSearchPath.package_directory()),
        }, sort_keys=True), flush=True)
        return observer_exit


if __name__ == '__main__':
    raise SystemExit(main())
