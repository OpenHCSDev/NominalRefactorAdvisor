"""Durable heavy-operation outcomes. Reading a receipt never submits its request again."""

from __future__ import annotations

import fcntl
import os
import pickle
import shutil
import tempfile
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from zmqruntime.messages import ExecutionRecord, ExecutionStatus

from nominal_refactor_advisor.child_search_path import ChildSearchPath
from nominal_refactor_advisor.heavy_run_messages import HeavyAnswer, HeavyRequest, code_identity
from nominal_refactor_advisor.heavy_run_progress import HeavyRunProgress, QueuedProgress
from nominal_refactor_advisor.operation_identity import OperationIdentity
from nominal_refactor_advisor.runtime_layout import RuntimeLayout, RuntimeRef


@dataclass(frozen=True)
class RunReceipt:
    request: HeavyRequest

    def submitted(self) -> RunReceipt:
        raise RuntimeError(f'Operation {self.request.operation.hex} was already submitted; not replaying it')

    def admitted(self, execution_id: str) -> RunReceipt:
        return AdmittedRun(self.request, execution_id, QueuedProgress())

    def progressed(self, progress: HeavyRunProgress) -> RunReceipt:
        return self

    def completed(self, record: ExecutionRecord) -> RunReceipt:
        if record.subject_id != self.request.operation.hex:
            raise ValueError('The terminal record belongs to another NRA operation')
        if not ExecutionStatus(record.status).is_terminal:
            raise ValueError('An NRA terminal receipt needs a terminal execution record')
        if ExecutionStatus(record.status) is ExecutionStatus.CANCELLED:
            return CancelledRun(self.request, record)
        return TerminalRun(self.request, record)

    def reaped(self, record: ExecutionRecord) -> RunReceipt:
        completed = self.completed(record)
        return ReapedRun(completed.request, record)

    @property
    def execution_reaped(self) -> bool:
        return False

    def require_reaped(self) -> None:
        raise RuntimeError('The original server has not confirmed queued removal or worker reaping')

    def inspect_execution[Result](
        self, active: Callable[[str], Result], terminal: Callable[[ExecutionRecord], Result],
    ) -> Result:
        raise RuntimeError('This operation has no admitted execution to inspect; nothing will be submitted')

    def cancel(self, cancel: Callable[[str], RunReceipt]) -> RunReceipt:
        raise RuntimeError('This operation has no admitted execution to cancel; nothing will be submitted')

    def wait_for_terminal(self, wait: Callable[[str], ExecutionRecord]) -> RunReceipt:
        raise RuntimeError(
            f'Operation {self.request.operation.hex} has no admitted execution id; '
            'its outcome remains UNKNOWN and must not be replayed'
        )

    def local_completed(self, answer: HeavyAnswer) -> RunReceipt:
        return LocalCompletedRun(self.request, answer)

    def summary(self) -> dict[str, object]:
        return {'state': type(self).__name__, 'outcome': 'UNKNOWN', 'request_source': self.request.source(),
                'execution_reaped': self.execution_reaped}

    def answer(self) -> HeavyAnswer:
        raise RuntimeError(
            f'Operation {self.request.operation.hex} has no recorded terminal exit; '
            'its outcome remains UNKNOWN and must not be replayed'
        )


class ReapedExecution(RunReceipt):
    """The execution owner confirmed queued removal or active-worker reaping."""

    @property
    def execution_reaped(self) -> bool:
        return True

    def require_reaped(self) -> None:
        return None


@dataclass(frozen=True)
class PreparedRun(RunReceipt):
    def submitted(self) -> RunReceipt:
        return SubmittedRun(self.request)


@dataclass(frozen=True)
class SubmittedRun(RunReceipt):
    pass


@dataclass(frozen=True)
class AdmittedRun(SubmittedRun):
    execution_id: str
    progress: HeavyRunProgress = HeavyRunProgress()

    def progressed(self, progress: HeavyRunProgress) -> RunReceipt:
        return replace(self, progress=progress)

    def admitted(self, execution_id: str) -> RunReceipt:
        if execution_id != self.execution_id:
            raise RuntimeError('One NRA operation was admitted as two executions')
        return self

    def completed(self, record: ExecutionRecord) -> RunReceipt:
        if record.execution_id != self.execution_id:
            raise ValueError('The terminal record belongs to another admitted execution')
        return super().completed(record)

    def wait_for_terminal(self, wait: Callable[[str], ExecutionRecord]) -> RunReceipt:
        return self.completed(wait(self.execution_id))

    def inspect_execution[Result](
        self, active: Callable[[str], Result], terminal: Callable[[ExecutionRecord], Result],
    ) -> Result:
        return active(self.execution_id)

    def cancel(self, cancel: Callable[[str], RunReceipt]) -> RunReceipt:
        return cancel(self.execution_id)

    def summary(self) -> dict[str, object]:
        return {
            **super().summary(),
            'execution_id': self.execution_id,
            'progress': self.progress.summary(),
        }


class AnsweredRun(RunReceipt):
    """A retained answer needs no server connection or further observation."""

    def wait_for_terminal(self, wait: Callable[[str], ExecutionRecord]) -> RunReceipt:
        return self

    def cancel(self, cancel: Callable[[str], RunReceipt]) -> RunReceipt:
        return self


@dataclass(frozen=True)
class TerminalRun(AnsweredRun):
    record: ExecutionRecord

    def admitted(self, execution_id: str) -> RunReceipt:
        if execution_id != self.record.execution_id:
            raise RuntimeError('A terminal NRA operation was admitted as another execution')
        return self

    def completed(self, record: ExecutionRecord) -> RunReceipt:
        if record.execution_id != self.record.execution_id:
            raise RuntimeError('A second execution attempted to replace an NRA operation result')
        return self

    def summary(self) -> dict[str, object]:
        return {**super().summary(), 'outcome': self.record.status, 'execution': self.record.to_dict()}

    def inspect_execution[Result](
        self, active: Callable[[str], Result], terminal: Callable[[ExecutionRecord], Result],
    ) -> Result:
        return terminal(self.record)

    def answer(self) -> HeavyAnswer:
        return HeavyAnswer.of(self.record)


class CancelledRun(TerminalRun):
    """Cancellation is terminal, but only the execution owner can confirm source release."""

    def cancel(self, cancel: Callable[[str], RunReceipt]) -> RunReceipt:
        return cancel(self.record.execution_id)


class ReapedRun(TerminalRun, ReapedExecution):
    """The zygote removed the queued job or reaped its active worker."""


@dataclass(frozen=True)
class LocalCompletedRun(AnsweredRun):
    result: HeavyAnswer

    def admitted(self, execution_id: str) -> RunReceipt:
        raise RuntimeError('A locally completed NRA operation cannot be admitted remotely')

    def summary(self) -> dict[str, object]:
        return {**super().summary(), 'outcome': 'recorded', 'answer': asdict(self.result)}

    def answer(self) -> HeavyAnswer:
        return self.result


@dataclass(frozen=True)
class ReceiptJournal:
    """One atomic receipt per operation, with a pinned interpreter owning its format."""

    home: Path

    @classmethod
    def default(cls) -> ReceiptJournal:
        return cls(RuntimeLayout.default().operations)

    def directory(self, operation: OperationIdentity) -> Path:
        return self.home / operation.hex

    def owner(self, operation: OperationIdentity) -> RuntimeRef:
        return RuntimeRef(self.directory(operation) / 'runtime')

    def source(self, operation: OperationIdentity) -> Path:
        return (self.directory(operation) / 'source').resolve(strict=True)

    def _capture_source(self, request: HeavyRequest, runtime: RuntimeRef) -> Path:
        package = ChildSearchPath.package_directory()
        if package.is_relative_to(runtime.root):
            return package
        # A development override is mutable. Keep its code once per fingerprint,
        # alongside the immutable interpreter, so recovery never imports newer code.
        archives = self.home / 'sources'
        archives.mkdir(mode=0o700, parents=True, exist_ok=True)
        with (archives / 'lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            archive = archives / request.code
            if not archive.exists():
                pending = Path(tempfile.mkdtemp(dir=archives, prefix='.source-'))
                shutil.copytree(package, pending / package.name, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
                if code_identity.__wrapped__() != request.code:
                    raise RuntimeError('NRA source changed before admission; no operation was submitted')
                os.replace(pending, archive)
            return archive / package.name

    def prepare(self, request: HeavyRequest) -> None:
        runtime = RuntimeRef.running()
        source = self._capture_source(request, runtime)
        directory = self.directory(request.operation)
        directory.mkdir(mode=0o700, parents=True, exist_ok=False)
        (directory / 'runtime').symlink_to(runtime.root, target_is_directory=True)
        (directory / 'source').symlink_to(source, target_is_directory=True)
        self._write(directory, PreparedRun(request))

    def read(self, operation: OperationIdentity) -> RunReceipt:
        with (self.directory(operation) / 'receipt').open('rb') as source:
            value: object = pickle.load(source)
        if not isinstance(value, RunReceipt):
            raise ValueError('The operation artifact is not an NRA receipt')
        if value.request.operation != operation:
            raise ValueError('The operation receipt contains another identity')
        return value

    def change(
        self, operation: OperationIdentity, transition: Callable[[RunReceipt], RunReceipt],
    ) -> RunReceipt:
        directory = self.directory(operation)
        with (directory / 'lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            receipt = transition(self.read(operation))
            if receipt.request.operation != operation:
                raise ValueError('A receipt transition changed its operation identity')
            self._write(directory, receipt)
            return receipt

    @staticmethod
    def _write(directory: Path, receipt: RunReceipt) -> None:
        with tempfile.NamedTemporaryFile(dir=directory, prefix='.receipt-', delete=False) as output:
            pickle.dump(receipt, output)
            output.flush()
            os.fsync(output.fileno())
            pending = Path(output.name)
        os.replace(pending, directory / 'receipt')
        descriptor = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
