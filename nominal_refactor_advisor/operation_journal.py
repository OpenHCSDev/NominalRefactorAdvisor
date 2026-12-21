"""Durable heavy-operation outcomes. Reading a receipt never submits its request again."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import pickle
import shutil
import subprocess
import sys
import tempfile
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Self, ClassVar

from zmqruntime.execution import ExecutionWaitResult
from zmqruntime.messages import ExecutionRecord, ExecutionStatus, ProcessIdentity

from nominal_refactor_advisor.child_search_path import ChildSearchPath
from nominal_refactor_advisor.heavy_run_envelope import (
    ActivatedCorpus,
    HeavyAnswer,
    HeavyRequest,
    SubmittedInputReceipt,
    code_identity,
)
from nominal_refactor_advisor.heavy_run_progress import HeavyRunProgress, QueuedProgress
from nominal_refactor_advisor.heavy_run_memory_cost import (
    HeavyJobMemoryCost,
    repository_of,
)
from nominal_refactor_advisor.heavy_run_reservations import (
    HostMemory,
    HostMemoryReservations,
    MemoryReservation,
)
from nominal_refactor_advisor.operation_identity import OperationIdentity
from nominal_refactor_advisor.runtime_layout import RuntimeLayout, RuntimeRef
from nominal_refactor_advisor.descriptor_algebra import ConstantProperty


@dataclass(frozen=True)
class OriginalCapacity:
    """Point-in-time observations, not an admission grant or a terminal verdict.

    The recorded minimum excludes the zygote's additional initial-fork floor.
    Available host budget is measured before the listed remaining reservations.
    """

    repository: str
    minimum_forecast_kib: int
    host_budget_kib: int
    reservations: tuple[MemoryReservation, ...]
    endpoint_owner: ProcessIdentity | None
    execution: ExecutionRecord

    @classmethod
    def observed(
        cls, request: HeavyRequest, record: ExecutionRecord,
        endpoint_owner: ProcessIdentity | None,
    ) -> OriginalCapacity:
        if record.subject_id != request.operation.hex:
            raise ValueError('The capacity observer received another operation identity')
        repository = repository_of(request.resource_directory)
        return cls(
            repository=repository,
            minimum_forecast_kib=HeavyJobMemoryCost.at(repository).forecast_kib(0),
            host_budget_kib=request.admission_lane.budget_kib(HostMemory.read()),
            reservations=HostMemoryReservations.here().snapshot(),
            endpoint_owner=endpoint_owner,
            execution=record,
        )


@dataclass(frozen=True)
class RunReceipt:
    request: HeavyRequest
    inputs: SubmittedInputReceipt

    def submitted(self) -> RunReceipt:
        raise RuntimeError(f'Operation {self.request.operation.hex} was already submitted; not replaying it')

    def local_waiting(self, owner: ProcessIdentity | None = None) -> RunReceipt:
        del owner
        raise RuntimeError('Only a prepared operation may start waiting for local admission')

    def local_started(self, owner: ProcessIdentity | None = None) -> RunReceipt:
        del owner
        raise RuntimeError('Only an operation waiting for local admission may start locally')

    def local_interrupted(self, interruption: str) -> RunReceipt:
        """Retain a terminal race winner; interruption cannot replace its answer."""
        return self

    def local_cancelled(self) -> RunReceipt:
        raise RuntimeError('Only an operation that has not started may cancel before admission')

    def admitted(self, execution_id: str) -> RunReceipt:
        return AdmittedRun(self.request, self.inputs, execution_id, QueuedProgress())

    def progressed(self, progress: HeavyRunProgress) -> RunReceipt:
        return self

    def require_terminal(self, record: ExecutionRecord) -> None:
        if record.subject_id != self.request.operation.hex:
            raise ValueError('The terminal record belongs to another NRA operation')
        if not ExecutionStatus(record.status).is_terminal:
            raise ValueError('An NRA terminal receipt needs a terminal execution record')

    def completed(self, record: ExecutionRecord) -> RunReceipt:
        self.require_terminal(record)
        return TerminalRun(self.request, self.inputs, record)

    def reaped(self, record: ExecutionRecord) -> RunReceipt:
        completed = self.completed(record)
        return ReapedRun(completed.request, completed.inputs, record)

    execution_reaped = ConstantProperty[bool](False)

    def reaping_description(self) -> str:
        return 'reaping pending; keep the original inputs unchanged'

    def require_reaped(self) -> None:
        raise RuntimeError('The original server has not confirmed queued removal or worker reaping')

    def interrupted_wait(self, execution_id: str) -> HeavyOutcome:
        raise RuntimeError('This operation has no admitted execution to recover; nothing will be submitted')

    def read_capacity(self, read: Callable[[str], OriginalCapacity]) -> OriginalCapacity:
        raise RuntimeError(
            'Hosted capacity inspection is unavailable for this operation; '
            f'its retained state is {type(self).__name__}. Nothing will be submitted'
        )

    def cancel(
        self,
        cancel: Callable[[str], RunReceipt],
        cancel_local: Callable[[], RunReceipt] | None = None,
    ) -> RunReceipt:
        del cancel, cancel_local
        raise RuntimeError('This operation has no admitted execution to cancel; nothing will be submitted')

    def after_local_cancellation(self, acknowledged: bool) -> RunReceipt:
        detail = 'control acknowledged' if acknowledged else 'no completion acknowledgment'
        raise TimeoutError(
            f'Local operation {self.request.operation.hex} remains {type(self).__name__} '
            f'({detail}); its caller process was not signalled'
        )

    def wait_for_terminal(self, wait: Callable[[str], ExecutionRecord]) -> ExecutionRecord | None:
        raise RuntimeError(
            f'Operation {self.request.operation.hex} has no admitted execution id; '
            'its outcome remains UNKNOWN and must not be replayed'
        )

    def local_completed(self, answer: HeavyAnswer) -> RunReceipt:
        return LocalCompletedRun(self.request, self.inputs, answer)

    def summary(self) -> dict[str, object]:
        return {
            'state': type(self).__name__, 'outcome': 'UNKNOWN',
            'request_source': self.request.source(),
            'execution_reaped': self.execution_reaped,
            'consumer_roots': tuple(str(root) for root in self.inputs.roots),
            'consumer_module_count': self.inputs.module_count,
            'consumer_source_bytes': self.inputs.source_bytes,
        }

    def answer(self) -> HeavyAnswer:
        raise RuntimeError(
            f'Operation {self.request.operation.hex} has no recorded terminal exit; '
            'its outcome remains UNKNOWN and must not be replayed'
        )


class NoRemoteWork(RunReceipt):
    """No server work remains to cancel: a local result or a confirmed reaping."""

    def cancel(
        self,
        cancel: Callable[[str], RunReceipt],
        cancel_local: Callable[[], RunReceipt] | None = None,
    ) -> RunReceipt:
        del cancel, cancel_local
        return self

    def after_local_cancellation(self, acknowledged: bool) -> RunReceipt:
        del acknowledged
        return self

    def local_cancelled(self) -> RunReceipt:
        return self


class LocalAdmissionPending(RunReceipt):
    """Local execution has not started; interruption here needs no worker reaping."""

    def local_interrupted(self, interruption: str) -> RunReceipt:
        return self.local_cancelled()

    def local_cancelled(self) -> RunReceipt:
        return CancelledBeforeAdmission(self.request, self.inputs)


@dataclass(frozen=True)
class LocalProcessRun(RunReceipt):
    """A local operation; its caller identity is observation, not kill authority."""

    owner: ProcessIdentity | None = None

    def cancel(
        self,
        cancel: Callable[[str], RunReceipt],
        cancel_local: Callable[[], RunReceipt] | None = None,
    ) -> RunReceipt:
        del cancel
        if cancel_local is None:
            raise RuntimeError(
                f'Operation {self.request.operation.hex} requires operation-scoped '
                'local cancellation; its caller process must not be signalled'
            )
        return cancel_local()

    def summary(self) -> dict[str, object]:
        base = super().summary()
        if self.owner is None:
            return base
        return {**base, 'local_pid': self.owner.pid}


@dataclass(frozen=True)
class PreparedRun(LocalAdmissionPending):
    def submitted(self) -> RunReceipt:
        return SubmittedRun(self.request, self.inputs)

    def local_waiting(self, owner: ProcessIdentity | None = None) -> RunReceipt:
        return LocalWaitingRun(self.request, self.inputs, owner=owner)


@dataclass(frozen=True)
class LocalWaitingRun(LocalProcessRun, LocalAdmissionPending):
    def local_started(self, owner: ProcessIdentity | None = None) -> RunReceipt:
        return LocalRunningRun(
            self.request,
            self.inputs,
            owner=owner if owner is not None else self.owner,
        )


@dataclass(frozen=True)
class LocalRunningRun(LocalProcessRun):
    """Local execution began; absent a captured answer its result remains UNKNOWN."""

    def local_interrupted(self, interruption: str) -> RunReceipt:
        return LocalInterruptedRun(
            self.request, self.inputs, owner=self.owner, interruption=interruption,
        )

    def local_cancelled(self) -> RunReceipt:
        return LocalCancelledRun(self.request, self.inputs)


@dataclass(frozen=True)
class SubmittedRun(RunReceipt):
    pass


class AdmittedExecution(RunReceipt, ABC):
    """An original execution identity survives interruption and terminal completion."""

    @abstractmethod
    def admitted(self, execution_id: str) -> RunReceipt: ...

    def interrupted_wait(self, execution_id: str) -> HeavyOutcome:
        self.admitted(execution_id)
        return self.interrupted_outcome()

    @abstractmethod
    def interrupted_outcome(self) -> HeavyOutcome: ...


@dataclass(frozen=True)
class AdmittedRun(SubmittedRun, AdmittedExecution):
    execution_id: str
    progress: HeavyRunProgress = HeavyRunProgress()

    def progressed(self, progress: HeavyRunProgress) -> RunReceipt:
        return replace(self, progress=progress)

    def admitted(self, execution_id: str) -> RunReceipt:
        if execution_id != self.execution_id:
            raise RuntimeError('One NRA operation was admitted as two executions')
        return self

    def require_terminal(self, record: ExecutionRecord) -> None:
        if record.execution_id != self.execution_id:
            raise ValueError('The terminal record belongs to another admitted execution')
        super().require_terminal(record)

    def wait_for_terminal(self, wait: Callable[[str], ExecutionRecord]) -> ExecutionRecord:
        """Observe the record without reconstructing a historical receipt in this runtime."""
        record = wait(self.execution_id)
        self.require_terminal(record)
        return record

    def interrupted_outcome(self) -> HeavyOutcome:
        return WaitInterrupted(self.request)

    def read_capacity(self, read: Callable[[str], OriginalCapacity]) -> OriginalCapacity:
        return read(self.execution_id)

    def cancel(
        self,
        cancel: Callable[[str], RunReceipt],
        cancel_local: Callable[[], RunReceipt] | None = None,
    ) -> RunReceipt:
        del cancel_local
        return cancel(self.execution_id)

    def summary(self) -> dict[str, object]:
        return {
            **super().summary(),
            'execution_id': self.execution_id,
            'progress': self.progress.summary(),
        }


class AnsweredRun(RunReceipt):
    """A retained answer needs no server connection or further observation."""

    def wait_for_terminal(self, wait: Callable[[str], ExecutionRecord]) -> ExecutionRecord | None:
        """An available answer needs no remote wait; local answers have no record."""
        return None


@dataclass(frozen=True)
class TerminalRun(AnsweredRun, AdmittedExecution):
    record: ExecutionRecord

    def cancel(
        self,
        cancel: Callable[[str], RunReceipt],
        cancel_local: Callable[[], RunReceipt] | None = None,
    ) -> RunReceipt:
        del cancel_local
        return cancel(self.record.execution_id)

    def wait_for_terminal(self, wait: Callable[[str], ExecutionRecord]) -> ExecutionRecord:
        return self.record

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

    def interrupted_outcome(self) -> HeavyOutcome:
        return HeavyOutcome.from_record(self, self.record)

    def read_capacity(self, read: Callable[[str], OriginalCapacity]) -> OriginalCapacity:
        return OriginalCapacity.observed(self.request, self.record, None)

    def answer(self) -> HeavyAnswer:
        return HeavyAnswer.of(self.record)


class ReapedRun(NoRemoteWork, TerminalRun):
    """The zygote removed the queued job or reaped its active worker."""

    execution_reaped = ConstantProperty[bool](True)

    def reaping_description(self) -> str:
        return 'reaped'

    def require_reaped(self) -> None:
        return None


@dataclass(frozen=True)
class LocalCancelledRun(AnsweredRun, NoRemoteWork):
    """The local operation stopped and released admission; its caller stays alive."""

    def reaping_description(self) -> str:
        return 'local operation stopped; caller process retained'

    def admitted(self, execution_id: str) -> RunReceipt:
        raise RuntimeError('A locally cancelled NRA operation cannot be admitted remotely')

    def summary(self) -> dict[str, object]:
        return {**super().summary(), 'outcome': 'CANCELLED'}

    def answer(self) -> HeavyAnswer:
        return HeavyAnswer.message(
            InterruptedOutcome.exit_code,
            f'nra: local operation {self.request.operation.hex} cancelled; caller process retained\n',
        )


@dataclass(frozen=True, kw_only=True)
class LocalInterruptedRun(AnsweredRun, NoRemoteWork, LocalProcessRun):
    """The local stack unwound; its interrupt proves no child-cleanup outcome."""

    interruption: str

    def admitted(self, execution_id: str) -> RunReceipt:
        raise RuntimeError('An interrupted local NRA invocation cannot be admitted remotely')

    def reaping_description(self) -> str:
        return 'local invocation interrupted; child cleanup unconfirmed'

    def require_reaped(self) -> None:
        raise RuntimeError('The interrupted local invocation has no child-cleanup confirmation')

    def summary(self) -> dict[str, object]:
        return {**super().summary(), 'outcome': 'INTERRUPTED', 'interruption': self.interruption}

    def answer(self) -> HeavyAnswer:
        return HeavyAnswer.message(
            InterruptedOutcome.exit_code,
            f'nra: operation {self.request.operation.hex}: {self.reaping_description()}\n'
            f'{self.interruption}',
        )


@dataclass(frozen=True)
class CancelledBeforeAdmission(AnsweredRun, NoRemoteWork):
    """The local admission wait ended before any operation code started."""

    def admitted(self, execution_id: str) -> RunReceipt:
        raise RuntimeError('An operation cancelled before admission cannot be admitted')

    def summary(self) -> dict[str, object]:
        return {**super().summary(), 'outcome': 'CANCELLED_BEFORE_ADMISSION'}

    def answer(self) -> HeavyAnswer:
        return HeavyAnswer.message(
            InterruptedOutcome.exit_code,
            f'nra: operation {self.request.operation.hex} cancelled before admission; '
            'no execution started\n',
        )


@dataclass(frozen=True)
class LocalCompletedRun(AnsweredRun, NoRemoteWork):
    result: HeavyAnswer

    def admitted(self, execution_id: str) -> RunReceipt:
        raise RuntimeError('A locally completed NRA operation cannot be admitted remotely')

    def summary(self) -> dict[str, object]:
        return {**super().summary(), 'outcome': 'recorded', 'answer': asdict(self.result)}

    def answer(self) -> HeavyAnswer:
        return self.result


def _recorded_link_target(path: Path) -> Path:
    try:
        return Path(os.readlink(path))
    except OSError:
        return path


class RecordedRuntime(ABC):
    """Recorded runtime binding for a journaled operation, whether live or pruned."""

    @abstractmethod
    def needs_reexec(self) -> bool:
        """Return whether recovery should re-execute under the recorded interpreter."""

    @abstractmethod
    def run_recovery_subprocess(
        self, module_name: str, entry_name: str, arguments: Sequence[str]
    ) -> int:
        """Execute the recovery entrypoint under the recorded interpreter."""

    @abstractmethod
    def render_summary(
        self,
        journal: OperationJournal,
        operation: OperationIdentity,
    ) -> dict[str, object]:
        """Render the operation receipt summary as a JSON-compatible mapping."""

    @abstractmethod
    def render_completed_summary(
        self,
        journal: OperationJournal,
        operation: OperationIdentity,
        observed: ExecutionRecord,
    ) -> dict[str, object]:
        """Render the operation receipt summary folded with a terminal observed record."""

    @abstractmethod
    def metadata_fields(self) -> dict[str, object]:
        """Return JSON metadata describing the operation's recorded runtime."""


@dataclass(frozen=True)
class LiveRecordedRuntime(RecordedRuntime):
    """A journaled operation whose recorded runtime and source still exist on disk."""

    owner: RuntimeRef
    source: Path

    def needs_reexec(self) -> bool:
        return self.owner != RuntimeRef.running()

    def run_recovery_subprocess(
        self, module_name: str, entry_name: str, arguments: Sequence[str]
    ) -> int:
        command = ChildSearchPath.this_package().isolated_argv(
            f'from {module_name} import {entry_name}; raise SystemExit({entry_name}())',
            *arguments,
        )
        command[0] = str(self.owner.python)
        return subprocess.run(command).returncode

    def _invoke_summary_helper(
        self,
        journal: OperationJournal,
        operation: OperationIdentity,
        observed_payload: str,
    ) -> dict[str, object]:
        helper = Path(__file__).with_name('operation_receipt_summary.py')
        command = ChildSearchPath((self.source.parent,)).isolated_argv(
            f'import runpy; runpy.run_path({str(helper)!r}, run_name="__main__")',
            operation.hex, '--receipt-home', str(journal.home),
        )
        command[0] = str(self.owner.python)
        output = subprocess.run(
            command, check=True, stdout=subprocess.PIPE, text=True,
            input=observed_payload,
        )
        value: object = json.loads(output.stdout)
        if not isinstance(value, dict):
            raise TypeError('The original receipt renderer did not return a summary')
        return value

    def render_summary(
        self,
        journal: OperationJournal,
        operation: OperationIdentity,
    ) -> dict[str, object]:
        return self._invoke_summary_helper(journal, operation, 'null')

    def render_completed_summary(
        self,
        journal: OperationJournal,
        operation: OperationIdentity,
        observed: ExecutionRecord,
    ) -> dict[str, object]:
        return self._invoke_summary_helper(
            journal, operation, json.dumps(observed.to_dict()),
        )

    def metadata_fields(self) -> dict[str, object]:
        return {
            'runtime': str(self.owner.root),
            'source_directory': str(self.source),
        }


@dataclass(frozen=True)
class MissingRecordedRuntime(RecordedRuntime):
    """A journaled operation whose recorded runtime directory was already pruned."""

    recorded_runtime: Path
    recorded_source: Path

    def needs_reexec(self) -> bool:
        return False

    def run_recovery_subprocess(
        self, module_name: str, entry_name: str, arguments: Sequence[str]
    ) -> int:
        del module_name, entry_name, arguments
        raise FileNotFoundError(self.recorded_runtime)

    def render_summary(
        self,
        journal: OperationJournal,
        operation: OperationIdentity,
    ) -> dict[str, object]:
        return journal.render_retained_summary(operation)

    def render_completed_summary(
        self,
        journal: OperationJournal,
        operation: OperationIdentity,
        observed: ExecutionRecord,
    ) -> dict[str, object]:
        return journal.render_retained_completed_summary(operation, observed)

    def metadata_fields(self) -> dict[str, object]:
        return {
            'runtime': str(self.recorded_runtime),
            'source_directory': str(self.recorded_source),
            'runtime_missing': True,
            'recovered_with_runtime': str(RuntimeRef.running().root),
        }


@dataclass(frozen=True)
class OperationJournal:
    """One atomic receipt per operation, with a pinned interpreter owning its format."""

    home: Path
    RECEIPT_ARTIFACT: ClassVar[str] = 'receipt'
    INPUT_ARTIFACT: ClassVar[str] = 'consumer-inputs'
    RESULT_PREFIX: ClassVar[str] = 'result-'
    PREVIEW_PATCH_ARTIFACT: ClassVar[str] = 'preview-patch.json'

    @classmethod
    def default(cls) -> Self:
        return cls(RuntimeLayout.default().operations)

    def directory(self, operation: OperationIdentity) -> Path:
        return self.home / operation.hex

    def preview_patch_path(self, operation: OperationIdentity) -> Path:
        return self.directory(operation) / self.PREVIEW_PATCH_ARTIFACT

    def owner(self, operation: OperationIdentity) -> RuntimeRef:
        return RuntimeRef(self.directory(operation) / 'runtime')

    def source(self, operation: OperationIdentity) -> Path:
        return (self.directory(operation) / 'source').resolve(strict=True)

    def recorded_runtime(self, operation: OperationIdentity) -> RecordedRuntime:
        """Resolve the operation's recorded runtime or fall back cleanly if it was pruned."""
        op_dir = self.directory(operation)
        if not op_dir.is_dir():
            raise FileNotFoundError(op_dir)
        try:
            return LiveRecordedRuntime(
                owner=self.owner(operation),
                source=self.source(operation),
            )
        except FileNotFoundError:
            return MissingRecordedRuntime(
                recorded_runtime=_recorded_link_target(op_dir / 'runtime'),
                recorded_source=_recorded_link_target(op_dir / 'source'),
            )

    def render_retained_summary(self, operation: OperationIdentity) -> dict[str, object]:
        """Render retained receipt state in the current interpreter when its old runtime is gone."""
        return self.read(operation).summary()

    def render_retained_completed_summary(
        self, operation: OperationIdentity, observed: ExecutionRecord,
    ) -> dict[str, object]:
        """Render retained receipt state folded with a terminal observed record."""
        if observed.subject_id != operation.hex:
            raise ValueError('The observed result belongs to another operation')
        return self.read(operation).completed(observed).summary()

    def summary(
        self, operation: OperationIdentity, observed: ExecutionRecord | None = None,
    ) -> dict[str, object]:
        """Render historical state under its own declarations; never rewrite its artifacts."""
        binding = self.recorded_runtime(operation)
        value = (
            binding.render_summary(self, operation)
            if observed is None
            else binding.render_completed_summary(self, operation, observed)
        )
        preview_patch = self.preview_patch_path(operation)
        patch_meta = {'preview_patch': str(preview_patch)} if preview_patch.is_file() else {}
        return {**value, 'available_results': self.available_results(operation), **patch_meta}

    def available_results(self, operation: OperationIdentity) -> tuple[dict[str, object], ...]:
        """Read completed phase results without an endpoint or a terminal answer."""
        results: list[dict[str, object]] = []
        for artifact in sorted(self.directory(operation).glob(f'{self.RESULT_PREFIX}*')):
            with artifact.open('rb') as source:
                result: object = pickle.load(source)
            if not isinstance(result, dict):
                raise TypeError(f'The retained phase result is not a summary: {artifact}')
            results.append(result)
        return tuple(results)

    def progressed(self, operation: OperationIdentity, progress: HeavyRunProgress) -> RunReceipt:
        progress.retain_result(lambda result: self._write_artifact(
            self.directory(operation), f'{self.RESULT_PREFIX}{result.label}', result.summary(),
        ))
        return self.change(operation, lambda receipt: receipt.progressed(progress))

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
        inputs = request.capture_inputs()
        directory = self.directory(request.operation)
        directory.mkdir(mode=0o700, parents=True, exist_ok=False)
        (directory / 'runtime').symlink_to(runtime.root, target_is_directory=True)
        (directory / 'source').symlink_to(source, target_is_directory=True)
        self._write_artifact(directory, self.INPUT_ARTIFACT, inputs)
        self._write(directory, PreparedRun(request, inputs.receipt))

    def read_activated_inputs(self, operation: OperationIdentity) -> ActivatedCorpus:
        """Load the one immutable consumer corpus belonging to this operation."""
        with (self.directory(operation) / self.INPUT_ARTIFACT).open('rb') as source:
            value: object = pickle.load(source)
        if not isinstance(value, ActivatedCorpus):
            raise ValueError('The operation input artifact is not a submitted source corpus')
        return value

    def read(self, operation: OperationIdentity) -> RunReceipt:
        with (self.directory(operation) / self.RECEIPT_ARTIFACT).open('rb') as source:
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
            current = self.read(operation)
            receipt = transition(current)
            if receipt.request.operation != operation:
                raise ValueError('A receipt transition changed its operation identity')
            if receipt == current:
                return current
            self._write(directory, receipt)
            return receipt

    def _write(self, directory: Path, receipt: RunReceipt) -> None:
        self._write_artifact(directory, self.RECEIPT_ARTIFACT, receipt)

    @staticmethod
    def _write_artifact(directory: Path, name: str, value: object) -> None:
        with tempfile.NamedTemporaryFile(dir=directory, prefix=f'.{name}-', delete=False) as output:
            pickle.dump(value, output, protocol=pickle.HIGHEST_PROTOCOL)
            output.flush()
            os.fsync(output.fileno())
            pending = Path(output.name)
        os.replace(pending, directory / name)
        descriptor = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)


class HeavyOutcome(ABC):
    """How a heavy run gets its result: from the host's server, or in this process."""

    @staticmethod
    def from_wait(
        waited: ExecutionWaitResult, request: HeavyRequest, journal: OperationJournal,
    ) -> HeavyOutcome:
        """Decode one wait reply without turning cancellation into a second run."""
        if waited.status == ExecutionStatus.CANCELLED.value:
            receipt = journal.read(request.operation)
            record = waited.execution
            if record is None:
                execution_id = waited.execution_id
                if execution_id is None:
                    raise RuntimeError("The interrupted wait has no original execution identity")
                return receipt.interrupted_wait(execution_id)
            if record.execution_id != waited.execution_id:
                raise RuntimeError("The cancellation reply belongs to another execution")
            if record.status != ExecutionStatus.CANCELLED.value:
                raise RuntimeError("The cancellation reply has no cancelled execution record")
            return HeavyOutcome.from_record(receipt, record)
        record = waited.require_completed_execution(
            "the host's heavy NRA server could not answer",
            expected_execution_id=str(waited.execution_id),
        )
        return ServerAnswered(HeavyAnswer.of(record))

    @staticmethod
    def from_record(receipt: RunReceipt, record: ExecutionRecord) -> HeavyOutcome:
        """Only an original terminal record establishes the execution's outcome."""
        receipt.require_terminal(record)
        if record.status == ExecutionStatus.CANCELLED.value:
            return ServerCancelled(receipt.completed(record))
        return ServerAnswered(HeavyAnswer.of(record))

    @abstractmethod
    def result(self, own: Callable[[], int]) -> int:
        """The run's exit code; `own` runs it in this process."""


class InterruptedOutcome(HeavyOutcome):
    """A client interruption exit is not a captured worker exit."""

    exit_code: ClassVar[int] = 130

    @abstractmethod
    def message(self) -> str: ...

    def result(self, own: Callable[[], int]) -> int:
        print(f"nra: {self.message()}", file=sys.stderr, flush=True)
        return self.exit_code


@dataclass(frozen=True)
class ServerCancelled(InterruptedOutcome):
    receipt: RunReceipt

    def message(self) -> str:
        return (
            f"operation {self.receipt.request.operation.hex} cancelled; "
            f"{self.receipt.reaping_description()}"
        )


@dataclass(frozen=True)
class WaitInterrupted(InterruptedOutcome):
    request: HeavyRequest

    def message(self) -> str:
        return (
            f"wait interrupted; original operation {self.request.operation.hex} "
            "has no retained terminal result; keep inputs unchanged and recover with "
            f"nra operation {self.request.operation.hex}"
        )


@dataclass(frozen=True)
class ServerAnswered(HeavyOutcome):
    answer: HeavyAnswer

    def result(self, own: Callable[[], int]) -> int:
        return self.answer.replay()


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class RetainedPreviewPatch:
    """Validated codemod preview patch persisted for inspection and verified apply."""

    operation_label: str
    unified_diff: str
    created: tuple[tuple[str, str], ...]
    modified: tuple[tuple[str, str, str], ...]
    deleted: tuple[tuple[str, str], ...]

    @classmethod
    def from_sources(
        cls,
        *,
        operation_label: str,
        unified_diff: str,
        before_sources: Mapping[str, str],
        after_sources: Mapping[str, str],
        created_paths: tuple[str, ...],
        modified_paths: tuple[str, ...],
        deleted_paths: tuple[str, ...],
    ) -> RetainedPreviewPatch:
        created = tuple((path, after_sources[path]) for path in created_paths)
        modified = tuple(
            (path, _sha256_text(before_sources[path]), after_sources[path])
            for path in modified_paths
        )
        deleted = tuple(
            (path, _sha256_text(before_sources[path]))
            for path in deleted_paths
        )
        return cls(
            operation_label=operation_label,
            unified_diff=unified_diff,
            created=created,
            modified=modified,
            deleted=deleted,
        )

    def content_digest(self) -> str:
        encoded = json.dumps(asdict(self), sort_keys=True).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def save(self, target: Path) -> Path:
        target.parent.mkdir(parents=True, exist_ok=True)
        serialized = json.dumps(asdict(self), indent=2, sort_keys=True)
        fd, temp_name = tempfile.mkstemp(
            prefix=".preview-patch-",
            suffix=".tmp",
            dir=str(target.parent),
        )
        temp_path = Path(temp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(serialized)
                handle.flush()
            os.replace(temp_path, target)
        except Exception:
            temp_path.unlink(missing_ok=True)
            raise
        return target

    @classmethod
    def load(cls, target: Path) -> RetainedPreviewPatch:
        raw = json.loads(target.read_text(encoding="utf-8"))
        return cls(
            operation_label=raw["operation_label"],
            unified_diff=raw["unified_diff"],
            created=tuple((path, after_source) for path, after_source in raw["created"]),
            modified=tuple(
                (path, before_sha256, after_source)
                for path, before_sha256, after_source in raw["modified"]
            ),
            deleted=tuple((path, before_sha256) for path, before_sha256 in raw["deleted"]),
        )

    def drift_errors(self) -> tuple[str, ...]:
        errors: list[str] = []
        for path_str, _ in self.created:
            path = Path(path_str)
            if path.exists():
                errors.append(f"{path_str}: expected new file, but path already exists")
        for path_str, expected_sha, _ in self.modified:
            path = Path(path_str)
            if not path.is_file():
                errors.append(f"{path_str}: missing file expected by preview patch")
                continue
            actual_sha = _sha256_text(path.read_text(encoding="utf-8"))
            if actual_sha != expected_sha:
                errors.append(
                    f"{path_str}: file changed since preview "
                    f"(expected sha256 {expected_sha[:12]}, found {actual_sha[:12]})"
                )
        for path_str, expected_sha in self.deleted:
            path = Path(path_str)
            if not path.is_file():
                errors.append(f"{path_str}: missing file expected for deletion")
                continue
            actual_sha = _sha256_text(path.read_text(encoding="utf-8"))
            if actual_sha != expected_sha:
                errors.append(
                    f"{path_str}: file changed since preview "
                    f"(expected sha256 {expected_sha[:12]}, found {actual_sha[:12]})"
                )
        return tuple(errors)

    def apply(self) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
        drift = self.drift_errors()
        if drift:
            detail = "; ".join(drift)
            raise ValueError(
                f"Refused to apply retained preview patch because source files drifted: {detail}"
            )
        for path_str, after_source in self.created:
            path = Path(path_str)
            path.parent.mkdir(parents=True, exist_ok=True)
            self._write_atomic(path, after_source)
        for path_str, _, after_source in self.modified:
            self._write_atomic(Path(path_str), after_source)
        for path_str, _ in self.deleted:
            Path(path_str).unlink()
        return (
            tuple(path for path, _ in self.created),
            tuple(path for path, _, _ in self.modified),
            tuple(path for path, _ in self.deleted),
        )

    @staticmethod
    def _write_atomic(path: Path, source: str) -> None:
        fd, temp_name = tempfile.mkstemp(
            prefix=".nra-apply-",
            suffix=".tmp",
            dir=str(path.parent),
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(source)
            os.replace(temp_name, path)
        except BaseException:
            Path(temp_name).unlink(missing_ok=True)
            raise
