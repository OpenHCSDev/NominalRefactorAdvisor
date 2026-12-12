"""Heavy NRA runs on one host batched into one warm server, served through ZMQRuntime.

#969 made a second heavy run (a scan, a diff gate, a codemod plan) wait for the first, then pay the
whole parse and analysis again in a new 1-3 GB process. Tristan, #nra 30924: "instead of doing
serial runs on a lock talk to each other and batch runs together"; 30952: reuse the OpenHCS
libraries for it. So a heavy run is a request to one execution server per host
(`zmqruntime.execution.ExecutionServer`), started by the first run that finds none and stopped by
ZMQRuntime's orphan rule once its starter is gone and no work is left. Each request travels as
Python source written by pycodify, the way OpenHCS sends its pipelines.

One slot for the host made a 4 s gate wait minutes behind other repositories' runs (pm-nra-zero,
#nra 31386); Tristan (#model 31403) asked for a slot per channel and more while memory allows. So
the server runs no job itself: `heavy_run_zygote` forks each admitted job from a warm,
single-threaded zygote, admits by repository and by free memory, and keeps recent `ResultReuse`
reports in the zygote so every forked worker inherits them copy-on-write.

A server running different NRA code (another checkout, an edited one) does not answer: ZMQRuntime
refuses a server whose code root differs, and the server itself refuses a request from code whose
files changed since it started. The caller then runs in its own process under `HeavyRun`.
"""

from __future__ import annotations

import fcntl
import gc
import hashlib
import logging
import os
import subprocess
import sys
import tempfile
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator
from concurrent.futures import Future
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from functools import wraps
from importlib import import_module
from pathlib import Path
from typing import ClassVar, Self

from zmqruntime.config import ZMQConfig
from zmqruntime.execution import ExecutionClient, ExecutionServer, ExecutionWaitResult
from zmqruntime.execution.responses import ExecutionSubmissionResponse
from zmqruntime.messages import (
    EndpointAudience,
    EndpointLaunch,
    EndpointLaunchMismatchError,
    ExecuteRequest,
    ExecuteResponse,
    ExecutionRecord,
    ExecutionStatus,
    ResponseType,
    TaskProgress,
)
from zmqruntime.runner import serve_forever

from nominal_refactor_advisor.cache_paths import advisor_cache_layout
from nominal_refactor_advisor.child_search_path import ChildSearchPath
from nominal_refactor_advisor.detectors._base import IssueDetector
from nominal_refactor_advisor.heavy_run_messages import (
    AnalysisInvocation,
    HeavyAnswer,
    HeavyRequest,
    code_identity,
)
from nominal_refactor_advisor.heavy_run_lifetime import CoordinatorDraining, CoordinatorLifetime
from nominal_refactor_advisor.heavy_run_progress import HeavyRunProgress
from nominal_refactor_advisor.heavy_run_zygote import (
    InterruptJob,
    RunJob,
    StopZygote,
    ZygoteCommand,
    ZygoteReply,
    ZygoteReplyTarget,
    start_zygote,
)
from nominal_refactor_advisor.operation_identity import OperationIdentity
from nominal_refactor_advisor.operation_receipts import ReceiptJournal, RunReceipt
from nominal_refactor_advisor.result_reuse import ResultReuse
from nominal_refactor_advisor.runtime_layout import RuntimeRef


class HeavyRun:
    """The host-wide lock a heavy run holds while it works, in its own process when no server
    admitted it.

    Each heavy run holds 1-3 GB; several agents starting them at once filled a 16 GB host and got
    other sessions' work killed (Tristan, #nra 30879). A run already holding the lock re-enters it
    (a plan that scans), and children it forks share its descriptor. A child that execs a new NRA
    process does not: the lock file is opened close-on-exec, so a heavy run that starts another
    heavy `nra` and waits for it would wait forever. No heavy run does today (nra-forge, #nra
    30923, checked every spawn)."""

    lock_name: ClassVar[str] = "heavy-run.lock"
    _depth: ClassVar[int] = 0
    """Heavy runs this process is inside: a heavy entry point called within one runs inline."""

    @classmethod
    def lock_path(cls) -> Path:
        home = advisor_cache_layout.persistent_cache_home()
        home.mkdir(parents=True, exist_ok=True)
        return home / cls.lock_name

    @classmethod
    def holding(cls) -> bool:
        return cls._depth > 0

    @classmethod
    @contextmanager
    def entered(cls) -> Iterator[None]:
        """Inside a heavy run already admitted: the server's worker, or the holder of `held`."""
        cls._depth += 1
        try:
            yield
        finally:
            cls._depth -= 1

    @classmethod
    @contextmanager
    def held(cls) -> Iterator[None]:
        """The host lock, for a heavy run no server admitted (`RunsHere`)."""
        if cls._depth:
            with cls.entered():
                yield
            return
        with cls.lock_path().open("a+", encoding="utf-8") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                lock.seek(0)
                print(
                    f"nra: queued behind the heavy NRA run held by PID {lock.read().strip() or '?'} "
                    "(one heavy run per host)",
                    file=sys.stderr,
                    flush=True,
                )
                fcntl.flock(lock, fcntl.LOCK_EX)
            lock.seek(0)
            lock.truncate()
            lock.write(str(os.getpid()))
            lock.flush()
            with cls.entered():
                yield


class OtherNraCode(RuntimeError):
    """The admitted request failed its code/zygote proof; it is never run a second time."""


def _run_in_this_process(request: HeavyRequest) -> HeavyAnswer:
    """Run `request` here, in a worker the zygote forked and admitted for it, as `nra` would in its
    directory, capturing what it prints. A run that raises answers as a process would: its
    traceback on stderr and exit code 1, so the caller prints the failure instead of running it a
    second time. Output a child process writes straight to file descriptors 1 and 2 is not
    captured."""

    saved_argv, saved_cwd = sys.argv, os.getcwd()
    sys.argv = ["nra", *request.argv]
    try:
        os.chdir(request.cwd)
        with HeavyRun.entered(), ReceiptJournal.default().read_inputs(request.operation).activated():
            return HeavyAnswer.capture(request.invoke)
    finally:
        sys.argv = saved_argv
        os.chdir(saved_cwd)


@dataclass(frozen=True)
class HeavyRunConfig(ZMQConfig):
    """The server's address, one per code/environment and cache home, apart from OpenHCS's.

    Its sockets live in the user's runtime directory (`$XDG_RUNTIME_DIR`, else the temporary
    directory), in a directory named for the cache home and loaded runtime. Not under the cache home:
    a Unix socket path holds at most 107 bytes, and a cache home a user chooses can be longer,
    which killed the server at startup (nra-forge, #nra 31189); and the cache sweep evicts
    directories there, which removed a live server's sockets."""

    app_name: str = "nra"
    code: str = field(default_factory=code_identity)

    def socket_root(self) -> Path:
        cache_home = str(advisor_cache_layout.persistent_cache_home().resolve())
        digest = hashlib.sha256(f"{cache_home}:{self.code}".encode()).hexdigest()[:12]
        runtime = os.environ.get("XDG_RUNTIME_DIR") or tempfile.gettempdir()
        return Path(runtime) / f"nra-heavy-run-{digest}"


class HeavyRunServer(ExecutionServer, ZygoteReplyTarget[HeavyAnswer]):
    """Hands each heavy request to its zygote, which runs it in a forked worker once admitted, and
    lingers `idle_seconds` after the last so a burst of gates shares one warm zygote.

    `queue_threads` threads take requests off ZMQRuntime's queue, each waiting for one answer, so
    as many jobs as admission allows run at once. The zygote keeps the newest `kept_reports` gate
    reports (`result_reuse`), so an identical gate is answered again instead of run again."""

    _server_type = "nra-heavy-run"
    idle_seconds: ClassVar[float] = 180.0
    kept_reports: ClassVar[int] = 8
    queue_threads: ClassVar[int] = 8

    def __init__(self) -> None:
        self._lifetime = CoordinatorLifetime.running()
        code_identity()
        self._zygote_pid, self._zygote = start_zygote(
            _run_in_this_process, HeavyAnswer.failed, self._warm_zygote
        )
        super().__init__(config=HeavyRunConfig())
        self._last_finished = time.monotonic()
        self._answers: dict[str, HeavyAnswer] = {}
        self._waiting: dict[str, Future[HeavyAnswer]] = {}
        self._sending = threading.RLock()
        self._queue_workers: list[threading.Thread] = []
        threading.Thread(target=self._receive_answers, daemon=True).start()

    @classmethod
    def _warm_zygote(cls) -> None:
        """Warm the CLI imports and result reuse in the zygote once before it forks workers."""
        import_module(".cli", __package__)
        IssueDetector.registered_detector_types()
        ResultReuse.keep(reports=cls.kept_reports)
        gc.collect()
        gc.freeze()

    def _start_queue_worker(self) -> None:
        self._queue_workers = [worker for worker in self._queue_workers if worker.is_alive()]
        for _ in range(self.queue_threads - len(self._queue_workers)):
            worker = threading.Thread(target=self._queue_worker, daemon=True)
            worker.start()
            self._queue_workers.append(worker)

    def _send_to_zygote(self, command: ZygoteCommand[HeavyRequest, HeavyAnswer]) -> bool:
        try:
            with self._sending:
                self._zygote.send(command)
        except (BrokenPipeError, EOFError, OSError):
            return False
        return True

    def _kill_worker_processes(self) -> int:
        """The zygote owns and reaps every worker; `ExecutionServer.run_execution`'s finally block
        must not kill the zygote when one job finishes."""
        return 0

    def _handle_cancel(self, message: dict[str, object]) -> dict[str, object]:
        # Serialize registration and cancellation, including concurrent repeat cancels.
        with self._sending:
            return super()._handle_cancel(message)

    def _interrupt_execution(self, execution_id: str) -> int:
        """Return only after queued removal or active-worker reaping is acknowledged."""
        with self._sending:
            self._answers.pop(execution_id, None)
            waiting = self._waiting.get(execution_id)
            if waiting is not None:
                if not self._send_to_zygote(InterruptJob(execution_id)):
                    raise OtherNraCode(f'Cannot confirm cancellation: zygote {self._zygote_pid} exited')
                waiting.result()
            # A not-yet-registered execution cannot register after cancellation:
            # execute_task checks the lifecycle under this same lock.
            record = self.active_executions[execution_id]
            operation = OperationIdentity.parse(record.subject_id)
            ReceiptJournal.default().change(operation, lambda receipt: receipt.reaped(record))
            return int(waiting is not None)

    def stop(self) -> None:
        super().stop()
        self._send_to_zygote(StopZygote())
        try:
            os.waitpid(self._zygote_pid, 0)
        except ChildProcessError:
            pass
        with self._sending:
            self._zygote.close()

    def _receive_answers(self) -> None:
        """Hand each answer the zygote sends to the thread waiting for it; when the zygote is
        gone, fail every waiting job and shut the server down so the next client spawns a fresh
        server and zygote."""

        try:
            while True:
                reply: ZygoteReply[HeavyAnswer] = self._zygote.recv()
                if not isinstance(reply, ZygoteReply):
                    raise TypeError(f'Expected a zygote reply, got {type(reply).__name__}')
                reply.deliver(self)
        except (EOFError, OSError):
            gone = OtherNraCode(f"its zygote (PID {self._zygote_pid}) exited")
            for waiting in list(self._waiting.values()):
                if not waiting.done():
                    waiting.set_exception(gone)
            self.request_shutdown()

    def job_completed(self, job_id: str, answer: HeavyAnswer) -> None:
        waiting = self._waiting.pop(job_id, None)
        if waiting is not None and not waiting.done():
            waiting.set_result(answer)

    def job_progressed(self, job_id: str, progress: HeavyRunProgress) -> None:
        record = self.active_executions[job_id]
        operation = OperationIdentity.parse(record.subject_id)
        ReceiptJournal.default().change(operation, lambda receipt: receipt.progressed(progress))
        self.send_progress_update(TaskProgress(
            execution_id=job_id,
            subject_id=record.subject_id,
            phase=progress.label,
            status=progress.description,
            percent=0.0,
            timestamp=time.time(),
            completed=0,
            total=0,
        ).to_dict())

    def _handle_execute(self, message: dict[str, object]) -> dict[str, object]:
        self._lifetime = self._lifetime.refreshed()
        try:
            self._lifetime.require_admission()
        except CoordinatorDraining as error:
            return ExecuteResponse(ResponseType.ERROR, error=str(error)).to_dict()
        request, error = self._validate_and_parse(message, ExecuteRequest)
        if error:
            return error
        operation = OperationIdentity.parse(request.subject_id)
        journal = ReceiptJournal.default()
        journal.change(operation, lambda receipt: receipt.submitted())
        response = super()._handle_execute(message)
        accepted = ExecutionSubmissionResponse.from_wire(response)
        execution_id = accepted.require_execution_id('Durable NRA admission')
        journal.change(operation, lambda receipt: receipt.admitted(execution_id))
        return response

    def _publish_terminal_record(self, record: ExecutionRecord) -> None:
        operation = OperationIdentity.parse(record.subject_id)
        ReceiptJournal.default().change(operation, lambda receipt: receipt.completed(record))
        super()._publish_terminal_record(record)

    def execute_task(self, execution_id: str, request: ExecuteRequest) -> dict[str, object]:
        heavy = HeavyRequest.from_source(request.pipeline_code)
        ReceiptJournal.default().change(heavy.operation, lambda receipt: receipt.admitted(execution_id))
        if heavy.code != code_identity():
            raise OtherNraCode(
                "it imported NRA code whose files have changed since it started; "
                "it answers when it next starts"
            )
        memory_identity = heavy.memory_workload_identity(
            lambda: ReceiptJournal.default().read_inputs(heavy.operation),
        )
        with self._sending:
            if ExecutionStatus(self.active_executions[execution_id].status).is_terminal:
                return {}
            answer: Future[HeavyAnswer] = Future()
            self._waiting[execution_id] = answer
            if not self._send_to_zygote(RunJob(
                execution_id, heavy.resource_directory, heavy, memory_identity,
            )):
                self._waiting.pop(execution_id, None)
                raise OtherNraCode(f"its zygote (PID {self._zygote_pid}) exited")
        try:
            resolved = answer.result()
        except BaseException:
            self._waiting.pop(execution_id, None)
            raise
        with self._sending:
            if not ExecutionStatus(self.active_executions[execution_id].status).is_terminal:
                self._answers[execution_id] = resolved
        self._last_finished = time.monotonic()
        return {}

    def finalize_execution_record(self, record: ExecutionRecord) -> None:
        """Put the answer in the completed record, which is what the waiting client receives."""

        record.results_summary = asdict(self._answers.pop(record.execution_id))
        operation = OperationIdentity.parse(record.subject_id)
        ReceiptJournal.default().change(operation, lambda receipt: receipt.reaped(record))

    def has_unfinished_work(self) -> bool:
        lingering = time.monotonic() - self._last_finished < self.idle_seconds
        return self._lifetime.keep_alive(
            active=super().has_unfinished_work() or not self.progress_queue.empty(),
            lingering=lingering,
        )

    def _stop_if_orphaned(self) -> None:
        self._lifetime = self._lifetime.refreshed()
        if not self.has_unfinished_work():
            self.request_shutdown()
            return
        super()._stop_if_orphaned()


@dataclass(eq=False)
class HeavyRunClient(ExecutionClient[HeavyRequest, None]):
    """A heavy run's side: start the host's server when none runs, submit, wait for the answer."""

    request: HeavyRequest
    endpoint_root: Path = field(default_factory=lambda: Path(HeavyRunClient.code_root()))
    connect_seconds: ClassVar[float] = 60.0

    def __post_init__(self) -> None:
        config = HeavyRunConfig(code=self.request.code)
        super().__init__(
            config.default_port, persistent=True, config=config,
            progress_callback=self._show_progress,
        )

    def _show_progress(self, data: dict[str, object]) -> None:
        progress = TaskProgress.from_dict(data)
        if progress.subject_id == self.request.operation.hex:
            print(f'nra: {progress.phase}: {progress.status}', file=sys.stderr, flush=True)

    @classmethod
    def for_operation(cls, request: HeavyRequest, *, code_root: Path) -> Self:
        """Observe its original endpoint; construction neither connects nor submits.

        code_root is the original server launch root, never an archive location.
        """
        return cls(request=request, endpoint_root=code_root)

    def launch(self) -> EndpointLaunch:
        return EndpointLaunch.by_this_process(
            str(self.endpoint_root), EndpointAudience.of_persistent(self.persistent),
        )

    def serialize_task(self, task: HeavyRequest, config: None) -> ExecuteRequest:
        return ExecuteRequest(subject_id=task.operation.hex, pipeline_code=task.source(), config_params={})

    def send_data(self, data: object) -> None:
        """Heavy runs travel on the control channel only."""

    @staticmethod
    def log_path() -> Path:
        """The server's log: a file in the cache home, which the sweep never removes."""
        return HeavyRun.lock_path().with_name("heavy-run-server.log")

    def _spawn_server_process(self) -> subprocess.Popen[bytes]:
        with self.log_path().open("ab") as output:
            return subprocess.Popen(
                ChildSearchPath.this_package().isolated_argv(
                    f"from {main.__module__} import {main.__name__}; {main.__name__}()",
                    "--launch", self.launch().to_argument(),
                ),
                stdin=subprocess.DEVNULL,
                stdout=output,
                stderr=subprocess.STDOUT,
                env=ChildSearchPath.this_package().environment(),
                start_new_session=True,
            )

    @classmethod
    def outcome(cls, request: HeavyRequest) -> HeavyOutcome:
        """Use local execution only when connection failed before submission.

        A failed or disconnected admitted execution never becomes a second local run.
        """

        # Admission and worker keys need this same manifest; read it before
        # creating a receipt or connecting to a server under another app's Python.
        _ = RuntimeRef.running().manifest
        CoordinatorLifetime.running().refreshed().require_admission()
        journal = ReceiptJournal.default()
        journal.prepare(request)
        print(f'nra: operation {request.operation.hex}; recover with nra operation {request.operation.hex}', file=sys.stderr, flush=True)
        client = cls(request=request)
        try:
            try:
                connected = client.connect(timeout=cls.connect_seconds)
            except EndpointLaunchMismatchError as refusal:
                return RunsHere(f"the host's heavy NRA server runs other NRA code: {refusal}", request)
            if not connected:
                return RunsHere(f"the host's heavy NRA server did not start; see {cls.log_path()}", request)
            print(
                "nra: connected to the host's heavy NRA server; submitting once "
                "(a slot per repository, more while memory allows)",
                file=sys.stderr,
                flush=True,
            )
            waited = ExecutionWaitResult.from_wire(client.execute(request))
            return HeavyOutcome.from_wait(waited, request, journal)
        finally:
            client.disconnect()


class HeavyOutcome(ABC):
    """How a heavy run gets its result: from the host's server, or in this process."""

    @staticmethod
    def from_wait(
        waited: ExecutionWaitResult, request: HeavyRequest, journal: ReceiptJournal,
    ) -> HeavyOutcome:
        """Decode one terminal reply without turning cancellation into a second run."""
        if waited.status == ExecutionStatus.CANCELLED.value:
            receipt = journal.read(request.operation)
            record = waited.execution
            if record is None:
                original_execution_id = receipt.inspect_execution(
                    lambda execution_id: execution_id,
                    lambda retained: retained.execution_id,
                )
                if original_execution_id != waited.execution_id:
                    raise RuntimeError("The interrupted wait belongs to another execution")
                return receipt.inspect_execution(
                    lambda _execution_id: WaitInterrupted(request),
                    lambda retained: HeavyOutcome.from_record(receipt, retained),
                )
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


@dataclass(frozen=True)
class RunsHere(HeavyOutcome):
    """No server of this code answered. The run executes in this process, queued behind any other
    heavy run, and says so: a server that silently failed would put every concurrent gate back
    in its own 1-3 GB process."""

    reason: str
    request: HeavyRequest

    def result(self, own: Callable[[], int]) -> int:
        CoordinatorLifetime.running().refreshed().require_admission()
        print(f"nra: {self.reason}; running in this process instead", file=sys.stderr, flush=True)
        journal = ReceiptJournal.default()
        journal.change(self.request.operation, lambda receipt: receipt.submitted())
        with HeavyRun.held(), journal.read_inputs(self.request.operation).activated():
            answer = HeavyAnswer.capture(own)
        journal.change(self.request.operation, lambda receipt: receipt.local_completed(answer))
        return answer.replay()


def heavy_run[Invocation: AnalysisInvocation](
    run: Callable[[Invocation], int],
) -> Callable[[Invocation], int]:
    """Run an entry point through the host server with its owner's declared input scope."""

    @wraps(run)
    def heavy(invocation: Invocation) -> int:
        if HeavyRun.holding():
            return run(invocation)
        return HeavyRunClient.outcome(invocation.heavy_request).result(lambda: run(invocation))

    return heavy


def main() -> None:
    """The server process. It is started as `-c "from ... import main; main()"`, never as
    `-m`: under `-m` this module would run as `__main__` beside its imported copy, with a second
    `HeavyRun` whose lock the requests it runs cannot see, and it would hand them to itself."""

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    launch = EndpointLaunch.from_argument(sys.argv[sys.argv.index("--launch") + 1])
    serve_forever(HeavyRunServer().launched_by(launch))
