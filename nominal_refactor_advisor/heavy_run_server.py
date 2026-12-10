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
import io
import logging
import os
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import Future
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from dataclasses import asdict, dataclass
from functools import cache, wraps
from importlib import import_module
from pathlib import Path
from typing import Any, ClassVar, Protocol, cast

from pycodify import Assignment, generate_python_source
from zmqruntime.config import ZMQConfig
from zmqruntime.execution import ExecutionClient, ExecutionServer, ExecutionWaitResult
from zmqruntime.messages import (
    EndpointLaunch,
    EndpointLaunchMismatchError,
    ExecuteRequest,
    ExecutionRecord,
)
from zmqruntime.runner import serve_forever

from nominal_refactor_advisor.cache_paths import advisor_cache_layout
from nominal_refactor_advisor.child_search_path import ChildSearchPath
from nominal_refactor_advisor.exit_status import ExitStatus
from nominal_refactor_advisor.fork_point_types import ForkPointTypes
from nominal_refactor_advisor.heavy_run_zygote import (
    InterruptJob,
    RunJob,
    StopZygote,
    ZygoteCommand,
    start_zygote,
)
from nominal_refactor_advisor.result_reuse import ResultReuse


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


@cache
def code_identity() -> str:
    """Which NRA code this process imported: its package directory and every source file's size
    and modification time. The server answers only requests from the code it is running."""

    package = Path(__file__).resolve().parent
    digest = hashlib.sha256(str(package).encode())
    for source in sorted(package.rglob("*.py")):
        status = source.stat()
        digest.update(f"{source.relative_to(package)}:{status.st_size}:{status.st_mtime_ns}".encode())
    return digest.hexdigest()[:16]


@dataclass(frozen=True)
class HeavyRequest:
    """One heavy `nra` invocation: its arguments after `nra`, where it ran, the code it expects."""

    argv: tuple[str, ...]
    cwd: str
    code: str

    @classmethod
    def here(cls, argv: Sequence[str]) -> HeavyRequest:
        return cls(tuple(argv), os.getcwd(), code_identity())

    def source(self) -> str:
        """This request as Python source, which the server executes to rebuild it."""
        return generate_python_source(Assignment("request", self))

    @classmethod
    def from_source(cls, source: str) -> HeavyRequest:
        namespace: dict[str, object] = {}
        exec(compile(source, "<nra heavy request>", "exec"), namespace)
        return cast(HeavyRequest, namespace["request"])


class OtherNraCode(RuntimeError):
    """The server's code is not the code a request expects, or its zygote is gone; the request's
    run fails in the server and the caller runs it itself."""


@dataclass(frozen=True)
class HeavyAnswer:
    """What a request printed and returned."""

    exit_code: int
    stdout: str
    stderr: str

    @classmethod
    def failed(cls, reason: str) -> HeavyAnswer:
        """The answer for a job whose worker died before answering."""
        return cls(1, "", f"nra: the heavy-run worker failed: {reason}\n")

    @classmethod
    def of(cls, record: ExecutionRecord) -> HeavyAnswer:
        """The answer a completed record carries: `finalize_execution_record` puts it there."""
        return cls(**cast(dict[str, Any], record.results_summary))

    def replay(self) -> int:
        """Print the answer as the run would have, and return its exit code."""
        sys.stdout.write(self.stdout)
        sys.stderr.write(self.stderr)
        sys.stdout.flush()
        sys.stderr.flush()
        return self.exit_code


class _Cli(Protocol):
    def main(self, *, hard_exit_on_deadline: bool = False) -> int: ...


def _run_in_this_process(request: HeavyRequest) -> HeavyAnswer:
    """Run `request` here, in a worker the zygote forked and admitted for it, as `nra` would in its
    directory, capturing what it prints. A run that raises answers as a process would: its
    traceback on stderr and exit code 1, so the caller prints the failure instead of running it a
    second time. Output a child process writes straight to file descriptors 1 and 2 is not
    captured."""

    cli = cast(_Cli, import_module(".cli", __package__))
    out, err = io.StringIO(), io.StringIO()
    saved_argv, saved_cwd = sys.argv, os.getcwd()
    sys.argv = ["nra", *request.argv]
    try:
        os.chdir(request.cwd)
        with redirect_stdout(out), redirect_stderr(err), HeavyRun.entered():
            try:
                exit_code = cli.main(hard_exit_on_deadline=False)
            except SystemExit as exit:
                exit_code = ExitStatus.of(exit)
            except Exception:
                traceback.print_exc()
                exit_code = 1
    finally:
        sys.argv = saved_argv
        os.chdir(saved_cwd)
    return HeavyAnswer(exit_code, out.getvalue(), err.getvalue())


@dataclass(frozen=True)
class HeavyRunConfig(ZMQConfig):
    """The server's address, one per cache home, apart from OpenHCS's.

    Its sockets live in the user's runtime directory (`$XDG_RUNTIME_DIR`, else the temporary
    directory), in a directory named for a digest of the cache home. Not under the cache home:
    a Unix socket path holds at most 107 bytes, and a cache home a user chooses can be longer,
    which killed the server at startup (nra-forge, #nra 31189); and the cache sweep evicts
    directories there, which removed a live server's sockets."""

    app_name: str = "nra"

    def socket_root(self) -> Path:
        cache_home = str(advisor_cache_layout.persistent_cache_home().resolve())
        digest = hashlib.sha256(cache_home.encode()).hexdigest()[:12]
        runtime = os.environ.get("XDG_RUNTIME_DIR") or tempfile.gettempdir()
        return Path(runtime) / f"nra-heavy-run-{digest}"


class HeavyRunServer(ExecutionServer):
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
        self._zygote_pid, self._zygote = start_zygote(
            _run_in_this_process, HeavyAnswer.failed, self._warm_zygote
        )
        super().__init__(config=HeavyRunConfig())
        self._last_finished = time.monotonic()
        self._answers: dict[str, HeavyAnswer] = {}
        self._waiting: dict[str, Future[HeavyAnswer]] = {}
        self._sending = threading.Lock()
        self._queue_workers: list[threading.Thread] = []
        threading.Thread(target=self._receive_answers, daemon=True).start()

    @classmethod
    def _warm_zygote(cls) -> None:
        """Warm the CLI imports and result reuse in the zygote once before it forks workers."""
        import_module(".cli", __package__)
        ResultReuse.keep(reports=cls.kept_reports)
        ForkPointTypes.keep_warm()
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

    def _interrupt_execution(self, execution_id: str) -> int:
        """Cancel one waiting or running job in the zygote."""
        self._answers.pop(execution_id, None)
        return 1 if self._send_to_zygote(InterruptJob(execution_id)) else 0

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
                execution_id, answer = self._zygote.recv()
                waiting = self._waiting.pop(execution_id, None)
                if waiting is not None and not waiting.done():
                    waiting.set_result(answer)
        except (EOFError, OSError):
            gone = OtherNraCode(f"its zygote (PID {self._zygote_pid}) exited")
            for waiting in list(self._waiting.values()):
                if not waiting.done():
                    waiting.set_exception(gone)
            self.request_shutdown()

    def execute_task(self, execution_id: str, request: ExecuteRequest) -> dict[str, object]:
        heavy = HeavyRequest.from_source(request.pipeline_code)
        if heavy.code != code_identity():
            raise OtherNraCode(
                "it imported NRA code whose files have changed since it started; "
                "it answers when it next starts"
            )
        answer: Future[HeavyAnswer] = Future()
        self._waiting[execution_id] = answer
        if not self._send_to_zygote(RunJob(execution_id, heavy.cwd, heavy)):
            self._waiting.pop(execution_id, None)
            raise OtherNraCode(f"its zygote (PID {self._zygote_pid}) exited")
        try:
            self._answers[execution_id] = answer.result()
        except BaseException:
            self._waiting.pop(execution_id, None)
            raise
        self._last_finished = time.monotonic()
        return {}

    def finalize_execution_record(self, record: ExecutionRecord) -> None:
        """Put the answer in the completed record, which is what the waiting client receives."""

        record.results_summary = asdict(self._answers.pop(record.execution_id))

    def has_unfinished_work(self) -> bool:
        lingering = time.monotonic() - self._last_finished < self.idle_seconds
        return super().has_unfinished_work() or lingering


class HeavyRunClient(ExecutionClient[HeavyRequest, None]):
    """A heavy run's side: start the host's server when none runs, submit, wait for the answer."""

    connect_seconds: ClassVar[float] = 60.0

    def __init__(self) -> None:
        config = HeavyRunConfig()
        super().__init__(config.default_port, persistent=True, config=config)

    def serialize_task(self, task: HeavyRequest, config: None) -> ExecuteRequest:
        return ExecuteRequest(subject_id=task.cwd, pipeline_code=task.source(), config_params={})

    def send_data(self, data: object) -> None:
        """Heavy runs travel on the control channel only."""

    @staticmethod
    def log_path() -> Path:
        """The server's log: a file in the cache home, which the sweep never removes."""
        return HeavyRun.lock_path().with_name("heavy-run-server.log")

    def _spawn_server_process(self) -> subprocess.Popen[bytes]:
        with self.log_path().open("ab") as output:
            return subprocess.Popen(
                [
                    sys.executable,
                    "-P",
                    "-c",
                    f"from {main.__module__} import {main.__name__}; {main.__name__}()",
                    "--launch",
                    self.launch().to_argument(),
                ],
                stdin=subprocess.DEVNULL,
                stdout=output,
                stderr=subprocess.STDOUT,
                env=ChildSearchPath.this_package().environment(),
                start_new_session=True,
            )

    @classmethod
    def outcome(cls, request: HeavyRequest) -> HeavyOutcome:
        """The server's answer to `request`, or why this process must run it."""

        client = cls()
        try:
            if not client.connect(timeout=cls.connect_seconds):
                return RunsHere(f"the host's heavy NRA server did not start; see {cls.log_path()}")
            print(
                "nra: running this in the host's heavy NRA server (a slot per repository, more "
                "while memory allows)",
                file=sys.stderr,
                flush=True,
            )
            waited = ExecutionWaitResult.from_wire(client.execute(request))
            record = waited.require_completed_execution(
                "the host's heavy NRA server could not answer",
                expected_execution_id=str(waited.execution_id),
            )
        except EndpointLaunchMismatchError as refusal:
            return RunsHere(f"the host's heavy NRA server runs other NRA code: {refusal}")
        except RuntimeError as failure:
            return RunsHere(str(failure))
        finally:
            client.disconnect()
        return ServerAnswered(HeavyAnswer.of(record))


class HeavyOutcome(ABC):
    """How a heavy run gets its result: from the host's server, or in this process."""

    @abstractmethod
    def result(self, own: Callable[[], int]) -> int:
        """The run's exit code; `own` runs it in this process."""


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

    def result(self, own: Callable[[], int]) -> int:
        print(f"nra: {self.reason}; running in this process instead", file=sys.stderr, flush=True)
        with HeavyRun.held():
            return own()


def heavy_run[**Params](
    request_argv: Callable[Params, Sequence[str]],
) -> Callable[[Callable[Params, int]], Callable[Params, int]]:
    """Decorate a heavy entry point: it runs in the host's heavy NRA server, or in this process
    under `HeavyRun` when no server of this code answers. `request_argv` spells the call as the
    `nra` arguments that would make it."""

    def decorate(run: Callable[Params, int]) -> Callable[Params, int]:
        @wraps(run)
        def heavy(*args: Params.args, **kwargs: Params.kwargs) -> int:
            if HeavyRun.holding():
                return run(*args, **kwargs)
            request = HeavyRequest.here(request_argv(*args, **kwargs))
            return HeavyRunClient.outcome(request).result(lambda: run(*args, **kwargs))

        return heavy

    return decorate


def main() -> None:
    """The server process. It is started as `-c "from ... import main; main()"`, never as
    `-m`: under `-m` this module would run as `__main__` beside its imported copy, with a second
    `HeavyRun` whose lock the requests it runs cannot see, and it would hand them to itself."""

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    launch = EndpointLaunch.from_argument(sys.argv[sys.argv.index("--launch") + 1])
    serve_forever(HeavyRunServer().launched_by(launch))
