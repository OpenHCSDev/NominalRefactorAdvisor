"""Shared resident analysis process for concurrent read-only `--diff-base` runs.

Instead of forking a fresh 1.57 GiB worker per caller (and serializing one job per repo),
`HeavyRunServer` spawns this sibling process once at startup alongside the single-threaded
fork `Zygote`. Concurrent `--diff-base` callers execute in worker threads inside ONE
resident process, sharing immutable content-addressed `ParsedModule` projection batches,
`ModuleSummary` query records, horizontal unification frontiers, and `ResultReuse` caches
with per-request `ContextVar` isolation (`ExecutionWorkingDirectory`, `ExecutionArgv`,
`ExecutionCancelToken`, `ContextStreamCapture`, `HeavyRunProgress`, `ForkPointTypes`).
"""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
import gc
from multiprocessing.connection import Connection, Pipe
import os
import signal
import threading
import traceback

from nominal_refactor_advisor.ast_tools import (
    flush_family_sqlite_stores,
    release_process_heap_pages,
)
from nominal_refactor_advisor.fork_point_types import ForkPointTypes, NeverWarm
from nominal_refactor_advisor.heavy_run_progress import HeavyRunProgress, RunningProgress
from nominal_refactor_advisor.heavy_run_reservations import HostMemory, ResidentDiffLane
from nominal_refactor_advisor.heavy_run_zygote import (
    FinishedJob,
    JobCommandTarget,
    ProgressedJob,
    RunJob,
    ZygoteCommand,
)
from nominal_refactor_advisor.resident_store import (
    ContextStreamCapture,
    ExecutionCancelToken,
    ResidentRepoStore,
)
from nominal_refactor_advisor.result_reuse import ResultReuse


class ResidentAnalyzer[Request, Answer](JobCommandTarget[Request, Answer]):
    """Multi-threaded shared resident worker serving `ResidentDiffLane` jobs."""

    _MEMORY_POLL_SECONDS = 1.0

    def __init__(
        self,
        conn: Connection,
        run: Callable[[Request], Answer],
        failed: Callable[[str], Answer],
    ) -> None:
        self._conn = conn
        self._run = run
        self._failed = failed
        self._send_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._active_cancels: dict[str, threading.Event] = {}
        self._active_futures: dict[str, Future[None]] = {}
        self._stop_event = threading.Event()
        # Execute one resident job at a time on CPython's GIL while admitting up to
        # `ResidentDiffLane.slot_limit()` callers in `HeavyRunServer` (zero fork, zero
        # QUEUED memory-shortfall stalls, single active working set instead of N×1.5 GiB).
        self._pool = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="nra-resident",
        )
        self._monitor = threading.Thread(
            target=self._memory_watchdog_loop,
            name="nra-resident-mem",
            daemon=True,
        )

    def _send_reply(self, reply: object) -> None:
        with self._send_lock:
            try:
                self._conn.send(reply)
            except (BrokenPipeError, EOFError, OSError):
                pass

    def _memory_watchdog_loop(self) -> None:
        """Shed cached entries on pressure and cancel newest active job on emergency low RAM."""
        while not self._stop_event.wait(self._MEMORY_POLL_SECONDS):
            try:
                memory = HostMemory.read()
            except OSError:
                continue
            if memory.available_kib < memory.critical_floor_kib():
                evicted = ResidentRepoStore.shed() + ResultReuse.clear()
                if evicted > 0:
                    gc.collect()
                    release_process_heap_pages()
            if memory.available_kib < memory.emergency_floor_kib():
                with self._state_lock:
                    newest_id = next(reversed(self._active_cancels), None)
                    cancel_event = (
                        self._active_cancels.get(newest_id)
                        if newest_id is not None
                        else None
                    )
                if cancel_event is not None:
                    cancel_event.set()

    def enqueue_job(self, command: RunJob[Request, Answer]) -> None:
        job_id = command.job_id
        cancel_event = threading.Event()
        with self._state_lock:
            self._active_cancels[job_id] = cancel_event
            future = self._pool.submit(
                self._execute_job, job_id, command.request, cancel_event
            )
            self._active_futures[job_id] = future

    def _execute_job(
        self,
        job_id: str,
        request: Request,
        cancel_event: threading.Event,
    ) -> None:
        def _publish(progress: HeavyRunProgress) -> None:
            self._send_reply(ProgressedJob[Answer](job_id, progress))

        try:
            if cancel_event.is_set():
                self._send_reply(FinishedJob(job_id, self._failed("cancelled")))
                return
            self._send_reply(ProgressedJob[Answer](job_id, RunningProgress()))
            with (
                ExecutionCancelToken.activated(cancel_event),
                HeavyRunProgress.scoped_publisher(_publish),
                ForkPointTypes.scoped(NeverWarm()),
            ):
                answer = self._run(request)
            self._send_reply(FinishedJob(job_id, answer))
        except BaseException:  # noqa: BLE001
            self._send_reply(FinishedJob(job_id, self._failed(traceback.format_exc())))
        finally:
            flush_family_sqlite_stores()
            with self._state_lock:
                self._active_cancels.pop(job_id, None)
                self._active_futures.pop(job_id, None)
            gc.collect()
            release_process_heap_pages()

    def interrupt(self, job_id: str) -> None:
        with self._state_lock:
            cancel_event = self._active_cancels.get(job_id)
            future = self._active_futures.get(job_id)
        if cancel_event is not None:
            cancel_event.set()
        if future is not None and future.cancel():
            with self._state_lock:
                self._active_cancels.pop(job_id, None)
                self._active_futures.pop(job_id, None)
            self._send_reply(FinishedJob(job_id, self._failed("cancelled")))
        elif cancel_event is None and future is None:
            self._send_reply(FinishedJob(job_id, self._failed("cancelled")))

    def stop_all(self) -> None:
        self._stop_event.set()
        with self._state_lock:
            cancels = list(self._active_cancels.values())
        for cancel_event in cancels:
            cancel_event.set()
        self._pool.shutdown(wait=False, cancel_futures=True)

    def serve(self) -> None:
        self._monitor.start()
        try:
            while True:
                command: ZygoteCommand[Request, Answer] = self._conn.recv()
                if not isinstance(command, ZygoteCommand):
                    raise TypeError(
                        f"Expected a ZygoteCommand, got {type(command).__name__}"
                    )
                if not command.apply(self):
                    return
        except (EOFError, OSError):
            self.stop_all()
        finally:
            self.stop_all()
            try:
                self._conn.close()
            except OSError:
                pass


def start_resident_analyzer[Request, Answer](
    run: Callable[[Request], Answer],
    failed: Callable[[str], Answer],
    warm: Callable[[], None],
) -> tuple[int, Connection]:
    """Fork the shared resident analyzer while the server has one thread; warm and serve."""
    server_end, worker_end = Pipe(duplex=True)
    pid = os.fork()
    if pid == 0:
        server_end.close()
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        try:
            ContextStreamCapture.install()
            ResidentRepoStore.enable()
            warm()
            ResidentAnalyzer(worker_end, run, failed).serve()
        finally:
            flush_family_sqlite_stores()
            os._exit(0)
    worker_end.close()
    return pid, server_end
