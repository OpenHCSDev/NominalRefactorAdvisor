from __future__ import annotations
from collections.abc import Callable
import gc
from multiprocessing.connection import Connection
import os
import signal
import threading
import time
import traceback
from types import FrameType
from nominal_refactor_advisor.ast_tools import flush_family_sqlite_stores, release_process_heap_pages
from nominal_refactor_advisor.fork_point_types import ForkPointTypes, NeverWarm
from nominal_refactor_advisor.heavy_run_progress import HeavyRunProgress, RunningProgress
from nominal_refactor_advisor.heavy_run_zygote import (
    FinishedJob,
    JobCommandTarget,
    ProgressedJob,
    RunJob,
    WorkerReady,
)
from nominal_refactor_advisor.resident_store import ContextStreamCapture, ExecutionCancelled, ExecutionCancelToken, ResidentRepoStore
from nominal_refactor_advisor.result_reuse import ResultReuse
from nominal_refactor_advisor.worker_plan import NraHostProcesses
from nominal_refactor_advisor.heavy_run_zygote import InterruptJob, StopZygote

class ResidentAnalyzer[Request, Answer](JobCommandTarget[Request, Answer]):
    _POST_JOB_TRIM_RSS_KIB = 512 * 1024
    _SHED_RSS_KIB = 900 * 1024
    _RECYCLE_RSS_KIB = 1_150 * 1024
    _SHED_RECYCLE_RSS_KIB = 512 * 1024
    _IDLE_SHED_KIB = 256 * 1024
    _IDLE_SHED_SECONDS = 120.0
    _IDLE_POLL_SECONDS = 2.0
    def __init__(self, conn: Connection, run: Callable[[Request], Answer], failed: Callable[[str], Answer]) -> None:
        self._conn = conn
        self._run = run
        self._failed = failed
        self._cancel_event = threading.Event()
        self._shed_requested = False
        self._recycle_requested = False
    def handle_cancel_signal(self, _signum: int, _frame: FrameType | None) -> None: self._cancel_event.set()
    def handle_shed_signal(self, _signum: int, _frame: FrameType | None) -> None: self._shed_requested = True
    def _shed_caches(self, *, recycle_if_fragmented: bool=False) -> None:
        if ResidentRepoStore.shed() + ResultReuse.clear() > 0:
            gc.collect()
            release_process_heap_pages()
        if recycle_if_fragmented and NraHostProcesses.current_footprint_kib() > self._SHED_RECYCLE_RSS_KIB: self._recycle_requested = True
    def _maybe_shed(self, *, recycle_if_fragmented: bool = False) -> None:
        if not self._shed_requested: return
        self._shed_requested = False
        self._shed_caches(recycle_if_fragmented=recycle_if_fragmented)
    def _enforce_rss_ceiling(self) -> None:
        if NraHostProcesses.current_footprint_kib() <= self._POST_JOB_TRIM_RSS_KIB: return
        if ResidentRepoStore.trim_post_job() > 0:
            gc.collect()
            release_process_heap_pages()
        if NraHostProcesses.current_footprint_kib() <= self._SHED_RSS_KIB: return
        self._shed_caches()
        if NraHostProcesses.current_footprint_kib() > self._RECYCLE_RSS_KIB: self._recycle_requested = True
    def _send_reply(self, reply: object) -> None:
        try: self._conn.send(reply)
        except (BrokenPipeError, EOFError, OSError): pass
    def enqueue_job(self, command: RunJob[Request, Answer]) -> None:
        job_id = command.job_id
        self._maybe_shed()
        def _publish(progress: HeavyRunProgress) -> None:
            self._maybe_shed()
            self._send_reply(ProgressedJob[Answer](job_id, progress))
        was_cancelled = False
        try:
            self._send_reply(ProgressedJob[Answer](job_id, RunningProgress()))
            with (
                ExecutionCancelToken.activated(self._cancel_event),
                HeavyRunProgress.scoped_publisher(_publish),
                ForkPointTypes.scoped(NeverWarm()),
            ):
                ExecutionCancelToken.check("startup")
                answer = self._run(command.request)
            self._send_reply(FinishedJob(job_id, answer))
        except ExecutionCancelled:
            was_cancelled = True
            self._send_reply(FinishedJob(job_id, self._failed("cancelled")))
        except BaseException:  # noqa: BLE001
            self._send_reply(FinishedJob(job_id, self._failed(traceback.format_exc())))
        finally:
            if was_cancelled:
                self._shed_requested = False
                self._shed_caches(recycle_if_fragmented=True)
            else: self._maybe_shed(recycle_if_fragmented=True)
            flush_family_sqlite_stores()
            gc.collect()
            release_process_heap_pages()
            self._enforce_rss_ceiling()
            self._cancel_event.clear()
            if not self._recycle_requested: self._send_reply(WorkerReady[Answer](job_id))
    def interrupt(self, job_id: str) -> None:
        self._cancel_event.set()
        self._send_reply(FinishedJob(job_id, self._failed("cancelled")))
        self._cancel_event.clear()
        self._send_reply(WorkerReady[Answer](job_id))
    def stop_all(self) -> None: self._cancel_event.set()
    def serve(self) -> None:
        idle_since = time.monotonic()
        try:
            while not self._recycle_requested:
                self._maybe_shed(recycle_if_fragmented=True)
                if self._recycle_requested: return
                try:
                    if not self._conn.poll(self._IDLE_POLL_SECONDS):
                        if time.monotonic() - idle_since >= self._IDLE_SHED_SECONDS and NraHostProcesses.current_footprint_kib() > self._IDLE_SHED_KIB:
                            self._shed_caches(recycle_if_fragmented=True)
                            idle_since = time.monotonic()
                        continue
                    command: RunJob[Request, Answer] | InterruptJob[Request, Answer] | StopZygote[Request, Answer] = self._conn.recv()
                except InterruptedError: continue
                if not isinstance(command, (RunJob, InterruptJob, StopZygote)): raise TypeError(f'Expected a ZygoteCommand, got {type(command).__name__}')
                if not command.apply(self): return
                idle_since = time.monotonic()
        except (EOFError, OSError): self.stop_all()
        finally:
            self.stop_all()
            try: self._conn.close()
            except OSError: pass

def run_resident_analyzer[Request, Answer](worker_end: Connection, run: Callable[[Request], Answer], failed: Callable[[str], Answer], warm: Callable[[], None]) -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    analyzer = ResidentAnalyzer(worker_end, run, failed)
    signal.signal(signal.SIGUSR1, analyzer.handle_cancel_signal)
    signal.signal(signal.SIGUSR2, analyzer.handle_shed_signal)
    signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGUSR1, signal.SIGUSR2})
    try:
        ContextStreamCapture.install()
        ResidentRepoStore.enable()
        warm()
        analyzer.serve()
    finally:
        flush_family_sqlite_stores()
        os._exit(0)
