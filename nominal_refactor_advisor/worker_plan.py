from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cached_property
import gc
import hashlib
import multiprocessing
import mmap
import os
import time
from pathlib import Path
import pickle
import resource
import selectors
import signal
import struct
import sys
import threading
import traceback
from typing import ClassVar, Self, TypeVar, cast

from psutil import NoSuchProcess
from zmqruntime.messages import ProcessIdentity

from nominal_refactor_advisor.cache_paths import advisor_cache_layout
from nominal_refactor_advisor.heavy_run_progress import StructuralProgress
from nominal_refactor_advisor.heavy_run_reservations import HeavyAuditLane, HostMemory
from nominal_refactor_advisor.resident_store import (
    ExecutionCancelToken,
    ExecutionWorkingDirectory,
    ResidentRepoStore,
)
from nominal_refactor_advisor.scan_cache import ScanCache
from nominal_refactor_advisor.descriptor_algebra import AliasProperty, ConstantProperty

WorkItemT = TypeVar("WorkItemT")
WorkResultT = TypeVar("WorkResultT")


def _analysis_process_pool_mp_context() -> multiprocessing.context.BaseContext | None:
    """Use copy-on-write workers for AST-heavy analysis pools on Linux.

    Python 3.14 defaults process pools to forkserver, making every cold worker
    import the full detector registry again and deserialize its own copy of the
    parsed repository.  Analysis pools receive immutable state and are created
    only after earlier parser pools have closed, so Linux fork preserves the
    existing isolation while sharing both the imported detector authority and
    the read-only AST graph.  Other platforms retain their supported default
    start method.
    """

    if threading.current_thread() is not threading.main_thread():
        return None
    return (
        multiprocessing.get_context("fork")
        if sys.platform.startswith("linux")
        else None
    )


class ParentBatchAllocation:
    """Compute batches retained by the process that receives worker results."""

    parent_batch_count = ConstantProperty[int](1)


def _claim_work_chunk(work_r: int) -> int | None:
    """Atomically claim the next 4-byte work-chunk index from a shared pipe."""
    raw = os.read(work_r, 4)
    if not raw:
        return None
    while len(raw) < 4:
        piece = os.read(work_r, 4 - len(raw))
        if not piece:
            return None
        raw += piece
    return cast(int, struct.unpack("<I", raw)[0])


def _pid_private_kib(pid: int | str) -> int:
    """Read `Private_Clean + Private_Dirty` in KiB from `/proc/{pid}/smaps_rollup`."""

    private_kib = 0
    try:
        rollup = Path(f"/proc/{pid}/smaps_rollup").read_text(encoding="ascii")
    except OSError:
        return 0
    for line in rollup.splitlines():
        if line.startswith(("Private_Clean:", "Private_Dirty:")):
            private_kib += int(line.split()[1])
    return private_kib


def _child_private_kib(parent_rss_kib: int) -> int:
    """Measure this forked worker's incremental physical RAM in KiB, excluding
    read-only COW pages shared with the parent and unrelated subprocesses."""

    private_kib = _pid_private_kib("self")
    self_hwm_kib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    hwm_delta_kib = max(0, self_hwm_kib - parent_rss_kib)
    return max(private_kib, hwm_delta_kib)


def _terminate_forked_children(
    children_fds_pids: Sequence[tuple[int, int]],
    *,
    max_child_kib: int,
    memory_cost: WorkerMemoryCost | None,
) -> None:
    """Close pipes, record live private KiB peaks, terminate, and reap forked children."""

    child_pids: list[int] = []
    for fd, pid in children_fds_pids:
        live_child_kib = _pid_private_kib(pid)
        if live_child_kib > max_child_kib:
            max_child_kib = live_child_kib
        child_pids.append(pid)
        try:
            os.close(fd)
        except OSError:
            pass
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    if max_child_kib > 0:
        (
            memory_cost if memory_cost is not None else WorkerMemoryCost.here()
        ).remember_peak(max_child_kib)
    remaining = list(child_pids)
    reap_deadline = time.monotonic() + 1.0
    while remaining and time.monotonic() < reap_deadline:
        still_alive: list[int] = []
        for pid in remaining:
            try:
                waited_pid, _ = os.waitpid(pid, os.WNOHANG)
            except ChildProcessError:
                continue
            if waited_pid == 0:
                still_alive.append(pid)
        remaining = still_alive
        if remaining:
            time.sleep(0.02)
    for pid in remaining:
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    for pid in remaining:
        try:
            os.waitpid(pid, 0)
        except ChildProcessError:
            pass


def fork_run_tasks(
    tasks: Sequence[Callable[[], WorkResultT]],
    *,
    parent_task: Callable[[], None] | None = None,
    close_fds: Sequence[int] = (),
    memory_cost: WorkerMemoryCost | None = None,
    flush_sqlite: bool = True,
    initialize_scan_cache: bool = True,
    worker_label: str = "forked worker",
) -> list[WorkResultT]:
    """Run independent callables in forked children with GC freeze, cancel checks, peak-RAM tracking, and eager reaping."""

    if not tasks:
        if parent_task is not None:
            parent_task()
        return []
    if threading.current_thread() is not threading.main_thread():
        results = [task() for task in tasks]
        if parent_task is not None:
            parent_task()
        if flush_sqlite:
            _flush_loaded_family_sqlite_stores()
        return results

    gc_was_enabled = gc.isenabled()
    froze_here = gc_was_enabled and gc.get_freeze_count() == 0
    if froze_here:
        _, gen1, gen2 = gc.get_count()
        if gen1 > 0 or gen2 > 0:
            gc.collect()
        gc.freeze()
    if gc_was_enabled:
        gc.disable()
    parent_rss_kib = NraHostProcesses._resident_kib(os.getpid()) or 0
    children: dict[int, tuple[int, int, bytearray]] = {}
    ordered: list[WorkResultT | None] = [None] * len(tasks)
    max_child_kib = 0
    try:
        sys.stdout.flush()
        sys.stderr.flush()
        for offset, task in enumerate(tasks):
            reader, writer = os.pipe()
            pid = os.fork()
            if pid == 0:
                os.close(reader)
                for open_fd in close_fds:
                    try:
                        os.close(open_fd)
                    except OSError:
                        pass
                for open_fd in children:
                    os.close(open_fd)
                gc.disable()
                if initialize_scan_cache and ScanCache.active() is None:
                    ScanCache.initialize_worker()
                try:
                    try:
                        value = task()
                        if flush_sqlite:
                            _flush_loaded_family_sqlite_stores()
                        payload = pickle.dumps(
                            (True, value, _child_private_kib(parent_rss_kib)),
                            protocol=pickle.HIGHEST_PROTOCOL,
                        )
                    except BaseException:  # noqa: BLE001
                        if flush_sqlite:
                            _flush_loaded_family_sqlite_stores()
                        payload = pickle.dumps(
                            (False, traceback.format_exc(), 0),
                            protocol=pickle.HIGHEST_PROTOCOL,
                        )
                    with os.fdopen(writer, "wb") as out:
                        out.write(payload)
                    sys.stdout.flush()
                    sys.stderr.flush()
                finally:
                    os._exit(0)
            os.close(writer)
            children[reader] = (offset, pid, bytearray())

        if parent_task is not None:
            parent_task()
        if flush_sqlite:
            _flush_loaded_family_sqlite_stores()

        with selectors.DefaultSelector() as selector:
            for fd in children:
                selector.register(fd, selectors.EVENT_READ)
            while children:
                ExecutionCancelToken.check("fork_pool")
                events = selector.select(timeout=0.5)
                if not events:
                    continue
                for sel_key, _ in events:
                    fd = sel_key.fd
                    offset, pid, buf = children[fd]
                    chunk = os.read(fd, 1 << 20)
                    if chunk:
                        buf += chunk
                        continue
                    selector.unregister(fd)
                    os.close(fd)
                    del children[fd]
                    _, status = os.waitpid(pid, 0)
                    if not buf:
                        raise RuntimeError(
                            f"{worker_label} exited without result (wait status {status})"
                        )
                    ok, payload_val, child_kib = pickle.loads(bytes(buf))
                    if not ok:
                        raise RuntimeError(f"{worker_label} failed:\n{payload_val}")
                    if child_kib > max_child_kib:
                        max_child_kib = child_kib
                    ordered[offset] = payload_val
    except BaseException:
        _terminate_forked_children(
            [(fd, pid) for fd, (_offset, pid, _buf) in list(children.items())],
            max_child_kib=max_child_kib,
            memory_cost=memory_cost,
        )
        raise
    finally:
        if gc_was_enabled:
            gc.enable()
        if froze_here:
            gc.unfreeze()

    if max_child_kib > 0:
        (memory_cost if memory_cost is not None else WorkerMemoryCost.here()).remember_peak(
            max_child_kib
        )
    return [cast(WorkResultT, item) for item in ordered]


def _fork_map_batches(
    items: Sequence[WorkItemT],
    worker_count: int,
    run_batch: Callable[[tuple[WorkItemT, ...]], list[WorkResultT]],
    *,
    parent_batch_count: int = ParentBatchAllocation().parent_batch_count,
    memory_cost: WorkerMemoryCost | None = None,
    parent_task: Callable[[], None] | None = None,
    close_fds: Sequence[int] = (),
    progress_label: str | None = None,
    item_label: Callable[[WorkItemT], str] | None = None,
) -> list[WorkResultT]:
    """Distribute work dynamically between the parent and its admitted forked children."""

    w = min(worker_count, len(items))
    inline_only = threading.current_thread() is not threading.main_thread() or w <= 1
    if inline_only:
        single_results = run_batch(tuple(items)) if items else []
        if parent_task is not None:
            parent_task()
        _flush_loaded_family_sqlite_stores()
        return single_results
    effective_parent_batch_count = 0 if parent_task is not None else parent_batch_count
    first_child_offset = max(1, parent_batch_count) if parent_task is not None else effective_parent_batch_count
    chunks: tuple[tuple[WorkItemT, ...], ...]
    if len(items) <= w:
        chunks = tuple((item,) for item in items)
        chunk_size = 1
    else:
        chunk_size = 1 if len(items) <= 1024 else max(1, (len(items) + 511) // 512)
        chunks = tuple(
            tuple(items[start : start + chunk_size])
            for start in range(0, len(items), chunk_size)
        )
    work_r, work_w = os.pipe()
    try:
        os.write(work_w, b"".join(struct.pack("<I", idx) for idx in range(len(chunks))))
    finally:
        os.close(work_w)
    work_r_open = True

    slot_size = 128
    progress_map: mmap.mmap | None = (
        mmap.mmap(-1, w * slot_size) if progress_label is not None else None
    )

    def _write_slot(slot_idx: int, completed: int, label: str) -> None:
        if progress_map is None:
            return
        encoded = label.encode("utf-8", errors="ignore")[: slot_size - 8]
        header = struct.pack("<II", completed, len(encoded))
        base = slot_idx * slot_size
        progress_map[base : base + 8] = header
        if encoded:
            progress_map[base + 8 : base + 8 + len(encoded)] = encoded

    def _publish_fork_progress(total_items: int) -> None:
        if progress_map is None or progress_label is None:
            return
        done_count = 0
        active_labels: list[str] = []
        for slot_idx in range(w):
            base = slot_idx * slot_size
            done_slot, label_len = struct.unpack("<II", progress_map[base : base + 8])
            done_count += done_slot
            if label_len > 0:
                label_text = progress_map[base + 8 : base + 8 + min(label_len, slot_size - 8)].decode("utf-8", errors="ignore")
                if label_text and label_text not in active_labels:
                    active_labels.append(label_text)
        suffix = f"; active: {', '.join(active_labels[:3])}" if active_labels else ""
        StructuralProgress(
            f"{progress_label} ({done_count}/{total_items} done{suffix})"
        ).publish()

    def _run_dynamic(slot_idx: int) -> list[tuple[int, list[WorkResultT]]]:
        claimed: list[tuple[int, list[WorkResultT]]] = []
        completed = 0
        while True:
            ExecutionCancelToken.check("fork_pool")
            chunk_idx = _claim_work_chunk(work_r)
            if chunk_idx is None:
                break
            chunk = chunks[chunk_idx]
            label = item_label(chunk[0]) if item_label is not None and chunk else ""
            _write_slot(slot_idx, completed, label)
            claimed.append((chunk_idx, run_batch(chunk)))
            completed += len(chunk)
            _write_slot(slot_idx, completed, "")
        return claimed

    froze_here = gc.isenabled() and gc.get_freeze_count() == 0
    if froze_here:
        _, gen1, gen2 = gc.get_count()
        if gen1 > 0 or gen2 > 0:
            gc.collect()
        gc.freeze()
    parent_rss_kib = NraHostProcesses._resident_kib(os.getpid()) or 0
    children: dict[int, tuple[int, int, bytearray]] = {}
    chunk_results: list[tuple[int, list[WorkResultT]]] = []
    max_child_kib = 0
    try:
        sys.stdout.flush()
        sys.stderr.flush()
        for offset in range(first_child_offset, w):
            reader, writer = os.pipe()
            pid = os.fork()
            if pid == 0:
                os.close(reader)
                for open_fd in close_fds:
                    try:
                        os.close(open_fd)
                    except OSError:
                        pass
                for open_fd in children:
                    os.close(open_fd)
                gc.disable()
                if ScanCache.active() is None:
                    ScanCache.initialize_worker()
                try:
                    try:
                        worker_results = _run_dynamic(offset)
                        _flush_loaded_family_sqlite_stores()
                        payload = pickle.dumps(
                            (True, worker_results, _child_private_kib(parent_rss_kib))
                        )
                    except BaseException:  # noqa: BLE001
                        _flush_loaded_family_sqlite_stores()
                        payload = pickle.dumps((False, traceback.format_exc(), 0))
                    os.close(work_r)
                    with os.fdopen(writer, "wb") as out:
                        out.write(payload)
                    sys.stdout.flush()
                    sys.stderr.flush()
                finally:
                    os._exit(0)
            os.close(writer)
            children[reader] = (offset, pid, bytearray())

        if parent_task is not None:
            parent_task()
        elif effective_parent_batch_count > 0:
            chunk_results.extend(_run_dynamic(0))
        os.close(work_r)
        work_r_open = False
        _flush_loaded_family_sqlite_stores()

        with selectors.DefaultSelector() as selector:
            for fd in children:
                selector.register(fd, selectors.EVENT_READ)
            last_progress_at = time.monotonic()
            while children:
                ExecutionCancelToken.check("fork_pool")
                events = selector.select(timeout=0.5)
                if not events:
                    now = time.monotonic()
                    if progress_label is not None and now - last_progress_at >= 1.0:
                        _publish_fork_progress(len(items))
                        last_progress_at = now
                    continue
                for sel_key, _ in events:
                    fd = sel_key.fd
                    _offset, pid, buf = children[fd]
                    chunk = os.read(fd, 1 << 20)
                    if chunk:
                        buf += chunk
                        continue
                    selector.unregister(fd)
                    os.close(fd)
                    del children[fd]
                    _, status = os.waitpid(pid, 0)
                    if not buf:
                        raise RuntimeError(
                            f"forked analysis worker exited without result (wait status {status})"
                        )
                    ok, value, child_kib = pickle.loads(bytes(buf))
                    if not ok:
                        raise RuntimeError(f"forked analysis worker failed:\n{value}")
                    if child_kib > max_child_kib:
                        max_child_kib = child_kib
                    chunk_results.extend(value)
    except BaseException:
        _terminate_forked_children(
            [(fd, pid) for fd, (_offset, pid, _buf) in list(children.items())],
            max_child_kib=max_child_kib,
            memory_cost=memory_cost,
        )
        raise
    finally:
        if work_r_open:
            try:
                os.close(work_r)
            except OSError:
                pass
        if froze_here:
            gc.unfreeze()

    if max_child_kib > 0:
        (memory_cost if memory_cost is not None else WorkerMemoryCost.here()).remember_peak(
            max_child_kib
        )
    ordered: list[WorkResultT] = [cast(WorkResultT, None)] * len(items)
    for chunk_idx, batch_results in chunk_results:
        start = chunk_idx * chunk_size
        ordered[start : start + len(batch_results)] = batch_results
    return ordered


@dataclass(frozen=True)
class ProcessTreeMemory:
    """Physical pages charged to a process tree, counting shared COW pages proportionally."""

    proportional_kib: int

    @classmethod
    def read(cls, pid: int) -> ProcessTreeMemory:
        try:
            owner = ProcessIdentity.for_pid(pid)
            pids = (pid, *(process.pid for process in owner.descendants()))
        except NoSuchProcess:
            return cls(0)
        total = 0
        for current in pids:
            try:
                rollup = Path(f'/proc/{current}/smaps_rollup').read_text(encoding='ascii')
            except (FileNotFoundError, ProcessLookupError):
                continue
            total += next(int(line.split()[1]) for line in rollup.splitlines() if line.startswith('Pss:'))
        return cls(total)


@dataclass(frozen=True)
class NraHostProcesses:
    """The NRA processes running on this host that hold their own memory: each
    scan's top process, not the workers it forks (their pages are its own,
    copy-on-write, and their growth already shows in `MemAvailable`)."""

    resident_kib_by_pid: dict[int, int]

    _ENTRY_POINT_PREFIX = "nra"
    _PACKAGE = "nominal_refactor_advisor"
    _SERVER_MODULE = "nominal_refactor_advisor.heavy_run_server"

    @classmethod
    def read(cls) -> NraHostProcesses:
        own_pid = os.getpid()
        server_pids: set[int] = set()
        candidates: list[tuple[int, int, bool]] = []
        for entry in Path("/proc").iterdir():
            if not entry.name.isdigit():
                continue
            pid = int(entry.name)
            try:
                argv = (entry / "cmdline").read_bytes().split(b"\0")
                stat = (entry / "stat").read_text(encoding="ascii")
            except OSError:
                continue
            if cls._is_server_coordinator(argv):
                server_pids.add(pid)
                continue
            if not cls._runs_nra(argv):
                continue
            ppid = int(stat.rsplit(")", 1)[1].split()[1])
            candidates.append((pid, ppid, cls._is_zygote_worker(argv)))
        parents: dict[int, int] = {}
        resident: dict[int, int] = {own_pid: cls._resident_kib(own_pid) or 0}
        for pid, ppid, is_zygote in candidates:
            if pid != own_pid:
                if is_zygote and ppid in server_pids:
                    continue
                kib = cls._resident_kib(pid)
                if kib is not None:
                    resident[pid] = kib
            parents[pid] = ppid
        return cls(
            {
                pid: kib
                for pid, kib in resident.items()
                if pid == own_pid or parents.get(pid) not in parents
            }
        )

    @staticmethod
    def _is_python_executable(word: str) -> bool:
        return word.rsplit("/", 1)[-1].startswith("python")

    @classmethod
    def _inline_python_code(cls, argv: list[bytes]) -> str:
        """Return the `-c` source snippet for a Python invocation, or empty string."""

        words = [word.decode(errors="replace") for word in argv if word]
        if len(words) < 3 or not cls._is_python_executable(words[0]):
            return ""
        idx = 1
        while idx < len(words):
            word = words[idx]
            if word == "-c":
                return words[idx + 1] if idx + 1 < len(words) else ""
            if word == "-m" or not word.startswith("-"):
                return ""
            idx += 1
        return ""

    @classmethod
    def _is_server_coordinator(cls, argv: list[bytes]) -> bool:
        code = cls._inline_python_code(argv)
        return cls._SERVER_MODULE in code and "import main" in code

    @classmethod
    def _is_zygote_worker(cls, argv: list[bytes]) -> bool:
        code = cls._inline_python_code(argv)
        return cls._SERVER_MODULE in code and "_serve_zygote_fd" in code

    @classmethod
    def _runs_nra(cls, argv: list[bytes]) -> bool:
        """An `nra*` entry point (`bin/nra`, `nra-mcp`, run directly or by its
        interpreter with flags like `-I`), `python -m nominal_refactor_advisor`,
        or a resident/zygote worker launched via `python -I -c ... nominal_refactor_advisor...`;
        never a shell whose script merely mentions one."""

        words = [word.decode(errors="replace") for word in argv if word]
        if not words:
            return False
        if words[0].rsplit("/", 1)[-1].startswith(cls._ENTRY_POINT_PREFIX):
            return True
        if not cls._is_python_executable(words[0]):
            return False
        idx = 1
        while idx < len(words):
            word = words[idx]
            if word == "-m":
                return (
                    idx + 1 < len(words)
                    and words[idx + 1].split(".", 1)[0] == cls._PACKAGE
                )
            if word == "-c":
                code = words[idx + 1] if idx + 1 < len(words) else ""
                return cls._PACKAGE in code and not cls._is_server_coordinator(argv)
            if word.startswith("-"):
                idx += 1
                continue
            return word.rsplit("/", 1)[-1].startswith(cls._ENTRY_POINT_PREFIX)
        return False

    @staticmethod
    def _resident_kib(pid: int) -> int | None:
        try:
            statm = Path(f"/proc/{pid}/statm").read_text(encoding="ascii")
        except OSError:
            return None
        return int(statm.split()[1]) * os.sysconf("SC_PAGE_SIZE") // 1024

    @classmethod
    def current_rss_kib(cls) -> int:
        """Current process resident set size in KiB (0 when `/proc` is unavailable)."""

        return cls._resident_kib(os.getpid()) or 0

    def resident_kib(self) -> int:
        return sum(self.resident_kib_by_pid.values())

    def own_resident_kib(self) -> int:
        return self.resident_kib_by_pid[os.getpid()]


class AnalysisMemoryBudget(ABC):
    """The memory authority for analysis children of this process."""

    @abstractmethod
    def available_kib(self, host_available_kib: int) -> int: ...


class SharedHostMemoryBudget(AnalysisMemoryBudget):
    def available_kib(self, host_available_kib: int) -> int:
        processes = NraHostProcesses.read()
        return host_available_kib * processes.own_resident_kib() // max(1, processes.resident_kib())


@dataclass(frozen=True)
class AdmittedJobMemoryBudget(AnalysisMemoryBudget):
    peak_kib: int
    owner_pid: int

    def available_kib(self, host_available_kib: int) -> int:
        if os.getpid() != self.owner_pid:
            return 0
        used = ProcessTreeMemory.read(self.owner_pid).proportional_kib
        return min(host_available_kib, max(0, self.peak_kib - used))


class WorkerMemoryBudget:
    """An admitted worker inherits its job's cap; its children cannot open nested pools."""

    current: ClassVar[AnalysisMemoryBudget] = SharedHostMemoryBudget()

    @classmethod
    def admit(cls, peak_kib: int) -> None:
        cls.current = AdmittedJobMemoryBudget(peak_kib, os.getpid())


@dataclass(frozen=True)
class WorkerMemoryCost:
    """What one forked worker costs in incremental physical RAM: the largest
    private COW memory (`Private_Clean + Private_Dirty`, bounded below by self
    HWM growth above pre-fork parent RSS) reported by forked workers, remembered
    per working directory.

    Measuring each forked worker's own private pages avoids two bugs in the old
    `RUSAGE_CHILDREN.ru_maxrss` accounting: (1) unrelated mypy child processes
    peaking at 1.3–3.1 GB poisoned every directory's worker budget, collapsing
    12-core scans to serial `w=1`, and (2) `ru_maxrss` double-counted frozen
    read-only COW pages shared with the parent."""

    record: Path

    _RECORD_DIRECTORY: ClassVar[str] = "worker-private-peak"
    _MIN_WORKER_KIB: ClassVar[int] = 64_000
    _COW_LARGE_PARENT_KIB: ClassVar[int] = 524_288
    _COW_FLOOR_NUMERATOR: ClassVar[int] = 3
    _COW_FLOOR_DENOMINATOR: ClassVar[int] = 4
    _session_peaks: ClassVar[dict[Path, int]] = {}

    @classmethod
    def here(cls) -> Self:
        return cls.at(str(ExecutionWorkingDirectory.current()))

    @classmethod
    def at(cls, directory: str) -> Self:
        key = hashlib.sha1(directory.encode()).hexdigest()[:16]
        return cls(
            advisor_cache_layout.persistent_cache_home() / cls._RECORD_DIRECTORY / key
        )

    def _remembered_kib(self) -> int:
        try:
            return int(self.record.read_text(encoding="ascii"))
        except FileNotFoundError:
            return 0

    def kib(self, parent_resident_kib: int) -> int:
        measured = max(self._session_peaks.get(self.record, 0), self._remembered_kib())
        cow_floor = (
            parent_resident_kib * self._COW_FLOOR_NUMERATOR // self._COW_FLOOR_DENOMINATOR
            if parent_resident_kib >= self._COW_LARGE_PARENT_KIB
            else 0
        )
        if measured > 0:
            return max(self._MIN_WORKER_KIB, measured, cow_floor)
        return max(self._MIN_WORKER_KIB, parent_resident_kib // 2, cow_floor)

    def remember_peak(self, peak: int) -> None:
        """Keep `peak` KiB as this directory's measurement; a non-positive one says nothing."""
        if peak <= 0:
            return
        recorded = max(peak, self._session_peaks.get(self.record, 0))
        self._session_peaks[self.record] = recorded
        self.record.parent.mkdir(parents=True, exist_ok=True)
        staged = self.record.with_suffix(f".{os.getpid()}")
        staged.write_text(str(recorded), encoding="ascii")
        staged.replace(self.record)


@dataclass(frozen=True)
class QueryWorkerMemoryCost(WorkerMemoryCost):
    """Peak private memory of lightweight query-summary workers, separate from full detector scans."""

    _RECORD_DIRECTORY: ClassVar[str] = "query-worker-private-peak"


@dataclass(frozen=True)
class SynthesisWorkerMemoryCost(WorkerMemoryCost):
    """Peak private memory of forked codemod recipe synthesis workers.

    Recipe synthesis mutates AST, overlap-verdict, and operation-derivation caches
    in each forked child, so COW growth scales 1:1 with prewarmed parent RSS."""

    _RECORD_DIRECTORY: ClassVar[str] = "synthesis-worker-private-peak"
    _COW_LARGE_PARENT_KIB: ClassVar[int] = 262_144
    _COW_FLOOR_NUMERATOR: ClassVar[int] = 1
    _COW_FLOOR_DENOMINATOR: ClassVar[int] = 1


@dataclass(frozen=True)
class DetectorAnalysisWorkerPlan(ParentBatchAllocation):
    """Resolve detector-analysis process parallelism for one scan."""

    memory_cost_type: ClassVar[type[WorkerMemoryCost]] = WorkerMemoryCost

    requested_worker_count: int
    work_item_count: int
    minimum_auto_work_items: int = 4
    max_auto_worker_count: int = 16

    @property
    def memory_cost(self) -> WorkerMemoryCost:
        return self.memory_cost_type.here()

    def map(
        self,
        function: Callable[[WorkItemT], WorkResultT],
        items: Iterable[WorkItemT],
        *,
        initializer: Callable[..., None] = ScanCache.initialize_worker,
        initargs: tuple[object, ...] = (),
    ) -> list[WorkResultT]:
        """Run independent preparation tasks under this plan's worker budget."""
        item_list = list(items)
        if len(item_list) <= 1:
            return [function(item) for item in item_list]
        if (
            _analysis_process_pool_mp_context() is not None
            and initializer == ScanCache.initialize_worker
            and not initargs
        ):
            return _fork_map_batches(
                item_list,
                self.effective_worker_count,
                lambda batch: [function(item) for item in batch],
                parent_batch_count=self.parent_batch_count,
                memory_cost=self.memory_cost,
            )
        if not self.uses_process_pool:
            return [function(item) for item in item_list]
        with self.pool(initializer, initargs) as executor:
            return list(executor.map(function, item_list, chunksize=1))

    @contextmanager
    def pool(
        self, initializer: Callable[..., None], initargs: tuple[object, ...] = ()
    ) -> Iterator[ProcessPoolExecutor]:
        """The plan's worker pool. Workers fork from this process and share its parsed
        tree copy-on-write; the cyclic collector would walk every tracked object in
        each of them and dirty those pages, so the tree is frozen out of its reach
        while the pool runs."""

        froze_here = gc.isenabled() and gc.get_freeze_count() == 0
        if froze_here:
            gc.freeze()
        try:
            with ProcessPoolExecutor(
                max_workers=max(1, min(self.desired_worker_count, self.memory_worker_ceiling)),
                mp_context=_analysis_process_pool_mp_context(),
                initializer=initializer,
                initargs=initargs,
            ) as executor:
                yield executor
        finally:
            if froze_here:
                gc.unfreeze()

    @property
    def _worker_capacity(self) -> int:
        return self.memory_worker_ceiling + 1

    @property
    def effective_worker_count(self) -> int:
        if threading.current_thread() is not threading.main_thread():
            return 1
        count = max(1, min(self.desired_worker_count, self._worker_capacity))
        if ResidentRepoStore.is_enabled():
            return min(count, max(1, min(6, (os.cpu_count() or 2) // 2)))
        return count

    @property
    def desired_worker_count(self) -> int:
        if self.requested_worker_count == 0:
            if self.work_item_count < self.minimum_auto_work_items:
                return 1
            cpu_count = os.cpu_count()
            if cpu_count is None:
                cpu_count = 1
            return max(
                1,
                min(
                    self.max_auto_worker_count,
                    cpu_count,
                    self.work_item_count,
                ),
            )
        return max(1, min(self.requested_worker_count, self.work_item_count))

    @cached_property
    def memory_worker_ceiling(self) -> int:
        """How many workers this scan's share of the host's free memory holds.

        Every NRA scan on the host draws on one `MemAvailable`, and each one
        deciding alone that it may fill all of it is how ten agents' scans put a
        16 GB box 17 GB into swap (2026-12-09). The free memory is shared out in
        proportion to what each live NRA process holds, and this scan's share is
        divided by what one of its workers costs (`WorkerMemoryCost`). Read once,
        so every answer this plan gives agrees. Without `/proc` there is no
        ceiling."""

        try:
            memory = HostMemory.read()
        except OSError:
            return self.max_auto_worker_count
        spare_kib = HeavyAuditLane().budget_kib(memory)
        own_kib = NraHostProcesses._resident_kib(os.getpid())
        if own_kib is None:
            raise ProcessLookupError('The analysis process has no resident-memory record')
        budget_kib = WorkerMemoryBudget.current.available_kib(spare_kib)
        return budget_kib // max(1, self.memory_cost.kib(own_kib))

    @property
    def uses_process_pool(self) -> bool:
        return self.effective_worker_count > 1

    @property
    def process_map_chunksize(self) -> int:
        if not self.uses_process_pool:
            return 1
        return max(1, self.work_item_count // (self.effective_worker_count * 2))


class ReceivingAnalysisWorkerPlan(DetectorAnalysisWorkerPlan):
    """Receive parallel child work; compute when child capacity would run inline."""

    memory_cost_type = QueryWorkerMemoryCost

    _worker_capacity = AliasProperty[int]('memory_worker_ceiling')

    @property
    def parent_batch_count(self) -> int:
        return int(not self.uses_process_pool)


class RecipeSynthesisWorkerPlan(DetectorAnalysisWorkerPlan):
    """Memory-bounded fork plan for codemod recipe synthesis."""

    memory_cost_type = SynthesisWorkerMemoryCost

    @classmethod
    def for_synthesis_batch(cls, work_item_count: int) -> RecipeSynthesisWorkerPlan:
        return cls(
            requested_worker_count=0,
            work_item_count=work_item_count,
            minimum_auto_work_items=4,
            max_auto_worker_count=4,
        )

    @property
    def effective_worker_count(self) -> int:
        count = super().effective_worker_count
        if ResidentRepoStore.is_enabled():
            return min(count, 2)
        return count


def _flush_loaded_family_sqlite_stores() -> None:
    ast_tools_module = sys.modules.get(f"{__package__}.ast_tools")
    if ast_tools_module is not None:
        ast_tools_module.flush_family_sqlite_stores()
