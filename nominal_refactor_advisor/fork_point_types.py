"""Memory-admitted keyed mypy baselines owned by the heavy-run zygote.

A worker borrows its exact baseline before comparing the head. Matching requests share a
single seed; each head update forks from that baseline copy-on-write. Leases prevent eviction
during a comparison. Idle baselines can be released for another repository's admission.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
import gc
import hashlib
import logging
from multiprocessing import Pipe
from multiprocessing.connection import Connection
import os
from pathlib import Path
import pickle
import shutil
import signal
import socket
import struct
import sys
import tempfile
from time import monotonic, perf_counter
import traceback
from typing import ClassVar

from zmqruntime.messages import ProcessIdentity

from nominal_refactor_advisor.type_checker_session import (
    FineGrainedTypeErrors,
    SourceState,
    TextState,
    TypeErrors,
)

from nominal_refactor_advisor.worker_plan import OwnedProcessGroup, ProcessTreeMemory

logger = logging.getLogger(__name__)

_HEADER = struct.Struct("!Q")
_WARM_IDLE_SECONDS = 120.0
_CONNECT_TIMEOUT_SECONDS = 5.0


def _send_framed(sock: socket.socket, payload: object) -> None:
    data = pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)
    sock.sendall(_HEADER.pack(len(data)))
    sock.sendall(data)


def _recv_exact(sock: socket.socket, size: int) -> bytes:
    buf = bytearray()
    while len(buf) < size:
        chunk = sock.recv(min(1 << 20, size - len(buf)))
        if not chunk:
            raise EOFError("warm type server closed connection")
        buf.extend(chunk)
    return bytes(buf)


def _recv_framed(sock: socket.socket) -> object:
    (size,) = _HEADER.unpack(_recv_exact(sock, _HEADER.size))
    return pickle.loads(_recv_exact(sock, size))


@dataclass(frozen=True)
class ForkPointIdentity:
    """The checkout, fork-point commit, and NRA code that identify a diff-base lineage (shared by
    both warm-build keying and diff-base report reuse)."""

    repo_root: str
    fork_point: str
    code: str


@dataclass(frozen=True)
class ForkPointKey(ForkPointIdentity):
    """Everything that decides a fork point's build: the checkout, the fork-point commit, the
    NRA code, the content of every base module as built (paths, module names and source
    signatures, the digest the gate's report key reads), and the mypy options building it."""

    base_sources: str
    mypy_options: str

    @classmethod
    def of(cls, *, repo_root: str, fork_point: str, base_sources: str, code: str) -> ForkPointKey:
        TypeErrors.require_available()
        options = FineGrainedTypeErrors.options().snapshot()
        digest = hashlib.blake2s(repr(sorted(options.items())).encode(), digest_size=16)
        return cls(
            repo_root=repo_root,
            fork_point=fork_point,
            code=code,
            base_sources=base_sources,
            mypy_options=digest.hexdigest(),
        )


@dataclass(frozen=True)
class ForkPointSeed:
    """A fork point a worker asked the zygote to warm between jobs: its key and plain-text base
    sources (`TextState`, without parsed ASTs)."""

    key: ForkPointKey
    base: TextState


@dataclass(frozen=True)
class _WarmQuery:
    """One head-update request sent by a worker to the warm-build child over its Unix socket."""

    key: ForkPointKey
    head: TextState
    child_group: OwnedProcessGroup


class _WarmReply(ABC):
    """What the warm-build child answers for one `_WarmQuery`."""

    @abstractmethod
    def resolve(
        self,
        key: ForkPointKey,
        head: SourceState,
        base_errors: TypeErrors,
        module_count: int,
        elapsed: float,
    ) -> tuple[TypeErrors, TypeErrors]:
        """Turn this reply into `(head_errors, base_errors)` for the caller."""


@dataclass(frozen=True)
class _WarmHit(_WarmReply):
    """The warm-build child's COW forked update produced `head_errors`."""

    delta: int
    head_errors: TypeErrors

    def resolve(
        self,
        key: ForkPointKey,
        head: SourceState,
        base_errors: TypeErrors,
        module_count: int,
        elapsed: float,
    ) -> tuple[TypeErrors, TypeErrors]:
        _say(
            f"forked update of {self.delta} changed modules against the warm build of fork point "
            f"{key.fork_point[:8]} ({module_count} modules) in {elapsed:.2f} s"
        )
        return self.head_errors, base_errors


@dataclass(frozen=True)
class _WarmMiss(_WarmReply):
    """The warm-build child could not answer via fine-grained update; fall back to building only
    `head` cold and reuse the already-built `base_errors`."""

    delta: int
    reason: str

    def resolve(
        self,
        key: ForkPointKey,
        head: SourceState,
        base_errors: TypeErrors,
        module_count: int,
        elapsed: float,
    ) -> tuple[TypeErrors, TypeErrors]:
        _say(
            f"no forked update of {self.delta} modules against the warm build of fork point "
            f"{key.fork_point[:8]} ({self.reason}); building head cold and reusing cached base errors"
        )
        return _cold_head(head), base_errors


class _SeedOutcome(ABC):
    """What the background warm-build child sends on its readiness pipe once seeding finishes."""

    @abstractmethod
    def apply(self, seeding: SeedingWarmBuild) -> ForkPointBuild:
        """Transition `seeding` to the next `ForkPointBuild` state."""


@dataclass(frozen=True)
class _SeedReady(_SeedOutcome):
    """The background child finished seeding and is listening on its Unix socket."""

    base_errors: TypeErrors
    module_count: int
    built_seconds: float
    reclaimed_objects: int

    def apply(self, seeding: SeedingWarmBuild) -> ForkPointBuild:
        logger.info(
            "type errors: warm build of fork point %s ready (%d modules, %.1f s; "
            "collected %d cyclic objects, total %.1f s)",
            seeding.key.fork_point[:8],
            self.module_count,
            self.built_seconds,
            self.reclaimed_objects,
            perf_counter() - seeding.started,
        )
        return ReadyWarmBuild(
            seeding.key,
            seeding.pid,
            seeding.socket_dir,
            seeding.socket_path,
            self.base_errors,
            self.module_count,
        )


@dataclass(frozen=True)
class _SeedFailed(_SeedOutcome):
    """The background child could not seed the fork point."""

    detail: str

    def apply(self, seeding: SeedingWarmBuild) -> ForkPointBuild:
        logger.warning(
            "type errors: background warm build of fork point %s failed:\n%s",
            seeding.key.fork_point[:8],
            self.detail,
        )
        seeding.terminate_child("background seed failed")
        return FailedWarmBuild(self.detail)


def _say(message: str) -> None:
    """Tell the requester (the server replays a request's stderr) and the server's log."""

    print(f"nra: type errors: {message}", file=sys.stderr, flush=True)
    logger.info("type errors: %s", message)


def _cold(head: SourceState, base: SourceState) -> tuple[TypeErrors, TypeErrors]:
    head_errors, base_errors = TypeErrors.in_child((head, base))
    return head_errors, base_errors


def _cold_head(head: SourceState) -> TypeErrors:
    (head_errors,) = TypeErrors.in_child((head,))
    return head_errors


def _serve_warm_child(
    seed: ForkPointSeed,
    socket_path: Path,
    ready_writer: Connection,
) -> None:
    """Run in a dedicated child process: seed `seed.base`, freeze it out of GC, publish
    readiness to the zygote, then answer forked head-update queries over `socket_path`."""

    signal.signal(signal.SIGTERM, lambda _sig, _frame: os._exit(0))
    try:
        started = perf_counter()
        seeded = FineGrainedTypeErrors.seeded(seed.base)
        if seeded is None:
            ready_writer.send(_SeedFailed("FineGrainedTypeErrors.seeded returned None"))
            ready_writer.close()
            os._exit(1)
        engine, base_errors = seeded
        built = perf_counter() - started
        reclaimed = gc.collect()
        gc.freeze()
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.bind(str(socket_path))
        sock.listen(8)
        ready_writer.send(_SeedReady(base_errors, engine.module_count, built, reclaimed))
        ready_writer.close()
    except BaseException:  # noqa: BLE001
        try:
            ready_writer.send(_SeedFailed(traceback.format_exc()))
        except OSError:
            pass
        os._exit(1)

    while True:
        try:
            conn, _ = sock.accept()
        except OSError:
            os._exit(0)
        with conn:
            try:
                query = _recv_framed(conn)
                if not isinstance(query, _WarmQuery):
                    raise TypeError(f'expected _WarmQuery, got {type(query).__name__}')
                if query.key != seed.key:
                    _send_framed(conn, _WarmMiss(0, "fork point key changed"))
                    continue
                delta, head_errors = engine.forked_errors_for(query.head, query.child_group)
                if head_errors is None:
                    _send_framed(conn, _WarmMiss(delta, "past the update limit, or mypy failed"))
                else:
                    _send_framed(conn, _WarmHit(delta, head_errors))
            except BaseException:  # noqa: BLE001
                logger.warning("warm type child request failed:\n%s", traceback.format_exc())
                try:
                    _send_framed(conn, _WarmMiss(0, "warm type child error"))
                except OSError:
                    pass


class ForkPointBuild(ABC):
    """What this process holds of a fork point's build."""

    needs_seed: ClassVar[bool] = False

    def memory_kib(self) -> int:
        return 0

    def reply_to(self, channel: Connection) -> bool:
        """Publish a usable build, or keep the worker's request pending."""
        return False

    @abstractmethod
    def compared(
        self, key: ForkPointKey, head: SourceState, base: SourceState
    ) -> tuple[TypeErrors, TypeErrors, ForkPointSeed | None]:
        """The head's and base's errors under the exact build key."""

    def seeded_for(
        self, seed: ForkPointSeed, close_in_child: Sequence[Connection] = ()
    ) -> ForkPointBuild:
        """What this process holds after starting to warm `seed` between jobs."""

        return self

    def append_waitable(self, waitables: list[Connection]) -> None:
        """Append any readiness pipe the zygote should poll while serving."""

    def advance_ready(self) -> ForkPointBuild:
        """Transition once a background warm-build child finishes seeding."""

        return self

    def dropped(self, why: str) -> ForkPointBuild:
        """Release any warm build held for `why`."""

        return self


class NeverWarm(ForkPointBuild):
    """Outside the heavy-run zygote: run cold builds and keep nothing."""

    def compared(
        self, key: ForkPointKey, head: SourceState, base: SourceState
    ) -> tuple[TypeErrors, TypeErrors, ForkPointSeed | None]:
        return (*_cold(head, base), None)


class FailedWarmBuild(ForkPointBuild):
    """A failed seed delivers its original failure to every waiting worker."""

    def __init__(self, detail: str) -> None:
        self.detail = detail

    def reply_to(self, channel: Connection) -> bool:
        channel.send(self)
        return True

    def compared(
        self, key: ForkPointKey, head: SourceState, base: SourceState
    ) -> tuple[TypeErrors, TypeErrors, ForkPointSeed | None]:
        raise RuntimeError(f"Fork-point build {key.fork_point} failed: {self.detail}")


class NoWarmBuild(ForkPointBuild):
    """A requested baseline waiting for the zygote to start its admitted users' dependency."""

    needs_seed = True

    def compared(
        self, key: ForkPointKey, head: SourceState, base: SourceState
    ) -> tuple[TypeErrors, TypeErrors, ForkPointSeed | None]:
        raise RuntimeError("An unseeded fork point cannot answer a type comparison")

    def seeded_for(
        self, seed: ForkPointSeed, close_in_child: Sequence[Connection] = ()
    ) -> ForkPointBuild:
        return SeedingWarmBuild.start(seed, close_in_child)


class _ChildWarmBuild(ForkPointBuild):
    """Shared lifecycle of a dedicated warm-build child process and its private socket dir."""

    def __init__(
        self, key: ForkPointKey, pid: int, socket_dir: Path, socket_path: Path
    ) -> None:
        self.key = key
        self.pid = pid
        self.socket_dir = socket_dir
        self.socket_path = socket_path

    def memory_kib(self) -> int:
        return ProcessTreeMemory.read(self.pid).proportional_kib

    def _release_before_terminate(self) -> None:
        return None

    def dropped(self, why: str) -> ForkPointBuild:
        self._release_before_terminate()
        self.terminate_child(why)
        return NoWarmBuild()

    def terminate_child(self, why: str) -> None:
        started = perf_counter()
        try:
            os.kill(self.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        try:
            os.waitpid(self.pid, 0)
        except ChildProcessError:
            pass
        shutil.rmtree(self.socket_dir, ignore_errors=True)
        logger.info(
            "type errors: dropped the warm build of fork point %s: %s (freed in %.2f s)",
            self.key.fork_point[:8],
            why,
            perf_counter() - started,
        )

class SeedingWarmBuild(_ChildWarmBuild):
    """A warm-build child is seeding `self.key` without blocking the zygote's serve loop.

    Borrowers wait for its readiness event within their existing whole-job reservations.
    """

    def __init__(
        self,
        key: ForkPointKey,
        pid: int,
        socket_dir: Path,
        socket_path: Path,
        ready_pipe: Connection,
        started: float,
    ) -> None:
        super().__init__(key, pid, socket_dir, socket_path)
        self.ready_pipe = ready_pipe
        self.started = started

    @classmethod
    def start(
        cls, seed: ForkPointSeed, close_in_child: Sequence[Connection] = ()
    ) -> SeedingWarmBuild:
        socket_dir = Path(tempfile.mkdtemp(prefix="nra-wt-"))
        socket_path = socket_dir / "s"
        ready_reader, ready_writer = Pipe(duplex=False)
        started = perf_counter()
        pid = os.fork()
        if pid == 0:
            ready_reader.close()
            for conn in close_in_child:
                try:
                    conn.close()
                except OSError:
                    pass
            _serve_warm_child(seed, socket_path, ready_writer)
            os._exit(0)
        ready_writer.close()
        logger.info(
            "type errors: started background warm build of fork point %s (pid %d)",
            seed.key.fork_point[:8],
            pid,
        )
        return cls(seed.key, pid, socket_dir, socket_path, ready_reader, started)

    def compared(
        self, key: ForkPointKey, head: SourceState, base: SourceState
    ) -> tuple[TypeErrors, TypeErrors, ForkPointSeed | None]:
        raise RuntimeError("A seeding fork point cannot answer before its readiness event")

    def append_waitable(self, waitables: list[Connection]) -> None:
        waitables.append(self.ready_pipe)

    def advance_ready(self) -> ForkPointBuild:
        try:
            outcome: _SeedOutcome = self.ready_pipe.recv()
        except EOFError:
            self.ready_pipe.close()
            self.terminate_child("background seed child exited before signalling ready")
            return FailedWarmBuild("background seed child exited before signalling ready")
        self.ready_pipe.close()
        return outcome.apply(self)

    def _release_before_terminate(self) -> None:
        self.ready_pipe.close()


class ReadyWarmBuild(_ChildWarmBuild):
    """A seeded fork-point build listening on `socket_path` in a dedicated child process. Each
    matching gate queries it for a COW forked update (~3 s), and on any failure falls back to a
    single cold build of `head` while reusing `self.base_errors`."""

    def __init__(
        self,
        key: ForkPointKey,
        pid: int,
        socket_dir: Path,
        socket_path: Path,
        base_errors: TypeErrors,
        module_count: int,
    ) -> None:
        super().__init__(key, pid, socket_dir, socket_path)
        self.base_errors = base_errors
        self.module_count = module_count

    def reply_to(self, channel: Connection) -> bool:
        channel.send(self)
        return True

    def compared(
        self, key: ForkPointKey, head: SourceState, base: SourceState
    ) -> tuple[TypeErrors, TypeErrors, ForkPointSeed | None]:
        if key != self.key:
            raise ValueError(f"Warm build key mismatch: requested {key}, held {self.key}")
        started = perf_counter()
        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
                sock.settimeout(_CONNECT_TIMEOUT_SECONDS)
                sock.connect(str(self.socket_path))
                sock.settimeout(None)
                _send_framed(sock, _WarmQuery(key, TextState(head.state), OwnedProcessGroup(ProcessIdentity.current())))
                reply = _recv_framed(sock)
                if not isinstance(reply, _WarmReply):
                    raise TypeError(f'expected _WarmReply, got {type(reply).__name__}')
        except (OSError, EOFError) as exc:
            _say(
                f"warm build of fork point {key.fork_point[:8]} unreachable ({exc}); "
                "building head cold and reusing cached base errors"
            )
            return _cold_head(head), self.base_errors, None
        head_errors, base_errors = reply.resolve(
            key, head, self.base_errors, self.module_count, perf_counter() - started
        )
        return head_errors, base_errors, None



@dataclass
class WarmBuildSlot:
    """One keyed baseline and the workers borrowing it; no eviction while borrowed."""

    seed: ForkPointSeed
    build: ForkPointBuild = field(default_factory=NoWarmBuild)
    users: dict[int, Connection] = field(default_factory=dict)
    waiting: set[int] = field(default_factory=set)
    last_used: float = field(default_factory=monotonic)

    def request(self, pid: int, channel: Connection) -> None:
        self.users[pid] = channel
        self.waiting.add(pid)
        self.last_used = monotonic()

    def release(self, pid: int) -> None:
        self.waiting.discard(pid)
        del self.users[pid]
        self.last_used = monotonic()

    def deliver(self) -> tuple[int, ...]:
        """Answer ready borrowers; report disconnected workers to the process owner."""
        disconnected: list[int] = []
        for pid in tuple(self.waiting):
            try:
                sent = self.build.reply_to(self.users[pid])
            except (BrokenPipeError, EOFError, OSError):
                disconnected.append(pid)
                continue
            if sent:
                self.waiting.remove(pid)
        return tuple(disconnected)

    def start(self, close_in_child: Sequence[Connection]) -> None:
        self.build = self.build.seeded_for(self.seed, close_in_child)

    def advance(self) -> None:
        self.build = self.build.advance_ready()


@dataclass
class WarmBuildPool:
    """The zygote's keyed baselines, whose active users own whole-job memory reservations."""

    slots: dict[ForkPointKey, WarmBuildSlot] = field(default_factory=dict)

    def request(self, seed: ForkPointSeed, pid: int, channel: Connection) -> WarmBuildSlot:
        slot = self.slots.get(seed.key)
        if slot is None:
            slot = WarmBuildSlot(seed)
            self.slots[seed.key] = slot
        slot.request(pid, channel)
        return slot

    def waitables(self) -> dict[Connection, WarmBuildSlot]:
        ready: dict[Connection, WarmBuildSlot] = {}
        for slot in self.slots.values():
            channels: list[Connection] = []
            slot.build.append_waitable(channels)
            ready.update((channel, slot) for channel in channels)
        return ready

    def evict_idle(
        self, *, expired_only: bool, before_drop: Callable[[WarmBuildSlot], None],
    ) -> bool:
        idle = (slot for slot in self.slots.values() if not slot.users)
        slot = min(idle, key=lambda item: item.last_used, default=None)
        if slot is None:
            return False
        if expired_only and monotonic() - slot.last_used < _WARM_IDLE_SECONDS:
            return False
        # Revoke the host's credits before freeing pages: doing it afterwards
        # would briefly count both the freed memory and its old credit as spare.
        before_drop(slot)
        slot.build = slot.build.dropped("idle baseline released for memory admission")
        del self.slots[slot.seed.key]
        return True

    def close(self) -> None:
        for slot in self.slots.values():
            slot.build = slot.build.dropped("the zygote stopped")
        self.slots.clear()


class ForkPointTypes:
    """The comparison provider selected before the worker executes its request."""

    _build: ClassVar[ForkPointBuild] = NeverWarm()

    @classmethod
    def use(cls, build: ForkPointBuild) -> None:
        cls._build = build

    @classmethod
    def compared(
        cls, key: ForkPointKey, head: SourceState, base: SourceState
    ) -> tuple[TypeErrors, TypeErrors]:
        head_errors, base_errors, _ = cls._build.compared(key, head, base)
        return head_errors, base_errors
