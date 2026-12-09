"""The two builds a `--diff-base` gate's type errors compare, and the warm one the heavy-run
server keeps of a fork point.

`type_errors_written` compares every file's errors in a whole-tree build of the head against one of
the base (an unchanged importer a diff breaks reports too, so neither build can be narrowed). A
one-shot `nra` builds both in a child process (`TypeErrors.in_child`): the head from scratch, the
base by one fine-grained update, and the ~770 MB graph dies with the child. The host's heavy-run
server answers gate after gate, mostly at one fork point, so it keeps ONE fine-grained build of the
fork point instead and answers each gate with one update of a forked copy to the head: mypy
rechecks only the dependents of the definitions the diff changed, and the warm build never sees
the head's text. It holds one build at most (the host has 16 GB for every agent's work, #nra
31146): a gate at another fork point evicts it before building its own, and the server drops it
when it goes idle. A delta past the update limit, or an update mypy fails, goes cold as before.
"""

from __future__ import annotations

import gc
import hashlib
import logging
import sys
import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass
from time import perf_counter
from typing import ClassVar

from nominal_refactor_advisor.ast_tools import suspend_cyclic_gc
from nominal_refactor_advisor.type_checker_session import (
    FineGrainedTypeErrors,
    SourceState,
    TypeErrors,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ForkPointKey:
    """Everything that decides a fork point's build: the checkout, the fork-point commit, the
    content of every base module as built (paths, module names and source signatures, the digest
    the gate's report key reads), the NRA code and the mypy options building it."""

    repo_root: str
    fork_point: str
    base_sources: str
    code: str
    mypy_options: str

    @classmethod
    def of(cls, *, repo_root: str, fork_point: str, base_sources: str, code: str) -> ForkPointKey:
        TypeErrors.require_available()
        options = FineGrainedTypeErrors.options().snapshot()
        digest = hashlib.blake2s(repr(sorted(options.items())).encode(), digest_size=16)
        return cls(repo_root, fork_point, base_sources, code, digest.hexdigest())


def _say(message: str) -> None:
    """Tell the requester (the server replays a request's stderr) and the server's log."""

    print(f"nra: type errors: {message}", file=sys.stderr, flush=True)
    logger.info("type errors: %s", message)


def _cold(head: SourceState, base: SourceState) -> tuple[TypeErrors, TypeErrors]:
    head_errors, base_errors = TypeErrors.in_child((head, base))
    return head_errors, base_errors


class ForkPointBuild(ABC):
    """What this process holds of a fork point's build."""

    @abstractmethod
    def compared(
        self, key: ForkPointKey, head: SourceState, base: SourceState
    ) -> tuple[ForkPointBuild, TypeErrors, TypeErrors]:
        """The head's and the base's errors for one gate at `key`, and what this process holds
        afterwards."""

    def serving(self, key: ForkPointKey) -> ForkPointBuild:
        """What is left to serve a gate at `key`: this, or nothing once a warm build of another
        fork point is evicted."""

        return self

    def dropped(self, why: str) -> ForkPointBuild:
        """What is left once the build is let go."""

        return self


class NeverWarm(ForkPointBuild):
    """A one-shot `nra`: it answers one gate and exits, so both builds run in a child process
    and nothing is kept."""

    def compared(
        self, key: ForkPointKey, head: SourceState, base: SourceState
    ) -> tuple[ForkPointBuild, TypeErrors, TypeErrors]:
        return (self, *_cold(head, base))


class NoWarmBuild(ForkPointBuild):
    """The server, holding no build: the first gate at a fork point builds it."""

    def compared(
        self, key: ForkPointKey, head: SourceState, base: SourceState
    ) -> tuple[ForkPointBuild, TypeErrors, TypeErrors]:
        if not FineGrainedTypeErrors.update_fits(base, head):
            _say(
                f"the head is past one fine-grained update from fork point {key.fork_point[:8]}; "
                "both builds cold, nothing kept"
            )
            return (self, *_cold(head, base))
        started = perf_counter()
        with suspend_cyclic_gc():
            seeded = FineGrainedTypeErrors.seeded(base)
        if seeded is None:
            _say(f"mypy could not build fork point {key.fork_point[:8]}; both builds cold")
            return (self, *_cold(head, base))
        engine, base_errors = seeded
        built = perf_counter() - started
        # The graph lives as long as the build: out of every later collection's walk. Cyclic
        # garbage (the seed's, and whatever this request left so far) is collected first, once
        # per seed, or freezing would keep it until the build is dropped.
        started = perf_counter()
        reclaimed = gc.collect()
        gc.freeze()
        _say(
            f"built the warm build of fork point {key.fork_point[:8]} "
            f"({engine.module_count} modules, {built:.1f} s); collected {reclaimed} unreachable "
            f"cyclic objects in {perf_counter() - started:.2f} s, then froze it out of GC"
        )
        return WarmBuild(key, engine, base_errors).compared(key, head, base)


class WarmBuild(ForkPointBuild):
    """One fine-grained build of a fork point, kept between gates. Each gate updates a forked
    copy of it to its head, so it stays the fork point's build whatever the head says."""

    def __init__(
        self, key: ForkPointKey, engine: FineGrainedTypeErrors, base_errors: TypeErrors
    ) -> None:
        self.key = key
        self.engine = engine
        self.base_errors = base_errors

    def compared(
        self, key: ForkPointKey, head: SourceState, base: SourceState
    ) -> tuple[ForkPointBuild, TypeErrors, TypeErrors]:
        started = perf_counter()
        delta, head_errors = self.engine.forked_errors_for(head)
        if head_errors is None:
            _say(
                f"no forked update of {delta} modules against the warm build of fork point "
                f"{key.fork_point[:8]} (past the update limit, or mypy failed); both builds cold"
            )
            return (self, *_cold(head, base))
        _say(
            f"forked update of {delta} changed modules against the warm build of fork point "
            f"{key.fork_point[:8]} ({self.engine.module_count} modules) in "
            f"{perf_counter() - started:.2f} s"
        )
        return self, head_errors, self.base_errors

    def serving(self, key: ForkPointKey) -> ForkPointBuild:
        if key == self.key:
            return self
        return self.dropped(
            f"evicted for fork point {key.fork_point[:8]}"
            + (" (same commit, other base content)" if key.fork_point == self.key.fork_point else "")
        )

    def dropped(self, why: str) -> ForkPointBuild:
        """Let the graph go now, before anything else is built: unfreeze it and collect it."""

        del self.engine
        gc.unfreeze()
        started = perf_counter()
        gc.collect()
        logger.info(
            "type errors: dropped the warm build of fork point %s: %s (freed in %.1f s)",
            self.key.fork_point[:8],
            why,
            perf_counter() - started,
        )
        return NoWarmBuild()


class ForkPointTypes:
    """The fork-point build this process holds: none it keeps (`NeverWarm`), until the heavy-run
    server declares itself (`keep_warm`). Gates run one at a time; the lock keeps an idle drop
    from the server's message loop off a build a gate is using."""

    _build: ClassVar[ForkPointBuild] = NeverWarm()
    _lock: ClassVar[threading.Lock] = threading.Lock()

    @classmethod
    def keep_warm(cls) -> None:
        """Keep one fork point's build between gates. Only where a forked child can update it
        (`FineGrainedTypeErrors.errors_for` forks on Linux only)."""

        if sys.platform.startswith("linux"):
            cls._build = NoWarmBuild()

    @classmethod
    def compared(
        cls, key: ForkPointKey, head: SourceState, base: SourceState
    ) -> tuple[TypeErrors, TypeErrors]:
        """The head's and the base's whole-tree errors for one gate at `key`."""

        with cls._lock:
            cls._build = cls._build.serving(key)
            cls._build, head_errors, base_errors = cls._build.compared(key, head, base)
        return head_errors, base_errors

    @classmethod
    def drop_idle(cls) -> None:
        """Let the build go when the server goes idle; a gate holding it is not idle."""

        if not cls._lock.acquire(blocking=False):
            return
        try:
            cls._build = cls._build.dropped("the server went idle")
        finally:
            cls._lock.release()
