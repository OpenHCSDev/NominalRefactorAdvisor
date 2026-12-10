"""The two builds a `--diff-base` gate's type errors compare, and the warm one the heavy-run
zygote keeps of a fork point between jobs.

`type_errors_written` compares every file's errors in a whole-tree build of the head against one of
the base (an unchanged importer a diff breaks reports too, so neither build can be narrowed). A
one-shot `nra` builds both in a child process (`TypeErrors.in_child`): the head from scratch, the
base by one fine-grained update, and the ~770 MB graph dies with the child.

Under the heavy-run zygote, workers fork copy-on-write from one single-threaded zygote and exit
after answering: a warm build built inside a worker would die with it. Instead:
- When the zygote already holds `WarmBuild` for the gate's fork point, the forked worker inherits
  it copy-on-write and updates a forked copy of it to the head in one fine-grained pass.
- When the zygote holds no build (or another fork point's build), the worker runs cold and sends
  back a `ForkPointSeed` (`ForkPointKey` + `TextState` of the base) over the worker pipe.
- After delivering the worker's answer to the server, once no workers are running, the zygote
  seeds that fork point in itself (`ForkPointTypes.seed`) and freezes its GC generation so every
  later forked worker inherits it copy-on-write.
"""

from __future__ import annotations

import gc
import hashlib
import logging
import sys
from abc import ABC, abstractmethod
from dataclasses import dataclass
from time import perf_counter
from typing import ClassVar

from nominal_refactor_advisor.ast_tools import suspend_cyclic_gc
from nominal_refactor_advisor.type_checker_session import (
    FineGrainedTypeErrors,
    SourceState,
    TextState,
    TypeErrors,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ForkPointIdentity:
    """The shared identity of one checkout at one fork point under one NRA code version, reused
    by both `ForkPointKey` (warm base build) and `DiffReportKey` (diff-base report reuse)."""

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


def _say(message: str) -> None:
    """Tell the requester (the server replays a request's stderr) and the server's log."""

    print(f"nra: type errors: {message}", file=sys.stderr, flush=True)
    logger.info("type errors: %s", message)


def _cold(head: SourceState, base: SourceState) -> tuple[TypeErrors, TypeErrors]:
    head_errors, base_errors = TypeErrors.in_child((head, base))
    return head_errors, base_errors


def _wanted_seed(key: ForkPointKey, head: SourceState, base: SourceState) -> ForkPointSeed | None:
    if not FineGrainedTypeErrors.update_fits(base, head):
        _say(
            f"the head is past one fine-grained update from fork point {key.fork_point[:8]}; "
            "both builds cold, nothing queued to warm"
        )
        return None
    return ForkPointSeed(key, TextState(base.state))


class ForkPointBuild(ABC):
    """What this process holds of a fork point's build."""

    @abstractmethod
    def compared(
        self, key: ForkPointKey, head: SourceState, base: SourceState
    ) -> tuple[TypeErrors, TypeErrors, ForkPointSeed | None]:
        """The head's and the base's errors for one gate at `key`, plus any seed the zygote
        should warm between jobs."""

    def seeded_for(self, seed: ForkPointSeed) -> ForkPointBuild:
        """What this process holds after warming `seed` between jobs."""

        return self

    def dropped(self, why: str) -> ForkPointBuild:
        """What is left once the build is let go."""

        return self


class NeverWarm(ForkPointBuild):
    """A one-shot `nra`: it answers one gate and exits, so both builds run in a child process
    and nothing is kept or queued."""

    def compared(
        self, key: ForkPointKey, head: SourceState, base: SourceState
    ) -> tuple[TypeErrors, TypeErrors, ForkPointSeed | None]:
        return (*_cold(head, base), None)


class NoWarmBuild(ForkPointBuild):
    """The zygote (or a worker forked from it) holding no build: a worker runs cold and asks the
    zygote to warm the fork point between jobs."""

    def compared(
        self, key: ForkPointKey, head: SourceState, base: SourceState
    ) -> tuple[TypeErrors, TypeErrors, ForkPointSeed | None]:
        wanted = _wanted_seed(key, head, base)
        return (*_cold(head, base), wanted)

    def seeded_for(self, seed: ForkPointSeed) -> ForkPointBuild:
        started = perf_counter()
        with suspend_cyclic_gc():
            seeded = FineGrainedTypeErrors.seeded(seed.base)
        if seeded is None:
            logger.info(
                "type errors: mypy could not build fork point %s; staying cold",
                seed.key.fork_point[:8],
            )
            return self
        engine, base_errors = seeded
        built = perf_counter() - started
        started = perf_counter()
        reclaimed = gc.collect()
        gc.freeze()
        logger.info(
            "type errors: built the warm build of fork point %s (%d modules, %.1f s); "
            "collected %d unreachable cyclic objects in %.2f s, then froze it out of GC",
            seed.key.fork_point[:8],
            engine.module_count,
            built,
            reclaimed,
            perf_counter() - started,
        )
        return WarmBuild(seed.key, engine, base_errors)


class WarmBuild(ForkPointBuild):
    """One fine-grained build of a fork point, held in the zygote and inherited copy-on-write by
    each forked worker. Each matching gate updates a forked copy of it to its head."""

    def __init__(
        self, key: ForkPointKey, engine: FineGrainedTypeErrors, base_errors: TypeErrors
    ) -> None:
        self.key = key
        self.engine = engine
        self.base_errors = base_errors

    def compared(
        self, key: ForkPointKey, head: SourceState, base: SourceState
    ) -> tuple[TypeErrors, TypeErrors, ForkPointSeed | None]:
        if key != self.key:
            wanted = _wanted_seed(key, head, base)
            return (*_cold(head, base), wanted)
        started = perf_counter()
        delta, head_errors = self.engine.forked_errors_for(head)
        if head_errors is None:
            _say(
                f"no forked update of {delta} modules against the warm build of fork point "
                f"{key.fork_point[:8]} (past the update limit, or mypy failed); both builds cold"
            )
            return (*_cold(head, base), None)
        _say(
            f"forked update of {delta} changed modules against the warm build of fork point "
            f"{key.fork_point[:8]} ({self.engine.module_count} modules) in "
            f"{perf_counter() - started:.2f} s"
        )
        return head_errors, self.base_errors, None

    def seeded_for(self, seed: ForkPointSeed) -> ForkPointBuild:
        if seed.key == self.key:
            return self
        why = f"evicted for fork point {seed.key.fork_point[:8]}" + (
            " (same commit, other base content)"
            if seed.key.fork_point == self.key.fork_point
            else ""
        )
        return self.dropped(why).seeded_for(seed)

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
    zygote declares itself (`keep_warm`). Workers record any needed seed via `compared(...)` and
    hand it back through `wanted()`; the zygote builds it between jobs via `seed(...)`."""

    _build: ClassVar[ForkPointBuild] = NeverWarm()
    _wanted: ClassVar[list[ForkPointSeed]] = []

    @classmethod
    def keep_warm(cls) -> None:
        """Keep one fork point's build in the zygote between jobs (Linux only, where forked
        workers inherit it copy-on-write and `FineGrainedTypeErrors.forked_errors_for` forks)."""

        if sys.platform.startswith("linux"):
            cls._build = NoWarmBuild()

    @classmethod
    def compared(
        cls, key: ForkPointKey, head: SourceState, base: SourceState
    ) -> tuple[TypeErrors, TypeErrors]:
        """The head's and the base's whole-tree errors for one gate at `key`."""

        head_errors, base_errors, wanted = cls._build.compared(key, head, base)
        if wanted is not None:
            cls._wanted.append(wanted)
        return head_errors, base_errors

    @classmethod
    def wanted(cls) -> tuple[ForkPointSeed, ...]:
        """Drain and return the fork-point seeds requested during this worker's run."""

        seeds = tuple(cls._wanted)
        cls._wanted.clear()
        return seeds

    @classmethod
    def seed(cls, seed: ForkPointSeed) -> None:
        """Warm `seed` in the zygote between jobs, evicting any different fork point first."""

        cls._build = cls._build.seeded_for(seed)

    @classmethod
    def drop_idle(cls) -> None:
        """Let the build go when the zygote goes idle."""

        cls._build = cls._build.dropped("the server went idle")
