"""Results a warm process keeps between heavy runs, by what decides them.

The host's heavy-run server (`heavy_run_server.HeavyRunServer`) answers every agent's heavy `nra`
from one warm zygote. Two kinds of work repeat there (Tristan, #nra 30924/30982): the same gate
asked again before anything changed, and the base side of `--diff-base` at a fork point several
branches share. Each is kept under a `ReuseKey`: a record of everything that decides the result
(commits, uncommitted content, arguments, NRA's code), never of how it was spelled. A second
request for a key being computed waits for that computation instead of starting its own.

Because each heavy job runs in a worker forked from the zygote, a worker records the entries it
newly computed (`produced`) and hands them back to the zygote (`absorb`) when it finishes, so later
workers inherit them copy-on-write.

Only that zygote keeps anything, a few results deep, in memory: a one-shot `nra` exits after one
answer, and the host has 16 GB for every agent's work.
"""

from __future__ import annotations

import threading
from abc import ABC, abstractmethod
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future
from dataclasses import dataclass
from typing import ClassVar, cast


class ReuseKey[Value](ABC):
    """Everything that decides one result, as a hashable record (a frozen dataclass)."""

    @abstractmethod
    def reused(self, value: Value) -> Value:
        """`value`, served again under this key: say so where the requester reads, return it."""

    def matches_diff_sources(
        self, repo_root: str, fork_point: str, module_sources: str
    ) -> bool:
        """Whether this key represents a cached diff report for the exact same source state."""
        del repo_root, fork_point, module_sources
        return False


class ResultMemo(ABC):
    """What one process does with a result it computed: forget it, or keep it for its key."""

    @abstractmethod
    def has_matching(self, predicate: Callable[[ReuseKey[object]], bool]) -> bool:
        """Whether any retained key satisfies `predicate`, without computing anything."""

    @abstractmethod
    def recall[Value](self, key: ReuseKey[Value], compute: Callable[[], Value]) -> Value:
        """The result for `key`: computed by `compute`, or one this memo already has."""

    @abstractmethod
    def peek_many[Value](
        self,
        keys: Sequence[ReuseKey[Value]],
    ) -> dict[ReuseKey[Value], Value]:
        """Return already-completed cached values for `keys`, without computing or waiting."""

    @abstractmethod
    def recall_many[Value](
        self,
        keys: Sequence[ReuseKey[Value]],
        compute_missing: Callable[
            [tuple[ReuseKey[Value], ...]], Mapping[ReuseKey[Value], Value]
        ],
    ) -> dict[ReuseKey[Value], Value]:
        """Return cached values for `keys`, invoking `compute_missing` once for any uncached keys."""

    @abstractmethod
    def produced(self) -> tuple[tuple[ReuseKey[object], object], ...]:
        """Entries newly computed in this process since the last drain, to carry back to a parent."""

    @abstractmethod
    def absorb(self, entries: Sequence[tuple[ReuseKey[object], object]]) -> None:
        """Keep `entries` computed in a child worker so later forks inherit them."""

    @abstractmethod
    def remember(self, entries: Sequence[tuple[ReuseKey[object], object]]) -> None:
        """Keep `entries` loaded or derived in this worker and report new ones in `produced()`."""

    @abstractmethod
    def clear(self) -> int:
        """Release completed cached entries under host memory pressure; return evicted count."""

    @abstractmethod
    def resized(self, capacity: int) -> ResultMemo:
        """Return a memo with at least `capacity` slots while preserving existing entries."""


class ForgottenResults(ResultMemo):
    """A one-shot `nra` process: it answers once and exits, so it keeps nothing."""

    def has_matching(self, predicate: Callable[[ReuseKey[object]], bool]) -> bool:
        del predicate
        return False

    def recall[Value](self, key: ReuseKey[Value], compute: Callable[[], Value]) -> Value:
        return compute()

    def peek_many[Value](
        self,
        keys: Sequence[ReuseKey[Value]],
    ) -> dict[ReuseKey[Value], Value]:
        del keys
        return {}

    def recall_many[Value](
        self,
        keys: Sequence[ReuseKey[Value]],
        compute_missing: Callable[
            [tuple[ReuseKey[Value], ...]], Mapping[ReuseKey[Value], Value]
        ],
    ) -> dict[ReuseKey[Value], Value]:
        unique_keys = tuple(dict.fromkeys(keys))
        if not unique_keys:
            return {}
        computed = compute_missing(unique_keys)
        return {key: computed[key] for key in unique_keys}

    def produced(self) -> tuple[tuple[ReuseKey[object], object], ...]:
        return ()

    def absorb(self, entries: Sequence[tuple[ReuseKey[object], object]]) -> None:
        return

    def remember(self, entries: Sequence[tuple[ReuseKey[object], object]]) -> None:
        return

    def clear(self) -> int:
        return 0

    def resized(self, capacity: int) -> ResultMemo:
        return KeptResults(capacity)


class KeptResults(ResultMemo):
    """The newest `capacity` finished results by key, plus the ones being computed. A request for
    a key being computed waits for that computation's result; a failed computation is not kept,
    and every request waiting on it sees its error."""

    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self._lock = threading.Lock()
        self._results: OrderedDict[ReuseKey[object], Future[object]] = OrderedDict()
        self._produced: list[tuple[ReuseKey[object], object]] = []

    def has_matching(self, predicate: Callable[[ReuseKey[object]], bool]) -> bool:
        with self._lock:
            return any(predicate(key) for key in self._results)

    def recall[Value](self, key: ReuseKey[Value], compute: Callable[[], Value]) -> Value:
        stored = cast(ReuseKey[object], key)
        with self._lock:
            first = stored not in self._results
            if first:
                self._results[stored] = Future()
            self._results.move_to_end(stored)
            result = cast(Future[Value], self._results[stored])
        if first:
            return self._compute(stored, result, compute)
        return key.reused(result.result())

    def _compute[Value](
        self, key: ReuseKey[object], result: Future[Value], compute: Callable[[], Value]
    ) -> Value:
        try:
            value = compute()
        except BaseException as error:
            with self._lock:
                del self._results[key]
            result.set_exception(error)
            raise
        result.set_result(value)
        with self._lock:
            self._produced.append((key, value))
            self._trim_locked()
        return value

    def peek_many[Value](
        self,
        keys: Sequence[ReuseKey[Value]],
    ) -> dict[ReuseKey[Value], Value]:
        found: dict[ReuseKey[Value], Value] = {}
        with self._lock:
            for key in dict.fromkeys(keys):
                stored = cast(ReuseKey[object], key)
                kept = self._results.get(stored)
                if kept is None:
                    continue
                if not kept.done():
                    continue
                if kept.cancelled():
                    continue
                if kept.exception() is not None:
                    continue
                self._results.move_to_end(stored)
                found[key] = key.reused(cast(Value, kept.result()))
        return found

    def recall_many[Value](
        self,
        keys: Sequence[ReuseKey[Value]],
        compute_missing: Callable[
            [tuple[ReuseKey[Value], ...]], Mapping[ReuseKey[Value], Value]
        ],
    ) -> dict[ReuseKey[Value], Value]:
        unique_keys = tuple(dict.fromkeys(keys))
        if not unique_keys:
            return {}
        claimed: list[tuple[ReuseKey[Value], ReuseKey[object], Future[Value]]] = []
        waiting: list[tuple[ReuseKey[Value], Future[Value]]] = []
        with self._lock:
            for key in unique_keys:
                stored = cast(ReuseKey[object], key)
                if stored not in self._results:
                    fresh: Future[object] = Future()
                    self._results[stored] = fresh
                    self._results.move_to_end(stored)
                    claimed.append((key, stored, cast(Future[Value], fresh)))
                else:
                    self._results.move_to_end(stored)
                    waiting.append((key, cast(Future[Value], self._results[stored])))
        results: dict[ReuseKey[Value], Value] = {}
        if claimed:
            missing_keys = tuple(key for key, _, _ in claimed)
            try:
                computed = compute_missing(missing_keys)
                claimed_values = [(key, stored, future, computed[key]) for key, stored, future in claimed]
            except BaseException as error:
                with self._lock:
                    for _, stored, future in claimed:
                        if self._results.get(stored) is future:
                            del self._results[stored]
                for _, _, future in claimed:
                    future.set_exception(error)
                raise
            for key, _, future, value in claimed_values:
                future.set_result(value)
                results[key] = value
            with self._lock:
                for _, stored, _, value in claimed_values:
                    self._produced.append((stored, value))
                self._trim_locked()
        for key, future in waiting:
            results[key] = key.reused(future.result())
        return {key: results[key] for key in unique_keys}

    def _trim_locked(self) -> None:
        finished = [stored for stored, kept in self._results.items() if kept.done()]
        for stale in finished[: max(0, len(finished) - self.capacity)]:
            del self._results[stale]

    def produced(self) -> tuple[tuple[ReuseKey[object], object], ...]:
        with self._lock:
            entries = tuple(self._produced)
            self._produced.clear()
        return entries

    def _store_entries(
        self,
        entries: Sequence[tuple[ReuseKey[object], object]],
        *,
        record_produced: bool,
    ) -> None:
        with self._lock:
            for key, value in entries:
                already_kept = key in self._results
                kept: Future[object] = Future()
                kept.set_result(value)
                self._results[key] = kept
                self._results.move_to_end(key)
                if record_produced and not already_kept:
                    self._produced.append((key, value))
            self._trim_locked()

    def absorb(self, entries: Sequence[tuple[ReuseKey[object], object]]) -> None:
        self._store_entries(entries, record_produced=False)

    def remember(self, entries: Sequence[tuple[ReuseKey[object], object]]) -> None:
        self._store_entries(entries, record_produced=True)

    def clear(self) -> int:
        with self._lock:
            finished = [stored for stored, kept in self._results.items() if kept.done()]
            for stale in finished:
                del self._results[stale]
            return len(finished)

    def resized(self, capacity: int) -> ResultMemo:
        with self._lock:
            self.capacity = max(self.capacity, capacity)
            self._trim_locked()
        return self


@dataclass(frozen=True)
class ProducedReuse:
    """Entries newly computed by one child worker across every result memo."""

    reports: tuple[tuple[ReuseKey[object], object], ...] = ()
    baselines: tuple[tuple[ReuseKey[object], object], ...] = ()

    def absorb(self) -> None:
        ResultReuse.reports.absorb(self.reports)
        ResultReuse.baselines.absorb(self.baselines)


class ResultReuse:
    """What this process keeps between heavy runs: nothing, until the heavy-run zygote declares
    itself (`keep`) and keeps recent gate reports and merge-base baseline findings."""

    reports: ClassVar[ResultMemo] = ForgottenResults()
    baselines: ClassVar[ResultMemo] = ForgottenResults()

    @classmethod
    def keep(cls, *, reports: int, baselines: int = 256) -> None:
        cls.reports = KeptResults(reports)
        cls.baselines = KeptResults(baselines)

    @classmethod
    def expand(cls, *, reports: int, baselines: int = 256) -> None:
        """Raise reuse capacities while preserving entries inherited across `fork()`."""
        cls.reports = cls.reports.resized(reports)
        cls.baselines = cls.baselines.resized(baselines)

    @classmethod
    def produced(cls) -> ProducedReuse:
        return ProducedReuse(
            reports=cls.reports.produced(),
            baselines=cls.baselines.produced(),
        )

    @classmethod
    def clear(cls) -> int:
        return cls.reports.clear() + cls.baselines.clear()
