"""Results a warm process keeps between heavy runs, by what decides them.

The host's heavy-run server (`heavy_run_server.HeavyRunServer`) answers every agent's heavy `nra`
in one process. Two kinds of work repeat there (Tristan, #nra 30924/30982): the same gate asked
again before anything changed, and the base side of `--diff-base` at a fork point several branches
share. Each is kept under a `ReuseKey`: a record of everything that decides the result (commits,
uncommitted content, arguments, NRA's code), never of how it was spelled. A second request for a
key being computed waits for that computation instead of starting its own.

Only that server keeps anything, a few results deep, in memory: a one-shot `nra` exits after one
answer, and the host has 16 GB for every agent's work.
"""

from __future__ import annotations

import threading
from abc import ABC, abstractmethod
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import Future
from typing import ClassVar, cast


class ReuseKey[Value](ABC):
    """Everything that decides one result, as a hashable record (a frozen dataclass)."""

    @abstractmethod
    def reused(self, value: Value) -> Value:
        """`value`, served again under this key: say so where the requester reads, return it."""


class ResultMemo(ABC):
    """What one process does with a result it computed: forget it, or keep it for its key."""

    @abstractmethod
    def recall[Value](self, key: ReuseKey[Value], compute: Callable[[], Value]) -> Value:
        """The result for `key`: computed by `compute`, or one this memo already has."""


class ForgottenResults(ResultMemo):
    """A one-shot `nra` process: it answers once and exits, so it keeps nothing."""

    def recall[Value](self, key: ReuseKey[Value], compute: Callable[[], Value]) -> Value:
        return compute()


class KeptResults(ResultMemo):
    """The newest `capacity` finished results by key, plus the ones being computed. A request for
    a key being computed waits for that computation's result; a failed computation is not kept,
    and every request waiting on it sees its error."""

    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self._lock = threading.Lock()
        self._results: OrderedDict[ReuseKey[object], Future[object]] = OrderedDict()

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
            finished = [stored for stored, kept in self._results.items() if kept.done()]
            for stale in finished[: max(0, len(finished) - self.capacity)]:
                del self._results[stale]
        return value


class ResultReuse:
    """What this process keeps between heavy runs: nothing, until the heavy-run server declares
    itself (`keep`) and keeps a few recent gate reports and base-side analyses."""

    reports: ClassVar[ResultMemo] = ForgottenResults()
    base_analyses: ClassVar[ResultMemo] = ForgottenResults()

    @classmethod
    def keep(cls, *, reports: int, base_analyses: int) -> None:
        cls.reports = KeptResults(reports)
        cls.base_analyses = KeptResults(base_analyses)
