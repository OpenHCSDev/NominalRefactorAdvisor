from __future__ import annotations
import threading
from abc import ABC, abstractmethod
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future
from dataclasses import dataclass
from typing import ClassVar, cast

class ReuseKey[Value](ABC):
    @abstractmethod
    def reused(self, value: Value) -> Value: pass
    def matches_diff_sources(self, repo_root: str, fork_point: str, module_sources: str) -> bool: return False

class ResultMemo(ABC):
    @abstractmethod
    def has_matching(self, predicate): return None
    @abstractmethod
    def recall(self, key, compute): return None
    @abstractmethod
    def peek_many(self, keys): return None
    @abstractmethod
    def recall_many(self, keys, compute_missing): return None
    @abstractmethod
    def produced(self): return None
    @abstractmethod
    def absorb(self, entries): return None
    @abstractmethod
    def remember(self, entries): return None
    @abstractmethod
    def clear(self): return None
    @abstractmethod
    def resized(self, capacity): return None

class ForgottenResults(ResultMemo):
    def has_matching(self, predicate: Callable[[ReuseKey[object]], bool]) -> bool: return False
    def recall[Value](self, key: ReuseKey[Value], compute: Callable[[], Value]) -> Value: return compute()
    def peek_many[Value](self, keys: Sequence[ReuseKey[Value]]) -> dict[ReuseKey[Value], Value]: return {}
    def recall_many[Value](self, keys: Sequence[ReuseKey[Value]], compute_missing: Callable[[tuple[ReuseKey[Value], ...]], Mapping[ReuseKey[Value], Value]]) -> dict[ReuseKey[Value], Value]:
        if not (unique_keys := tuple(dict.fromkeys(keys))): return {}
        computed = compute_missing(unique_keys)
        return {key: computed[key] for key in unique_keys}
    def produced(self) -> tuple[tuple[ReuseKey[object], object], ...]: return ()
    def absorb(self, entries: Sequence[tuple[ReuseKey[object], object]]) -> None: return
    def remember(self, entries: Sequence[tuple[ReuseKey[object], object]]) -> None: return
    def clear(self) -> int: return 0
    def resized(self, capacity: int) -> ResultMemo: return KeptResults(capacity)

class KeptResults(ResultMemo):
    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self._lock = threading.Lock()
        self._results: OrderedDict[ReuseKey[object], Future[object]] = OrderedDict()
        self._produced: list[tuple[ReuseKey[object], object]] = []
    def has_matching(self, predicate: Callable[[ReuseKey[object]], bool]) -> bool:
        with self._lock: return any((predicate(key) for key in self._results))
    def recall[Value](self, key: ReuseKey[Value], compute: Callable[[], Value]) -> Value:
        stored = cast(ReuseKey[object], key)
        with self._lock:
            if (first := (stored not in self._results)): self._results[stored] = Future()
            self._results.move_to_end(stored)
            result = cast(Future[Value], self._results[stored])
        return self._compute(stored, result, compute) if first else key.reused(result.result())
    def _compute[Value](self, key: ReuseKey[object], result: Future[Value], compute: Callable[[], Value]) -> Value:
        try: value = compute()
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
    def peek_many[Value](self, keys: Sequence[ReuseKey[Value]]) -> dict[ReuseKey[Value], Value]:
        found: dict[ReuseKey[Value], Value] = {}
        with self._lock:
            for key in dict.fromkeys(keys):
                stored = cast(ReuseKey[object], key)
                if (kept := self._results.get(stored)) is None or not kept.done() or kept.cancelled() or (kept.exception() is not None): continue
                self._results.move_to_end(stored)
                found[key] = key.reused(cast(Value, kept.result()))
        return found
    def recall_many[Value](self, keys: Sequence[ReuseKey[Value]], compute_missing: Callable[[tuple[ReuseKey[Value], ...]], Mapping[ReuseKey[Value], Value]]) -> dict[ReuseKey[Value], Value]:
        if not (unique_keys := tuple(dict.fromkeys(keys))): return {}
        claimed: list[tuple[ReuseKey[Value], ReuseKey[object], Future[Value]]] = []
        waiting: list[tuple[ReuseKey[Value], Future[Value]]] = []
        with self._lock:
            for key in unique_keys:
                if (stored := cast(ReuseKey[object], key)) not in self._results:
                    fresh: Future[object] = Future()
                    self._results[stored] = fresh
                    self._results.move_to_end(stored)
                    claimed.append((key, stored, cast(Future[Value], fresh)))
                else:
                    self._results.move_to_end(stored)
                    waiting.append((key, cast(Future[Value], self._results[stored])))
        results: dict[ReuseKey[Value], Value] = {}
        if claimed:
            missing_keys = tuple((key for key, _, _ in claimed))
            try:
                computed = compute_missing(missing_keys)
                claimed_values = [(key, stored, future, computed[key]) for key, stored, future in claimed]
            except BaseException as error:
                with self._lock:
                    for _, stored, future in claimed:
                        if self._results.get(stored) is future:
                            del self._results[stored]
                for _, _, future in claimed: future.set_exception(error)
                raise
            for key, _, future, value in claimed_values:
                future.set_result(value)
                results[key] = value
            with self._lock:
                self._produced.extend(((stored, value) for _, stored, _, value in claimed_values))
                self._trim_locked()
        for key, future in waiting: results[key] = key.reused(future.result())
        return {key: results[key] for key in unique_keys}
    def _trim_locked(self) -> None:
        finished = [stored for stored, kept in self._results.items() if kept.done()]
        for stale in finished[:max(0, len(finished) - self.capacity)]:
            del self._results[stale]
    def produced(self) -> tuple[tuple[ReuseKey[object], object], ...]:
        with self._lock:
            entries = tuple(self._produced)
            self._produced.clear()
        return entries
    def _store_entries(self, entries: Sequence[tuple[ReuseKey[object], object]], *, record_produced: bool) -> None:
        with self._lock:
            for key, value in entries:
                already_kept = key in self._results
                kept: Future[object] = Future()
                kept.set_result(value)
                self._results[key] = kept
                self._results.move_to_end(key)
                if record_produced and (not already_kept): self._produced.append((key, value))
            self._trim_locked()
    def absorb(self, entries: Sequence[tuple[ReuseKey[object], object]]) -> None: self._store_entries(entries, record_produced=False)
    def remember(self, entries: Sequence[tuple[ReuseKey[object], object]]) -> None: self._store_entries(entries, record_produced=True)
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
    reports: tuple[tuple[ReuseKey[object], object], ...] = ()
    baselines: tuple[tuple[ReuseKey[object], object], ...] = ()
    def absorb(self) -> None:
        ResultReuse.reports.absorb(self.reports)
        ResultReuse.baselines.absorb(self.baselines)

class ResultReuse:
    reports: ClassVar[ResultMemo] = ForgottenResults()
    baselines: ClassVar[ResultMemo] = ForgottenResults()
    @classmethod
    def keep(cls, *, reports: int, baselines: int=256) -> None:
        cls.reports = KeptResults(reports)
        cls.baselines = KeptResults(baselines)
    @classmethod
    def expand(cls, *, reports: int, baselines: int=256) -> None:
        cls.reports = cls.reports.resized(reports)
        cls.baselines = cls.baselines.resized(baselines)
    @classmethod
    def produced(cls) -> ProducedReuse: return ProducedReuse(reports=cls.reports.produced(), baselines=cls.baselines.produced())
    @classmethod
    def clear(cls) -> int: return cls.reports.clear() + cls.baselines.clear()
