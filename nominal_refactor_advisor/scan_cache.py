from __future__ import annotations
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import lru_cache, wraps
import os
from typing import ClassVar, ParamSpec, TypeVar, cast
P = ParamSpec('P')
T = TypeVar('T')

@dataclass
class ScanCache:
    _functions: dict[Callable[..., object], Callable[..., object]] = field(default_factory=dict, init=False, repr=False)
    _deferred_reaps: dict[int, list[int]] = field(default_factory=dict, init=False, repr=False)
    _active: ClassVar[ContextVar[ScanCache | None]] = ContextVar('nra_scan_cache', default=None)
    _family_bound_functions: ClassVar[dict[type[object], list[Callable[..., object]]]] = {}
    @classmethod
    def defer_child_reap(cls, pid: int) -> None:
        try:
            reaped_pid, _ = os.waitpid(pid, os.WNOHANG)
            if reaped_pid == pid: return
        except ChildProcessError: return
        if (active := cls._active.get()) is None:
            try: os.waitpid(pid, 0)
            except ChildProcessError: pass
            return
        active._deferred_reaps.setdefault(os.getpid(), []).append(pid)
    @classmethod
    def reap_deferred_children(cls) -> None:
        if (active := cls._active.get()) is None or not (pids := active._deferred_reaps.pop(os.getpid(), None)): return
        for pid in pids:
            try: os.waitpid(pid, 0)
            except ChildProcessError: pass
    def memoized(self, function: Callable[P, T]) -> Callable[P, T]:
        if (cached := self._functions.get(function)) is None:
            cached = lru_cache(maxsize=None)(function)
            self._functions[function] = cached
        return cast('Callable[P, T]', cached)
    @classmethod
    def cached(cls, function: Callable[P, T]) -> Callable[P, T]:
        @wraps(function)
        def invoke(*args: P.args, **kwargs: P.kwargs) -> T:
            if (active := cls._active.get()) is None:
                with cls.scope(): return invoke(*args, **kwargs)
            if (cached := active._functions.get(function)) is None:
                cached = lru_cache(maxsize=None)(function)
                active._functions[function] = cached
            return cast('Callable[P, T]', cached)(*args, **kwargs)
        return invoke
    @classmethod
    def bind_to_families(cls, function: Callable[..., object], *families: type[object]) -> None:
        target = cast('Callable[..., object]', getattr(function, '__wrapped__', function))
        for family in families:
            if target not in (bucket := cls._family_bound_functions.setdefault(family, [])): bucket.append(target)
    @classmethod
    def cached_for_families(cls, *families: type[object]) -> Callable[[Callable[P, T]], Callable[P, T]]:
        def decorate(function: Callable[P, T]) -> Callable[P, T]:
            cls.bind_to_families(function, *families)
            return cls.cached(function)
        return decorate
    @classmethod
    def evict_for_families(cls, families: Iterable[type[object]]) -> int: return 0 if (active := cls._active.get()) is None else sum((sum((1 for function in cls._family_bound_functions.get(family, ()) if active._functions.pop(function, None) is not None)) for family in families))
    @classmethod
    def clear_active(cls) -> int:
        if (active := cls._active.get()) is None: return 0
        count = len(active._functions)
        active._functions.clear()
        return count
    @classmethod
    @contextmanager
    def scope(cls) -> Iterator[None]:
        if cls._active.get() is not None:
            yield
            return
        with cls.isolated_scope(): yield
    @classmethod
    @contextmanager
    def isolated_scope(cls) -> Iterator[None]:
        token = cls._active.set(cls())
        try: yield
        finally:
            cls.reap_deferred_children()
            cls._active.reset(token)
    @classmethod
    def active(cls) -> ScanCache | None: return cls._active.get()
    @classmethod
    def initialize_worker(cls) -> None: cls._active.set(cls())
