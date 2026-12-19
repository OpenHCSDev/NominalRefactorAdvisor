"""Bounded memoization for declarations stable during one analysis invocation."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import lru_cache, wraps
import os
from typing import ClassVar, ParamSpec, TypeVar, cast

P = ParamSpec("P")
T = TypeVar("T")


@dataclass
class ScanCache:
    """Own declaration caches until the outer invocation (or worker) ends.

    Per-module AST cleanup cannot invalidate this storage. Outside an explicit
    scope, the outermost decorated call opens one for its own duration, so
    everything beneath it shares results and interactive callers cannot retain
    identities from a previous implementation. Nested analysis shares its
    invocation; each process-pool worker starts an independent scope.
    """

    _functions: dict[Callable[..., object], Callable[..., object]] = field(
        default_factory=dict, init=False, repr=False
    )
    _deferred_reaps: dict[int, list[int]] = field(
        default_factory=dict, init=False, repr=False
    )
    _active: ClassVar[ContextVar[ScanCache | None]] = ContextVar(
        "nra_scan_cache", default=None
    )
    _family_bound_functions: ClassVar[dict[type[object], list[Callable[..., object]]]] = {}

    @classmethod
    def defer_child_reap(cls, pid: int) -> None:
        """Reap ``pid`` without blocking the critical path when a scope is active.

        Tries a non-blocking ``WNOHANG`` reap first; if the child is still
        tearing down its address space, queues it to be reaped when the active
        ``ScanCache`` scope or forked worker exits. Falls back to blocking
        ``waitpid`` outside an active scope.
        """
        try:
            reaped_pid, _ = os.waitpid(pid, os.WNOHANG)
            if reaped_pid == pid:
                return
        except ChildProcessError:
            return
        active = cls._active.get()
        if active is None:
            try:
                os.waitpid(pid, 0)
            except ChildProcessError:
                pass
            return
        active._deferred_reaps.setdefault(os.getpid(), []).append(pid)

    @classmethod
    def reap_deferred_children(cls) -> None:
        """Blocking-reap any children queued by ``os.getpid()`` in the active scope."""
        active = cls._active.get()
        if active is None:
            return
        pids = active._deferred_reaps.pop(os.getpid(), None)
        if not pids:
            return
        for pid in pids:
            try:
                os.waitpid(pid, 0)
            except ChildProcessError:
                pass

    def memoized(self, function: Callable[P, T]) -> Callable[P, T]:
        cached = self._functions.get(function)
        if cached is None:
            cached = lru_cache(maxsize=None)(function)
            self._functions[function] = cached
        # Each key retains only a memoized wrapper of that same callable.
        # Keep the type argument quoted so `Callable[P, T]` is never
        # subscripted at runtime on the hot path.
        return cast("Callable[P, T]", cached)

    @classmethod
    def cached(cls, function: Callable[P, T]) -> Callable[P, T]:
        @wraps(function)
        def invoke(*args: P.args, **kwargs: P.kwargs) -> T:
            active = cls._active.get()
            if active is None:
                with cls.scope():
                    return invoke(*args, **kwargs)
            cached = active._functions.get(function)
            if cached is None:
                cached = lru_cache(maxsize=None)(function)
                active._functions[function] = cached
            return cast("Callable[P, T]", cached)(*args, **kwargs)

        return invoke

    @classmethod
    def bind_to_families(
        cls,
        function: Callable[..., object],
        *families: type[object],
    ) -> None:
        """Bind a `@ScanCache.cached` function to projection families for eviction on retirement."""
        target = cast("Callable[..., object]", getattr(function, "__wrapped__", function))
        for family in families:
            bucket = cls._family_bound_functions.setdefault(family, [])
            if target not in bucket:
                bucket.append(target)

    @classmethod
    def cached_for_families(
        cls,
        *families: type[object],
    ) -> Callable[[Callable[P, T]], Callable[P, T]]:
        """Cache `function` in the active `ScanCache` and evict it when any bound family retires."""
        def decorate(function: Callable[P, T]) -> Callable[P, T]:
            cls.bind_to_families(function, *families)
            return cls.cached(function)

        return decorate

    @classmethod
    def evict_for_families(cls, families: Iterable[type[object]]) -> int:
        """Drop active `ScanCache` entries registered for any retired projection family."""
        active = cls._active.get()
        if active is None:
            return 0
        evicted = 0
        for family in families:
            for function in cls._family_bound_functions.get(family, ()):
                if active._functions.pop(function, None) is not None:
                    evicted += 1
        return evicted

    @classmethod
    def clear_active(cls) -> int:
        """Drop all cached function tables from the active `ScanCache` scope."""
        active = cls._active.get()
        if active is None:
            return 0
        count = len(active._functions)
        active._functions.clear()
        return count

    @classmethod
    @contextmanager
    def scope(cls) -> Iterator[None]:
        if cls._active.get() is not None:
            yield
            return
        with cls.isolated_scope():
            yield

    @classmethod
    @contextmanager
    def isolated_scope(cls) -> Iterator[None]:
        """Open a fresh cache scope even when nested inside an outer scan scope."""
        token = cls._active.set(cls())
        try:
            yield
        finally:
            cls.reap_deferred_children()
            cls._active.reset(token)

    @classmethod
    def active(cls) -> ScanCache | None:
        """The active scan cache in this context, or None outside a scope."""

        return cls._active.get()

    @classmethod
    def initialize_worker(cls) -> None:
        """Begin process-local storage whose lifetime is the analysis pool."""
        cls._active.set(cls())
