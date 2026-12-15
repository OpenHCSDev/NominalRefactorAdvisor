from __future__ import annotations

import threading
import time
from collections.abc import Callable
from multiprocessing import Pipe
from pathlib import Path
from typing import cast

from nominal_refactor_advisor.ast_tools import (
    CollectedFamily,
    _FamilySignatureIndex,
    parse_python_module_roots,
)
from nominal_refactor_advisor.class_index import CompactModuleClassProjectionFamily
from nominal_refactor_advisor.dependency_invalidation import (
    FamilyProjectionSignatureCache,
    single_family_projection_digest,
)
from nominal_refactor_advisor.detectors._ambient_global_rng import AmbientGlobalRngSiteFamily
from nominal_refactor_advisor.fork_point_types import (
    ForkPointBuild,
    ForkPointKey,
    PendingTypeComparison,
    WarmBuildSeedRequired,
    ReadyTypeComparison,
    WarmBuildSeedRequired,
)
from nominal_refactor_advisor.heavy_run_zygote import (
    BrokeredWarmBuild,
    LookupWarmBuild,
    ReleasedWarmBuild,
    RequestedWarmBuild,
)
from nominal_refactor_advisor.type_checker_session import (
    PythonModuleInputs,
    SourceState,
    TextState,
    TypeErrors,
)


class _DelayedReadyBuild(ForkPointBuild):
    def compared(
        self,
        key: ForkPointKey,
        head: SourceState,
        base: SourceState,
        *,
        baseline_inputs: PythonModuleInputs | None = None,
    ) -> tuple[TypeErrors, TypeErrors, None]:
        del key, head, base, baseline_inputs
        return TypeErrors({}), TypeErrors({}), None

    def start_compared(
        self,
        key: ForkPointKey,
        head: SourceState,
        base: SourceState,
        *,
        baseline_inputs: PythonModuleInputs | None = None,
        on_finish: Callable[[], None] | None = None,
    ) -> PendingTypeComparison:
        del key, head, base, baseline_inputs
        if on_finish is not None:
            on_finish()
        return ReadyTypeComparison(TypeErrors({"a.py": ("1: head",)}), TypeErrors({}))


def test_brokered_start_compared_returns_immediately_while_seeding() -> None:
    zygote_end, worker_end = Pipe(duplex=True)
    seed_gate = threading.Event()
    events_seen: list[object] = []

    def fake_zygote() -> None:
        lookup = zygote_end.recv()
        events_seen.append(lookup)
        zygote_end.send(WarmBuildSeedRequired())
        req = zygote_end.recv()
        events_seen.append(req)
        # Simulate slow baseline seed while structural analysis overlaps it.
        seed_gate.wait(timeout=5.0)
        zygote_end.send(_DelayedReadyBuild())
        rel = zygote_end.recv()
        events_seen.append(rel)

    server_thread = threading.Thread(target=fake_zygote, daemon=True)
    server_thread.start()

    broker = BrokeredWarmBuild[None](worker_end)
    state = TextState((("a.py", "a", "x = 1\n"),))
    key = ForkPointKey.of(
        repo_root="/tmp/repo",
        fork_point="abc12345",
        base=state,
        code="code",
    )
    t0 = time.perf_counter()
    pending = broker.start_compared(key, state, state)
    elapsed = time.perf_counter() - t0
    assert type(pending) is PendingTypeComparison
    # Must return immediately (zero threads!) without waiting for fake_zygote's seed_gate.
    assert elapsed < 0.2

    seed_gate.set()
    head_errors, base_errors = pending.wait()
    server_thread.join(timeout=5.0)
    assert head_errors.by_file == {"a.py": ("1: head",)}
    assert base_errors.by_file == {}
    assert isinstance(events_seen[0], LookupWarmBuild)
    assert isinstance(events_seen[1], RequestedWarmBuild)
    assert isinstance(events_seen[2], ReleasedWarmBuild)


def test_pending_seeded_comparison_releases_on_terminate() -> None:
    released: list[bool] = []
    state = TextState((("a.py", "a", "x = 1\n"),))
    key = ForkPointKey.of(
        repo_root="/tmp/repo",
        fork_point="abc12345",
        base=state,
        code="code",
    )
    pending = WarmBuildSeedRequired().resolve_brokered_start(
        key,
        state,
        state,
        lambda: (lambda: _DelayedReadyBuild()),
        on_finish=lambda: released.append(True),
    )
    pending.terminate()
    pending.terminate()
    assert released == [True]


def test_preload_families_batches_sqlite_lookup_and_matches_single_digest(
    tmp_path: Path, monkeypatch
) -> None:
    (tmp_path / "m1.py").write_text("import os\ndef f(): return 1\n", encoding="utf-8")
    (tmp_path / "m2.py").write_text("import sys\ndef g(): return 2\n", encoding="utf-8")
    cache_dir = tmp_path / ".nra-cache"
    modules = parse_python_module_roots((tmp_path,), cache_dir=cache_dir)
    families: tuple[type[CollectedFamily[object]], ...] = cast(
        tuple[type[CollectedFamily[object]], ...],
        (AmbientGlobalRngSiteFamily, CompactModuleClassProjectionFamily),
    )
    for mod in modules:
        for fam in families:
            _ = mod.family_batch(fam)

    fresh_modules = parse_python_module_roots((tmp_path,), cache_dir=cache_dir)
    lookup_calls = 0
    orig_lookup = _FamilySignatureIndex.lookup_many

    @classmethod  # type: ignore[misc]
    def counted_lookup(cls, directory, tokens):
        nonlocal lookup_calls
        lookup_calls += 1
        return orig_lookup.__func__(cls, directory, tokens)

    monkeypatch.setattr(_FamilySignatureIndex, "lookup_many", counted_lookup)
    sig_cache = FamilyProjectionSignatureCache(fresh_modules, (tmp_path,))
    sig_cache.preload_families(families)
    assert lookup_calls == 1

    for fam in families:
        expected = single_family_projection_digest(fresh_modules, fam, (tmp_path,))
        assert sig_cache.family_digest(fam) == expected
