"""Regression tests for path-independent managed-runtime mypy lineage keys."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from nominal_refactor_advisor.fork_point_types import ForkPointKey
from nominal_refactor_advisor.runtime_layout import RuntimeManifest, RuntimeRef
from nominal_refactor_advisor.type_checker_session import TextState, TypeErrors


def _write_managed_runtime(
    root: Path,
    *,
    revision: str,
    packages: list[tuple[str, str]],
    platform_version: str = "#1 SMP PREEMPT_DYNAMIC",
) -> RuntimeRef:
    root.mkdir(parents=True, exist_ok=True)
    bin_dir = root / "bin"
    bin_dir.mkdir(exist_ok=True)
    (bin_dir / "python").write_text("", encoding="utf-8")
    env_payload = {
        "version": "1",
        "pip_version": "25.0",
        "environment": {
            "implementation_name": "cpython",
            "python_version": "3.14",
            "sys_platform": "linux",
            "platform_machine": "x86_64",
            "platform_version": platform_version,
        },
        "installed": [
            {
                "metadata": {"name": name, "version": version},
                "metadata_location": str(root / "lib" / "python3.14" / "site-packages" / f"{name}-{version}.dist-info"),
                "installer": "pip",
            }
            for name, version in packages
        ],
    }
    env_bytes = json.dumps(env_payload, indent=2).encode("utf-8")
    env_path = root / RuntimeRef.environment_filename
    env_path.write_bytes(env_bytes)
    manifest = RuntimeManifest(
        revision=revision,
        repository="https://github.com/OpenHCSDev/NominalRefactorAdvisor",
        package="nominal-refactor-advisor",
        wheel_sha256=hashlib.sha256(revision.encode("utf-8")).hexdigest(),
        environment_sha256=hashlib.sha256(env_bytes).hexdigest(),
        python_tag="cpython-314",
    )
    manifest.write(root / RuntimeRef.manifest_filename)
    return RuntimeRef(root)


def test_mypy_lineage_scope_and_cache_digest_survive_runtime_reinstall(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Different managed-runtime directories with identical third-party deps must share lineage."""
    rt_a = _write_managed_runtime(
        tmp_path / "runtimes" / "aaaa1111",
        revision="rev-a",
        packages=[
            ("mypy", "1.15.0"),
            ("ruff", "0.17.8"),
            ("nominal-refactor-advisor", "0.1.0"),
        ],
        platform_version="#1 SMP BUILD-A",
    )
    rt_b = _write_managed_runtime(
        tmp_path / "runtimes" / "bbbb2222",
        revision="rev-b",
        packages=[
            ("ruff", "0.17.8"),
            ("mypy", "1.15.0"),
            ("nominal_refactor_advisor", "0.2.0"),
        ],
        platform_version="#2 SMP BUILD-B",
    )
    rt_c = _write_managed_runtime(
        tmp_path / "runtimes" / "cccc3333",
        revision="rev-c",
        packages=[
            ("mypy", "1.16.0"),
            ("ruff", "0.17.8"),
            ("nominal-refactor-advisor", "0.2.0"),
        ],
    )
    # Raw environment_sha256 differs across rt_a and rt_b because metadata_location embeds the runtime path.
    assert rt_a.manifest.environment_sha256 != rt_b.manifest.environment_sha256

    repo = tmp_path / "repo"
    repo.mkdir()
    mod = repo / "pkg.py"
    mod.write_text("x: int = 1\n", encoding="utf-8")
    base = TextState(((str(mod), "pkg", "x: int = 1\n"),))

    def _key_for_runtime(runtime: RuntimeRef) -> ForkPointKey:
        monkeypatch.setattr(RuntimeRef, "running", classmethod(lambda cls: runtime))
        monkeypatch.setattr(
            TypeErrors,
            "options",
            staticmethod(lambda: SimpleNamespace(snapshot=lambda: {"python_executable": str(runtime.python)})),
        )
        return ForkPointKey.of(repo_root=str(repo), fork_point="HEAD", base=base, code="code-v1")

    key_a = _key_for_runtime(rt_a)
    key_b = _key_for_runtime(rt_b)
    key_c = _key_for_runtime(rt_c)

    assert key_a.mypy_options == key_b.mypy_options
    assert key_a.lineage_scope == key_b.lineage_scope
    assert key_a.cache_digest == key_b.cache_digest

    # Changing a third-party package version (mypy 1.15.0 -> 1.16.0) must invalidate lineage and cache.
    assert key_c.mypy_options != key_a.mypy_options
    assert key_c.lineage_scope != key_a.lineage_scope
    assert key_c.cache_digest != key_a.cache_digest


def test_semantic_runtime_environment_digest_falls_back_when_environment_json_missing(
    tmp_path: Path,
) -> None:
    missing_env = tmp_path / "nonexistent" / "environment.json"
    fallback = "f" * 64
    assert (
        ForkPointKey._semantic_runtime_environment_digest(
            missing_env, "nominal-refactor-advisor", fallback
        )
        == fallback
    )


def test_prune_stale_baselines_caps_old_seed_scopes_and_cleans_orphans(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stale seed scopes beyond _KEEP_RECENT_SEED_SCOPES and broken/orphan seed files are pruned."""
    import os
    import time
    from nominal_refactor_advisor.fork_point_types import ForkPointBaselineCache

    cache_root = tmp_path / "mypy-baselines"
    seeds_dir = cache_root / "seeds"
    seeds_dir.mkdir(parents=True)

    current_key = ForkPointKey(
        code="test",
        repo_root=str(tmp_path),
        fork_point="0" * 40,
        working_directory=tmp_path,
        base_sources="base-sources-digest",
        mypy_options="mypy-options-digest",
    )
    current_cache = ForkPointBaselineCache(current_key, cache_root)
    current_cache.db_path.parent.mkdir(parents=True, exist_ok=True)
    current_cache.db_path.write_bytes(b"current-db")

    now = time.time()
    monkeypatch.setattr(ForkPointBaselineCache, "_KEEP_RECENT_SEED_SCOPES", 3)
    monkeypatch.setattr(ForkPointBaselineCache, "_KEEP_RECENT_NON_SEED_DBS", 1)
    monkeypatch.setattr(ForkPointBaselineCache, "_SEED_PRUNE_MIN_AGE_SECONDS", 3600.0)
    monkeypatch.setattr(ForkPointBaselineCache, "_PRUNE_MIN_AGE_SECONDS", 120.0)

    def _make_seed(scope: str, shard: str, age_seconds: float) -> tuple[Path, Path]:
        db_file = cache_root / shard / f"{scope}.db"
        db_file.parent.mkdir(parents=True, exist_ok=True)
        db_file.write_bytes(b"db")
        err_file = db_file.with_suffix(".errors.pickle")
        err_file.write_bytes(b"err")
        ts = now - age_seconds
        os.utime(db_file, (ts, ts))
        os.utime(err_file, (ts, ts))
        link = seeds_dir / f"{scope}.db"
        os.symlink(db_file, link)
        anchor = seeds_dir / f"{scope}.anchor.pickle"
        anchor.write_bytes(b"anchor")
        os.utime(anchor, (ts, ts))
        lock = seeds_dir / f"{scope}.lock"
        lock.write_bytes(b"")
        os.utime(lock, (ts, ts))
        return db_file, link

    # 2 recent other scopes (within keep_others=2) -> must survive
    keep_db_1, keep_link_1 = _make_seed("scope_keep_1", "aa", age_seconds=200.0)
    keep_db_2, keep_link_2 = _make_seed("scope_keep_2", "ab", age_seconds=300.0)
    # 1 extra scope beyond keep_others=2 that is still young (< 3600s) -> must survive
    young_db, young_link = _make_seed("scope_young", "ac", age_seconds=400.0)
    # 2 old evicted scopes (> keep_others=2 and > 3600s) -> must be pruned (keep 1 non-seed, prune oldest)
    evict_db_1, evict_link_1 = _make_seed("scope_old_1", "ad", age_seconds=7200.0)
    evict_db_2, evict_link_2 = _make_seed("scope_old_2", "ae", age_seconds=9000.0)

    # Broken symlink + orphan anchor & lock (> 3600s old)
    broken_link = seeds_dir / "scope_broken.db"
    os.symlink(cache_root / "zz" / "missing.db", broken_link)
    os.utime(broken_link, (now - 5000.0, now - 5000.0), follow_symlinks=False)
    orphan_anchor = seeds_dir / "scope_orphan.anchor.pickle"
    orphan_anchor.write_bytes(b"orphan")
    os.utime(orphan_anchor, (now - 5000.0, now - 5000.0))
    orphan_lock = seeds_dir / "scope_orphan.lock"
    orphan_lock.write_bytes(b"")
    os.utime(orphan_lock, (now - 5000.0, now - 5000.0))

    current_cache._update_seed_link()

    assert current_cache.db_path.exists()
    assert keep_db_1.exists() and keep_link_1.is_symlink()
    assert keep_db_2.exists() and keep_link_2.is_symlink()
    assert young_db.exists() and young_link.is_symlink()

    assert not evict_link_1.exists() and not evict_link_1.is_symlink()
    assert not evict_link_2.exists() and not evict_link_2.is_symlink()
    assert not (seeds_dir / "scope_old_2.anchor.pickle").exists()
    assert not (seeds_dir / "scope_old_2.lock").exists()
    # Oldest evicted DB is unlinked (only 1 non-seed DB kept: evict_db_1)
    assert not evict_db_2.exists()
    assert not evict_db_2.with_suffix(".errors.pickle").exists()

    assert not broken_link.exists() and not broken_link.is_symlink()
    assert not orphan_anchor.exists()
    assert not orphan_lock.exists()
