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
