from __future__ import annotations

import os
import pwd
from pathlib import Path

import pytest

from nominal_refactor_advisor.cache_paths import advisor_cache_layout
from nominal_refactor_advisor.heavy_run_client import HeavyRun


def test_heavy_run_lock_path_ignores_home_and_xdg_cache_home_overrides(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("NRA_CACHE_HOME", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "fake-home"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "fake-xdg"))

    expected_dir = (
        Path(pwd.getpwuid(os.getuid()).pw_dir)
        / ".cache"
        / advisor_cache_layout.application_cache_dir_name
    )
    assert HeavyRun.lock_path("heavy-run.lock") == expected_dir / "heavy-run.lock"


def test_heavy_run_lock_path_respects_explicit_nra_cache_home(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    explicit = tmp_path / "explicit-nra-cache"
    monkeypatch.setenv("NRA_CACHE_HOME", str(explicit))
    monkeypatch.setenv("HOME", str(tmp_path / "fake-home"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "fake-xdg"))

    assert HeavyRun.lock_path("heavy-run.lock") == explicit / "heavy-run.lock"
