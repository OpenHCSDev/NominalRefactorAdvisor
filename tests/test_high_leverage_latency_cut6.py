"""Regression tests for High-Leverage Latency Cut 6 (type_checker_session.py)."""

from __future__ import annotations

import ast
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from nominal_refactor_advisor.cache_paths import advisor_cache_layout
from nominal_refactor_advisor.type_checker_session import (
    AskedFilesRequest,
    FineGrainedTypeChecker,
    ParsedModule,
    PendingTypeErrorsChild,
    ReceiverSpan,
    SourceTexts,
    TypeCheckerSession,
    _type_checker_temp_dir,
)


def _dummy_modules(count: int, tmp_path: Path) -> tuple[ParsedModule, ...]:
    modules: list[ParsedModule] = []
    for index in range(count):
        file_path = tmp_path / f"mod_{index}.py"
        source = f"x_{index}: int = {index}\n"
        file_path.write_text(source, encoding="utf-8")
        modules.append(
            ParsedModule(
                file_path,
                f"mod_{index}",
                ast.parse(source),
                source,
            )
        )
    return tuple(modules)


def test_type_checker_temp_dir_lives_under_baseline_cache_dir(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("NRA_CACHE_HOME", str(tmp_path / "cache"))
    expected = advisor_cache_layout.type_baseline_cache_dir() / "tmp"
    resolved = Path(_type_checker_temp_dir())
    assert resolved == expected
    assert resolved.is_dir()


def test_pending_type_errors_child_uses_persistent_temp_dir(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("NRA_CACHE_HOME", str(tmp_path / "cache"))
    observed_dirs: list[str | None] = []
    real_temp_file = tempfile.TemporaryFile

    def recording_temp_file(*args: object, **kwargs: object) -> object:
        raw_dir = kwargs.get("dir")
        observed_dirs.append(raw_dir if isinstance(raw_dir, str) else None)
        return real_temp_file(dir=raw_dir if isinstance(raw_dir, str) else None)

    fake_proc = SimpleNamespace(returncode=0)
    with (
        patch(
            "nominal_refactor_advisor.type_checker_session.tempfile.TemporaryFile",
            side_effect=recording_temp_file,
        ),
        patch(
            "nominal_refactor_advisor.type_checker_session.subprocess.Popen",
            return_value=fake_proc,
        ),
    ):
        child = PendingTypeErrorsChild(
            script="print('ok')", payload=b"hello", label="test"
        )
        child._stdout_file.close()
        child._stderr_file.close()

    expected = str(advisor_cache_layout.type_baseline_cache_dir() / "tmp")
    assert observed_dirs == [expected, expected, expected]


def test_source_texts_started_uses_fine_grained_outside_scan_cache(
    tmp_path: Path,
) -> None:
    modules = _dummy_modules(16, tmp_path)
    sources = SourceTexts(modules)
    sentinel = object.__new__(FineGrainedTypeChecker)
    sentinel._cache_tempdir = None
    request = AskedFilesRequest(frozenset({modules[0].file_path}))
    with patch.object(
        FineGrainedTypeChecker, "seeded", return_value=sentinel
    ) as seeded_mock:
        session = sources.started(request)
    assert session is sentinel
    seeded_mock.assert_called_once_with(sources, request)


def test_scoped_session_uses_fine_grained_outside_scan_cache_and_stops(
    tmp_path: Path,
) -> None:
    modules = _dummy_modules(16, tmp_path)
    sources = SourceTexts(modules)
    span = ReceiverSpan(modules[0].file_path, 1, 0, 1, 3)
    sentinel = object.__new__(FineGrainedTypeChecker)
    sentinel._cache_tempdir = None
    stopped = False

    def mark_stopped() -> None:
        nonlocal stopped
        stopped = True

    sentinel.stop = mark_stopped  # type: ignore[method-assign]
    with patch.object(
        FineGrainedTypeChecker, "seeded", return_value=sentinel
    ) as seeded_mock:
        with TypeCheckerSession.scoped_session(sources, (span,)) as session:
            assert session is sentinel
            assert not stopped
    assert stopped
    seeded_mock.assert_called_once_with(
        sources, AskedFilesRequest(frozenset({modules[0].file_path}))
    )


def test_source_texts_resolve_answers_uses_fine_grained_outside_scan_cache(
    tmp_path: Path,
) -> None:
    modules = _dummy_modules(16, tmp_path)
    sources = SourceTexts(modules)
    span = ReceiverSpan(modules[0].file_path, 1, 0, 1, 3)
    sentinel = object.__new__(FineGrainedTypeChecker)
    sentinel._cache_tempdir = None
    stopped = False

    def mark_stopped() -> None:
        nonlocal stopped
        stopped = True

    sentinel.stop = mark_stopped  # type: ignore[method-assign]
    sentinel.receiver_types = lambda spans: {}  # type: ignore[method-assign]
    with patch.object(
        FineGrainedTypeChecker, "seeded", return_value=sentinel
    ) as seeded_mock:
        answers = sources.resolve_answers((span,))
    assert answers == {}
    assert stopped
    seeded_mock.assert_called_once_with(
        sources, AskedFilesRequest(frozenset({modules[0].file_path}))
    )
