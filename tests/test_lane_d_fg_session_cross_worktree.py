"""Regression tests for cross-worktree fine-grained type-checker session & probe-owner caching."""

from __future__ import annotations

from pathlib import Path
from typing import cast
from unittest.mock import patch

import pytest
from mypy.build import BuildSource

from nominal_refactor_advisor.detectors._restated_facts import (
    ProbeOwnerQuery,
    _probe_owner_context_cached,
    _probe_owner_span_cache_key,
)
from nominal_refactor_advisor.expression_span import ReceiverSpan
from nominal_refactor_advisor.probe_owner import (
    DeclaredReceiverTyping,
    InferredReceiverType,
    ScannedClasses,
)
from nominal_refactor_advisor.type_checker_session import (
    FineGrainedTypeChecker,
    SourceTexts,
    TypeCheckerSession,
    _FineGrainedSessionDiskCache,
)


def _make_unique_sources(root: Path) -> list[tuple[str, BuildSource]]:
    pkg = root / "pkg"
    a_path = str(pkg / "a.py")
    b_path = str(pkg / "b.py")
    return [
        (a_path, BuildSource(a_path, "pkg.a", text="class Foo:\n    x: int = 1\n")),
        (b_path, BuildSource(b_path, "pkg.b", text="from pkg.a import Foo\n")),
    ]


def test_fg_session_lineage_digest_and_source_hashes_are_worktree_independent(
    tmp_path: Path,
) -> None:
    wt_a = tmp_path / "wt_alpha"
    wt_b = tmp_path / "wt_beta"
    unique_a = _make_unique_sources(wt_a)
    unique_b = _make_unique_sources(wt_b)
    options = FineGrainedTypeChecker.options()

    digest_a = _FineGrainedSessionDiskCache._lineage_digest(unique_a, options)
    digest_b = _FineGrainedSessionDiskCache._lineage_digest(unique_b, options)
    assert digest_a == digest_b

    hashes_a = _FineGrainedSessionDiskCache._source_hashes(unique_a)
    hashes_b = _FineGrainedSessionDiskCache._source_hashes(unique_b)
    assert hashes_a == hashes_b
    assert set(hashes_a) == {"pkg.a", "pkg.b"}


def test_probe_owner_span_cache_key_is_worktree_independent(tmp_path: Path) -> None:
    wt_a = tmp_path / "wt_alpha" / "pkg"
    wt_b = tmp_path / "wt_beta" / "pkg"
    src_a = b"class Foo:\n    x: int = 1\n"
    src_b = b"from pkg.a import Foo\n"

    files_a = frozenset({str(wt_a / "a.py"), str(wt_a / "b.py")})
    files_b = frozenset({str(wt_b / "a.py"), str(wt_b / "b.py")})
    spans_a = (ReceiverSpan(str(wt_a / "b.py"), 1, 0, 1, 3),)
    spans_b = (ReceiverSpan(str(wt_b / "b.py"), 1, 0, 1, 3),)
    bytes_a = {str(wt_a / "a.py"): src_a, str(wt_a / "b.py"): src_b}
    bytes_b = {str(wt_b / "a.py"): src_a, str(wt_b / "b.py"): src_b}

    key_a = _probe_owner_span_cache_key(files_a, spans_a, bytes_a)
    key_b = _probe_owner_span_cache_key(files_b, spans_b, bytes_b)
    assert key_a is not None
    assert key_a == key_b


def test_probe_owner_context_cached_hits_across_worktrees_and_remaps_spans(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache_home = tmp_path / "cache"
    monkeypatch.setenv("NRA_CACHE_HOME", str(cache_home))

    wt_a = tmp_path / "wt_alpha" / "pkg"
    wt_b = tmp_path / "wt_beta" / "pkg"
    src_a = b"class Foo:\n    x: int = 1\n"
    src_b = b"from pkg.a import Foo\n"

    span_a = ReceiverSpan(str(wt_a / "b.py"), 1, 0, 1, 3)
    span_b = ReceiverSpan(str(wt_b / "b.py"), 1, 0, 1, 3)
    empty_classes = ScannedClasses({})
    empty_typing = cast(DeclaredReceiverTyping, object())
    query_a = ProbeOwnerQuery(
        classes=empty_classes,
        typing=empty_typing,
        spans=(span_a,),
    )
    query_b = ProbeOwnerQuery(
        classes=empty_classes,
        typing=empty_typing,
        spans=(span_b,),
    )
    fake_answer = InferredReceiverType(
        spelled="Foo",
        classes=("pkg.a.Foo",),
        instances=True,
        families=(),
    )

    with patch.object(
        TypeCheckerSession,
        "answers",
        return_value={span_a: fake_answer},
    ) as mock_answers:
        ctx_a = _probe_owner_context_cached(
            query_a,
            SourceTexts(()),
            {str(wt_a / "a.py"): src_a, str(wt_a / "b.py"): src_b},
        )
        assert mock_answers.call_count == 1
        assert span_a in ctx_a.typed

        ctx_b = _probe_owner_context_cached(
            query_b,
            SourceTexts(()),
            {str(wt_b / "a.py"): src_a, str(wt_b / "b.py"): src_b},
        )
        assert mock_answers.call_count == 1
        assert span_b in ctx_b.typed
        assert span_a not in ctx_b.typed
