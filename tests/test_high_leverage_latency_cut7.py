"""Regression tests for High-Leverage Latency Cut 7."""

from __future__ import annotations

import ast
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from nominal_refactor_advisor.analysis import _prewarm_compact_families
from nominal_refactor_advisor.ast_tools import (
    CollectedFamily,
    CollectedFamilyCacheContext,
    ParsedModule,
    ParsedModuleSet,
    _FamilyEntryStore,
)
from nominal_refactor_advisor.detectors._restated_facts import (
    ForeignAbsenceProbeDetector,
    ProbeOwnerContext,
    ProbeOwnerQuery,
    _probe_owner_context_from_modules,
)
from nominal_refactor_advisor.type_checker_session import (
    CompilerNamespacePath,
    CompilerNamespaceSources,
    CompilerSourcePaths,
    SourceTexts,
)


def _parsed_module(
    path: Path,
    module_name: str,
    source: str,
    *,
    family_cache_dir: Path | None = None,
) -> ParsedModule:
    path.write_text(source, encoding="utf-8")
    return ParsedModule(
        path,
        module_name,
        ast.parse(source, filename=str(path)),
        source,
        family_cache_dir=family_cache_dir,
    )


def test_preload_families_batches_single_sqlite_pass_and_legacy_shard_cache(
    tmp_path: Path,
) -> None:
    cache_dir = tmp_path / "family-cache"
    cache_dir.mkdir()

    m1 = _parsed_module(
        tmp_path / "a.py", "a", "class A:\n    pass\n", family_cache_dir=cache_dir
    )
    m2 = _parsed_module(
        tmp_path / "b.py",
        "b",
        "def f() -> int:\n    return 1\n",
        family_cache_dir=cache_dir,
    )
    families = ForeignAbsenceProbeDetector.compact_projection_families()[:2]
    assert len(families) == 2

    for mod in (m1, m2):
        for fam in families:
            mod.family_batch(fam)

    fresh_m1 = _parsed_module(
        tmp_path / "a.py", "a", "class A:\n    pass\n", family_cache_dir=cache_dir
    )
    fresh_m2 = _parsed_module(
        tmp_path / "b.py",
        "b",
        "def f() -> int:\n    return 1\n",
        family_cache_dir=cache_dir,
    )
    lookup_calls: list[int] = []
    orig_lookup = _FamilyEntryStore.lookup_many

    def _counting_lookup(directory: Path, tokens: list[str]) -> dict[str, bytes]:
        lookup_calls.append(len(tokens))
        return orig_lookup(directory, tokens)

    with patch.object(_FamilyEntryStore, "lookup_many", side_effect=_counting_lookup):
        CollectedFamilyCacheContext.preload_families_batches(
            (fresh_m1, fresh_m2), families
        )

    assert lookup_calls == [4]
    for fam in families:
        assert fresh_m1.has_family_batch(fam)
        assert fresh_m2.has_family_batch(fam)

    # _legacy_shard_dirs caches by mtime_ns and invalidates when a shard dir appears.
    CollectedFamilyCacheContext._legacy_shard_dirs_cache.pop(cache_dir, None)
    assert CollectedFamilyCacheContext._legacy_shard_dirs(cache_dir) == frozenset()
    shard = cache_dir / "ab"
    shard.mkdir()
    os.utime(
        cache_dir,
        ns=(cache_dir.stat().st_atime_ns, cache_dir.stat().st_mtime_ns + 1_000_000),
    )
    assert "ab" in CollectedFamilyCacheContext._legacy_shard_dirs(cache_dir)


def test_load_batch_skips_legacy_pickle_read_without_shard_dir(tmp_path: Path) -> None:
    cache_dir = tmp_path / "empty-cache"
    cache_dir.mkdir()

    mod = _parsed_module(
        tmp_path / "c.py", "c", "class C:\n    pass\n", family_cache_dir=cache_dir
    )
    family = ForeignAbsenceProbeDetector.compact_projection_families()[0]
    with patch(
        "nominal_refactor_advisor.ast_tools._collected_family_cache_path",
        side_effect=AssertionError(
            "must not stat/read legacy path when shard dir is absent"
        ),
    ):
        assert mod.collected_family_cache.load_batch(family) is None


def test_prewarm_compact_families_skips_disk_cache_read_after_preload(
    tmp_path: Path,
) -> None:
    m1 = _parsed_module(tmp_path / "p1.py", "p1", "class P1:\n    pass\n")
    family = ForeignAbsenceProbeDetector.compact_projection_families()[0]
    seen_flags: list[bool] = []
    orig_family_batch = ParsedModule.family_batch

    def _spy_family_batch(
        self: ParsedModule,
        fam: type[CollectedFamily],
        demand: object | None = None,
        *,
        skip_disk_cache_read: bool = False,
    ) -> object:
        seen_flags.append(skip_disk_cache_read)
        return orig_family_batch(
            self, fam, demand, skip_disk_cache_read=skip_disk_cache_read
        )

    with (
        patch.object(
            CollectedFamilyCacheContext, "preload_families_batches"
        ) as mock_preload,
        patch.object(ParsedModule, "family_batch", _spy_family_batch),
    ):
        _prewarm_compact_families((m1,), (family,), analysis_workers=1)

    mock_preload.assert_called_once_with((m1,), (family,))
    assert seen_flags == [True]


def test_probe_owner_context_from_modules_uses_full_module_set_for_type_checker(
    tmp_path: Path,
) -> None:
    m1 = _parsed_module(tmp_path / "m1.py", "m1", "x = 1\n")
    m2 = _parsed_module(tmp_path / "m2.py", "m2", "y = 2\n")
    modules = ParsedModuleSet.of((m1, m2))
    query = SimpleNamespace(file_paths=frozenset({m1.file_path}))
    captured: dict[str, object] = {}

    def _fake_cached(
        q: ProbeOwnerQuery,
        sources: SourceTexts,
        source_bytes_by_path: dict[str, bytes],
    ) -> ProbeOwnerContext:
        captured["sources"] = sources
        captured["source_bytes_by_path"] = source_bytes_by_path
        return SimpleNamespace()  # type: ignore[return-value]

    with patch(
        "nominal_refactor_advisor.detectors._restated_facts._probe_owner_context_cached",
        side_effect=_fake_cached,
    ):
        _probe_owner_context_from_modules(query, modules)  # type: ignore[arg-type]

    sources = captured["sources"]
    assert isinstance(sources, SourceTexts)
    assert len(sources.modules) == 2
    source_bytes = captured["source_bytes_by_path"]
    assert isinstance(source_bytes, dict)
    assert set(source_bytes.keys()) == {m1.file_path}


def test_canonical_states_accepts_equivalent_relative_and_absolute_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    rel_file = Path("pkg/mod.py")
    rel_file.parent.mkdir()
    rel_file.write_text("x = 1\n", encoding="utf-8")
    abs_file = str(rel_file.resolve())

    ns_path = CompilerNamespacePath("pkg.mod", str(rel_file), str(rel_file))
    paths = CompilerSourcePaths(("pkg.mod",), (ns_path,), ())
    sources = CompilerNamespaceSources(paths, [], SimpleNamespace(), 0)  # type: ignore[arg-type]

    ok_state = SimpleNamespace(xpath=abs_file)
    resolved = sources.canonical_states({"pkg.mod": ok_state})  # type: ignore[dict-item]
    assert resolved == {str(rel_file): ok_state}

    wrong_file = tmp_path / "other.py"
    wrong_file.write_text("x = 2\n", encoding="utf-8")
    bad_state = SimpleNamespace(xpath=str(wrong_file.resolve()))
    with pytest.raises(ValueError, match="Canonical namespace loaded another provider"):
        sources.canonical_states({"pkg.mod": bad_state})  # type: ignore[dict-item]
