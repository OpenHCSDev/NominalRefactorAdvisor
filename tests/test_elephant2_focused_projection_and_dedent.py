from __future__ import annotations

from pathlib import Path
import os
import sqlite3

from nominal_refactor_advisor.analysis import (
    DetectorConfig,
    IncrementalAnalysisCacheResolver,
    analyze_modules_with_cache,
)
from nominal_refactor_advisor.analysis_scope import AnalysisPathScope
from nominal_refactor_advisor.ast_tools import (
    CollectedFamily,
    ParsedModule,
    _FamilyEntryStore,
    parse_python_module_roots,
    semantic_python_source_hash,
)
from nominal_refactor_advisor.class_index import CompactModuleClassProjectionFamily


def test_semantic_python_source_hash_ignores_trailing_comments_after_indented_block() -> None:
    base = (
        "def compute(x: int) -> int:\n"
        "    if x > 0:\n"
        "        return x + 1\n"
        "    return 0\n"
    )
    with_trailing_comment = base + "\n# trailing comment that shifts EOF DEDENT line\n"
    with_extra_blanks = base + "\n\n\n# another comment\n"
    changed_code = base + "\n_EXTRA_CONST = 1\n"

    assert semantic_python_source_hash(base) == semantic_python_source_hash(
        with_trailing_comment
    )
    assert semantic_python_source_hash(base) == semantic_python_source_hash(
        with_extra_blanks
    )
    assert semantic_python_source_hash(base) != semantic_python_source_hash(
        changed_code
    )


def test_family_sqlite_store_self_heals_malformed_database(tmp_path: Path) -> None:
    cache_dir = tmp_path / "family-cache"
    cache_dir.mkdir()
    db_path = cache_dir / _FamilyEntryStore.DB_FILENAME
    wal_path = db_path.with_name(db_path.name + "-wal")
    db_path.write_bytes(b"not a valid sqlite database header" * 64)
    wal_path.write_bytes(b"stale wal bytes")

    assert _FamilyEntryStore.lookup_many(cache_dir, ["tok-1"]) == {}
    assert not db_path.exists()
    assert not wal_path.exists()

    _FamilyEntryStore.record_many(cache_dir, [("tok-1", b"payload-1")])
    assert _FamilyEntryStore.lookup_many(cache_dir, ["tok-1"]) == {
        "tok-1": b"payload-1"
    }

    # Re-corrupt an open database file on disk and verify _write_pairs recovers.
    _FamilyEntryStore._conns.pop((os.getpid(), cache_dir, _FamilyEntryStore.DB_FILENAME), None)
    _FamilyEntryStore._initialized.discard((os.getpid(), cache_dir, _FamilyEntryStore.DB_FILENAME))
    db_path.write_bytes(b"corrupted again" * 64)
    _FamilyEntryStore.record_many(cache_dir, [("tok-2", b"payload-2")])
    assert _FamilyEntryStore.lookup_many(cache_dir, ["tok-2"]) == {
        "tok-2": b"payload-2"
    }


def test_family_sqlite_store_does_not_treat_locked_error_as_corruption() -> None:
    assert not _FamilyEntryStore._is_corruption_error(
        sqlite3.OperationalError("database is locked")
    )
    assert _FamilyEntryStore._is_corruption_error(
        sqlite3.DatabaseError("database disk image is malformed")
    )


def test_focused_projection_cache_reuses_and_isolates_from_unfocused(
    tmp_path: Path,
) -> None:
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    mod_a = pkg / "mod_a.py"
    mod_b = pkg / "mod_b.py"
    mod_a.write_text(
        "class Alpha:\n"
        "    def value(self) -> int:\n"
        "        return 1\n"
    )
    mod_b.write_text(
        "class Beta:\n"
        "    def value(self) -> int:\n"
        "        return 2\n"
    )
    cache_dir = tmp_path / "analysis-cache"
    scope_a = AnalysisPathScope(analysis_roots=(tmp_path,), report_roots=(mod_a,))

    mods_1 = parse_python_module_roots((tmp_path,))
    res_1 = analyze_modules_with_cache(
        (tmp_path,),
        mods_1,
        DetectorConfig(),
        analysis_cache_dir=cache_dir,
        analysis_workers=1,
        report_scope=scope_a,
    )

    # Trailing comment edit on mod_a must keep exact parity and hit caches.
    mod_a.write_text(mod_a.read_text() + "\n# comment-only edit\n")
    mods_2 = parse_python_module_roots((tmp_path,))
    res_2 = analyze_modules_with_cache(
        (tmp_path,),
        mods_2,
        DetectorConfig(),
        analysis_cache_dir=cache_dir,
        analysis_workers=1,
        report_scope=scope_a,
    )
    assert len(res_2.findings) == len(res_1.findings)

    # Unfocused run must remain isolated from focused projection shards.
    mods_3 = parse_python_module_roots((tmp_path,))
    res_unfocused = analyze_modules_with_cache(
        (tmp_path,),
        mods_3,
        DetectorConfig(),
        analysis_cache_dir=cache_dir,
        analysis_workers=1,
    )
    assert len(res_unfocused.findings) >= len(res_1.findings)


def test_prewarm_focused_detector_families_falls_back_when_plan_is_none(
    tmp_path: Path,
) -> None:
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    mod_a = pkg / "a.py"
    mod_b = pkg / "b.py"
    mod_a.write_text("class A:\n    pass\n")
    mod_b.write_text("class B:\n    pass\n")

    mods = parse_python_module_roots((tmp_path,))
    scope = AnalysisPathScope(analysis_roots=(tmp_path,), report_roots=(mod_a,))

    class _DummyNoPlanDetector:
        @classmethod
        def focused_prewarm_plan(
            cls,
            modules: tuple[ParsedModule, ...],
            includes_report_path: object,
        ) -> None:
            return None

        @classmethod
        def compact_projection_families(cls) -> tuple[type[CollectedFamily[object]], ...]:
            return (CompactModuleClassProjectionFamily,)

    resolver = IncrementalAnalysisCacheResolver.__new__(IncrementalAnalysisCacheResolver)
    resolver._modules = mods
    resolver._report_scope = scope
    resolver._analysis_workers = 1

    assert not any(
        m.has_family_batch(CompactModuleClassProjectionFamily) for m in mods
    )
    resolver._prewarm_focused_detector_families((_DummyNoPlanDetector,))  # type: ignore[arg-type]
    assert all(
        m.has_family_batch(CompactModuleClassProjectionFamily) for m in mods
    )
