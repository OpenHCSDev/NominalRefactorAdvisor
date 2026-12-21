from __future__ import annotations

import os
import sys
import types
from pathlib import Path

import pytest

from nominal_refactor_advisor import implementation_identity
from nominal_refactor_advisor.resident_store import ResidentRepoStore


def test_declaration_disk_cache_round_trips_and_invalidates_on_corrupt_json(
    tmp_path: Path,
) -> None:
    package_root = Path(implementation_identity.__file__).resolve().parent
    cache_dir = tmp_path / "analysis-cache"

    writer = implementation_identity._DeclarationIdentityDiskCache(
        package_root=package_root,
        package_prefix="nominal_refactor_advisor",
        cache_dir=cache_dir,
    )
    expected = implementation_identity.implementation_module_names((ResidentRepoStore,))
    assert writer.get((ResidentRepoStore,)) is None
    writer.put((ResidentRepoStore,), expected)
    writer.flush()
    assert writer.cache_path.is_file()

    # Fresh reader simulates a new cold Python process: hits disk without walking the graph.
    reader = implementation_identity._DeclarationIdentityDiskCache(
        package_root=package_root,
        package_prefix="nominal_refactor_advisor",
        cache_dir=cache_dir,
    )
    assert reader.get((ResidentRepoStore,)) == expected

    # Fail-closed on corrupt JSON payload.
    writer.cache_path.write_text("{not valid json", encoding="utf-8")
    corrupt_reader = implementation_identity._DeclarationIdentityDiskCache(
        package_root=package_root,
        package_prefix="nominal_refactor_advisor",
        cache_dir=cache_dir,
    )
    assert corrupt_reader.get((ResidentRepoStore,)) is None


def test_package_tree_fingerprint_invalidates_on_source_edit_and_bypasses_locals(
    tmp_path: Path,
) -> None:
    pkg_dir = tmp_path / "fake_pkg"
    pkg_dir.mkdir()
    mod_file = pkg_dir / "mod.py"
    mod_file.write_text("x = 1\n", encoding="utf-8")

    fp1 = implementation_identity._package_tree_fingerprint(pkg_dir)
    mod_file.write_text("x = 123456\n", encoding="utf-8")
    stat_now = mod_file.stat()
    os.utime(mod_file, ns=(stat_now.st_atime_ns, stat_now.st_mtime_ns + 1_000_000))
    fp2 = implementation_identity._package_tree_fingerprint(pkg_dir)
    assert fp1 != fp2

    class _LocalDecl:
        pass

    assert (
        implementation_identity._declaration_cache_key(
            (_LocalDecl,),
            Path(implementation_identity.__file__).resolve().parent,
            "nominal_refactor_advisor",
        )
        is None
    )


def test_package_tree_fingerprint_is_root_and_mtime_agnostic(tmp_path: Path) -> None:
    wt1 = tmp_path / "wt1" / "fake_pkg"
    wt2 = tmp_path / "wt2" / "fake_pkg"
    wt1.mkdir(parents=True)
    wt2.mkdir(parents=True)
    f1 = wt1 / "mod.py"
    f2 = wt2 / "mod.py"
    f1.write_text("x = 1\n", encoding="utf-8")
    f2.write_text("x = 1\n", encoding="utf-8")
    stat_now = f2.stat()
    os.utime(f2, ns=(stat_now.st_atime_ns, stat_now.st_mtime_ns + 5_000_000))
    assert implementation_identity._package_tree_fingerprint(
        wt1
    ) == implementation_identity._package_tree_fingerprint(wt2)


def test_declaration_disk_cache_survives_unrelated_module_edit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pkg_dir = tmp_path / "fake_pkg"
    pkg_dir.mkdir()
    (pkg_dir / "__init__.py").write_text("", encoding="utf-8")
    mod_a = pkg_dir / "mod_a.py"
    mod_b = pkg_dir / "mod_b.py"
    mod_a.write_text("class A: pass\n", encoding="utf-8")
    mod_b.write_text("class B: pass\n", encoding="utf-8")

    monkeypatch.setitem(sys.modules, "fake_pkg.mod_a", types.SimpleNamespace(__file__=str(mod_a)))

    class _FakeDecl:
        __module__ = "fake_pkg.mod_a"
        __qualname__ = "A"

    cache_dir = tmp_path / "cache"
    writer = implementation_identity._DeclarationIdentityDiskCache(
        package_root=pkg_dir,
        package_prefix="fake_pkg",
        cache_dir=cache_dir,
    )
    writer.put((_FakeDecl,), ("fake_pkg.mod_a",))
    writer.flush()

    # Editing unrelated mod_b must NOT invalidate mod_a's cached entry.
    mod_b.write_text("class B: y = 2\n", encoding="utf-8")
    reader_hit = implementation_identity._DeclarationIdentityDiskCache(
        package_root=pkg_dir,
        package_prefix="fake_pkg",
        cache_dir=cache_dir,
    )
    assert reader_hit.get((_FakeDecl,)) == ("fake_pkg.mod_a",)

    # Editing reached mod_a MUST invalidate mod_a's cached entry.
    mod_a.write_text("class A: x = 1\n", encoding="utf-8")
    reader_miss = implementation_identity._DeclarationIdentityDiskCache(
        package_root=pkg_dir,
        package_prefix="fake_pkg",
        cache_dir=cache_dir,
    )
    assert reader_miss.get((_FakeDecl,)) is None
