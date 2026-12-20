from __future__ import annotations

import os
from pathlib import Path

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
