from __future__ import annotations

import mypy.fixup
import mypy.modules_state
import mypy.nodes
import mypy.typestate

from nominal_refactor_advisor.resident_store import ResidentRepoStore
from nominal_refactor_advisor.scan_cache import ScanCache
from nominal_refactor_advisor.type_checker_session import (
    BuiltTypeChecker,
    FineGrainedTypeChecker,
    _incremental_type_checker_slot,
    release_mypy_process_global_caches,
)


def _seed_dummy_mypy_globals() -> None:
    modules_state = mypy.modules_state.modules_state
    modules_state.modules["__nra_dummy_mod__"] = mypy.nodes.MypyFile([], [])
    modules_state.node_fixer = mypy.fixup.NodeFixer({}, True)
    mypy.typestate.type_state._rechecked_types.add(
        mypy.nodes.TypeInfo(
            mypy.nodes.SymbolTable(),
            mypy.nodes.ClassDef("Dummy", mypy.nodes.Block([])),
            "__nra_dummy_mod__",
        )
    )


def _assert_mypy_globals_cleared() -> None:
    modules_state = mypy.modules_state.modules_state
    assert "__nra_dummy_mod__" not in modules_state.modules
    assert modules_state.node_fixer is None
    assert len(mypy.typestate.type_state._rechecked_types) == 0


def test_release_mypy_process_global_caches_clears_singletons() -> None:
    _seed_dummy_mypy_globals()
    released = release_mypy_process_global_caches(force=True)
    assert released >= 3
    _assert_mypy_globals_cleared()


def test_release_skips_while_incremental_checker_is_active_and_runs_after_clear() -> None:
    with ScanCache.isolated_scope():
        _seed_dummy_mypy_globals()
        _incremental_type_checker_slot()[0] = object.__new__(FineGrainedTypeChecker)
        assert release_mypy_process_global_caches() == 0
        assert "__nra_dummy_mod__" in mypy.modules_state.modules_state.modules

        ScanCache.clear_active()
        evicted = ResidentRepoStore.trim_post_job()
        assert evicted >= 3
        _assert_mypy_globals_cleared()


def test_built_type_checker_stop_releases_mypy_globals() -> None:
    _seed_dummy_mypy_globals()
    checker = BuiltTypeChecker(inferred={}, shared={})
    checker.stop()
    _assert_mypy_globals_cleared()
