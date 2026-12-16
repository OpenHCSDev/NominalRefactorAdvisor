from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from nominal_refactor_advisor.heavy_run_client import HeavyRunClient
from nominal_refactor_advisor.owner_candidates import (
    ComposeExistingOwner,
    ExistingClassOwner,
    NewMixinOwner,
    OwnerCost,
)
from nominal_refactor_advisor.refactors.class_overlap import _auto_pick_existing_owner
from nominal_refactor_advisor.sdk_environment import SdkEnvironment


def _existing_owner(symbol: str, *, held: tuple[str, ...]) -> ExistingClassOwner:
    return ExistingClassOwner(
        module_name="pkg.mod",
        receipts=(),
        cost=OwnerCost(statements_rewritten=0, imports_added=0, cycles_created=0),
        confidence=1.0,
        composers=("pkg.mod.A", "pkg.mod.B"),
        block=("x", "y"),
        symbol=symbol,
        held=held,
    )


def _compose_owner(symbols: tuple[str, ...]) -> ComposeExistingOwner:
    return ComposeExistingOwner(
        module_name="pkg.mod",
        receipts=(),
        cost=OwnerCost(statements_rewritten=0, imports_added=0, cycles_created=0),
        confidence=1.0,
        composers=("pkg.mod.A", "pkg.mod.B"),
        block=("x", "y"),
        symbols=symbols,
    )


def _new_mixin_owner() -> NewMixinOwner:
    return NewMixinOwner(
        module_name="pkg.mod",
        receipts=(),
        cost=OwnerCost(statements_rewritten=0, imports_added=0, cycles_created=0),
        confidence=1.0,
        composers=("pkg.mod.A", "pkg.mod.B"),
        block=("x", "y"),
        anchor="pkg.mod.A",
    )


def test_auto_pick_prefers_unique_complete_existing_owner_over_new_mixin() -> None:
    complete = _existing_owner("pkg.mod.Base", held=("x", "y"))
    partial = _existing_owner("pkg.mod.Partial", held=("x",))
    new_mixin = _new_mixin_owner()

    picked = _auto_pick_existing_owner((new_mixin, partial, complete))
    assert picked is not None
    assert picked.candidate is complete


def test_auto_pick_selects_unique_compose_existing_owner() -> None:
    compose = _compose_owner(("pkg.mod.BaseA", "pkg.mod.BaseB"))
    new_mixin = _new_mixin_owner()

    picked = _auto_pick_existing_owner((new_mixin, compose))
    assert picked is not None
    assert picked.candidate is compose


def test_auto_pick_returns_none_on_ambiguous_or_new_mixin_only() -> None:
    first = _existing_owner("pkg.mod.Base1", held=("x", "y"))
    second = _existing_owner("pkg.mod.Base2", held=("x", "y"))
    new_mixin = _new_mixin_owner()

    assert _auto_pick_existing_owner((first, second)) is None
    assert _auto_pick_existing_owner((new_mixin,)) is None


def test_sdk_environment_running_handles_deleted_cwd() -> None:
    with patch.object(Path, "cwd", side_effect=FileNotFoundError("deleted worktree")):
        env = SdkEnvironment.running()
    assert env.python
    assert env.cache_tag


def test_heavy_run_server_spawns_with_durable_log_parent_cwd(tmp_path: Path) -> None:
    client = object.__new__(HeavyRunClient)
    log_path = tmp_path / "durable" / "server.log"
    captured: dict[str, object] = {}

    class _FakeLaunch:
        def to_argument(self) -> str:
            return "launch-arg"

    def _fake_popen(*args: object, **kwargs: object) -> object:
        captured["cwd"] = kwargs.get("cwd")
        return object()

    with (
        patch.object(HeavyRunClient, "log_path", return_value=log_path),
        patch.object(HeavyRunClient, "launch", return_value=_FakeLaunch()),
        patch("nominal_refactor_advisor.heavy_run_server.subprocess.Popen", side_effect=_fake_popen),
    ):
        client._spawn_server_process()

    assert captured["cwd"] == str(log_path.parent)
    assert log_path.parent.is_dir()
