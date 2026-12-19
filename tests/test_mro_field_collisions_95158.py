from __future__ import annotations

import json
from pathlib import Path

import pytest

from nominal_refactor_advisor.query import run_query_argv


def _run_mro(
    capsys: pytest.CaptureFixture[str],
    root: Path,
    target: str,
    method: str = "",
) -> tuple[str, dict[str, object]]:
    base_args = ["mro", target, "--root", str(root)]
    if method:
        base_args.extend(["--method", method])
    exit_code = run_query_argv(base_args)
    assert exit_code == 0
    text = capsys.readouterr().out
    exit_code_json = run_query_argv([*base_args, "--json"])
    assert exit_code_json == 0
    data = json.loads(capsys.readouterr().out)
    assert isinstance(data, dict)
    return text, data


def test_multiple_inheritance_init_method_vs_external_runtime_field(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Reproduces #95158: ProviderLoginModal.init_login_modal/run_login_modal writing self._running
    colliding with external ancestor MessagePump._running: bool in ProviderLoginScreen."""
    ext_pkg = tmp_path / "ext_site" / "fake_textual"
    ext_pkg.mkdir(parents=True)
    (ext_pkg / "__init__.py").write_text("")
    (ext_pkg / "message_pump.py").write_text(
        "class MessagePump:\n"
        "    def __init__(self) -> None:\n"
        "        self._running: bool = False\n"
        "    @property\n"
        "    def is_running(self) -> bool:\n"
        "        return self._running\n"
    )
    (ext_pkg / "screen.py").write_text(
        "from fake_textual.message_pump import MessagePump\n"
        "class ModalScreen(MessagePump):\n"
        "    pass\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path / "ext_site"))

    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "provider_login.py").write_text(
        "import asyncio\n"
        "class ProviderLoginModal:\n"
        "    def init_login_modal(self) -> None:\n"
        "        self._running: asyncio.Task[int] | None = None\n"
        "    async def run_login_modal(self) -> None:\n"
        "        self._running = asyncio.current_task()\n"
    )
    (repo / "screen.py").write_text(
        "from fake_textual.screen import ModalScreen\n"
        "from provider_login import ProviderLoginModal\n"
        "class ProviderLoginScreen(ProviderLoginModal, ModalScreen):\n"
        "    def __init__(self) -> None:\n"
        "        super().__init__()\n"
        "        self.init_login_modal()\n"
    )

    text, data = _run_mro(capsys, repo, "ProviderLoginScreen")
    collisions = data["field_collisions"]
    assert isinstance(collisions, list)
    assert len(collisions) == 1
    row = collisions[0]
    assert row["field"] == "_running"
    assert row["kind"] == "multiple_inheritance"
    owners = {o["owner"]: o for o in row["owners"]}
    assert "provider_login.ProviderLoginModal" in owners
    assert "fake_textual.message_pump.MessagePump" in owners
    assert owners["provider_login.ProviderLoginModal"]["method"] == "init_login_modal"
    assert owners["provider_login.ProviderLoginModal"]["type_meaning"] == "asyncio.Task[int] | None"
    assert any("run_login_modal" in w for w in owners["provider_login.ProviderLoginModal"]["additional_writes"])
    assert owners["fake_textual.message_pump.MessagePump"]["method"] == "__init__"
    assert owners["fake_textual.message_pump.MessagePump"]["type_meaning"] == "bool"
    assert "field collisions (1):" in text
    assert "_running [multiple_inheritance]" in text

    text_miss, data_miss = _run_mro(capsys, repo, "ProviderLoginScreen", method="unrelated")
    assert data_miss["field_collisions"] == []
    assert "field collisions" not in text_miss


def test_sibling_repo_mixins_and_normal_subclass_precision(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Two unrelated repo mixins writing self._state collide; normal Sub(Base) updating self.count does not."""
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "mixins.py").write_text(
        "class MixinA:\n"
        "    def init_a(self) -> None:\n"
        "        self._state: str = 'idle'\n"
        "class MixinB:\n"
        "    def init_b(self) -> None:\n"
        "        self._state: int = 0\n"
        "class Combined(MixinA, MixinB):\n"
        "    pass\n"
        "class Base:\n"
        "    def __init__(self) -> None:\n"
        "        self.count: int = 0\n"
        "class Sub(Base):\n"
        "    def bump(self) -> None:\n"
        "        self.count = 1\n"
    )

    _text, combined_data = _run_mro(capsys, repo, "Combined")
    collisions = combined_data["field_collisions"]
    assert isinstance(collisions, list)
    assert len(collisions) == 1
    assert collisions[0]["field"] == "_state"
    assert collisions[0]["kind"] == "multiple_inheritance"
    meanings = {o["owner"]: o["type_meaning"] for o in collisions[0]["owners"]}
    assert meanings == {"mixins.MixinA": "str", "mixins.MixinB": "int"}

    _sub_text, sub_data = _run_mro(capsys, repo, "Sub")
    assert sub_data["field_collisions"] == []


def test_direct_subclass_init_method_vs_external_ancestor_field(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Direct subclass init_* writing private/conflicting field owned by external runtime ancestor is surfaced."""
    ext_pkg = tmp_path / "ext_site2" / "fake_rt"
    ext_pkg.mkdir(parents=True)
    (ext_pkg / "__init__.py").write_text("")
    (ext_pkg / "pump.py").write_text(
        "class Pump:\n"
        "    def __init__(self) -> None:\n"
        "        self._running = False\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path / "ext_site2"))

    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "widget.py").write_text(
        "from fake_rt.pump import Pump\n"
        "class MyWidget(Pump):\n"
        "    def init_widget(self) -> None:\n"
        "        self._running: str | None = None\n"
    )

    _text, data = _run_mro(capsys, repo, "MyWidget")
    collisions = data["field_collisions"]
    assert isinstance(collisions, list)
    assert len(collisions) == 1
    assert collisions[0]["field"] == "_running"
    assert collisions[0]["kind"] == "external_ancestor"
    owners = {o["owner"]: o["type_meaning"] for o in collisions[0]["owners"]}
    assert owners == {"widget.MyWidget": "str | None", "fake_rt.pump.Pump": "bool"}
