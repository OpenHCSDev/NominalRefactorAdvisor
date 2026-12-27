"""Regression tests for #nra 91340 (leverage phase timing + bounded default) and 91401 (guarded delete-unused-declaration)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from nominal_refactor_advisor.codemod import (
    DeleteUnusedDeclarationOperation,
    delete_unused_base,
    delete_unused_declaration,
    delete_unused_declaration_operation,
)
from nominal_refactor_advisor.codemod_cli import DeleteUnusedDeclarationCodemodVerb
from nominal_refactor_advisor.query import execute_query_argv, run_query_argv
from nominal_refactor_advisor.query_verbs import leverage as leverage_mod


def _write_pkg(tmp_path: Path, files: dict[str, str]) -> Path:
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    for rel, content in files.items():
        target = pkg / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    return pkg


def test_leverage_emits_ranked_phase_timings_and_auto_bounds_large_repos(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _write_pkg(
        tmp_path,
        {
            "a.py": "class Alpha:\n    def run(self) -> int:\n        return 1\n",
            "b.py": "from pkg.a import Alpha\n\ndef use() -> int:\n    return Alpha().run()\n",
        },
    )

    # Full mode on a small repo: includes wrapper_tower_collapses + ranked phase_timings_ms
    _res = execute_query_argv(["leverage", "--timing", str(tmp_path)])
    assert _res.exit_code == 0
    captured = capsys.readouterr()
    payload = _res.json_payload
    assert payload["mode"] == "full"
    assert payload["auto_bounded"] is False
    assert payload["total_resolve_ms"] >= 0.0
    timings = payload["phase_timings_ms"]
    assert timings
    elapsed_values = [row["elapsed_ms"] for row in timings]
    assert elapsed_values == sorted(elapsed_values, reverse=True)
    phase_names = {row["phase"] for row in timings}
    assert "wrapper_tower_collapses" in phase_names
    assert "[nra query leverage] mode=full" in captured.err
    assert "top phases:" in captured.err

    # Fast-only mode skips wrapper_tower_collapses
    _fast_res = execute_query_argv(["leverage", "--fast-only", str(tmp_path)])
    assert _fast_res.exit_code == 0
    fast_payload = _fast_res.json_payload
    assert fast_payload["mode"] == "fast"
    assert fast_payload["auto_bounded"] is False
    fast_phases = {row["phase"] for row in fast_payload["phase_timings_ms"]}
    assert "wrapper_tower_collapses" not in fast_phases

    # Auto-bounding kicks in above _DEFAULT_FULL_MAX_MODULES and --full overrides it
    monkeypatch.setattr(leverage_mod, "_DEFAULT_FULL_MAX_MODULES", 1)
    _b_res = execute_query_argv(["leverage", str(tmp_path)])
    assert _b_res.exit_code == 0
    bounded_capture = capsys.readouterr()
    bounded_payload = _b_res.json_payload
    assert bounded_payload["mode"] == "fast"
    assert bounded_payload["auto_bounded"] is True
    assert "running bounded first-contact map" in bounded_capture.err

    _ff_res = execute_query_argv(["leverage", "--full", str(tmp_path)])
    assert _ff_res.exit_code == 0
    forced_full_payload = _ff_res.json_payload
    assert forced_full_payload["mode"] == "full"
    assert forced_full_payload["auto_bounded"] is False


def test_delete_unused_declaration_deletes_unused_dataclass_leaf_and_guides_from_delete_unused_base(
    tmp_path: Path,
) -> None:
    pkg = _write_pkg(
        tmp_path,
        {
            "connector_server.py": (
                "from dataclasses import dataclass\n\n"
                "class TerminalSession:\n"
                "    def close(self) -> None:\n"
                "        pass\n\n"
                "@dataclass(frozen=True)\n"
                "class ProviderLoginSession(TerminalSession):\n"
                "    provider: str = 'default'\n"
            ),
            "handler.py": (
                "from pkg.connector_server import TerminalSession\n\n"
                "def open_session() -> TerminalSession:\n"
                "    return TerminalSession()\n"
            ),
        },
    )
    server_file = pkg / "connector_server.py"

    # delete_unused_base rejects decorated dataclass and points to delete_unused_declaration_operation
    with pytest.raises(ValueError, match="delete_unused_declaration_operation"):
        delete_unused_base(
            server_file,
            "ProviderLoginSession",
            paths=(tmp_path,),
            apply=False,
        )

    # delete_unused_declaration succeeds and removes the unused dataclass + dead dataclass import
    op = delete_unused_declaration_operation(server_file, "ProviderLoginSession")
    assert isinstance(op, DeleteUnusedDeclarationOperation)
    res = delete_unused_declaration(
        server_file,
        "ProviderLoginSession",
        paths=(tmp_path,),
        apply=True,
    )
    assert res.is_clean, res.render_summary()
    updated = server_file.read_text(encoding="utf-8")
    assert "ProviderLoginSession" not in updated
    assert "class TerminalSession:" in updated
    assert "from dataclasses import dataclass" not in updated


def test_delete_unused_declaration_refuses_referenced_and_registration_side_effect_symbols(
    tmp_path: Path,
) -> None:
    pkg = _write_pkg(
        tmp_path,
        {
            "models.py": (
                "from dataclasses import dataclass\n\n"
                "def register(cls):\n"
                "    return cls\n\n"
                "class RegistryBase:\n"
                "    def __init_subclass__(cls, **kwargs):\n"
                "        super().__init_subclass__(**kwargs)\n\n"
                "@dataclass(frozen=True)\n"
                "class StillUsedLeaf:\n"
                "    name: str\n\n"
                "@register\n"
                "class RegisteredLeaf:\n"
                "    pass\n\n"
                "class HookedLeaf(RegistryBase):\n"
                "    pass\n"
            ),
            "consumer.py": (
                "from pkg.models import StillUsedLeaf\n\n"
                "def make() -> StillUsedLeaf:\n"
                "    return StillUsedLeaf(name='ok')\n"
            ),
        },
    )
    models_file = pkg / "models.py"

    with pytest.raises(ValueError, match="indexed reference"):
        delete_unused_declaration(
            models_file,
            "StillUsedLeaf",
            paths=(tmp_path,),
            apply=False,
        )

    with pytest.raises(ValueError, match="@register"):
        delete_unused_declaration(
            models_file,
            "RegisteredLeaf",
            paths=(tmp_path,),
            apply=False,
        )

    with pytest.raises(ValueError, match="__init_subclass__"):
        delete_unused_declaration(
            models_file,
            "HookedLeaf",
            paths=(tmp_path,),
            apply=False,
        )
    assert DeleteUnusedDeclarationCodemodVerb.verb_name == "delete-unused-declaration"
