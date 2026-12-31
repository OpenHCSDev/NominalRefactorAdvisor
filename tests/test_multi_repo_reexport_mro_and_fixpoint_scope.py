from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from nominal_refactor_advisor.codemod_cli import run_codemod_argv
from nominal_refactor_advisor.heavy_run_client import HeavyRun
from nominal_refactor_advisor.installed_source import InstalledModule
from nominal_refactor_advisor.query import execute_query_argv
from nominal_refactor_advisor.query_index import RepositoryQueryIndex


def _write_upstream_and_consumer(tmp_path: Path) -> tuple[Path, Path]:
    upstream = tmp_path / "upstream_ui"
    (upstream / ".git").mkdir(parents=True)
    pkg = upstream / "src" / "uilib"
    widgets = pkg / "widgets"
    widgets.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "widget.py").write_text(
        "class Widget:\n"
        "    def __init__(self, *, name: str = '') -> None:\n"
        "        self.name = name\n",
        encoding="utf-8",
    )
    (widgets / "_toggle.py").write_text(
        "from uilib.widget import Widget\n\n"
        "class ToggleButton(Widget):\n"
        "    def __init__(self, *, value: bool = False, name: str = '') -> None:\n"
        "        super().__init__(name=name)\n"
        "        self.value = value\n",
        encoding="utf-8",
    )
    (widgets / "_checkbox.py").write_text(
        "from uilib.widgets._toggle import ToggleButton\n\n"
        "class Checkbox(ToggleButton):\n"
        "    pass\n",
        encoding="utf-8",
    )
    (widgets / "__init__.py").write_text(
        "import typing\n"
        "if typing.TYPE_CHECKING:\n"
        "    from ._checkbox import Checkbox\n",
        encoding="utf-8",
    )
    (pkg / "public_only_for_consumer.py").write_text(
        "class ConsumerUsedHelper:\n"
        "    def ping(self) -> int:\n"
        "        return 1\n",
        encoding="utf-8",
    )
    (pkg / "truly_dead_internal.py").write_text(
        "class TrulyDeadInternal:\n"
        "    def unused(self) -> int:\n"
        "        return 0\n",
        encoding="utf-8",
    )

    consumer = tmp_path / "consumer_app"
    (consumer / ".git").mkdir(parents=True)
    app_pkg = consumer / "src" / "app"
    app_pkg.mkdir(parents=True)
    (app_pkg / "__init__.py").write_text("", encoding="utf-8")
    (app_pkg / "checkbox.py").write_text(
        "from uilib import widgets\n\n"
        "class Checkbox(widgets.Checkbox):\n"
        "    pass\n",
        encoding="utf-8",
    )
    (app_pkg / "forms.py").write_text(
        "from uilib.public_only_for_consumer import ConsumerUsedHelper\n"
        "from uilib.widget import Widget\n"
        "from app.checkbox import Checkbox\n\n"
        "class Framed(Widget):\n"
        "    pass\n\n"
        "class FormCheckbox(Framed, Checkbox):\n"
        "    pass\n\n"
        "def build() -> tuple[FormCheckbox, ConsumerUsedHelper]:\n"
        "    return (FormCheckbox(value=True), ConsumerUsedHelper())\n",
        encoding="utf-8",
    )
    bystander = tmp_path / "bystander_tree" / "pkg"
    bystander.mkdir(parents=True)
    (bystander / "__init__.py").write_text("", encoding="utf-8")
    (bystander / "noise.py").write_text("class Noise:\n    pass\n", encoding="utf-8")
    return upstream, consumer


def test_cross_repo_type_checking_reexport_mro_and_zero_false_stale_keywords(tmp_path: Path) -> None:
    upstream, consumer = _write_upstream_and_consumer(tmp_path)

    mro_res = execute_query_argv(
        ("--root", str(consumer), "--with", str(upstream), "mro", "app.forms.FormCheckbox")
    )
    assert mro_res.exit_code == 0
    assert "uilib.widgets._checkbox.Checkbox" in mro_res.text
    assert "uilib.widgets._toggle.ToggleButton" in mro_res.text

    stale_res = execute_query_argv(
        ("--root", str(consumer), "--with", str(upstream), "stale-members", "--in", "src/app")
    )
    assert stale_res.exit_code == 0
    assert "stale_keywords=0" in stale_res.text


def test_external_base_classes_records_reexport_alias_origin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    upstream, consumer = _write_upstream_and_consumer(tmp_path)
    pkg = upstream / "src" / "uilib"
    mapping = {
        "uilib.widget": pkg / "widget.py",
        "uilib.widgets": pkg / "widgets" / "__init__.py",
        "uilib.widgets._checkbox": pkg / "widgets" / "_checkbox.py",
        "uilib.widgets._toggle": pkg / "widgets" / "_toggle.py",
    }

    def _fake_source_path(mod_name: str, **_kwargs: Any) -> Path | None:
        return mapping.get(mod_name)

    monkeypatch.setattr(InstalledModule, "source_path", _fake_source_path)
    idx = RepositoryQueryIndex.load(consumer, use_cache=False)
    assert "uilib.widgets.Checkbox" in idx.external_base_classes
    ext_cls, _ = idx.external_base_classes["uilib.widgets.Checkbox"]
    assert ext_cls.fqn == "uilib.widgets._checkbox.Checkbox"


def test_codemod_chain_fixpoint_with_consumer_stays_scoped_and_preserves_consumer_exports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    upstream, consumer = _write_upstream_and_consumer(tmp_path)
    loaded_roots: list[Path] = []
    orig_load = RepositoryQueryIndex.load

    def _spy_load(root: Path, *args: Any, **kwargs: Any) -> RepositoryQueryIndex:
        loaded_roots.append(Path(root).resolve())
        return orig_load(root, *args, **kwargs)

    monkeypatch.setattr(RepositoryQueryIndex, "load", _spy_load)

    with HeavyRun.entered():
        rc = run_codemod_argv(
            (
                "--root",
                str(upstream),
                "--with",
                str(consumer),
                "chain",
                "--fixpoint",
                "--class-only",
                "--verify-net-negative",
                "--apply",
            )
        )
    assert rc == 0
    assert tmp_path.resolve() not in loaded_roots
    assert not any("bystander_tree" in str(r) for r in loaded_roots)
    assert (upstream / "src" / "uilib" / "public_only_for_consumer.py").exists()
    assert not (upstream / "src" / "uilib" / "truly_dead_internal.py").exists()
