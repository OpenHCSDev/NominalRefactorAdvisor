"""Tests for cross-file collapse-mixin import reconciliation and external reference rewriting."""

from __future__ import annotations

from pathlib import Path

from nominal_refactor_advisor.codemod_cli import run_codemod
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.refactors.collapse_mixin import (
    CollapseSingleConsumerMixinOperation,
)


def test_same_file_collapse_mixin_rewrites_external_type_references(tmp_path: Path) -> None:
    mod = tmp_path / "views.py"
    mod.write_text(
        "class _HelperMixin:\n"
        "    def helper(self) -> int:\n"
        "        return 42\n"
        "\n"
        "class ObjectFormView(_HelperMixin):\n"
        "    def render(self) -> int:\n"
        "        return self.helper()\n"
        "\n"
        "def accept(view: _HelperMixin) -> _HelperMixin:\n"
        "    return view\n",
        encoding="utf-8",
    )
    op = CollapseSingleConsumerMixinOperation(
        target=SourceRewriteTarget(
            file_path=str(mod),
            qualname="_HelperMixin",
        )
    )
    run_codemod((op,), paths=[tmp_path], apply=True)
    updated = mod.read_text(encoding="utf-8")
    assert "_HelperMixin" not in updated
    assert "class ObjectFormView:" in updated
    assert "def helper(self) -> int:" in updated
    assert "def accept(view: ObjectFormView) -> ObjectFormView:" in updated


def test_cross_file_collapse_mixin_reconciles_imports_and_third_party_refs(tmp_path: Path) -> None:
    pkg = tmp_path / "app"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    mixin_file = pkg / "mixins.py"
    mixin_file.write_text(
        "from pathlib import Path\n"
        "\n"
        "class PathMixin:\n"
        "    def root_path(self) -> Path:\n"
        "        return Path('.')\n",
        encoding="utf-8",
    )
    owner_file = pkg / "screen.py"
    owner_file.write_text(
        "from app.mixins import PathMixin\n"
        "\n"
        "class MainScreen(PathMixin):\n"
        "    def show(self) -> str:\n"
        "        return str(self.root_path())\n",
        encoding="utf-8",
    )
    consumer_file = pkg / "consumer.py"
    consumer_file.write_text(
        "from app.mixins import PathMixin\n"
        "\n"
        "def inspect_screen(target: PathMixin) -> str:\n"
        "    return str(target.root_path())\n",
        encoding="utf-8",
    )

    op = CollapseSingleConsumerMixinOperation(
        target=SourceRewriteTarget(
            file_path=str(mixin_file),
            qualname="PathMixin",
        )
    )
    run_codemod((op,), paths=[tmp_path], apply=True)

    assert "class PathMixin" not in mixin_file.read_text(encoding="utf-8")
    owner_updated = owner_file.read_text(encoding="utf-8")
    assert "from pathlib import Path" in owner_updated
    assert "from app.mixins import PathMixin" not in owner_updated
    assert "class MainScreen:" in owner_updated
    assert "def root_path(self) -> Path:" in owner_updated

    consumer_updated = consumer_file.read_text(encoding="utf-8")
    assert "from app.screen import MainScreen" in consumer_updated
    assert "from app.mixins import PathMixin" not in consumer_updated
    assert "def inspect_screen(target: MainScreen) -> str:" in consumer_updated
