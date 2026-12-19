"""Regression tests for #92570 (binary/stub external base authority) and #92845
(AdoptMixinOperation non-preserving dispatch boundary & explicit opt-in)."""

from __future__ import annotations

from pathlib import Path
from unittest import mock

import pytest

from nominal_refactor_advisor.class_index import clear_caches
from nominal_refactor_advisor.codemod_cli import adopt_mixin
from nominal_refactor_advisor.codemod_preflight import CodemodPlanPreflightError
from nominal_refactor_advisor.installed_source import InstalledModule


def _clear_installed_caches() -> None:
    clear_caches()
    InstalledModule._repo_venv_site_packages.cache_clear()
    InstalledModule._virtual_env_site_packages.cache_clear()
    InstalledModule._user_site_packages.cache_clear()
    InstalledModule._located_source.cache_clear()
    InstalledModule._family_items_cache.clear()


def test_adopt_mixin_resolves_pep561_stub_package_and_binary_sibling_pyi_92570(
    tmp_path: Path,
) -> None:
    """#92570: AdoptMixinOperation resolves C3 through installed binary `.so` +
    sibling `.pyi` stubs and PEP 561 `<pkg>-stubs` packages in repo `venv`/`.venv`."""

    repo = tmp_path / "repo"
    pkg = repo / "src" / "app"
    pkg.mkdir(parents=True)
    (repo / "pyproject.toml").write_text("[project]\nname = 'app'\n", encoding="utf-8")
    (pkg / "__init__.py").write_text("", encoding="utf-8")

    # Simulate a binary extension package with a sibling .pyi in repo/venv
    site = repo / "venv" / "lib" / "python3.11" / "site-packages"
    qt_pkg = site / "FakeQt"
    qt_pkg.mkdir(parents=True)
    (qt_pkg / "__init__.py").write_text("", encoding="utf-8")
    (qt_pkg / "QtWidgets.abi3.so").write_bytes(b"\x7fELF")
    (qt_pkg / "QtWidgets.pyi").write_text(
        "class QWidget:\n"
        "    def show(self) -> None: ...\n\n"
        "class QFrame(QWidget):\n"
        "    def frame_shape(self) -> int: ...\n\n"
        "class QAbstractScrollArea(QFrame):\n"
        "    def viewport(self) -> QWidget: ...\n",
        encoding="utf-8",
    )

    # Also test PEP 561 stub-only package `FakeStubs-stubs`
    stubs_pkg = site / "FakeStubs-stubs"
    stubs_pkg.mkdir(parents=True)
    (stubs_pkg / "__init__.pyi").write_text("", encoding="utf-8")
    (stubs_pkg / "core.pyi").write_text(
        "class NativeBase:\n    def ping(self) -> int: ...\n",
        encoding="utf-8",
    )

    (pkg / "screen.py").write_text(
        "class ExecutionPresenter:\n"
        "    def render_status(self) -> str:\n"
        "        return 'ok'\n\n"
        "class TerminalScreen(ExecutionPresenter):\n"
        "    def project_state(self) -> str:\n"
        "        return self.render_status()\n",
        encoding="utf-8",
    )
    (pkg / "views.py").write_text(
        "from FakeQt.QtWidgets import QAbstractScrollArea\n"
        "from FakeStubs.core import NativeBase\n"
        "from app.screen import ExecutionPresenter\n\n"
        "class QtTerminalView(ExecutionPresenter, QAbstractScrollArea):\n"
        "    pass\n\n"
        "class StubBackedView(ExecutionPresenter, NativeBase):\n"
        "    pass\n",
        encoding="utf-8",
    )

    _clear_installed_caches()
    try:
        assert InstalledModule.source_path("FakeQt.QtWidgets", repo_root=repo) == qt_pkg / "QtWidgets.pyi"
        assert InstalledModule.source_path("FakeStubs.core", repo_root=repo) == stubs_pkg / "core.pyi"
        result = adopt_mixin(
            f"{pkg / 'screen.py'}:TerminalScreen",
            (
                f"{pkg / 'views.py'}:QtTerminalView",
                f"{pkg / 'views.py'}:StubBackedView",
            ),
            paths=pkg,
            apply=True,
            include_tests=False,
        )
        assert result.applied
        edited = (pkg / "views.py").read_text(encoding="utf-8")
        assert "class QtTerminalView(TerminalScreen, ExecutionPresenter, QAbstractScrollArea):" in edited
        assert "class StubBackedView(TerminalScreen, ExecutionPresenter, NativeBase):" in edited
    finally:
        _clear_installed_caches()


def test_installed_source_falls_back_to_user_site_packages_and_clear_error_92570(
    tmp_path: Path,
) -> None:
    """#92570: user site-packages (`~/.local/lib/python*/site-packages`) is searched
    as a fallback, and missing external bases report `.py`/`.pyi` guidance."""

    fake_home = tmp_path / "home"
    user_pkg = fake_home / ".local" / "lib" / "python3.11" / "site-packages" / "UserQt"
    user_pkg.mkdir(parents=True)
    (user_pkg / "__init__.py").write_text("", encoding="utf-8")
    (user_pkg / "Widgets.pyi").write_text(
        "class ScrollArea:\n    pass\n",
        encoding="utf-8",
    )

    repo = tmp_path / "repo"
    pkg = repo / "src" / "app"
    pkg.mkdir(parents=True)
    (repo / "pyproject.toml").write_text("[project]\nname = 'app'\n", encoding="utf-8")
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "mod.py").write_text(
        "from MissingExternal.widgets import UnknownWidget\n\n"
        "class Mixin:\n    def helper(self) -> int:\n        return 1\n\n"
        "class View(UnknownWidget):\n    pass\n",
        encoding="utf-8",
    )

    _clear_installed_caches()
    try:
        with mock.patch.object(Path, "home", return_value=fake_home):
            _clear_installed_caches()
            assert InstalledModule.source_path("UserQt.Widgets", repo_root=repo) == user_pkg / "Widgets.pyi"
            with pytest.raises(CodemodPlanPreflightError) as exc_info:
                adopt_mixin(
                    f"{pkg / 'mod.py'}:Mixin",
                    (f"{pkg / 'mod.py'}:View",),
                    paths=pkg,
                    apply=False,
                    include_tests=False,
                )
            message = str(exc_info.value)
            assert "`.py`/`.pyi`" in message
            assert "VIRTUAL_ENV" in message
    finally:
        _clear_installed_caches()


def test_adopt_mixin_dispatch_change_boundary_and_opt_in_92845(tmp_path: Path) -> None:
    """#92845: default AdoptMixinOperation refuses dispatch-changing adoption on a
    broad family receiver WITHOUT misleading 'narrowed or family-typed receiver'
    advice, explains the behavior-preserving boundary, and allows explicit opt-in
    via `allow_dispatch_change_members` / `--allow-dispatch-change`."""

    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    alloc_file = pkg / "allocations.py"
    alloc_file.write_text(
        "class CheckoutAllocation:\n"
        "    def owns_reusable_checkout(self) -> bool:\n"
        "        return False\n\n"
        "class ReusableCheckoutAllocation(CheckoutAllocation):\n"
        "    def owns_reusable_checkout(self) -> bool:\n"
        "        return True\n\n"
        "class HomeCheckoutAllocation(CheckoutAllocation):\n"
        "    pass\n\n"
        "def is_reusable(allocation: CheckoutAllocation) -> bool:\n"
        "    return allocation.owns_reusable_checkout()\n",
        encoding="utf-8",
    )

    # 1. Default behavior-preserving mode refuses with clear boundary & no misleading advice.
    with pytest.raises(CodemodPlanPreflightError) as exc_info:
        adopt_mixin(
            f"{alloc_file}:ReusableCheckoutAllocation",
            (f"{alloc_file}:HomeCheckoutAllocation",),
            paths=pkg,
            apply=False,
            include_tests=False,
        )
    message = str(exc_info.value)
    assert "owns_reusable_checkout" in message
    assert "CheckoutAllocation" in message
    assert "ReusableCheckoutAllocation" in message
    assert "it needs a narrowed or family-typed receiver" not in message
    assert "allow_dispatch_change_members" in message

    # 2. Explicit opt-in admits the intentional dispatch change while keeping C3 proof.
    result = adopt_mixin(
        f"{alloc_file}:ReusableCheckoutAllocation",
        (f"{alloc_file}:HomeCheckoutAllocation",),
        allow_dispatch_change_members=("owns_reusable_checkout",),
        paths=pkg,
        apply=True,
        include_tests=False,
    )
    assert result.applied
    assert (
        "class HomeCheckoutAllocation(ReusableCheckoutAllocation, CheckoutAllocation):"
        in alloc_file.read_text(encoding="utf-8")
    )

    # 3. Unknown member name in allow_dispatch_change_members fails fast.
    with pytest.raises(CodemodPlanPreflightError) as bad_exc:
        adopt_mixin(
            f"{alloc_file}:ReusableCheckoutAllocation",
            (f"{alloc_file}:HomeCheckoutAllocation",),
            allow_dispatch_change_members=("not_a_member",),
            paths=pkg,
            apply=False,
            include_tests=False,
        )
    assert "not_a_member" in str(bad_exc.value)
