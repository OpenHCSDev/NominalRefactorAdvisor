"""Regression tests for `FakeStandInDetector` (PatternId 66): test fakes standing in for production objects."""

from __future__ import annotations

from pathlib import Path

from nominal_refactor_advisor.ast_tools import parse_python_module_roots
from nominal_refactor_advisor.detectors._base import DetectorConfig, IssueDetector
from nominal_refactor_advisor.detectors._test_fake_stand_ins import (
    FakeStandInDetector,
)
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.scan_cache import ScanCache


PRODUCTION = {
    "pyproject.toml": "[project]\nname = 'app'\n",
    "src/app/__init__.py": "",
    "src/app/window.py": (
        "from collections.abc import Callable\n"
        "from typing import Optional\n\n\n"
        "class Window:\n"
        "    def __init__(self, owner, title: str = '') -> None:\n"
        "        self.owner = owner\n"
        "        self.title = title\n\n"
        "    def covers(self) -> tuple:\n"
        "        return self.owner.children()\n\n"
        "    def show(self, renderer) -> None:\n"
        "        renderer.paint(self)\n\n"
        "    def on_close(self, callback: Callable[[], None]) -> None:\n"
        "        callback()\n\n"
        "    def on_open(self, callback: Optional[Callable[[], None]] = None) -> None:\n"
        "        self.opened = callback\n\n\n"
        "def present(window, *, notify=None) -> None:\n"
        "    window.covers()\n\n\n"
        "class Closable:\n"
        "    def close(self) -> None:\n"
        "        self.closed = True\n"
    ),
    "tests/support/__init__.py": "",
    "tests/support/helpers.py": "def keep(value):\n    return value\n",
}


def _write(root: Path, files: dict[str, str]) -> None:
    for relative, text in files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


def _detect(root: Path, test_source: str):
    _write(root, {**PRODUCTION, "tests/test_window.py": test_source})
    with ScanCache.scope():
        modules = parse_python_module_roots(
            (root / "tests", root / "src"), use_parse_cache=False
        )
        return FakeStandInDetector().detect(modules, DetectorConfig())


def _flagged(findings) -> list[tuple[int, str]]:
    return sorted(
        (finding.primary_evidence.line, finding.summary) for finding in findings
    )


def test_pattern_id_and_registry_include_test_fake_stand_in() -> None:
    assert PatternId.TEST_FAKE_STAND_IN == 66
    assert FakeStandInDetector in IssueDetector.__registry__.values()


def test_a_fake_passed_to_a_production_constructor_or_function_is_flagged(
    tmp_path: Path,
) -> None:
    findings = _detect(
        tmp_path,
        "from types import SimpleNamespace\n"
        "from unittest import mock\n"
        "from app import window as windows\n"
        "from app.window import Window\n\n\n"
        "def test_window():\n"
        "    owner = SimpleNamespace(children=lambda: ())\n"
        "    window = Window(owner)\n"
        "    windows.present(mock.MagicMock())\n",
    )
    flagged = _flagged(findings)
    assert [line for line, _ in flagged] == [8, 10]
    assert all(f.pattern_id is PatternId.TEST_FAKE_STAND_IN for f in findings)
    assert "passed as `owner` to `Window`" in flagged[0][1]
    assert "passed as `window` to `app.window.present`" in flagged[1][1]


def test_a_fake_passed_as_self_to_a_production_method_is_flagged(
    tmp_path: Path,
) -> None:
    findings = _detect(
        tmp_path,
        "from unittest.mock import MagicMock\n"
        "from app.window import Window\n\n\n"
        "def test_covers():\n"
        "    fake_win = MagicMock()\n"
        "    fake_win.owner.children.return_value = ()\n"
        "    assert Window.covers(fake_win) == ()\n",
    )
    ((line, summary),) = _flagged(findings)
    assert line == 6
    assert "passed as self to `Window.covers`" in summary


def test_a_fake_stored_on_a_production_object_is_flagged(tmp_path: Path) -> None:
    findings = _detect(
        tmp_path,
        "from types import SimpleNamespace\n"
        "from app.window import Window\n\n\n"
        "def test_store():\n"
        "    window = Window(None)\n"
        "    window.owner = SimpleNamespace(children=lambda: ())\n"
        "    assert window.covers() == ()\n",
    )
    ((line, summary),) = _flagged(findings)
    assert line == 7
    assert "stored as `owner` on production `window`" in summary


def test_a_test_subclass_skipping_the_production_initializer_is_flagged(
    tmp_path: Path,
) -> None:
    findings = _detect(
        tmp_path,
        "from app.window import Closable, Window\n\n\n"
        "class BareWindow(Window):\n"
        "    def __init__(self) -> None:\n"
        "        self.owner = None\n\n\n"
        "class TitledWindow(Window):\n"
        "    def __init__(self) -> None:\n"
        "        super().__init__(None, 'titled')\n\n\n"
        "class Door(Closable):\n"
        "    def __init__(self) -> None:\n"
        "        self.closed = False\n",
    )
    ((line, summary),) = _flagged(findings)
    assert line == 4
    assert "`class BareWindow(Window)`" in summary
    assert "skips `Window.__init__`" in summary


def test_a_test_local_class_and_a_fake_reached_through_a_name_are_flagged(
    tmp_path: Path,
) -> None:
    findings = _detect(
        tmp_path,
        "from types import SimpleNamespace\n"
        "from app.window import Window\n\n\n"
        "def test_show():\n"
        "    class Renderer:\n"
        "        def paint(self, window):\n"
        "            pass\n\n"
        "    rows = tuple(SimpleNamespace(index=i) for i in range(3))\n"
        "    owner = SimpleNamespace(children=lambda: rows)\n"
        "    Window(owner).show(Renderer())\n",
    )
    assert [line for line, _ in _flagged(findings)] == [10, 11, 12]


def test_local_records_callbacks_and_test_helpers_are_not_flagged(
    tmp_path: Path,
) -> None:
    findings = _detect(
        tmp_path,
        "from types import SimpleNamespace\n"
        "from unittest.mock import Mock\n"
        "from support.helpers import keep\n"
        "from app.window import Window\n\n\n"
        "def test_records_and_callbacks():\n"
        "    record = SimpleNamespace(name='a', size=3)\n"
        "    assert record.size == 3\n"
        "    assert keep(SimpleNamespace(name='b')).name == 'b'\n"
        "    window = Window(None)\n"
        "    closed = Mock()\n"
        "    window.on_close(closed)\n"
        "    closed.assert_called_once_with()\n"
        "    notified = Mock(return_value=None)\n"
        "    Window(None, title='t').show(SimpleNamespace(paint=notified))\n\n"
        "    class Opener:\n"
        "        def __call__(self) -> None:\n"
        "            pass\n\n"
        "    window.on_open(Opener())\n",
    )
    assert [line for line, _ in _flagged(findings)] == [16]


def test_a_recording_mock_read_as_an_object_is_not_a_callback(tmp_path: Path) -> None:
    findings = _detect(
        tmp_path,
        "from unittest.mock import Mock\n"
        "from app.window import present\n\n\n"
        "def test_present():\n"
        "    window = Mock()\n"
        "    window.covers.return_value = ()\n"
        "    present(window)\n"
        "    window.covers.assert_called_once_with()\n",
    )
    assert [line for line, _ in _flagged(findings)] == [6]


def test_production_modules_report_nothing(tmp_path: Path) -> None:
    _write(
        tmp_path,
        {
            **PRODUCTION,
            "src/app/wiring.py": (
                "from types import SimpleNamespace\n"
                "from app.window import Window\n\n\n"
                "def build():\n"
                "    return Window(SimpleNamespace(children=lambda: ()))\n"
            ),
        },
    )
    with ScanCache.scope():
        modules = parse_python_module_roots((tmp_path / "src",), use_parse_cache=False)
        assert FakeStandInDetector().detect(modules, DetectorConfig()) == []


def test_a_cast_fake_and_an_uninitialized_production_receiver_are_followed(
    tmp_path: Path,
) -> None:
    findings = _detect(
        tmp_path,
        "from types import SimpleNamespace\n"
        "from typing import cast\n"
        "from app.window import Window, present\n\n\n"
        "def test_cast_and_new():\n"
        "    present(cast(Window, SimpleNamespace(covers=lambda: ())))\n"
        "    window = Window.__new__(Window)\n"
        "    window.show(SimpleNamespace(paint=print))\n",
    )
    assert [line for line, _ in _flagged(findings)] == [7, 9]
