"""Regression tests for #90830 (promote_local_import_operations) and #90950 (MroDispatch handler returns)."""

from __future__ import annotations

from pathlib import Path
import pytest

from nominal_refactor_advisor.codemod_cli import NeedsInput
from nominal_refactor_advisor.codemod import (
    PromoteLocalImportsOperation,
    promote_guarded_import_operations,
    promote_local_import_operations,
    snapshot_from_paths,
)
from nominal_refactor_advisor.detectors._base import DetectorConfig
from nominal_refactor_advisor.detectors._mro_dispatch_handler_return import (
    MroDispatchIncompatibleHandlerReturnDetector,
)
from nominal_refactor_advisor.patterns import PatternId


def test_promote_local_import_operations_promotes_in_repo_and_external_90830(
    tmp_path: Path,
) -> None:
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "events.py").write_text("class SessionInfoChanged:\n    pass\n", encoding="utf-8")
    test_dir = tmp_path / "tests"
    test_dir.mkdir()
    test_file = test_dir / "test_thread_rename_action_and_sync.py"
    test_file.write_text(
        "def test_decode_event():\n"
        "    import json\n"
        "    from pkg.events import SessionInfoChanged\n"
        "    return json.dumps({'kind': SessionInfoChanged.__name__})\n",
        encoding="utf-8",
    )

    snapshot = snapshot_from_paths(tmp_path)
    ops = promote_local_import_operations(test_file, snapshot)
    assert len(ops) == 1
    assert isinstance(ops[0], PromoteLocalImportsOperation)

    edits = ops[0].source_edits_from_snapshot(snapshot)
    assert edits

    with pytest.raises(NeedsInput, match="promote_local_import_operations"):
        promote_guarded_import_operations(test_file, snapshot)


def test_promote_local_import_operations_refuses_cycle_90830(tmp_path: Path) -> None:
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    mod_a = pkg / "a.py"
    mod_b = pkg / "b.py"
    mod_a.write_text(
        "from pkg.b import B\n"
        "class A:\n"
        "    pass\n",
        encoding="utf-8",
    )
    mod_b.write_text(
        "class B:\n"
        "    def make_a(self):\n"
        "        from pkg.a import A\n"
        "        return A()\n",
        encoding="utf-8",
    )

    snapshot = snapshot_from_paths(tmp_path)
    ops = promote_local_import_operations(mod_b, snapshot)
    with pytest.raises(NeedsInput):
        ops[0].source_edits_from_snapshot(snapshot)


def _detect_mro_dispatch(tmp_path: Path, files: dict[str, str]):
    for rel, content in files.items():
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    module_set = snapshot_from_paths(tmp_path).module_set
    return MroDispatchIncompatibleHandlerReturnDetector().detect(module_set, DetectorConfig())


def test_mro_dispatch_flags_bool_return_across_inherited_dispatch_caller_90950(
    tmp_path: Path,
) -> None:
    findings = _detect_mro_dispatch(
        tmp_path,
        {
            "app/__init__.py": "",
            "app/events.py": (
                "class BaseEvent:\n    pass\n"
                "class SessionInfoChanged(BaseEvent):\n    pass\n"
            ),
            "app/backend.py": (
                "from metaclass_registry.mro_dispatch import MroDispatch\n"
                "class NativeSession(MroDispatch):\n"
                "    async def apply_native_event(self, event):\n"
                "        if await self.dispatch(event) is None:\n"
                "            return ()\n"
                "        return (event,)\n"
            ),
            "app/pi_session.py": (
                "from metaclass_registry.mro_dispatch import handles\n"
                "from app.backend import NativeSession\n"
                "from app.events import SessionInfoChanged\n"
                "class PiNativeSession(NativeSession):\n"
                "    @handles(SessionInfoChanged)\n"
                "    async def session_named(self, event: SessionInfoChanged) -> bool:\n"
                "        return True\n"
            ),
        },
    )
    assert len(findings) == 1
    assert findings[0].pattern_id is PatternId.MRO_DISPATCH_INCOMPATIBLE_HANDLER_RETURN
    assert "PiNativeSession.session_named" in findings[0].summary
    assert "bool" in findings[0].summary


def test_mro_dispatch_allows_none_event_discard_and_direct_handler_for_consumers_90950(
    tmp_path: Path,
) -> None:
    findings = _detect_mro_dispatch(
        tmp_path,
        {
            "app/__init__.py": "",
            "app/events.py": (
                "class BaseEvent:\n    pass\n"
                "class SessionInfoChanged(BaseEvent):\n    pass\n"
            ),
            "app/backend.py": (
                "from metaclass_registry.mro_dispatch import MroDispatch, handles\n"
                "from app.events import BaseEvent, SessionInfoChanged\n"
                "class NativeSession(MroDispatch):\n"
                "    async def apply_native_event(self, event):\n"
                "        return await self.dispatch(event)\n"
                "    @handles(SessionInfoChanged)\n"
                "    async def observe(self, event: SessionInfoChanged) -> None:\n"
                "        return None\n"
                "    @handles(SessionInfoChanged)\n"
                "    async def replace_same(self, event: SessionInfoChanged) -> SessionInfoChanged | None:\n"
                "        return event\n"
                "    @handles(SessionInfoChanged)\n"
                "    async def replace_base(self, event: SessionInfoChanged) -> BaseEvent | None:\n"
                "        return event\n"
                "    @handles(SessionInfoChanged)\n"
                "    async def discard(self, event: SessionInfoChanged) -> object:\n"
                "        return self.DISCARD\n"
                "class DirectGateTable(MroDispatch):\n"
                "    @handles(SessionInfoChanged)\n"
                "    def should_allow(self, event: SessionInfoChanged) -> bool:\n"
                "        return True\n"
                "def check_gate(event: SessionInfoChanged) -> bool:\n"
                "    return DirectGateTable.handler_for(type(event))(DirectGateTable(), event)\n"
            ),
        },
    )
    assert findings == []


def test_mro_dispatch_flags_unannotated_literal_return_and_external_dispatch_caller_90950(
    tmp_path: Path,
) -> None:
    findings = _detect_mro_dispatch(
        tmp_path,
        {
            "app/__init__.py": "",
            "app/events.py": "class SessionInfoChanged:\n    pass\n",
            "app/consumer.py": (
                "from metaclass_registry.mro_dispatch import MroDispatch, handles\n"
                "from app.events import SessionInfoChanged\n"
                "class ExternalConsumer(MroDispatch):\n"
                "    @handles(SessionInfoChanged)\n"
                "    async def handle(self, event):\n"
                "        return True\n"
                "async def run(consumer: ExternalConsumer, event: SessionInfoChanged) -> None:\n"
                "    await consumer.dispatch(event)\n"
            ),
        },
    )
    assert len(findings) == 1
    assert "ExternalConsumer.handle" in findings[0].summary
