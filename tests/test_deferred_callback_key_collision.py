"""Tests for ConstantKeyDeferredCallbackOverwriteDetector (IDEN-6 / #82512, #82559)."""

from __future__ import annotations

from pathlib import Path

import ast
from nominal_refactor_advisor.ast_tools import ParsedModule, ParsedModuleSet
from nominal_refactor_advisor.detectors._base import DetectorConfig
from nominal_refactor_advisor.detectors._deferred_callback_key_collision import (
    ConstantKeyDeferredCallbackOverwriteDetector,
)
from nominal_refactor_advisor.patterns import PatternId


def _run_detector(tmp_path: Path, files: dict[str, str]):
    modules = []
    for name, src in files.items():
        file_path = tmp_path / name
        file_path.write_text(src, encoding="utf-8")
        modules.append(ParsedModule(path=file_path, module_name=file_path.stem, source=src, module=ast.parse(src, filename=str(file_path))))
    detector = ConstantKeyDeferredCallbackOverwriteDetector()
    return detector.detect(ParsedModuleSet.of(modules), DetectorConfig())


def test_flags_repeated_constant_key_deferred_callback_and_ignores_single_site_snapshots(
    tmp_path: Path,
) -> None:
    """Toad #2649 (4e24dd76c~1) positive fixture: 'draft' written twice; 'access'/'queue' once."""
    findings = _run_detector(
        tmp_path,
        {
            "composer_pool.py": '''
class ComposerPoolMixin:
    def __init__(self) -> None:
        self._pending_composer_applies = {}

    def on_composer(self, kind: str, apply) -> None:
        self._pending_composer_applies[kind] = apply

    def flush_composer_applies(self, composer) -> None:
        queued = tuple(self._pending_composer_applies.values())
        self._pending_composer_applies.clear()
        for apply in queued:
            apply(composer)
''',
            "bus_submission.py": '''
class BusSubmissionMixin:
    def delivery_refused(self, draft) -> None:
        self.on_composer("draft", lambda composer: composer.restore(draft))

    def delivery_unknown(self, draft) -> None:
        self.on_composer("draft", lambda composer: composer.restore(draft))

    def apply_access(self, access) -> None:
        self.on_composer("access", lambda composer: self.apply_compose_access(composer, access))

    def sync_queue(self) -> None:
        self.on_composer("queue", lambda composer: composer.sync_queue())
''',
        },
    )

    assert len(findings) == 1
    finding = findings[0]
    assert finding.pattern_id == PatternId.CONSTANT_KEY_DEFERRED_CALLBACK_OVERWRITE
    assert "'draft'" in finding.summary
    assert "flush_composer_applies" in finding.summary
    assert "delivery_refused" in finding.summary
    assert "delivery_unknown" in finding.summary
    evidence_symbols = {loc.symbol for loc in finding.evidence}
    assert "BusSubmissionMixin.delivery_refused" in evidence_symbols
    assert "BusSubmissionMixin.delivery_unknown" in evidence_symbols
    assert "ComposerPoolMixin.flush_composer_applies" in evidence_symbols


def test_repaired_unique_token_control_has_zero_findings(tmp_path: Path) -> None:
    """Toad #2649 repaired control (4e24dd76c / c2e2c22dd): unique ComposerEdit() token -> 0 findings."""
    findings = _run_detector(
        tmp_path,
        {
            "composer_pool.py": '''
class ComposerEdit:
    pass


class ComposerPoolMixin:
    def __init__(self) -> None:
        self._pending_composer_applies = {}

    def on_composer(self, kind, apply) -> None:
        self._pending_composer_applies[kind] = apply

    def edit_composer(self, apply) -> None:
        self.on_composer(ComposerEdit(), apply)

    def flush_composer_applies(self, composer) -> None:
        queued = tuple(self._pending_composer_applies.values())
        self._pending_composer_applies.clear()
        for apply in queued:
            apply(composer)
''',
            "bus_submission.py": '''
class BusSubmissionMixin:
    def delivery_refused(self, draft) -> None:
        self.edit_composer(lambda composer: composer.restore(draft))

    def delivery_unknown(self, draft) -> None:
        self.edit_composer(lambda composer: composer.restore(draft))

    def apply_access(self, access) -> None:
        self.on_composer("access", lambda composer: self.apply_compose_access(composer, access))

    def sync_queue(self) -> None:
        self.on_composer("queue", lambda composer: composer.sync_queue())

    def sync_mentions(self) -> None:
        self.on_composer("mentions", lambda composer: composer.sync_mentions())
''',
        },
    )

    assert findings == []
