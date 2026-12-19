"""Regression tests for Lane B Slice 1 detector wall-time optimizations."""

from __future__ import annotations

import gc
from pathlib import Path
from unittest import mock

from nominal_refactor_advisor.ast_tools import (
    ScanCache,
    parse_python_module_roots,
)
from nominal_refactor_advisor.class_index import CompactClassFamilyIndex
from nominal_refactor_advisor.detectors._base import (
    DetectorConfig,
    FocusedCompactScopeContext,
)
from nominal_refactor_advisor.detectors._deferred_callback_key_collision import (
    ConstantKeyDeferredCallbackOverwriteDetector,
    DeferredCallbackKeyCollisionModuleFamily,
)
from nominal_refactor_advisor.detectors._family_member_flattened_to_builtin import (
    FamilyMemberFlattenedToBuiltinDetector,
    FlatteningProjectionFamily,
)
from nominal_refactor_advisor.resident_store import ResidentRepoStore


def test_deferred_callback_family_caches_across_runs_without_rehydrating_asts(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    cache_dir = tmp_path / "ast-cache"

    (repo / "bus.py").write_text(
        """
from typing import Callable

class Bus:
    def __init__(self) -> None:
        self._pending: dict[str, Callable[[object], None]] = {}

    def on_ready(self, key: str, callback: Callable[[object], None]) -> None:
        self._pending[key] = callback

    def flush(self, target: object) -> None:
        for callback in list(self._pending.values()):
            callback(target)
""",
        encoding="utf-8",
    )
    (repo / "caller_a.py").write_text(
        """
class CallerA:
    def run(self, bus: object) -> None:
        self.on_ready("sync", lambda target: target.a())
""",
        encoding="utf-8",
    )
    (repo / "caller_b.py").write_text(
        """
class CallerB:
    def run(self, bus: object) -> None:
        self.on_ready("sync", lambda target: target.b())
""",
        encoding="utf-8",
    )

    with ScanCache.isolated_scope():
        modules_first = parse_python_module_roots((repo,), cache_dir=cache_dir)
        findings_first = ConstantKeyDeferredCallbackOverwriteDetector().detect(
            modules_first,
            DetectorConfig(),
        )
        assert len(findings_first) == 1

    with ScanCache.isolated_scope():
        modules_second = parse_python_module_roots((repo,), cache_dir=cache_dir)
        for mod in modules_second.modules:
            mod.release_transient_ast_caches()
            assert "module" not in mod.__dict__

        with mock.patch.object(
            DeferredCallbackKeyCollisionModuleFamily,
            "collect",
            side_effect=AssertionError("expected SQLite family cache hit"),
        ):
            findings_second = ConstantKeyDeferredCallbackOverwriteDetector().detect(
                modules_second,
                DetectorConfig(),
            )

        assert len(findings_second) == 1
        assert findings_second[0].title == findings_first[0].title
        for mod in modules_second.modules:
            assert "module" not in mod.__dict__


def test_trim_post_job_run_gc_false_skips_gc_collect() -> None:
    gc_calls: list[tuple[object, ...]] = []

    def _record_gc(*args: object) -> int:
        gc_calls.append(args)
        return 0

    with (
        mock.patch.object(ResidentRepoStore, "_clear_heavy_caches", return_value=1),
        mock.patch.object(gc, "collect", side_effect=_record_gc),
    ):
        assert ResidentRepoStore.trim_post_job(run_gc=False) == 1
        assert gc_calls == []

        assert ResidentRepoStore.trim_post_job(run_gc=True) == 1
        assert gc_calls == [()]


def test_compact_class_family_index_remember_for_modules_reuses_across_isolated_scope(
    tmp_path: Path,
) -> None:
    (tmp_path / "models.py").write_text(
        "class Base:\n    pass\n\nclass Child(Base):\n    pass\n",
        encoding="utf-8",
    )
    modules = parse_python_module_roots((tmp_path,))

    with ScanCache.isolated_scope():
        built = CompactClassFamilyIndex.from_modules(modules.modules)

    with ScanCache.isolated_scope():
        CompactClassFamilyIndex.remember_for_modules(modules.modules, built)
        reused = CompactClassFamilyIndex.from_modules(modules.modules)
        assert reused is built


def test_family_member_flattened_to_builtin_narrowing_matches_indented_and_inline_class_attrs(
    tmp_path: Path,
) -> None:
    (tmp_path / "target.py").write_text(
        """
class Base:
    pass

class Child(Base):
    pass

def coerce(obj: object) -> str:
    return str(obj.widget_id)
""",
        encoding="utf-8",
    )
    (tmp_path / "indented_decl.py").write_text(
        """
class IndentedHolder:
    widget_id: int = 1
""",
        encoding="utf-8",
    )
    (tmp_path / "inline_decl.py").write_text(
        "class InlineHolder: widget_id: int = 2\n",
        encoding="utf-8",
    )
    (tmp_path / "unrelated.py").write_text(
        "def helper() -> int:\n    return 42\n",
        encoding="utf-8",
    )

    modules = parse_python_module_roots((tmp_path,))
    with ScanCache.isolated_scope():
        class_index = CompactClassFamilyIndex.from_modules(modules.modules)
        target_mod = next(m for m in modules.modules if m.module_name == "target")
        target_items = tuple(FlatteningProjectionFamily.collect(target_mod))
        scope_context = FocusedCompactScopeContext(
            class_index=class_index,
            class_projections=(),
            target_module_names=frozenset({"target"}),
            target_file_paths=frozenset({str(target_mod.path)}),
            sources_by_mod={m.module_name: m.source for m in modules.modules},
            file_path_by_mod={m.module_name: str(m.path) for m in modules.modules},
            target_items_by_family={FlatteningProjectionFamily: target_items},
            config=DetectorConfig(),
            roots=(tmp_path,),
        )
        narrowed = FamilyMemberFlattenedToBuiltinDetector.focused_context_modules_by_family(
            scope_context
        )

    assert narrowed is not None
    selected = narrowed[FlatteningProjectionFamily]
    assert selected is not None
    assert "target" in selected
    assert "indented_decl" in selected
    assert "inline_decl" in selected
    assert "unrelated" not in selected
