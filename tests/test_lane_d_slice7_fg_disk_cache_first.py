"""Regression tests for Lane D Slice 7: disk-cache-first FineGrainedTypeChecker seeding,
zero-ModuleNodeIndex MypyImportReach derivation, and batched focused family preload."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

from nominal_refactor_advisor.ast_tools import (
    CollectedFamilyCacheContext,
    ParsedModuleSet,
    PythonModulePathIdentity,
    SourceModule,
)
from nominal_refactor_advisor.detectors._restated_facts import (
    CompactModuleClassProjectionFamily,
    DetectorConfig,
    ForeignAbsenceProbeDetector,
    ModuleReferenceFamily,
)
from nominal_refactor_advisor.type_checker_session import (
    AskedFilesRequest,
    FineGrainedTypeChecker,
    MypyImportReach,
    SourceTexts,
    WholeScanBuild,
    _FineGrainedSessionDiskCache,
)


def _parsed_module(rel_path: str, module_name: str, source: str):
    return SourceModule.from_path_identity(
        PythonModulePathIdentity(Path(rel_path), module_name),
        source,
    ).parse()


def test_mypy_import_reach_extracts_chains_bare_loads_and_dotted_strings() -> None:
    source = (
        "import pkg.alpha\n"
        "import pkg.beta as b\n"
        "from pkg.gamma import delta as d\n"
        "from pkg.star import *\n"
        "\n"
        "x = pkg.alpha.sub.leaf\n"
        "y = b\n"
        "z = d.helper()\n"
        "ref = 'd.typed.Target'\n"
    )
    parsed = _parsed_module("pkg/mod.py", "pkg.mod", source)
    reach = MypyImportReach.derive(parsed)

    assert "pkg" in reach.modules
    assert "pkg.alpha" in reach.modules
    assert "pkg.alpha.sub" in reach.modules
    assert "pkg.alpha.sub.leaf" in reach.modules
    assert "pkg.beta" in reach.modules
    assert "pkg.gamma" in reach.modules
    assert "pkg.gamma.delta" in reach.modules
    assert "pkg.gamma.delta.helper" in reach.modules
    assert "pkg.gamma.delta.typed" in reach.modules
    assert "pkg.gamma.delta.typed.Target" in reach.modules
    assert "pkg.beta" in reach.packages
    assert "pkg.star" in reach.packages
    assert "pkg.gamma.delta" not in reach.packages


def test_fine_grained_seeded_skips_request_settled_on_disk_cache_hit(tmp_path: Path) -> None:
    file_a = tmp_path / "pkg" / "a.py"
    file_a.parent.mkdir(parents=True)
    file_a.write_text("x: int = 1\n", encoding="utf-8")
    mod = _parsed_module(str(file_a), "pkg.a", "x: int = 1\n")
    sources = SourceTexts((mod,))

    fake_manager = MagicMock()
    fake_manager.manager.graph = {}
    fake_compiler_sources = MagicMock()
    fake_options = FineGrainedTypeChecker.options()
    fake_tempdir = MagicMock()
    fake_exported_cache = MagicMock()

    settled_called = False

    def _fail_settled(*_args: object, **_kwargs: object) -> WholeScanBuild:
        nonlocal settled_called
        settled_called = True
        raise AssertionError("request.settled should not run on a warm disk-cache hit")

    with (
        patch.object(
            _FineGrainedSessionDiskCache,
            "load_or_seed",
            return_value=(
                fake_manager,
                fake_compiler_sources,
                fake_options,
                fake_tempdir,
                fake_exported_cache,
            ),
        ) as mock_load,
        patch.object(AskedFilesRequest, "settled", side_effect=_fail_settled),
    ):
        checker = FineGrainedTypeChecker.seeded(
            sources,
            AskedFilesRequest(frozenset({str(file_a)})),
        )

    assert not settled_called
    assert isinstance(checker, FineGrainedTypeChecker)
    assert isinstance(checker._build_scope, WholeScanBuild)
    mock_load.assert_called_once()
    assert mock_load.call_args.kwargs["allow_seed"] is False


def test_detect_focused_report_scope_preloads_global_families_in_batch(tmp_path: Path) -> None:
    file_a = tmp_path / "mod_a.py"
    source = (
        "class Box:\n"
        "    value: int | None = None\n"
        "\n"
        "def check(box: Box) -> int:\n"
        "    if box.value is not None:\n"
        "        return box.value\n"
        "    return 0\n"
    )
    file_a.write_text(source, encoding="utf-8")
    mod = _parsed_module(str(file_a), "mod_a", source)
    modules = ParsedModuleSet.of((mod,))

    detector = ForeignAbsenceProbeDetector()
    with (
        patch.object(
            CollectedFamilyCacheContext,
            "preload_families_batches",
            return_value=None,
        ) as mock_preload,
        patch(
            "nominal_refactor_advisor.detectors._restated_facts._probe_owner_context_from_modules",
            return_value=MagicMock(),
        ),
        patch.object(
            ForeignAbsenceProbeDetector,
            "_findings_from_compact_projection_groups_context",
            return_value=[],
        ),
    ):
        detector.detect_focused_report_scope(
            modules,
            DetectorConfig(),
            lambda path: path == file_a,
        )

    assert any(
        tuple(call.args[1])
        == (CompactModuleClassProjectionFamily, ModuleReferenceFamily)
        for call in mock_preload.call_args_list
    )
