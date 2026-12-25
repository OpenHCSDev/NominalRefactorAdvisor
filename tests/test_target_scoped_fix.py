from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pytest

from nominal_refactor_advisor import cli
from nominal_refactor_advisor.cli import parse_python_module_roots, run_fix_argv
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.source_index import SourceIndexBuildAuthority


def _run_fix_in_process(
    monkeypatch: pytest.MonkeyPatch,
    argv: tuple[str, ...],
) -> int:
    def _direct_main(invocation: cli.CliArguments) -> int:
        with cli.ScanCache.scope(), invocation.installed_module_cache():
            return cli._scan_main(
                invocation,
                invocation.selected_command_type,
                invocation.execution_mode,
            )

    monkeypatch.setattr(cli, "_main_without_deadline", _direct_main)
    return run_fix_argv(argv)


def _write_local_fix_repo(tmp_path: Path) -> tuple[Path, int]:
    target = tmp_path / "target_mod.py"
    target.write_text(
        "def parse_count(raw: str) -> int:\n"
        "    try:\n"
        "        return int(raw)\n"
        "    except Exception:\n"
        "        return 0\n",
        encoding="utf-8",
    )
    sibling = tmp_path / "sibling_mod.py"
    sibling.write_text(
        "def helper(value: int) -> int:\n"
        "    return value + 1\n",
        encoding="utf-8",
    )
    return target, 4


def test_local_fix_anchor_skips_global_scan_and_plans(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target, line = _write_local_fix_repo(tmp_path)

    def _forbid_full(self: cli.ColdScanAnalysis) -> cli.ScanAnalysisOutcome:
        raise AssertionError("global full scan must not run for local fix anchor")

    def _forbid_plans(*args: object, **kwargs: object) -> object:
        raise AssertionError("build_refactor_plans must not run for nra fix")

    monkeypatch.setattr(cli.ColdScanAnalysis, "full", _forbid_full)
    monkeypatch.setattr(cli, "build_refactor_plans", _forbid_plans)

    rc = _run_fix_in_process(monkeypatch, (f"{target}:{line}", "--json"))
    assert rc in (0, 1)


def test_local_detector_miss_skips_global_scan_and_snapshot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target, _line = _write_local_fix_repo(tmp_path)

    def _forbid_full(self: cli.ColdScanAnalysis) -> cli.ScanAnalysisOutcome:
        raise AssertionError("global full scan must not run for local-only --detector")

    def _forbid_snapshot(*args: object, **kwargs: object) -> CodemodSourceSnapshot:
        raise AssertionError("CodemodSourceSnapshot must not be built on 0-finding exit")

    monkeypatch.setattr(cli.ColdScanAnalysis, "full", _forbid_full)
    monkeypatch.setattr(
        CodemodSourceSnapshot, "from_modules", classmethod(_forbid_snapshot)
    )

    rc = _run_fix_in_process(
        monkeypatch, (f"{target}:1", "--detector", "silent_exception_fallback")
    )
    assert rc == 1


def test_global_miss_does_not_build_plans_or_source_snapshot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target, _line = _write_local_fix_repo(tmp_path)

    def _forbid_plans(*args: object, **kwargs: object) -> object:
        raise AssertionError("build_refactor_plans must not run for nra fix")

    def _forbid_snapshot(*args: object, **kwargs: object) -> CodemodSourceSnapshot:
        raise AssertionError(
            "CodemodSourceSnapshot must not be built when anchor has no findings"
        )

    monkeypatch.setattr(cli, "build_refactor_plans", _forbid_plans)
    monkeypatch.setattr(
        CodemodSourceSnapshot, "from_modules", classmethod(_forbid_snapshot)
    )

    rc = _run_fix_in_process(monkeypatch, (f"{target}:1",))
    assert rc == 1


def test_fix_snapshot_receives_only_selected_target_findings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = tmp_path / "multi_mod.py"
    target.write_text(
        "def first_parse(raw: str) -> int:\n"
        "    try:\n"
        "        return int(raw)\n"
        "    except Exception:\n"
        "        return 0\n"
        "\n"
        "\n"
        "def second_parse(raw: str) -> int:\n"
        "    try:\n"
        "        return int(raw)\n"
        "    except Exception:\n"
        "        return 0\n",
        encoding="utf-8",
    )

    seen_finding_counts: list[int] = []
    original_from_modules = CodemodSourceSnapshot.from_modules

    def _recording_from_modules(
        modules: object,
        findings: Sequence[RefactorFinding],
    ) -> CodemodSourceSnapshot:
        seen_finding_counts.append(len(findings))
        return original_from_modules(modules, findings)  # type: ignore[arg-type]

    monkeypatch.setattr(
        CodemodSourceSnapshot,
        "from_modules",
        staticmethod(_recording_from_modules),
    )

    rc = _run_fix_in_process(monkeypatch, (f"{target}:4", "--json"))
    assert rc in (0, 1)
    assert seen_finding_counts == [1]


def test_bounded_wave_build_lazy_artifacts_matches_single_wave(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for idx in range(5):
        (tmp_path / f"mod_{idx}.py").write_text(
            f"class Worker{idx}:\n"
            f"    def run(self, value: int) -> int:\n"
            f"        return value + {idx}\n",
            encoding="utf-8",
        )
    modules = parse_python_module_roots((tmp_path,), use_parse_cache=False)

    monkeypatch.setattr(SourceIndexBuildAuthority, "_LAZY_ARTIFACT_WAVE_SIZE", 2)
    wave_artifacts = SourceIndexBuildAuthority(modules.modules, ()).build_lazy_artifacts()

    monkeypatch.setattr(SourceIndexBuildAuthority, "_LAZY_ARTIFACT_WAVE_SIZE", 128)
    full_artifacts = SourceIndexBuildAuthority(modules.modules, ()).build_lazy_artifacts()

    assert wave_artifacts.source_index.files == full_artifacts.source_index.files
    assert (
        wave_artifacts.source_index.ast_targets
        == full_artifacts.source_index.ast_targets
    )



def test_dynamic_class_factory_descent_and_non_target_prewarm_isolation(tmp_path: Path) -> None:
    from nominal_refactor_advisor.ast_tools import collect_family_items, parse_python_module_roots
    from nominal_refactor_advisor.detectors._base import DetectorConfig
    from nominal_refactor_advisor.detectors._semantic_descent import SemanticMirrorWithoutDescentDetector
    from nominal_refactor_advisor.semantic_descent import CompactSemanticModuleProjectionFamily

    (tmp_path / "base_mod.py").write_text(
        "class SidecarMixin:\n"
        "    default_filename = None\n"
        "    beside_suffix = ''\n"
        "    placed_filename = 'x'\n"
        "    in_directory = 'y'\n"
        "\n"
        "class BaseSidecar(SidecarMixin):\n"
        "    pass\n",
        encoding="utf-8",
    )
    (tmp_path / "child_mod.py").write_text(
        "from base_mod import BaseSidecar\n"
        "AnchorFile = declare_dataclass_member(\n"
        "    BaseSidecar, 'AnchorFile', __name__,\n"
        "    _bases=(BaseSidecar,),\n"
        "    default_filename='anchor.safetensors',\n"
        "    beside_suffix='anchor.safetensors',\n"
        "    placed_filename='anchor.safetensors',\n"
        "    in_directory='anchor.safetensors',\n"
        ")\n",
        encoding="utf-8",
    )
    (tmp_path / "unrelated_mirror.py").write_text(
        "MIRROR = ('default_filename', 'beside_suffix', 'placed_filename', 'in_directory')\n",
        encoding="utf-8",
    )
    (tmp_path / "touched_mod.py").write_text(
        "PAIR = ('alpha', 'beta')\n",
        encoding="utf-8",
    )
    modules = parse_python_module_roots((tmp_path,), use_parse_cache=False)
    for mod in modules:
        if mod.path.name == "unrelated_mirror.py":
            collect_family_items(mod, CompactSemanticModuleProjectionFamily)
    detector = SemanticMirrorWithoutDescentDetector()
    child_findings = detector.detect_focused_report_scope(
        modules, DetectorConfig(), lambda p: p.name == "child_mod.py"
    )
    assert child_findings == []
    touched_findings = detector.detect_focused_report_scope(
        modules, DetectorConfig(), lambda p: p.name == "touched_mod.py"
    )
    assert all(Path(loc.file_path).name != "unrelated_mirror.py" for f in touched_findings for loc in f.evidence)
