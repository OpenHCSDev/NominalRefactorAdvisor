from __future__ import annotations

from pathlib import Path

from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot, RefactorRecipe
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.declared_root import DeclaredRoot
from nominal_refactor_advisor.detectors._restated_facts import DeadModuleDetector
from nominal_refactor_advisor.diff_base import (
    NewTopLevelImportCycle,
    _import_only_changed_files,
    _package_init_cycle_layering_advice,
)
from nominal_refactor_advisor.models import (
    FindingMetrics,
    PatternId,
    RefactorFinding,
    SourceLocation,
)
from nominal_refactor_advisor.refactors.compose_bases import ComposeBasesOperation
from nominal_refactor_advisor.refactors.extract_mixin import ExtractMixinOperation
from nominal_refactor_advisor.source_identity import _IGNORED_PYTHON_TREE_DIRS


def _snapshot_from_dir(root: Path) -> CodemodSourceSnapshot:
    return CodemodSourceSnapshot.from_source_mapping(
        {str(path): path.read_text(encoding="utf-8") for path in sorted(root.rglob("*.py"))}
    )


def test_unsloth_compiled_cache_is_ignored() -> None:
    assert "unsloth_compiled_cache" in _IGNORED_PYTHON_TREE_DIRS


def test_dead_module_diff_delta_key_tracks_git_mv_without_symbol() -> None:
    # After rename normalization, base keeps the old dotted symbol while file_path maps to the new path.
    old_renamed_path = RefactorFinding(
        detector_id="dead_module",
        pattern_id=PatternId.DEAD_MODULE,
        title="dead",
        summary="dead",
        why="dead",
        capability_gap="dead",
        relation_context="dead",
        evidence=(SourceLocation(file_path="pkg/new/mod.py", line=1, symbol="pkg.old.mod"),),
    )
    moved = RefactorFinding(
        detector_id="dead_module",
        pattern_id=PatternId.DEAD_MODULE,
        title="dead",
        summary="dead",
        why="dead",
        capability_gap="dead",
        relation_context="dead",
        evidence=(SourceLocation(file_path="pkg/new/mod.py", line=1, symbol="pkg.new.mod"),),
    )
    metrics = FindingMetrics()
    assert metrics.diff_delta_key(old_renamed_path) == metrics.diff_delta_key(moved)


def test_declared_root_public_modules_and_dead_module_prescription(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "demo"\n\n'
        '[tool.nominal-refactor-advisor]\n'
        'public-modules = ["demo.public_api", "demo.exports"]\n',
        encoding="utf-8",
    )
    sample = tmp_path / "demo" / "mod.py"
    sample.parent.mkdir(parents=True, exist_ok=True)
    sample.write_text("", encoding="utf-8")
    mods = DeclaredRoot.public_modules_for(sample)
    assert mods == frozenset({"demo.public_api", "demo.exports"})
    assert "public-modules" in DeadModuleDetector.restated.factoring
    assert "cycle-free package above its dependencies" in DeadModuleDetector.restated.factoring


def test_top_level_import_cycle_special_cases_package_init() -> None:
    cycle_text = (
        "arraypipe.payload -> arraypipe.payload.payload_relations -> "
        "arraypipe.artifacts.kinds -> arraypipe.payload"
    )
    advice = _package_init_cycle_layering_advice(cycle_text)
    assert advice is not None
    assert "arraypipe.payload.payload_relations" in advice
    assert "arraypipe.payload/__init__.py" in advice
    assert "arraypipe.artifacts" in advice

    cycle = NewTopLevelImportCycle(
        location=SourceLocation(
            file_path="arraypipe/payload/__init__.py", line=1, symbol="arraypipe.payload"
        ),
        importer="arraypipe.payload",
        cycle_text=cycle_text,
        cut_note="",
    )
    assert "arraypipe.payload/__init__.py" in cycle.summary

    plain_cycle = NewTopLevelImportCycle(
        location=SourceLocation(file_path="pkg/a.py", line=1, symbol="pkg.a"),
        importer="pkg.a",
        cycle_text="pkg.a -> pkg.b -> pkg.a",
        cut_note="",
    )
    assert "Cut the cycle by moving shared declarations" in plain_cycle.summary


def test_import_only_changed_files_detection(tmp_path: Path) -> None:
    f_import_only = tmp_path / "a.py"
    f_logic_edit = tmp_path / "b.py"
    f_import_only.write_text("from pkg.new import X\n\nVALUE = X\n", encoding="utf-8")
    f_logic_edit.write_text("from pkg.new import X\n\nVALUE = 2\n", encoding="utf-8")

    modules = _snapshot_from_dir(tmp_path).parsed_modules
    import_only = _import_only_changed_files(
        modules,
        repo_root=tmp_path,
        changed_lines_by_file={"a.py": frozenset({1}), "b.py": frozenset({1, 3})},
        whole_files=frozenset(),
    )
    assert import_only == frozenset({"a.py"})


def test_compose_bases_allows_passthrough_init_subclass(tmp_path: Path) -> None:
    pkg = tmp_path / "demo"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    bases_path = pkg / "bases.py"
    bases_path.write_text(
        "class HookBase:\n"
        "    def __init_subclass__(cls, **kwargs: object) -> None:\n"
        "        super().__init_subclass__(**kwargs)\n"
        "\n"
        "class MixinA(HookBase):\n"
        "    a: int = 1\n"
        "\n"
        "class MixinB:\n"
        "    b: int = 2\n"
        "\n"
        "class LeafOne(MixinA, MixinB):\n"
        "    x: int = 1\n"
        "\n"
        "class LeafTwo(MixinA, MixinB):\n"
        "    y: int = 2\n",
        encoding="utf-8",
    )
    snapshot = _snapshot_from_dir(tmp_path)
    sources = (
        SourceRewriteTarget.for_symbol(str(bases_path), "LeafOne"),
        SourceRewriteTarget.for_symbol(str(bases_path), "LeafTwo"),
    )
    op = ComposeBasesOperation(
        target=sources[0],
        sources=sources,
        bases=("demo.bases.MixinA", "demo.bases.MixinB"),
        composite_name="CombinedAB",
        docstring="Combined base.",
        home_module="demo.bases",
    )
    sim = RefactorRecipe(recipe_id="compose-hook").with_operation(op).simulate(snapshot)
    sim.preflight_report.require_clean()


def test_extract_mixin_proves_dataclass_field_value_hand_on(tmp_path: Path) -> None:
    pkg = tmp_path / "demo"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    models_path = pkg / "models.py"
    models_path.write_text(
        "from dataclasses import dataclass\n"
        "\n"
        "@dataclass(frozen=True)\n"
        "class Ref:\n"
        "    target: type\n"
        "\n"
        "    def matches(self, other: type) -> bool:\n"
        "        return self.target is other\n"
        "\n"
        "@dataclass(frozen=True)\n"
        "class Alpha:\n"
        "    shared_a: int\n"
        "    shared_b: str\n"
        "    only_alpha: int\n"
        "\n"
        "@dataclass(frozen=True)\n"
        "class Beta:\n"
        "    shared_a: int\n"
        "    shared_b: str\n"
        "    only_beta: str\n"
        "\n"
        "REF_ALPHA = Ref(target=Alpha)\n"
        "REF_BETA = Ref(target=Beta)\n",
        encoding="utf-8",
    )
    snapshot = _snapshot_from_dir(tmp_path)
    sources = (
        SourceRewriteTarget.for_symbol(str(models_path), "Alpha"),
        SourceRewriteTarget.for_symbol(str(models_path), "Beta"),
    )
    op = ExtractMixinOperation.from_sources(
        sources=sources,
        member_names=("shared_a", "shared_b"),
        mixin_name="SharedFields",
        docstring="Own shared_a and shared_b.",
    )
    sim = RefactorRecipe(recipe_id="extract-ref").with_operation(op).simulate(snapshot)
    sim.preflight_report.require_clean()
