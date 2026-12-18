from __future__ import annotations

from pathlib import Path

from nominal_refactor_advisor.codemod import (
    CodemodSourceSnapshot,
    PatchTargetOperation,
    RefactorRecipe,
    RenameFunctionParameterOperation,
    SourceRewriteTarget,
    SourceTextReplacement,
)


def _write_closed_world_repo(tmp_path: Path, consumer_source: str) -> tuple[CodemodSourceSnapshot, str]:
    (tmp_path / "pyproject.toml").write_text(
        "[tool.nominal-refactor-advisor]\nclosed-world = true\n"
    )
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    files = {
        str(pkg / "__init__.py"): "",
        str(pkg / "matcher.py"): (
            "def compatible_source_candidates(x: str) -> list[str]:\n"
            "    return [x]\n"
        ),
        str(pkg / "image_set.py"): (
            "from pkg.matcher import compatible_source_candidates\n"
            "\n"
            "class SourceBindingMatchedImageSet:\n"
            "    def _expand_single_alias(self, compatible_source_candidates: list[str]) -> list[str]:\n"
            "        return list(compatible_source_candidates)\n"
            "\n"
            "    def members_for_binding(self, name: str) -> list[str]:\n"
            "        cands = compatible_source_candidates(name)\n"
            "        return self._expand_single_alias(compatible_source_candidates=cands)\n"
        ),
        str(pkg / "consumer.py"): consumer_source,
    }
    for fp, content in files.items():
        Path(fp).write_text(content)
    return CodemodSourceSnapshot.from_source_mapping(files), str(pkg / "image_set.py")


def test_rename_function_parameter_shadowed_imported_name_and_unrelated_consumer_86908(
    tmp_path: Path,
) -> None:
    snap, img_path = _write_closed_world_repo(
        tmp_path,
        "from pkg.image_set import SourceBindingMatchedImageSet\n"
        "\n"
        "def run(cap: object, s: SourceBindingMatchedImageSet) -> object:\n"
        "    _ = s.members_for_binding('a')\n"
        "    return cap.execute()\n",
    )
    rec = RefactorRecipe(
        recipe_id="rename-shadowed-86908",
        operations=(
            RenameFunctionParameterOperation(
                target=SourceRewriteTarget(
                    file_path=img_path,
                    qualname="SourceBindingMatchedImageSet._expand_single_alias",
                ),
                parameter_name="compatible_source_candidates",
                new_name="matched_candidates",
            ),
        ),
    )
    sim = rec.simulate(snap)
    assert sim.preflight_report.reports == ()
    rewritten = sim.simulation.rewritten_source(img_path)
    assert "def _expand_single_alias(self, matched_candidates: list[str]) -> list[str]:" in rewritten
    assert "return list(matched_candidates)" in rewritten
    assert "return self._expand_single_alias(matched_candidates=cands)" in rewritten
    assert "cands = compatible_source_candidates(name)" in rewritten


def test_patch_target_signature_change_ignores_unrelated_object_consumer_call_86949(
    tmp_path: Path,
) -> None:
    snap, img_path = _write_closed_world_repo(
        tmp_path,
        "from pkg.image_set import SourceBindingMatchedImageSet\n"
        "\n"
        "def run(cap: object, s: SourceBindingMatchedImageSet) -> object:\n"
        "    _ = s.members_for_binding('a')\n"
        "    return cap.execute()\n",
    )
    rec = RefactorRecipe(
        recipe_id="patch-target-86949",
        operations=(
            PatchTargetOperation(
                target=SourceRewriteTarget(
                    file_path=img_path,
                    qualname="SourceBindingMatchedImageSet._expand_single_alias",
                ),
                replacements=(
                    SourceTextReplacement(
                        old_source=(
                            "def _expand_single_alias(self, compatible_source_candidates: list[str]) -> list[str]:\n"
                            "        return list(compatible_source_candidates)"
                        ),
                        new_source=(
                            "def _expand_single_alias(self, matched_candidates: list[str]) -> list[str]:\n"
                            "        return list(matched_candidates)"
                        ),
                    ),
                ),
            ),
            PatchTargetOperation(
                target=SourceRewriteTarget(
                    file_path=img_path,
                    qualname="SourceBindingMatchedImageSet.members_for_binding",
                ),
                replacements=(
                    SourceTextReplacement(
                        old_source="compatible_source_candidates=cands",
                        new_source="matched_candidates=cands",
                    ),
                ),
            ),
        ),
    )
    sim = rec.simulate(snap)
    assert sim.preflight_report.reports == ()


def test_patch_target_still_blocks_when_changed_method_escapes_as_value_86949(
    tmp_path: Path,
) -> None:
    snap, img_path = _write_closed_world_repo(
        tmp_path,
        "from pkg.image_set import SourceBindingMatchedImageSet\n"
        "\n"
        "def run(cap: object, s: SourceBindingMatchedImageSet) -> object:\n"
        "    escaped = s._expand_single_alias\n"
        "    return cap.execute(escaped)\n",
    )
    rec = RefactorRecipe(
        recipe_id="patch-target-escape-86949",
        operations=(
            PatchTargetOperation(
                target=SourceRewriteTarget(
                    file_path=img_path,
                    qualname="SourceBindingMatchedImageSet._expand_single_alias",
                ),
                replacements=(
                    SourceTextReplacement(
                        old_source=(
                            "def _expand_single_alias(self, compatible_source_candidates: list[str]) -> list[str]:\n"
                            "        return list(compatible_source_candidates)"
                        ),
                        new_source=(
                            "def _expand_single_alias(self, matched_candidates: list[str]) -> list[str]:\n"
                            "        return list(matched_candidates)"
                        ),
                    ),
                ),
            ),
            PatchTargetOperation(
                target=SourceRewriteTarget(
                    file_path=img_path,
                    qualname="SourceBindingMatchedImageSet.members_for_binding",
                ),
                replacements=(
                    SourceTextReplacement(
                        old_source="compatible_source_candidates=cands",
                        new_source="matched_candidates=cands",
                    ),
                ),
            ),
        ),
    )
    sim = rec.simulate(snap)
    assert sim.preflight_report.reports
    assert any(r.operation == "ComposedCallBindings" for r in sim.preflight_report.reports)
