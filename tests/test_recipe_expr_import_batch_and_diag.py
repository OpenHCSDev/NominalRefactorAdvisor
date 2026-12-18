from __future__ import annotations

import pytest

from nominal_refactor_advisor.codemod import (
    CodemodSourceSnapshot,
    PatchTargetOperation,
    RefactorRecipe,
    ReplaceExpressionPatternOperation,
    SourceRewriteTarget,
    SourceTextReplacement,
)


def test_six_expression_patterns_in_one_recipe_coalesce_and_prune_shared_imports() -> None:
    """86456: multiple ReplaceExpressionPatternOperations in one RefactorRecipe
    coalesce expression edits, add_import, and cross-op unused import pruning
    without physical edit conflicts or dangling imports."""

    src = """from pkg.old import OldEnum, OtherOld

def f(x):
    a = OldEnum.A
    b = OldEnum.B
    c = OldEnum.C
    d = OtherOld.D
    e = OtherOld.E
    g = OtherOld.F(x)
    return (a, b, c, d, e, g)
"""
    snap = CodemodSourceSnapshot.from_source_mapping(
        {
            "pkg/__init__.py": "",
            "pkg/old.py": (
                "class OldEnum:\n    A = 1\n    B = 2\n    C = 3\n"
                "class OtherOld:\n    D = 4\n    E = 5\n"
                "    @staticmethod\n    def F(x):\n        return x\n"
            ),
            "pkg/new.py": (
                "class NewCell:\n    A = 1\n    B = 2\n    C = 3\n    D = 4\n    E = 5\n"
                "    @staticmethod\n    def F(x):\n        return x\n"
            ),
            "pkg/runtime.py": src,
        }
    )
    recipe = RefactorRecipe(
        recipe_id="six-expr-batch",
        operations=(
            ReplaceExpressionPatternOperation(
                target=SourceRewriteTarget(file_path="pkg/runtime.py"),
                pattern_source="OldEnum.A",
                replacement_source="NewCell.A",
                add_import="from pkg.new import NewCell",
                prune_unused_imports=True,
            ),
            ReplaceExpressionPatternOperation(
                target=SourceRewriteTarget(file_path="pkg/runtime.py"),
                pattern_source="OldEnum.B",
                replacement_source="NewCell.B",
                add_import="from pkg.new import NewCell",
                prune_unused_imports=True,
            ),
            ReplaceExpressionPatternOperation(
                target=SourceRewriteTarget(file_path="pkg/runtime.py"),
                pattern_source="OldEnum.C",
                replacement_source="NewCell.C",
                add_import="from pkg.new import NewCell",
                prune_unused_imports=True,
            ),
            ReplaceExpressionPatternOperation(
                target=SourceRewriteTarget(file_path="pkg/runtime.py"),
                pattern_source="OtherOld.D",
                replacement_source="NewCell.D",
                add_import="from pkg.new import NewCell",
                prune_unused_imports=True,
            ),
            ReplaceExpressionPatternOperation(
                target=SourceRewriteTarget(file_path="pkg/runtime.py"),
                pattern_source="OtherOld.E",
                replacement_source="NewCell.E",
                add_import="from pkg.new import NewCell",
                prune_unused_imports=True,
            ),
            ReplaceExpressionPatternOperation(
                target=SourceRewriteTarget(file_path="pkg/runtime.py"),
                pattern_source="OtherOld.F($X)",
                replacement_source="NewCell.F($X)",
                add_import="from pkg.new import NewCell",
                prune_unused_imports=True,
            ),
        ),
    )
    sim = recipe.simulate(snap)
    updated = sim.simulation.rewrites[0].replacement_source
    assert "from pkg.old import" not in updated
    assert "from pkg.new import NewCell" in updated
    assert "OldEnum" not in updated
    assert "OtherOld" not in updated
    assert "NewCell.F(x)" in updated


def test_patch_target_diagnostic_includes_recipe_id_rationale_and_expected_excerpt() -> None:
    """86266 pt1: PatchTargetOperation mismatch diagnostic includes recipe_id,
    rationale, and bounded expected-text excerpt."""

    snap = CodemodSourceSnapshot.from_source_mapping(
        {
            "pkg/__init__.py": "",
            "pkg/mod.py": "def helper():\n    return 1\n",
        }
    )
    long_missing = "x = " + "a" * 160
    recipe = RefactorRecipe(
        recipe_id="stage-7-inspection-owner",
        operations=(
            PatchTargetOperation(
                target=SourceRewriteTarget(file_path="pkg/mod.py", qualname="helper"),
                replacements=(
                    SourceTextReplacement(
                        old_source=long_missing,
                        new_source="return 2",
                    ),
                ),
                rationale="retire stale import in helper",
            ),
        ),
    )
    with pytest.raises(ValueError) as exc_info:
        recipe.simulate(snap)
    msg = str(exc_info.value)
    assert "stage-7-inspection-owner" in msg
    assert "retire stale import in helper" in msg
    assert "x = aaaaa" in msg
    assert "..." in msg
    assert "found 0" in msg


def test_multiline_expression_replacement_preserves_caller_indentation() -> None:
    """86266 pt2: multiline replacement_source in ReplaceExpressionPatternOperation
    re-indents continuation lines to the matched expression's line indentation."""

    snap = CodemodSourceSnapshot.from_source_mapping(
        {
            "pkg/__init__.py": "",
            "pkg/mod.py": (
                "def old_call(a, b):\n"
                "    return (a, b)\n"
                "def new_call(*, first, second):\n"
                "    return (first, second)\n"
                "def build(a, b):\n"
                "    if True:\n"
                "        result = old_call(a, b)\n"
                "        return result\n"
            ),
        }
    )
    recipe = RefactorRecipe(
        recipe_id="multiline-expr",
        operations=(
            ReplaceExpressionPatternOperation(
                target=SourceRewriteTarget(file_path="pkg/mod.py"),
                pattern_source="old_call($A, $B)",
                replacement_source="new_call(\n    first=$A,\n    second=$B,\n)",
                prune_unused_imports=False,
            ),
        ),
    )
    sim = recipe.simulate(snap)
    updated = sim.simulation.rewrites[0].replacement_source
    expected = (
        "def build(a, b):\n"
        "    if True:\n"
        "        result = new_call(\n"
        "            first=a,\n"
        "            second=b,\n"
        "        )\n"
        "        return result\n"
    )
    assert updated == expected


def test_add_import_respects_bootstrap_and_prunes_dead_function_local_imports() -> None:
    """86040: add_import does not hoist project imports before a mandatory module
    bootstrap block, and prune_unused_imports removes dead function-local imports."""

    snap = CodemodSourceSnapshot.from_source_mapping(
        {
            "pkg/__init__.py": "",
            "pkg/boot.py": "def bootstrap_env():\n    pass\n",
            "pkg/legacy.py": (
                "class LegacyAuthority:\n"
                "    @staticmethod\n"
                "    def run(x):\n"
                "        return x\n"
                "class KeepHelper:\n"
                "    pass\n"
            ),
            "pkg/pipes.py": "def ArrayPipe(x):\n    return x\n",
            "pkg/core.py": "VALUE = 1\n",
            "pkg/entry.py": (
                '"""Entrypoint with mandatory bootstrap."""\n'
                "import os\n"
                "import sys\n"
                "\n"
                "from pkg.boot import bootstrap_env\n"
                "bootstrap_env()\n"
                "\n"
                "from pkg.core import VALUE\n"
                "\n"
                "def first(x):\n"
                "    from pkg.legacy import LegacyAuthority\n"
                "    return LegacyAuthority.run(x)\n"
                "\n"
                "def second(x):\n"
                "    from pkg.legacy import KeepHelper, LegacyAuthority\n"
                "    _ = KeepHelper\n"
                "    return LegacyAuthority.run(x)\n"
            ),
        }
    )
    recipe = RefactorRecipe(
        recipe_id="bootstrap-and-local-prune",
        operations=(
            ReplaceExpressionPatternOperation(
                target=SourceRewriteTarget(file_path="pkg/entry.py"),
                pattern_source="LegacyAuthority.run($X)",
                replacement_source="ArrayPipe($X)",
                add_import="from pkg.pipes import ArrayPipe",
                prune_unused_imports=True,
            ),
        ),
    )
    sim = recipe.simulate(snap)
    updated = sim.simulation.rewrites[0].replacement_source
    assert updated.index("bootstrap_env()") < updated.index("from pkg.pipes import ArrayPipe")
    assert "LegacyAuthority" not in updated
    assert "from pkg.legacy import KeepHelper" in updated
    assert "return ArrayPipe(x)" in updated
