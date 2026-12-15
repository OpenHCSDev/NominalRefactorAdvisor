"""Regression and parity tests for Cut 4 high-leverage latency optimizations."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import cast

from mypy.build import BuildManager
from mypy.options import Options
from mypy.plugin import ChainedPlugin, Plugin

from nominal_refactor_advisor.ast_tools import ParsedModule, ParsedModuleSet
from nominal_refactor_advisor.codemod_runtime import (
    CodemodSourceSnapshot,
    CurrentSnapshotRecipeBatchEvaluation,
    FindingRecipeSetSimulation,
    codemod_plan_from_findings,
)
from nominal_refactor_advisor.refactors.class_attribute_reads import (
    ClassAttributeReaders,
    _ModulePrivateNameRefs,
)
from nominal_refactor_advisor.refactors.repeated_module_expression import (
    _top_level_imported_module_names,
)
from nominal_refactor_advisor.analysis import analyze_paths
from nominal_refactor_advisor.type_checker_session import (
    _deserialized_builtins_plugins,
    _finalize_deserialized_builtins_repair,
)


def test_top_level_imported_module_names_single_vs_rebound() -> None:
    source = (
        "import os\n"
        "import sys as system\n"
        "import math\n"
        "math = None\n"
    )
    module = ast.parse(source)
    assert _top_level_imported_module_names(module) == frozenset({"os", "system"})


def test_module_private_name_refs_fact_and_private_function_check() -> None:
    def_src = (
        "def _only_local() -> int:\n"
        "    return 1\n"
        "def _imported_elsewhere() -> int:\n"
        "    return 2\n"
        "def _attr_read_elsewhere() -> int:\n"
        "    return 3\n"
    )
    user_src = (
        "from pkg.defs import _imported_elsewhere\n"
        "import pkg.defs as defs\n"
        "VALUE = defs._attr_read_elsewhere()\n"
    )
    star_src = "from pkg.other import *\n"

    defs_mod = ParsedModule(Path("pkg/defs.py"), "pkg.defs", ast.parse(def_src), def_src)
    user_mod = ParsedModule(Path("pkg/user.py"), "pkg.user", ast.parse(user_src), user_src)
    star_mod = ParsedModule(Path("pkg/star.py"), "pkg.star", ast.parse(star_src), star_src)

    user_refs = user_mod.fact(_ModulePrivateNameRefs)
    assert "_imported_elsewhere" in user_refs.private_names
    assert "_attr_read_elsewhere" in user_refs.private_names
    assert user_refs.star_import_modules == frozenset()

    star_refs = star_mod.fact(_ModulePrivateNameRefs)
    assert star_refs.star_import_modules == frozenset({"pkg.other"})

    snapshot = CodemodSourceSnapshot.from_modules(
        ParsedModuleSet((defs_mod, user_mod, star_mod)),
        findings=(),
    )
    readers = ClassAttributeReaders(snapshot=snapshot)
    assert readers._is_module_private_function(defs_mod, "_only_local") is True
    assert readers._is_module_private_function(defs_mod, "_imported_elsewhere") is False
    assert readers._is_module_private_function(defs_mod, "_attr_read_elsewhere") is False


def test_finalize_deserialized_builtins_repair_detaches_temporary_plugin() -> None:
    options = Options()
    repair_plugins = _deserialized_builtins_plugins(options)
    assert len(repair_plugins) == 1
    keep_plugin = Plugin(options)
    chained = ChainedPlugin(options, [*repair_plugins, keep_plugin])

    class _ManagerStub:
        modules: dict[str, object] = {}
        plugin = chained

    _finalize_deserialized_builtins_repair(cast(BuildManager, _ManagerStub()))
    assert chained._plugins == [keep_plugin]


def test_parallel_candidate_simulations_match_serial(tmp_path: Path) -> None:
    sample = tmp_path / "sample.py"
    lines: list[str] = []
    for k in range(5):
        lit = f"('a{k}', 'b{k}', 'c{k}', 'd{k}')"
        lines.append(f"def fn_{k}_a(x: str) -> bool:\n    return x in {lit}\n")
        lines.append(f"def fn_{k}_b(x: str) -> bool:\n    return x in {lit}\n")
        lines.append(f"def fn_{k}_c(x: str) -> bool:\n    return x in {lit}\n")
    sample.write_text("\n".join(lines), encoding="utf-8")

    source = sample.read_text(encoding="utf-8")
    findings = analyze_paths((sample,))
    sample_mod = ParsedModule(sample, "sample", ast.parse(source), source)
    snapshot = CodemodSourceSnapshot.from_modules(ParsedModuleSet((sample_mod,)), findings)

    parallel_calls: list[int] = []
    orig_par = CurrentSnapshotRecipeBatchEvaluation._simulate_candidates_parallel

    def _spy_par(
        self: CurrentSnapshotRecipeBatchEvaluation,
        worker_count: int,
    ) -> tuple[FindingRecipeSetSimulation, ...]:
        parallel_calls.append(worker_count)
        return orig_par(self, worker_count)

    CurrentSnapshotRecipeBatchEvaluation._simulate_candidates_parallel = _spy_par  # type: ignore[method-assign]
    try:
        parallel_plan = codemod_plan_from_findings(
            findings,
            selector_context=snapshot,
        )
    finally:
        CurrentSnapshotRecipeBatchEvaluation._simulate_candidates_parallel = orig_par  # type: ignore[method-assign]

    assert parallel_calls, "expected parallel candidate simulation path to execute"

    def _serial_only(
        self: CurrentSnapshotRecipeBatchEvaluation,
        worker_count: int,
    ) -> tuple[FindingRecipeSetSimulation, ...]:
        del worker_count
        return tuple(
            self.simulate_recipe_set((idx,)) for idx in range(len(self.candidates))
        )

    CurrentSnapshotRecipeBatchEvaluation._simulate_candidates_parallel = _serial_only  # type: ignore[method-assign]
    try:
        serial_plan = codemod_plan_from_findings(
            findings,
            selector_context=snapshot,
        )
    finally:
        CurrentSnapshotRecipeBatchEvaluation._simulate_candidates_parallel = orig_par  # type: ignore[method-assign]

    assert parallel_plan.document == serial_plan.document
    assert parallel_plan.expected_removed_finding_ids == serial_plan.expected_removed_finding_ids
    assert parallel_plan.report == serial_plan.report
