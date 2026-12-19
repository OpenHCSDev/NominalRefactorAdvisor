"""Regression tests for lazy compact-scope loading in FakeStandInDetector."""

from __future__ import annotations

import ast
from pathlib import Path

from nominal_refactor_advisor.ast_tools import ParsedModule, ParsedModuleSet
from nominal_refactor_advisor.class_index import CompactClassFamilyIndex
from nominal_refactor_advisor.detectors._base import CompactProjectionGroups, DetectorConfig
from nominal_refactor_advisor.detectors._test_fake_stand_ins import (
    FakeStandInDetector,
    FakeStandInModuleSite,
    FakeStandInProjectionFamily,
    SiblingTestModules,
    _ProductionScope,
    _TestModuleFakeFlow,
)


def _parsed(path: Path, module_name: str, source: str) -> ParsedModule:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source, encoding="utf-8")
    return ParsedModule(
        path=path,
        module_name=module_name,
        source=source,
        module=ast.parse(source),
    )


def test_compact_scope_matches_eager_and_skips_unreferenced_production_modules(
    tmp_path: Path,
) -> None:
    """Compact path matches eager candidates without parsing unreferenced production files."""
    prod_used = _parsed(
        tmp_path / "pkg" / "service.py",
        "pkg.service",
        (
            "class Client:\n"
            "    def fetch(self) -> int:\n"
            "        return 1\n\n"
            "def run(client: Client) -> int:\n"
            "    return client.fetch()\n"
        ),
    )
    prod_unused = _parsed(
        tmp_path / "pkg" / "unused.py",
        "pkg.unused",
        (
            "class Unrelated:\n"
            "    def ping(self) -> str:\n"
            "        return 'ok'\n"
        ),
    )
    test_mod = _parsed(
        tmp_path / "tests" / "test_service.py",
        "tests.test_service",
        (
            "from types import SimpleNamespace\n"
            "from pkg.service import run\n\n"
            "def test_run_uses_fake() -> None:\n"
            "    fake = SimpleNamespace(fetch=lambda: 2)\n"
            "    assert run(fake) == 2\n"
        ),
    )
    module_set = ParsedModuleSet((prod_used, prod_unused, test_mod))

    eager_scope = _ProductionScope.of(module_set)
    eager_candidates = sorted(
        (
            candidate
            for module in module_set
            if SiblingTestModules.repository_test(module)
            for candidate in _TestModuleFakeFlow(module, eager_scope).candidates()
        ),
        key=lambda item: (item.file_path, item.line, item.fake),
    )
    assert len(eager_candidates) == 1

    detector = FakeStandInDetector()
    groups: CompactProjectionGroups = {
        family: tuple(item for mod in module_set for item in family.collect(mod))
        for family in detector.module_projection_families
    }
    class_index = CompactClassFamilyIndex.from_projection_groups(groups)

    compact_candidates = list(
        detector._candidates_from_compact_projection_groups_context(
            groups, class_index, DetectorConfig()
        )
    )
    assert compact_candidates == eager_candidates

    # Verify _ProductionScope.from_compact_index loads modules lazily on demand
    # and never parses unreferenced production modules.
    all_sites = tuple(
        site
        for mod in FakeStandInProjectionFamily.modules_in(groups)
        for site in mod.sites
    )
    assert isinstance(all_sites[0], FakeStandInModuleSite)
    scope, loader = _ProductionScope.from_compact_index(
        class_index,
        all_sites,
        {},
    )
    try:
        assert "pkg.unused" in scope.modules_by_name
        assert "pkg.unused" not in loader._loaded
        loaded_test = loader["tests.test_service"]
        _ = list(_TestModuleFakeFlow(loaded_test, scope).candidates())
        assert "pkg.unused" not in loader._loaded
    finally:
        loader.release_all()
        assert all(
            module.__dict__.get("_cached_module") is None
            for module in loader._loaded.values()
        )
