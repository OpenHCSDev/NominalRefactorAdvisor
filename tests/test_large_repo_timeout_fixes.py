from __future__ import annotations

import gc
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from nominal_refactor_advisor.ast_tools import parse_python_modules
from nominal_refactor_advisor.class_index import (
    CompactModuleClassHeader,
    _best_base_class_family_index,
    build_compact_class_family_index,
)
from nominal_refactor_advisor.detectors._base import DetectorConfig
from nominal_refactor_advisor.detectors._systemic import (
    RepeatedConcreteTypeCaseAnalysisDetector,
    _compact_concrete_type_case_function_facts,
    _compact_implicit_self_mixin_facts,
)
from nominal_refactor_advisor.source_index import (
    AstTargetDigestFamily,
    build_lazy_source_index_artifacts,
)


def test_build_lazy_source_index_skips_unfrozen_gc_on_warm_cache(tmp_path: Path) -> None:
    for i in range(130):
        (tmp_path / f"mod_{i}.py").write_text(
            f"def fn_{i}(x: int) -> int:\n    return x + {i}\n", encoding="utf-8"
        )
    modules = parse_python_modules(tmp_path)
    for module in modules.modules:
        module.family_batch(AstTargetDigestFamily)
    with patch.object(gc, "collect", wraps=gc.collect) as mock_gc:
        artifacts = build_lazy_source_index_artifacts(modules.modules, ())
    assert len(artifacts.source_index.files) == 130
    assert mock_gc.call_count == 0


def test_systemic_source_guards_skip_ast_parse_when_absent(tmp_path: Path) -> None:
    plain = tmp_path / "plain.py"
    plain.write_text("def add(a: int, b: int) -> int:\n    return a + b\n", encoding="utf-8")
    modules = parse_python_modules(tmp_path)
    mod = modules.modules[0]
    mod.release_transient_ast_caches()
    assert _compact_concrete_type_case_function_facts(mod) == ()
    assert _compact_implicit_self_mixin_facts(mod) == ()
    assert "module" not in mod.__dict__
    assert "syntax_index" not in mod.__dict__


def test_compact_projection_groups_collects_module_outer(tmp_path: Path) -> None:
    for i in range(3):
        (tmp_path / f"m_{i}.py").write_text(f"class C{i}:\n    pass\n", encoding="utf-8")
    modules = parse_python_modules(tmp_path)
    groups = RepeatedConcreteTypeCaseAnalysisDetector.compact_module_projection_groups(
        modules.modules
    )
    assert len(groups) == 2
    for items in groups.values():
        assert len(items) == 3
    findings = RepeatedConcreteTypeCaseAnalysisDetector().detect(modules, DetectorConfig())
    assert findings == []


def test_best_base_class_family_index_reuses_across_large_pr_diff(tmp_path: Path) -> None:
    (tmp_path / "seed.py").write_text("x = 1\n", encoding="utf-8")
    seed = CompactModuleClassHeader.from_module(parse_python_modules(tmp_path).modules[0])
    base_projs = tuple(
        replace(seed, module_name=f"pkg.m{i}", file_path=str(tmp_path / f"m{i}.py"))
        for i in range(475)
    )
    head_projs = base_projs[:400] + tuple(
        replace(seed, module_name=f"pkg.m{i}", file_path=str(tmp_path / f"m{i}.py"))
        for i in range(400, 475)
    )
    base_ids = frozenset(id(p) for p in base_projs)
    head_key = tuple(id(p) for p in head_projs)
    base_index = build_compact_class_family_index(())
    matched = _best_base_class_family_index(head_key, [(base_projs, base_ids, base_index)])
    assert matched is not None
    assert matched[1] is base_index
