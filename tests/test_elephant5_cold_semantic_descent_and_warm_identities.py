from __future__ import annotations

from pathlib import Path

from nominal_refactor_advisor.analysis_cache import AnalysisCacheStorage, SourceFileSignatureCache
from nominal_refactor_advisor.ast_tools import parse_python_module_roots
from nominal_refactor_advisor.class_symbols import _InnerScopeBoundNameSuperset
from nominal_refactor_advisor.detectors._base import IssueDetector
from nominal_refactor_advisor.refactors.finding_recipes import RefactorConcept
from nominal_refactor_advisor.refactors.finding_recipes import (
    SingleEvidenceSiteFindingRecipeSynthesizer,
)
from nominal_refactor_advisor.semantic_descent import (
    MappingReadProjectionCollector,
    SemanticDescentGraphCacheIdentity,
    build_semantic_descent_graph,
)


def test_registered_detector_types_returns_cached_tuple_identity() -> None:
    first = IssueDetector.registered_detector_types()
    second = IssueDetector.registered_detector_types()
    assert first is second
    assert len(first) > 0


def test_finding_recipe_declarations_for_concept_cached() -> None:
    first = SingleEvidenceSiteFindingRecipeSynthesizer.declarations_for_concept(RefactorConcept)
    second = SingleEvidenceSiteFindingRecipeSynthesizer.declarations_for_concept(RefactorConcept)
    assert first is second
    ids_first = SingleEvidenceSiteFindingRecipeSynthesizer.detector_ids_for_concept(RefactorConcept)
    ids_second = SingleEvidenceSiteFindingRecipeSynthesizer.detector_ids_for_concept(RefactorConcept)
    assert ids_first is ids_second


def test_semantic_descent_identity_from_roots_reuses_source_hash_callback(tmp_path: Path) -> None:
    mod_a = tmp_path / "alpha.py"
    mod_b = tmp_path / "beta.py"
    mod_a.write_text("class Alpha:\n    pass\n", encoding="utf-8")
    mod_b.write_text("VALUE = ('a', 'b', 'c')\n", encoding="utf-8")

    baseline = SemanticDescentGraphCacheIdentity.from_roots((tmp_path,))
    sig_cache = SourceFileSignatureCache(AnalysisCacheStorage(tmp_path / ".cache"))
    calls: list[Path] = []

    def hash_cb(path: Path) -> str:
        calls.append(path)
        return sig_cache.source_file_signature(path).source_hash

    reused = SemanticDescentGraphCacheIdentity.from_roots(
        (tmp_path,),
        source_hash_for_path=hash_cb,
    )
    assert reused.cache_token == baseline.cache_token
    assert len(calls) == 2


def test_mapping_read_by_function_avoids_syntax_index_and_matches_reads(tmp_path: Path) -> None:
    (tmp_path / "sample.py").write_text(
        "def outer(payload: dict[str, object]) -> tuple[object, object]:\n"
        "    a = payload['alpha']\n"
        "    b = payload.get('beta')\n"
        "    def inner(other: dict[str, object]) -> object:\n"
        "        return other['gamma']\n"
        "    class Local:\n"
        "        x = payload['ignored_class_body']\n"
        "        def method(self, d: dict[str, object]) -> object:\n"
        "            return d.get('delta')\n"
        "    fn = lambda m: m['ignored_lambda']\n"
        "    return a, b\n",
        encoding="utf-8",
    )
    parsed = parse_python_module_roots((tmp_path,))[0]
    reads = MappingReadProjectionCollector.by_function(parsed)
    assert "syntax_index" not in vars(parsed)

    keys_by_fn_name = {
        fn.name: {key for entries in by_subj.values() for _, key, _ in entries}
        for fn, by_subj in reads.items()
    }
    assert keys_by_fn_name == {
        "outer": {"alpha", "beta"},
        "inner": {"gamma"},
        "method": {"delta"},
    }


def test_inner_scope_bound_name_superset_collects_all_bindings(tmp_path: Path) -> None:
    (tmp_path / "bindings.py").write_text(
        "TOP = 1\n"
        "def f(a: int, *args: int, kw: int = 0, **kwargs: int) -> None:\n"
        "    import os as operating_system\n"
        "    from sys import path as sys_path\n"
        "    local_var = [item for item in range(3)]\n"
        "    try:\n"
        "        pass\n"
        "    except ValueError as err:\n"
        "        pass\n"
        "    g = lambda lam_arg: lam_arg + 1\n",
        encoding="utf-8",
    )
    parsed = parse_python_module_roots((tmp_path,))[0]
    superset = _InnerScopeBoundNameSuperset.derive(parsed)
    assert {
        "a",
        "args",
        "kw",
        "kwargs",
        "operating_system",
        "sys_path",
        "local_var",
        "item",
        "err",
        "g",
        "lam_arg",
    } <= superset.names
    assert {"operating_system", "sys_path"} <= superset.imported_names
    assert "TOP" not in superset.names


def test_semantic_descent_graph_preserves_projections_with_lazy_axis_types(tmp_path: Path) -> None:
    (tmp_path / "sample.py").write_text(
        "LABELS: tuple[str, ...] = ('alpha', 'beta', 'gamma')\n"
        "def pick(mode: str) -> dict[str, str]:\n"
        "    x = 1\n"
        "    y: int = 2\n"
        "    return {'a': 'one', 'b': 'two'}\n",
        encoding="utf-8",
    )
    modules = parse_python_module_roots((tmp_path,))
    graph = build_semantic_descent_graph(modules, use_cache=False)
    labels = {p.label for p in graph.projections}
    assert "LABELS" in labels
