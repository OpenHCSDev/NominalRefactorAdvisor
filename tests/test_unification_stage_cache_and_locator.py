from __future__ import annotations

import ast
import shutil
from pathlib import Path

from nominal_refactor_advisor import refactor_frontier
from nominal_refactor_advisor.query_index import RepositoryQueryIndex
from nominal_refactor_advisor.query_verbs import analysis as query_analysis
from nominal_refactor_advisor.query_verbs.family_shared_work import _CallableLocator


def test_callable_locator_indexes_statement_suites_without_expression_walk(tmp_path: Path) -> None:
    src = tmp_path / "sample.py"
    src.write_text(
        """
class Outer:
    def method_a(self, x: int) -> int:
        if x > 0:
            def nested_if() -> int:
                return x + 1
        for _ in range(1):
            async def nested_for() -> int:
                return x
        try:
            def nested_try() -> int:
                return x
        except ValueError:
            def nested_except() -> int:
                return 0
        finally:
            def nested_finally() -> int:
                return 1
        match x:
            case 1:
                def nested_match() -> int:
                    return 2
        return x

def top_fn(a: int) -> int:
    return a * 2
""",
        encoding="utf-8",
    )
    locator = _CallableLocator.from_source_path(str(src))
    expected_qualnames = [
        "Outer.method_a",
        "Outer.method_a.nested_except",
        "Outer.method_a.nested_finally",
        "Outer.method_a.nested_for",
        "Outer.method_a.nested_if",
        "Outer.method_a.nested_match",
        "Outer.method_a.nested_try",
        "top_fn",
    ]
    assert sorted(locator.by_qualname) == expected_qualnames
    assert locator.by_qualname["Outer.method_a.nested_for"].__class__ is ast.AsyncFunctionDef


def test_parallel_method_contracts_parses_each_source_file_at_most_once(
    tmp_path: Path, monkeypatch
) -> None:
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (tmp_path / "pkg" / "mod_a.py").write_text(
        """
class Alpha:
    def compute(self, x: int) -> int:
        return x + 1
    def render(self, x: int) -> str:
        return str(x)
""",
        encoding="utf-8",
    )
    (tmp_path / "pkg" / "mod_b.py").write_text(
        """
class Beta:
    def compute(self, x: int) -> int:
        return x + 2
    def render(self, x: int) -> str:
        return repr(x)
""",
        encoding="utf-8",
    )
    idx = RepositoryQueryIndex.load(tmp_path, include_tests=False)
    calls: list[str] = []
    orig = _CallableLocator.from_source_path

    def _counting_from_source_path(cls, src_path: str) -> _CallableLocator:
        calls.append(src_path)
        return orig(src_path)

    monkeypatch.setattr(_CallableLocator, "from_source_path", classmethod(_counting_from_source_path))
    query_analysis._find_parallel_method_contracts(idx, (), target_filter="", min_cluster=2)
    assert len(calls) == len(set(calls)), f"Parsed duplicate files across method groups: {calls}"


def test_unification_stage_disk_cache_survives_coarse_frontier_miss(
    tmp_path: Path, monkeypatch
) -> None:
    repo = tmp_path / "repo"
    (repo / "pkg").mkdir(parents=True)
    (repo / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "pkg" / "mod_a.py").write_text(
        """
class Alpha:
    def run(self, x: int) -> int:
        y = abs(x)
        z = max(y, 1)
        return min(z, 10)
""",
        encoding="utf-8",
    )
    (repo / "pkg" / "mod_b.py").write_text(
        """
class Beta:
    def run(self, x: int) -> int:
        y = abs(x)
        z = max(y, 1)
        return min(z, 10)
""",
        encoding="utf-8",
    )
    cache_dir = tmp_path / "cache"
    idx = RepositoryQueryIndex.load(repo, include_tests=False)

    # First run populates both coarse frontier and per-stage disk caches.
    first = refactor_frontier.collect_horizontal_unification_candidates_for_root(
        repo, query_index=idx, analysis_cache_dir=cache_dir
    )
    assert (cache_dir / "unification-stage-v1").is_dir()

    # Simulate a fresh forked worker after a 1-file edit invalidating coarse prod_digest:
    # clear coarse frontier cache and ResidentRepoStore, but keep semantic stage disk cache.
    shutil.rmtree(cache_dir / "unification-frontier-v2", ignore_errors=True)
    refactor_frontier.ResidentRepoStore.shed()

    def _forbid(*args, **kwargs):
        raise AssertionError("Stage should have hit persistent disk cache")

    monkeypatch.setattr(refactor_frontier, "_find_parallel_method_contracts", _forbid)
    monkeypatch.setattr(refactor_frontier, "_find_parallel_motif_clusters", _forbid)

    second = refactor_frontier.collect_horizontal_unification_candidates_for_root(
        repo, query_index=idx, analysis_cache_dir=cache_dir
    )
    assert second == first


def test_line_shift_above_functions_and_dtos_preserves_motif_and_dto_stage_caches(
    tmp_path: Path, monkeypatch
) -> None:
    repo = tmp_path / "repo_line_shift"
    (repo / "pkg").mkdir(parents=True)
    (repo / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    mod_a = repo / "pkg" / "mod_a.py"
    mod_a_orig = """from dataclasses import dataclass

@dataclass(frozen=True)
class PayloadA:
    name: str
    count: int

def compute_a(x: int) -> int:
    y = abs(x)
    z = max(y, 1)
    return min(z, 10)
"""
    mod_a.write_text(mod_a_orig, encoding="utf-8")
    (repo / "pkg" / "mod_b.py").write_text(
        """from dataclasses import dataclass

@dataclass(frozen=True)
class PayloadB:
    name: str
    count: int

def compute_b(x: int) -> int:
    y = abs(x)
    z = max(y, 1)
    return min(z, 10)
""",
        encoding="utf-8",
    )
    cache_dir = tmp_path / "cache_line_shift"
    idx1 = RepositoryQueryIndex.load(repo, include_tests=False)
    dto_digest_1 = idx1.dto_digest()
    first = refactor_frontier.collect_horizontal_unification_candidates_for_root(
        repo, query_index=idx1, analysis_cache_dir=cache_dir
    )

    # Shift all downstream line numbers in mod_a.py without altering motifs or DTO shape.
    mod_a.write_text("# shifted line 1\n# shifted line 2\n\n" + mod_a_orig, encoding="utf-8")
    shutil.rmtree(cache_dir / "unification-frontier-v2", ignore_errors=True)
    refactor_frontier.ResidentRepoStore.shed()

    idx2 = RepositoryQueryIndex.load(repo, include_tests=False)
    assert idx2.dto_digest() == dto_digest_1

    def _forbid_motif(*args, **kwargs):
        raise AssertionError("parallel_motif_v2 should hit persistent disk cache across line shifts")

    monkeypatch.setattr(refactor_frontier, "_find_parallel_motif_clusters", _forbid_motif)
    second = refactor_frontier.collect_horizontal_unification_candidates_for_root(
        repo, query_index=idx2, analysis_cache_dir=cache_dir
    )
    assert second == first


def test_shared_locator_cache_avoids_reparsing_in_parallel_method_contracts(
    tmp_path: Path, monkeypatch
) -> None:
    repo = tmp_path / "repo_shared_loc"
    (repo / "pkg").mkdir(parents=True)
    (repo / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    for name in ("mod_a.py", "mod_b.py", "mod_c.py"):
        cls_name = f"Worker{name[4].upper()}"
        (repo / "pkg" / name).write_text(
            f"""class {cls_name}:
    def handle(self, x: int) -> int:
        y = abs(x)
        z = max(y, 1)
        return min(z, 10)
""",
            encoding="utf-8",
        )
    (repo / "pkg" / "caller.py").write_text(
        "def dispatch(w, x: int) -> int:\n    return w.handle(x)\n",
        encoding="utf-8",
    )
    idx = RepositoryQueryIndex.load(repo, include_tests=False)
    shared_cache: dict[str, tuple[str, _CallableLocator]] = {}
    for mod in idx.modules:
        if mod.source_path.endswith(("mod_a.py", "mod_b.py", "mod_c.py")):
            shared_cache[mod.source_path] = (
                idx.relpath(mod.source_path),
                _CallableLocator.from_source_path(mod.source_path),
            )

    from nominal_refactor_advisor.query_verbs import analysis as qv_analysis

    def _forbid_parse(*args, **kwargs):
        raise AssertionError("from_source_path should not re-parse files already in locator_cache")

    monkeypatch.setattr(_CallableLocator, "from_source_path", classmethod(_forbid_parse))
    rows = qv_analysis._find_parallel_method_contracts(
        idx, (), target_filter="", min_cluster=2, locator_cache=shared_cache
    )
    assert any(row.method == "handle" for row in rows)


def test_parallel_methods_state_shape_and_shared_members_digests_survive_free_fn_edit_and_invalidate_on_method_edit(
    tmp_path: Path,
) -> None:
    """Free-function edits and line shifts preserve parallel_methods, state_shape, and class_members digests,
    while editing a participating multi-module method body invalidates parallel_methods_input_digest."""
    from nominal_refactor_advisor.query_index import RepositoryQueryIndex
    from nominal_refactor_advisor.query_verbs.analysis import parallel_methods_input_digest

    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    mod_a = pkg / "a.py"
    mod_b = pkg / "b.py"
    mod_c = pkg / "c.py"
    base_a = (
        "def helper(x: int) -> int:\n"
        "    return x + 1\n\n"
        "class Alpha:\n"
        "    def __init__(self, v: int) -> None:\n"
        "        self.value = v\n"
        "    def render(self, fmt: str) -> str:\n"
        "        return f'{fmt}:{self.value}'\n"
    )
    mod_a.write_text(base_a)
    mod_b.write_text(
        "class Beta:\n"
        "    def __init__(self, v: int) -> None:\n"
        "        self.value = v\n"
        "    def render(self, fmt: str) -> str:\n"
        "        return f'{fmt}:{self.value}'\n"
    )
    mod_c.write_text(
        "class Gamma:\n"
        "    def __init__(self, v: int) -> None:\n"
        "        self.value = v\n"
        "    def render(self, fmt: str) -> str:\n"
        "        return f'{fmt}:{self.value}'\n"
    )

    idx1 = RepositoryQueryIndex.from_inputs(tmp_path, include_tests=False)
    pm1 = parallel_methods_input_digest(idx1, ("pkg",))
    ss1 = idx1.state_shape_digest()
    cm1 = idx1.class_members_digest()

    # Edit free function above Alpha (adds lines + real code, shifting Alpha's line_span)
    mod_a.write_text(
        "def helper(x: int) -> int:\n"
        "    noop = x * 2\n"
        "    return noop + 1\n\n"
        "class Alpha:\n"
        "    def __init__(self, v: int) -> None:\n"
        "        self.value = v\n"
        "    def render(self, fmt: str) -> str:\n"
        "        return f'{fmt}:{self.value}'\n"
    )
    idx2 = RepositoryQueryIndex.from_inputs(tmp_path, include_tests=False)
    assert parallel_methods_input_digest(idx2, ("pkg",)) == pm1
    assert idx2.state_shape_digest() == ss1
    assert idx2.class_members_digest() == cm1

    # Edit participating method body -> must invalidate parallel_methods_input_digest
    mod_a.write_text(
        "def helper(x: int) -> int:\n"
        "    noop = x * 2\n"
        "    return noop + 1\n\n"
        "class Alpha:\n"
        "    def __init__(self, v: int) -> None:\n"
        "        self.value = v\n"
        "    def render(self, fmt: str) -> str:\n"
        "        return f'{fmt}::{self.value + 99}'\n"
    )
    idx3 = RepositoryQueryIndex.from_inputs(tmp_path, include_tests=False)
    assert parallel_methods_input_digest(idx3, ("pkg",)) != pm1
