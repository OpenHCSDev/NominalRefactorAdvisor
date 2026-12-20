from __future__ import annotations

from pathlib import Path

import pytest

import nominal_refactor_advisor.query_verbs.family_shared_work as fsw
from nominal_refactor_advisor.ast_tools import parse_python_modules
from nominal_refactor_advisor.query_index import RepositoryQueryIndex
from nominal_refactor_advisor.source_identity import PythonSourcePathPolicy


def _write_pkg_files(root: Path, files: dict[str, str]) -> None:
    for rel, content in files.items():
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")


def test_callable_locator_from_parsed_module_matches_syntax_index_without_building_it(
    tmp_path: Path,
) -> None:
    _write_pkg_files(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/sample.py": """
def top_fn(x: int) -> int:
    def nested_helper(y: int) -> int:
        return y + 1
    if x > 0:
        def branch_fn() -> int:
            return 2
        return nested_helper(x) + branch_fn()
    return 0


class Outer:
    def method(self) -> int:
        async def inner_async() -> int:
            return 3
        return 1

    class Inner:
        async def deep(self) -> int:
            return 4
""",
        },
    )
    parsed_set = parse_python_modules(
        tmp_path, source_policy=PythonSourcePathPolicy(), use_parse_cache=False
    )
    sample = next(m for m in parsed_set.modules if m.path.name == "sample.py")

    locator = fsw._CallableLocator.from_parsed_module(sample)
    assert "syntax_index" not in sample.__dict__

    syntax = sample.syntax_index
    names_by_node = {
        syntax.depth_first_nodes[scope.owner_node_index]: scope.names
        for scope in syntax.scopes
    }
    expected = {
        ".".join(names_by_node[fn]): (fn.lineno, type(fn).__name__)
        for _, fn in syntax.named_functions
    }
    actual = {
        qn: (fn.lineno, type(fn).__name__) for qn, fn in locator.by_qualname.items()
    }
    assert actual == expected


def test_statement_region_cache_hits_disk_and_invalidates_on_member_edit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = tmp_path / "repo"
    cache_dir = tmp_path / "cache"
    shared_body = """
def {name}(items: list[int]) -> list[int]:
    out: list[int] = []
    for item in items:
        cleaned = item + 1
        if cleaned > 0:
            out.append(cleaned)
    return out
"""
    _write_pkg_files(
        repo,
        {
            "pkg/__init__.py": "",
            "pkg/mod_a.py": shared_body.format(name="run_a"),
            "pkg/mod_b.py": shared_body.format(name="run_b"),
            "pkg/other.py": "VALUE = 1\n",
        },
    )
    fsw._STATEMENT_REGION_MEMORY_CACHE.clear()

    idx1 = RepositoryQueryIndex.load(repo, include_tests=False)
    clusters = [["pkg.mod_a.run_a", "pkg.mod_b.run_b"]]
    uncached = fsw.match_cluster_statement_region(idx1, clusters[0])
    assert bool(uncached)

    first = fsw.match_cluster_statement_regions_cached(
        idx1, clusters, cache_dir=cache_dir
    )
    assert first == (uncached,)

    # Clear memory cache and edit an UNRELATED module: disk cache must hit with 0 recomputes.
    fsw._STATEMENT_REGION_MEMORY_CACHE.clear()
    (repo / "pkg/other.py").write_text("VALUE = 2\n", encoding="utf-8")
    idx2 = RepositoryQueryIndex.load(repo, include_tests=False)

    def _forbid_recompute(*_args: object, **_kwargs: object) -> fsw.StatementRegionMatch:
        raise AssertionError("unchanged cluster should have hit SQLite cache")

    monkeypatch.setattr(fsw, "match_cluster_statement_region", _forbid_recompute)
    second = fsw.match_cluster_statement_regions_cached(
        idx2, clusters, cache_dir=cache_dir
    )
    assert second == (uncached,)
    monkeypatch.undo()

    # Edit a MEMBER module: cache must fail closed and recompute updated spans.
    fsw._STATEMENT_REGION_MEMORY_CACHE.clear()
    (repo / "pkg/mod_a.py").write_text(
        "# extra header line\n\n" + shared_body.format(name="run_a"),
        encoding="utf-8",
    )
    idx3 = RepositoryQueryIndex.load(repo, include_tests=False)
    expected_after_edit = fsw.match_cluster_statement_region(idx3, clusters[0])
    assert expected_after_edit.member_spans != uncached.member_spans

    third = fsw.match_cluster_statement_regions_cached(
        idx3, clusters, cache_dir=cache_dir
    )
    assert third == (expected_after_edit,)
