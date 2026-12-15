from __future__ import annotations

import ast
import os
from pathlib import Path
from unittest.mock import patch

from nominal_refactor_advisor.query_index import RepositoryQueryIndex
from nominal_refactor_advisor.query_verbs.state_shapes import (
    _FILE_AST_FACTS_MEMO,
    _NonlocalVisitor,
    _SlotCollector,
    find_converter_chains,
    find_dto_overlap_clusters,
)


def _write_module(path: Path, source: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source, encoding="utf-8")


def test_query_index_relpath_memoizes_inside_and_outside_root(tmp_path: Path) -> None:
    pkg = tmp_path / "pkg"
    mod = pkg / "alpha.py"
    _write_module(mod, "x = 1\n")
    outside = tmp_path.parent / "outside_probe.py"

    index = RepositoryQueryIndex.load(tmp_path, include_tests=False)
    first = index.relpath(str(mod))
    second = index.relpath(str(mod))
    assert first == "pkg/alpha.py"
    assert second == first
    assert str(mod) in index._relpath_memo

    out_first = index.relpath(str(outside))
    out_second = index.relpath(str(outside))
    assert out_first == str(outside)
    assert out_second == out_first


def test_find_dto_overlap_clusters_typed_and_name_fallback_and_mro_exclusion(
    tmp_path: Path,
) -> None:
    _write_module(
        tmp_path / "dtos.py",
        """
from dataclasses import dataclass

@dataclass(frozen=True)
class OrderInput:
    order_id: str
    customer_id: str
    total_cents: int
    currency: str

@dataclass(frozen=True)
class OrderSnapshot:
    order_id: str
    customer_id: str
    total_cents: int
    currency: str

@dataclass(frozen=True)
class OrderSub(OrderInput):
    extra: str

@dataclass(frozen=True)
class UntypedA:
    alpha_key: str
    beta_key: str
    gamma_key: str
    delta_key: str

@dataclass(frozen=True)
class UntypedB:
    alpha_key: int
    beta_key: int
    gamma_key: int
    delta_key: int
""",
    )
    index = RepositoryQueryIndex.load(tmp_path, include_tests=False)
    clusters = find_dto_overlap_clusters(index)
    class_groups = [set(cluster.classes) for cluster in clusters]

    assert {"dtos.OrderInput", "dtos.OrderSnapshot"} in class_groups
    assert all("dtos.OrderSub" not in group for group in class_groups)
    assert {"dtos.UntypedA", "dtos.UntypedB"} in class_groups


def test_state_shapes_ast_cache_hits_and_invalidates_on_edit(tmp_path: Path) -> None:
    cache_dir = tmp_path / ".nra_cache"
    _FILE_AST_FACTS_MEMO.clear()

    mod = tmp_path / "converters.py"
    _write_module(
        mod,
        """
from dataclasses import dataclass

@dataclass(frozen=True)
class SrcDto:
    user_id: str
    email: str
    role: str

@dataclass(frozen=True)
class DstDto:
    user_id: str
    email: str
    role: str

def to_dst(src: SrcDto) -> DstDto:
    return DstDto(user_id=src.user_id, email=src.email, role=src.role)

def make_counter():
    retry_count = 0
    retry_total = 0
    def bump():
        nonlocal retry_count, retry_total
        if True:
            try:
                retry_count += 1
            finally:
                retry_total += 1
        return retry_count, retry_total
    return bump
""",
    )

    with patch(
        "nominal_refactor_advisor.query_verbs.state_shapes.default_query_index_cache_dir",
        return_value=cache_dir,
    ):
        index1 = RepositoryQueryIndex.load(tmp_path, include_tests=False)
        chains1 = find_converter_chains(index1)
        closures1 = list(_SlotCollector(index1, subtrees=()).closure_groups())
        assert len(chains1) == 1
        assert chains1[0].target_type == "converters.DstDto"
        assert len(closures1) == 1
        assert closures1[0].slots == ("retry_count", "retry_total")

        # Clear process-local cache; second run must serve from SQLite without ast.parse.
        _FILE_AST_FACTS_MEMO.clear()
        parse_calls: list[str] = []
        real_parse = ast.parse

        def _counting_parse(
            source: str | bytes,
            filename: str = "<unknown>",
            mode: str = "exec",
        ) -> ast.mod:
            parse_calls.append(filename)
            return real_parse(source, filename, mode)

        with patch.object(ast, "parse", side_effect=_counting_parse):
            chains2 = find_converter_chains(index1)
            closures2 = list(_SlotCollector(index1, subtrees=()).closure_groups())
            assert chains2 == chains1
            assert closures2 == closures1
            assert parse_calls == []

            # Mutate file content + mtime -> cache must invalidate and reparse cleanly.
            _FILE_AST_FACTS_MEMO.clear()
            _write_module(
                mod,
                """
from dataclasses import dataclass

@dataclass(frozen=True)
class SrcDto:
    user_id: str
    email: str
    role: str

@dataclass(frozen=True)
class DstDto:
    user_id: str
    email: str
    role: str

def to_dst(src: SrcDto) -> DstDto:
    return DstDto(user_id=src.user_id, email=src.email, role="guest")
""",
            )
            st = mod.stat()
            os.utime(mod, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))

            index2 = RepositoryQueryIndex.load(tmp_path, include_tests=False)
            parse_calls.clear()
            chains3 = find_converter_chains(index2)
            closures3 = list(_SlotCollector(index2, subtrees=()).closure_groups())
            assert len(parse_calls) == 1
            assert chains3 == []
            assert closures3 == []


def test_nonlocal_visitor_walks_nested_control_flow() -> None:
    tree = ast.parse(
        """
def outer():
    a = 1
    b = 2
    def inner():
        if True:
            try:
                nonlocal a
            except Exception:
                pass
        def deeper():
            nonlocal b
            return b
        return a
    return inner
"""
    )
    found: dict[str, tuple[set[str], set[str], int]] = {}
    visitor = _NonlocalVisitor(scope=["mod"], found=found)
    visitor.walk_body(tree.body)
    assert found["mod.outer"][0] == {"a"}
    assert found["mod.outer"][1] == {"inner"}
    assert found["mod.outer.inner"][0] == {"b"}
    assert found["mod.outer.inner"][1] == {"deeper"}
