from __future__ import annotations

import ast
import sys
import tempfile
from pathlib import Path

from nominal_refactor_advisor.ast_tools import CollectedFamilyCacheContext
from nominal_refactor_advisor.cache_checkout import CheckoutRelocation
from nominal_refactor_advisor.class_index import CompactModuleClassProjectionFamily
from nominal_refactor_advisor.query_compilation import query_runtime_identity
from nominal_refactor_advisor.query_index import RepositoryQueryIndex
from nominal_refactor_advisor.query_verbs.leverage import (
    _collect_runtime_value_refs,
    _leverage_ast_session,
    _load_class_nodes_by_line,
    _parse_module_source_safe,
)


def test_query_runtime_identity_is_path_independent() -> None:
    ident = query_runtime_identity()
    assert ident[0] == sys.implementation.name
    assert ident[1] == f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    assert ident[2] == sys.version
    assert str(Path(sys.executable).resolve()) not in ident
    assert str(Path(sys.base_prefix).resolve()) not in ident


def test_collected_family_cache_identity_shared_across_git_and_non_git_roots() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        wt_git = root / "wt_git"
        wt_worktree = root / "wt_worktree"
        wt_pyproject = root / "wt_pyproject"
        for d in (wt_git, wt_worktree, wt_pyproject):
            (d / "pkg").mkdir(parents=True)
            (d / "pkg" / "mod.py").write_text("class A:\n    pass\n", encoding="utf-8")
        (wt_git / ".git").mkdir()
        (wt_worktree / ".git").write_text("gitdir: /tmp/fake\n", encoding="utf-8")
        (wt_pyproject / "pyproject.toml").write_text("[project]\nname = 'pkg'\n", encoding="utf-8")

        tokens = []
        for d in (wt_git, wt_worktree, wt_pyproject):
            p = d / "pkg" / "mod.py"
            reloc = CheckoutRelocation.containing(p)
            assert reloc is not None
            ctx = CollectedFamilyCacheContext(path=p, module_name="pkg.mod", source_signature="deadbeef", family_cache_dir=root / "ast-cache")
            assert ctx.identity_path_text == "checkout:pkg/mod.py"
            tokens.append(ctx.identity(CompactModuleClassProjectionFamily).cache_token)
        assert tokens[0] == tokens[1] == tokens[2]


def test_repository_query_index_shares_summary_cache_across_worktrees() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        cache_dir = root / "shared-query-index"
        wt_a = root / "wt_a"
        wt_b = root / "wt_b"
        for d in (wt_a, wt_b):
            (d / "pkg").mkdir(parents=True)
            (d / "pkg" / "__init__.py").write_text("", encoding="utf-8")
            (d / "pkg" / "alpha.py").write_text(
                "from ast import NodeVisitor\nclass Base(NodeVisitor):\n    pass\nclass Child(Base):\n    pass\n",
                encoding="utf-8",
            )
        idx_a = RepositoryQueryIndex.load(wt_a, cache_dir=cache_dir)
        assert len(idx_a.modules) == 2
        idx_b = RepositoryQueryIndex.load(wt_b, cache_dir=cache_dir)
        assert len(idx_b.modules) == 2
        assert idx_b.cache_hit_count == 2
        assert idx_b.parsed_count == 0
        # Verify wave-batched external_base_classes resolves ABC cleanly
        ext = idx_b.external_base_classes
        assert any(k.endswith(".NodeVisitor") for k in ext)


def test_leverage_ast_session_reuses_parse_and_runtime_refs_exact() -> None:
    src = (
        "from typing import Annotated\n"
        "class Foo(SomeBase):\n"
        "    x: AnnOnly = RuntimeVal\n"
        "    @dec_fn\n"
        "    def method(self, a: ParamType = DefaultVal, *, k: KwType = KwDefault) -> RetType:\n"
        "        y: LocalAnn\n"
        "        return BodyRef\n"
    )
    tree = ast.parse(src)
    refs = _collect_runtime_value_refs(tree)
    assert {"RuntimeVal", "dec_fn", "DefaultVal", "KwDefault", "BodyRef"} <= refs
    assert "SomeBase" not in refs
    assert "AnnOnly" not in refs
    assert "ParamType" not in refs
    assert "KwType" not in refs
    assert "RetType" not in refs
    assert "LocalAnn" not in refs

    with tempfile.TemporaryDirectory() as td:
        mod_path = Path(td) / "sample.py"
        mod_path.write_text(src, encoding="utf-8")
        with _leverage_ast_session() as session:
            p1 = _parse_module_source_safe(mod_path)
            p2 = _parse_module_source_safe(mod_path)
            assert p1 is not None and p1 is p2
            local_cache: dict[str, tuple[str, dict[int, ast.ClassDef]]] = {}
            _s, by_line = _load_class_nodes_by_line(mod_path, local_cache)
            assert 2 in by_line and by_line[2].name == "Foo"
            assert len(session[0]) == 1


if __name__ == "__main__":
    test_query_runtime_identity_is_path_independent()
    test_collected_family_cache_identity_shared_across_git_and_non_git_roots()
    test_repository_query_index_shares_summary_cache_across_worktrees()
    test_leverage_ast_session_reuses_parse_and_runtime_refs_exact()
    print("ALL 4 TESTS PASSED")
