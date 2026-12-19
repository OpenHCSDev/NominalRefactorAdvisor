from __future__ import annotations

from pathlib import Path

import pytest

from nominal_refactor_advisor.query_index import RepositoryQueryIndex
from nominal_refactor_advisor.query_verbs import state_shapes
from nominal_refactor_advisor.refactor_frontier import _converter_facts_digest


def _write_sample_repo(root: Path) -> Path:
    pkg = root / "pkg"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    mod = pkg / "conv.py"
    mod.write_text(
        """from dataclasses import dataclass

@dataclass
class Src:
    a: int
    b: str

@dataclass
class Dst:
    a: int
    b: str

def convert(src: Src) -> Dst:
    return Dst(a=src.a, b=src.b)
""",
        encoding="utf-8",
    )
    return mod


def test_load_file_ast_facts_batch_reuses_content_cache_across_worktrees(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache_dir = tmp_path / "cache"
    monkeypatch.setattr(state_shapes, "default_query_index_cache_dir", lambda: cache_dir)
    monkeypatch.setattr(state_shapes, "_FILE_AST_FACTS_MEMO", {})

    wt1 = tmp_path / "wt1"
    wt2 = tmp_path / "wt2"
    mod1 = _write_sample_repo(wt1)
    mod2 = _write_sample_repo(wt2)

    extract_calls: list[str] = []
    orig_extract = state_shapes._extract_file_ast_facts_from_bytes

    def counting_extract(source_path: str, import_name: str, raw_bytes: bytes) -> state_shapes._FileAstFacts:
        extract_calls.append(source_path)
        return orig_extract(source_path, import_name, raw_bytes)

    monkeypatch.setattr(state_shapes, "_extract_file_ast_facts_from_bytes", counting_extract)

    first = state_shapes._load_file_ast_facts_batch([(str(mod1), "pkg.conv")])
    assert extract_calls == [str(mod1)]
    assert first[str(mod1)][1]

    state_shapes._FILE_AST_FACTS_MEMO.clear()
    second = state_shapes._load_file_ast_facts_batch([(str(mod2), "pkg.conv")])
    assert extract_calls == [str(mod1)]
    assert second[str(mod2)] == first[str(mod1)]


def test_converter_facts_digest_is_worktree_path_independent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache_dir = tmp_path / "cache"
    monkeypatch.setattr(state_shapes, "default_query_index_cache_dir", lambda: cache_dir)
    monkeypatch.setattr(state_shapes, "_FILE_AST_FACTS_MEMO", {})

    wt1 = tmp_path / "wt_alpha"
    wt2 = tmp_path / "wt_beta"
    _write_sample_repo(wt1)
    _write_sample_repo(wt2)

    idx1 = RepositoryQueryIndex.load(wt1, use_cache=False)
    idx2 = RepositoryQueryIndex.load(wt2, use_cache=False)

    d1 = _converter_facts_digest(idx1, (), "dto-digest-fixed")
    d2 = _converter_facts_digest(idx2, (), "dto-digest-fixed")
    assert d1 == d2
