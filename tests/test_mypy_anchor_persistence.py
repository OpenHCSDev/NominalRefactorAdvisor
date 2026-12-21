from __future__ import annotations

from pathlib import Path

from nominal_refactor_advisor.fork_point_types import (
    ForkPointBaselineCache,
    ForkPointKey,
    TextState,
)


def _make_state(root: Path, files: dict[str, str]) -> TextState:
    entries: list[tuple[str, str, str]] = []
    for rel, text in sorted(files.items()):
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        mod = rel[:-3].replace("/", ".")
        entries.append((str(path), mod, text))
    return TextState(tuple(entries))


def _make_key(repo: Path, fork_point: str, base_sources: str) -> ForkPointKey:
    return ForkPointKey(
        fork_point=fork_point,
        repo_root=str(repo),
        code="test",
        working_directory=repo,
        mypy_options="",
        base_sources=base_sources,
    )


def test_advancing_baseline_persists_fresh_anchor_db(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    cache_root = tmp_path / "cache"
    base1 = _make_state(repo, {"pkg/a.py": "def f(x: int) -> int:\n    return x + 1\n"})
    key1 = _make_key(repo, "c1", "b1")
    stored1 = ForkPointBaselineCache(key=key1, root=cache_root).ensure_in_process(base1)
    assert stored1.db_path.is_file()
    assert stored1._usable_anchor() is not None

    key1_same = _make_key(repo, "c1_same", "b1s")
    cache_same = ForkPointBaselineCache(key=key1_same, root=cache_root)
    stored_same = cache_same.ensure_in_process(base1)
    assert stored_same.db_path == stored1.db_path
    assert not cache_same.db_path.exists()

    base2 = _make_state(repo, {"pkg/a.py": "def f(x: int) -> int:\n    return x + 2\n"})
    key2 = _make_key(repo, "c2", "b2")
    cache2 = ForkPointBaselineCache(key=key2, root=cache_root)
    stored2 = cache2.ensure_in_process(base2)
    assert stored2.db_path == cache2.db_path
    assert stored2.db_path.is_file()
    assert stored2.db_path != stored1.db_path
    anchor2 = stored2._usable_anchor()
    assert anchor2 is not None
    assert Path(anchor2.db_path) == cache2.db_path
    changed, removed, _, _ = anchor2.diff_target(repo, base2)
    assert not changed and not removed


def test_cross_worktree_anchor_keeps_fixed_virtual_namespace(tmp_path: Path) -> None:
    import sqlite3

    repo_a = tmp_path / "wt_a"
    repo_b = tmp_path / "wt_b"
    cache_root = tmp_path / "cache"
    files = {
        "pkg/leaf.py": "def leaf(x: int) -> int:\n    return x + 1\n",
        "pkg/consumer.py": "from pkg.leaf import leaf\ndef use(x: int) -> int:\n    return leaf(x)\n",
    }
    base_a = _make_state(repo_a, files)
    key_a = _make_key(repo_a, "c1", "b1")
    stored_a = ForkPointBaselineCache(key=key_a, root=cache_root).ensure_in_process(base_a)
    con = sqlite3.connect(stored_a.db_path)
    try:
        data_blob = con.execute(
            "SELECT data FROM files2 WHERE path LIKE '%leaf.data.%'"
        ).fetchone()[0]
    finally:
        con.close()
    assert str(repo_a).encode("utf-8") not in data_blob

    head_b = _make_state(
        repo_b,
        {
            "pkg/leaf.py": "def leaf(x: int) -> int:\n    return x + 1\n# comment\n",
            "pkg/consumer.py": files["pkg/consumer.py"],
        },
    )
    anchor_a = stored_a._usable_anchor()
    assert anchor_a is not None
    head_errors = stored_a.incremental_head(head_b, _make_state(repo_b, files))
    assert not head_errors.by_file
