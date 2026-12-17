from pathlib import Path
import subprocess

from nominal_refactor_advisor.diff_compression_gate import compute_cross_repo_prod_net_loc


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


def _init_repo(repo: Path, files: dict[str, str]) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Test")
    for rel, content in files.items():
        target = repo / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content)
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "init")


def test_same_checkout_subdirectories_are_not_double_counted(tmp_path: Path) -> None:
    """80250: monorepo package subdirs (practice/, data/) share primary git root and must not double-count."""
    primary = tmp_path / "personal-model"
    _init_repo(
        primary,
        {
            "practice/render.py": "a = 1\nb = 2\nc = 3\n",
            "data/loader.py": "x = 1\n",
        },
    )
    (primary / "practice" / "render.py").write_text("a = 1\n")

    result = compute_cross_repo_prod_net_loc(
        primary_loc_delta=-2,
        context_roots=(primary / "practice", primary / "data"),
        primary_repo_root=primary,
    )
    assert result is None


def test_distinct_external_sibling_repo_counted_once_even_with_multiple_subpaths(
    tmp_path: Path,
) -> None:
    primary = tmp_path / "primary-repo"
    sibling = tmp_path / "sibling-repo"
    _init_repo(primary, {"pkg/a.py": "a = 1\nb = 2\n"})
    _init_repo(
        sibling,
        {
            "sub1/x.py": "x = 1\ny = 2\nz = 3\n",
            "sub2/w.py": "w = 1\n",
        },
    )
    (sibling / "sub1" / "x.py").write_text("x = 1\n")

    result = compute_cross_repo_prod_net_loc(
        primary_loc_delta=-10,
        context_roots=(primary / "pkg", sibling / "sub1", sibling / "sub2"),
        primary_repo_root=primary,
    )
    assert result is not None
    assert len(result.sibling_deltas) == 1
    assert result.sibling_deltas[0].repo_name == "sibling-repo"
    assert result.sibling_deltas[0].net_loc == -2
    assert result.combined_net_loc == -12
