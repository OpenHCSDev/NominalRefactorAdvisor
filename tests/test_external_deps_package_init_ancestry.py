"""Regression tests for implicit package __init__.py ancestry in external-deps (107985)."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from nominal_refactor_advisor.query import parse_query_argv
from nominal_refactor_advisor.query_index import RepositoryQueryIndex


def _write_module(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _run_external_deps(root: Path, *argv: str) -> Mapping[str, object]:
    verb_cls, args = parse_query_argv(("external-deps", *argv, str(root)))
    index = RepositoryQueryIndex.load(root, use_cache=False)
    return verb_cls.execute(index, args).json_payload


def test_external_deps_includes_imported_submodule_package_init_ancestry(
    tmp_path: Path,
) -> None:
    _write_module(tmp_path / "serving" / "__init__.py", "")
    _write_module(
        tmp_path / "serving" / "panes_sidecar.py",
        "from train_offbox.wire import Payload\n",
    )
    _write_module(
        tmp_path / "train_offbox" / "__init__.py",
        "from runtime.cuda_pass_clock import tick\n",
    )
    _write_module(
        tmp_path / "train_offbox" / "wire.py",
        "class Payload:\n    pass\n",
    )
    _write_module(tmp_path / "runtime" / "__init__.py", "")
    _write_module(
        tmp_path / "runtime" / "cuda_pass_clock.py",
        "import torch\n\ndef tick() -> int:\n    return 1\n",
    )

    data = _run_external_deps(tmp_path, "serving.panes_sidecar")

    assert data["external_roots"] == ["torch"]
    assert data["chains"] == {
        "torch": [
            [
                "serving.panes_sidecar",
                "train_offbox",
                "runtime.cuda_pass_clock",
            ]
        ]
    }


def test_external_deps_includes_own_enclosing_package_init_and_reverse_lookup(
    tmp_path: Path,
) -> None:
    _write_module(
        tmp_path / "outer" / "__init__.py",
        "import torch\n",
    )
    _write_module(
        tmp_path / "outer" / "sub" / "leaf.py",
        "VALUE = 1\n",
    )
    _write_module(
        tmp_path / "app" / "__init__.py",
        "",
    )
    _write_module(
        tmp_path / "app" / "main.py",
        "from outer.sub.leaf import VALUE\n",
    )

    leaf_data = _run_external_deps(tmp_path, "outer.sub.leaf")
    assert leaf_data["external_roots"] == ["torch"]

    app_data = _run_external_deps(tmp_path, "app.main")
    assert app_data["external_roots"] == ["torch"]

    reverse_data = _run_external_deps(tmp_path, "--pkg", "torch")
    assert reverse_data["transitive_dependent_count"] == 3
