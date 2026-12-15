from __future__ import annotations

import json
from pathlib import Path

from nominal_refactor_advisor.query import run_query_argv
from nominal_refactor_advisor.query_index import RepositoryQueryIndex


def _write_family_repo(tmp_path: Path) -> Path:
    pkg = tmp_path / "app"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "base.py").write_text(
        "class Projection:\n"
        "    pass\n\n"
        "class ArtifactType:\n"
        "    def contextualize_output(self, proj: Projection | None) -> str:\n"
        "        return 'base'\n",
        encoding="utf-8",
    )
    (pkg / "image.py").write_text(
        "from app.base import ArtifactType, Projection\n\n"
        "class ImageArtifact(ArtifactType):\n"
        "    def contextualize_output(self, proj: Projection | None) -> str:\n"
        "        return 'image'\n\n"
        "class InheritingArtifact(ArtifactType):\n"
        "    pass\n",
        encoding="utf-8",
    )
    (pkg / "table.py").write_text(
        "from app.base import ArtifactType, Projection\n\n"
        "class TableArtifact(ArtifactType):\n"
        "    def contextualize_output(self, proj: Projection) -> str:\n"
        "        return 'table'\n",
        encoding="utf-8",
    )
    (pkg / "runner.py").write_text(
        "from app.base import ArtifactType, Projection\n"
        "from app.image import ImageArtifact\n\n"
        "def run_base(kind: ArtifactType, p: Projection) -> str:\n"
        "    return kind.contextualize_output(p)\n\n"
        "def run_image(img: ImageArtifact, p: Projection) -> str:\n"
        "    return img.contextualize_output(p)\n",
        encoding="utf-8",
    )
    return tmp_path


def test_impact_lists_base_overrides_and_typed_callers(tmp_path: Path, capsys) -> None:
    root = _write_family_repo(tmp_path)
    code = run_query_argv(
        ("--root", str(root), "--no-cache", "--json", "impact", "ArtifactType.contextualize_output")
    )
    assert code == 0
    data = json.loads(capsys.readouterr().out)
    assert data["method"] == "contextualize_output"
    assert len(data["base"]) == 1
    assert data["base"][0]["class_short"] == "ArtifactType"
    assert "Projection | None" in data["base"][0]["signature"]

    override_names = {row["class_short"] for row in data["overrides"]}
    assert override_names == {"ImageArtifact", "TableArtifact"}
    assert data["inheriting_subclass_count"] == 1

    caller_scopes = {row["scope"] for row in data["callers"]}
    assert "app.runner.run_base" in caller_scopes
    assert "app.runner.run_image" in caller_scopes
    assert set(data["affected_files"]) == {
        "app/base.py",
        "app/image.py",
        "app/table.py",
        "app/runner.py",
    }


def test_impact_text_output_includes_signatures_and_edit_set(tmp_path: Path, capsys) -> None:
    root = _write_family_repo(tmp_path)
    code = run_query_argv(
        ("--root", str(root), "--no-cache", "impact", "ArtifactType.contextualize_output")
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "IMPACT app.base.ArtifactType.contextualize_output" in out
    assert "DECLARATIONS & OVERRIDES (3):" in out
    assert "[base    ] ArtifactType" in out
    assert "[override] ImageArtifact" in out
    assert "[override] TableArtifact" in out
    assert "TYPED CALLERS (2):" in out
    assert "EDIT SET (4 file(s)):" in out


def test_impact_shows_ancestor_when_targeting_subclass(tmp_path: Path, capsys) -> None:
    root = _write_family_repo(tmp_path)
    code = run_query_argv(
        ("--root", str(root), "--no-cache", "--json", "impact", "ImageArtifact.contextualize_output")
    )
    assert code == 0
    data = json.loads(capsys.readouterr().out)
    assert len(data["ancestors"]) == 1
    assert data["ancestors"][0]["class_short"] == "ArtifactType"
    assert len(data["base"]) == 1
    assert data["base"][0]["class_short"] == "ImageArtifact"


def test_impact_rejects_malformed_target(tmp_path: Path, capsys) -> None:
    root = _write_family_repo(tmp_path)
    code = run_query_argv(
        ("--root", str(root), "--no-cache", "impact", "NotDotted")
    )
    assert code != 0
    assert "Class.method" in capsys.readouterr().out
