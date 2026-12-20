"""Regression tests for MappingRecord narrowed-consumer type safety in mapping_read_decode."""

from __future__ import annotations

from pathlib import Path

import pytest

from nominal_refactor_advisor.codemod import run_codemod, snapshot_from_paths
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.refactors.mapping_read_decode import (
    ExtractUnmodeledRecordOperation,
    MappingReadSiteSpec,
)


def _write_module(tmp_path: Path, source: str) -> Path:
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "demo-mapping"\nversion = "0.1.0"\n',
        encoding="utf-8",
    )
    mod = tmp_path / "sample.py"
    mod.write_text(source, encoding="utf-8")
    return mod


def _extract_op(
    mod_path: Path,
    function_name: str,
    line: int,
    *,
    subject_expr: str = "raw",
) -> ExtractUnmodeledRecordOperation:
    return ExtractUnmodeledRecordOperation(
        target=SourceRewriteTarget(file_path=str(mod_path), qualname=function_name),
        sites=(
            MappingReadSiteSpec(
                file_path=str(mod_path),
                line=line,
                function_name=function_name,
                subject_expr=subject_expr,
            ),
        ),
        record_name="SampleRecord",
    )


def test_extract_unmodeled_record_rejects_attribute_access_on_decoded_read(
    tmp_path: Path,
) -> None:
    mod = _write_module(
        tmp_path,
        (
            "from typing import Any\n\n"
            "def parse(raw: dict[str, Any]) -> object:\n"
            "    a = raw['reasoning_content'].strip()\n"
            "    b = raw['answer']\n"
            "    return (a, b)\n"
        ),
    )
    snapshot = snapshot_from_paths(tmp_path)
    with pytest.raises(ValueError, match=r"\.strip"):
        run_codemod(_extract_op(mod, "parse", 3), snapshot=snapshot, apply=False)


def test_extract_unmodeled_record_rejects_iteration_over_decoded_read(
    tmp_path: Path,
) -> None:
    mod = _write_module(
        tmp_path,
        (
            "from typing import Any\n\n"
            "def collect(raw: dict[str, Any]) -> list[object]:\n"
            "    out: list[object] = [raw['title']]\n"
            "    for item in raw['items']:\n"
            "        out.append(item)\n"
            "    return out\n"
        ),
    )
    snapshot = snapshot_from_paths(tmp_path)
    with pytest.raises(ValueError, match="iteration"):
        run_codemod(_extract_op(mod, "collect", 3), snapshot=snapshot, apply=False)


def test_extract_unmodeled_record_rejects_alias_narrowed_consumer(
    tmp_path: Path,
) -> None:
    mod = _write_module(
        tmp_path,
        (
            "from typing import Any\n\n"
            "def parse(raw: dict[str, Any]) -> object:\n"
            "    text = raw['reasoning_content']\n"
            "    cleaned = text.strip()\n"
            "    return (cleaned, raw['answer'])\n"
        ),
    )
    snapshot = snapshot_from_paths(tmp_path)
    with pytest.raises(ValueError, match=r"\.strip"):
        run_codemod(_extract_op(mod, "parse", 3), snapshot=snapshot, apply=False)


def test_extract_unmodeled_record_rejects_typed_return_of_decoded_read(
    tmp_path: Path,
) -> None:
    mod = _write_module(
        tmp_path,
        (
            "from typing import Any\n\n"
            "def parse(raw: dict[str, Any]) -> str:\n"
            "    _ = raw['answer']\n"
            "    return raw['reasoning_content']\n"
        ),
    )
    snapshot = snapshot_from_paths(tmp_path)
    with pytest.raises(ValueError, match="typed return value"):
        run_codemod(_extract_op(mod, "parse", 3), snapshot=snapshot, apply=False)


def test_extract_unmodeled_record_allows_object_safe_reads_and_isinstance_narrowing(
    tmp_path: Path,
) -> None:
    mod = _write_module(
        tmp_path,
        (
            "from typing import Any\n\n"
            "def parse(raw: dict[str, Any]) -> tuple[object, object]:\n"
            "    text = raw['reasoning_content']\n"
            "    if isinstance(text, str):\n"
            "        text = text.strip()\n"
            "    return (text, raw['answer'])\n"
        ),
    )
    snapshot = snapshot_from_paths(tmp_path)
    result = run_codemod(_extract_op(mod, "parse", 3), snapshot=snapshot, apply=True)
    assert result.applied
    assert "class SampleRecord" in mod.read_text(encoding="utf-8")


def test_extract_unmodeled_record_allows_mapping_str_object_subject(
    tmp_path: Path,
) -> None:
    mod = _write_module(
        tmp_path,
        (
            "from collections.abc import Mapping\n\n"
            "def parse(raw: Mapping[str, object]) -> tuple[object, object]:\n"
            "    return (raw['reasoning_content'], raw['answer'])\n"
        ),
    )
    snapshot = snapshot_from_paths(tmp_path)
    result = run_codemod(_extract_op(mod, "parse", 3), snapshot=snapshot, apply=True)
    assert result.applied
    assert "class SampleRecord" in mod.read_text(encoding="utf-8")
