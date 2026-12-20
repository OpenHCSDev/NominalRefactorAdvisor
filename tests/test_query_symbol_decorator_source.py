"""Regression tests for `nra query symbol --source` including decorator spans (106462)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pytest

from nominal_refactor_advisor.query import run_query_argv


@dataclass(frozen=True)
class _SymbolSourceResult:
    fqn: str
    line: int
    end_line: int
    source: str


def _query_symbol_source(
    symbol: str,
    root: Path,
    capsys: pytest.CaptureFixture[str],
) -> _SymbolSourceResult:
    rc = run_query_argv(
        ["symbol", symbol, str(root), "--source", "--json", "--no-cache"]
    )
    assert rc == 0
    raw = json.loads(capsys.readouterr().out)
    return _SymbolSourceResult(
        fqn=str(raw.get("fqn", "")),
        line=int(raw.get("line", 0)),
        end_line=int(raw.get("end_line", 0)),
        source=str(raw.get("source", "")),
    )


def test_query_symbol_source_includes_dataclass_decorator_and_preserves_class_line(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    src = tmp_path / "compiler.py"
    src.write_text(
        "from dataclasses import dataclass\n"
        "\n"
        "@dataclass(frozen=True, slots=True)\n"
        "class PipelineCompiler:\n"
        "    steps: tuple[str, ...]\n"
        "\n"
        "    def run(self) -> int:\n"
        "        return len(self.steps)\n",
        encoding="utf-8",
    )

    result = _query_symbol_source("PipelineCompiler", tmp_path, capsys)
    assert result.fqn == "compiler.PipelineCompiler"
    assert result.line == 4
    assert result.end_line == 8
    source_lines = result.source.splitlines()
    assert "@dataclass(frozen=True, slots=True)" in source_lines[0]
    assert "class PipelineCompiler:" in source_lines[1]


def test_query_symbol_source_includes_multiline_and_stacked_decorators(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    src = tmp_path / "models.py"
    src.write_text(
        "from dataclasses import dataclass\n"
        "from functools import lru_cache\n"
        "\n"
        "def tag(cls):\n"
        "    return cls\n"
        "\n"
        "@tag\n"
        "@dataclass(\n"
        "    frozen=True,\n"
        "    slots=True,\n"
        ")\n"
        "class StackedModel:\n"
        "    value: int\n"
        "\n"
        "@lru_cache(maxsize=8)\n"
        "def compute(x: int) -> int:\n"
        "    return x + 1\n",
        encoding="utf-8",
    )

    cls_result = _query_symbol_source("StackedModel", tmp_path, capsys)
    assert cls_result.line == 12
    assert "@tag" in cls_result.source
    assert "@dataclass(" in cls_result.source
    assert "class StackedModel:" in cls_result.source

    fn_result = _query_symbol_source("compute", tmp_path, capsys)
    assert fn_result.line == 16
    assert "@lru_cache(maxsize=8)" in fn_result.source
    assert "def compute(x: int) -> int:" in fn_result.source


def test_query_symbol_source_undecorated_class_unchanged(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    src = tmp_path / "plain.py"
    src.write_text(
        "class Plain:\n"
        "    x: int = 1\n",
        encoding="utf-8",
    )

    result = _query_symbol_source("Plain", tmp_path, capsys)
    assert result.line == 1
    assert result.end_line == 2
    assert result.source.splitlines()[0].endswith("class Plain:")
