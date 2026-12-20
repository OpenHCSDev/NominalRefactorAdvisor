"""Regression tests for naming nested-import consumer sites in declaration rename refusals (107719)."""

from __future__ import annotations

from pathlib import Path

import pytest

from nominal_refactor_advisor.ast_tools import parse_python_modules
from nominal_refactor_advisor.declaration_authority_rename import (
    DeclarationAuthorityRenameProof,
)


def _write_module(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _require_nested_import_error(
    repo: Path,
    provider: Path,
    binding_name: str,
    new_name: str,
) -> str:
    parsed = tuple(parse_python_modules(repo, use_parse_cache=False))
    with pytest.raises(ValueError) as exc_info:
        DeclarationAuthorityRenameProof.require_binding(
            parsed,
            source_path=str(provider.resolve()),
            binding_name=binding_name,
            new_name=new_name,
        )
    return str(exc_info.value)


def test_rename_nested_import_refusal_names_exact_file_and_line(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _write_module(repo / "demo" / "__init__.py", "")
    provider = _write_module(
        repo / "demo" / "provider.py",
        "def member_source_span(x: int) -> int:\n"
        "    return x + 1\n",
    )
    consumer = _write_module(
        repo / "demo" / "consumer.py",
        "def use_it(value: int) -> int:\n"
        "    from demo.provider import member_source_span\n"
        "    return member_source_span(value)\n",
    )

    message = _require_nested_import_error(
        repo,
        provider,
        "member_source_span",
        "member_source_spans",
    )

    assert f"has a nested import consumer at {consumer.resolve()}:2" in message


def test_rename_nested_import_refusal_lists_multiple_sites_in_source_order(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    _write_module(repo / "demo" / "__init__.py", "")
    provider = _write_module(
        repo / "demo" / "provider.py",
        "def helper() -> int:\n"
        "    return 1\n",
    )
    consumer = _write_module(
        repo / "demo" / "consumer.py",
        "def first() -> int:\n"
        "    from demo.provider import helper\n"
        "    return helper()\n"
        "\n"
        "def second() -> int:\n"
        "    if True:\n"
        "        from demo.provider import helper\n"
        "        return helper()\n"
        "    return 0\n",
    )

    message = _require_nested_import_error(
        repo,
        provider,
        "helper",
        "renamed_helper",
    )

    resolved = consumer.resolve()
    assert f"has a nested import consumer at {resolved}:2, {resolved}:7" in message
