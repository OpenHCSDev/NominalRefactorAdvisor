from __future__ import annotations

import argparse
from pathlib import Path

import pytest

from nominal_refactor_advisor.codemod_cli import MergeParallelClassesCodemodVerb, run_codemod
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.query_verbs.leverage import _REGISTRATION_AUTHORITY_MEMBERS
from nominal_refactor_advisor.refactors.horizontal_collapse import (
    MergeParallelClassesOperation,
    ParallelBoundaryReplacement,
)


def _write_pkg(tmp_path: Path, files: dict[str, str]) -> Path:
    for rel, content in files.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    return tmp_path


def test_merge_parallel_without_boundary_keeps_strict_required_field_proof(tmp_path: Path) -> None:
    _write_pkg(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/records.py": """from dataclasses import dataclass

@dataclass(frozen=True)
class CanonicalReceipt:
    step: int
    lr: float

@dataclass(frozen=True)
class DuplicateReceipt:
    step: int
""",
        },
    )
    op = MergeParallelClassesOperation(
        target=SourceRewriteTarget(file_path="pkg/records.py", qualname="CanonicalReceipt"),
        duplicates=(SourceRewriteTarget(file_path="pkg/records.py", qualname="DuplicateReceipt"),),
    )
    with pytest.raises(ValueError, match="requires field/parameter"):
        run_codemod((op,), paths=[tmp_path], apply=True)


def test_merge_parallel_with_replace_boundary_retires_producer_and_retargets(
    tmp_path: Path,
) -> None:
    _write_pkg(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/records.py": """from dataclasses import dataclass

@dataclass(frozen=True)
class CanonicalReceipt:
    step: int
    lr: float

@dataclass(frozen=True)
class DuplicateReceipt:
    step: int
""",
            "pkg/producer.py": """from pkg.records import CanonicalReceipt, DuplicateReceipt

def decode_canonical(step: int) -> CanonicalReceipt:
    return CanonicalReceipt(step=step, lr=0.01)

def decode_legacy(step: int) -> DuplicateReceipt:
    return DuplicateReceipt(step=step)
""",
            "pkg/caller.py": """from pkg.producer import decode_legacy
from pkg.records import DuplicateReceipt

def run(step: int) -> DuplicateReceipt:
    return decode_legacy(step)
""",
        },
    )
    op = MergeParallelClassesOperation(
        target=SourceRewriteTarget(file_path="pkg/records.py", qualname="CanonicalReceipt"),
        duplicates=(SourceRewriteTarget(file_path="pkg/records.py", qualname="DuplicateReceipt"),),
        boundary_replacements=(
            ParallelBoundaryReplacement(
                boundary=SourceRewriteTarget(file_path="pkg/producer.py", qualname="decode_legacy"),
                replacement=SourceRewriteTarget(
                    file_path="pkg/producer.py", qualname="decode_canonical"
                ),
            ),
        ),
    )
    run_codemod((op,), paths=[tmp_path], apply=True)

    records_text = (tmp_path / "pkg/records.py").read_text(encoding="utf-8")
    producer_text = (tmp_path / "pkg/producer.py").read_text(encoding="utf-8")
    caller_text = (tmp_path / "pkg/caller.py").read_text(encoding="utf-8")

    assert "class DuplicateReceipt" not in records_text
    assert "class CanonicalReceipt" in records_text
    assert "def decode_legacy" not in producer_text
    assert "def decode_canonical" in producer_text
    assert "DuplicateReceipt" not in caller_text
    assert "decode_legacy" not in caller_text
    assert "from pkg.producer import decode_canonical" in caller_text
    assert "from pkg.records import CanonicalReceipt" in caller_text
    assert "def run(step: int) -> CanonicalReceipt:" in caller_text
    assert "return decode_canonical(step)" in caller_text


def test_merge_parallel_with_replace_boundary_fails_closed_on_escaping_constructor(
    tmp_path: Path,
) -> None:
    _write_pkg(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/records.py": """from dataclasses import dataclass

@dataclass(frozen=True)
class CanonicalReceipt:
    step: int
    lr: float

@dataclass(frozen=True)
class DuplicateReceipt:
    step: int
""",
            "pkg/producer.py": """from pkg.records import CanonicalReceipt, DuplicateReceipt

def decode_canonical(step: int) -> CanonicalReceipt:
    return CanonicalReceipt(step=step, lr=0.01)

def decode_legacy(step: int) -> DuplicateReceipt:
    return DuplicateReceipt(step=step)
""",
            "pkg/escape.py": """from pkg.records import DuplicateReceipt

def direct_build() -> DuplicateReceipt:
    return DuplicateReceipt(step=3)
""",
        },
    )
    op = MergeParallelClassesOperation(
        target=SourceRewriteTarget(file_path="pkg/records.py", qualname="CanonicalReceipt"),
        duplicates=(SourceRewriteTarget(file_path="pkg/records.py", qualname="DuplicateReceipt"),),
        boundary_replacements=(
            ParallelBoundaryReplacement(
                boundary=SourceRewriteTarget(file_path="pkg/producer.py", qualname="decode_legacy"),
                replacement=SourceRewriteTarget(
                    file_path="pkg/producer.py", qualname="decode_canonical"
                ),
            ),
        ),
    )
    with pytest.raises(ValueError, match="escapes declared `--replace-boundary`"):
        run_codemod((op,), paths=[tmp_path], apply=True)


def test_cli_parses_replace_boundary() -> None:
    parser = argparse.ArgumentParser()
    MergeParallelClassesCodemodVerb.configure_parser(parser)
    args = parser.parse_args(
        [
            "--keep",
            "pkg/records.py:CanonicalReceipt",
            "--drop",
            "pkg/records.py:DuplicateReceipt",
            "--replace-boundary",
            "pkg/producer.py:decode_legacy=pkg/producer.py:decode_canonical",
        ]
    )
    op = MergeParallelClassesCodemodVerb.build_operation(args)
    assert isinstance(op, MergeParallelClassesOperation)
    assert len(op.boundary_replacements) == 1
    assert op.boundary_replacements[0].boundary.qualname == "decode_legacy"
    assert op.boundary_replacements[0].replacement.qualname == "decode_canonical"


def test_init_subclass_is_registration_authority_member() -> None:
    assert "__init_subclass__" in _REGISTRATION_AUTHORITY_MEMBERS
