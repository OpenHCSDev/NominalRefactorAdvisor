"""Verify certify_nominal_composition_compression positive and negative cases."""

from __future__ import annotations

import ast
from pathlib import Path

from nominal_refactor_advisor.ast_tools import ParsedModule
from nominal_refactor_advisor.diff_compression_gate import (
    certify_nominal_composition_compression,
)


def _mod(tmp_path: Path, name: str, source: str) -> ParsedModule:
    path = tmp_path / f"{name}.py"
    path.write_text(source, encoding="utf-8")
    return ParsedModule(
        path=path,
        module_name=name,
        source=source,
        module=ast.parse(source, filename=str(path)),
    )


def test_certifies_empty_composition_factoring(tmp_path: Path) -> None:
    base_dir = tmp_path / "base"
    head_dir = tmp_path / "head"
    base_dir.mkdir()
    head_dir.mkdir()
    base_src = """
class A: pass
class B: pass
class C1(A, B): pass
class C2(A, B): pass
class C3(A, B): pass
class C4(A, B): pass
"""
    head_src = """
class A: pass
class B: pass
class AB(A, B): pass
class C1(AB): pass
class C2(AB): pass
class C3(AB): pass
class C4(AB): pass
"""
    cert = certify_nominal_composition_compression(
        base_modules=(_mod(base_dir, "m", base_src),),
        head_modules=(_mod(head_dir, "m", head_src),),
    )
    assert cert is not None
    assert cert.pays_rent
    assert cert.certified_description_length_savings > 0


def test_rejects_nonempty_added_node_and_single_consumer(tmp_path: Path) -> None:
    base_dir = tmp_path / "base"
    head_dir = tmp_path / "head"
    base_dir.mkdir()
    head_dir.mkdir()
    base_src = """
class A: pass
class B: pass
class C1(A, B): pass
class C2(A, B): pass
class C3(A, B): pass
class C4(A, B): pass
"""
    nonempty_src = """
class A: pass
class B: pass
class AB(A, B):
    x = 1
class C1(AB): pass
class C2(AB): pass
class C3(AB): pass
class C4(AB): pass
"""
    assert (
        certify_nominal_composition_compression(
            base_modules=(_mod(base_dir, "m", base_src),),
            head_modules=(_mod(head_dir, "m", nonempty_src),),
        )
        is None
    )

    single_consumer_src = """
class A: pass
class B: pass
class AB(A, B): pass
class C1(AB): pass
class C2(A, B): pass
class C3(A, B): pass
class C4(A, B): pass
"""
    assert (
        certify_nominal_composition_compression(
            base_modules=(_mod(base_dir, "m", base_src),),
            head_modules=(_mod(head_dir, "m", single_consumer_src),),
        )
        is None
    )
