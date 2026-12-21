from __future__ import annotations

import ast
from pathlib import Path

from nominal_refactor_advisor.ast_tools import ParsedModule
from nominal_refactor_advisor.class_index import CompactModuleClassProjectionFamily
from nominal_refactor_advisor.diff_base_reuse import (
    _family_items_match_status_across_diff,
)


def _parsed(path: Path, source: str) -> ParsedModule:
    return ParsedModule(
        path=path,
        module_name="sample",
        module=ast.parse(source),
        source=source,
    )


def test_compact_module_class_projection_matches_modulo_lines_on_function_body_edit(
    tmp_path: Path,
) -> None:
    target = tmp_path / "sample.py"
    base_src = (
        "def helper() -> int:\n"
        "    return 1\n\n"
        "class Widget:\n"
        "    x: int = 1\n"
    )
    shifted_src = (
        "def helper() -> int:\n"
        "    _probe = 0\n"
        "    return 1\n\n"
        "class Widget:\n"
        "    x: int = 1\n"
    )
    class_span_changed_src = (
        "def helper() -> int:\n"
        "    return 1\n\n"
        "class Widget:\n"
        "    x: int = 1\n"
        "    y: int = 2\n"
    )
    m_base = _parsed(target, base_src)
    m_shift = _parsed(target, shifted_src)
    m_cls = _parsed(target, class_span_changed_src)

    shift_res = _family_items_match_status_across_diff(
        CompactModuleClassProjectionFamily,
        ((m_shift, m_base),),
        skip_disk_cache_read=True,
    )
    assert shift_res.is_clean and not shift_res.is_exact

    cls_res = _family_items_match_status_across_diff(
        CompactModuleClassProjectionFamily,
        ((m_cls, m_base),),
        skip_disk_cache_read=True,
    )
    assert not cls_res.is_clean

    exact_res = _family_items_match_status_across_diff(
        CompactModuleClassProjectionFamily,
        ((m_base, m_base),),
        skip_disk_cache_read=True,
    )
    assert exact_res.is_clean and exact_res.is_exact
