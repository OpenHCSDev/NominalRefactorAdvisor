from __future__ import annotations

import pytest

from pathlib import Path

import json

from nominal_refactor_advisor.cli import CliArguments, load_codemod_plan_sequence
from nominal_refactor_advisor.codemod_runtime import (
    CodemodSourceSnapshot,
)
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.refactors.class_member_authority import (
    PromoteClassMembersToAncestorOperation,
)


def test_plan_out_alias_parses_to_codemod_plan_out(tmp_path: Path) -> None:
    out_file = tmp_path / "plan.json"
    parsed = CliArguments.from_argv(
        ("--codemod-synthesize-class-plan", "--plan-out", str(out_file))
    )
    assert parsed.args.codemod_plan_out == out_file


def test_codemod_plan_root_accepts_synthesized_class_plan_envelope(
    tmp_path: Path,
) -> None:
    plan_file = tmp_path / "class_plan.json"
    plan_file.write_text(
        json.dumps(
            {
                "classes": [
                    {"document": {"recipes": [], "architecture_guards": []}},
                    {"document": {"recipes": [], "architecture_guards": []}},
                ]
            }
        ),
        encoding="utf-8",
    )
    seq = load_codemod_plan_sequence(plan_file)
    assert len(seq.documents) == 1
    assert seq.documents[0].recipes == ()


def test_promote_closed_intra_selection_pair_same_module() -> None:
    source = (
        "class Header:\n"
        "    pass\n"
        "\n"
        "class Frame(Header):\n"
        "    HEADER = 'Comms in'\n"
        "    HEADER_PREFIX = HEADER + ' : '\n"
    )
    snapshot = CodemodSourceSnapshot.from_source_mapping({"mod.py": source})
    op = PromoteClassMembersToAncestorOperation(
        target=SourceRewriteTarget.for_symbol("mod.py", "Frame"),
        destination=SourceRewriteTarget.for_symbol("mod.py", "Header"),
        member_names=("HEADER", "HEADER_PREFIX"),
    )
    edits = op.source_edits_from_snapshot(snapshot)
    assert edits


def test_promote_partial_pair_rejected_when_remaining_member_references_it() -> None:
    source = (
        "class Header:\n"
        "    pass\n"
        "\n"
        "class Frame(Header):\n"
        "    HEADER = 'Comms in'\n"
        "    HEADER_PREFIX = HEADER + ' : '\n"
    )
    snapshot = CodemodSourceSnapshot.from_source_mapping({"mod.py": source})
    op = PromoteClassMembersToAncestorOperation(
        target=SourceRewriteTarget.for_symbol("mod.py", "Frame"),
        destination=SourceRewriteTarget.for_symbol("mod.py", "Header"),
        member_names=("HEADER",),
    )
    with pytest.raises(ValueError, match="references promoted member"):
        op.source_edits_from_snapshot(snapshot)


def test_promote_closed_pair_cross_module() -> None:
    header_src = "class IncomingHeader:\n    pass\n"
    frame_src = (
        "from watch_lines import IncomingHeader\n"
        "\n"
        "class IncomingFrame(IncomingHeader):\n"
        "    HEADER = 'Comms in'\n"
        "    HEADER_PREFIX = HEADER + ' : '\n"
    )
    snapshot = CodemodSourceSnapshot.from_source_mapping(
        {"watch_lines.py": header_src, "delivery_route.py": frame_src}
    )
    op = PromoteClassMembersToAncestorOperation(
        target=SourceRewriteTarget.for_symbol("delivery_route.py", "IncomingFrame"),
        destination=SourceRewriteTarget.for_symbol("watch_lines.py", "IncomingHeader"),
        member_names=("HEADER", "HEADER_PREFIX"),
    )
    edits = op.source_edits_from_snapshot(snapshot)
    edited_files = {edit.file_path for edit in edits}
    assert edited_files == {"watch_lines.py", "delivery_route.py"}


def test_promote_cross_module_carries_required_import() -> None:
    base_src = "class BaseHeader:\n    pass\n"
    sub_src = (
        "from math import ceil\n"
        "from base_mod import BaseHeader\n"
        "\n"
        "class SubFrame(BaseHeader):\n"
        "    @staticmethod\n"
        "    def pages(count: int) -> int:\n"
        "        return ceil(count / 2)\n"
    )
    snapshot = CodemodSourceSnapshot.from_source_mapping(
        {"base_mod.py": base_src, "sub_mod.py": sub_src}
    )
    op = PromoteClassMembersToAncestorOperation(
        target=SourceRewriteTarget.for_symbol("sub_mod.py", "SubFrame"),
        destination=SourceRewriteTarget.for_symbol("base_mod.py", "BaseHeader"),
        member_names=("pages",),
    )
    edits = op.source_edits_from_snapshot(snapshot)
    import_inserts = [
        edit for edit in edits
        if edit.file_path == "base_mod.py" and hasattr(edit, "inserted_lines")
    ]
    assert any("from math import ceil" in edit.inserted_lines for edit in import_inserts)


def test_promote_cross_module_blocks_source_local_cycle() -> None:
    base_src = "class BaseHeader:\n    pass\n"
    sub_src = (
        "from base_mod import BaseHeader\n"
        "\n"
        "LOCAL_TAG = 'x'\n"
        "\n"
        "class SubFrame(BaseHeader):\n"
        "    TAG = LOCAL_TAG\n"
    )
    snapshot = CodemodSourceSnapshot.from_source_mapping(
        {"base_mod.py": base_src, "sub_mod.py": sub_src}
    )
    op = PromoteClassMembersToAncestorOperation(
        target=SourceRewriteTarget.for_symbol("sub_mod.py", "SubFrame"),
        destination=SourceRewriteTarget.for_symbol("base_mod.py", "BaseHeader"),
        member_names=("TAG",),
    )
    with pytest.raises(ValueError, match="unproved free name|source-module binding"):
        op.source_edits_from_snapshot(snapshot)


def test_promote_static_method_independent_of_unrelated_native_import() -> None:
    source = (
        "import asyncio\n"
        "\n"
        "class BaseFrame:\n"
        "    pass\n"
        "\n"
        "class ClaudeMonitorFrame(BaseFrame):\n"
        "    @staticmethod\n"
        "    def units(text: str) -> int:\n"
        "        return len(text.encode('utf-16-le')) // 2\n"
    )
    snapshot = CodemodSourceSnapshot.from_source_mapping(
        {"claude_monitor_frames.py": source}
    )
    op = PromoteClassMembersToAncestorOperation(
        target=SourceRewriteTarget.for_symbol(
            "claude_monitor_frames.py", "ClaudeMonitorFrame"
        ),
        destination=SourceRewriteTarget.for_symbol(
            "claude_monitor_frames.py", "BaseFrame"
        ),
        member_names=("units",),
    )
    edits = op.source_edits_from_snapshot(snapshot)
    assert edits
