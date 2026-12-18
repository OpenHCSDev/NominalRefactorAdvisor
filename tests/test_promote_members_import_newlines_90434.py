"""Regression test for #nra 90434: cross-module member promotion import newlines."""

from __future__ import annotations

from pathlib import Path

from nominal_refactor_advisor.codemod import (
    AdoptMixinOperation,
    PromoteClassMembersToAncestorOperation,
    SourceRewriteTarget,
    run_codemod,
    snapshot_from_paths,
)


def test_promote_members_cross_module_imports_emit_newline_terminated_lines(
    tmp_path: Path,
) -> None:
    base_file = tmp_path / "base.py"
    child_file = tmp_path / "child.py"
    base_file.write_text(
        '"""Base."""\n\n'
        "from dataclasses import dataclass\n\n"
        "@dataclass(frozen=True)\n"
        "class BaseSession:\n"
        '    """Empty base."""\n',
        encoding="utf-8",
    )
    child_file.write_text(
        '"""Child."""\n\n'
        "import os\n"
        "from pathlib import Path\n"
        "from dataclasses import dataclass\n\n"
        "@dataclass(frozen=True)\n"
        "class ChildSession:\n"
        "    root: Path\n\n"
        "    def env_name(self) -> str:\n"
        "        return os.name\n",
        encoding="utf-8",
    )
    snapshot = snapshot_from_paths((tmp_path,))
    base = SourceRewriteTarget(file_path=str(base_file), qualname="BaseSession")
    child = SourceRewriteTarget(file_path=str(child_file), qualname="ChildSession")
    run_codemod(
        (
            AdoptMixinOperation(target=base, adopters=(child,)),
            PromoteClassMembersToAncestorOperation(
                target=child,
                destination=base,
                member_names=("root", "env_name"),
            ),
        ),
        snapshot=snapshot,
        apply=True,
    )
    rewritten = base_file.read_text(encoding="utf-8")
    assert "from pathlib import Path\n" in rewritten
    assert "import os\n" in rewritten
    compile(rewritten, str(base_file), "exec")
