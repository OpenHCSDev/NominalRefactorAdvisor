from __future__ import annotations

from pathlib import Path

import pytest

from nominal_refactor_advisor import codemod
from nominal_refactor_advisor.codemod import (
    DeleteClassMemberOperation,
    delete_class_member,
    delete_class_member_operation,
    delete_unused_declaration_operation,
    replace_expression_pattern_operation,
    run_codemod,
)


def test_codemod_facade_exposes_delete_class_member_builders(tmp_path: Path) -> None:
    assert codemod.DeleteClassMemberOperation is DeleteClassMemberOperation
    assert codemod.delete_class_member_operation is delete_class_member_operation
    assert codemod.delete_class_member is delete_class_member

    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    mod = pkg / "registry.py"
    mod.write_text(
        "class Demo:\n"
        "    def keep(self) -> int:\n"
        "        return 1\n\n"
        "    def dead(self) -> int:\n"
        "        return 2\n",
        encoding="utf-8",
    )

    result = codemod.delete_class_member(
        mod,
        "Demo",
        "dead",
        paths=tmp_path,
        apply=True,
    )
    assert result.applied is True
    updated = mod.read_text(encoding="utf-8")
    assert "def keep" in updated
    assert "def dead" not in updated


def test_delete_class_member_reports_competing_vendored_provider_root(tmp_path: Path) -> None:
    primary_root = tmp_path / "arraypipe"
    primary_file = primary_root / "src" / "arraypipe" / "registry.py"
    primary_file.parent.mkdir(parents=True)
    (primary_file.parent / "__init__.py").write_text("", encoding="utf-8")
    primary_file.write_text(
        "class KeyedAutoRegistry:\n"
        "    def keep(self) -> int:\n"
        "        return 1\n\n"
        "    def dead(self) -> int:\n"
        "        return 2\n",
        encoding="utf-8",
    )

    context_root = tmp_path / "openhcs"
    vendored_file = context_root / "external" / "arraypipe" / "src" / "arraypipe" / "registry.py"
    vendored_file.parent.mkdir(parents=True)
    (vendored_file.parent / "__init__.py").write_text("", encoding="utf-8")
    vendored_file.write_text(
        "class KeyedAutoRegistry:\n"
        "    def keep(self) -> int:\n"
        "        return 1\n\n"
        "    def dead(self) -> int:\n"
        "        return 2\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError) as exc_info:
        run_codemod(
            (delete_class_member_operation(primary_file, "KeyedAutoRegistry", "dead"),),
            primary_root,
            context_roots=(context_root,),
            apply=False,
        )

    message = str(exc_info.value)
    assert "absent from the family index" not in message
    assert "external/arraypipe/src/arraypipe/registry.py" in message
    assert "exclude_paths=" in message


def test_delete_unused_module_level_binding_prunes_now_unused_imports(tmp_path: Path) -> None:
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "types_mod.py").write_text(
        "class TypeA: ...\n"
        "class TypeB: ...\n"
        "class KeptType: ...\n",
        encoding="utf-8",
    )
    target = pkg / "artifact_binding.py"
    target.write_text(
        "from pkg.types_mod import KeptType, TypeA, TypeB\n\n"
        "_CP_MAIN_FLOW_TYPES = (\n"
        "    TypeA\n"
        "    | TypeB\n"
        ")\n\n"
        "def keep(x: KeptType) -> KeptType:\n"
        "    return x\n",
        encoding="utf-8",
    )

    result = run_codemod(
        (delete_unused_declaration_operation(target, "_CP_MAIN_FLOW_TYPES"),),
        tmp_path,
        apply=True,
    )
    assert result.applied is True
    updated = target.read_text(encoding="utf-8")
    assert "_CP_MAIN_FLOW_TYPES" not in updated
    assert "TypeA" not in updated
    assert "TypeB" not in updated
    assert "from pkg.types_mod import KeptType" in updated
    assert "def keep" in updated


def test_delete_unused_module_level_binding_chained_after_pattern_replace(tmp_path: Path) -> None:
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "types_mod.py").write_text(
        "class TypeA: ...\n"
        "class TypeB: ...\n"
        "class NativeFlow: ...\n",
        encoding="utf-8",
    )
    target = pkg / "artifact_binding.py"
    target.write_text(
        "from pkg.types_mod import NativeFlow, TypeA, TypeB\n\n"
        "_CP_MAIN_FLOW_TYPES = (TypeA | TypeB)\n\n"
        "def accept(x: object) -> bool:\n"
        "    return isinstance(x, _CP_MAIN_FLOW_TYPES)\n",
        encoding="utf-8",
    )

    result = run_codemod(
        (
            replace_expression_pattern_operation(
                "isinstance($x, _CP_MAIN_FLOW_TYPES)",
                "isinstance($x, NativeFlow)",
                file_paths=(target,),
            ),
            delete_unused_declaration_operation(target, "_CP_MAIN_FLOW_TYPES"),
        ),
        tmp_path,
        apply=True,
    )
    assert result.applied is True
    updated = target.read_text(encoding="utf-8")
    assert "_CP_MAIN_FLOW_TYPES" not in updated
    assert "return isinstance(x, NativeFlow)" in updated
    assert "TypeA" not in updated
    assert "TypeB" not in updated
    assert "from pkg.types_mod import NativeFlow" in updated


def test_delete_unused_module_level_annassign_and_type_alias(tmp_path: Path) -> None:
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    target = pkg / "aliases.py"
    target.write_text(
        "from typing import Final\n\n"
        "UNUSED_FLAG: Final[int] = 42\n"
        "type UnusedAlias = int | str\n\n"
        "def active() -> int:\n"
        "    return 7\n",
        encoding="utf-8",
    )

    result = run_codemod(
        (
            delete_unused_declaration_operation(target, "UNUSED_FLAG"),
            delete_unused_declaration_operation(target, "UnusedAlias"),
        ),
        tmp_path,
        apply=True,
    )
    assert result.applied is True
    updated = target.read_text(encoding="utf-8")
    assert "UNUSED_FLAG" not in updated
    assert "UnusedAlias" not in updated
    assert "Final" not in updated
    assert "def active" in updated


def test_delete_unused_module_level_binding_refuses_referenced_and_impure(tmp_path: Path) -> None:
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "side_effect.py").write_text(
        "def compute() -> int:\n"
        "    return 1\n",
        encoding="utf-8",
    )
    target = pkg / "mod.py"
    target.write_text(
        "from pkg.side_effect import compute\n\n"
        "LIVE_CONST = 10\n"
        "IMPURE_CONST = compute()\n"
        "MULTI_A = MULTI_B = 1\n"
        "EXPORTED_CONST = 2\n"
        "__all__ = ['EXPORTED_CONST']\n\n"
        "def use_live() -> int:\n"
        "    return LIVE_CONST\n",
        encoding="utf-8",
    )

    for name in ("LIVE_CONST", "IMPURE_CONST", "MULTI_A", "EXPORTED_CONST"):
        with pytest.raises(ValueError):
            run_codemod(
                (delete_unused_declaration_operation(target, name),),
                tmp_path,
                apply=False,
            )
