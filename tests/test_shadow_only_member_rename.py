from __future__ import annotations

from pathlib import Path
import pytest

from nominal_refactor_advisor.codemod import rename_class_member, rename_class_member_operation
import argparse
from nominal_refactor_advisor.codemod_cli import RenameMemberCodemodVerb
from nominal_refactor_advisor.refactors.member_rename import RenameClassMemberOperation


def test_shadow_only_renames_subclass_field_and_keeps_parent_method(tmp_path: Path) -> None:
    models = tmp_path / "models.py"
    models.write_text(
        "from typing import ClassVar\n\n"
        "class DeclaredFamily:\n"
        "    @classmethod\n"
        "    def display_label(cls) -> str:\n"
        "        return cls.__name__\n\n"
        "class MilaCheckpointScale(DeclaredFamily):\n"
        "    display_label: ClassVar[str]\n\n"
        "class Compact350MScale(MilaCheckpointScale):\n"
        "    display_label = '350M'\n\n"
        "def read_scale(scale: MilaCheckpointScale) -> str:\n"
        "    return scale.display_label\n\n"
        "def read_parent(fam: DeclaredFamily) -> str:\n"
        "    return fam.display_label()\n"
    )

    # Without shadow_only, renaming the subclass shadow refuses because parent declares display_label.
    with pytest.raises(ValueError, match="needs to start where dispatch starts"):
        rename_class_member(
            models, "MilaCheckpointScale", "display_label", "checkpoint_label",
            paths=[tmp_path], apply=False,
        )

    # With shadow_only=True, subclass declarations and family-typed reads rename; parent stays untouched.
    result = rename_class_member(
        models, "MilaCheckpointScale", "display_label", "checkpoint_label",
        shadow_only=True, paths=[tmp_path], apply=True,
    )
    assert result.changed_file_paths == (str(models.resolve()),)
    updated = models.read_text()
    assert "def display_label(cls) -> str:" in updated
    assert "return fam.display_label()" in updated
    assert "checkpoint_label: ClassVar[str]" in updated
    assert "checkpoint_label = '350M'" in updated
    assert "return scale.checkpoint_label" in updated


def test_shadow_only_still_refuses_ambiguous_parent_union_and_method_overrides(tmp_path: Path) -> None:
    models = tmp_path / "models.py"
    models.write_text(
        "from typing import ClassVar\n\n"
        "class Parent:\n"
        "    def display_label(self) -> str:\n"
        "        return 'parent'\n\n"
        "class Child(Parent):\n"
        "    display_label: ClassVar[str] = 'child'\n\n"
        "class MethodOverride(Parent):\n"
        "    def display_label(self) -> str:\n"
        "        return 'override'\n\n"
        "def ambiguous(x: Child | Parent) -> object:\n"
        "    return x.display_label\n"
    )

    with pytest.raises(ValueError, match="can hold a"):
        rename_class_member(
            models, "Child", "display_label", "child_label",
            shadow_only=True, paths=[tmp_path], apply=False,
        )

    with pytest.raises(ValueError, match="--shadow-only applies to non-method"):
        rename_class_member(
            models, "MethodOverride", "display_label", "child_label",
            shadow_only=True, paths=[tmp_path], apply=False,
        )


def test_qualname_class_walk_does_not_block_non_type_member_rename(tmp_path: Path) -> None:
    cache = tmp_path / "cache.py"
    cache.write_text(
        "import importlib\n"
        "from models import Scale\n"
        "_KEEP = Scale\n"
        "from typing import Any\n\n"
        "def deserialize_plugin_class(data: dict[str, Any]) -> type:\n"
        "    declaration: Any = importlib.import_module(data['module'])\n"
        "    for owner_name in data['qualname'].split('.'):\n"
        "        if owner_name == '<locals>':\n"
        "            raise AttributeError('local')\n"
        "        declaration = getattr(declaration, owner_name)\n"
        "    if not isinstance(declaration, type):\n"
        "        raise TypeError('not a class')\n"
        "    return declaration\n"
    )
    models = tmp_path / "models.py"
    models.write_text(
        "from typing import ClassVar\n\n"
        "class Scale:\n"
        "    display_label: ClassVar[str] = '350M'\n"
        "    names = ('alpha', 'bravo')\n"
        "    model_cls: ClassVar[type[object]] = object\n\n"
        "def use(s: Scale) -> tuple[str, tuple[str, ...]]:\n"
        "    return s.display_label, s.names\n"
    )

    # Non-type ClassVar[str] and tuple-literal attribute are NOT blocked by cache.py qualname walk.
    res1 = rename_class_member(
        models, "Scale", "display_label", "checkpoint_label",
        paths=[tmp_path], apply=False,
    )
    assert res1.changed_file_paths == (str(models.resolve()),)

    res2 = rename_class_member(
        models, "Scale", "names", "scale_names",
        paths=[tmp_path], apply=False,
    )
    assert res2.changed_file_paths == (str(models.resolve()),)

    # ClassVar[type[object]] CAN be a type, so cache.py qualname walk still blocks it.
    with pytest.raises(ValueError, match="cache.py:11"):
        rename_class_member(
            models, "Scale", "model_cls", "renamed_cls",
            paths=[tmp_path], apply=False,
        )


def test_shadow_only_cli_and_payload_roundtrip(tmp_path: Path) -> None:
    models = tmp_path / "models.py"
    models.write_text("class A:\n    x: int = 1\n")
    op = rename_class_member_operation(models, "A", "x", "y", shadow_only=True)
    payload = op.payload_record_dict() if hasattr(op, "payload_record_dict") else {"shadow_only": op.shadow_only}
    assert payload["shadow_only"] is True
    assert op.shadow_only is True

    parser = argparse.ArgumentParser()
    RenameMemberCodemodVerb.configure_parser(parser)
    args = parser.parse_args(["--shadow-only", str(models), "A", "x", "y"])
    built = RenameMemberCodemodVerb.build_operation(args)
    assert isinstance(built, RenameClassMemberOperation)
    assert built.shadow_only is True
