from __future__ import annotations

import ast
import tempfile
import textwrap
from pathlib import Path

from nominal_refactor_advisor.codemod import run_codemod
from nominal_refactor_advisor.refactors.module_collapse import RetargetReexportsOperation
from nominal_refactor_advisor.codemod_cli import (
    RetargetReexportsCodemodVerb,
    retarget_reexports_operation,
)


def _write(root: Path, rel: str, text: str) -> Path:
    target = root / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(textwrap.dedent(text).lstrip(), encoding="utf-8")
    return target


def _make_broken_import_repo(root: Path) -> tuple[Path, Path, Path]:
    _write(root, "pkg/__init__.py", "")
    _write(root, "pkg/runtime/__init__.py", "")
    _write(root, "pkg/codecs/__init__.py", "")
    _write(root, "pkg/stages/__init__.py", "")
    offbox = _write(
        root,
        "pkg/runtime/offbox.py",
        """
        class Sft:
            pass
        """,
    )
    base_models = _write(
        root,
        "pkg/codecs/base_models.py",
        """
        class ThinkEndToken:
            pass
        """,
    )
    consumer = _write(
        root,
        "pkg/stages/ncm_prefix_cache.py",
        """
        from pkg.runtime.offbox import Sft, ThinkEndToken


        def build() -> tuple[Sft, ThinkEndToken]:
            return Sft(), ThinkEndToken()
        """,
    )
    return offbox, base_models, consumer


def test_retarget_broken_import_by_module_fqn_preserves_mixed_import() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        offbox, _base_models, consumer = _make_broken_import_repo(root)

        result = run_codemod(
            retarget_reexports_operation(
                offbox,
                candidate_names=("ThinkEndToken",),
                destination_owner="pkg.codecs.base_models",
            ),
            paths=(root,),
            apply=True,
        )
        assert result.applied

        imports = {
            stmt.module: {alias.name for alias in stmt.names}
            for stmt in ast.parse(consumer.read_text(encoding="utf-8")).body
            if isinstance(stmt, ast.ImportFrom)
        }
        assert imports == {
            "pkg.runtime.offbox": {"Sft"},
            "pkg.codecs.base_models": {"ThinkEndToken"},
        }


def test_retarget_broken_import_infers_name_from_dotted_or_colon_fqn() -> None:
    for spec in (
        "pkg.codecs.base_models:ThinkEndToken",
        "pkg.codecs.base_models.ThinkEndToken",
    ):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            offbox, _base_models, consumer = _make_broken_import_repo(root)

            result = run_codemod(
                retarget_reexports_operation(
                    offbox,
                    destination_owner=spec,
                ),
                paths=(root,),
                apply=True,
            )
            assert result.applied, f"failed for spec {spec!r}"
            imports = {
                stmt.module: {alias.name for alias in stmt.names}
                for stmt in ast.parse(consumer.read_text(encoding="utf-8")).body
                if isinstance(stmt, ast.ImportFrom)
            }
            assert imports == {
                "pkg.runtime.offbox": {"Sft"},
                "pkg.codecs.base_models": {"ThinkEndToken"},
            }


def test_retarget_broken_import_accepts_file_path_and_rejects_undeclared_or_local() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        offbox, base_models, consumer = _make_broken_import_repo(root)

        # Reject undeclared symbol in destination_owner
        failed_undeclared = False
        try:
            run_codemod(
                retarget_reexports_operation(
                    offbox,
                    candidate_names=("NoSuchToken",),
                    destination_owner="pkg.codecs.base_models",
                ),
                paths=(root,),
                apply=False,
            )
        except ValueError as exc:
            assert "is not declared there" in str(exc)
            failed_undeclared = True
        assert failed_undeclared

        # Reject locally declared symbol in source_path
        failed_local = False
        try:
            run_codemod(
                retarget_reexports_operation(
                    offbox,
                    candidate_names=("Sft",),
                    destination_owner="pkg.codecs.base_models:ThinkEndToken",
                ),
                paths=(root,),
                apply=False,
            )
        except ValueError as exc:
            assert "declared locally" in str(exc)
            failed_local = True
        assert failed_local

        # File path destination_owner succeeds
        result = run_codemod(
            retarget_reexports_operation(
                offbox,
                candidate_names=("ThinkEndToken",),
                destination_owner=base_models,
            ),
            paths=(root,),
            apply=True,
        )
        assert result.applied
        assert "from pkg.codecs.base_models import ThinkEndToken" in consumer.read_text(encoding="utf-8")


def test_cli_verb_parses_to_flag() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    RetargetReexportsCodemodVerb.configure_parser(parser)
    args = parser.parse_args(
        ["pkg/runtime/offbox.py", "--names", "ThinkEndToken", "--to", "pkg.codecs.base_models"]
    )
    op = RetargetReexportsCodemodVerb.build_operation(args)
    assert isinstance(op, RetargetReexportsOperation)
    assert op.candidate_names == ("ThinkEndToken",)
    assert op.destination_owner == "pkg.codecs.base_models"


if __name__ == "__main__":
    test_retarget_broken_import_by_module_fqn_preserves_mixed_import()
    test_retarget_broken_import_infers_name_from_dotted_or_colon_fqn()
    test_retarget_broken_import_accepts_file_path_and_rejects_undeclared_or_local()
    test_cli_verb_parses_to_flag()
    print("4/4 tests passed")
