"""Tests for explicit source-module observer admission during symbol moves (#93876/#94002)."""

from __future__ import annotations

from pathlib import Path

import pytest

from nominal_refactor_advisor.codemod_preflight import CodemodPlanPreflightError
from nominal_refactor_advisor.codemod import (
    RelocateSymbolClosureToNewModuleOperation,
    SourceRewriteTarget,
    extract_symbol_closure,
    run_codemod,
)


def _write_repo(tmp_path: Path, *, mixed_observer: bool = False) -> tuple[Path, Path, Path, Path]:
    (tmp_path / "serving").mkdir()
    (tmp_path / "serving" / "__init__.py").write_text("", encoding="utf-8")
    source_path = tmp_path / "serving" / "panes_sidecar.py"
    source_path.write_text(
        """\
def _helper(text: str) -> str:
    return text.strip()


def typed(text: str) -> str:
    return _helper(text)


class RemainingSidecar:
    pass
""",
        encoding="utf-8",
    )

    (tmp_path / "practice").mkdir()
    (tmp_path / "practice" / "__init__.py").write_text("", encoding="utf-8")
    observer_path = tmp_path / "practice" / "code_tasks.py"
    extra_call = "\nSAMPLE = panes_sidecar.typed(\'hi\')\n" if mixed_observer else ""
    observer_path.write_text(
        f"""\
from types import ModuleType
from serving import panes_sidecar

MODULES: tuple[ModuleType, ...] = (
    panes_sidecar,
){extra_call}
""",
        encoding="utf-8",
    )

    caller_path = tmp_path / "serving" / "caller.py"
    caller_path.write_text(
        """\
from serving.panes_sidecar import typed

VALUE = typed("ok")
""",
        encoding="utf-8",
    )

    dest_path = tmp_path / "serving" / "keys.py"
    return source_path, dest_path, observer_path, caller_path


def test_relocate_closure_rejects_unadmitted_module_observer_with_actionable_hint(
    tmp_path: Path,
) -> None:
    source_path, dest_path, observer_path, _caller_path = _write_repo(tmp_path)

    with pytest.raises(CodemodPlanPreflightError) as exc_info:
        run_codemod(
            RelocateSymbolClosureToNewModuleOperation(
                target=SourceRewriteTarget(file_path=source_path.as_posix()),
                destination_path=dest_path.as_posix(),
                root_symbol_qualnames=("typed",),
                maximum_moved_symbol_count=8,
            ),
            paths=tmp_path,
            apply=False,
        )

    message = str(exc_info.value)
    assert f"{observer_path.as_posix()}:5 uses the source module object" in message
    assert "allow_source_module_observers=" in message
    assert "--allow-source-module-observer" in message


@pytest.mark.parametrize(
    "observer_spec",
    [
        "practice/code_tasks.py:5",
        "practice/code_tasks.py",
        "practice.code_tasks",
        "practice.code_tasks:5",
    ],
)
def test_relocate_closure_admits_explicit_module_observer_and_preserves_import(
    tmp_path: Path,
    observer_spec: str,
) -> None:
    source_path, dest_path, observer_path, caller_path = _write_repo(tmp_path)

    result = extract_symbol_closure(
        source_path,
        dest_path,
        roots=("typed",),
        allow_source_module_observers=(observer_spec,),
        paths=tmp_path,
        apply=True,
    )

    assert result.applied is True
    assert dest_path.exists()
    assert "def typed(" in dest_path.read_text(encoding="utf-8")
    assert "def _helper(" in dest_path.read_text(encoding="utf-8")
    assert "class RemainingSidecar" in source_path.read_text(encoding="utf-8")
    assert "def typed(" not in source_path.read_text(encoding="utf-8")
    assert "from serving.keys import typed" in caller_path.read_text(encoding="utf-8")
    observer_text = observer_path.read_text(encoding="utf-8")
    assert "from serving import panes_sidecar" in observer_text
    assert "panes_sidecar," in observer_text


def test_relocate_closure_admitted_observer_also_rewrites_moved_attr_reads(
    tmp_path: Path,
) -> None:
    source_path, dest_path, observer_path, _caller_path = _write_repo(
        tmp_path, mixed_observer=True
    )

    result = run_codemod(
        RelocateSymbolClosureToNewModuleOperation(
            target=SourceRewriteTarget(file_path=source_path.as_posix()),
            destination_path=dest_path.as_posix(),
            root_symbol_qualnames=("typed",),
                maximum_moved_symbol_count=8,
            allow_source_module_observers=(f"{observer_path.as_posix()}:5",),
        ),
        paths=tmp_path,
        apply=True,
    )

    assert result.applied is True
    observer_text = observer_path.read_text(encoding="utf-8")
    assert "from serving import panes_sidecar" in observer_text
    assert "from serving.keys import typed" in observer_text
    assert "panes_sidecar," in observer_text
    assert "SAMPLE = typed(" in observer_text


def test_relocate_closure_rejects_wrong_observer_line_number(tmp_path: Path) -> None:
    source_path, dest_path, _observer_path, _caller_path = _write_repo(tmp_path)

    with pytest.raises(CodemodPlanPreflightError, match="uses the source module object"):
        extract_symbol_closure(
            source_path,
            dest_path,
            roots=("typed",),
            allow_source_module_observers=("practice/code_tasks.py:99",),
            paths=tmp_path,
            apply=False,
        )


def test_observer_matcher_accepts_exact_and_relative_specs_and_rejects_suffix_collision() -> None:
    from nominal_refactor_advisor.refactors.module_move_redirects import _SourceModuleObjectReads

    assert _SourceModuleObjectReads._is_admitted_observer(
        "/repo/practice/code_tasks.py", 77, "practice.code_tasks", ("practice/code_tasks.py:77",)
    )
    assert _SourceModuleObjectReads._is_admitted_observer(
        "/repo/practice/code_tasks.py", 77, "practice.code_tasks", ("practice.code_tasks",)
    )
    assert not _SourceModuleObjectReads._is_admitted_observer(
        "/repo/practice/code_tasks.py", 77, "practice.code_tasks", ("practice/code_tasks.py:78",)
    )
    assert not _SourceModuleObjectReads._is_admitted_observer(
        "/repo/practice/code_tasks.py", 77, "practice.code_tasks", ("tasks.py",)
    )
