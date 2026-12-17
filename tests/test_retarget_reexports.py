from __future__ import annotations

import ast
from pathlib import Path
import textwrap
import pytest

from nominal_refactor_advisor.codemod_cli import (
    retarget_reexports_operation,
    run_codemod,
)


def _write(root: Path, rel: str, text: str) -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(text).lstrip("\n"), encoding="utf-8")
    return path


def test_retarget_reexports_splits_mixed_imports_and_prunes_unused_source(tmp_path: Path) -> None:
    _write(tmp_path, "pkg/__init__.py", "")
    _write(
        tmp_path,
        "pkg/owner.py",
        """
        class ExecutedStepRecord:
            pass
        """,
    )
    live = _write(
        tmp_path,
        "pkg/live.py",
        """
        from pkg.owner import ExecutedStepRecord


        class InstalledStudent:
            pass


        class ProgrammedModel:
            pass
        """,
    )
    pure = _write(
        tmp_path,
        "pkg/pure_consumer.py",
        """
        from pkg.live import ExecutedStepRecord


        def make_step() -> ExecutedStepRecord:
            return ExecutedStepRecord()
        """,
    )
    mixed = _write(
        tmp_path,
        "pkg/mixed_consumer.py",
        """
        from pkg.live import (
            ExecutedStepRecord,
            InstalledStudent,
            ProgrammedModel,
        )


        def build() -> tuple[ExecutedStepRecord, InstalledStudent, ProgrammedModel]:
            return ExecutedStepRecord(), InstalledStudent(), ProgrammedModel()
        """,
    )
    aliased = _write(
        tmp_path,
        "pkg/aliased_consumer.py",
        """
        from pkg.live import ExecutedStepRecord as StepRec, InstalledStudent


        def build() -> tuple[StepRec, InstalledStudent]:
            return StepRec(), InstalledStudent()
        """,
    )
    local = _write(
        tmp_path,
        "pkg/local_consumer.py",
        """
        def build() -> object:
            from pkg.live import ExecutedStepRecord, InstalledStudent
            return ExecutedStepRecord(), InstalledStudent()
        """,
    )

    result = run_codemod(
        retarget_reexports_operation(live, candidate_names=("ExecutedStepRecord",)),
        paths=(tmp_path,),
        apply=True,
    )
    assert result.applied

    assert "ExecutedStepRecord" not in live.read_text(encoding="utf-8")
    assert "class InstalledStudent:" in live.read_text(encoding="utf-8")

    pure_text = pure.read_text(encoding="utf-8")
    assert "from pkg.owner import ExecutedStepRecord" in pure_text
    assert "pkg.live" not in pure_text

    mixed_text = mixed.read_text(encoding="utf-8")
    assert "from pkg.owner import ExecutedStepRecord" in mixed_text
    assert "InstalledStudent" in mixed_text
    assert "ProgrammedModel" in mixed_text
    assert "from pkg.live import" in mixed_text
    mixed_imports = {
        stmt.module: {alias.name for alias in stmt.names}
        for stmt in ast.parse(mixed_text).body
        if isinstance(stmt, ast.ImportFrom)
    }
    assert mixed_imports == {
        "pkg.live": {"InstalledStudent", "ProgrammedModel"},
        "pkg.owner": {"ExecutedStepRecord"},
    }

    aliased_text = aliased.read_text(encoding="utf-8")
    assert "from pkg.owner import ExecutedStepRecord as StepRec" in aliased_text
    assert "from pkg.live import InstalledStudent" in aliased_text

    local_text = local.read_text(encoding="utf-8")
    assert "from pkg.owner import ExecutedStepRecord" in local_text
    assert "from pkg.live import InstalledStudent" in local_text


def test_retarget_reexports_keeps_source_import_when_used_locally(tmp_path: Path) -> None:
    _write(tmp_path, "pkg/__init__.py", "")
    _write(
        tmp_path,
        "pkg/owner.py",
        """
        class ExecutedStepRecord:
            pass
        """,
    )
    live = _write(
        tmp_path,
        "pkg/live.py",
        """
        from pkg.owner import ExecutedStepRecord


        class InstalledStudent:
            def latest(self) -> ExecutedStepRecord:
                return ExecutedStepRecord()
        """,
    )
    consumer = _write(
        tmp_path,
        "pkg/consumer.py",
        """
        from pkg.live import ExecutedStepRecord, InstalledStudent


        def use() -> tuple[ExecutedStepRecord, InstalledStudent]:
            return ExecutedStepRecord(), InstalledStudent()
        """,
    )

    result = run_codemod(
        retarget_reexports_operation(live, candidate_names=("ExecutedStepRecord",)),
        paths=(tmp_path,),
        apply=True,
    )
    assert result.applied
    assert "from pkg.owner import ExecutedStepRecord" in live.read_text(encoding="utf-8")
    consumer_text = consumer.read_text(encoding="utf-8")
    assert "from pkg.owner import ExecutedStepRecord" in consumer_text
    assert "from pkg.live import InstalledStudent" in consumer_text


def test_retarget_reexports_follows_transitive_chain_and_honors_keep_source(tmp_path: Path) -> None:
    _write(tmp_path, "pkg/__init__.py", "")
    _write(
        tmp_path,
        "pkg/owner.py",
        """
        class ExecutedStepRecord:
            pass
        """,
    )
    _write(
        tmp_path,
        "pkg/mid.py",
        """
        from pkg.owner import ExecutedStepRecord
        """,
    )
    live = _write(
        tmp_path,
        "pkg/live.py",
        """
        from pkg.mid import ExecutedStepRecord


        class LocalThing:
            pass
        """,
    )
    consumer = _write(
        tmp_path,
        "pkg/consumer.py",
        """
        from pkg.live import ExecutedStepRecord, LocalThing


        def use() -> tuple[ExecutedStepRecord, LocalThing]:
            return ExecutedStepRecord(), LocalThing()
        """,
    )

    result = run_codemod(
        retarget_reexports_operation(
            live,
            candidate_names=("ExecutedStepRecord",),
            prune_source=False,
        ),
        paths=(tmp_path,),
        apply=True,
    )
    assert result.applied
    assert "from pkg.mid import ExecutedStepRecord" in live.read_text(encoding="utf-8")
    consumer_text = consumer.read_text(encoding="utf-8")
    assert "from pkg.owner import ExecutedStepRecord" in consumer_text
    assert "from pkg.live import LocalThing" in consumer_text


def test_retarget_reexports_auto_discovers_and_refuses_explicit_local_symbol(tmp_path: Path) -> None:
    _write(tmp_path, "pkg/__init__.py", "")
    _write(
        tmp_path,
        "pkg/owner.py",
        """
        class ExecutedStepRecord:
            pass
        """,
    )
    live = _write(
        tmp_path,
        "pkg/live.py",
        """
        from pathlib import Path
        from pkg.owner import ExecutedStepRecord


        class LocalThing:
            root: Path
        """,
    )
    consumer = _write(
        tmp_path,
        "pkg/consumer.py",
        """
        from pkg.live import ExecutedStepRecord, LocalThing


        def use() -> tuple[ExecutedStepRecord, LocalThing]:
            return ExecutedStepRecord(), LocalThing()
        """,
    )

    with pytest.raises(ValueError, match="declared locally"):
        run_codemod(
            retarget_reexports_operation(live, candidate_names=("LocalThing",)),
            paths=(tmp_path,),
            apply=False,
        )

    result = run_codemod(
        retarget_reexports_operation(live),
        paths=(tmp_path,),
        apply=True,
    )
    assert result.applied
    assert "from pathlib import Path" in live.read_text(encoding="utf-8")
    assert "ExecutedStepRecord" not in live.read_text(encoding="utf-8")
    consumer_text = consumer.read_text(encoding="utf-8")
    assert "from pkg.owner import ExecutedStepRecord" in consumer_text
    assert "from pkg.live import LocalThing" in consumer_text
