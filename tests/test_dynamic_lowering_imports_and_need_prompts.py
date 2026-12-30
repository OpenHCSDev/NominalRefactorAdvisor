from __future__ import annotations

import textwrap
from pathlib import Path

from nominal_refactor_advisor.analysis import (
    DetectorConfig,
    analyze_detector_types,
    parse_python_module_roots,
)
from nominal_refactor_advisor.codemod_cli import snapshot_from_paths
from nominal_refactor_advisor.codemod_runtime import FindingRecipeSynthesisAttempt
from nominal_refactor_advisor.detectors._mode_bag_and_sibling_predicate import (
    ManufacturedAbsenceDetector,
)
from nominal_refactor_advisor.finding_fix import (
    FindingNeedPrompt,
    ObligationNeedPrompt,
    OwnerPickNeedPrompt,
)
from nominal_refactor_advisor.needed_input import NeededInput
from nominal_refactor_advisor.refactors.dynamic_declaration_lowering import (
    materialize_dynamic_factory_operation,
)


def test_materialize_dynamic_factory_resolves_relative_and_type_checking_without_bare_suffix_collision(
    tmp_path: Path,
) -> None:
    (tmp_path / "other_pkg").mkdir()
    (tmp_path / "other_pkg" / "__init__.py").write_text("", encoding="utf-8")
    unrelated_models = tmp_path / "other_pkg" / "models.py"
    unrelated_models.write_text(
        "from __future__ import annotations\n"
        "from dataclasses import make_dataclass\n"
        "SharedDep = make_dataclass('SharedDep', [('wrong', 'int')])\n",
        encoding="utf-8",
    )

    (tmp_path / "app" / "sub").mkdir(parents=True)
    (tmp_path / "app" / "__init__.py").write_text("", encoding="utf-8")
    (tmp_path / "app" / "sub" / "__init__.py").write_text("", encoding="utf-8")
    sibling_models = tmp_path / "app" / "sub" / "models.py"
    sibling_models.write_text(
        "from __future__ import annotations\n"
        "from dataclasses import make_dataclass\n"
        "SharedDep = make_dataclass('SharedDep', [('right', 'str')])\n",
        encoding="utf-8",
    )
    guarded_types = tmp_path / "app" / "guarded_types.py"
    guarded_types.write_text(
        "from __future__ import annotations\n"
        "from dataclasses import make_dataclass\n"
        "GuardedCap = make_dataclass('GuardedCap', [('flag', 'bool')])\n",
        encoding="utf-8",
    )
    consumer = tmp_path / "app" / "sub" / "consumer.py"
    consumer.write_text(
        "from __future__ import annotations\n"
        "from dataclasses import make_dataclass\n"
        "from typing import TYPE_CHECKING\n"
        "from .models import SharedDep\n"
        "if TYPE_CHECKING:\n"
        "    from ..guarded_types import GuardedCap\n"
        "ConsumerRec = make_dataclass('ConsumerRec', [('dep', 'SharedDep'), ('cap', 'GuardedCap')])\n",
        encoding="utf-8",
    )

    snap = snapshot_from_paths(tmp_path)
    edits = materialize_dynamic_factory_operation(str(consumer)).source_edits_from_snapshot(snap)
    touched = {Path(edit.file_path).resolve() for edit in edits}
    assert touched == {consumer.resolve(), sibling_models.resolve(), guarded_types.resolve()}
    assert unrelated_models.resolve() not in touched


def test_finding_need_prompt_distinguishes_obligation_from_owner_pick(tmp_path: Path) -> None:
    src_file = tmp_path / "pkg" / "sample.py"
    src_file.parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    src_file.write_text(
        textwrap.dedent(
            """\
            from __future__ import annotations

            def lookup_or_zero(items: dict[str, int], key: str) -> int:
                found = items.get(key)
                if found is None:
                    return 0
                return found
            """
        ),
        encoding="utf-8",
    )
    parsed = parse_python_module_roots((tmp_path,))
    findings = analyze_detector_types(
        parsed,
        DetectorConfig(),
        detector_types=(ManufacturedAbsenceDetector,),
    )
    assert findings

    record = FindingRecipeSynthesisAttempt(
        finding=findings[0],
        selector_context=None,
    ).evaluate()
    prompt = record.need_prompt
    assert isinstance(prompt, ObligationNeedPrompt)
    assert isinstance(prompt, FindingNeedPrompt)
    rendered_obligation = "\n".join(prompt.lines())
    assert "needs operation (from NRA: missing codemod operation):" in rendered_obligation
    assert "--pick owner=" not in rendered_obligation
    assert prompt.next_step.startswith("needs operation (from NRA: missing codemod operation) at ")

    owner_prompt = OwnerPickNeedPrompt.of(findings[0], (NeededInput.OWNER_PICK,), "Choose canonical owner")
    assert isinstance(owner_prompt, OwnerPickNeedPrompt)
    rendered_owner = "\n".join(owner_prompt.lines())
    assert "needs owner picks:" in rendered_owner
    assert "--pick name=..." in rendered_owner
