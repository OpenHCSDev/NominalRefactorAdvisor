from __future__ import annotations

import ast
from pathlib import Path

from nominal_refactor_advisor.detectors._anti_cheat_seals import (
    ParsedModule,
    _anti_cheat_seals_module_family_collect,
)


def _dynamic_factory_records(tmp_path: Path, source: str) -> list[tuple[str, str, int]]:
    mod = tmp_path / "sample_mod.py"
    mod.write_text(source, encoding="utf-8")
    parsed = ParsedModule(
        path=mod,
        module_name="sample_mod",
        module=ast.parse(source, filename=str(mod)),
        source=source,
    )
    (proj,) = _anti_cheat_seals_module_family_collect(parsed)
    return [(r.factory_name, r.synthesized_name, r.location.line) for r in proj.dynamic_class_factories]


def test_builtins_build_class_evasion_is_caught(tmp_path: Path) -> None:
    records = _dynamic_factory_records(
        tmp_path,
        """import builtins

class BaseError(Exception):
    pass

def launder_build_class() -> type[BaseError]:
    return builtins.__build_class__(lambda: None, "LaunderedA", BaseError)
""",
    )
    assert ("__build_class__", "LaunderedA", 7) in records
