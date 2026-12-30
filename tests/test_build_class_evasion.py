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


def test_type_dunder_new_and_member_injecting_metaclass_synthesis_are_caught(tmp_path: Path) -> None:
    records = _dynamic_factory_records(
        tmp_path,
        """class BaseError(Exception):
    pass

def launder_via_type_new(bases: tuple[type, ...]) -> type:
    return type.__new__(type, f"Fake{len(bases)}", (BaseError, *bases), {})

class LaunderingMeta(type):
    def __new__(mcls, name: str, bases: tuple[type, ...], ns: dict[str, object]) -> type:
        return super().__new__(mcls, name, bases, ns)

    def synthesize_with_members(cls, bases: tuple[type, ...]) -> type:
        return super().__new__(cls.__class__, f"Injected{cls.__name__}", (cls, *bases), {"x": 1})

    def synthesize_constant_name(cls, bases: tuple[type, ...]) -> type:
        return super().__new__(cls.__class__, "StaticHiddenClass", (cls, *bases), {})

class ProjectedCarrierMeta(type):
    def project_mro(cls, minimal: tuple[type, ...], suffix: str) -> type:
        return super().__new__(cls.__class__, f"{cls.__name__}_{suffix}", (cls, *minimal), {})
""",
    )
    lines = {line for _, _, line in records}
    assert 5 in lines   # type.__new__ outside metaclass caught even with empty dict & *bases
    assert 9 not in lines  # legitimate metaclass def __new__ executing class statements
    assert 12 in lines  # metaclass super().__new__ injecting members caught
    assert 15 in lines  # metaclass super().__new__ synthesizing literal class name caught
    assert 19 not in lines  # empty-body C3 MRO boundary projection on metaclass allowed
