"""Audit measures catch __dict__ and vars() evasions of frozen writes and named access."""

from __future__ import annotations

import subprocess
from collections.abc import Callable
from concurrent.futures import Executor, ThreadPoolExecutor
from pathlib import Path

from nominal_refactor_advisor.audit.identity import DeclaredSpellings, IdentityReading
from nominal_refactor_advisor.audit.project import Project, StoredFormat
from nominal_refactor_advisor.audit.source_measures import FrozenFieldWrite


class _ProbeProject(Project[object]):
    def pool(self, workers: int) -> Executor:
        return ThreadPoolExecutor(max_workers=workers)

    def run(
        self, command: tuple[str, ...], *, cwd: Path, env: dict[str, str], timeout: float
    ) -> subprocess.CompletedProcess[bytes]:
        return subprocess.run(command, cwd=cwd, env=env, timeout=timeout, capture_output=True, check=False)

    def lock_owners(self) -> tuple[str, ...]:
        return ()

    def lock_functions(self) -> frozenset[str]:
        return frozenset()

    def absence_boundaries(self) -> tuple[Callable[..., object], ...]:
        return ()

    def mechanism_modules(self) -> frozenset[Path]:
        return frozenset()

    def selecting_calls(self) -> frozenset[str]:
        return frozenset()

    def stored_formats(self, ref: str, root: str, changed: set[str]) -> dict[str, StoredFormat]:
        return {}

    def carried(self, base: str, head: str) -> bool:
        return False

    def guard_roots(self) -> frozenset[str]:
        return frozenset()

    def failing_guards(self, commit: str) -> frozenset[type[object]]:
        return frozenset()

    def guard_sites(self, head: str, guard: type[object]) -> tuple[str, ...]:
        return ()

    def cache_directory(self) -> Path:
        return self.path / ".cache"

    def source_roots(self) -> tuple[Path, ...]:
        return (self.path,)


def test_frozen_field_write_flags_out_of_post_init_namespace_dict_mutations(tmp_path: Path) -> None:
    project = _ProbeProject(tmp_path)
    source = (
        "from dataclasses import dataclass\n\n"
        "@dataclass(frozen=True)\n"
        "class Sample:\n"
        "    value: int\n"
        "    def __post_init__(self) -> None:\n"
        "        object.__setattr__(self, 'value', 1)\n"
        "        self.__dict__['value'] = 2\n"
        "        vars(self).update({'value': 3})\n"
        "    def bypass(self, other: Sample) -> None:\n"
        "        self.__dict__.update({'value': 4})\n"
        "        vars(self).setdefault('value', 5)\n"
        "        other.__dict__['value'] = 6\n"
        "        del vars(other)['value']\n"
    ).encode("utf-8")
    assert FrozenFieldWrite.lines(project, source, "pkg/sample.py") == [11, 12, 13, 14]


def test_declared_spellings_flags_namespace_dict_string_literal_lookups(tmp_path: Path) -> None:
    project = _ProbeProject(tmp_path)
    source = (
        "def inspect_member(item: object, key: str) -> object:\n"
        "    if '__setattr__' not in type(item).__dict__:\n"
        "        return item.__dict__.get('cached')\n"
        "    if 'slot_field' in vars(item):\n"
        "        return vars(item)['slot_field']\n"
        "    return item.__dict__[key]\n"
    ).encode("utf-8")
    declarations = {"pkg/sample.py": DeclaredSpellings.declarations(project, "pkg/sample.py", source)}
    spellings = DeclaredSpellings.read(declarations)
    sites = spellings.sites(project, source, "pkg/sample.py")
    assert [(site.line, site.spelling, site.reading) for site in sites] == [
        (2, "__setattr__", IdentityReading.NAMED_ACCESS),
        (3, "cached", IdentityReading.NAMED_ACCESS),
        (4, "slot_field", IdentityReading.NAMED_ACCESS),
        (5, "slot_field", IdentityReading.NAMED_ACCESS),
    ]
