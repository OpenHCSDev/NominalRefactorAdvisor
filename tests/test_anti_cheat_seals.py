"""Generic unit tests for anti-cheat seal detectors (P148-P152)."""

from __future__ import annotations

import ast
from pathlib import Path

from nominal_refactor_advisor.ast_tools import ParsedModule, ParsedModuleSet
from nominal_refactor_advisor.detectors._anti_cheat_seals import (
    BaseClassVarDiscriminantOrNoopOptOutDetector,
    NominalReflectionEscapeDetector,
    PrivateAttrFreeFunctionDumpDetector,
    SilentExceptFallbackSwallowDetector,
    SingleOwnerPassthroughFacadeDetector,
)
from nominal_refactor_advisor.detectors._base import DetectorConfig


def _scan(tmp_path: Path, files: dict[str, str], detector: object) -> list[object]:
    root = tmp_path / "pkg"
    root.mkdir(parents=True, exist_ok=True)
    (root / "__init__.py").write_text("", encoding="utf-8")
    mods: list[ParsedModule] = []
    for rel, content in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        tree = ast.parse(content, filename=str(path))
        mod_name = ".".join(path.relative_to(tmp_path).with_suffix("").parts)
        mods.append(ParsedModule(path=path, module_name=mod_name, source=content, module=tree))
    module_set = ParsedModuleSet.of(mods)
    return detector.detect_focused_report_scope(module_set, DetectorConfig(), lambda _p: True)  # type: ignore[attr-defined,no-any-return]


def test_p148_single_owner_passthrough_facade(tmp_path: Path) -> None:
    bad = _scan(
        tmp_path / "bad",
        {
            "mod.py": (
                "class Engine:\n"
                "    def start(self) -> None: ...\n"
                "    def stop(self) -> None: ...\n\n"
                "class _EngineFacade:\n"
                "    def __init__(self, engine: Engine) -> None:\n"
                "        self._engine = engine\n"
                "    def run_start(self) -> None:\n"
                "        self._engine.start()\n"
                "    def run_stop(self) -> None:\n"
                "        self._engine.stop()\n\n"
                "def boot(e: Engine) -> None:\n"
                "    _EngineFacade(e).run_start()\n"
            )
        },
        SingleOwnerPassthroughFacadeDetector(),
    )
    assert len(bad) == 1

    clean = _scan(
        tmp_path / "clean",
        {
            "mod.py": (
                "class Engine:\n"
                "    def start(self) -> None: ...\n"
                "    def stop(self) -> None: ...\n\n"
                "class EngineMonitor:\n"
                "    def __init__(self, engine: Engine) -> None:\n"
                "        self._engine = engine\n"
                "        self._count = 0\n"
                "    def run_start(self) -> None:\n"
                "        self._count += 1\n"
                "        self._engine.start()\n"
                "    def run_stop(self) -> None:\n"
                "        self._count += 1\n"
                "        self._engine.stop()\n"
            )
        },
        SingleOwnerPassthroughFacadeDetector(),
    )
    assert len(clean) == 0


def test_p149_private_attr_free_function_dump(tmp_path: Path) -> None:
    bad = _scan(
        tmp_path / "bad",
        {
            "mod.py": (
                "class Vault:\n"
                "    def __init__(self) -> None:\n"
                "        self._items: list[str] = []\n"
                "        self._locked: bool = False\n\n"
                "def peek_items(v: Vault) -> int:\n"
                "    return len(v._items)\n\n"
                "def clear_items(v: Vault) -> None:\n"
                "    v._items.clear()\n\n"
                "def force_unlock(v: Vault) -> None:\n"
                "    v._locked = False\n"
            )
        },
        PrivateAttrFreeFunctionDumpDetector(),
    )
    assert len(bad) == 1

    clean = _scan(
        tmp_path / "clean",
        {
            "mod.py": (
                "class Vault:\n"
                "    def count(self) -> int: return 0\n"
                "    def clear(self) -> None: ...\n"
                "    def unlock(self) -> None: ...\n\n"
                "def peek_items(v: Vault) -> int: return v.count()\n"
                "def clear_items(v: Vault) -> None: v.clear()\n"
                "def force_unlock(v: Vault) -> None: v.unlock()\n"
            )
        },
        PrivateAttrFreeFunctionDumpDetector(),
    )
    assert len(clean) == 0


def test_p150_nominal_reflection_escape(tmp_path: Path) -> None:
    bad = _scan(
        tmp_path / "bad",
        {
            "mod.py": (
                "class Packet:\n"
                "    seq: int = 0\n\n"
                "def read_seq(pkt: Packet) -> int:\n"
                "    if hasattr(pkt, 'seq'):\n"
                "        return int(getattr(pkt, 'seq', 0))\n"
                "    return 0\n"
            )
        },
        NominalReflectionEscapeDetector(),
    )
    assert len(bad) == 2

    clean = _scan(
        tmp_path / "clean",
        {
            "mod.py": (
                "class Packet:\n"
                "    seq: int = 0\n\n"
                "def read_seq(pkt: Packet) -> int:\n"
                "    return pkt.seq\n"
            )
        },
        NominalReflectionEscapeDetector(),
    )
    assert len(clean) == 0


def test_p151_silent_except_fallback_swallow(tmp_path: Path) -> None:
    bad = _scan(
        tmp_path / "bad",
        {
            "mod.py": (
                "class Codec:\n"
                "    @classmethod\n"
                "    def member_named(cls, name: str) -> str:\n"
                "        return name\n\n"
                "def decode_quiet(raw: str) -> str | None:\n"
                "    try:\n"
                "        return Codec.member_named(raw)\n"
                "    except KeyError:\n"
                "        return None\n\n"
                "def compute_quiet(x: int) -> int:\n"
                "    try:\n"
                "        return 100 // x\n"
                "    except Exception:\n"
                "        return 0\n"
            )
        },
        SilentExceptFallbackSwallowDetector(),
    )
    assert len(bad) == 2

    clean = _scan(
        tmp_path / "clean",
        {
            "mod.py": (
                "import logging\n"
                "logger = logging.getLogger(__name__)\n\n"
                "def close_quiet(handle) -> None:\n"
                "    try:\n"
                "        handle.close()\n"
                "    except Exception:\n"
                "        pass\n\n"
                "def compute_logged(x: int) -> int:\n"
                "    try:\n"
                "        return 100 // x\n"
                "    except ZeroDivisionError:\n"
                "        logger.warning('zero')\n"
                "        return 0\n"
            )
        },
        SilentExceptFallbackSwallowDetector(),
    )
    assert len(clean) == 0


def test_p152_base_classvar_discriminant_or_noop_optout(tmp_path: Path) -> None:
    bad = _scan(
        tmp_path / "bad",
        {
            "mod.py": (
                "from typing import ClassVar\n\n"
                "class Job:\n"
                "    mode: ClassVar[str] = 'strict'\n"
                "    def enforce(self, x: int) -> None:\n"
                "        if x < 0:\n"
                "            raise ValueError('neg')\n\n"
                "class RelaxedJob(Job):\n"
                "    mode: ClassVar[str] = 'skip'\n"
                "    def enforce(self, x: int) -> None:\n"
                "        pass\n\n"
                "def run_job(j: Job) -> None:\n"
                "    if j.mode == 'skip':\n"
                "        return\n"
                "    j.enforce(1)\n"
            )
        },
        BaseClassVarDiscriminantOrNoopOptOutDetector(),
    )
    assert len(bad) == 2

    clean = _scan(
        tmp_path / "clean",
        {
            "mod.py": (
                "class Job:\n"
                "    def enforce(self, x: int) -> None:\n"
                "        if x < 0:\n"
                "            raise ValueError('neg')\n\n"
                "class StrictJob(Job):\n"
                "    def enforce(self, x: int) -> None:\n"
                "        if x <= 0:\n"
                "            raise ValueError('non-pos')\n"
            )
        },
        BaseClassVarDiscriminantOrNoopOptOutDetector(),
    )
    assert len(clean) == 0


def test_p148_facade_counts_constructor_assignments_and_inherited_dataclass_fields(
    tmp_path: Path,
) -> None:
    ctor_state = _scan(
        tmp_path / "ctor_state",
        {
            "mod.py": (
                "class Rows:\n"
                "    def weight_terms(self, w: object) -> object: return w\n"
                "    def readings(self, w: object) -> object: return w\n\n"
                "class DeferredResult:\n"
                "    def __init__(self, total: object, rows: Rows, weights: object) -> None:\n"
                "        self.total = total\n"
                "        self._rows = rows\n"
                "        self._weights = weights\n"
                "    def weight_terms(self) -> object:\n"
                "        return self._rows.weight_terms(self._weights)\n"
                "    def readings(self) -> object:\n"
                "        return self._rows.readings(self._weights)\n"
            )
        },
        SingleOwnerPassthroughFacadeDetector(),
    )
    assert len(ctor_state) == 1
    assert "no independent state" not in ctor_state[0].summary
    assert "`total`" in ctor_state[0].summary
    assert "`_weights`" in ctor_state[0].summary

    inherited_dc = _scan(
        tmp_path / "inherited_dc",
        {
            "mod.py": (
                "from dataclasses import dataclass\n\n"
                "class Engine:\n"
                "    def start(self) -> None: ...\n"
                "    def stop(self) -> None: ...\n\n"
                "@dataclass\n"
                "class BaseCarrier:\n"
                "    messages: str\n\n"
                "@dataclass\n"
                "class ChildFacade(BaseCarrier):\n"
                "    engine: Engine\n"
                "    def run_start(self) -> None:\n"
                "        self.engine.start()\n"
                "    def run_stop(self) -> None:\n"
                "        self.engine.stop()\n"
            )
        },
        SingleOwnerPassthroughFacadeDetector(),
    )
    assert len(inherited_dc) == 1
    assert "no independent state" not in inherited_dc[0].summary
    assert "`messages`" in inherited_dc[0].summary

    inherited_over_cap = _scan(
        tmp_path / "inherited_over_cap",
        {
            "mod.py": (
                "from dataclasses import dataclass\n\n"
                "class Engine:\n"
                "    def start(self) -> None: ...\n"
                "    def stop(self) -> None: ...\n\n"
                "@dataclass\n"
                "class RichBase:\n"
                "    a: int\n"
                "    b: int\n"
                "    c: int\n\n"
                "@dataclass\n"
                "class RichChild(RichBase):\n"
                "    engine: Engine\n"
                "    def run_start(self) -> None:\n"
                "        self.engine.start()\n"
                "    def run_stop(self) -> None:\n"
                "        self.engine.stop()\n"
            )
        },
        SingleOwnerPassthroughFacadeDetector(),
    )
    assert len(inherited_over_cap) == 0
