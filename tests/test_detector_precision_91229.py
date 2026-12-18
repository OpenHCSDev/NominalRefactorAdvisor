"""Regression tests for 91229: thin_leaf_creation ADT precision & duplicate_class certification."""

from __future__ import annotations

import ast
from pathlib import Path

from nominal_refactor_advisor.ast_tools import ParsedModule, parse_python_modules
from nominal_refactor_advisor.class_overlap import ClassOverlapShape, ClassOverlapVerdicts
from nominal_refactor_advisor.class_index import (
    CompactClassFamilyIndex,
    CompactModuleClassProjectionFamily,
)
from nominal_refactor_advisor.diff_compression_gate import ChangedCodeSizeDelta


def _parsed(tmp_path: Path, rel: str, source: str) -> ParsedModule:
    path = tmp_path / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source, encoding="utf-8")
    return ParsedModule(
        path=path,
        module_name=rel.removesuffix(".py").replace("/", "."),
        module=ast.parse(source),
        source=source,
    )


def _delta(added_classes: tuple[tuple[str, str, int], ...], class_delta: int = 1) -> ChangedCodeSizeDelta:
    return ChangedCodeSizeDelta(
        loc_delta=6,
        ast_node_delta=20,
        class_delta=class_delta,
        added_classes=added_classes,
    )


def test_thin_leaf_creation_skips_heterogeneous_behavioral_control_family_91229(tmp_path: Path) -> None:
    """UseSessionName in a TurnInboxItem(ABC) sum family with disjoint payload domains is not classitis."""
    src = """
from abc import ABC
from dataclasses import dataclass

class TurnInboxItem(ABC):
    def carried_inputs(self) -> tuple[str, ...]:
        return ()

@dataclass(frozen=True)
class InputRequest(TurnInboxItem):
    input_id: str
    content: str
    when_busy: str

    def carried_inputs(self) -> tuple[str, ...]:
        return (self.input_id,)

@dataclass(frozen=True)
class SendNow(TurnInboxItem):
    input_ids: tuple[str, ...]

@dataclass(frozen=True)
class UseSettings(TurnInboxItem):
    model: str
    thinking_level: str
    context_window: int

@dataclass(frozen=True)
class ClearQueuedInputs(TurnInboxItem):
    input_ids: tuple[str, ...]

@dataclass(frozen=True)
class UseSessionName(TurnInboxItem):
    name: str
"""
    mod = _parsed(tmp_path, "pkg/turn_inbox.py", src)
    records = _delta((("pkg/turn_inbox.py", "UseSessionName", 30),), class_delta=1).detect_thin_leaf_creation(
        repo_root=tmp_path,
        head_modules=(mod,),
    )
    assert records == ()


def test_thin_leaf_creation_skips_distinct_rpc_payload_and_unit_leaves_91229(tmp_path: Path) -> None:
    """SetSessionName and empty unit variants in a heterogeneous RPC command family are factored ADTs."""
    src = """
from dataclasses import dataclass

class PiCommand:
    family_discriminator = "type"

    def wire_name(self) -> str:
        return type(self).__name__

@dataclass(frozen=True)
class InterruptSteering(PiCommand):
    input_ids: tuple[str, ...]

    def accepted(self) -> bool:
        return bool(self.input_ids)

@dataclass(frozen=True)
class SetSteeringMode(PiCommand):
    mode: str

@dataclass(frozen=True)
class ClearQueue(PiCommand):
    input_ids: tuple[str, ...]

@dataclass(frozen=True)
class ExtensionUiResponse(PiCommand):
    cancelled: bool
    confirmed: bool
    value: str

@dataclass(frozen=True)
class SetSessionName(PiCommand):
    name: str

@dataclass(frozen=True)
class ResetSession(PiCommand):
    pass
"""
    mod = _parsed(tmp_path, "pkg/pi_commands.py", src)
    records = _delta(
        (
            ("pkg/pi_commands.py", "SetSessionName", 30),
            ("pkg/pi_commands.py", "ResetSession", 34),
        ),
        class_delta=2,
    ).detect_thin_leaf_creation(
        repo_root=tmp_path,
        head_modules=(mod,),
    )
    assert records == ()


def test_thin_leaf_creation_still_flags_homogeneous_flat_leaves_91229(tmp_path: Path) -> None:
    """Pure flat tag-only or same-schema thin leaves still trigger thin_leaf_creation."""
    src = """
from dataclasses import dataclass

class TagBase:
    pass

@dataclass(frozen=True)
class TagA(TagBase):
    pass

@dataclass(frozen=True)
class TagB(TagBase):
    pass

@dataclass(frozen=True)
class TagC(TagBase):
    pass

@dataclass(frozen=True)
class TagD(TagBase):
    pass

@dataclass(frozen=True)
class TagE(TagBase):
    pass
"""
    mod = _parsed(tmp_path, "pkg/tags.py", src)
    records = _delta((("pkg/tags.py", "TagE", 24),), class_delta=1).detect_thin_leaf_creation(
        repo_root=tmp_path,
        head_modules=(mod,),
    )
    assert len(records) == 1
    assert records[0].symbol == "TagE"


def test_duplicate_class_rejects_uncalibrated_half_score_and_inherited_spelling_coincidence_91229(
    tmp_path: Path,
) -> None:
    """Shared `name: str` + inherited `family_discriminator = 'type'` across separate families must not certify."""
    cmd_mod = _parsed(
        tmp_path,
        "app/execution/pi_commands.py",
        """
from dataclasses import dataclass

class PiCommand:
    family_discriminator = "type"

@dataclass(frozen=True)
class SetSessionName(PiCommand):
    name: str
""",
    )
    rule_mod = _parsed(
        tmp_path,
        "app/team/rule_file.py",
        """
from dataclasses import dataclass
from pathlib import Path
from app.execution.pi_commands import PiCommand

@dataclass(frozen=True)
class RuleFile:
    family_discriminator = "type"
    name: str
    description: str
    body: str
    path: Path

    def render(self) -> str:
        return f"{self.name}: {self.body}"

_REF = PiCommand
""",
    )
    del cmd_mod, rule_mod
    modules = parse_python_modules(tmp_path)
    projs = tuple(x for m in modules for x in CompactModuleClassProjectionFamily.collect(m))
    verdicts = ClassOverlapVerdicts(projs, CompactClassFamilyIndex.from_modules(modules))
    dup_candidates = [
        c for c in verdicts.reportable_candidates if c.shape is ClassOverlapShape.DUPLICATE_CLASS
    ]
    assert dup_candidates == []


def test_duplicate_class_still_certifies_positive_concept_evidence_91229(tmp_path: Path) -> None:
    """Two classes sharing concrete methods and fields with positive log-odds still certify."""
    mod_a = _parsed(
        tmp_path,
        "app/a.py",
        """
from dataclasses import dataclass

@dataclass(frozen=True)
class AlphaPayload:
    name: str
    code: int

    def label(self) -> str:
        return f"{self.name}:{self.code}"
""",
    )
    mod_b = _parsed(
        tmp_path,
        "app/b.py",
        """
from dataclasses import dataclass

@dataclass(frozen=True)
class BetaPayload:
    name: str
    code: int

    def label(self) -> str:
        return f"{self.name}:{self.code}"
""",
    )
    del mod_a, mod_b
    modules = parse_python_modules(tmp_path)
    projs = tuple(x for m in modules for x in CompactModuleClassProjectionFamily.collect(m))
    verdicts = ClassOverlapVerdicts(projs, CompactClassFamilyIndex.from_modules(modules))
    dup_candidates = [
        c for c in verdicts.reportable_candidates if c.shape is ClassOverlapShape.DUPLICATE_CLASS
    ]
    assert len(dup_candidates) == 1
    assert dup_candidates[0].log_odds > 0.0
