"""Inherited versus hand-wired adoption in `nra query adoption-matrix`."""

import json
from pathlib import Path

from nominal_refactor_advisor.adoption_reach import (
    Adoption,
    ClassGraph,
    ConsumerUnit,
    UnitReach,
)
from nominal_refactor_advisor.query import run_query_argv

OWNERS = '''
class EnvelopeCapability:
    def size(self) -> int:
        return 4


class EnvelopeController:
    def step(self) -> int:
        return 1


class TrainerBase(EnvelopeCapability):
    def run(self) -> int:
        return self.size()
'''
LOOPED = '''
from pkg.owners import EnvelopeController, TrainerBase


class LoopedTrainer(TrainerBase, EnvelopeController):
    pass
'''
VISION = '''
from pkg.owners import EnvelopeController


class VisionTrainer:
    def __init__(self) -> None:
        self.envelope = EnvelopeController()
'''
ROUTER = '''
from pkg.looped import LoopedTrainer


def main() -> int:
    return LoopedTrainer().run()
'''
CONFIDENCE = '''
class ConfidenceTrainer:
    def run(self) -> int:
        return 0
'''


def _repository(tmp_path: Path) -> Path:
    package = tmp_path / "pkg"
    package.mkdir()
    (package / "__init__.py").write_text("")
    for name, source in (
        ("owners", OWNERS),
        ("looped", LOOPED),
        ("vision", VISION),
        ("router", ROUTER),
        ("confidence", CONFIDENCE),
    ):
        (package / f"{name}.py").write_text(source)
    return tmp_path


def _matrix(tmp_path: Path, capsys, *extra: str) -> dict:
    root = _repository(tmp_path)
    code = run_query_argv(
        (
            "adoption-matrix",
            str(root),
            "--no-cache",
            "--json",
            "--capabilities",
            "*Capability,*Controller",
            *(
                argument
                for name in ("looped", "vision", "router", "confidence")
                for argument in ("--consumer-entry", f"pkg/{name}.py")
            ),
            *extra,
        )
    )
    assert code == 0
    return json.loads(capsys.readouterr().out)


def _cells(payload: dict) -> dict[str, dict[str, str]]:
    return {row["capability"]: row["cells"] for row in payload["adoption_cells"]}


def test_cells_separate_inheritance_from_hand_wiring(tmp_path, capsys):
    cells = _cells(_matrix(tmp_path, capsys))
    assert cells["EnvelopeController"] == {
        "looped": "inherits",
        "vision": "by hand",
        "router": "1 hop",
        "confidence": "–",
    }
    assert cells["EnvelopeCapability"] == {
        "looped": "inherits",
        "vision": "–",
        "router": "1 hop",
        "confidence": "–",
    }


def test_only_a_class_inherited_by_one_consumer_and_hand_wired_by_another_is_listed(tmp_path, capsys):
    payload = _matrix(tmp_path, capsys)
    assert [row["capability"] for row in payload["hand_wired_beside_inheritors"]] == [
        "EnvelopeController"
    ]
    (row,) = payload["hand_wired_beside_inheritors"]
    assert (row["inherits"], row["by_hand"], row["missing"]) == (
        ["looped", "router"],
        ["vision"],
        ["confidence"],
    )


def test_zero_hops_sees_only_the_consumers_own_classes(tmp_path, capsys):
    cells = _cells(_matrix(tmp_path, capsys, "--hops", "0"))
    assert "EnvelopeController" in cells and cells["EnvelopeController"]["router"] == "–"
    assert cells["EnvelopeCapability"]["router"] == "–"
    assert cells["EnvelopeCapability"]["looped"] == "inherits"


def test_html_page_carries_every_held_row(tmp_path, capsys):
    page = tmp_path / "matrix.html"
    _matrix(tmp_path, capsys, "--html", str(page))
    text = page.read_text()
    assert text.startswith("<!DOCTYPE html>")
    assert "EnvelopeController" in text and "EnvelopeCapability" in text
    assert "Inherited by some, wired by hand by others (1)" in text


def test_a_class_the_consumer_declares_is_not_inherited_or_hand_wired():
    graph = ClassGraph(
        lineage=lambda name: (name,),
        named_in_class={},
        named_in_module={"m": frozenset({"OtherCache"})},
    )
    reach = UnitReach.of(ConsumerUnit("stage", frozenset({"OwnCache"}), frozenset({"m"})), graph, 2)
    assert Adoption.of("OwnCache", reach).mark == "declares"
    assert Adoption.of("OtherCache", reach).mark == "by hand"
    assert Adoption.of("Unseen", reach).mark == "–"
