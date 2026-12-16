"""How each consumer holds each capability class: by inheritance, through a class it
names, by hand, or not at all.

A capability every consumer should have belongs in an MRO every consumer shares.
Where one consumer inherits a class and another declares a class restating the
capability's methods without inheriting it, the second restates what the first gets
from its lineage, and the two can disagree. A consumer that only calls into or
constructs the capability's family uses it; that is not holding it by hand.
This module computes that distinction for `nra query adoption-matrix`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from typing import ClassVar

from nominal_refactor_advisor.query_report_rows import CapabilityReportRow, QueryReportRow


@dataclass(frozen=True)
class HandWiredSite(QueryReportRow):
    """One method of a consumer class restating a capability's own method (same name, same
    parameters) where neither the capability nor any declaration of the method is in the
    consumer class's MRO. `relation` is "forwards" when the body calls the same-named method
    on something else, else "implements"."""

    unit: str
    consumer_class: str
    capability_fqn: str
    method: str
    relation: str

    @property
    def text(self) -> str:
        capability = self.capability_fqn.rsplit(".", 1)[-1]
        consumer = self.consumer_class.rsplit(".", 1)[-1]
        return (
            f"{self.unit}: {consumer}.{self.method} {self.relation} "
            f"{capability}.{self.method} ({self.location})"
        )

    @property
    def target(self) -> str:
        """`file:Class` for `nra codemod adopt-mixin --targets`."""

        return f"{self.location.rsplit(':', 1)[0]}:{self.consumer_class.rsplit('.', 1)[-1]}"


@dataclass(frozen=True)
class ClassGraph:
    """What reach is computed from: each class's linearized lineage (itself first), and
    the classes named in each class body and in each module, base lists excluded."""

    lineage: Callable[[str], tuple[str, ...]]
    named_in_class: Mapping[str, frozenset[str]]
    named_in_module: Mapping[str, frozenset[str]]

    def strict_ancestors(self, classes: Iterable[str]) -> frozenset[str]:
        return frozenset(ancestor for name in classes for ancestor in self.lineage(name)[1:])

    def named_by(self, classes: Iterable[str]) -> frozenset[str]:
        return frozenset(
            named for name in classes for named in self.named_in_class.get(name, frozenset())
        )


@dataclass(frozen=True)
class ConsumerUnit:
    """One column of the matrix: the classes a consumer declares, the modules it owns, and
    the methods of its classes that restate a capability's methods."""

    name: str
    classes: frozenset[str]
    modules: frozenset[str]
    hand_sites: tuple[HandWiredSite, ...]


@dataclass(frozen=True)
class UnitReach:
    """`declared` is the consumer's own classes. `held_by_hop[h]` is every class in the MRO
    of a class reached within `h` hops: hop 0 is the consumer's own classes, and each
    further hop is the classes the previous hop's code names. `hand_sites` is the consumer's
    own methods restating a capability's methods."""

    declared: frozenset[str]
    held_by_hop: tuple[frozenset[str], ...]
    hand_sites: tuple[HandWiredSite, ...]

    def hand_sites_for(self, name: str) -> tuple[HandWiredSite, ...]:
        return tuple(site for site in self.hand_sites if site.capability_fqn == name)

    @classmethod
    def of(cls, unit: ConsumerUnit, graph: ClassGraph, hops: int) -> UnitReach:
        held = set(graph.strict_ancestors(unit.classes))
        in_modules = frozenset(
            named for module in unit.modules for named in graph.named_in_module.get(module, frozenset())
        )
        frontier = (in_modules | graph.named_by(held | unit.classes)) - held - unit.classes
        held_by_hop = [frozenset(held)]
        named = set(frontier)
        for _hop in range(hops):
            reached = graph.strict_ancestors(frontier) - held
            held |= reached
            held_by_hop.append(frozenset(held))
            frontier = graph.named_by(frontier | reached) - named - held
            named |= frontier
        return cls(
            declared=unit.classes, held_by_hop=tuple(held_by_hop), hand_sites=unit.hand_sites
        )


class Adoption(ABC):
    """How one consumer holds one class."""

    #: Whether the consumer has the class at all, whether it has it through an MRO, and
    #: whether it names a class it neither declares nor inherits.
    held: ClassVar[bool] = True
    inherited: ClassVar[bool] = False
    hand_wired: ClassVar[bool] = False
    style: ClassVar[str]
    meaning: ClassVar[str]

    @property
    @abstractmethod
    def mark(self) -> str: ...

    @abstractmethod
    def admits(self, name: str, reach: UnitReach) -> bool: ...

    @classmethod
    def strongest_first(cls, hops: int) -> Iterator[Adoption]:
        """Every way to hold a class within `hops` hops, strongest first."""

        yield Declares()
        yield Inherits()
        yield from (InheritsThrough(hop) for hop in range(1, hops + 1))
        yield ByHand()
        yield Absent()

    @classmethod
    def of(cls, name: str, reach: UnitReach) -> Adoption:
        hops = len(reach.held_by_hop) - 1
        return next(member for member in cls.strongest_first(hops) if member.admits(name, reach))


@dataclass(frozen=True)
class Declares(Adoption):
    style = "declares"
    meaning = "declared by the consumer itself: a class only this consumer owns"

    @property
    def mark(self) -> str:
        return "declares"

    def admits(self, name: str, reach: UnitReach) -> bool:
        return name in reach.declared


@dataclass(frozen=True)
class Inherits(Adoption):
    inherited = True
    style = "inherits"
    meaning = "in the MRO of a class the consumer declares"

    @property
    def mark(self) -> str:
        return "inherits"

    def admits(self, name: str, reach: UnitReach) -> bool:
        return name in reach.held_by_hop[0]


@dataclass(frozen=True)
class InheritsThrough(Adoption):
    hops: int
    inherited = True
    style = "through"
    meaning = "in the MRO of a class reached in that many hops (a trainer or model the consumer names)"

    @property
    def mark(self) -> str:
        return f"{self.hops} hop"

    def admits(self, name: str, reach: UnitReach) -> bool:
        return name in reach.held_by_hop[self.hops]


@dataclass(frozen=True)
class ByHand(Adoption):
    hand_wired = True
    style = "by-hand"
    meaning = (
        "in no MRO the consumer reaches, while a class it declares restates the class's methods "
        "(same names and parameters)"
    )

    @property
    def mark(self) -> str:
        return "by hand"

    def admits(self, name: str, reach: UnitReach) -> bool:
        return bool(reach.hand_sites_for(name))


@dataclass(frozen=True)
class Absent(Adoption):
    held = False
    style = "absent"
    meaning = "in no MRO the consumer reaches and restated by none of its classes (it may still call or construct it)"

    @property
    def mark(self) -> str:
        return "–"

    def admits(self, name: str, reach: UnitReach) -> bool:
        return True


@dataclass(frozen=True)
class AdoptionCells(CapabilityReportRow):
    """One class against every consumer, in consumer order, with the restating methods of
    every consumer that holds it by hand."""

    units: tuple[str, ...]
    cells: tuple[Adoption, ...]
    hand_sites: tuple[HandWiredSite, ...]

    @classmethod
    def of(
        cls,
        capability: str,
        capability_fqn: str,
        location: str,
        reach_by_unit: Mapping[str, UnitReach],
    ) -> AdoptionCells:
        cells = tuple(Adoption.of(capability_fqn, reach) for reach in reach_by_unit.values())
        return cls(
            capability=capability,
            capability_fqn=capability_fqn,
            location=location,
            units=tuple(reach_by_unit),
            cells=cells,
            hand_sites=tuple(
                site
                for reach, cell in zip(reach_by_unit.values(), cells, strict=True)
                if cell.hand_wired
                for site in reach.hand_sites_for(capability_fqn)
            ),
        )

    def units_where(self, holds: Callable[[Adoption], bool]) -> tuple[str, ...]:
        return tuple(unit for unit, cell in zip(self.units, self.cells, strict=True) if holds(cell))

    @property
    def inheriting_units(self) -> tuple[str, ...]:
        return self.units_where(lambda cell: cell.inherited)

    @property
    def hand_wired_units(self) -> tuple[str, ...]:
        return self.units_where(lambda cell: cell.hand_wired)

    @property
    def missing_units(self) -> tuple[str, ...]:
        return self.units_where(lambda cell: not cell.held)

    @property
    def declaring_units(self) -> tuple[str, ...]:
        return self.units_where(lambda cell: cell.held and not cell.inherited and not cell.hand_wired)

    @property
    def holders(self) -> int:
        return len(self.units) - len(self.missing_units)

    @property
    def is_split(self) -> bool:
        """Some consumer inherits the class while another wires it by hand or lacks it."""

        return 0 < len(self.inheriting_units) < len(self.units)

    @property
    def is_hand_wired_beside_inheritors(self) -> bool:
        """Some consumer inherits the class while another wires the same class by hand."""

        return bool(self.inheriting_units) and bool(self.hand_wired_units)

    def to_payload(self) -> dict[str, object]:
        return {
            **super().to_payload(),
            "cells": {unit: cell.mark for unit, cell in zip(self.units, self.cells, strict=True)},
            "inherits": list(self.inheriting_units),
            "declares": list(self.declaring_units),
            "by_hand": list(self.hand_wired_units),
            "by_hand_sites": [site.to_payload() for site in self.hand_sites],
            "missing": list(self.missing_units),
        }


