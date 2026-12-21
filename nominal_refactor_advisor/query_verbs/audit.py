"""Adoption-matrix, producer, pre-edit file-context, and argv-builder audit verbs for `nra query`."""

from __future__ import annotations

import argparse
import fnmatch
from abc import ABC, abstractmethod
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path


from nominal_refactor_advisor.codemod_arguments import AdoptMixinArguments, HoistBaseArguments
from nominal_refactor_advisor.query_limit import ResultLimit
from nominal_refactor_advisor.query_index import QueryResult, RepositoryQueryIndex
from nominal_refactor_advisor.query_records import (
    UseAccess,
    QueryClassRecord,
    QueryModuleRecord,
    _is_receiver_param_name,
    is_public_concrete_callable,
)
from nominal_refactor_advisor.query_report_rows import (
    CapabilityReportRow,
    QueryReportRow,
)
from nominal_refactor_advisor.query_verbs.base import (
    UnscopedQueryVerb,
    _RootOnlyQueryVerb,
)
from nominal_refactor_advisor.query_verbs.structure import SymbolQueryVerb
from nominal_refactor_advisor.role_suffixes import (
    EXTERNAL_NON_FAMILY_BASES,
    is_non_dunder_method,
)
from typing import ClassVar
from string import Template
import html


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


@dataclass(frozen=True)
class ZeroCallerCapabilityMethod(CapabilityReportRow):
    """One public concrete capability method with zero external callers."""

    method: str
    subclass_count: int
    unresolved_external_bases: tuple[str, ...] = ()


@dataclass(frozen=True)
class CapabilityAdoptionRow(CapabilityReportRow):
    """Adoption coverage of one capability class across consumer units."""

    total_units: int
    mro_units: tuple[str, ...]
    ref_units: tuple[str, ...]
    adopted_units: tuple[str, ...]
    missing_units: tuple[str, ...]

    @property
    def adopted_count(self) -> int:
        return len(self.adopted_units)

    def to_payload(self) -> dict[str, object]:
        return {**super().to_payload(), "adopted_count": self.adopted_count}


@dataclass(frozen=True, slots=True)
class AdoptionMatrixSnapshot:
    """Typed adoption-matrix calculation shared by `adoption-matrix` and `leverage`."""

    unit_mode: str
    cap_globs: tuple[str, ...]
    consumer_prefixes: tuple[str, ...]
    consumer_unit_names: tuple[str, ...]
    capability_count: int
    hops: int
    zero_caller_rows: tuple[ZeroCallerCapabilityMethod, ...]
    partial_rows: tuple[CapabilityAdoptionRow, ...]
    full_rows: tuple[CapabilityAdoptionRow, ...]
    unadopted_rows: tuple[CapabilityAdoptionRow, ...]
    cell_rows: tuple[AdoptionCells, ...]
    hand_wired_rows: tuple[AdoptionCells, ...]
    sibling_roots: tuple[str, ...] = ()
    external_abc_excluded_count: int = 0


@dataclass(frozen=True)
class CapabilityRestatements:
    """The capabilities' own methods by name, each with its parameter names (receiver
    excluded), and the consumer-class methods restating them.

    A consumer class restates a capability when the capability is not in its MRO, it is
    not an ancestor of the capability, and it declares the capability's methods with the
    same parameters (all of them for a one-method capability, at least two otherwise)
    where no ancestor of the consumer class, in or out of the scan, declares the method.
    Calling into or constructing the capability's family is using it, not restating it."""

    index: RepositoryQueryIndex
    contracts: Mapping[str, tuple[tuple[QueryClassRecord, frozenset[str]], ...]]
    method_counts: Mapping[str, int]

    @staticmethod
    def parameters(index: RepositoryQueryIndex, method_fqn: str) -> frozenset[str]:
        names, _accepts_any = index.signatures[method_fqn]
        return frozenset(name for name in names if not _is_receiver_param_name(name))

    @classmethod
    def of(
        cls, index: RepositoryQueryIndex, capabilities: Iterable[QueryClassRecord]
    ) -> CapabilityRestatements:
        contracts: dict[str, list[tuple[QueryClassRecord, frozenset[str]]]] = defaultdict(list)
        method_counts: dict[str, int] = {}
        for cap in capabilities:
            methods = [
                name
                for name, _kind, _line, _sig, _abs, is_call in cap.members
                if is_call and is_non_dunder_method(name) and f"{cap.fqn}.{name}" in index.signatures
            ]
            method_counts[cap.fqn] = len(methods)
            for name in methods:
                contracts[name].append((cap, cls.parameters(index, f"{cap.fqn}.{name}")))
        return cls(
            index=index,
            contracts={name: tuple(entries) for name, entries in contracts.items()},
            method_counts=method_counts,
        )

    def _rooted_above(self, cls_rec: QueryClassRecord, method: str) -> bool:
        return (
            self.index.method_owner(cls_rec.fqn, method, skip_self=True) is not None
            or self.index.resolve_external_mro_member(cls_rec, method) is not None
        )

    def _restated(
        self, cls_fqn: str, method: str, mro: Sequence[str]
    ) -> tuple[QueryClassRecord, ...]:
        """Capabilities outside `cls_fqn`'s lineage declaring `method` with its parameters."""

        method_fqn = f"{cls_fqn}.{method}"
        if method_fqn not in self.index.signatures:
            return ()
        params = self.parameters(self.index, method_fqn)
        return tuple(
            cap
            for cap, cap_params in self.contracts.get(method, ())
            if cap_params == params
            and cap.fqn not in mro
            and cls_fqn not in self.index.c3_mro(cap.fqn)
        )

    def sites_in(self, unit: str, class_fqns: Iterable[str]) -> tuple[HandWiredSite, ...]:
        found: list[HandWiredSite] = []
        for cls_fqn in sorted(class_fqns):
            cls_rec = self.index.classes_by_fqn[cls_fqn]
            module = self.index.modules_by_name[cls_rec.owner_module]
            rel_file = self.index.relpath(module.source_path)
            forwarding_scopes = frozenset(
                scope
                for leaf, _dotted, _line, scope, _depth, _expr in self.index.call_sites_by_path.get(
                    module.source_path, ()
                )
                if scope.rsplit(".", 1)[-1] == leaf
            )
            mro = self.index.c3_mro(cls_fqn)
            by_capability: dict[str, list[HandWiredSite]] = defaultdict(list)
            for name, _kind, line, _sig, _abs, is_call in cls_rec.members:
                method_fqn = f"{cls_fqn}.{name}"
                restated = self._restated(cls_fqn, name, mro) if is_call else ()
                if not restated or self._rooted_above(cls_rec, name):
                    continue
                for cap in restated:
                    by_capability[cap.fqn].append(
                        HandWiredSite(
                            location=f"{rel_file}:{line}",
                            unit=unit,
                            consumer_class=cls_fqn,
                            capability_fqn=cap.fqn,
                            method=name,
                            relation="forwards" if method_fqn in forwarding_scopes else "implements",
                        )
                    )
            found.extend(
                site
                for cap_fqn, sites in by_capability.items()
                if len(sites) >= min(2, self.method_counts[cap_fqn])
                for site in sites
            )
        return tuple(found)


class AdoptionMatrixQueryVerb(UnscopedQueryVerb, _RootOnlyQueryVerb):
    verb_name = "adoption-matrix"
    help_text = (
        "Capability x Consumer adoption skew matrix and 0-caller suitcase capability methods"
    )
    unscoped_because = "Its consumers are chosen with `--consumer-subtree`, which says what each prefix means for this report."

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        cls.add_root_argument(parser)
        parser.add_argument(
            "--consumers",
            dest="consumer_subtrees",
            action="append",
            default=[],
            metavar="SUBTREE",
            help=(
                "Relative path prefix(es) for consumer modules/stages "
                "(repeatable or comma-separated, e.g. train_offbox/stages/)"
            ),
        )
        parser.add_argument(
            "--capabilities",
            default="*Capability,*Policy,*Mixin,*Controller",
            help=(
                "Comma-separated fnmatch globs for capability class names "
                '(default: "*Capability,*Policy,*Mixin,*Controller")'
            ),
        )
        parser.add_argument(
            "--consumer-base",
            dest="consumer_bases",
            action="append",
            default=[],
            metavar="CLASS",
            help=(
                "Use concrete leaf subclasses of the named base class(es) as consumer "
                "columns instead of subpackages under --consumers"
            ),
        )
        parser.add_argument(
            "--consumer-entry",
            dest="consumer_entries",
            action="append",
            default=[],
            metavar="[LABEL=]MODULE_PATH",
            help=(
                "Use one module as a consumer column (repeatable), e.g. "
                "vision=train_offbox/stages/vision/integrated_vision_stage.py. "
                "Takes precedence over --consumer-base and subtree units"
            ),
        )
        parser.add_argument(
            "--hops",
            type=int,
            default=2,
            help=(
                "How far to follow the classes a consumer names when asking whether it "
                "inherits a capability (default: 2; 0 = only the consumer's own classes)"
            ),
        )
        parser.add_argument(
            "--html",
            dest="html_path",
            default="",
            metavar="PATH",
            help="Also write the consumer x capability matrix as one HTML page",
        )
        ResultLimit.add_argument(parser, default=40, what="Max rows per section")

    @staticmethod
    def _normalize_consumer_prefixes(
        raw_values: Sequence[str],
        root_name: str,
    ) -> tuple[str, ...]:
        parts: list[str] = []
        for raw in raw_values:
            for item in raw.split(","):
                stripped = item.strip().replace("\\", "/").strip("/")
                if stripped:
                    parts.append(stripped)
        if not parts:
            return ()
        normalized: list[str] = []
        root_prefix = f"{root_name}/"
        for item in parts:
            normalized.append(item)
            if item == root_name:
                continue
            if item.startswith(root_prefix):
                tail = item[len(root_prefix) :].strip("/")
                if tail and tail not in normalized:
                    normalized.append(tail)
        return tuple(dict.fromkeys(normalized))

    @staticmethod
    def _matched_consumer_prefix(
        rel_path: str,
        prefixes: tuple[str, ...],
    ) -> str:
        norm = rel_path.replace("\\", "/").lstrip("./")
        for prefix in prefixes:
            if norm == prefix or norm.startswith(f"{prefix}/"):
                return prefix
        return ""

    @classmethod
    def analyze(
        cls,
        index: RepositoryQueryIndex,
        args: argparse.Namespace,
        siblings: Sequence[RepositoryQueryIndex] = (),
    ) -> AdoptionMatrixSnapshot:
        cap_globs = tuple(
            dict.fromkeys(
                part.strip()
                for part in str(args.capabilities).split(",")
                if part.strip()
            )
        )
        consumer_prefixes = cls._normalize_consumer_prefixes(
            args.consumer_subtrees,
            index.root.name,
        )
        consumer_base_names = tuple(
            dict.fromkeys(
                part.strip()
                for raw in args.consumer_bases
                for part in raw.split(",")
                if part.strip()
            )
        )

        classes_by_fqn = index.classes_by_fqn
        modules_by_name = index.modules_by_name
        capability_classes = sorted(
            (
                rec
                for rec in classes_by_fqn.values()
                if "." not in rec.local_qualname
                and not rec.short_name.startswith("_")
                and any(fnmatch.fnmatchcase(rec.short_name, pat) for pat in cap_globs)
            ),
            key=lambda rec: (rec.short_name, rec.fqn),
        )

        # Resolve consumer modules.
        consumer_modules: list[tuple[QueryModuleRecord, str]] = []
        for mod in index.modules:
            rel_path = index.relpath(mod.source_path)
            if consumer_prefixes:
                matched = cls._matched_consumer_prefix(rel_path, consumer_prefixes)
                if not matched:
                    continue
                consumer_modules.append((mod, matched))
            else:
                consumer_modules.append((mod, ""))

        consumer_source_paths = frozenset(mod.source_path for mod, _ in consumer_modules)

        # Build consumer units: either concrete leaves of --consumer-base or immediate sub-units under --consumers.
        unit_modules: dict[str, set[str]] = defaultdict(set)
        unit_classes: dict[str, set[str]] = defaultdict(set)
        unit_mode = "subtrees"
        consumer_entries = tuple(
            (label or Path(path).stem, path.replace("\\", "/").lstrip("./"))
            for label, _sep, path in (
                raw.rpartition("=") for raw in args.consumer_entries if raw.strip()
            )
        )
        if consumer_entries:
            unit_mode = "consumer-entry"
            modules_by_relpath = {
                index.relpath(mod.source_path).replace("\\", "/").lstrip("./"): mod
                for mod in index.modules
            }
            unknown_entries = [path for _label, path in consumer_entries if path not in modules_by_relpath]
            if unknown_entries:
                raise SystemExit(
                    f"adoption-matrix: no indexed module at {', '.join(unknown_entries)}"
                )
            for label, path in consumer_entries:
                entry_mod = modules_by_relpath[path]
                unit_modules[label].add(entry_mod.source_path)
                unit_classes[label].update(cls_rec.fqn for cls_rec in entry_mod.classes)
        elif consumer_base_names:
            unit_mode = "consumer-base"
            base_fqns: list[str] = []
            for base_name in consumer_base_names:
                for rec in index.find_classes(base_name):
                    if rec.fqn not in base_fqns:
                        base_fqns.append(rec.fqn)
            for base_fqn in base_fqns:
                for sub in index.all_subclasses(base_fqn):
                    if sub.is_abstract:
                        continue
                    if index.all_subclasses(sub.fqn):
                        continue
                    mod_rec = modules_by_name.get(sub.owner_module)
                    if consumer_prefixes and (
                        not mod_rec or mod_rec.source_path not in consumer_source_paths
                    ):
                        continue
                    unit_classes[sub.short_name].add(sub.fqn)
                    if mod_rec:
                        unit_modules[sub.short_name].add(mod_rec.source_path)
        else:
            for mod, matched_prefix in consumer_modules:
                rel_path = index.relpath(mod.source_path).replace("\\", "/").lstrip("./")
                remainder = (
                    rel_path[len(matched_prefix) :].lstrip("/")
                    if matched_prefix
                    else rel_path
                )
                if "/" in remainder:
                    unit_name = remainder.split("/", 1)[0]
                else:
                    stem = Path(remainder).stem
                    if stem == "__init__":
                        continue
                    unit_name = stem
                unit_modules[unit_name].add(mod.source_path)
                for cls_rec in mod.classes:
                    unit_classes[unit_name].add(cls_rec.fqn)

        consumer_unit_names = (
            tuple(label for label, _path in consumer_entries)
            if consumer_entries
            else tuple(sorted(set(unit_modules) | set(unit_classes)))
        )
        calls_by_path = index.call_sites_by_path
        refs_by_path = index.references_by_path
        fields_by_path = index.accesses_by_path(UseAccess)

        # Precompute repo-wide and consumer-wide method call/reference/attribute indices.
        external_call_scopes_by_name: dict[str, set[tuple[str, str]]] = defaultdict(set)
        consumer_call_scopes_by_name: dict[str, set[tuple[str, str]]] = defaultdict(set)
        for mod in index.modules:
            in_consumers = mod.source_path in consumer_source_paths
            for callee_leaf, _dotted, _ln, scope, _depth, _expr in calls_by_path.get(
                mod.source_path, ()
            ):
                key = (mod.import_name, scope)
                external_call_scopes_by_name[callee_leaf].add(key)
                if in_consumers:
                    consumer_call_scopes_by_name[callee_leaf].add(key)
            for target_sym, _ln, scope, _role, _expr in refs_by_path.get(
                mod.source_path, ()
            ):
                leaf = target_sym.rsplit(".", 1)[-1]
                key = (mod.import_name, scope)
                external_call_scopes_by_name[leaf].add(key)
                if in_consumers:
                    consumer_call_scopes_by_name[leaf].add(key)
            for (
                fname,
                _ln,
                scope,
                mode,
                _owner_hint,
                _depth,
                _receiver_type,
                _receiver_chain,
            ) in fields_by_path.get(mod.source_path, ()):
                key = (mod.import_name, scope)
                external_call_scopes_by_name[fname].add(key)
                if in_consumers:
                    consumer_call_scopes_by_name[fname].add(key)
            for scope, _ln, _enclosing, member in mod.super_calls:
                key = (mod.import_name, scope)
                external_call_scopes_by_name[member].add(key)
                if in_consumers:
                    consumer_call_scopes_by_name[member].add(key)

        # Merge `--with` sibling repositories' call/reference/attribute/super uses so
        # cross-repo consumer callers never false-flag library methods as dead suitcases.
        sibling_declared_callables_by_fqn: dict[str, frozenset[str]] = {}
        sibling_declared_callables_by_pkg_name: dict[tuple[str, str], set[str]] = defaultdict(set)
        for sibling in siblings:
            sib_prefix = f"{sibling.root.name}:"
            sib_calls = sibling.call_sites_by_path
            sib_refs = sibling.references_by_path
            sib_fields = sibling.accesses_by_path(UseAccess)
            for mod in sibling.modules:
                mod_tag = f"{sib_prefix}{mod.import_name}"
                for callee_leaf, _dotted, _ln, scope, _depth, _expr in sib_calls.get(
                    mod.source_path, ()
                ):
                    external_call_scopes_by_name[callee_leaf].add((mod_tag, scope))
                for target_sym, _ln, scope, _role, _expr in sib_refs.get(
                    mod.source_path, ()
                ):
                    leaf = target_sym.rsplit(".", 1)[-1]
                    external_call_scopes_by_name[leaf].add((mod_tag, scope))
                for (
                    fname,
                    _ln,
                    scope,
                    _mode,
                    _owner_hint,
                    _depth,
                    _receiver_type,
                    _receiver_chain,
                ) in sib_fields.get(mod.source_path, ()):
                    external_call_scopes_by_name[fname].add((mod_tag, scope))
                for scope, _ln, _enclosing, member in mod.super_calls:
                    external_call_scopes_by_name[member].add((mod_tag, scope))
            for sib_fqn, sib_cls in sibling.classes_by_fqn.items():
                callables = frozenset(
                    m_name
                    for m_name, _kind, _ln, _sig, _abs, is_call in sib_cls.members
                    if is_call
                )
                if callables:
                    sibling_declared_callables_by_fqn[sib_fqn] = callables
                    sibling_declared_callables_by_pkg_name[
                        (sib_fqn.split(".", 1)[0], sib_fqn.rsplit(".", 1)[-1])
                    ].update(callables)

        declared_callables_by_fqn: dict[str, frozenset[str]] = {
            cls_fqn: frozenset(
                m_name for m_name, _kind, _ln, _sig, _abs, is_call in cls_rec.members if is_call
            )
            for cls_fqn, cls_rec in classes_by_fqn.items()
        }

        # Precompute per-unit adopted class FQNs (via MRO of unit classes + direct references in unit modules).
        unit_mro_fqns: dict[str, set[str]] = defaultdict(set)
        unit_ref_fqns: dict[str, set[str]] = defaultdict(set)
        for unit_name in consumer_unit_names:
            for cls_fqn in unit_classes.get(unit_name, ()):
                for anc_fqn in index.c3_mro(cls_fqn):
                    unit_mro_fqns[unit_name].add(anc_fqn)
            for src_path in unit_modules.get(unit_name, ()):
                for target_sym, _ln, _scope, _role, _expr in refs_by_path.get(
                    src_path, ()
                ):
                    unit_ref_fqns[unit_name].add(target_sym)

        # 1. 0-caller "suitcase" capability methods.
        zero_caller_rows: list[ZeroCallerCapabilityMethod] = []
        external_abc_excluded_count = 0
        ext_base_callables_cache: dict[str, frozenset[str] | None] = {}

        def _external_base_callables(base_ref: str) -> frozenset[str] | None:
            """Return callable member names across installed external MRO for `base_ref`, or `None` if unresolved."""
            cached = ext_base_callables_cache.get(base_ref)
            if cached is not None or base_ref in ext_base_callables_cache:
                return cached
            ext_entries = index.find_external_classes(base_ref)
            if not ext_entries:
                ext_entries = index.find_external_classes(base_ref.rsplit(".", 1)[-1])
            if not ext_entries:
                ext_base_callables_cache[base_ref] = None
                return None
            names: set[str] = set()
            for ext_cls, _src in ext_entries:
                for ext_anc, _ext_src in index.external_mro(ext_cls.fqn):
                    for m_name, _mk, _mln, _msig, _mabs, m_callable in ext_anc.members:
                        if m_callable:
                            names.add(m_name)
            result = frozenset(names)
            ext_base_callables_cache[base_ref] = result
            return result

        for cap in capability_classes:
            subclasses = index.all_subclasses(cap.fqn)
            cap_mod = modules_by_name.get(cap.owner_module)
            cap_rel = index.relpath(cap_mod.source_path) if cap_mod else cap.owner_module
            own_scope_prefix = f"{cap.local_qualname}."
            # Include both `cap`'s own ancestors and cooperative MI sibling ancestors
            # inherited by `cap`'s subclasses (e.g. `class Stage(StepOutputsMixin, TrainingStage)`
            # where `StepOutputsMixin.step_outputs` overrides external `TrainingStage.step_outputs`).
            cap_family_fqns = frozenset((cap.fqn, *(sub.fqn for sub in subclasses)))
            override_ancestors_list: list[str] = []
            seen_override_anc: set[str] = set()
            for anc_fqn in index.c3_mro(cap.fqn)[1:]:
                if anc_fqn not in seen_override_anc:
                    seen_override_anc.add(anc_fqn)
                    override_ancestors_list.append(anc_fqn)
            for sub in subclasses:
                for anc_fqn in index.c3_mro(sub.fqn):
                    if anc_fqn not in cap_family_fqns and anc_fqn not in seen_override_anc:
                        seen_override_anc.add(anc_fqn)
                        override_ancestors_list.append(anc_fqn)
            cap_override_ancestors = tuple(override_ancestors_list)

            ext_base_refs_list: list[str] = []
            seen_ext_refs: set[str] = set()
            lineage_records: list[QueryClassRecord] = [cap, *subclasses]
            for anc_fqn in cap_override_ancestors:
                anc_rec = classes_by_fqn.get(anc_fqn)
                if anc_rec is not None:
                    lineage_records.append(anc_rec)
                elif anc_fqn not in seen_ext_refs:
                    seen_ext_refs.add(anc_fqn)
                    ext_base_refs_list.append(anc_fqn)
            for rec in lineage_records:
                for base_ref in rec.resolved_bases:
                    if base_ref not in classes_by_fqn and base_ref not in seen_ext_refs:
                        seen_ext_refs.add(base_ref)
                        ext_base_refs_list.append(base_ref)
            cap_ext_base_refs = tuple(ext_base_refs_list)

            for member_name, kind, lineno, _sig, is_abs, is_callable in cap.members:
                if not is_public_concrete_callable(member_name, is_abs=is_abs, is_callable=is_callable):
                    continue
                if kind == "property":
                    continue
                # Polymorphic override (direct ancestor or cooperative MI sibling ancestor).
                if any(
                    member_name in declared_callables_by_fqn.get(anc_fqn, ())
                    for anc_fqn in cap_override_ancestors
                ):
                    continue
                ext_scopes = external_call_scopes_by_name.get(member_name, set())
                non_self_ext = [
                    (mod_name, scope)
                    for mod_name, scope in ext_scopes
                    if not (
                        mod_name == cap.owner_module
                        and (scope == cap.local_qualname or scope.startswith(own_scope_prefix))
                    )
                ]
                if non_self_ext:
                    continue
                # External-base / sibling-base override on `cap` or any subclass's MRO
                # (e.g. cooperative mixin implementing an installed or sibling base's method):
                # deleting it breaks dispatch or instantiation.
                if any(
                    (ext_callables := _external_base_callables(base_ref)) is not None
                    and member_name in ext_callables
                    for base_ref in cap_ext_base_refs
                ):
                    external_abc_excluded_count += 1
                    continue
                if sibling_declared_callables_by_fqn and any(
                    member_name in sibling_declared_callables_by_fqn.get(anc_fqn, ())
                    or (
                        "." in anc_fqn
                        and member_name
                        in sibling_declared_callables_by_pkg_name.get(
                            (anc_fqn.split(".", 1)[0], anc_fqn.rsplit(".", 1)[-1]),
                            (),
                        )
                    )
                    for anc_fqn in (*cap_override_ancestors, *cap_ext_base_refs)
                ):
                    external_abc_excluded_count += 1
                    continue
                unresolved_ext = tuple(
                    base_ref
                    for base_ref in cap_ext_base_refs
                    if base_ref.rsplit(".", 1)[-1]
                    not in (*EXTERNAL_NON_FAMILY_BASES, "ABC", "Generic", "object", "type")
                    and _external_base_callables(base_ref) is None
                    and base_ref not in sibling_declared_callables_by_fqn
                    and not (
                        "." in base_ref
                        and (base_ref.split(".", 1)[0], base_ref.rsplit(".", 1)[-1])
                        in sibling_declared_callables_by_pkg_name
                    )
                )
                zero_caller_rows.append(
                    ZeroCallerCapabilityMethod(
                        capability=cap.short_name,
                        capability_fqn=cap.fqn,
                        method=member_name,
                        location=f"{cap_rel}:{lineno}",
                        subclass_count=len(subclasses),
                        unresolved_external_bases=unresolved_ext,
                    )
                )
        zero_caller_rows.sort(
            key=lambda row: (-row.subclass_count, row.capability, row.method)
        )

        # 2. Partial-adoption skew matrix (Capability x Consumer unit).
        partial_rows: list[CapabilityAdoptionRow] = []
        full_rows: list[CapabilityAdoptionRow] = []
        unadopted_rows: list[CapabilityAdoptionRow] = []
        total_units = len(consumer_unit_names)

        for cap in capability_classes:
            cap_mod = modules_by_name.get(cap.owner_module)
            cap_rel = index.relpath(cap_mod.source_path) if cap_mod else cap.owner_module
            mro_units = tuple(
                u for u in consumer_unit_names if cap.fqn in unit_mro_fqns[u]
            )
            ref_units = tuple(
                u
                for u in consumer_unit_names
                if u not in mro_units and cap.fqn in unit_ref_fqns[u]
            )
            adopted = tuple(sorted(set(mro_units) | set(ref_units)))
            missing = tuple(u for u in consumer_unit_names if u not in adopted)
            row = CapabilityAdoptionRow(
                capability=cap.short_name,
                capability_fqn=cap.fqn,
                location=f"{cap_rel}:{cap.line_span[0]}",
                total_units=total_units,
                mro_units=mro_units,
                ref_units=ref_units,
                adopted_units=adopted,
                missing_units=missing,
            )
            if not adopted:
                unadopted_rows.append(row)
            elif len(adopted) == total_units:
                full_rows.append(row)
            else:
                partial_rows.append(row)

        partial_rows.sort(key=lambda row: (-row.adopted_count, row.capability))

        # 3. Inherited-versus-hand-wired cells (Capability x Consumer unit, by reach).
        named_in_module: dict[str, set[str]] = defaultdict(set)
        named_in_class: dict[str, set[str]] = defaultdict(set)
        for mod in index.modules:
            scopes = sorted((cls_rec.fqn for cls_rec in mod.classes), key=len, reverse=True)
            for target_sym, _ln, scope, role, _expr in refs_by_path.get(mod.source_path, ()):
                if role == "base" or target_sym not in classes_by_fqn:
                    continue
                named_in_module[mod.source_path].add(target_sym)
                for owner_fqn in scopes:
                    if scope == owner_fqn or scope.startswith(f"{owner_fqn}."):
                        named_in_class[owner_fqn].add(target_sym)
                        break
        mro_cache: dict[str, tuple[str, ...]] = {}

        def _cached_mro(fqn: str) -> tuple[str, ...]:
            cached_mro = mro_cache.get(fqn)
            if cached_mro is None:
                cached_mro = index.c3_mro(fqn)
                mro_cache[fqn] = cached_mro
            return cached_mro

        class_graph = ClassGraph(
            lineage=_cached_mro,
            named_in_class={fqn: frozenset(named) for fqn, named in named_in_class.items()},
            named_in_module={path: frozenset(named) for path, named in named_in_module.items()},
        )
        hops = max(0, int(args.hops))
        restatements = CapabilityRestatements.of(index, capability_classes)
        reach_by_unit = {
            unit_name: UnitReach.of(
                ConsumerUnit(
                    name=unit_name,
                    classes=frozenset(unit_classes.get(unit_name, ())),
                    modules=frozenset(unit_modules.get(unit_name, ())),
                    hand_sites=restatements.sites_in(unit_name, unit_classes.get(unit_name, ())),
                ),
                class_graph,
                hops,
            )
            for unit_name in consumer_unit_names
        }
        cell_rows: list[AdoptionCells] = []
        for cap in capability_classes:
            cap_mod = modules_by_name.get(cap.owner_module)
            cap_rel = index.relpath(cap_mod.source_path) if cap_mod else cap.owner_module
            cell_rows.append(
                AdoptionCells.of(
                    cap.short_name, cap.fqn, f"{cap_rel}:{cap.line_span[0]}", reach_by_unit
                )
            )
        hand_wired_rows = sorted(
            (row for row in cell_rows if row.is_hand_wired_beside_inheritors),
            key=lambda row: (-len(row.hand_wired_units), row.capability),
        )
        return AdoptionMatrixSnapshot(
            unit_mode=unit_mode,
            cap_globs=cap_globs,
            consumer_prefixes=consumer_prefixes,
            consumer_unit_names=consumer_unit_names,
            capability_count=len(capability_classes),
            hops=hops,
            zero_caller_rows=tuple(zero_caller_rows),
            partial_rows=tuple(partial_rows),
            full_rows=tuple(full_rows),
            unadopted_rows=tuple(unadopted_rows),
            cell_rows=tuple(cell_rows),
            hand_wired_rows=tuple(hand_wired_rows),
            sibling_roots=tuple(str(sibling.root) for sibling in siblings),
            external_abc_excluded_count=external_abc_excluded_count,
        )

    @classmethod
    def execute_for_siblings(
        cls,
        index: RepositoryQueryIndex,
        args: argparse.Namespace,
        siblings: Sequence[RepositoryQueryIndex],
    ) -> QueryResult:
        return cls._render(index, args, cls.analyze(index, args, siblings=siblings))

    @classmethod
    def execute(
        cls,
        index: RepositoryQueryIndex,
        args: argparse.Namespace,
    ) -> QueryResult:
        return cls._render(index, args, cls.analyze(index, args))

    @classmethod
    def _render(
        cls,
        index: RepositoryQueryIndex,
        args: argparse.Namespace,
        snap: AdoptionMatrixSnapshot,
    ) -> QueryResult:
        limit = args.limit
        total_units = len(snap.consumer_unit_names)
        siblings_note = (
            f" | with_siblings={len(snap.sibling_roots)}" if snap.sibling_roots else ""
        )
        ext_abc_note = (
            f" | external_abc_overrides_excluded={snap.external_abc_excluded_count}"
            if snap.external_abc_excluded_count
            else ""
        )
        lines = [
            f"ADOPTION-MATRIX root={index.root} mode={snap.unit_mode}{siblings_note}",
            (
                f"  capabilities={snap.capability_count} (globs={','.join(snap.cap_globs)}) "
                f"| consumer_units={total_units} ({', '.join(snap.consumer_unit_names[:12])}"
                f"{' ...' if total_units > 12 else ''})"
            ),
            (
                f"  summary: zero_caller_methods={len(snap.zero_caller_rows)} | "
                f"partial_adoption={len(snap.partial_rows)} | full_adoption={len(snap.full_rows)} | "
                f"unadopted={len(snap.unadopted_rows)}{ext_abc_note}"
            ),
        ]

        lines.append("")
        lines.append(
            f"ZERO-CALLER CAPABILITY METHODS (SUITCASES) ({len(snap.zero_caller_rows)}):"
        )
        shown_zero = (
            limit.take(snap.zero_caller_rows)
        )
        for zero_row in shown_zero:
            ext_note = (
                f"  [unresolved external base: {', '.join(zero_row.unresolved_external_bases)} — pass --with to check ABC contract]"
                if zero_row.unresolved_external_bases
                else ""
            )
            lines.append(
                f"  {zero_row.capability}.{zero_row.method}  ({zero_row.location}, "
                f"inherited_by={zero_row.subclass_count}, external_callers=0){ext_note}"
            )
        lines.extend(limit.more(len(snap.zero_caller_rows), "  "))

        lines.append("")
        lines.append(f"PARTIAL-ADOPTION SKEW ({len(snap.partial_rows)}):")
        shown_partial = limit.take(snap.partial_rows)
        for adopt_row in shown_partial:
            adopted_str = ", ".join(adopt_row.adopted_units[:6])
            missing_str = ", ".join(adopt_row.missing_units[:6])
            missing_more = (
                f" (+{len(adopt_row.missing_units) - 6})"
                if len(adopt_row.missing_units) > 6
                else ""
            )
            lines.append(
                f"  {adopt_row.adopted_count}/{adopt_row.total_units}  {adopt_row.capability} "
                f"({adopt_row.location})  has=[{adopted_str}]  missing=[{missing_str}{missing_more}]"
            )
        lines.extend(limit.more(len(snap.partial_rows), "  "))

        lines.append("")
        lines.append(
            f"INHERITED BY SOME, WIRED BY HAND BY OTHERS ({len(snap.hand_wired_rows)}, hops={snap.hops}):"
        )
        shown_hand_wired = (
            limit.take(snap.hand_wired_rows)
        )
        for cell_row in shown_hand_wired:
            lines.append(
                f"  {cell_row.capability} ({cell_row.location})  "
                f"inherits=[{', '.join(cell_row.inheriting_units)}]  "
                f"by_hand=[{', '.join(cell_row.hand_wired_units)}]  "
                f"missing=[{', '.join(cell_row.missing_units)}]"
            )
            lines.extend(f"    {site.text}" for site in cell_row.hand_sites)
        lines.extend(limit.more(len(snap.hand_wired_rows), "  "))
        if args.html_path:
            html_path = Path(args.html_path)
            html_path.write_text(
                adoption_matrix_page_render(str(index.root), snap.cap_globs, snap.hops, list(snap.cell_rows)),
                encoding="utf-8",
            )
            lines.append("")
            lines.append(f"matrix page written to {html_path}")

        if snap.unadopted_rows:
            lines.append("")
            lines.append(f"UNADOPTED IN CONSUMERS ({len(snap.unadopted_rows)}):")
            shown_unadopted = limit.within(20).take(snap.unadopted_rows)
            for unadopted_row in shown_unadopted:
                lines.append(
                    f"  0/{unadopted_row.total_units}  {unadopted_row.capability} ({unadopted_row.location})"
                )
            lines.extend(
                ResultLimit.hidden_line(len(snap.unadopted_rows), len(shown_unadopted), "  ")
            )

        if snap.hand_wired_rows or snap.zero_caller_rows:
            lines.append("")
            if snap.hand_wired_rows:
                sample_cap = snap.hand_wired_rows[0]
                sample_targets = tuple(dict.fromkeys(site.target for site in sample_cap.hand_sites))
                capability = index.classes_by_fqn[sample_cap.capability_fqn]
                base_source = index.module_source_path(capability.owner_module)
                adopt = AdoptMixinArguments.example_command(
                    base=f"{base_source}:{capability.local_qualname}",
                    targets=sample_targets, root=str(index.root),
                )
                hoist = HoistBaseArguments.example_command(root=str(index.root))
                lines.append(f"Next (by-hand wiring): {adopt}  |  {hoist}")
            if snap.zero_caller_rows:
                sample_zero = snap.zero_caller_rows[0]
                lines.append("Next (suitcase check): " + SymbolQueryVerb.example_command(
                    targets=(f"{sample_zero.capability}.{sample_zero.method}",),
                    root_override=str(index.root), include_tests=True,
                ))

        return QueryResult.from_lines(
            lines,
            {
                "root": str(index.root),
                "mode": snap.unit_mode,
                "with_siblings": list(snap.sibling_roots),
                "external_abc_overrides_excluded": snap.external_abc_excluded_count,
                "capability_globs": list(snap.cap_globs),
                "consumer_prefixes": list(snap.consumer_prefixes),
                "consumer_units": list(snap.consumer_unit_names),
                "capability_count": snap.capability_count,
                "zero_caller_methods": [r.to_payload() for r in snap.zero_caller_rows],
                "partial_adoption": [r.to_payload() for r in snap.partial_rows],
                "full_adoption": [r.to_payload() for r in snap.full_rows],
                "unadopted": [r.to_payload() for r in snap.unadopted_rows],
                "hops": snap.hops,
                "adoption_cells": [row.to_payload() for row in snap.cell_rows if row.holders],
                "hand_wired_beside_inheritors": [row.to_payload() for row in snap.hand_wired_rows],
            },
        )


TEMPLATE: str = "adoption_matrix.html"


def adoption_matrix_page_section(heading: str, note: str, rows: Sequence[AdoptionCells]) -> str:
    if not rows:
        return ""
    head = "".join(f"<th>{html.escape(unit)}</th>" for unit in rows[0].units)
    body = "".join(
        f"<tr class='{'split' if row.is_split else 'uniform'}'><td><b>{html.escape(row.capability)}</b>"
        f"<br><span class='where'>{html.escape(row.location)}</span>"
        + "".join(f"<br><span class='where'>{html.escape(site.text)}</span>" for site in row.hand_sites)
        + "</td>"
        + "".join(f"<td class='{cell.style}'>{html.escape(cell.mark)}</td>" for cell in row.cells)
        + "</tr>"
        for row in rows
    )
    return (
        f"<h2>{html.escape(heading)} ({len(rows)})</h2><p>{html.escape(note)}</p>"
        f"<div class='scroll'><table><tr><th>class</th>{head}</tr>{body}</table></div>"
    )


def adoption_matrix_page_render(root: str, globs: tuple[str, ...], hops: int, rows: Sequence[AdoptionCells]) -> str:
    held = sorted((row for row in rows if row.holders), key=lambda row: (-row.holders, row.capability))
    template = Template(
        (Path(__file__).parent / "templates" / TEMPLATE).read_text(encoding="utf-8")
    )
    return template.substitute(
        title="Capability adoption by consumer",
        root=html.escape(root),
        globs=html.escape(", ".join(globs)),
        legend="".join(
            f"<li><b class='{member.style}'>{html.escape(member.mark)}</b>: {html.escape(member.meaning)}</li>"
            for member in Adoption.strongest_first(min(hops, 1))
        ),
        sections="".join(
            (
                adoption_matrix_page_section(
                    "Inherited by some, wired by hand by others",
                    "The same class is in one consumer's MRO while another declares a class restating its methods.",
                    [row for row in held if row.is_hand_wired_beside_inheritors],
                ),
                adoption_matrix_page_section(
                    "Inherited by some, missing in others",
                    "Some consumers inherit the class and the rest do not reach it.",
                    [row for row in held if row.is_split and not row.is_hand_wired_beside_inheritors],
                ),
                adoption_matrix_page_section(
                    "Wired by hand everywhere it is used",
                    "No consumer inherits the class; each one that has it restates its methods.",
                    [row for row in held if not row.inheriting_units and row.hand_wired_units],
                ),
                adoption_matrix_page_section(
                    "Declared by one consumer for itself",
                    "A class matching the globs that only its declaring consumer has.",
                    [row for row in held if not row.inheriting_units and not row.hand_wired_units],
                ),
                adoption_matrix_page_section(
                    "Inherited by every consumer",
                    "In an MRO every consumer reaches.",
                    [row for row in held if len(row.inheriting_units) == len(row.units)],
                ),
            )
        ),
    )
