"""Adoption-matrix, producer, pre-edit file-context, and argv-builder audit verbs for `nra query`."""

from __future__ import annotations

import abc
import argparse
import fnmatch
import re
from abc import ABC, abstractmethod
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

from metaclass_registry import AutoRegisterMeta

from nominal_refactor_advisor.codemod_arguments import AdoptMixinArguments, HoistBaseArguments
from nominal_refactor_advisor.adoption_reach import (
    AdoptionCells,
    AdoptionMatrixPage,
    ClassGraph,
    ConsumerUnit,
    HandWiredSite,
    UnitReach,
)
from nominal_refactor_advisor.query_limit import ResultLimit
from nominal_refactor_advisor.query_index import QueryResult, RepositoryQueryIndex
from nominal_refactor_advisor.query_records import (
    CallableDecl,
    ClassDecl,
    DeclareAccess,
    ReadAccess,
    WriteAccess,
    UseAccess,
    QueryClassRecord,
    QueryModuleRecord,
    _is_receiver_param_name,
    matches_subtrees,
    normalize_subtree_prefixes,
    is_public_concrete_callable,
)
from nominal_refactor_advisor.query_report_rows import (
    CapabilityReportRow,
    QueryReportRow,
)
from nominal_refactor_advisor.query_verbs.base import (
    SubtreeScoped,
    UnscopedQueryVerb,
    _FileTargetQueryVerb,
    _OptionalTargetQueryVerb,
    _RootOnlyQueryVerb,
)
from nominal_refactor_advisor.query_verbs.structure import SymbolQueryVerb
from nominal_refactor_advisor.role_suffixes import (
    EXTERNAL_NON_FAMILY_BASES,
    VISITOR_BASE_NAMES,
    is_non_dunder_method,
    trailing_role_suffix,
)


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
        for cap in capability_classes:
            subclasses = index.all_subclasses(cap.fqn)
            cap_mod = modules_by_name.get(cap.owner_module)
            cap_rel = index.relpath(cap_mod.source_path) if cap_mod else cap.owner_module
            own_scope_prefix = f"{cap.local_qualname}."
            cap_mro_ancestors = index.c3_mro(cap.fqn)[1:]
            for member_name, kind, lineno, _sig, is_abs, is_callable in cap.members:
                if not is_public_concrete_callable(member_name, is_abs=is_abs, is_callable=is_callable):
                    continue
                if kind == "property":
                    continue
                # Polymorphic leaf override: callers target the declaring base in MRO.
                if any(
                    member_name in declared_callables_by_fqn.get(anc_fqn, ())
                    for anc_fqn in cap_mro_ancestors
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
                # External-base / sibling-base override (e.g. concrete implementation of
                # an installed or sibling ABC's `@abstractmethod`): deleting it breaks instantiation.
                ext_ancestor = index.resolve_external_mro_member(cap, member_name)
                if ext_ancestor is not None and ext_ancestor[1][5]:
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
                    for anc_fqn in cap_mro_ancestors
                ):
                    external_abc_excluded_count += 1
                    continue
                unresolved_ext = tuple(
                    anc_fqn
                    for anc_fqn in cap_mro_ancestors
                    if anc_fqn not in classes_by_fqn
                    and anc_fqn.rsplit(".", 1)[-1]
                    not in (*EXTERNAL_NON_FAMILY_BASES, "ABC", "Generic", "object", "type")
                    and not index.find_external_classes(anc_fqn)
                    and anc_fqn not in sibling_declared_callables_by_fqn
                    and not (
                        "." in anc_fqn
                        and (anc_fqn.split(".", 1)[0], anc_fqn.rsplit(".", 1)[-1])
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
                AdoptionMatrixPage(
                    root=str(index.root),
                    globs=snap.cap_globs,
                    hops=snap.hops,
                    rows=list(snap.cell_rows),
                ).render(),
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


@dataclass(frozen=True)
class ProducerReportRow(QueryReportRow):
    """Shared identity and source location for `nra query producers` report rows."""

    name: str


@dataclass(frozen=True)
class OwnedFactoryRow(ProducerReportRow):
    """One `@classmethod`/`@staticmethod` factory or direct constructor on a target type."""

    kind: str
    owner: str
    signature: str
    caller_count: int
    consumer_modules: tuple[str, ...]


@dataclass(frozen=True)
class ExternalProducerRow(ProducerReportRow):
    """One external function or method returning the target type."""

    signature: str
    called_factories: tuple[str, ...]


def _is_owned_factory_member(
    member_name: str,
    kind: str,
    is_abs: bool,
    is_callable: bool,
) -> bool:
    if not is_public_concrete_callable(member_name, is_abs=is_abs, is_callable=is_callable):
        return False
    return kind in {"classmethod", "staticmethod"}


def _return_annotation_names_type(signature: str, type_short_name: str) -> bool:
    if "->" not in signature:
        return False
    ret_part = signature.rsplit("->", 1)[-1].strip()
    if not ret_part:
        return False
    tokens = re.findall(r"[A-Za-z_][A-Za-z0-9_]*", ret_part)
    return type_short_name in tokens


class ProducersQueryVerb(SubtreeScoped):
    verb_name = "producers"
    help_text = (
        "List every factory/sampler producing a domain type and group callers by consumer module"
    )

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("target", help="Target class name or dotted qualname")
        cls.add_root_argument(parser)
        cls.add_scope_argument(parser, "Restrict caller/external-producer reporting to relative subtree prefix(es)")
        ResultLimit.add_argument(parser, default=40, what="Max rows per section")

    @classmethod
    def execute(
        cls,
        index: RepositoryQueryIndex,
        args: argparse.Namespace,
    ) -> QueryResult:
        matches = index.find_classes(args.target)
        if not matches:
            return QueryResult.not_found(
                "class",
                args.target,
                index.root,
                suggestions=index.suggest_classes(args.target),
            )
        if len(matches) > 1:
            return QueryResult.ambiguous_classes(
                index, args.target, matches, exit_code=1
            )

        target = matches[0]
        subtrees = normalize_subtree_prefixes(args.in_subtrees)
        classes_by_fqn = index.classes_by_fqn
        modules_by_name = index.modules_by_name
        subclasses = index.all_subclasses(target.fqn)
        family_fqns = frozenset({target.fqn, *(sub.fqn for sub in subclasses)})
        family_short_names = frozenset(
            {target.short_name, *(sub.short_name for sub in subclasses)}
        )

        # 1. Collect owned @classmethod / @staticmethod factories across C3 MRO.
        seen_factory_names: set[str] = set()
        factory_meta: list[tuple[str, str, str, str, str]] = []
        for anc_fqn in index.c3_mro(target.fqn):
            anc_rec = classes_by_fqn.get(anc_fqn)
            if not anc_rec:
                continue
            anc_mod = modules_by_name.get(anc_rec.owner_module)
            anc_rel = index.relpath(anc_mod.source_path) if anc_mod else anc_rec.owner_module
            for m_name, kind, lineno, sig, is_abs, is_callable in anc_rec.members:
                if (
                    m_name in seen_factory_names
                    or not _is_owned_factory_member(m_name, kind, is_abs, is_callable)
                ):
                    continue
                seen_factory_names.add(m_name)
                factory_meta.append(
                    (m_name, kind, anc_rec.short_name, f"{anc_rel}:{lineno}", sig)
                )

        target_mod = modules_by_name.get(target.owner_module)
        target_rel = (
            index.relpath(target_mod.source_path) if target_mod else target.owner_module
        )

        # 2. Scan call sites across the repo to attribute calls to owned factories & direct construction.
        calls_by_path = index.call_sites_by_path
        factory_caller_modules: dict[str, Counter[str]] = defaultdict(Counter)
        consumer_module_factories: dict[str, Counter[str]] = defaultdict(Counter)
        scope_called_factories: dict[tuple[str, str], set[str]] = defaultdict(set)

        for mod in index.modules:
            rel_path = index.relpath(mod.source_path)
            if subtrees and not matches_subtrees(rel_path, subtrees):
                continue
            for callee_leaf, dotted, _ln, scope, _depth, _expr in calls_by_path.get(
                mod.source_path, ()
            ):
                if callee_leaf in family_short_names:
                    factory_caller_modules["__init__"][rel_path] += 1
                    consumer_module_factories[rel_path][f"{callee_leaf}(...)"] += 1
                    scope_called_factories[(mod.source_path, scope)].add(
                        f"{callee_leaf}(...)"
                    )
                    continue
                if callee_leaf in seen_factory_names:
                    owner_part = dotted.rsplit(".", 1)[0] if "." in dotted else ""
                    owner_tail = owner_part.rsplit(".", 1)[-1] if owner_part else ""
                    if owner_tail in family_short_names or _is_receiver_param_name(owner_tail):
                        if _is_receiver_param_name(owner_tail) and mod.import_name != target.owner_module:
                            continue
                        factory_caller_modules[callee_leaf][rel_path] += 1
                        consumer_module_factories[rel_path][callee_leaf] += 1
                        scope_called_factories[(mod.source_path, scope)].add(
                            f"{target.short_name}.{callee_leaf}"
                        )

        owned_rows: list[OwnedFactoryRow] = [
            OwnedFactoryRow(
                name="__init__",
                location=f"{target_rel}:{target.start_line}",
                kind="constructor",
                owner=target.short_name,
                signature=f"{target.short_name}(...)",
                caller_count=sum(factory_caller_modules["__init__"].values()),
                consumer_modules=tuple(sorted(factory_caller_modules["__init__"])),
            )
        ]
        for m_name, kind, owner_short, loc, sig in factory_meta:
            counts = factory_caller_modules.get(m_name, Counter())
            owned_rows.append(
                OwnedFactoryRow(
                    name=m_name,
                    location=loc,
                    kind=kind,
                    owner=owner_short,
                    signature=sig,
                    caller_count=sum(counts.values()),
                    consumer_modules=tuple(sorted(counts)),
                )
            )
        owned_rows.sort(key=lambda r: (-r.caller_count, r.name))

        # 3. External functions/methods returning -> TargetType.
        external_producers: list[ExternalProducerRow] = []
        for mod in index.modules:
            rel_path = index.relpath(mod.source_path)
            if subtrees and not matches_subtrees(rel_path, subtrees):
                continue
            for sym in mod.symbols:
                if not sym.declares(CallableDecl):
                    continue
                if _return_annotation_names_type(sym.call_sig, target.short_name):
                    scope_key = (mod.source_path, f"{mod.import_name}.{sym.local_qualname}")
                    called = tuple(sorted(scope_called_factories.get(scope_key, ())))
                    external_producers.append(
                        ExternalProducerRow(
                            name=sym.fqn,
                            location=f"{rel_path}:{sym.start_line}",
                            signature=sym.call_sig,
                            called_factories=called,
                        )
                    )
            for cls_rec in mod.classes:
                if cls_rec.fqn in family_fqns:
                    continue
                for m_name, _kind, lineno, sig, is_abs, is_callable in cls_rec.members:
                    if not is_callable or is_abs:
                        continue
                    if _return_annotation_names_type(sig, target.short_name):
                        scope_key = (
                            mod.source_path,
                            f"{mod.import_name}.{cls_rec.local_qualname}.{m_name}",
                        )
                        called = tuple(
                            sorted(scope_called_factories.get(scope_key, ()))
                        )
                        external_producers.append(
                            ExternalProducerRow(
                                name=f"{cls_rec.short_name}.{m_name}",
                                location=f"{rel_path}:{lineno}",
                                signature=sig,
                                called_factories=called,
                            )
                        )
        external_producers.sort(key=lambda r: (r.location, r.name))

        limit = args.limit
        lines = [
            f"PRODUCERS {target.fqn}  ({target_rel}:{target.start_line})",
            (
                f"  owned_factories={len(owned_rows)} | "
                f"external_producers={len(external_producers)} | "
                f"consumer_modules={len(consumer_module_factories)}"
            ),
            "",
            f"OWNED FACTORIES ({len(owned_rows)}):",
        ]
        shown_owned = limit.take(owned_rows)
        for row in shown_owned:
            mods_preview = ", ".join(row.consumer_modules[:4])
            extra = (
                f" (+{len(row.consumer_modules) - 4})"
                if len(row.consumer_modules) > 4
                else ""
            )
            mod_note = f"  callers=[{mods_preview}{extra}]" if row.consumer_modules else ""
            lines.append(
                f"  [{row.kind}] {row.owner}.{row.name}  ({row.location})  "
                f"calls={row.caller_count}{mod_note}"
            )

        lines.append("")
        lines.append(f"EXTERNAL PRODUCERS (-> {target.short_name}) ({len(external_producers)}):")
        shown_ext = limit.take(external_producers)
        for ext_row in shown_ext:
            via = (
                f"  via=[{', '.join(ext_row.called_factories)}]"
                if ext_row.called_factories
                else ""
            )
            lines.append(f"  {ext_row.name}  ({ext_row.location}){via}")
        lines.extend(limit.more(len(external_producers), "  "))

        lines.append("")
        lines.append(f"CONSUMER MODULES ({len(consumer_module_factories)}):")
        consumer_items = sorted(
            consumer_module_factories.items(),
            key=lambda item: (-sum(item[1].values()), item[0]),
        )
        shown_consumers = limit.take(consumer_items)
        for mod_rel, counter in shown_consumers:
            summary = ", ".join(
                f"{fname} x{cnt}"
                for fname, cnt in sorted(counter.items(), key=lambda x: (-x[1], x[0]))
            )
            lines.append(f"  {mod_rel} -> {summary}")
        lines.extend(limit.more(len(consumer_items), "  "))

        return QueryResult.from_lines(
            lines,
            {
                "target": target.fqn,
                "location": f"{target_rel}:{target.start_line}",
                "owned_factories": [r.to_payload() for r in owned_rows],
                "external_producers": [r.to_payload() for r in external_producers],
                "consumer_modules": {
                    mod_rel: dict(counter) for mod_rel, counter in consumer_items
                },
            },
        )


def _query_class_non_dunder_methods(cls_rec: QueryClassRecord) -> frozenset[str]:
    return frozenset(
        member[0] for member in cls_rec.members if is_non_dunder_method(member[0])
    )


def _query_class_is_unrooted_concrete(
    cls_rec: QueryClassRecord,
    index: RepositoryQueryIndex,
) -> bool:
    if cls_rec.is_abstract or cls_rec.short_name.startswith("Test"):
        return False
    if any(
        base.rsplit(".", 1)[-1] in EXTERNAL_NON_FAMILY_BASES
        or base.rsplit(".", 1)[-1] in VISITOR_BASE_NAMES
        for base in cls_rec.raw_bases
    ):
        return False
    repo_ancs = [
        anc for anc in index.c3_mro(cls_rec.fqn)[1:] if anc in index.classes_by_fqn
    ]
    if repo_ancs or index.all_subclasses(cls_rec.fqn):
        return False
    return True


_CLOSED_MRO_STDLIB_BASES: frozenset[str] = frozenset(
    {
        "ABC",
        "Exception",
        "Generic",
        "KeyError",
        "LookupError",
        "Protocol",
        "RuntimeError",
        "TypeError",
        "ValueError",
        "object",
    }
)
_ENUM_BASE_SHORT_NAMES: frozenset[str] = frozenset(
    {"Enum", "Flag", "IntEnum", "IntFlag", "StrEnum"}
)
_DYNAMIC_EXTERNAL_BASES: frozenset[str] = frozenset(
    {"BaseModel", "Module", "Namespace"}
)
_DYNAMIC_LOOKUP_DUNDERS: frozenset[str] = frozenset(
    {"__getattr__", "__getattribute__"}
)


class _MroAlertReceiverForm(ABC, metaclass=AutoRegisterMeta):
    """How an attribute read names its receiver, and what that implies for closed-MRO checking."""

    __registry__: ClassVar[dict[str, type[_MroAlertReceiverForm]]]
    __registry_key__: ClassVar[str] = "form_name"
    form_name: ClassVar[str]

    @classmethod
    @abstractmethod
    def names_receiver(cls, owner_hint: str, recv: str) -> bool: ...

    @classmethod
    @abstractmethod
    def admits_site(cls, src_path: str, mod_source_path: str) -> bool: ...

    @classmethod
    @abstractmethod
    def checks_class(cls, cls_rec: QueryClassRecord, index: RepositoryQueryIndex) -> bool: ...

    @classmethod
    @abstractmethod
    def known_attrs(cls, closed: _ClosedMro) -> frozenset[str] | None: ...

    @classmethod
    def naming(cls, owner_hint: str, recv: str) -> type[_MroAlertReceiverForm] | None:
        return next(
            (
                form
                for form in cls.__registry__.values()
                if form.names_receiver(owner_hint, recv)
            ),
            None,
        )


class _InstanceReceiverForm(_MroAlertReceiverForm):
    """`self.attr`: a subclass may supply the attribute, so only same-file closed leaves are checked."""

    form_name = "instance"

    @classmethod
    def names_receiver(cls, owner_hint: str, recv: str) -> bool:
        return owner_hint == "self"

    @classmethod
    def admits_site(cls, src_path: str, mod_source_path: str) -> bool:
        return src_path == mod_source_path

    @classmethod
    def checks_class(cls, cls_rec: QueryClassRecord, index: RepositoryQueryIndex) -> bool:
        return _class_is_self_contained_leaf(cls_rec, index)

    @classmethod
    def known_attrs(cls, closed: _ClosedMro) -> frozenset[str] | None:
        return None if closed.instance_lookup_open else closed.attrs


class _ExplicitClassReceiverForm(_MroAlertReceiverForm):
    """`ClassName.attr`: resolves against ClassName's own MRO from any file, whatever its subclasses define."""

    form_name = "explicit_class"
    type_level_attrs = frozenset(
        name
        for name in dir(abc.ABCMeta)
        if not (name.startswith("__") and name.endswith("__"))
    )

    @classmethod
    def names_receiver(cls, owner_hint: str, recv: str) -> bool:
        return owner_hint.rsplit(".", 1)[-1] == recv.rsplit(".", 1)[-1]

    @classmethod
    def admits_site(cls, src_path: str, mod_source_path: str) -> bool:
        return True

    @classmethod
    def checks_class(cls, cls_rec: QueryClassRecord, index: RepositoryQueryIndex) -> bool:
        return True

    @classmethod
    def known_attrs(cls, closed: _ClosedMro) -> frozenset[str] | None:
        return closed.attrs | cls.type_level_attrs


@dataclass(frozen=True)
class _MroAlertRead:
    """One attribute read whose receiver resolves to a class declared in the file under context."""

    form: type[_MroAlertReceiverForm]
    src_path: str
    lineno: int
    owner_hint: str
    attr_name: str

    @property
    def access(self) -> str:
        return f"{self.owner_hint}.{self.attr_name}"


@dataclass(frozen=True)
class _MroAlert:
    """A read of an attribute that the receiver's closed MRO never declares."""

    read: _MroAlertRead
    defining_classes: tuple[tuple[str, str], ...]

    def location(self, index: RepositoryQueryIndex, mod_source_path: str) -> str:
        if self.read.src_path == mod_source_path:
            return f"L{self.read.lineno}"
        return f"{index.relpath(self.read.src_path)}:{self.read.lineno}"

    def line_text(self, index: RepositoryQueryIndex, mod_source_path: str) -> str:
        defined_note = ""
        if self.defining_classes:
            defined_on = ", ".join(
                f"{relation} {qualname}"
                for qualname, relation in self.defining_classes[:3]
            )
            defined_note = (
                f" — defined on {defined_on} (possible edit-splicing method theft)"
            )
        return (
            f"    MRO ALERT: {self.read.access} ({self.location(index, mod_source_path)}) "
            f"missing from closed MRO{defined_note}"
        )

    def payload(self, index: RepositoryQueryIndex) -> dict[str, object]:
        return {
            "line": self.read.lineno,
            "path": index.relpath(self.read.src_path),
            "attr": self.read.attr_name,
            "access": self.read.access,
            "receiver_form": self.read.form.form_name,
            "sibling_owners": [qualname for qualname, _ in self.defining_classes],
            "defining_relations": [relation for _, relation in self.defining_classes],
        }


class _MroAlertAccessHandler(ABC, metaclass=AutoRegisterMeta):
    """Nominal handler for `QueryModuleRecord` field-access modes during MRO alert collection."""

    __registry__: ClassVar[dict[str, type[_MroAlertAccessHandler]]]
    __registry_key__: ClassVar[str] = "mode_name"
    mode_name: ClassVar[str]

    @classmethod
    @abstractmethod
    def record(
        cls,
        *,
        attr_name: str,
        src_path: str,
        lineno: int,
        owner_hint: str,
        recv: str,
        mod_source_path: str,
        file_class_fqns: set[str],
        mro_ancestors: set[str],
        writes_by_cls: dict[str, set[str]],
        reads_by_cls: dict[str, list[_MroAlertRead]],
    ) -> None: ...


class _MroAlertWriteOrDeclareHandler(_MroAlertAccessHandler):
    @classmethod
    def record(
        cls,
        *,
        attr_name: str,
        src_path: str,
        lineno: int,
        owner_hint: str,
        recv: str,
        mod_source_path: str,
        file_class_fqns: set[str],
        mro_ancestors: set[str],
        writes_by_cls: dict[str, set[str]],
        reads_by_cls: dict[str, list[_MroAlertRead]],
    ) -> None:
        del src_path, lineno, owner_hint, mod_source_path, file_class_fqns, reads_by_cls
        if recv in mro_ancestors:
            writes_by_cls[recv].add(attr_name)


class _MroAlertWriteHandler(_MroAlertWriteOrDeclareHandler):
    mode_name = WriteAccess.label


class _MroAlertDeclareHandler(_MroAlertWriteOrDeclareHandler):
    mode_name = DeclareAccess.label


class _MroAlertReadHandler(_MroAlertAccessHandler):
    mode_name = ReadAccess.label

    @classmethod
    def record(
        cls,
        *,
        attr_name: str,
        src_path: str,
        lineno: int,
        owner_hint: str,
        recv: str,
        mod_source_path: str,
        file_class_fqns: set[str],
        mro_ancestors: set[str],
        writes_by_cls: dict[str, set[str]],
        reads_by_cls: dict[str, list[_MroAlertRead]],
    ) -> None:
        del mro_ancestors, writes_by_cls
        if recv not in file_class_fqns:
            return
        form = _MroAlertReceiverForm.naming(owner_hint, recv)
        if form is not None and form.admits_site(src_path, mod_source_path):
            reads_by_cls[recv].append(
                _MroAlertRead(form, src_path, lineno, owner_hint, attr_name)
            )


def _class_is_self_contained_leaf(
    cls_rec: QueryClassRecord,
    index: RepositoryQueryIndex,
) -> bool:
    if cls_rec.is_abstract or index.all_subclasses(cls_rec.fqn):
        return False
    if cls_rec.raw_bases or cls_rec.is_dataclass_class:
        return True
    return any(member[0] == "__init__" for member in cls_rec.members)


def _injects_subclass_attrs(
    cls_rec: QueryClassRecord,
    index: RepositoryQueryIndex,
) -> bool:
    """An `__init_subclass__` that calls `setattr` can give every descendant attributes no body declares."""

    owner = index.modules_by_name.get(cls_rec.owner_module)
    if owner is None:
        return False
    hook_scope = f"{cls_rec.fqn}.__init_subclass__"
    return any(
        site[0] == "setattr" and site[3] == hook_scope
        for site in index.call_sites_by_path.get(owner.source_path, ())
    )


@dataclass(frozen=True)
class _ClosedMro:
    """Attributes a class's MRO declares, and whether instance lookups can still reach undeclared ones."""

    attrs: frozenset[str]
    instance_lookup_open: bool


def _closed_mro(
    cls_rec: QueryClassRecord,
    index: RepositoryQueryIndex,
    writes_by_cls: dict[str, set[str]],
) -> _ClosedMro | None:
    attrs: set[str] = set()
    instance_lookup_open = False
    for anc_fqn in index.c3_mro(cls_rec.fqn):
        anc = index.classes_by_fqn.get(anc_fqn)
        if anc is not None:
            if _injects_subclass_attrs(anc, index):
                return None
            for member in anc.members:
                instance_lookup_open |= member[0] in _DYNAMIC_LOOKUP_DUNDERS
                attrs.add(member[0])
            for dc_field in anc.dataclass_fields:
                attrs.add(dc_field[0])
            attrs.update(writes_by_cls.get(anc_fqn, ()))
            continue
        short = anc_fqn.rsplit(".", 1)[-1]
        if short in _DYNAMIC_EXTERNAL_BASES:
            return None
        if short in _CLOSED_MRO_STDLIB_BASES:
            continue
        if short in _ENUM_BASE_SHORT_NAMES:
            attrs.update(("name", "value"))
            continue
        ext_mro = index.external_mro(anc_fqn)
        if not ext_mro:
            return None
        for ext_cls, _ext_src in ext_mro:
            if ext_cls.short_name in _DYNAMIC_EXTERNAL_BASES:
                return None
            for member in ext_cls.members:
                # An external `__init__` assigns instance attributes the class body never declares.
                instance_lookup_open |= member[0] in _DYNAMIC_LOOKUP_DUNDERS
                instance_lookup_open |= member[0] == "__init__"
                attrs.add(member[0])
            for dc_field in ext_cls.dataclass_fields:
                attrs.add(dc_field[0])
    return _ClosedMro(frozenset(attrs), instance_lookup_open)


def _collect_file_mro_alerts(
    mod: QueryModuleRecord,
    classes: Sequence[QueryClassRecord],
    index: RepositoryQueryIndex,
) -> dict[str, list[_MroAlert]]:
    if not classes:
        return {}
    file_class_fqns = {cls_rec.fqn for cls_rec in classes}
    mro_ancestors: set[str] = set()
    for cls_rec in classes:
        mro_ancestors.update(index.c3_mro(cls_rec.fqn))

    writes_by_cls: dict[str, set[str]] = defaultdict(set)
    reads_by_cls: dict[str, list[_MroAlertRead]] = defaultdict(list)
    accesses_by_receiver = index.field_accesses_by_receiver
    for receiver in mro_ancestors:
        for attr_name, site in accesses_by_receiver.get(receiver, ()):
            if attr_name.startswith("__") and attr_name.endswith("__"):
                continue
            src_path, lineno, _scope, mode, owner_hint, _ld, recv = site
            handler = _MroAlertAccessHandler.__registry__.get(mode)
            if handler is not None:
                handler.record(
                    attr_name=attr_name,
                    src_path=src_path,
                    lineno=lineno,
                    owner_hint=owner_hint,
                    recv=recv,
                    mod_source_path=mod.source_path,
                    file_class_fqns=file_class_fqns,
                    mro_ancestors=mro_ancestors,
                    writes_by_cls=writes_by_cls,
                    reads_by_cls=reads_by_cls,
                )

    own_attrs_by_cls: dict[str, set[str]] = {}
    for cls_rec in classes:
        own: set[str] = {m[0] for m in cls_rec.members}
        own.update(f[0] for f in cls_rec.dataclass_fields)
        own.update(writes_by_cls.get(cls_rec.fqn, ()))
        own_attrs_by_cls[cls_rec.fqn] = own

    alerts_by_cls: dict[str, list[_MroAlert]] = defaultdict(list)
    for cls_rec in classes:
        checked = [
            read
            for read in reads_by_cls.get(cls_rec.fqn, ())
            if read.form.checks_class(cls_rec, index)
        ]
        if not checked:
            continue
        closed = _closed_mro(cls_rec, index, writes_by_cls)
        if closed is None:
            continue
        subclass_fqns = {sub.fqn for sub in index.all_subclasses(cls_rec.fqn)}
        seen_sites: set[tuple[str, int, str]] = set()
        for read in sorted(
            checked,
            key=lambda item: (
                item.src_path != mod.source_path,
                item.src_path,
                item.lineno,
                item.attr_name,
            ),
        ):
            known = read.form.known_attrs(closed)
            if known is None or read.attr_name in known:
                continue
            read_site = (read.src_path, read.lineno, read.attr_name)
            if read_site in seen_sites:
                continue
            seen_sites.add(read_site)
            defining_classes = tuple(
                sorted(
                    (
                        other.local_qualname,
                        "subclass" if other.fqn in subclass_fqns else "sibling",
                    )
                    for other in classes
                    if other.fqn != cls_rec.fqn
                    and read.attr_name in own_attrs_by_cls[other.fqn]
                )
            )
            alerts_by_cls[cls_rec.fqn].append(_MroAlert(read, defining_classes))
    return alerts_by_cls


class FileContextQueryVerb(_FileTargetQueryVerb):
    verb_name = "file-context"
    help_text = "Pre-edit family context (MRO, siblings, repeated sibling methods, unrooted peers) for every class in a file"
    target_help = "Python file path or dotted module name"

    @classmethod
    def execute_one(
        cls,
        index: RepositoryQueryIndex,
        target_name: str,
        args: argparse.Namespace,
    ) -> QueryResult:
        mod = index.find_module(target_name)
        if mod is None:
            return QueryResult.not_found("module/file", target_name, index.root)
        rel_file = index.relpath(mod.source_path)
        classes = sorted(mod.classes, key=lambda item: (item.start_line, item.fqn))
        mro_alerts_by_cls = _collect_file_mro_alerts(mod, classes, index)
        lines = [
            f"FILE CONTEXT {mod.import_name} ({rel_file}) — {len(classes)} class(es)"
        ]
        entries_payload: list[dict[str, object]] = []
        for cls_rec in classes:
            mro = index.c3_mro(cls_rec.fqn)
            repo_ancs = [anc for anc in mro[1:] if anc in index.classes_by_fqn]
            mro_len = 1 + len(repo_ancs)
            primary_base = ""
            concrete_subs: list[QueryClassRecord] = []
            for anc_fqn in repo_ancs:
                subs = [
                    sub
                    for sub in index.all_subclasses(anc_fqn)
                    if not sub.is_abstract
                ]
                if len(subs) >= 2:
                    primary_base = anc_fqn
                    concrete_subs = subs
                    break
            if not primary_base and repo_ancs:
                primary_base = repo_ancs[0]
                concrete_subs = [
                    sub
                    for sub in index.all_subclasses(primary_base)
                    if not sub.is_abstract
                ]
            sibling_count = len(concrete_subs)
            repeated_methods: list[str] = []
            if primary_base and sibling_count >= 2:
                base_abstract: set[str] = set()
                base_declared: set[str] = set()
                for anc_fqn in index.c3_mro(primary_base):
                    anc_rec = index.classes_by_fqn.get(anc_fqn)
                    if anc_rec is None:
                        continue
                    base_abstract.update(
                        member[0] for member in anc_rec.members if member[5]
                    )
                    base_declared.update(member[0] for member in anc_rec.members)
                by_method: dict[str, int] = defaultdict(int)
                for sub in concrete_subs:
                    for mname in _query_class_non_dunder_methods(sub):
                        by_method[mname] += 1
                for mname, count in sorted(
                    by_method.items(), key=lambda kv: (-kv[1], kv[0])
                ):
                    if count < 2:
                        continue
                    status = (
                        "abstract"
                        if mname in base_abstract
                        else ("override" if mname in base_declared else "unhooked")
                    )
                    repeated_methods.append(f"{mname} ({count}, {status})")

            unrooted_peers: list[str] = []
            suffix = trailing_role_suffix(cls_rec.short_name)
            if suffix and _query_class_is_unrooted_concrete(cls_rec, index):
                own_methods = _query_class_non_dunder_methods(cls_rec)
                if len(own_methods) >= 2:
                    for other_fqn, other in sorted(index.classes_by_fqn.items()):
                        if (
                            other_fqn == cls_rec.fqn
                            or other.owner_module == cls_rec.owner_module
                        ):
                            continue
                        if trailing_role_suffix(other.short_name) != suffix:
                            continue
                        if not _query_class_is_unrooted_concrete(other, index):
                            continue
                        shared = sorted(
                            own_methods & _query_class_non_dunder_methods(other)
                        )
                        if len(shared) >= 2:
                            unrooted_peers.append(
                                f"{other.local_qualname} ({', '.join(shared[:3])})"
                            )

            bases_text = ", ".join(cls_rec.raw_bases) if cls_rec.raw_bases else "object"
            parts = [
                f"{cls_rec.local_qualname} ({rel_file}:{cls_rec.start_line}-{cls_rec.stop_line}): "
                f"mro_len={mro_len} | bases=[{bases_text}]"
            ]
            if primary_base:
                parts.append(f"siblings={sibling_count} under {primary_base}")
            if repeated_methods:
                parts.append(
                    f"repeated_sibling_methods=[{', '.join(repeated_methods[:6])}]"
                )
            if unrooted_peers:
                parts.append(f"unrooted_peers=[{', '.join(unrooted_peers[:4])}]")
            lines.append("  " + " | ".join(parts))
            ordered_members = sorted(cls_rec.members, key=lambda m: (m[2], m[0]))
            if ordered_members:
                member_preview = ", ".join(
                    f"{m[0]}:{m[2]}" for m in ordered_members[:16]
                )
                extra_members = (
                    f" (+{len(ordered_members) - 16} more)"
                    if len(ordered_members) > 16
                    else ""
                )
                lines.append(
                    f"    members ({len(ordered_members)}): {member_preview}{extra_members}"
                )
            cls_alerts = mro_alerts_by_cls.get(cls_rec.fqn, [])
            lines.extend(
                alert.line_text(index, mod.source_path) for alert in cls_alerts[:8]
            )
            entries_payload.append(
                {
                    "fqn": cls_rec.fqn,
                    "line": cls_rec.start_line,
                    "end_line": cls_rec.stop_line,
                    "mro_length": mro_len,
                    "direct_bases": list(cls_rec.raw_bases),
                    "primary_base": primary_base,
                    "sibling_count": sibling_count,
                    "repeated_sibling_methods": repeated_methods[:8],
                    "unrooted_peers": unrooted_peers[:4],
                    "mro_alerts": [alert.payload(index) for alert in cls_alerts],
                    "members": [
                        {
                            "name": m[0],
                            "kind": m[1],
                            "line": m[2],
                            "signature": m[3],
                        }
                        for m in ordered_members
                    ],
                }
            )
        top_symbols = sorted(
            (sym for sym in mod.symbols if not sym.declares(ClassDecl)),
            key=lambda s: (s.start_line, s.local_qualname),
        )
        if top_symbols:
            lines.append(f"  top-level symbols ({len(top_symbols)}):")
            for sym in top_symbols[:30]:
                lines.append(
                    f"    {sym.local_qualname} [{sym.decl_kind}] "
                    f"({rel_file}:{sym.start_line}-{sym.stop_line})  :: {sym.call_sig}"
                )
            if len(top_symbols) > 30:
                lines.append(f"    ... +{len(top_symbols) - 30} more")
        return QueryResult.from_lines(
            lines,
            {
                "module": mod.import_name,
                "file": rel_file,
                "classes": entries_payload,
                "top_level_symbols": [
                    {
                        "name": sym.local_qualname,
                        "fqn": sym.fqn,
                        "kind": sym.decl_kind,
                        "line": sym.start_line,
                        "end_line": sym.stop_line,
                        "signature": sym.call_sig,
                    }
                    for sym in top_symbols
                ],
            },
        )


@dataclass(frozen=True)
class _ArgvBuilderHit(QueryReportRow):
    """One matched hand-built CLI argv/command site for `nra query argv-builders`."""

    file: str
    lineno: int
    enclosing_scope: str
    builder_kind: str
    flags: tuple[str, ...]
    refs: tuple[str, ...]
    preview: str
    matched_reasons: tuple[str, ...]


class ArgvBuildersQueryVerb(_OptionalTargetQueryVerb):
    verb_name = "argv-builders"
    help_text = (
        "Find hand-built CLI argv lists/tuples and shell/f-string commands "
        "restating flags, scripts, or action subcommands"
    )

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "target",
            nargs="?",
            default="",
            help=(
                "Optional CLI action family/class (e.g. LiveVmAction), script path, "
                "or subcommand substring; omit to list all builders in repo/subtree"
            ),
        )
        cls.add_root_argument(parser)
        cls.add_scope_argument(parser, "Restrict results to relative file/directory prefix (repeatable)")
        parser.add_argument(
            "--flag",
            dest="flags",
            action="append",
            default=[],
            metavar="FLAG",
            help="Only include builders containing this CLI flag (repeatable; e.g. --direction)",
        )
        parser.add_argument(
            "--min-flags",
            type=int,
            default=0,
            help="Minimum distinct --flags required on a builder site (default: 0)",
        )
        ResultLimit.add_argument(parser, default=40, what="Max builder sites")

    @staticmethod
    def _normalize_flag(raw: str) -> str:
        cleaned = raw.strip()
        if not cleaned:
            return ""
        if cleaned.startswith("-"):
            return cleaned
        return f"--{cleaned}"

    @staticmethod
    def _collect_family_contract(
        index: RepositoryQueryIndex,
        family_cls: QueryClassRecord,
    ) -> tuple[str, str, str, dict[str, str], dict[str, str], dict[str, str], set[str]]:
        owner_rel = index.relpath(index.module_source_path(family_cls.owner_module))
        owner_name = Path(owner_rel).name
        owner_module = family_cls.owner_module
        member_names = index.family_member_names(family_cls)
        member_fqn_to_wire: dict[str, str] = {}
        member_short_to_wire: dict[str, str] = {}
        short_counts: Counter[str] = Counter()
        for wire, fqn in member_names.items():
            member_fqn_to_wire[fqn] = wire
            short = fqn.rsplit(".", 1)[-1]
            short_counts[short] += 1
            member_short_to_wire[short] = wire
        unique_short_to_wire = {
            short: wire
            for short, wire in member_short_to_wire.items()
            if short_counts[short] == 1
        }
        family_flags: set[str] = set()
        family_classes = [family_cls, *index.all_subclasses(family_cls.fqn)]
        for cls_rec in family_classes:
            for dc_field in cls_rec.dataclass_fields:
                fname = dc_field[0]
                if not fname or fname.startswith("_"):
                    continue
                family_flags.add(f"--{fname.replace('_', '-')}")
                family_flags.add(f"--{fname}")
        return (
            owner_rel,
            owner_name,
            owner_module,
            member_names,
            member_fqn_to_wire,
            unique_short_to_wire,
            family_flags,
        )

    @staticmethod
    def _preview_allows_python_subcommand(preview: str) -> bool:
        head = preview.split(None, 1)[0] if preview else ""
        if not head or head.startswith("{"):
            return True
        head_base = head.rsplit("/", 1)[-1]
        return head_base in ("python", "python3", "uv", "cd", "sh", "bash", "env")

    @classmethod
    def _match_family_site(
        cls,
        *,
        mod_rel: str,
        flags: tuple[str, ...],
        refs: tuple[str, ...],
        preview: str,
        owner_rel: str,
        owner_name: str,
        owner_module: str,
        member_names: dict[str, str],
        member_fqn_to_wire: dict[str, str],
        member_short_to_wire: dict[str, str],
        family_flags: set[str],
    ) -> tuple[str, ...]:
        reasons: list[str] = []
        matched_scripts: list[str] = []
        matched_members: list[str] = []
        for ref in refs:
            if ref.startswith("@member:"):
                raw_ref = ref[len("@member:") :]
                wire = member_fqn_to_wire.get(raw_ref)
                if wire is None:
                    wire = member_short_to_wire.get(raw_ref.rsplit(".", 1)[-1])
                if wire is not None:
                    matched_members.append(f"{wire} (@member)")
                continue
            if ref == owner_rel or ref.endswith(f"/{owner_name}"):
                matched_scripts.append(ref)
            elif ref == owner_name or ref == f"-m {owner_module}":
                matched_scripts.append(ref)
        allow_word_match = bool(matched_scripts) or cls._preview_allows_python_subcommand(
            preview
        )
        if not matched_members and allow_word_match:
            for wire in sorted(member_names):
                if len(wire) < 3:
                    continue
                if re.search(rf"(?<![A-Za-z0-9_-]){re.escape(wire)}(?![A-Za-z0-9_-])", preview):
                    matched_members.append(wire)
        matched_flags = sorted(set(flags) & family_flags)
        if matched_scripts:
            reasons.append(f"script={','.join(dict.fromkeys(matched_scripts))}")
        if matched_members:
            reasons.append(f"member={','.join(dict.fromkeys(matched_members))}")
        if matched_flags:
            reasons.append(f"flags={','.join(matched_flags)}")
        if matched_scripts or matched_members:
            return tuple(reasons)
        if len(matched_flags) >= 2:
            return tuple(reasons)
        if matched_flags and mod_rel == owner_rel:
            return tuple(reasons)
        return ()

    @staticmethod
    def _matches_substring_target(
        *,
        needle: str,
        mod_rel: str,
        flags: tuple[str, ...],
        refs: tuple[str, ...],
        preview: str,
    ) -> bool:
        if needle in preview.lower() or needle in mod_rel.lower():
            return True
        if any(needle in ref.lower() for ref in refs):
            return True
        return any(needle in flag.lower() for flag in flags)

    @staticmethod
    def _cluster_key(hit: _ArgvBuilderHit) -> str:
        for ref in hit.refs:
            if not ref.startswith("@member:"):
                return ref
        if len(hit.flags) >= 2:
            return " ".join(hit.flags[:4])
        return ""

    @classmethod
    def execute(
        cls,
        index: RepositoryQueryIndex,
        args: argparse.Namespace,
    ) -> QueryResult:
        target, _root_path = cls._split_target_and_root(args)
        subtrees = normalize_subtree_prefixes(args.in_subtrees)
        req_flags = tuple(
            norm
            for raw in args.flags
            if (norm := cls._normalize_flag(str(raw)))
        )
        req_flag_set = frozenset(req_flags)
        min_flags = max(0, int(args.min_flags))

        family_cls: QueryClassRecord | None = None
        if target:
            cls_matches = index.find_classes(target)
            if subtrees and len(cls_matches) > 1:
                scoped_cls = tuple(
                    item
                    for item in cls_matches
                    if matches_subtrees(
                        index.relpath(index.module_source_path(item.owner_module)),
                        subtrees,
                    )
                )
                if scoped_cls:
                    cls_matches = scoped_cls
            if len(cls_matches) > 1:
                return QueryResult.ambiguous_classes(index, target, cls_matches)
            if len(cls_matches) == 1:
                family_cls = cls_matches[0]

        family_contract = (
            cls._collect_family_contract(index, family_cls)
            if family_cls is not None
            else None
        )
        needle = target.lower()

        hits: list[_ArgvBuilderHit] = []
        for mod in index.modules:
            mod_rel = index.relpath(mod.source_path)
            if subtrees and not matches_subtrees(mod_rel, subtrees):
                continue
            for lineno, scope, kind, flags, refs, preview in mod.argv_builders:
                if len(flags) < min_flags:
                    continue
                if req_flag_set and not req_flag_set.issubset(flags):
                    continue
                matched_reasons: tuple[str, ...] = ()
                if family_contract is not None:
                    (
                        owner_rel,
                        owner_name,
                        owner_module,
                        member_names,
                        member_fqn_to_wire,
                        member_short_to_wire,
                        family_flags,
                    ) = family_contract
                    matched_reasons = cls._match_family_site(
                        mod_rel=mod_rel,
                        flags=flags,
                        refs=refs,
                        preview=preview,
                        owner_rel=owner_rel,
                        owner_name=owner_name,
                        owner_module=owner_module,
                        member_names=member_names,
                        member_fqn_to_wire=member_fqn_to_wire,
                        member_short_to_wire=member_short_to_wire,
                        family_flags=family_flags,
                    )
                    if not matched_reasons:
                        continue
                elif needle:
                    if not cls._matches_substring_target(
                        needle=needle,
                        mod_rel=mod_rel,
                        flags=flags,
                        refs=refs,
                        preview=preview,
                    ):
                        continue
                    matched_reasons = (f"match={target}",)
                hits.append(
                    _ArgvBuilderHit(
                        location=f"{mod_rel}:{lineno}",
                        file=mod_rel,
                        lineno=lineno,
                        enclosing_scope=scope,
                        builder_kind=kind,
                        flags=flags,
                        refs=refs,
                        preview=preview,
                        matched_reasons=matched_reasons,
                    )
                )

        hits.sort(
            key=lambda item: (
                -len(item.matched_reasons),
                -len(item.flags),
                item.file,
                item.lineno,
            )
        )

        clusters_map: dict[str, list[_ArgvBuilderHit]] = defaultdict(list)
        for hit in hits:
            ckey = cls._cluster_key(hit)
            if ckey:
                clusters_map[ckey].append(hit)
        repeated_clusters = sorted(
            ((ckey, rows) for ckey, rows in clusters_map.items() if len(rows) >= 2),
            key=lambda kv: (-len(kv[1]), kv[0]),
        )

        scope_note = f" in {', '.join(subtrees)}" if subtrees else ""
        flag_note = f" flags={','.join(req_flags)}" if req_flags else ""
        if family_cls is not None and family_contract is not None:
            owner_rel = family_contract[0]
            member_count = len(family_contract[3])
            family_flag_count = len(family_contract[6])
            header = (
                f"ARGV BUILDERS for {family_cls.fqn} ({owner_rel}:{family_cls.start_line}) "
                f"— {len(hits)} sites{scope_note}{flag_note} "
                f"(family: {member_count} members, {family_flag_count // 2} dataclass fields)"
            )
        elif target:
            header = f"ARGV BUILDERS matching {target!r} — {len(hits)} sites{scope_note}{flag_note}"
        else:
            header = f"ARGV BUILDERS in {index.root} — {len(hits)} sites{scope_note}{flag_note}"

        lines = [header]
        limit = args.limit
        shown = limit.take(hits)
        for hit in shown:
            flag_text = ", ".join(hit.flags[:8])
            extra_flags = f" (+{len(hit.flags) - 8})" if len(hit.flags) > 8 else ""
            reason_tag = (
                f"  restates=[{'; '.join(hit.matched_reasons)}]"
                if hit.matched_reasons
                else ""
            )
            flags_part = f"  flags=[{flag_text}{extra_flags}]" if hit.flags else ""
            lines.append(
                f"  {hit.location}  in {hit.enclosing_scope}  "
                f"[{hit.builder_kind}]{reason_tag}{flags_part}"
            )
            lines.append(f"    :: {hit.preview}")
        lines.extend(limit.more(len(hits), "  "))
        if repeated_clusters:
            lines.append(f"  repeated command clusters ({len(repeated_clusters)}):")
            for ckey, rows in repeated_clusters[:12]:
                locs = ", ".join(r.location for r in rows[:4])
                extra_locs = f", +{len(rows) - 4}" if len(rows) > 4 else ""
                lines.append(f"    {ckey} ({len(rows)} sites): {locs}{extra_locs}")

        payload: dict[str, object] = {
            "target": family_cls.fqn if family_cls is not None else target,
            "in_subtrees": list(subtrees),
            "required_flags": list(req_flags),
            "min_flags": min_flags,
            "count": len(hits),
            "sites": [hit.to_payload() for hit in hits],
            "repeated_clusters": [
                {
                    "key": ckey,
                    "count": len(rows),
                    "sites": [r.location for r in rows],
                }
                for ckey, rows in repeated_clusters
            ],
        }
        return QueryResult.from_lines(lines, payload)
