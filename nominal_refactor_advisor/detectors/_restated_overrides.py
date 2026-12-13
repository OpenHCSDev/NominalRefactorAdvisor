"""A member its class declares exactly as the class it would inherit it from."""

from __future__ import annotations

import ast
from collections.abc import Iterator
from dataclasses import dataclass, replace

from nominal_refactor_advisor.ast_projection import ExpressionReference
from nominal_refactor_advisor.ast_tools import ParsedModule
from nominal_refactor_advisor.class_index import (
    CompactClassFamilyIndex,
    CompactIndexedClass,
    CompactModuleClassProjection,
    CompactModuleClassProjectionFamily,
)
from nominal_refactor_advisor.class_overlap import ClassOverlapVerdicts
from nominal_refactor_advisor.detectors._base import (
    CallAttributeProbe,
    CompactClassRepositoryContext,
    CompactMultiProjectionCandidateDetector,
    CompactProjectionGroups,
    DetectorConfig,
    finding_spec_template,
)
from nominal_refactor_advisor.detectors._restated_bases import (
    ClassRestatementDetector,
    RestatedBaseCandidate,
)
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.observation_shapes import RestatingSite
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.refactors.restated_overrides import (
    RestatedOverrideFindingRecipeSynthesizer,
    inherited_restatements,
)
from nominal_refactor_advisor.restated_fact_observations import (
    RestatingSiteFamily,
    RestatingSiteModule,
)
from nominal_refactor_advisor.scan_cache import ScanCache
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag


@ScanCache.cached
def _base_restated_override_slot() -> list[
    tuple[
        tuple[CompactModuleClassProjection, ...],
        CompactClassFamilyIndex,
        dict[str, RestatedOverrideCandidate],
    ]
    | None
]:
    return [None]


@dataclass(frozen=True)
class RestatedOverrideCandidate(RestatedBaseCandidate):
    """One class and the members it restates, each with the class it would inherit it from."""


@dataclass(frozen=True)
class OwnDictKeyReadSite(RestatingSite):
    """One constant attribute key read directly from a class/object own `__dict__` or `vars(...)`."""


@dataclass(frozen=True)
class OwnDictKeyReadModule(RestatingSiteModule):
    """All own-`__dict__` constant key reads collected from one module."""

    sites: tuple[OwnDictKeyReadSite, ...]


class _ConstantStringKeyProbe(ast.NodeVisitor):
    """Extract a constant identifier string key from an AST expression without type-switching."""

    def __init__(self) -> None:
        self.key = ""

    def generic_visit(self, node: ast.AST) -> None:
        return

    def visit_Constant(self, node: ast.Constant) -> None:
        rendered = ast.unparse(node)
        if rendered.startswith(("'", '"')):
            text = str(node.value)
            if text.isidentifier():
                self.key = text


class _IsOwnNamespaceExprProbe(ast.NodeVisitor):
    """True when an expression is `<x>.__dict__` or `vars(<x>)`."""

    def __init__(self) -> None:
        self.is_own_namespace = False

    def generic_visit(self, node: ast.AST) -> None:
        return

    def visit_Attribute(self, node: ast.Attribute) -> None:
        self.is_own_namespace = node.attr == "__dict__"

    def visit_Call(self, node: ast.Call) -> None:
        self.is_own_namespace = ExpressionReference.decoded(node.func).identifier == "vars"


class _MembershipOpProbe(ast.NodeVisitor):
    """True for `in` / `not in` comparison operators."""

    def __init__(self) -> None:
        self.is_membership = False

    def generic_visit(self, node: ast.AST) -> None:
        return

    def visit_In(self, node: ast.In) -> None:
        self.is_membership = True

    def visit_NotIn(self, node: ast.NotIn) -> None:
        self.is_membership = True


class _OwnDictKeyReadCollector(ast.NodeVisitor):
    """Collect constant string keys read directly from `.__dict__` or `vars(...)`."""

    def __init__(self, parsed_module: ParsedModule) -> None:
        self._module = parsed_module
        self.keys: dict[str, int] = {}

    def _record_key_expr(self, expr: ast.expr, lineno: int) -> None:
        probe = _ConstantStringKeyProbe()
        probe.visit(expr)
        if probe.key and probe.key not in self.keys:
            self.keys[probe.key] = lineno

    @staticmethod
    def _is_own_namespace(expr: ast.expr) -> bool:
        probe = _IsOwnNamespaceExprProbe()
        probe.visit(expr)
        return probe.is_own_namespace

    def visit_Call(self, node: ast.Call) -> None:
        if node.args:
            attr_probe = CallAttributeProbe()
            attr_probe.visit(node.func)
            if (
                attr_probe.attr in {"get", "pop"}
                and attr_probe.receiver
                and self._is_own_namespace(attr_probe.receiver)
            ):
                self._record_key_expr(node.args[0], node.lineno)
        self.generic_visit(node)

    def visit_Subscript(self, node: ast.Subscript) -> None:
        if self._is_own_namespace(node.value):
            self._record_key_expr(node.slice, node.lineno)
        self.generic_visit(node)

    def visit_Compare(self, node: ast.Compare) -> None:
        if len(node.ops) == 1 and len(node.comparators) == 1:
            op_probe = _MembershipOpProbe()
            op_probe.visit(node.ops[0])
            if op_probe.is_membership and self._is_own_namespace(node.comparators[0]):
                self._record_key_expr(node.left, node.lineno)
        self.generic_visit(node)


class OwnDictKeyReadProjectionFamily(RestatingSiteFamily[OwnDictKeyReadModule]):
    """Per-module compact projection of constant keys probed directly on `.__dict__` / `vars(...)`."""

    item_type = OwnDictKeyReadModule
    focused_report_local_only = False

    @classmethod
    def sites(cls, parsed_module: ParsedModule) -> Iterator[OwnDictKeyReadSite]:
        if "__dict__" not in parsed_module.source and "vars(" not in parsed_module.source:
            return
        collector = _OwnDictKeyReadCollector(parsed_module)
        collector.visit(parsed_module.module)
        for key_name, lineno in sorted(collector.keys.items()):
            yield OwnDictKeyReadSite(
                file_path=parsed_module.file_path,
                lineno=lineno,
                symbol=parsed_module.module_name,
                group=key_name,
                detail=(key_name,),
            )


def _compact_class_repo_context_from_groups(
    projections_by_family: CompactProjectionGroups,
) -> CompactClassRepositoryContext:
    return CompactClassRepositoryContext.from_projections(
        CompactModuleClassProjectionFamily.modules_in(projections_by_family),
        DetectorConfig(),
    )


class RestatedOverrideDetector(
    ClassRestatementDetector[object, RestatedOverrideCandidate],
    CompactMultiProjectionCandidateDetector[RestatedOverrideCandidate],
    RestatedOverrideFindingRecipeSynthesizer,
):
    """A class restating a member it would inherit unchanged."""

    module_projection_families = (
        CompactModuleClassProjectionFamily,
        OwnDictKeyReadProjectionFamily,
    )
    compact_shared_group_context_builder = staticmethod(
        _compact_class_repo_context_from_groups
    )

    finding_spec = finding_spec_template(
        PatternId.RESTATED_OVERRIDE,
        "A class restates a member it would inherit",
        "The class declares a member exactly as the next class in its order that declares it: the same declaration, bound to the same names, reading nothing of the class it sits in. Without the copy every lookup reaches the inherited one, so the copy is a second statement of one answer that has to be kept in step with it.",
        "the class without the restated member",
        "a member whose class-body normal form equals the next declaring class's, with neither reading its class",
        (CapabilityTag.MRO_ORDERING,),
        (ObservationTag.CLASS_FAMILY,),
    )

    def _candidates_from_compact_projection_groups_context(
        self,
        projections_by_family: CompactProjectionGroups,
        context: object | None,
        config: DetectorConfig,
    ) -> tuple[RestatedOverrideCandidate, ...]:
        repo_context = CompactClassRepositoryContext.require(context)
        return self._filter_candidates(
            projections_by_family,
            self._candidates_from_compact_context(repo_context, config),
        )

    def _filter_candidates(
        self,
        projections_by_family: CompactProjectionGroups,
        candidates: tuple[RestatedOverrideCandidate, ...],
    ) -> tuple[RestatedOverrideCandidate, ...]:
        own_dict_modules = OwnDictKeyReadProjectionFamily.modules_in(
            projections_by_family
        )
        own_dict_keys = frozenset(
            site.group for mod in own_dict_modules for site in mod.sites
        )
        if not own_dict_keys:
            return candidates
        filtered: list[RestatedOverrideCandidate] = []
        for candidate in candidates:
            kept = tuple(
                (name, inherited)
                for name, inherited in candidate.restated
                if name not in own_dict_keys
            )
            if kept:
                filtered.append(replace(candidate, restated=kept))
        return tuple(filtered)

    def _candidate_for_class(
        self, verdicts: ClassOverlapVerdicts, indexed: CompactIndexedClass
    ) -> RestatedOverrideCandidate | None:
        restated = inherited_restatements(verdicts, indexed.symbol)
        return RestatedOverrideCandidate(indexed, restated) if restated else None

    def _candidates_from_compact_context(
        self,
        context: CompactClassRepositoryContext,
        config: DetectorConfig,
    ) -> tuple[RestatedOverrideCandidate, ...]:
        del config
        verdicts = self._verdicts(context)
        if ScanCache.active() is not None:
            slot = _base_restated_override_slot()
            base_entry = slot[0]
            if base_entry is not None:
                base_projs, base_index, base_by_symbol = base_entry
                base_by_path = {p.file_path: p for p in base_projs}
                cur_projs = tuple(context.projections)
                cur_by_path = {p.file_path: p for p in cur_projs}
                changed = tuple(
                    p for p in cur_projs if base_by_path.get(p.file_path) is not p
                )
                removed = tuple(
                    p for path, p in base_by_path.items() if path not in cur_by_path
                )
                if len(changed) + len(removed) <= 64:
                    old_by_sym = {
                        c.symbol: c
                        for p in (
                            *(
                                base_by_path[p.file_path]
                                for p in changed
                                if p.file_path in base_by_path
                            ),
                            *removed,
                        )
                        for c in p.classes
                    }
                    new_by_sym = {c.symbol: c for p in changed for c in p.classes}

                    def _ro_sig(c: CompactIndexedClass) -> tuple[object, ...]:
                        return (
                            c.base_references,
                            c.base_references_are_complete,
                            c.resolved_base_symbols,
                            c.declared_base_names,
                            c.mro_bases_are_static,
                            c.star_resolution,
                            c.abstract_method_names,
                            tuple(
                                (
                                    d.kind,
                                    d.name,
                                    d.digest,
                                    d.bindings,
                                    d.deferred,
                                    d.unbound,
                                    d.field_declaration,
                                    d.reads_its_class,
                                )
                                for d in c.body_declarations
                            ),
                        )

                    semantically_changed: set[str] = set()
                    line_shifted: dict[str, CompactIndexedClass] = {}
                    for sym in old_by_sym.keys() | new_by_sym.keys():
                        old_c = old_by_sym.get(sym)
                        new_c = new_by_sym.get(sym)
                        if old_c is None or new_c is None or _ro_sig(old_c) != _ro_sig(new_c):
                            semantically_changed.add(sym)
                        elif old_c.line != new_c.line:
                            line_shifted[sym] = new_c
                    affected: set[str] = set(semantically_changed)
                    for sym in semantically_changed:
                        affected.update(base_index.descendant_symbols(sym))
                        affected.update(context.class_index.descendant_symbols(sym))
                    classes = context.class_index.classes_by_symbol
                    by_symbol = {
                        sym: (
                            replace(cand, indexed=line_shifted[sym])
                            if sym in line_shifted
                            else cand
                        )
                        for sym, cand in base_by_symbol.items()
                        if sym in classes and sym not in affected
                    }
                    for sym in affected:
                        indexed = classes.get(sym)
                        if indexed is None:
                            continue
                        if candidate := self._candidate_for_class(verdicts, indexed):
                            by_symbol[sym] = candidate
                    return tuple(
                        sorted(
                            by_symbol.values(),
                            key=lambda candidate: (
                                candidate.indexed.file_path,
                                candidate.indexed.line,
                            ),
                        )
                    )

        by_symbol_full = {
            indexed.symbol: candidate
            for indexed in context.class_index.classes_by_symbol.values()
            if (candidate := self._candidate_for_class(verdicts, indexed)) is not None
        }
        if ScanCache.active() is not None:
            slot = _base_restated_override_slot()
            if slot[0] is None:
                slot[0] = (
                    tuple(context.projections),
                    context.class_index,
                    by_symbol_full,
                )
        return tuple(
            sorted(
                by_symbol_full.values(),
                key=lambda candidate: (candidate.indexed.file_path, candidate.indexed.line),
            )
        )

    def _finding_for_candidate(self, candidate: RestatedOverrideCandidate) -> RefactorFinding:
        return self.build_finding(
            f"`{candidate.indexed.qualname}` declares "
            + ", ".join(
                f"`{name}` exactly as `{inherited.rpartition('.')[2]}` does"
                for name, inherited in candidate.restated
            )
            + ": lookup reaches the same declaration without it.",
            candidate.evidence,
        )


__all__ = (
    "OwnDictKeyReadModule",
    "OwnDictKeyReadProjectionFamily",
    "OwnDictKeyReadSite",
    "RestatedOverrideCandidate",
    "RestatedOverrideDetector",
)
