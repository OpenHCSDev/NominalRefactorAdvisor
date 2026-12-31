"""Orthogonal TOSEM Paper 1 Rungs 1-5 structural laws over ProgramGraph."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import ClassVar

from metaclass_registry.declared_family import DeclaredFamily
from python_introspect import FieldMember, MethodMember

from nominal_refactor_advisor.graph import ProgramGraph
from nominal_refactor_advisor.model import (
    AdvisorySeverity,
    BlockingSeverity,
    Finding,
    FindingSeverity,
    SourceLocation,
)


def _short_ann(ann: str) -> str:
    return ann.split("[", 1)[0].strip().rsplit(".", 1)[-1]


class StructuralLaw(DeclaredFamily, affix="Law"):
    """Nominal base family for structural static-analysis laws."""

    pattern_id: ClassVar[str] = ""
    title: ClassVar[str] = ""
    default_severity: ClassVar[type[FindingSeverity]] = BlockingSeverity
    _LAWS: ClassVar[list[type[StructuralLaw]]] = []

    def __init_subclass__(cls) -> None:
        super().__init_subclass__()
        if cls.pattern_id:
            StructuralLaw._LAWS.append(cls)

    @classmethod
    def registered_laws(cls) -> tuple[type[StructuralLaw], ...]:
        return tuple(sorted(cls._LAWS, key=lambda item: item.pattern_id))

    def check(self, graph: ProgramGraph) -> tuple[Finding, ...]:
        """Evaluate this law across ``graph``."""
        del graph
        return ()


class C3CrossingProductLaw(StructuralLaw):
    """Paper 1 Prop. 4.2 & Thm. 4.5: crossing capability bundles (``d_down > 0``)."""

    pattern_id = "manual_product_enumeration"
    title = "Classes manually enumerate a crossing product of capabilities"

    def check(self, graph: ProgramGraph) -> tuple[Finding, ...]:
        findings: list[Finding] = []
        for bundle in graph.compute_biclique_bundles():
            if not bundle.is_crossing_product:
                continue
            lead_q = bundle.class_qualnames[0]
            decl = graph.declarations[lead_q]
            mod = graph.class_module[lead_q]
            cap_names = ", ".join(c.name for c in bundle.capabilities)
            cls_names = ", ".join(
                graph.declarations[q].simple_name for q in bundle.class_qualnames[:6]
            )
            extra = (
                f" (+{len(bundle.class_qualnames) - 6} more)"
                if len(bundle.class_qualnames) > 6
                else ""
            )
            rel = mod.rel_path
            findings.append(
                Finding(
                    pattern_id=self.pattern_id,
                    title=self.title,
                    message=(
                        f"{len(bundle.class_qualnames)} classes ({cls_names}{extra}) restate "
                        f"[{cap_names}] across crossing capability axes "
                        f"(d_down={bundle.d_down}, e_H={bundle.e_excess}); "
                        f"compose orthogonal C3 provider mixins via multiple inheritance."
                    ),
                    location=SourceLocation(
                        mod.path, decl.lineno, decl.col_offset, decl.end_lineno
                    ),
                    symbol=lead_q,
                    fix_command=f"nra codemod --root . factor-c3-providers {rel} --apply",
                    removable_loc=bundle.removable_loc,
                    d_down=bundle.d_down,
                    e_excess=bundle.e_excess,
                )
            )
        return tuple(findings)


class SharedMemberDuplicationLaw(StructuralLaw):
    """Paper 1 Thm. 4.3 & Thm. 4.7: avoidable implementation duplication (``e_H > 0``)."""

    pattern_id = "missing_mixin"
    title = "Classes copy-paste identical concrete members without a shared C3 provider"

    def check(self, graph: ProgramGraph) -> tuple[Finding, ...]:
        findings: list[Finding] = []
        for bundle in graph.compute_biclique_bundles():
            if bundle.is_crossing_product:
                continue
            lead_q = bundle.class_qualnames[0]
            decl = graph.declarations[lead_q]
            mod = graph.class_module[lead_q]
            cap_names = ", ".join(c.name for c in bundle.capabilities)
            cls_names = ", ".join(
                graph.declarations[q].simple_name for q in bundle.class_qualnames[:6]
            )
            findings.append(
                Finding(
                    pattern_id=self.pattern_id,
                    title=self.title,
                    message=(
                        f"{len(bundle.class_qualnames)} classes ({cls_names}) duplicate "
                        f"[{cap_names}] (e_H={bundle.e_excess}, ~{bundle.removable_loc} removable LOC); "
                        f"hoist a shared C3 provider mixin."
                    ),
                    location=SourceLocation(
                        mod.path, decl.lineno, decl.col_offset, decl.end_lineno
                    ),
                    symbol=lead_q,
                    fix_command=f"nra codemod --root . factor-c3-providers {mod.rel_path} --apply",
                    removable_loc=bundle.removable_loc,
                    e_excess=bundle.e_excess,
                )
            )
        return tuple(findings)


class DuplicateNominalClassLaw(StructuralLaw):
    """Paper 1 Thm. 4.8: exact ``m_A = m_B`` duplicate classes with no distinct ``G^req`` role."""

    pattern_id = "duplicate_nominal_class"
    title = (
        "Classes declare identical members and bases with no distinct nominal identity"
    )

    def check(self, graph: ProgramGraph) -> tuple[Finding, ...]:
        findings: list[Finding] = []
        for group in graph.compute_quotient_equivalence_groups():
            canon_decl = graph.declarations[group.canonical_qualname]
            for dup_q in group.duplicate_qualnames:
                dup_decl = graph.declarations[dup_q]
                mod = graph.class_module[dup_q]
                rem_loc = max(dup_decl.end_lineno - dup_decl.lineno + 1, 2)
                findings.append(
                    Finding(
                        pattern_id=self.pattern_id,
                        title=self.title,
                        message=(
                            f"`{dup_decl.simple_name}` is extensionally identical (m_A = m_B) to "
                            f"`{canon_decl.simple_name}` (`{group.canonical_qualname}`) with zero "
                            f"distinguishing G^req admission obligations."
                        ),
                        location=SourceLocation(
                            mod.path,
                            dup_decl.lineno,
                            dup_decl.col_offset,
                            dup_decl.end_lineno,
                        ),
                        symbol=dup_q,
                        fix_command=f"nra codemod --root . quotient-merge {dup_q} --apply",
                        removable_loc=rem_loc,
                        removable_classes=1,
                    )
                )
        return tuple(findings)


class SingleConsumerHierarchyLaw(StructuralLaw):
    """Paper 1 Thm. 4.7: single-child base/mixin class with zero non-hierarchy uses."""

    pattern_id = "single_consumer_hierarchy"
    title = (
        "Base or mixin class has only one subclass and zero external nominal references"
    )

    def check(self, graph: ProgramGraph) -> tuple[Finding, ...]:
        findings: list[Finding] = []
        for qual, rcls in sorted(graph.resolved_classes.items()):
            if not graph.is_writable_prod_class(qual):
                continue
            children = graph.direct_subclasses_of.get(qual, ())
            if len(children) != 1:
                continue
            child_q = children[0]
            if not graph.is_writable_prod_class(child_q):
                continue
            decl = rcls.declaration
            if graph.global_non_base_use_counts.get(decl.simple_name, 0) > 0:
                continue
            if graph.has_nominal_identity_obligation(qual):
                continue
            child_rcls = graph.resolved_classes[child_q]
            child_decl = child_rcls.declaration
            # #153920: never activate dormant @abstractmethod when folding into ABCMeta child
            if (
                not rcls.uses_abc_meta
                and child_rcls.uses_abc_meta
                and any(
                    isinstance(m, MethodMember) and m.is_abstract for m in decl.members
                )
            ):
                continue
            # Dataclass compatibility check when folding FieldMembers
            has_fields = any(isinstance(m, FieldMember) for m in decl.members)
            if has_fields and decl.dataclass_policy != child_decl.dataclass_policy:
                continue
            if child_decl.form.is_dynamic and (
                decl.members or len(decl.base_exprs) > 1
            ):
                continue
            mod = graph.class_module[qual]
            rem_loc = max(2, min(decl.end_lineno - decl.lineno + 1, 6))
            findings.append(
                Finding(
                    pattern_id=self.pattern_id,
                    title=self.title,
                    message=(
                        f"`{decl.simple_name}` is inherited solely by `{child_decl.simple_name}` "
                        f"(`{child_q}`) with 0 external annotations, calls, or G^req admissions; "
                        f"collapse directly into `{child_decl.simple_name}`."
                    ),
                    location=SourceLocation(
                        mod.path, decl.lineno, decl.col_offset, decl.end_lineno
                    ),
                    symbol=qual,
                    fix_command=f"nra codemod --root . collapse-hierarchy {qual} --apply",
                    removable_loc=rem_loc,
                    removable_classes=1,
                )
            )
        return tuple(findings)


class SemanticMirrorCarrierLaw(StructuralLaw):
    """Paper 1 Prop. 3.3 & §3.2: parallel shadow record/DTO carrier mirroring >=4 fields without descent."""

    pattern_id = "semantic_mirror_without_descent"
    title = "Parallel record or DTO carrier mirrors >=4 typed fields without C3 inheritance descent"

    def check(self, graph: ProgramGraph) -> tuple[Finding, ...]:
        dup_quals = {
            dup_q
            for grp in graph.compute_quotient_equivalence_groups()
            for dup_q in grp.duplicate_qualnames
        }
        field_sets: dict[str, frozenset[tuple[str, str]]] = {}
        inverted: dict[tuple[str, str], list[str]] = defaultdict(list)

        for qual, rcls in sorted(graph.resolved_classes.items()):
            if not graph.is_writable_prod_class(qual) or qual in dup_quals:
                continue
            fset = frozenset(
                (m.name, _short_ann(m.annotation))
                for m in rcls.declaration.members
                if isinstance(m, FieldMember) and not m.name.startswith("_")
            )
            if len(fset) >= 4:
                field_sets[qual] = fset
                for pair in fset:
                    inverted[pair].append(qual)

        reported_mirrors: set[str] = set()
        findings: list[Finding] = []
        first_party_all = set(graph.declarations)

        for qual in sorted(field_sets):
            if qual in reported_mirrors:
                continue
            fset = field_sets[qual]
            counts: Counter[str] = Counter()
            for pair in fset:
                holders = inverted[pair]
                if len(holders) > 40:
                    continue
                for other_q in holders:
                    if other_q > qual:
                        counts[other_q] += 1

            rcls_a = graph.resolved_classes[qual]
            anc_a = set(rcls_a.mro) & first_party_all
            for other_q, shared_cnt in counts.most_common(6):
                if shared_cnt < 4 or other_q in reported_mirrors:
                    continue
                other_fset = field_sets[other_q]
                smaller = min(len(fset), len(other_fset))
                if shared_cnt / smaller < 0.80:
                    continue
                rcls_b = graph.resolved_classes[other_q]
                anc_b = set(rcls_b.mro) & first_party_all
                if anc_a & anc_b:
                    continue
                reported_mirrors.add(other_q)
                decl_b = rcls_b.declaration
                mod_b = graph.class_module[other_q]
                shared_names = ", ".join(sorted(n for n, _ in (fset & other_fset))[:5])
                findings.append(
                    Finding(
                        pattern_id=self.pattern_id,
                        title=self.title,
                        message=(
                            f"`{decl_b.simple_name}` mirrors {shared_cnt}/{smaller} typed fields "
                            f"({shared_names}) of `{rcls_a.declaration.simple_name}` (`{qual}`) "
                            f"without sharing a C3 record ancestor; factor or inherit one nominal carrier."
                        ),
                        location=SourceLocation(
                            mod_b.path,
                            decl_b.lineno,
                            decl_b.col_offset,
                            decl_b.end_lineno,
                        ),
                        symbol=other_q,
                        removable_loc=shared_cnt,
                    )
                )
        return tuple(findings)


class StaleMemberReadLaw(StructuralLaw):
    """Whole-repo attribute read on a closed first-party family that declares no such member."""

    pattern_id = "stale_member_read"
    title = "Attribute read accesses a member absent from the receiver's entire nominal family"

    def check(self, graph: ProgramGraph) -> tuple[Finding, ...]:
        findings: list[Finding] = []
        seen_sites: set[tuple[str, int, str]] = set()
        for mod in graph.modules:
            if not mod.is_writable or mod.is_test:
                continue
            for site in mod.typed_attributes:
                if (
                    site.is_write
                    or not site.receiver_type
                    or site.attr_name.startswith("__")
                ):
                    continue
                recv_q = graph.resolve_symbol(mod.module_name, site.receiver_type)
                if not graph.is_first_party_class(recv_q):
                    continue
                if not graph.has_closed_first_party_mro(recv_q):
                    continue
                family_members = graph.family_declared_members(recv_q)
                if (
                    "__getattr__" in family_members
                    or "__getattribute__" in family_members
                ):
                    continue
                if site.attr_name in family_members:
                    continue
                dedup_key = (mod.rel_path, site.lineno, site.attr_name)
                if dedup_key in seen_sites:
                    continue
                seen_sites.add(dedup_key)
                recv_simple = graph.declarations[recv_q].simple_name
                findings.append(
                    Finding(
                        pattern_id=self.pattern_id,
                        title=self.title,
                        message=(
                            f"`{site.receiver_expr}.{site.attr_name}` reads `{site.attr_name}` on "
                            f"`{recv_simple}` (`{recv_q}`), which no class in `{recv_simple}`'s "
                            f"C3 MRO or subclass family declares."
                        ),
                        location=SourceLocation(mod.path, site.lineno),
                        symbol=f"{recv_q}.{site.attr_name}",
                    )
                )
        return tuple(findings)


class RoutedForwardingWrapperLaw(StructuralLaw):
    """Paper 1 Fig. 3 ``RoutedA`` & Fig. 10: field-delegation wrapper routing outside C3."""

    pattern_id = "routed_forwarding_wrapper"
    title = "Class routes shared methods through field forwarding outside inheritance (dom phi)"

    def check(self, graph: ProgramGraph) -> tuple[Finding, ...]:
        by_cls_field: dict[tuple[str, str], list[tuple[str, int]]] = defaultdict(list)
        cls_mod = graph.class_module
        for mod in graph.modules:
            if not mod.is_writable or mod.is_test:
                continue
            for site in mod.forwarding_methods:
                if site.class_qualname in graph.declarations:
                    by_cls_field[(site.class_qualname, site.delegate_field)].append(
                        (site.method_name, site.lineno)
                    )
        findings: list[Finding] = []
        for (qual, delegate_field), methods in sorted(by_cls_field.items()):
            if len(methods) < 2:
                continue
            decl = graph.declarations[qual]
            mod = cls_mod[qual]
            m_list = ", ".join(m for m, _ in methods[:5])
            findings.append(
                Finding(
                    pattern_id=self.pattern_id,
                    title=self.title,
                    message=(
                        f"`{decl.simple_name}` forwards {len(methods)} methods ({m_list}) "
                        f"through `self.{delegate_field}` outside C3 inheritance (Paper 1 Fig. 3 RoutedA); "
                        f"inherit the capability provider directly in `{decl.simple_name}`'s C3 base list."
                    ),
                    location=SourceLocation(
                        mod.path, methods[0][1], 0, decl.end_lineno
                    ),
                    symbol=qual,
                    removable_loc=len(methods) * 2,
                )
            )
        return tuple(findings)


class CallableSlotErasureLaw(StructuralLaw):
    """Paper 1 Prop. 3.3 & §6.2: ``_fn_*``/``_m_*`` callable slots or Enum tuple lambdas."""

    pattern_id = "callable_slot_erasure"
    title = "Callable slot or Enum lambda erases nominal subclass polymorphism"

    def check(self, graph: ProgramGraph) -> tuple[Finding, ...]:
        findings: list[Finding] = []
        for mod in graph.modules:
            if not mod.is_writable or mod.is_test:
                continue
            for site in mod.callable_slot_sites:
                findings.append(
                    Finding(
                        pattern_id=self.pattern_id,
                        title=self.title,
                        message=(
                            f"`{site.class_qualname}` stores `{site.slot_name}` ({site.kind}), "
                            f"erasing nominal family membership (Paper 1 Prop. 3.3); "
                            f"declare concrete `DeclaredFamily` subclasses overriding a virtual method."
                        ),
                        location=SourceLocation(mod.path, site.lineno),
                        symbol=f"{site.class_qualname}.{site.slot_name}",
                    )
                )
        return tuple(findings)


class OwnFamilyTypeTestLaw(StructuralLaw):
    """Paper 1 Prop. 4.19: ``isinstance`` inside a hierarchy testing its own family."""

    pattern_id = "own_type_test"
    title = "Hierarchy tests its own nominal subtype instead of virtual open recursion"

    def check(self, graph: ProgramGraph) -> tuple[Finding, ...]:
        findings: list[Finding] = []
        for mod in graph.modules:
            if not mod.is_writable or mod.is_test:
                continue
            for sw in mod.type_switches:
                if (
                    not sw.enclosing_class
                    or sw.enclosing_class not in graph.resolved_classes
                ):
                    continue
                enc_rcls = graph.resolved_classes[sw.enclosing_class]
                enc_family = set(enc_rcls.mro) | set(
                    graph.subclasses_of.get(sw.enclosing_class, ())
                )
                for anc in enc_rcls.mro[1:]:
                    if anc not in ("object", "ABC") and not anc.endswith("MroDispatch"):
                        enc_family |= set(graph.subclasses_of.get(anc, ()))
                matched_own: list[str] = []
                for raw_t in sw.tested_types:
                    resolved_t = graph.resolve_symbol(mod.module_name, raw_t)
                    if resolved_t in enc_family and resolved_t != sw.enclosing_class:
                        matched_own.append(resolved_t)
                if matched_own:
                    names = ", ".join(matched_own)
                    findings.append(
                        Finding(
                            pattern_id=self.pattern_id,
                            title=self.title,
                            message=(
                                f"`{sw.enclosing_class}.{sw.enclosing_function}` branches on "
                                f"own-hierarchy subtype(s) ({names}); move behavior to a virtual method override."
                            ),
                            location=SourceLocation(
                                mod.path, sw.lineno, 0, sw.end_lineno
                            ),
                            symbol=f"{sw.enclosing_class}.{sw.enclosing_function}",
                        )
                    )
        return tuple(findings)


class ForeignTypeSwitchLaw(StructuralLaw):
    """Paper 1 Rung 1 / Prop. 3.3: external ``isinstance``/``match`` ladder on >=2 first-party types."""

    pattern_id = "foreign_type_switch"
    title = "External type-switch branches across >=2 first-party classes outside their owner"

    def check(self, graph: ProgramGraph) -> tuple[Finding, ...]:
        findings: list[Finding] = []
        for mod in graph.modules:
            if not mod.is_writable or mod.is_test:
                continue
            for sw in mod.type_switches:
                first_party_targets: list[str] = []
                for raw_t in sw.tested_types:
                    resolved_t = graph.resolve_symbol(mod.module_name, raw_t)
                    if graph.is_first_party_class(resolved_t):
                        first_party_targets.append(resolved_t)
                uniq = tuple(dict.fromkeys(first_party_targets))
                if len(uniq) < 2:
                    continue
                short_list = ", ".join(
                    graph.declarations[q].simple_name for q in uniq[:5]
                )
                findings.append(
                    Finding(
                        pattern_id=self.pattern_id,
                        title=self.title,
                        message=(
                            f"Type-switch on `{sw.subject_expr}` tests {len(uniq)} first-party "
                            f"classes ({short_list}); descend onto a polymorphic method on their "
                            f"shared `DeclaredFamily` root or use `MroDispatch`."
                        ),
                        location=SourceLocation(mod.path, sw.lineno, 0, sw.end_lineno),
                        symbol=sw.enclosing_function or mod.module_name,
                        fix_command=f"nra codemod --root . descend-type-switch {mod.rel_path}:{sw.lineno} --apply",
                    )
                )
        return tuple(findings)


class ShadowDeclaredFamilySideTableLaw(StructuralLaw):
    """External dict side-table keyed by >=2 first-party nominal classes."""

    pattern_id = "shadow_declared_family_side_table"
    title = "External dictionary side-table shadows first-party nominal class dispatch"

    def check(self, graph: ProgramGraph) -> tuple[Finding, ...]:
        findings: list[Finding] = []
        for mod in graph.modules:
            if not mod.is_writable or mod.is_test:
                continue
            for st in mod.side_tables:
                fp_keys = [
                    graph.resolve_symbol(mod.module_name, k) for k in st.key_symbols
                ]
                fp_valid = [q for q in fp_keys if graph.is_first_party_class(q)]
                if len(fp_valid) >= 2:
                    names = ", ".join(
                        graph.declarations[q].simple_name for q in fp_valid[:5]
                    )
                    findings.append(
                        Finding(
                            pattern_id=self.pattern_id,
                            title=self.title,
                            message=(
                                f"`{st.target_name}` maps {len(fp_valid)} first-party classes "
                                f"({names}) in an external dict side-table; declare a `ClassVar` "
                                f"or virtual method directly on the owning class family."
                            ),
                            location=SourceLocation(
                                mod.path, st.lineno, 0, st.end_lineno
                            ),
                            symbol=f"{mod.module_name}.{st.target_name}",
                        )
                    )
        return tuple(findings)


class HorizontalC3ConflictLaw(StructuralLaw):
    """Paper 1 Thm. 4.18: unresolved horizontal C3 lookup conflict."""

    pattern_id = "horizontal_c3_conflict"
    title = "Class inherits conflicting concrete implementations from incomparable C3 parents"

    def check(self, graph: ProgramGraph) -> tuple[Finding, ...]:
        findings: list[Finding] = []
        for qual, rcls in sorted(graph.resolved_classes.items()):
            if not graph.is_writable_prod_class(qual):
                continue
            if not rcls.lookup_conflicts:
                continue
            mod = graph.class_module[qual]
            decl = rcls.declaration
            for conf in rcls.lookup_conflicts:
                findings.append(
                    Finding(
                        pattern_id=self.pattern_id,
                        title=self.title,
                        message=(
                            f"`{decl.simple_name}.{conf.member_name}` resolves to "
                            f"`{conf.winning_provider}` by horizontal C3 order, silently shadowing "
                            f"incomparable provider `{conf.shadowed_provider}` (Paper 1 Thm. 4.18); "
                            f"reconcile explicitly on `{decl.simple_name}` or factor a common base."
                        ),
                        location=SourceLocation(
                            mod.path, decl.lineno, decl.col_offset, decl.end_lineno
                        ),
                        symbol=f"{qual}.{conf.member_name}",
                    )
                )
        return tuple(findings)


class DormantAbstractMethodLaw(StructuralLaw):
    """``@abstractmethod`` declared on a non-``ABCMeta`` class (#nra 153920)."""

    pattern_id = "dormant_abstractmethod"
    title = "Class declares @abstractmethod without ABC/ABCMeta in its MRO"

    def check(self, graph: ProgramGraph) -> tuple[Finding, ...]:
        findings: list[Finding] = []
        for qual, rcls in sorted(graph.resolved_classes.items()):
            if not graph.is_writable_prod_class(qual) or rcls.uses_abc_meta:
                continue
            decl = rcls.declaration
            abs_methods = [
                m.name
                for m in decl.members
                if isinstance(m, MethodMember) and m.is_abstract
            ]
            if abs_methods:
                mod = graph.class_module[qual]
                joined = ", ".join(abs_methods)
                findings.append(
                    Finding(
                        pattern_id=self.pattern_id,
                        title=self.title,
                        message=(
                            f"`{decl.simple_name}` marks [{joined}] `@abstractmethod` but its MRO "
                            f"does not inherit `ABC` or `ABCMeta`, leaving instantiation unchecked at runtime."
                        ),
                        location=SourceLocation(
                            mod.path, decl.lineno, decl.col_offset, decl.end_lineno
                        ),
                        symbol=qual,
                    )
                )
        return tuple(findings)


class DataclassFieldOrderLaw(StructuralLaw):
    """Inherited positional dataclass field without default follows a default field (#nra 153520)."""

    pattern_id = "dataclass_field_order_error"
    title = (
        "Positional dataclass inheritance places non-default field after default field"
    )

    def check(self, graph: ProgramGraph) -> tuple[Finding, ...]:
        findings: list[Finding] = []
        for qual, rcls in sorted(graph.resolved_classes.items()):
            if not graph.is_writable_prod_class(qual):
                continue
            if not rcls.dataclass_field_order_error:
                continue
            mod = graph.class_module[qual]
            decl = rcls.declaration
            findings.append(
                Finding(
                    pattern_id=self.pattern_id,
                    title=self.title,
                    message=f"`{decl.simple_name}`: {rcls.dataclass_field_order_error}.",
                    location=SourceLocation(
                        mod.path, decl.lineno, decl.col_offset, decl.end_lineno
                    ),
                    symbol=qual,
                )
            )
        return tuple(findings)


class DeadNominalClassLaw(StructuralLaw):
    """Unreferenced non-exported writable class without metaclass registration obligations."""

    pattern_id = "dead_class"
    title = "Class has zero external references, subclasses, or registration contracts"

    def check(self, graph: ProgramGraph) -> tuple[Finding, ...]:
        findings: list[Finding] = []
        for qual, rcls in sorted(graph.resolved_classes.items()):
            if not graph.is_writable_prod_class(qual):
                continue
            decl = rcls.declaration
            total_uses = graph.global_name_use_counts.get(decl.simple_name, 0)
            if (
                total_uses > 0
                or graph.direct_subclasses_of.get(qual)
                or graph.has_nominal_identity_obligation(qual)
            ):
                continue
            mod = graph.class_module[qual]
            rem_loc = max(decl.end_lineno - decl.lineno + 1, 2)
            findings.append(
                Finding(
                    pattern_id=self.pattern_id,
                    title=self.title,
                    message=(
                        f"`{decl.simple_name}` has 0 references, 0 subclasses, and no "
                        f"`DeclaredFamily` / `AutoRegisterMeta` / `__all__` obligation."
                    ),
                    location=SourceLocation(
                        mod.path, decl.lineno, decl.col_offset, decl.end_lineno
                    ),
                    symbol=qual,
                    fix_command=f"nra codemod --root . quotient-merge {qual} --apply",
                    removable_loc=rem_loc,
                    removable_classes=1,
                )
            )
        return tuple(findings)


class DynamicClassFactoryLaw(StructuralLaw):
    """Advisory: runtime ``declare_*`` / ``make_dataclass`` class construction."""

    pattern_id = "dynamic_class_factory"
    title = "Nominal class constructed dynamically via runtime factory call"
    default_severity = AdvisorySeverity

    def check(self, graph: ProgramGraph) -> tuple[Finding, ...]:
        findings: list[Finding] = []
        for qual, decl in sorted(graph.declarations.items()):
            if not graph.is_writable_prod_class(qual) or not decl.form.is_dynamic:
                continue
            mod = graph.class_module[qual]
            findings.append(
                Finding(
                    pattern_id=self.pattern_id,
                    title=self.title,
                    message=(
                        f"`{decl.simple_name}` is synthesized at runtime via `{decl.form.__name__}`; "
                        f"materialize as explicit `class {decl.simple_name}` when static MRO/IDE visibility helps."
                    ),
                    location=SourceLocation(
                        mod.path, decl.lineno, decl.col_offset, decl.end_lineno
                    ),
                    symbol=qual,
                    fix_command=f"nra codemod --root . normalize-declarations {mod.rel_path} --apply",
                    severity=AdvisorySeverity,
                )
            )
        return tuple(findings)


class StratumDependencyViolationLaw(StructuralLaw):
    """Architectural stratum upward-import violation against ``[tool.nominal-refactor-advisor.strata.*]``."""

    pattern_id = "stratum_violation"
    title = "Module imports from an unpermitted higher or peer architectural stratum"

    def check(self, graph: ProgramGraph) -> tuple[Finding, ...]:
        policy = graph.strata_policy
        if not policy.strata:
            return ()
        findings: list[Finding] = []
        for mod in graph.modules:
            if not mod.is_writable or mod.is_test:
                continue
            src_stratum = policy.stratum_of(mod.module_name)
            if src_stratum is None:
                continue
            for target_mod in sorted(mod.imported_modules):
                dst_stratum = policy.stratum_of(target_mod)
                if dst_stratum is None or dst_stratum.name == src_stratum.name:
                    continue
                if dst_stratum.name not in src_stratum.allows:
                    lineno = mod.import_lines.get(target_mod, 1)
                    allowed_txt = ", ".join(sorted(src_stratum.allows)) or "none"
                    findings.append(
                        Finding(
                            pattern_id=self.pattern_id,
                            title=self.title,
                            message=(
                                f"`{mod.module_name}` (stratum `{src_stratum.name}`, allows: "
                                f"[{allowed_txt}]) imports `{target_mod}` in stratum `{dst_stratum.name}`."
                            ),
                            location=SourceLocation(mod.path, lineno),
                            symbol=f"{mod.module_name}->{target_mod}",
                        )
                    )
        return tuple(findings)


class BroadExceptionSwallowLaw(StructuralLaw):
    """Domain-agnostic broad ``except Exception:`` / bare ``except:`` swallow."""

    pattern_id = "broad_swallow"
    title = (
        "Broad exception handler drops error without re-raise or nominal error carrier"
    )

    def check(self, graph: ProgramGraph) -> tuple[Finding, ...]:
        findings: list[Finding] = []
        for mod in graph.modules:
            if not mod.is_writable or mod.is_test:
                continue
            for site in mod.broad_swallows:
                findings.append(
                    Finding(
                        pattern_id=self.pattern_id,
                        title=self.title,
                        message=f"`except {site.caught_type}:` — {site.reason}.",
                        location=SourceLocation(mod.path, site.lineno),
                        symbol=f"{mod.module_name}:{site.lineno}",
                    )
                )
        return tuple(findings)


def evaluate_all_laws(
    graph: ProgramGraph,
    *,
    include_advisory: bool = False,
) -> list[Finding]:
    """Run every registered ``StructuralLaw`` across ``graph``."""
    out: list[Finding] = []
    for law_cls in StructuralLaw.registered_laws():
        law = law_cls()
        for finding in law.check(graph):
            if include_advisory or finding.severity.blocks_gate:
                out.append(finding)
    out.sort(key=lambda f: (str(f.location.path), f.location.lineno, f.pattern_id))
    return out
